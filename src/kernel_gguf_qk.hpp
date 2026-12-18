#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "platform/simd.hpp"
#include "neon/neon_q8_0.hpp"
#include <omp.h>
#include <vector>

namespace n100 {

// ============================================================================
// Zero-Dependency GGML Q4_K (type 12) and Q6_K (type 14) Dequant + AVX2 GEMV
// Used for:
//   1. Native Q6_K token_embd.weight / tied lm_head [151936 x 2048] (255.2 MB)
//   2. Native Q4_K_M exact reference mode for apples-to-apples PPL & tok/s A/B!
// ============================================================================

static constexpr std::size_t QK_K = 256;
static constexpr std::size_t Q5_1_BLOCK_BYTES   = 24;  // fp16 d (2) + fp16 m (2) + qh[4] + qs[16] (per 32 elements)
static constexpr std::size_t Q8_0_BLOCK_BYTES   = 34;  // fp16 d (2) + int8 qs[32] (per 32 elements)
static constexpr std::size_t Q4_K_BLOCK_BYTES   = 144; // fp16 d (2) + fp16 dmin (2) + scales[12] + qs[128]
static constexpr std::size_t Q5_K_BLOCK_BYTES   = 176; // fp16 d (2) + fp16 dmin (2) + scales[12] + qh[32] + qs[128]
static constexpr std::size_t Q6_K_BLOCK_BYTES   = 210; // ql[128] + qh[64] + scales[16] + fp16 d (2)
static constexpr std::size_t IQ4_NL_BLOCK_BYTES = 18;  // fp16 d (2) + qs[16] (per 32 elements)
static constexpr std::size_t IQ4_XS_BLOCK_BYTES = 136; // fp16 d (2) + scales_h (2) + scales_l[4] + qs[128] (per 256)

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline std::size_t ggml_row_bytes(uint32_t ggml_type, int K) noexcept {
    switch (ggml_type) {
        case 0:  return static_cast<std::size_t>(K) * 4ULL;
        case 1:  return static_cast<std::size_t>(K) * 2ULL;
        case 2:  return static_cast<std::size_t>(K / 32)  * 18ULL;
        case 7:  return static_cast<std::size_t>(K / 32)  * Q5_1_BLOCK_BYTES;
        case 8:  return static_cast<std::size_t>(K / 32)  * Q8_0_BLOCK_BYTES;
        case 12: return static_cast<std::size_t>(K / 256) * Q4_K_BLOCK_BYTES;
        case 13: return static_cast<std::size_t>(K / 256) * Q5_K_BLOCK_BYTES;
        case 14: return static_cast<std::size_t>(K / 256) * Q6_K_BLOCK_BYTES;
        case 20: return static_cast<std::size_t>(K / 32)  * IQ4_NL_BLOCK_BYTES;
        case 23: return static_cast<std::size_t>(K / 256) * IQ4_XS_BLOCK_BYTES;
        case 30: return static_cast<std::size_t>(K) * 2ULL;
        default: return 0;
    }
}

inline float gguf_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float gguf_f16_to_f32(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(h))));
}

inline uint16_t gguf_f32_to_f16(float f) noexcept {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0));
}

inline void gguf_get_scale_min_k4(int j, const uint8_t *q, uint8_t &d_out, uint8_t &m_out) noexcept {
    if (j < 4) {
        d_out = static_cast<uint8_t>(q[j] & 63U);
        m_out = static_cast<uint8_t>(q[j + 4] & 63U);
    } else {
        d_out = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j] >> 6) << 4));
    }
}

inline float hsum256_ps_qk(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Dequantize one Q4_K row of length K (multiple of 256) into float dst[K]
inline void dequant_row_q4_k(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 256 == 0);
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * Q4_K_BLOCK_BYTES;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&dmin_bits, bp + 2, 2);
        const float d    = gguf_f16_to_f32(d_bits);
        const float dmin = gguf_f16_to_f32(dmin_bits);
        const uint8_t *scales = bp + 4;
        const uint8_t *qs     = bp + 16;

        float *out = dst + static_cast<std::size_t>(b) * 256ULL;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            gguf_get_scale_min_k4(is + 0, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            gguf_get_scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);

            const uint8_t *q = qs + (j / 2);
            for (int l = 0; l < 32; ++l) {
                out[j + l]      = d1 * static_cast<float>(q[l] & 0x0FU) - m1;
                out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4)    - m2;
            }
            is += 2;
        }
    }
}

// Dequantize one Q6_K row of length K (multiple of 256) into float dst[K]
// Follows exact llama.cpp / ggml dequantize_row_q6_K layout!
inline void dequant_row_q6_k(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 256 == 0);
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * Q6_K_BLOCK_BYTES;
        const uint8_t *ql = bp;            // 128 bytes
        const uint8_t *qh = bp + 128;      // 64 bytes
        const int8_t  *sc = reinterpret_cast<const int8_t *>(bp + 192); // 16 bytes
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bp + 208, 2);
        const float d = gguf_f16_to_f32(d_bits);

        float *y = dst + static_cast<std::size_t>(b) * 256ULL;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                y[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// Fast AVX2+FMA3 Q4_K dot product (row of length K against float x[K])
inline float vec_dot_q4_k_avx2(const uint8_t *row_src, const float *x, int K) noexcept {
    const int nb = K / 256;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q4_K_BLOCK_BYTES;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&dmin_bits, bp + 2, 2);
        const float d    = gguf_f16_to_f32(d_bits);
        const float dmin = gguf_f16_to_f32(dmin_bits);
        const uint8_t *scales = bp + 4;
        const uint8_t *qs     = bp + 16;
        const float *xb       = x + static_cast<std::size_t>(b) * 256ULL;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            gguf_get_scale_min_k4(is + 0, scales, sc, m);
            const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc));
            const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m));
            gguf_get_scale_min_k4(is + 1, scales, sc, m);
            const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc));
            const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m));

            const uint8_t *q = qs + (j / 2);
            const float *x1 = xb + j;
            const float *x2 = xb + j + 32;

            for (int l = 0; l < 32; l += 8) {
                const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + l));
                const __m128i lo = _mm_and_si128(q8, mask_0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q8, 4), mask_0f);

                const __m256 w1 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vm1);
                const __m256 w2 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vm2);

                acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + l), acc0);
                acc1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + l), acc1);
            }
            is += 2;
        }
    }
    return hsum256_ps_qk(_mm256_add_ps(acc0, acc1));
}

// Fast AVX2+FMA3 Q6_K dot product (row of length K against float x[K])
inline float vec_dot_q6_k_avx2(const uint8_t *row_src, const float *x, int K) noexcept {
    const int nb = K / 256;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i mask_03 = _mm_set1_epi8(0x03);
    const __m256i v32 = _mm256_set1_epi32(32);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q6_K_BLOCK_BYTES;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t  *sc = reinterpret_cast<const int8_t *>(bp + 192);
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bp + 208, 2);
        const float d = gguf_f16_to_f32(d_bits);
        const float *xb = x + static_cast<std::size_t>(b) * 256ULL;

        for (int n = 0; n < 256; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const __m256 vs0 = _mm256_set1_ps(d * static_cast<float>(sc[is + 0]));
                const __m256 vs2 = _mm256_set1_ps(d * static_cast<float>(sc[is + 2]));
                const __m256 vs4 = _mm256_set1_ps(d * static_cast<float>(sc[is + 4]));
                const __m256 vs6 = _mm256_set1_ps(d * static_cast<float>(sc[is + 6]));

                for (int sub = 0; sub < 16; sub += 8) {
                    const int l = is * 16 + sub;
                    const __m128i ql0 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ql + l));
                    const __m128i ql1 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ql + l + 32));
                    const __m128i qhv = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qh + l));

                    const __m128i q1_u8 = _mm_or_si128(_mm_and_si128(ql0, mask_0f), _mm_slli_epi16(_mm_and_si128(qhv, mask_03), 4));
                    const __m128i q2_u8 = _mm_or_si128(_mm_and_si128(ql1, mask_0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), mask_03), 4));
                    const __m128i q3_u8 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), mask_03), 4));
                    const __m128i q4_u8 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), mask_03), 4));

                    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q1_u8), v32));
                    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q2_u8), v32));
                    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q3_u8), v32));
                    const __m256 f4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q4_u8), v32));

                    acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vs0, f1), _mm256_loadu_ps(xb + l +  0), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vs2, f2), _mm256_loadu_ps(xb + l + 32), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_mul_ps(vs4, f3), _mm256_loadu_ps(xb + l + 64), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_mul_ps(vs6, f4), _mm256_loadu_ps(xb + l + 96), acc3);
                }
            }
            xb += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return hsum256_ps_qk(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

inline void gemv_q4_k_avx2(const uint8_t *w_base, const float *x, float *y, int M, int K, int num_threads) {
    const std::size_t row_bytes = static_cast<std::size_t>(K / 256) * Q4_K_BLOCK_BYTES;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; ++m) {
        y[m] = vec_dot_q4_k_avx2(w_base + static_cast<std::size_t>(m) * row_bytes, x, K);
    }
}

inline void gemv_q6_k_avx2(const uint8_t *w_base, const float *x, float *y, int M, int K, int num_threads) {
    const std::size_t row_bytes = static_cast<std::size_t>(K / 256) * Q6_K_BLOCK_BYTES;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; ++m) {
        y[m] = vec_dot_q6_k_avx2(w_base + static_cast<std::size_t>(m) * row_bytes, x, K);
    }
}

// ============================================================================
// Fast AVX-VNNI (vpdpbusd) Q6_K x Q8_K Dot Product for 243 MiB Q6_K lm_head!
// Quantizes float x[K] into 256-element Q8_K blocks (d_x + int8 qs[256] + int16 bsums[16]),
// then computes (q6 + 32) * qs via vpdpbusd and subtracts 32 * bsum[j] per 16-element sub-block!
// ============================================================================
struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

inline void quantize_row_q8_k(const float *x, BlockQ8K *dst, int K) noexcept {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + static_cast<std::size_t>(b) * 256ULL;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = (xb[i] >= 0.0f) ? xb[i] : -xb[i];
            if (a > amax) amax = a;
        }
        const float d = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        for (int g = 0; g < 16; ++g) {
            int16_t s = 0;
            for (int j = 0; j < 16; ++j) {
                const float vf = xb[g * 16 + j] * inv;
                int v = static_cast<int>(vf >= 0.0f ? (vf + 0.5f) : (vf - 0.5f));
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                dst[b].qs[g * 16 + j] = static_cast<int8_t>(v);
                s = static_cast<int16_t>(s + v);
            }
            dst[b].bsums[g] = s;
        }
    }
}

inline float vec_dot_q6_k_q8_k_vnni(const uint8_t *row_src, const BlockQ8K *x_q8, int K) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) return neon::dot_q6_k_q8_k(row_src, x_q8, K);
#endif
    const int nb = K / 256;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    // Permute [0,1,2,3,4,5,6,7] -> [0,2,4,6,1,3,5,7] matching h1234 lane order (ZERO store-forwarding stalls!)
    const __m128i perm_sc = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i perm_bs = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    float total = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q6_K_BLOCK_BYTES;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t  *sc = reinterpret_cast<const int8_t *>(bp + 192);
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bp + 208, 2);
        const float d = gguf_f16_to_f32(d_bits) * x_q8[b].d;
        const int8_t *q8 = x_q8[b].qs;
        const int16_t *bs = x_q8[b].bsums;

        __m256i blk_acc = _mm256_setzero_si256();
        for (int n = 0; n < 2; ++n) {
            // Load 32 bytes ql[0..31], ql[32..63], qh[0..31]
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));

            // 4 unsigned 6-bit vectors [0..63] (= q6 + 32), 32 bytes each (2 sub-blocks of 16!)
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_03), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_03), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_03), 4));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_03), 4));

            // vpdpbusd: unsigned q[0..63] * signed q8[-127..127] -> 8 int32 lanes
            const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0)));
            const __m256i p2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32)));
            const __m256i p3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 64)));
            const __m256i p4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 96)));

            // Reduce each 128-bit half (4 int32 lanes -> 1 int32 per 16-element sub-block) via hadd
            const __m256i h12 = _mm256_hadd_epi32(p1, p2);
            const __m256i h34 = _mm256_hadd_epi32(p3, p4);
            const __m256i h1234 = _mm256_hadd_epi32(h12, h34);

            // Vectorized sc * (h1234 - 32 * bs) in YMM registers (eliminates 8-lane store-forwarding stall!)
            const __m256i sc_v = _mm256_cvtepi8_epi32(_mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sc)), perm_sc));
            const __m256i bs_v = _mm256_cvtepi16_epi32(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bs)), perm_bs));
            const __m256i diff = _mm256_sub_epi32(h1234, _mm256_slli_epi32(bs_v, 5));
            blk_acc = _mm256_add_epi32(blk_acc, _mm256_mullo_epi32(sc_v, diff));

            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
            bs += 8;
        }
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(blk_acc), _mm256_extracti128_si256(blk_acc, 1));
        s128 = _mm_hadd_epi32(s128, s128);
        s128 = _mm_hadd_epi32(s128, s128);
        total += d * static_cast<float>(_mm_cvtsi128_si32(s128));
    }
    return total;
}

inline void gemv_q6_k_vnni(const uint8_t *w_base, const float *x, float *y, int M, int K, int num_threads) {
    const int nb = K / 256;
    BlockQ8K x_q8_stack[64]; // supports up to K = 16384 on stack (zero malloc!)
    assert(nb <= 64);
    quantize_row_q8_k(x, x_q8_stack, K);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; ++m) {
        y[m] = vec_dot_q6_k_q8_k_vnni(w_base + static_cast<std::size_t>(m) * row_bytes, x_q8_stack, K);
    }
}

// Exact Q6_K VNNI GEMV restricted to an active token subset (e.g. lossless Latin/PL/Code vocab!)
inline void gemv_q6_k_vnni_subset(
    const uint8_t *w_base, const float *x, float *y, int M, int K,
    const std::vector<int32_t> &active_rows, int num_threads) {
    const int nb = K / 256;
    BlockQ8K x_q8_stack[64];
    assert(nb <= 64);
    quantize_row_q8_k(x, x_q8_stack, K);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;
    for (int m = 0; m < M; ++m) y[m] = -1e9f;
    const int n_act = static_cast<int>(active_rows.size());
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < n_act; ++i) {
        if (i + 1 < n_act) {
            const uint8_t *nxt = w_base + static_cast<std::size_t>(active_rows[static_cast<std::size_t>(i + 1)]) * row_bytes;
            _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(nxt + 512), _MM_HINT_T0);
        }
        const int32_t m = active_rows[static_cast<std::size_t>(i)];
        y[m] = vec_dot_q6_k_q8_k_vnni(w_base + static_cast<std::size_t>(m) * row_bytes, x_q8_stack, K);
    }
}

// Multi-token Batched Exact Q6_K VNNI GEMM (B = 1..4) — reads each Q6_K row from DDR4 ONCE for all B tokens!
inline void gemm_q6_k_vnni_batch(
    const uint8_t *w_base, const float *const *xs, int B, float *const *ys,
    int M, int K, const std::vector<int32_t> *active_rows, int num_threads) {
    assert(B >= 1 && B <= 4);
    const int nb = K / 256;
    assert(nb <= 64);
    BlockQ8K x_q8[4][64];
    for (int b = 0; b < B; ++b) {
        quantize_row_q8_k(xs[b], x_q8[b], K);
        if (active_rows && !active_rows->empty()) {
            for (int m = 0; m < M; ++m) ys[b][m] = -1e9f;
        }
    }
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;
    if (active_rows && !active_rows->empty()) {
        const int n_act = static_cast<int>(active_rows->size());
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int i = 0; i < n_act; ++i) {
            const int32_t m = (*active_rows)[static_cast<std::size_t>(i)];
            const uint8_t *rp = w_base + static_cast<std::size_t>(m) * row_bytes;
            for (int b = 0; b < B; ++b) ys[b][m] = vec_dot_q6_k_q8_k_vnni(rp, x_q8[b], K);
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int m = 0; m < M; ++m) {
            const uint8_t *rp = w_base + static_cast<std::size_t>(m) * row_bytes;
            for (int b = 0; b < B; ++b) ys[b][m] = vec_dot_q6_k_q8_k_vnni(rp, x_q8[b], K);
        }
    }
}

// ============================================================================
// GGML Q8_0 (type 8) and Q5_K (type 13) Dequant + Fast AVX2 GEMV
// Required by Qwen3.5-35B-A3B-Q4_K_M.gguf (311 Q8_0 dense + 40 Q5_K ffn_down_exps)
// ============================================================================
inline void dequant_row_q8_0(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 32 == 0);
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        const float d = gguf_f16_to_f32(d_bits);
        const auto *qs = reinterpret_cast<const int8_t *>(bp + 2);
        float *out = dst + static_cast<std::size_t>(b) * 32ULL;
        for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
    }
}

inline void dequant_row_q5_k(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 256 == 0);
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * Q5_K_BLOCK_BYTES;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&dmin_bits, bp + 2, 2);
        const float d    = gguf_f16_to_f32(d_bits);
        const float dmin = gguf_f16_to_f32(dmin_bits);
        const uint8_t *scales = bp + 4;
        const uint8_t *qh     = bp + 16;
        const uint8_t *qs     = bp + 48;

        float *out = dst + static_cast<std::size_t>(b) * 256ULL;
        int is = 0;
        uint8_t u1 = 1U, u2 = 2U;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            gguf_get_scale_min_k4(is + 0, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            gguf_get_scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);

            const uint8_t *ql = qs + (j / 2);
            for (int l = 0; l < 32; ++l) {
                const uint8_t h1 = (qh[l] & u1) ? 16U : 0U;
                const uint8_t h2 = (qh[l] & u2) ? 16U : 0U;
                out[j + l]      = d1 * static_cast<float>((ql[l] & 0x0FU) + h1) - m1;
                out[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4)    + h2) - m2;
            }
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
}

inline void dequant_row_f16(const uint8_t *src, float *dst, int K) noexcept {
    const auto *p = reinterpret_cast<const uint16_t *>(src);
    for (int i = 0; i < K; ++i) dst[i] = gguf_f16_to_f32(p[i]);
}

inline void dequant_row_bf16(const uint8_t *src, float *dst, int K) noexcept {
    const auto *p = reinterpret_cast<const uint16_t *>(src);
    for (int i = 0; i < K; ++i) dst[i] = gguf_bf16_to_f32(p[i]);
}

inline void dequant_row_q5_1(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 32 == 0);
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * Q5_1_BLOCK_BYTES;
        uint16_t d_bits = 0, m_bits = 0;
        uint32_t qh = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&m_bits, bp + 2, 2);
        std::memcpy(&qh, bp + 4, 4);
        const float d = gguf_f16_to_f32(d_bits);
        const float m = gguf_f16_to_f32(m_bits);
        const uint8_t *qs = bp + 8;
        float *out = dst + static_cast<std::size_t>(b) * 32ULL;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) & 1U) << 4);
            const uint8_t xh_1 = static_cast<uint8_t>(((qh >> (j + 16)) & 1U) << 4);
            out[j]      = static_cast<float>((qs[j] & 0x0FU) | xh_0) * d + m;
            out[j + 16] = static_cast<float>((qs[j] >> 4)    | xh_1) * d + m;
        }
    }
}

inline void dequant_row_iq4_nl(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 32 == 0);
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * IQ4_NL_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        const float d = gguf_f16_to_f32(d_bits);
        const uint8_t *qs = bp + 2;
        float *out = dst + static_cast<std::size_t>(b) * 32ULL;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * static_cast<float>(KVALUES_IQ4NL[qs[j] & 0x0FU]);
            out[j + 16] = d * static_cast<float>(KVALUES_IQ4NL[qs[j] >> 4]);
        }
    }
}

inline void dequant_row_iq4_xs(const uint8_t *src, float *dst, int K) noexcept {
    assert(K % 256 == 0);
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = src + static_cast<std::size_t>(b) * IQ4_XS_BLOCK_BYTES;
        uint16_t d_bits = 0, scales_h = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&scales_h, bp + 2, 2);
        const float d = gguf_f16_to_f32(d_bits);
        const uint8_t *scales_l = bp + 4;
        const uint8_t *qs = bp + 8;
        float *out = dst + static_cast<std::size_t>(b) * 256ULL;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0FU) |
                                            (((scales_h >> (2 * ib)) & 3U) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t *q = qs + ib * 16;
            float *y = out + ib * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = dl * static_cast<float>(KVALUES_IQ4NL[q[j] & 0x0FU]);
                y[j + 16] = dl * static_cast<float>(KVALUES_IQ4NL[q[j] >> 4]);
            }
        }
    }
}

inline void dequant_row_ggml(const uint8_t *src, uint32_t ggml_type, float *dst, int K) noexcept {
    switch (ggml_type) {
        case 0:  std::memcpy(dst, src, static_cast<std::size_t>(K) * 4ULL); break;
        case 1:  dequant_row_f16(src, dst, K); break;
        case 7:  dequant_row_q5_1(src, dst, K); break;
        case 8:  dequant_row_q8_0(src, dst, K); break;
        case 12: dequant_row_q4_k(src, dst, K); break;
        case 13: dequant_row_q5_k(src, dst, K); break;
        case 14: dequant_row_q6_k(src, dst, K); break;
        case 20: dequant_row_iq4_nl(src, dst, K); break;
        case 23: dequant_row_iq4_xs(src, dst, K); break;
        case 30: dequant_row_bf16(src, dst, K); break;
        default: assert(false && "Unsupported GGML type"); break;
    }
}

inline float vec_dot_q8_0_avx2(const uint8_t *row_src, const float *x, int K) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) return neon::dot_q8_0_f32(row_src, x, K);
#endif
    const int nb = K / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        const __m256 vd = _mm256_set1_ps(gguf_f16_to_f32(d_bits));
        const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
        const float *xb = x + static_cast<std::size_t>(b) * 32ULL;
        __m256 bacc = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + i));
            const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            bacc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xb + i), bacc);
        }
        acc = _mm256_fmadd_ps(vd, bacc, acc);
    }
    return hsum256_ps_qk(acc);
}

// Fast AVX-VNNI (vpdpbusd) Q8_0 x Q8_0 & Q4_0 x Q8_0 Dot Product (32 INT8 MACs + F16C + vector FMA -> saturates DDR4!)
static constexpr std::size_t Q4_0_BLOCK_BYTES = 18; // 2B fp16 d + 16B packed 4-bit nibbles (4.50 bpw)

struct BlockQ8_0 {
    float d;
    float bias_q4;   // precomputed -8.0f * d * sum(qs[0..31]) for zero-overhead Q4_0 x Q8_0 VNNI!
    int8_t qs[32];
    uint8_t aqs[32]; // precomputed |qs| -> saves vpabsb in every inner GEMV row!
};

inline void quantize_row_q8_0_fast(const float *x, BlockQ8_0 *dst, int K) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::quantize_row_q8_0(x, dst, K); return; }
#endif
    const int nb = K / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_m127 = _mm256_set1_epi8(-127);
    const __m256i v_ones = _mm256_set1_epi8(1);
    const __m256i zero   = _mm256_setzero_si256();
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + static_cast<std::size_t>(b) * 32ULL;
        const __m256 v0 = _mm256_loadu_ps(xb + 0);
        const __m256 v1 = _mm256_loadu_ps(xb + 8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 mx  = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        const float d   = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i q8  = _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8), v_m127);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst[b].qs),  q8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst[b].aqs), _mm256_abs_epi8(q8));
        // Compute sum(qs[0..31]) in 1 VNNI instruction for Q4_0 offset (-8)
        const __m256i s8 = _mm256_dpbusd_epi32(zero, v_ones, q8);
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
        const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
        dst[b].bias_q4 = -8.0f * d * static_cast<float>(_mm_cvtsi128_si32(s1));
    }
}

inline float vec_dot_q8_0_q8_0_vnni(const uint8_t *row_src, const BlockQ8_0 *xq, int K) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { float r; neon::dot_q8_0_q8_0<1>(row_src, &xq, K, &r); return r; }
#endif
    const int nb = K / 32;
    const __m256i v_m127 = _mm256_set1_epi8(-127);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
        const uint8_t *bp1 = bp0 + Q8_0_BLOCK_BYTES;
        uint16_t d0 = 0, d1 = 0;
        std::memcpy(&d0, bp0, 2);
        std::memcpy(&d1, bp1, 2);
        const __m256i w0 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 2)), v_m127);
        const __m256i w1 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 + 2)), v_m127);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b + 1].qs));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].aqs));
        const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b + 1].aqs));
        const __m256i p0 = _mm256_dpbusd_epi32(zero, ax0, _mm256_sign_epi8(w0, x0));
        const __m256i p1 = _mm256_dpbusd_epi32(zero, ax1, _mm256_sign_epi8(w1, x1));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(d0) * xq[b].d),     _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(d1) * xq[b + 1].d), _mm256_cvtepi32_ps(p1), acc1);
    }
    if (b < nb) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
        uint16_t d0 = 0;
        std::memcpy(&d0, bp0, 2);
        const __m256i w0 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 2)), v_m127);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));
        const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].aqs));
        const __m256i p0 = _mm256_dpbusd_epi32(zero, ax0, _mm256_sign_epi8(w0, x0));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(d0) * xq[b].d), _mm256_cvtepi32_ps(p0), acc0);
    }
    return hsum256_ps_qk(_mm256_add_ps(acc0, acc1));
}

inline void gemv_q8_0_vnni(const uint8_t *w_base, const float *x, float *y, int M, int K, int num_threads) {
    const int nb = K / 32;
    BlockQ8_0 xq_stack[512]; // up to K = 16384 on stack!
    assert(nb <= 512);
    quantize_row_q8_0_fast(x, xq_stack, K);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q8_0_BLOCK_BYTES;
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 16)
    for (int m = 0; m < M; ++m) {
        y[m] = vec_dot_q8_0_q8_0_vnni(w_base + static_cast<std::size_t>(m) * row_bytes, xq_stack, K);
    }
}

// Batched Q8_0 x Q8_0 AVX-VNNI dot product (2-block unrolled): reads weight row ONCE from DDR4 for B vectors (B in 1..4)!
template <int B>
inline void vec_dot_q8_0_q8_0_vnni_xB(
    const uint8_t *row_src, const BlockQ8_0 * const *xqs, int K, float *out_b) noexcept {
    static_assert(B >= 1 && B <= 4, "B must be 1..4");
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::dot_q8_0_q8_0<B>(row_src, xqs, K, out_b); return; }
#endif
    const int nb = K / 32;
    const __m256i v_m127 = _mm256_set1_epi8(-127);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0[B], acc1[B];
    for (int j = 0; j < B; ++j) { acc0[j] = _mm256_setzero_ps(); acc1[j] = _mm256_setzero_ps(); }
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
        const uint8_t *bp1 = bp0 + Q8_0_BLOCK_BYTES;
        uint16_t d0 = 0, d1 = 0;
        std::memcpy(&d0, bp0, 2);
        std::memcpy(&d1, bp1, 2);
        const float wd0 = _cvtsh_ss(d0), wd1 = _cvtsh_ss(d1);
        const __m256i w0 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 2)), v_m127);
        const __m256i w1 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 + 2)), v_m127);
        for (int j = 0; j < B; ++j) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].qs));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b + 1].qs));
            const __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].aqs));
            const __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b + 1].aqs));
            const __m256i p0 = _mm256_dpbusd_epi32(zero, ax0, _mm256_sign_epi8(w0, x0));
            const __m256i p1 = _mm256_dpbusd_epi32(zero, ax1, _mm256_sign_epi8(w1, x1));
            acc0[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xqs[j][b].d),     _mm256_cvtepi32_ps(p0), acc0[j]);
            acc1[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd1 * xqs[j][b + 1].d), _mm256_cvtepi32_ps(p1), acc1[j]);
        }
    }
    if (b < nb) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
        uint16_t d0 = 0;
        std::memcpy(&d0, bp, 2);
        const float wd = _cvtsh_ss(d0);
        const __m256i w = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 2)), v_m127);
        for (int j = 0; j < B; ++j) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].qs));
            const __m256i ax = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].aqs));
            const __m256i p = _mm256_dpbusd_epi32(zero, ax, _mm256_sign_epi8(w, x));
            acc0[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd * xqs[j][b].d), _mm256_cvtepi32_ps(p), acc0[j]);
        }
    }
    for (int j = 0; j < B; ++j) out_b[j] = hsum256_ps_qk(_mm256_add_ps(acc0[j], acc1[j]));
}

inline void vec_dot_q8_0_q8_0_vnni_batch(
    const uint8_t *row_src, const BlockQ8_0 * const *xqs, int B, int K, float *out_b) noexcept {
    if (B == 1) { out_b[0] = vec_dot_q8_0_q8_0_vnni(row_src, xqs[0], K); return; }
    if (B == 2) { vec_dot_q8_0_q8_0_vnni_xB<2>(row_src, xqs, K, out_b); return; }
    if (B == 3) { vec_dot_q8_0_q8_0_vnni_xB<3>(row_src, xqs, K, out_b); return; }
    vec_dot_q8_0_q8_0_vnni_xB<4>(row_src, xqs, K, out_b);
}

inline void gemm_q8_0_vnni_batch(
    const uint8_t *w_base, const float * const *xs, int B, float * const *ys,
    int M, int K, int num_threads) {
    if (B == 1) { gemv_q8_0_vnni(w_base, xs[0], ys[0], M, K, num_threads); return; }
    const int nb = K / 32;
    assert(nb <= 512 && B >= 1 && B <= 4);
    alignas(32) BlockQ8_0 xq_buf[4][512];
    const BlockQ8_0 *xqs[4];
    for (int j = 0; j < B; ++j) {
        quantize_row_q8_0_fast(xs[j], xq_buf[j], K);
        xqs[j] = xq_buf[j];
    }
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q8_0_BLOCK_BYTES;
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 16)
    for (int m = 0; m < M; ++m) {
        float tmp[4];
        vec_dot_q8_0_q8_0_vnni_batch(w_base + static_cast<std::size_t>(m) * row_bytes, xqs, B, K, tmp);
        for (int j = 0; j < B; ++j) ys[j][m] = tmp[j];
    }
}

// ============================================================================
// Ultra-Fast Q4_0 x Q8_0 AVX-VNNI (4.50 bpw, 1.89x less DDR4 than Q8_0, >22 dB SNR!)
//   Layout per 32 weights (18 bytes): [2B fp16 d][16B nibbles: lo=w[0..15], hi=w[16..31]], val=(q-8)*d
// ============================================================================
inline float vec_dot_q4_0_q8_0_vnni(const uint8_t *row_src, const BlockQ8_0 *xq, int K) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { float r; neon::dot_q4_0_q8_0<1>(row_src, &xq, K, &r); return r; }
#endif
    const int nb = K / 32;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    float bias = 0.0f;
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q4_0_BLOCK_BYTES;
        const uint8_t *bp1 = bp0 + Q4_0_BLOCK_BYTES;
        uint16_t d0 = 0, d1 = 0;
        std::memcpy(&d0, bp0, 2);
        std::memcpy(&d1, bp1, 2);
        const float wd0 = _cvtsh_ss(d0), wd1 = _cvtsh_ss(d1);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0 + 2));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f), _mm_and_si128(r0, mask_0f));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_0f), _mm_and_si128(r1, mask_0f));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b + 1].qs));
        const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
        const __m256i p1 = _mm256_dpbusd_epi32(zero, q1, x1);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xq[b].d),     _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(wd1 * xq[b + 1].d), _mm256_cvtepi32_ps(p1), acc1);
        bias += wd0 * xq[b].bias_q4 + wd1 * xq[b + 1].bias_q4;
    }
    if (b < nb) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q4_0_BLOCK_BYTES;
        uint16_t d0 = 0; std::memcpy(&d0, bp0, 2);
        const float wd0 = _cvtsh_ss(d0);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f), _mm_and_si128(r0, mask_0f));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs));
        const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xq[b].d), _mm256_cvtepi32_ps(p0), acc0);
        bias += wd0 * xq[b].bias_q4;
    }
    return hsum256_ps_qk(_mm256_add_ps(acc0, acc1)) + bias;
}

template <int B>
inline void vec_dot_q4_0_q8_0_vnni_xB(
    const uint8_t *row_src, const BlockQ8_0 * const *xqs, int K, float *out_b) noexcept {
    static_assert(B >= 1 && B <= 4, "B must be 1..4");
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::dot_q4_0_q8_0<B>(row_src, xqs, K, out_b); return; }
#endif
    const int nb = K / 32;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
    __m256 acc0[B], acc1[B];
    float bias[B];
    for (int j = 0; j < B; ++j) { acc0[j] = _mm256_setzero_ps(); acc1[j] = _mm256_setzero_ps(); bias[j] = 0.0f; }
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q4_0_BLOCK_BYTES;
        const uint8_t *bp1 = bp0 + Q4_0_BLOCK_BYTES;
        uint16_t d0 = 0, d1 = 0;
        std::memcpy(&d0, bp0, 2);
        std::memcpy(&d1, bp1, 2);
        const float wd0 = _cvtsh_ss(d0), wd1 = _cvtsh_ss(d1);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0 + 2));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f), _mm_and_si128(r0, mask_0f));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_0f), _mm_and_si128(r1, mask_0f));
        for (int j = 0; j < B; ++j) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].qs));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b + 1].qs));
            const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
            const __m256i p1 = _mm256_dpbusd_epi32(zero, q1, x1);
            acc0[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xqs[j][b].d),     _mm256_cvtepi32_ps(p0), acc0[j]);
            acc1[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd1 * xqs[j][b + 1].d), _mm256_cvtepi32_ps(p1), acc1[j]);
            bias[j] += wd0 * xqs[j][b].bias_q4 + wd1 * xqs[j][b + 1].bias_q4;
        }
    }
    if (b < nb) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q4_0_BLOCK_BYTES;
        uint16_t d0 = 0; std::memcpy(&d0, bp0, 2);
        const float wd0 = _cvtsh_ss(d0);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f), _mm_and_si128(r0, mask_0f));
        for (int j = 0; j < B; ++j) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].qs));
            const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
            acc0[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xqs[j][b].d), _mm256_cvtepi32_ps(p0), acc0[j]);
            bias[j] += wd0 * xqs[j][b].bias_q4;
        }
    }
    for (int j = 0; j < B; ++j) out_b[j] = hsum256_ps_qk(_mm256_add_ps(acc0[j], acc1[j])) + bias[j];
}

inline void vec_dot_q4_0_q8_0_vnni_x8(
    const uint8_t *row_src, const BlockQ8_0 * const *xqs, int K, float *out8) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::dot_q4_0_q8_0_x8(row_src, xqs, K, out8); return; }
#endif
    const int nb = K / 32;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
    __m256 acc[8];
    float bias[8];
    for (int j = 0; j < 8; ++j) { acc[j] = _mm256_setzero_ps(); bias[j] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp0 = row_src + static_cast<std::size_t>(b) * Q4_0_BLOCK_BYTES;
        uint16_t d0 = 0;
        std::memcpy(&d0, bp0, 2);
        const float wd0 = _cvtsh_ss(d0);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f), _mm_and_si128(r0, mask_0f));
        for (int j = 0; j < 8; ++j) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqs[j][b].qs));
            const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
            acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xqs[j][b].d), _mm256_cvtepi32_ps(p0), acc[j]);
            bias[j] += wd0 * xqs[j][b].bias_q4;
        }
    }
    for (int j = 0; j < 8; ++j) out8[j] = hsum256_ps_qk(acc[j]) + bias[j];
}

inline void vec_dot_q4_0_q8_0_vnni_batch(
    const uint8_t *row_src, const BlockQ8_0 * const *xqs, int B, int K, float *out_b) noexcept {
    if (B == 1) { out_b[0] = vec_dot_q4_0_q8_0_vnni(row_src, xqs[0], K); return; }
    if (B == 2) { vec_dot_q4_0_q8_0_vnni_xB<2>(row_src, xqs, K, out_b); return; }
    if (B == 3) { vec_dot_q4_0_q8_0_vnni_xB<3>(row_src, xqs, K, out_b); return; }
    vec_dot_q4_0_q8_0_vnni_xB<4>(row_src, xqs, K, out_b);
}

inline void gemm_q4_0_vnni_batch(
    const uint8_t *w_base, const float * const *xs, int B, float * const *ys,
    int M, int K, int num_threads = 1) {
    const int nb = K / 32;
    assert(nb <= 512 && B >= 1 && B <= 4);
    alignas(32) BlockQ8_0 xq_buf[4][512];
    const BlockQ8_0 *xqs[4];
    for (int j = 0; j < B; ++j) {
        quantize_row_q8_0_fast(xs[j], xq_buf[j], K);
        xqs[j] = xq_buf[j];
    }
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q4_0_BLOCK_BYTES;
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 16)
    for (int m = 0; m < M; ++m) {
        float tmp[4];
        vec_dot_q4_0_q8_0_vnni_batch(w_base + static_cast<std::size_t>(m) * row_bytes, xqs, B, K, tmp);
        for (int j = 0; j < B; ++j) ys[j][m] = tmp[j];
    }
}

inline void convert_ggml_mat_to_q4_0(
    const uint8_t *src, uint32_t src_type, int M, int K, uint8_t *dst, int num_threads = 1) {
    const std::size_t src_rb = ggml_row_bytes(src_type, K);
    const std::size_t dst_rb = static_cast<std::size_t>(K / 32) * Q4_0_BLOCK_BYTES;
    const int nb = K / 32;
    #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && M >= 64)
    {
        std::vector<float> row(static_cast<std::size_t>(K));
        #pragma omp for schedule(static)
        for (int m = 0; m < M; ++m) {
            dequant_row_ggml(src + static_cast<std::size_t>(m) * src_rb, src_type, row.data(), K);
            uint8_t *rdst = dst + static_cast<std::size_t>(m) * dst_rb;
            for (int b = 0; b < nb; ++b) {
                const float *xb = row.data() + static_cast<std::size_t>(b) * 32ULL;
                float amax = 0.0f, vmax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amax) { amax = av; vmax = xb[i]; }
                }
                const float d = (amax > 1e-12f) ? (vmax / -8.0f) : 0.0f;
                const float id = (std::fabs(d) > 1e-12f) ? (1.0f / d) : 0.0f;
                const uint16_t d16 = gguf_f32_to_f16(d);
                uint8_t *bp = rdst + static_cast<std::size_t>(b) * Q4_0_BLOCK_BYTES;
                std::memcpy(bp, &d16, 2);
                for (int i = 0; i < 16; ++i) {
                    const int q0 = std::clamp<int>(static_cast<int>(std::floor(xb[i]      * id + 8.5f)), 0, 15);
                    const int q1 = std::clamp<int>(static_cast<int>(std::floor(xb[i + 16] * id + 8.5f)), 0, 15);
                    bp[2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        }
    }
}

// Convert any GGML quantized matrix [M x K] to exact Q8_0 [M x (K/32)*34] for fast AVX-VNNI
inline void convert_ggml_mat_to_q8_0(
    const uint8_t *src, uint32_t src_type, int M, int K, uint8_t *dst, int num_threads = 1) {
    const std::size_t src_rb = ggml_row_bytes(src_type, K);
    const std::size_t dst_rb = static_cast<std::size_t>(K / 32) * Q8_0_BLOCK_BYTES;
    if (src_type == 8) {
        std::memcpy(dst, src, static_cast<std::size_t>(M) * dst_rb);
        return;
    }
    const int nb = K / 32;
    #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && M >= 64)
    {
        std::vector<float> row(static_cast<std::size_t>(K));
        #pragma omp for schedule(static)
        for (int m = 0; m < M; ++m) {
            dequant_row_ggml(src + static_cast<std::size_t>(m) * src_rb, src_type, row.data(), K);
            uint8_t *rdst = dst + static_cast<std::size_t>(m) * dst_rb;
            for (int b = 0; b < nb; ++b) {
                const float *xb = row.data() + static_cast<std::size_t>(b) * 32ULL;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float av = std::fabs(xb[i]);
                    if (av > amax) amax = av;
                }
                const float d = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                const uint16_t d16 = gguf_f32_to_f16(d);
                uint8_t *bp = rdst + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
                std::memcpy(bp, &d16, 2);
                for (int i = 0; i < 32; ++i) {
                    const int v = std::clamp<int>(static_cast<int>(std::lrintf(xb[i] * inv)), -127, 127);
                    bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
                }
            }
        }
    }
}

inline float vec_dot_q5_k_avx2(const uint8_t *row_src, const float *x, int K) noexcept {
    const int nb = K / 256;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q5_K_BLOCK_BYTES;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&dmin_bits, bp + 2, 2);
        const float d    = gguf_f16_to_f32(d_bits);
        const float dmin = gguf_f16_to_f32(dmin_bits);
        const uint8_t *scales = bp + 4;
        const uint8_t *qh     = bp + 16;
        const uint8_t *qs     = bp + 48;
        const float *xb       = x + static_cast<std::size_t>(b) * 256ULL;

        int is = 0;
        uint8_t u1 = 1U, u2 = 2U;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            gguf_get_scale_min_k4(is + 0, scales, sc, m);
            const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc));
            const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m));
            gguf_get_scale_min_k4(is + 1, scales, sc, m);
            const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc));
            const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m));

            const uint8_t *ql = qs + (j / 2);
            const float *x1 = xb + j;
            const float *x2 = xb + j + 32;
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(u1));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(u2));
            const __m128i v16 = _mm_set1_epi8(16);

            for (int l = 0; l < 32; l += 8) {
                const __m128i q8  = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ql + l));
                const __m128i qhv = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qh + l));
                const __m128i h1  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhv, vu1), vu1), v16);
                const __m128i h2  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhv, vu2), vu2), v16);
                const __m128i lo  = _mm_add_epi8(_mm_and_si128(q8, mask_0f), h1);
                const __m128i hi  = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q8, 4), mask_0f), h2);

                const __m256 w1 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vm1);
                const __m256 w2 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vm2);

                acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + l), acc0);
                acc1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + l), acc1);
            }
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    return hsum256_ps_qk(_mm256_add_ps(acc0, acc1));
}

// Batched Q5_K x F32 AVX2 dot product: dequantizes each Q5_K weight block ONCE for B vectors (B in 1..4)!
template <int B>
inline void vec_dot_q5_k_avx2_xB(
    const uint8_t *row_src, const float * const *xs, int K, float *out_b) noexcept {
    static_assert(B >= 1 && B <= 4, "B must be 1..4");
    const int nb = K / 256;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 acc0[B], acc1[B];
    for (int j = 0; j < B; ++j) { acc0[j] = _mm256_setzero_ps(); acc1[j] = _mm256_setzero_ps(); }

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_src + static_cast<std::size_t>(b) * Q5_K_BLOCK_BYTES;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&dmin_bits, bp + 2, 2);
        const float d    = _cvtsh_ss(d_bits);
        const float dmin = _cvtsh_ss(dmin_bits);
        const uint8_t *scales = bp + 4;
        const uint8_t *qh     = bp + 16;
        const uint8_t *qs     = bp + 48;
        const std::size_t boff = static_cast<std::size_t>(b) * 256ULL;

        int is = 0;
        uint8_t u1 = 1U, u2 = 2U;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            gguf_get_scale_min_k4(is + 0, scales, sc, m);
            const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc));
            const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m));
            gguf_get_scale_min_k4(is + 1, scales, sc, m);
            const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc));
            const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m));

            const uint8_t *ql = qs + (j / 2);
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(u1));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(u2));
            const __m128i v16 = _mm_set1_epi8(16);

            for (int l = 0; l < 32; l += 8) {
                const __m128i q8  = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ql + l));
                const __m128i qhv = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qh + l));
                const __m128i h1  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhv, vu1), vu1), v16);
                const __m128i h2  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhv, vu2), vu2), v16);
                const __m128i lo  = _mm_add_epi8(_mm_and_si128(q8, mask_0f), h1);
                const __m128i hi  = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q8, 4), mask_0f), h2);

                const __m256 w1 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vm1);
                const __m256 w2 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vm2);

                for (int k = 0; k < B; ++k) {
                    const float *xk = xs[k] + boff + j + l;
                    acc0[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk),      acc0[k]);
                    acc1[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xk + 32), acc1[k]);
                }
            }
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    for (int k = 0; k < B; ++k) out_b[k] = hsum256_ps_qk(_mm256_add_ps(acc0[k], acc1[k]));
}

inline void vec_dot_q5_k_avx2_batch(
    const uint8_t *row_src, const float * const *xs, int B, int K, float *out_b) noexcept {
    if (B == 1) { out_b[0] = vec_dot_q5_k_avx2(row_src, xs[0], K); return; }
    if (B == 2) { vec_dot_q5_k_avx2_xB<2>(row_src, xs, K, out_b); return; }
    if (B == 3) { vec_dot_q5_k_avx2_xB<3>(row_src, xs, K, out_b); return; }
    vec_dot_q5_k_avx2_xB<4>(row_src, xs, K, out_b);
}

inline void gemv_ggml_avx2(const uint8_t *w_base, uint32_t ggml_type, const float *x, float *y, int M, int K, int num_threads) {
    if (ggml_type == 2)  { gemm_q4_0_vnni_batch(w_base, &x, 1, &y, M, K, num_threads); return; }
    if (ggml_type == 14) { gemv_q6_k_vnni(w_base, x, y, M, K, num_threads); return; }
    const std::size_t row_bytes = ggml_row_bytes(ggml_type, K);
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; ++m) {
        const uint8_t *rp = w_base + static_cast<std::size_t>(m) * row_bytes;
        if (ggml_type == 8) {
            y[m] = vec_dot_q8_0_avx2(rp, x, K);
        } else if (ggml_type == 12) {
            y[m] = vec_dot_q4_k_avx2(rp, x, K);
        } else if (ggml_type == 13) {
            y[m] = vec_dot_q5_k_avx2(rp, x, K);
        } else if (ggml_type == 0) {
            const float *fp = reinterpret_cast<const float *>(rp);
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(fp + k), _mm256_loadu_ps(x + k), acc);
            y[m] = hsum256_ps_qk(acc);
        } else {
            // Generic exact fallback for F16/BF16/Q5_1/IQ4_NL/IQ4_XS (used in Qwen4 HC/PLE/QSA small projections)
            std::vector<float> tmp(static_cast<std::size_t>(K));
            dequant_row_ggml(rp, ggml_type, tmp.data(), K);
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(tmp.data() + k), _mm256_loadu_ps(x + k), acc);
            y[m] = hsum256_ps_qk(acc);
        }
    }
}

} // namespace n100
