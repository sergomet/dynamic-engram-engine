#pragma once

#include "kernel_gguf_qk.hpp"
#include "memory_allocator.hpp"
#include "neon/neon_a2_tile256.hpp"
#include "ternary_reference.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "platform/simd.hpp"
#include <omp.h>
#include <vector>

namespace n100 {

// ============================================================================
// Block-256 Orthogonal FWHT (Normalized: H * H^T = I, 1/sqrt(256) = 1/16)
// Works uniformly on K = 2048 (8 x 256) AND K = 11008 (43 x 256, ffn_down)!
// ============================================================================
inline void fwht256_inplace(float *v) noexcept {
    // 8 stages of length-256 Walsh-Hadamard transform
    for (int len = 1; len < 256; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            if (len >= 8) {
                for (int j = 0; j < len; j += 8) {
                    const __m256 a = _mm256_loadu_ps(v + i + j);
                    const __m256 b = _mm256_loadu_ps(v + i + len + j);
                    _mm256_storeu_ps(v + i + j,       _mm256_add_ps(a, b));
                    _mm256_storeu_ps(v + i + len + j, _mm256_sub_ps(a, b));
                }
            } else {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + len + j];
                    v[i + j]       = a + b;
                    v[i + len + j] = a - b;
                }
            }
        }
    }
    const __m256 vnorm = _mm256_set1_ps(1.0f / 16.0f);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vnorm));
    }
}

// Deterministic Rademacher sign vector (+/-1) for block-256 randomized Hadamard rotation
inline void fill_rademacher_256(float *signs, uint64_t seed) noexcept {
    SplitMix64 rng(seed);
    for (int i = 0; i < 256; ++i) signs[i] = (rng.next() & 1ULL) ? 1.0f : -1.0f;
}

// ============================================================================
// K_tile = 256 A2-4L Matrix ({-3, -1, +1, +3}, 2.0625 bpw with per-256 fp16 scales)
// Layout per (row_blk rb in [0, M/16), group g in [0, K/256)):
//   - 32 bytes: fp16 alpha[16] (16 rows x 2 bytes, optimal least-squares scale for {-3,-1,+1,+3})
//   - 1024 bytes: 32 pairs x 32 bytes packed binary planes (lo nibble = W_lo, hi nibble = W_hi)
// Total per [16 x 256] tile = 1056 bytes (exact 32-byte alignment, 2.0625 bpw!).
// Fits ANY matrix where M % 16 == 0 and K % 256 == 0 (including ffn_down K=11008 = 43*256!).
// ============================================================================
struct A24LTile256Matrix {
    int M = 0;
    int K = 0;
    bool uses_fwht = false;
    uint64_t fwht_seed = 0;
    AlignedBuffer<uint8_t> data; // (M/16) * (K/256) * 1056 bytes

    static constexpr std::size_t TILE_BYTES = 32 + 1024; // 1056 bytes
    std::size_t byte_size() const noexcept { return data.byte_size(); }
};

// Prepared activation for K_tile = 256 A2-4L:
// Each 256-group has its own dynamic int8 scale x_scale[g] (in [-31, 31]), x_sum[g],
// and a 1.0 KiB BinaryPlaneLut8 (32 pairs x 32 bytes) -> 100% L1D-resident!
struct A24LTile256Activation {
    int K = 0;
    int n_groups = 0;
    AlignedBuffer<float>   x_scale; // [n_groups]
    AlignedBuffer<int32_t> x_bias;  // [n_groups] = 192 * 256 + 3 * x_sum[g]
    AlignedBuffer<uint8_t> luts;    // [n_groups * 1024] bytes
};

#if DEE_ARCH_ARM64
template <bool EIGHT_LEVEL>
inline void a2_gemm_neon_dispatch_(const uint8_t *w_base, int M, int K,
                                   const A24LTile256Activation *const *acts, int B, float *const *ys, int num_threads) {
    const uint8_t *luts[8];
    const float *xs[8];
    const int32_t *xb[8];
    for (int b = 0; b < B; ++b) {
        luts[b] = acts[b]->luts.data();
        xs[b] = acts[b]->x_scale.data();
        xb[b] = acts[b]->x_bias.data();
    }
    neon::a2_gemm<EIGHT_LEVEL>(w_base, M, K, luts, xs, xb, B, ys, num_threads);
}
#endif

inline void prepare_a2_4l_tile256_act(
    const float *x, int K, bool use_fwht, uint64_t fwht_seed, A24LTile256Activation &out,
    const float *inv_smooth = nullptr) {
    assert(K % 256 == 0);
    const int ng = K / 256;
    if (out.K != K) {
        out.K = K;
        out.n_groups = ng;
        out.x_scale = AlignedBuffer<float>(static_cast<std::size_t>(ng), false);
        out.x_bias  = AlignedBuffer<int32_t>(static_cast<std::size_t>(ng), false);
        out.luts    = AlignedBuffer<uint8_t>(static_cast<std::size_t>(ng) * 1024ULL, false);
    }

    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, fwht_seed);

    alignas(32) float buf[256];
    int8_t xq[256];

    for (int g = 0; g < ng; ++g) {
        const float *xg = x + static_cast<std::size_t>(g) * 256ULL;
        const float *isg = inv_smooth ? (inv_smooth + static_cast<std::size_t>(g) * 256ULL) : nullptr;
        if (use_fwht) {
            if (isg) {
                for (int i = 0; i < 256; i += 8) {
                    const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xg + i), _mm256_loadu_ps(isg + i));
                    _mm256_store_ps(buf + i, _mm256_mul_ps(v, _mm256_load_ps(rademacher + i)));
                }
            } else {
                for (int i = 0; i < 256; i += 8) {
                    _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(xg + i), _mm256_load_ps(rademacher + i)));
                }
            }
            fwht256_inplace(buf);
        } else if (isg) {
            for (int i = 0; i < 256; i += 8) {
                _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(xg + i), _mm256_loadu_ps(isg + i)));
            }
        } else {
            std::memcpy(buf, xg, 256 * sizeof(float));
        }

        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(buf[i]);
            if (a > amax) amax = a;
        }
        const float sc = (amax > 1e-12f) ? (amax / 31.0f) : 1.0f;
        const float inv_sc = (amax > 1e-12f) ? (31.0f / amax) : 0.0f;
        out.x_scale[g] = sc;

        int32_t x_sum = 0;
        for (int i = 0; i < 256; ++i) {
            int v = static_cast<int>(std::lrintf(buf[i] * inv_sc));
            if (v > 31) v = 31;
            if (v < -31) v = -31;
            xq[i] = static_cast<int8_t>(v);
            x_sum += v;
        }
        out.x_bias[g] = 192 * 256 + 3 * x_sum;

        // Build 1.0 KiB LUT8 (32 pairs x 32 bytes) for this 256-group
        uint8_t *lut_g = out.luts.data() + static_cast<std::size_t>(g) * 1024ULL;
        for (int p = 0; p < 32; ++p) {
            uint8_t *dst = lut_g + static_cast<std::size_t>(p) * 32ULL;
            for (int lane = 0; lane < 2; ++lane) {
                const int kb = p * 8 + lane * 4;
                const int x0 = xq[kb + 0], x1 = xq[kb + 1], x2 = xq[kb + 2], x3 = xq[kb + 3];
                // Gray-like direct 16 sums in [-124, 124] -> +128 in [4, 252]
                dst[lane * 16 +  0] = static_cast<uint8_t>(128);
                dst[lane * 16 +  1] = static_cast<uint8_t>(x0 + 128);
                dst[lane * 16 +  2] = static_cast<uint8_t>(x1 + 128);
                dst[lane * 16 +  3] = static_cast<uint8_t>(x0 + x1 + 128);
                dst[lane * 16 +  4] = static_cast<uint8_t>(x2 + 128);
                dst[lane * 16 +  5] = static_cast<uint8_t>(x0 + x2 + 128);
                dst[lane * 16 +  6] = static_cast<uint8_t>(x1 + x2 + 128);
                dst[lane * 16 +  7] = static_cast<uint8_t>(x0 + x1 + x2 + 128);
                dst[lane * 16 +  8] = static_cast<uint8_t>(x3 + 128);
                dst[lane * 16 +  9] = static_cast<uint8_t>(x0 + x3 + 128);
                dst[lane * 16 + 10] = static_cast<uint8_t>(x1 + x3 + 128);
                dst[lane * 16 + 11] = static_cast<uint8_t>(x0 + x1 + x3 + 128);
                dst[lane * 16 + 12] = static_cast<uint8_t>(x2 + x3 + 128);
                dst[lane * 16 + 13] = static_cast<uint8_t>(x0 + x2 + x3 + 128);
                dst[lane * 16 + 14] = static_cast<uint8_t>(x1 + x2 + x3 + 128);
                dst[lane * 16 + 15] = static_cast<uint8_t>(x0 + x1 + x2 + x3 + 128);
            }
        }
    }
}

// Quantize & pack an FP32 matrix [M, K] (or dequantized Q4_K/Q6_K rows) into A2-4L K_tile=256!
// Optimal 4-level uniform Gaussian threshold: t = 2 * 0.4979 * sigma = 0.9958 * sigma,
// followed by exact least-squares scale alpha = (w . q) / (q . q) for q in {-3, -1, +1, +3}.
inline void quantize_pack_a2_4l_row_block_16(
    const float *rows16, int K, bool use_fwht, const float *rademacher256, uint8_t *dst_rb_base) {
    const int ng = K / 256;
    alignas(32) float wbuf[256];
    uint8_t codes[16][256];

    for (int g = 0; g < ng; ++g) {
        uint8_t *tile = dst_rb_base + static_cast<std::size_t>(g) * A24LTile256Matrix::TILE_BYTES;
        uint16_t *scales_f16 = reinterpret_cast<uint16_t *>(tile);
        uint8_t  *planes     = tile + 32;

        for (int r = 0; r < 16; ++r) {
            const float *src = rows16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(K) + static_cast<std::size_t>(g) * 256ULL;
            if (use_fwht) {
                for (int i = 0; i < 256; ++i) wbuf[i] = src[i] * rademacher256[i];
                fwht256_inplace(wbuf);
            } else {
                std::memcpy(wbuf, src, 256 * sizeof(float));
            }

            double var_sum = 0.0;
            for (int i = 0; i < 256; ++i) var_sum += static_cast<double>(wbuf[i]) * static_cast<double>(wbuf[i]);
            const float sigma = static_cast<float>(std::sqrt(var_sum / 256.0));
            const float thr = 0.9958f * sigma;

            double num = 0.0, den = 0.0;
            for (int i = 0; i < 256; ++i) {
                const float wt = wbuf[i];
                uint8_t c = 0;
                float qv = 0.0f;
                if (wt >= 0.0f) {
                    if (wt >= thr) { c = 3U; qv =  3.0f; }
                    else           { c = 2U; qv =  1.0f; }
                } else {
                    if (-wt >= thr){ c = 0U; qv = -3.0f; }
                    else           { c = 1U; qv = -1.0f; }
                }
                codes[r][i] = c;
                num += static_cast<double>(wt) * static_cast<double>(qv);
                den += static_cast<double>(qv) * static_cast<double>(qv);
            }
            const float alpha = (den > 0.0) ? static_cast<float>(num / den) : 0.0f;
            scales_f16[r] = gguf_f32_to_f16(alpha);
        }

        // Pack 32 pairs x 32 bytes
        for (int p = 0; p < 32; ++p) {
            uint8_t *pair_dst = planes + static_cast<std::size_t>(p) * 32ULL;
            const int k0 = p * 8;
            const int k1 = k0 + 4;
            for (int r = 0; r < 16; ++r) {
                uint8_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t c0 = codes[r][k0 + b];
                    const uint8_t c1 = codes[r][k1 + b];
                    lo0 |= static_cast<uint8_t>((c0 & 1U) << b);
                    hi0 |= static_cast<uint8_t>(((c0 >> 1) & 1U) << b);
                    lo1 |= static_cast<uint8_t>((c1 & 1U) << b);
                    hi1 |= static_cast<uint8_t>(((c1 >> 1) & 1U) << b);
                }
                pair_dst[r]      = static_cast<uint8_t>((hi0 << 4) | lo0);
                pair_dst[16 + r] = static_cast<uint8_t>((hi1 << 4) | lo1);
            }
        }
    }
}

inline A24LTile256Matrix pack_a2_4l_tile256_from_f32(
    const float *W, int M, int K, bool use_fwht, uint64_t fwht_seed, int num_threads = 4) {
    assert(M % 16 == 0 && K % 256 == 0);
    A24LTile256Matrix out;
    out.M = M;
    out.K = K;
    out.uses_fwht = use_fwht;
    out.fwht_seed = fwht_seed;
    const std::size_t n_rb = static_cast<std::size_t>(M / 16);
    const std::size_t ng   = static_cast<std::size_t>(K / 256);
    out.data = AlignedBuffer<uint8_t>(n_rb * ng * A24LTile256Matrix::TILE_BYTES, true);

    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, fwht_seed);

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int rb = 0; rb < M / 16; ++rb) {
        const float *rows16 = W + static_cast<std::size_t>(rb * 16) * static_cast<std::size_t>(K);
        uint8_t *dst_rb = out.data.data() + static_cast<std::size_t>(rb) * ng * A24LTile256Matrix::TILE_BYTES;
        quantize_pack_a2_4l_row_block_16(rows16, K, use_fwht, rademacher, dst_rb);
    }
    return out;
}

// Convert directly from raw GGUF Q4_K or Q6_K tensor bytes -> A2-4L K_tile=256 (low peak RAM!)
// Optional smooth_scale[K]: multiplies W[:, k] *= smooth_scale[k] before FWHT & quantization (SmoothQuant/AWQ!)
inline A24LTile256Matrix pack_a2_4l_tile256_from_gguf(
    const uint8_t *raw_gguf, uint32_t ggml_type, int M, int K, bool use_fwht, uint64_t fwht_seed,
    int num_threads = 4, const float *smooth_scale = nullptr) {
    assert(M % 16 == 0 && K % 256 == 0);
    A24LTile256Matrix out;
    out.M = M;
    out.K = K;
    out.uses_fwht = use_fwht;
    out.fwht_seed = fwht_seed;
    const std::size_t n_rb = static_cast<std::size_t>(M / 16);
    const std::size_t ng   = static_cast<std::size_t>(K / 256);
    const std::size_t src_row_bytes = ggml_row_bytes(ggml_type, K);
    out.data = AlignedBuffer<uint8_t>(n_rb * ng * A24LTile256Matrix::TILE_BYTES, true);

    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, fwht_seed);

    #pragma omp parallel num_threads(num_threads)
    {
        std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
        #pragma omp for schedule(static)
        for (int rb = 0; rb < M / 16; ++rb) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t *src = raw_gguf + static_cast<std::size_t>(rb * 16 + r) * src_row_bytes;
                float *dst = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
                dequant_row_ggml(src, ggml_type, dst, K);
                if (smooth_scale) {
                    for (int k = 0; k < K; ++k) dst[k] *= smooth_scale[k];
                }
            }
            uint8_t *dst_rb = out.data.data() + static_cast<std::size_t>(rb) * ng * A24LTile256Matrix::TILE_BYTES;
            quantize_pack_a2_4l_row_block_16(rows16.data(), K, use_fwht, rademacher, dst_rb);
        }
    }
    return out;
}

// Multiplication-free AVX2+F16C A2-4L K_tile=256 GEMV (zero-copy raw pointer entry for mmap / O_DIRECT)!
// Processes 2 row-blocks (32 rows) together per thread step to reuse each 1.0 KiB group LUT 2x!
inline void gemv_a2_4l_tile256_raw(
    const uint8_t *w_base, int M, int K, const A24LTile256Activation &act, float *y, int num_threads) {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) {
        const A24LTile256Activation *a = &act;
        a2_gemm_neon_dispatch_<false>(w_base, M, K, &a, 1, &y, num_threads);
        return;
    }
#endif
    const int n_rb = M / 16;
    const int ng   = K / 256;
    const uint8_t *lut_base = act.luts.data();
    const float   *xs_base  = act.x_scale.data();
    const int32_t *xb_base  = act.x_bias.data();
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * A24LTile256Matrix::TILE_BYTES;

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
    for (int rb = 0; rb < n_rb; rb += 2) {
        const bool has_second = (rb + 1) < n_rb;
        const uint8_t *rb0 = w_base + static_cast<std::size_t>(rb) * rb_stride;
        if (rb + 1 < n_rb) {
            _mm_prefetch(reinterpret_cast<const char *>(rb0 + rb_stride), _MM_HINT_T0);
        }
        const uint8_t *rb1 = has_second ? (w_base + static_cast<std::size_t>(rb + 1) * rb_stride) : rb0;

        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i zero    = _mm256_setzero_si256();

        __m256 f32_00 = _mm256_setzero_ps(), f32_01 = _mm256_setzero_ps();
        __m256 f32_10 = _mm256_setzero_ps(), f32_11 = _mm256_setzero_ps();

        for (int g = 0; g < ng; ++g) {
            const uint8_t *t0 = rb0 + static_cast<std::size_t>(g) * A24LTile256Matrix::TILE_BYTES;
            const uint8_t *t1 = rb1 + static_cast<std::size_t>(g) * A24LTile256Matrix::TILE_BYTES;
            const uint8_t *p0 = t0 + 32;
            const uint8_t *p1 = t1 + 32;
            const uint8_t *lg = lut_base + static_cast<std::size_t>(g) * 1024ULL;

            __m256i a16_00 = _mm256_setzero_si256(), a16_01 = _mm256_setzero_si256();
            __m256i a16_10 = _mm256_setzero_si256(), a16_11 = _mm256_setzero_si256();

            // 32 pairs = 256 weights -> max 32 * 765 = 24,480 < 32,767 (dual-port vpaddw fastest on Gracemont B=1!)
            for (int p = 0; p < 32; ++p) {
                const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lg + static_cast<std::size_t>(p) * 32ULL));

                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(p0 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i l0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w0, mask_0f));
                const __m256i h0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
                const __m256i h0_lo = _mm256_unpacklo_epi8(h0_u8, zero);
                const __m256i h0_hi = _mm256_unpackhi_epi8(h0_u8, zero);
                a16_00 = _mm256_add_epi16(a16_00, _mm256_add_epi16(_mm256_add_epi16(h0_lo, h0_lo), _mm256_unpacklo_epi8(l0_u8, zero)));
                a16_01 = _mm256_add_epi16(a16_01, _mm256_add_epi16(_mm256_add_epi16(h0_hi, h0_hi), _mm256_unpackhi_epi8(l0_u8, zero)));

                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(p1 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i l1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w1, mask_0f));
                const __m256i h1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
                const __m256i h1_lo = _mm256_unpacklo_epi8(h1_u8, zero);
                const __m256i h1_hi = _mm256_unpackhi_epi8(h1_u8, zero);
                a16_10 = _mm256_add_epi16(a16_10, _mm256_add_epi16(_mm256_add_epi16(h1_lo, h1_lo), _mm256_unpacklo_epi8(l1_u8, zero)));
                a16_11 = _mm256_add_epi16(a16_11, _mm256_add_epi16(_mm256_add_epi16(h1_hi, h1_hi), _mm256_unpackhi_epi8(l1_u8, zero)));
            }

            const __m256i vbias = _mm256_set1_epi32(xb_base[g]);
            const __m256  vxs   = _mm256_set1_ps(xs_base[g]);

            const __m256i d00 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_00)),
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_00, 1))), 1), vbias);
            const __m256i d01 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_01)),
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_01, 1))), 1), vbias);

            const __m256 ws00 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0))), vxs);
            const __m256 ws01 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0 + 16))), vxs);
            f32_00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d00), ws00, f32_00);
            f32_01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d01), ws01, f32_01);

            if (has_second) {
                const __m256i d10 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_10)),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_10, 1))), 1), vbias);
                const __m256i d11 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_11)),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_11, 1))), 1), vbias);

                const __m256 ws10 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t1))), vxs);
                const __m256 ws11 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t1 + 16))), vxs);
                f32_10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d10), ws10, f32_10);
                f32_11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d11), ws11, f32_11);
            }
        }

        _mm256_storeu_ps(y + rb * 16,     f32_00);
        _mm256_storeu_ps(y + rb * 16 + 8, f32_01);
        if (has_second) {
            _mm256_storeu_ps(y + (rb + 1) * 16,     f32_10);
            _mm256_storeu_ps(y + (rb + 1) * 16 + 8, f32_11);
        }
    }
}

inline void gemv_a2_4l_tile256(
    const A24LTile256Matrix &W, const A24LTile256Activation &act, float *y, int num_threads) {
    gemv_a2_4l_tile256_raw(W.data.data(), W.M, W.K, act, y, num_threads);
}

// ============================================================================
// K_tile = 256 A2-8L Matrix (3-Bit 8-Level {-7,-5,-3,-1,+1,+3,+5,+7}, 3.0625 bpw!)
// Exact linear 3-plane decomposition: q = 2*(4*W_b2 + 2*W_b1 + W_b0) - 7
// Reuses the EXACT SAME 1.0 KiB/group BinaryPlaneLut8 (vpshufb, zero multiplications!)
// Layout per [16 x 256] tile = 1568 bytes (32-byte aligned):
//   - 32 bytes: fp16 alpha[16]
//   - 1024 bytes: planes_01 (32 pairs x 32 B: lo nibble = b0, hi nibble = b1)
//   - 512 bytes:  plane_2   (32 pairs x 16 B: lo nibble = b2 for lane0, hi nibble = b2 for lane1)
// Upgrades single-layer SNR from ~9.3 dB (2-bit) to ~14.6 dB (3-bit) while staying 36% smaller than Q4_K_M!
// ============================================================================
struct A28LTile256Matrix {
    int M = 0;
    int K = 0;
    bool uses_fwht = false;
    uint64_t fwht_seed = 0;
    AlignedBuffer<uint8_t> data;

    static constexpr std::size_t TILE_BYTES = 32 + 1024 + 512; // 1568 bytes (exact 32B aligned!)
    std::size_t byte_size() const noexcept { return data.byte_size(); }
};

inline void quantize_pack_a2_8l_row_block_16(
    const float *rows16, int K, bool use_fwht, const float *rademacher256, uint8_t *dst_rb_base) {
    const int ng = K / 256;
    alignas(32) float wbuf[256];
    uint8_t codes[16][256];

    for (int g = 0; g < ng; ++g) {
        uint8_t *tile = dst_rb_base + static_cast<std::size_t>(g) * A28LTile256Matrix::TILE_BYTES;
        uint16_t *scales_f16 = reinterpret_cast<uint16_t *>(tile);
        uint8_t  *planes_01  = tile + 32;
        uint8_t  *plane_2    = tile + 32 + 1024;

        for (int r = 0; r < 16; ++r) {
            const float *src = rows16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(K) + static_cast<std::size_t>(g) * 256ULL;
            if (use_fwht) {
                for (int i = 0; i < 256; ++i) wbuf[i] = src[i] * rademacher256[i];
                fwht256_inplace(wbuf);
            } else {
                std::memcpy(wbuf, src, 256 * sizeof(float));
            }

            double var_sum = 0.0;
            for (int i = 0; i < 256; ++i) var_sum += static_cast<double>(wbuf[i]) * static_cast<double>(wbuf[i]);
            const float sigma = static_cast<float>(std::sqrt(var_sum / 256.0));
            const float delta = 0.2930f * sigma; // optimal uniform 8-level N(0,1) step
            const float inv_2d = (delta > 1e-12f) ? (0.5f / delta) : 0.0f;

            double num = 0.0, den = 0.0;
            for (int i = 0; i < 256; ++i) {
                const float wt = wbuf[i];
                int idx = static_cast<int>(std::floor(wt * inv_2d)) + 4;
                if (idx < 0) idx = 0;
                if (idx > 7) idx = 7;
                codes[r][i] = static_cast<uint8_t>(idx);
                const float qv = static_cast<float>(2 * idx - 7);
                num += static_cast<double>(wt) * static_cast<double>(qv);
                den += static_cast<double>(qv) * static_cast<double>(qv);
            }
            const float alpha = (den > 0.0) ? static_cast<float>(num / den) : 0.0f;
            scales_f16[r] = gguf_f32_to_f16(alpha);
        }

        for (int p = 0; p < 32; ++p) {
            uint8_t *p01 = planes_01 + static_cast<std::size_t>(p) * 32ULL;
            uint8_t *p2  = plane_2   + static_cast<std::size_t>(p) * 16ULL;
            const int k0 = p * 8;
            const int k1 = k0 + 4;
            for (int r = 0; r < 16; ++r) {
                uint8_t b0_0 = 0, b1_0 = 0, b2_0 = 0;
                uint8_t b0_1 = 0, b1_1 = 0, b2_1 = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t c0 = codes[r][k0 + b];
                    const uint8_t c1 = codes[r][k1 + b];
                    b0_0 |= static_cast<uint8_t>((c0 & 1U) << b);
                    b1_0 |= static_cast<uint8_t>(((c0 >> 1) & 1U) << b);
                    b2_0 |= static_cast<uint8_t>(((c0 >> 2) & 1U) << b);
                    b0_1 |= static_cast<uint8_t>((c1 & 1U) << b);
                    b1_1 |= static_cast<uint8_t>(((c1 >> 1) & 1U) << b);
                    b2_1 |= static_cast<uint8_t>(((c1 >> 2) & 1U) << b);
                }
                p01[r]      = static_cast<uint8_t>((b1_0 << 4) | b0_0);
                p01[16 + r] = static_cast<uint8_t>((b1_1 << 4) | b0_1);
                p2[r]       = static_cast<uint8_t>((b2_1 << 4) | b2_0);
            }
        }
    }
}

inline A28LTile256Matrix pack_a2_8l_tile256_from_f32(
    const float *W, int M, int K, bool use_fwht, uint64_t fwht_seed, int num_threads = 4) {
    assert(M % 16 == 0 && K % 256 == 0);
    A28LTile256Matrix out;
    out.M = M; out.K = K; out.uses_fwht = use_fwht; out.fwht_seed = fwht_seed;
    const std::size_t n_rb = static_cast<std::size_t>(M / 16);
    const std::size_t ng   = static_cast<std::size_t>(K / 256);
    out.data = AlignedBuffer<uint8_t>(n_rb * ng * A28LTile256Matrix::TILE_BYTES, true);
    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, fwht_seed);

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int rb = 0; rb < M / 16; ++rb) {
        const float *rows16 = W + static_cast<std::size_t>(rb * 16) * static_cast<std::size_t>(K);
        uint8_t *dst_rb = out.data.data() + static_cast<std::size_t>(rb) * ng * A28LTile256Matrix::TILE_BYTES;
        quantize_pack_a2_8l_row_block_16(rows16, K, use_fwht, rademacher, dst_rb);
    }
    return out;
}

inline A28LTile256Matrix pack_a2_8l_tile256_from_gguf(
    const uint8_t *raw_gguf, uint32_t ggml_type, int M, int K, bool use_fwht, uint64_t fwht_seed,
    int num_threads = 4, const float *smooth_scale = nullptr) {
    assert(M % 16 == 0 && K % 256 == 0);
    A28LTile256Matrix out;
    out.M = M; out.K = K; out.uses_fwht = use_fwht; out.fwht_seed = fwht_seed;
    const std::size_t n_rb = static_cast<std::size_t>(M / 16);
    const std::size_t ng   = static_cast<std::size_t>(K / 256);
    const std::size_t src_row_bytes = ggml_row_bytes(ggml_type, K);
    out.data = AlignedBuffer<uint8_t>(n_rb * ng * A28LTile256Matrix::TILE_BYTES, true);
    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, fwht_seed);

    #pragma omp parallel num_threads(num_threads)
    {
        std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
        #pragma omp for schedule(static)
        for (int rb = 0; rb < M / 16; ++rb) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t *src = raw_gguf + static_cast<std::size_t>(rb * 16 + r) * src_row_bytes;
                float *dst = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
                dequant_row_ggml(src, ggml_type, dst, K);
                if (smooth_scale) {
                    for (int k = 0; k < K; ++k) dst[k] *= smooth_scale[k];
                }
            }
            uint8_t *dst_rb = out.data.data() + static_cast<std::size_t>(rb) * ng * A28LTile256Matrix::TILE_BYTES;
            quantize_pack_a2_8l_row_block_16(rows16.data(), K, use_fwht, rademacher, dst_rb);
        }
    }
    return out;
}

inline void gemv_a2_8l_tile256_one_rb(
    const uint8_t *w_base, int rb, int n_rb, int K, const A24LTile256Activation &act, float *y) noexcept {
    const int ng = K / 256;
    const uint8_t *lut_base = act.luts.data();
    const float   *xs_base  = act.x_scale.data();
    const int32_t *xb_base  = act.x_bias.data();
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * A28LTile256Matrix::TILE_BYTES;

    const uint8_t *rb0 = w_base + static_cast<std::size_t>(rb) * rb_stride;
    if (rb + 1 < n_rb) _mm_prefetch(reinterpret_cast<const char *>(rb0 + rb_stride), _MM_HINT_T0);
    if (rb + 2 < n_rb) _mm_prefetch(reinterpret_cast<const char *>(rb0 + 2 * rb_stride), _MM_HINT_T1);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    __m256 f32_00 = _mm256_setzero_ps(), f32_01 = _mm256_setzero_ps();

    for (int g = 0; g < ng; ++g) {
        const uint8_t *t0  = rb0 + static_cast<std::size_t>(g) * A28LTile256Matrix::TILE_BYTES;
        const uint8_t *p01 = t0 + 32;
        const uint8_t *p2  = t0 + 32 + 1024;
        const uint8_t *lg  = lut_base + static_cast<std::size_t>(g) * 1024ULL;

        // Dual-port vpaddw (P0+P1) on Gracemont B=1; defer shifts outside p-loop for u1/u2!
        __m256i u0_00 = _mm256_setzero_si256(), u0_01 = _mm256_setzero_si256();
        __m256i u1_00 = _mm256_setzero_si256(), u1_01 = _mm256_setzero_si256();
        __m256i u2_00 = _mm256_setzero_si256(), u2_01 = _mm256_setzero_si256();

        for (int p = 0; p < 32; ++p) {
            const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lg + static_cast<std::size_t>(p) * 32ULL));
            const __m256i w01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(p01 + static_cast<std::size_t>(p) * 32ULL));
            const __m128i w2p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + static_cast<std::size_t>(p) * 16ULL));
            const __m256i idx_b2 = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(w2p, 4), mask_0f_128),
                _mm_and_si128(w2p, mask_0f_128));

            const __m256i v0 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w01, mask_0f));
            const __m256i v1 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w01, 4), mask_0f));
            const __m256i v2 = _mm256_shuffle_epi8(lv, idx_b2);

            u0_00 = _mm256_add_epi16(u0_00, _mm256_unpacklo_epi8(v0, zero));
            u0_01 = _mm256_add_epi16(u0_01, _mm256_unpackhi_epi8(v0, zero));
            u1_00 = _mm256_add_epi16(u1_00, _mm256_unpacklo_epi8(v1, zero));
            u1_01 = _mm256_add_epi16(u1_01, _mm256_unpackhi_epi8(v1, zero));
            u2_00 = _mm256_add_epi16(u2_00, _mm256_unpacklo_epi8(v2, zero));
            u2_01 = _mm256_add_epi16(u2_01, _mm256_unpackhi_epi8(v2, zero));
        }
        const __m256i u16_00 = _mm256_add_epi16(u0_00, _mm256_add_epi16(_mm256_slli_epi16(u1_00, 1), _mm256_slli_epi16(u2_00, 2)));
        const __m256i u16_01 = _mm256_add_epi16(u0_01, _mm256_add_epi16(_mm256_slli_epi16(u1_01, 1), _mm256_slli_epi16(u2_01, 2)));

        const int32_t x_sum = (xb_base[g] - 192 * 256) / 3;
        const __m256i vbias = _mm256_set1_epi32(114688 + 7 * x_sum);
        const __m256  vxs   = _mm256_set1_ps(xs_base[g]);

        const __m256i d00 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u16_00)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u16_00, 1))), 1), vbias);
        const __m256i d01 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u16_01)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u16_01, 1))), 1), vbias);

        const __m256 ws00 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0))), vxs);
        const __m256 ws01 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0 + 16))), vxs);
        f32_00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d00), ws00, f32_00);
        f32_01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d01), ws01, f32_01);
    }

    _mm256_storeu_ps(y + rb * 16,     f32_00);
    _mm256_storeu_ps(y + rb * 16 + 8, f32_01);
}

inline void gemv_a2_8l_tile256_raw(
    const uint8_t *w_base, int M, int K, const A24LTile256Activation &act, float *y, int num_threads) {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) {
        const A24LTile256Activation *a = &act;
        a2_gemm_neon_dispatch_<true>(w_base, M, K, &a, 1, &y, num_threads);
        return;
    }
#endif
    const int n_rb = M / 16;
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
    for (int rb = 0; rb < n_rb; ++rb) {
        gemv_a2_8l_tile256_one_rb(w_base, rb, n_rb, K, act, y);
    }
}

inline void gemv_a2_8l_tile256(
    const A28LTile256Matrix &W, const A24LTile256Activation &act, float *y, int num_threads) {
    gemv_a2_8l_tile256_raw(W.data.data(), W.M, W.K, act, y, num_threads);
}

// ============================================================================
// Multi-Token Batched GEMM (B = 1..4) for A2-4L & A2-8L K_tile=256!
// Loads every packed weight byte from DDR4 ONCE and reuses it across B tokens
// (B x 1 KiB LUTs = 4 KiB << 32 KiB L1D) -> slashes DDR4 bandwidth up to 4x!
// ============================================================================
template <int B>
inline void gemm_a2_4l_tile256_batch_tmpl(
    const uint8_t *w_base, int M, int K,
    const A24LTile256Activation *const *acts, float *const *ys, int num_threads) {
    const int n_rb = M / 16;
    const int ng   = K / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * A24LTile256Matrix::TILE_BYTES;

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
    for (int rb = 0; rb < n_rb; ++rb) {
        const uint8_t *rb0 = w_base + static_cast<std::size_t>(rb) * rb_stride;
        if (rb + 1 < n_rb) _mm_prefetch(reinterpret_cast<const char *>(rb0 + rb_stride), _MM_HINT_T0);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i w12     = _mm256_set1_epi16(0x0201);

        __m256 f0[B], f1[B];
        for (int b = 0; b < B; ++b) { f0[b] = _mm256_setzero_ps(); f1[b] = _mm256_setzero_ps(); }

        for (int g = 0; g < ng; ++g) {
            const uint8_t *t0 = rb0 + static_cast<std::size_t>(g) * A24LTile256Matrix::TILE_BYTES;
            const uint8_t *p0 = t0 + 32;
            const uint8_t *lg[B];
            for (int b = 0; b < B; ++b) lg[b] = acts[b]->luts.data() + static_cast<std::size_t>(g) * 1024ULL;

            __m256i a0[B], a1[B];
            for (int b = 0; b < B; ++b) { a0[b] = _mm256_setzero_si256(); a1[b] = _mm256_setzero_si256(); }

            for (int p = 0; p < 32; ++p) {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(p0 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i idx_lo = _mm256_and_si256(w0, mask_0f);
                const __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
                for (int b = 0; b < B; ++b) {
                    const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lg[b] + static_cast<std::size_t>(p) * 32ULL));
                    const __m256i l_u8 = _mm256_shuffle_epi8(lv, idx_lo);
                    const __m256i h_u8 = _mm256_shuffle_epi8(lv, idx_hi);
                    a0[b] = _mm256_add_epi16(a0[b], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(l_u8, h_u8), w12));
                    a1[b] = _mm256_add_epi16(a1[b], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(l_u8, h_u8), w12));
                }
            }

            const __m256 w_s0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0)));
            const __m256 w_s1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0 + 16)));
            for (int b = 0; b < B; ++b) {
                const __m256i vbias = _mm256_set1_epi32(acts[b]->x_bias[g]);
                const __m256  vxs   = _mm256_set1_ps(acts[b]->x_scale[g]);
                const __m256i d0 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0[b])),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0[b], 1))), 1), vbias);
                const __m256i d1 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1[b])),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1[b], 1))), 1), vbias);
                f0[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(w_s0, vxs), f0[b]);
                f1[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps(w_s1, vxs), f1[b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            _mm256_storeu_ps(ys[b] + rb * 16,     f0[b]);
            _mm256_storeu_ps(ys[b] + rb * 16 + 8, f1[b]);
        }
    }
}

inline void gemm_a2_4l_tile256_batch_ptrs(
    const uint8_t *w_base, int M, int K,
    const A24LTile256Activation *const *acts, int B, float *const *ys, int num_threads) {
    assert(B >= 1 && B <= 8);
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { a2_gemm_neon_dispatch_<false>(w_base, M, K, acts, B, ys, num_threads); return; }
#endif
    switch (B) {
        case 1: gemv_a2_4l_tile256_raw(w_base, M, K, *acts[0], ys[0], num_threads); break;
        case 2: gemm_a2_4l_tile256_batch_tmpl<2>(w_base, M, K, acts, ys, num_threads); break;
        case 3: gemm_a2_4l_tile256_batch_tmpl<3>(w_base, M, K, acts, ys, num_threads); break;
        case 4: gemm_a2_4l_tile256_batch_tmpl<4>(w_base, M, K, acts, ys, num_threads); break;
        case 5: gemm_a2_4l_tile256_batch_tmpl<5>(w_base, M, K, acts, ys, num_threads); break;
        case 6: gemm_a2_4l_tile256_batch_tmpl<6>(w_base, M, K, acts, ys, num_threads); break;
        case 7: gemm_a2_4l_tile256_batch_tmpl<7>(w_base, M, K, acts, ys, num_threads); break;
        case 8: gemm_a2_4l_tile256_batch_tmpl<8>(w_base, M, K, acts, ys, num_threads); break;
        default: break;
    }
}

inline void gemm_a2_4l_tile256_batch_raw(
    const uint8_t *w_base, int M, int K,
    const A24LTile256Activation *acts, int B, float *const *ys, int num_threads) {
    const A24LTile256Activation *ptrs[8];
    for (int b = 0; b < B; ++b) ptrs[b] = &acts[b];
    gemm_a2_4l_tile256_batch_ptrs(w_base, M, K, ptrs, B, ys, num_threads);
}

template <int B>
inline void gemm_a2_8l_tile256_batch_tmpl(
    const uint8_t *w_base, int M, int K,
    const A24LTile256Activation *const *acts, float *const *ys, int num_threads) {
    const int n_rb = M / 16;
    const int ng   = K / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * A28LTile256Matrix::TILE_BYTES;

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
    for (int rb = 0; rb < n_rb; ++rb) {
        const uint8_t *rb0 = w_base + static_cast<std::size_t>(rb) * rb_stride;
        if (rb + 1 < n_rb) _mm_prefetch(reinterpret_cast<const char *>(rb0 + rb_stride), _MM_HINT_T0);
        const __m256i mask_0f     = _mm256_set1_epi8(0x0F);
        const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
        const __m256i zero        = _mm256_setzero_si256();
        const __m256i w12         = _mm256_set1_epi16(0x0201);

        __m256 f0[B], f1[B];
        for (int b = 0; b < B; ++b) { f0[b] = _mm256_setzero_ps(); f1[b] = _mm256_setzero_ps(); }

        for (int g = 0; g < ng; ++g) {
            const uint8_t *t0  = rb0 + static_cast<std::size_t>(g) * A28LTile256Matrix::TILE_BYTES;
            const uint8_t *p01 = t0 + 32;
            const uint8_t *p2  = t0 + 32 + 1024;
            const uint8_t *lg[B];
            for (int b = 0; b < B; ++b) lg[b] = acts[b]->luts.data() + static_cast<std::size_t>(g) * 1024ULL;

            __m256i u0[B], u1[B];
            for (int b = 0; b < B; ++b) { u0[b] = _mm256_setzero_si256(); u1[b] = _mm256_setzero_si256(); }

            for (int p = 0; p < 32; ++p) {
                const __m256i w01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(p01 + static_cast<std::size_t>(p) * 32ULL));
                const __m128i w2p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + static_cast<std::size_t>(p) * 16ULL));
                const __m256i idx_b0 = _mm256_and_si256(w01, mask_0f);
                const __m256i idx_b1 = _mm256_and_si256(_mm256_srli_epi16(w01, 4), mask_0f);
                const __m256i idx_b2 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(w2p, 4), mask_0f_128),
                    _mm_and_si128(w2p, mask_0f_128));

                for (int b = 0; b < B; ++b) {
                    const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lg[b] + static_cast<std::size_t>(p) * 32ULL));
                    const __m256i v0 = _mm256_shuffle_epi8(lv, idx_b0);
                    const __m256i v1 = _mm256_shuffle_epi8(lv, idx_b1);
                    const __m256i v2 = _mm256_shuffle_epi8(lv, idx_b2);
                    u0[b] = _mm256_add_epi16(u0[b], _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_unpacklo_epi8(v0, v1), w12),
                        _mm256_slli_epi16(_mm256_unpacklo_epi8(v2, zero), 2)));
                    u1[b] = _mm256_add_epi16(u1[b], _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_unpackhi_epi8(v0, v1), w12),
                        _mm256_slli_epi16(_mm256_unpackhi_epi8(v2, zero), 2)));
                }
            }

            const __m256 w_s0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0)));
            const __m256 w_s1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0 + 16)));
            for (int b = 0; b < B; ++b) {
                const int32_t x_sum = (acts[b]->x_bias[g] - 192 * 256) / 3;
                const __m256i vbias = _mm256_set1_epi32(114688 + 7 * x_sum);
                const __m256  vxs   = _mm256_set1_ps(acts[b]->x_scale[g]);
                const __m256i d0 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u0[b])),
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u0[b], 1))), 1), vbias);
                const __m256i d1 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u1[b])),
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u1[b], 1))), 1), vbias);
                f0[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(w_s0, vxs), f0[b]);
                f1[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps(w_s1, vxs), f1[b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            _mm256_storeu_ps(ys[b] + rb * 16,     f0[b]);
            _mm256_storeu_ps(ys[b] + rb * 16 + 8, f1[b]);
        }
    }
}

inline void gemm_a2_8l_tile256_batch_ptrs(
    const uint8_t *w_base, int M, int K,
    const A24LTile256Activation *const *acts, int B, float *const *ys, int num_threads) {
    assert(B >= 1 && B <= 8);
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { a2_gemm_neon_dispatch_<true>(w_base, M, K, acts, B, ys, num_threads); return; }
#endif
    switch (B) {
        case 1: gemv_a2_8l_tile256_raw(w_base, M, K, *acts[0], ys[0], num_threads); break;
        case 2: gemm_a2_8l_tile256_batch_tmpl<2>(w_base, M, K, acts, ys, num_threads); break;
        case 3: gemm_a2_8l_tile256_batch_tmpl<3>(w_base, M, K, acts, ys, num_threads); break;
        case 4: gemm_a2_8l_tile256_batch_tmpl<4>(w_base, M, K, acts, ys, num_threads); break;
        case 5: gemm_a2_8l_tile256_batch_tmpl<5>(w_base, M, K, acts, ys, num_threads); break;
        case 6: gemm_a2_8l_tile256_batch_tmpl<6>(w_base, M, K, acts, ys, num_threads); break;
        case 7: gemm_a2_8l_tile256_batch_tmpl<7>(w_base, M, K, acts, ys, num_threads); break;
        case 8: gemm_a2_8l_tile256_batch_tmpl<8>(w_base, M, K, acts, ys, num_threads); break;
        default: break;
    }
}

inline void gemm_a2_8l_tile256_batch_raw(
    const uint8_t *w_base, int M, int K,
    const A24LTile256Activation *acts, int B, float *const *ys, int num_threads) {
    const A24LTile256Activation *ptrs[8];
    for (int b = 0; b < B; ++b) ptrs[b] = &acts[b];
    gemm_a2_8l_tile256_batch_ptrs(w_base, M, K, ptrs, B, ys, num_threads);
}

} // namespace n100
