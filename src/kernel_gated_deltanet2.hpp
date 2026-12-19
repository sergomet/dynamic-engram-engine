#pragma once

#include "memory_allocator.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "platform/simd.hpp"
#include <omp.h>

namespace n100 {

// ============================================================================
// Gated DeltaNet-2 (2026) Recurrence Kernel for Intel N100 (AVX2 + FMA3 + F16C)
//
// Channel-wise associative memory update per head (S in R^{DV x DK}, DV=DK=128):
//   r_t[i]     = gamma_t[i] * dot(S_{t-1}[i, :], k_t)
//   delta_t[i] = w_t[i] * v_t[i] - b_t[i] * r_t[i]
//   S_t[i, j]  = gamma_t[i] * S_{t-1}[i, j] + delta_t[i] * k_t[j]
//   o_t[i]     = dot(S_t[i, :], q_t)
//
// Constant O(1) memory regardless of sequence length:
//   24 linear layers x 16 heads x (128 x 128) FP16 = 12.00 MiB total RAM!
// ============================================================================

inline float dn_hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Exact scalar FP32 reference for one head (DV x DK)
inline void gated_deltanet2_head_ref_fp32(
    float *S,             // [DV, DK] updated in-place
    const float *q,       // [DK]
    const float *k,       // [DK]
    const float *v,       // [DV]
    const float *gamma,   // [DV] channel-wise decay
    const float *b_erase, // [DV] channel-wise erase gate
    const float *w_write, // [DV] channel-wise write gate
    float *out,           // [DV]
    int DV = 128,
    int DK = 128) {
    for (int i = 0; i < DV; ++i) {
        float *row = S + static_cast<std::size_t>(i) * static_cast<std::size_t>(DK);
        float raw_r = 0.0f;
        for (int j = 0; j < DK; ++j) raw_r += row[j] * k[j];
        const float gi = gamma[i];
        const float r_i = gi * raw_r;
        const float delta_i = w_write[i] * v[i] - b_erase[i] * r_i;

        float o_i = 0.0f;
        for (int j = 0; j < DK; ++j) {
            const float s_new = gi * row[j] + delta_i * k[j];
            row[j] = s_new;
            o_i += s_new * q[j];
        }
        out[i] = o_i;
    }
}

// Fused AVX2 + FMA3 FP32 kernel for one head (DK = 128, DV = 128).
// Single DDR4 read + single DDR4 write per row (512-byte row stays 100% hot in L1D between Pass 1 & Pass 2).
inline void gated_deltanet2_head_avx2_fp32(
    float * __restrict S,
    const float * __restrict q,
    const float * __restrict k,
    const float * __restrict v,
    const float * __restrict gamma,
    const float * __restrict b_erase,
    const float * __restrict w_write,
    float * __restrict out) {
    constexpr int DV = 128;
    constexpr int DK = 128;

    for (int i = 0; i < DV; ++i) {
        float *row = S + static_cast<std::size_t>(i) * DK;

        // Pass 1: associative retrieval raw_r = dot(S[i, :], k) (4 independent FMA pipes)
        __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
        __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
        for (int j = 0; j < DK; j += 32) {
            r0 = _mm256_fmadd_ps(_mm256_load_ps(row + j + 0),  _mm256_load_ps(k + j + 0),  r0);
            r1 = _mm256_fmadd_ps(_mm256_load_ps(row + j + 8),  _mm256_load_ps(k + j + 8),  r1);
            r2 = _mm256_fmadd_ps(_mm256_load_ps(row + j + 16), _mm256_load_ps(k + j + 16), r2);
            r3 = _mm256_fmadd_ps(_mm256_load_ps(row + j + 24), _mm256_load_ps(k + j + 24), r3);
        }
        const float raw_r = dn_hsum256_ps(_mm256_add_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(r2, r3)));
        const float gi = gamma[i];
        const float delta_i = w_write[i] * v[i] - b_erase[i] * (gi * raw_r);

        const __m256 vg = _mm256_set1_ps(gi);
        const __m256 vd = _mm256_set1_ps(delta_i);

        // Pass 2 (row is hot in L1D!): fused state update S_new = g*S + delta*k AND readout o_i = dot(S_new, q)
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
        __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
        for (int j = 0; j < DK; j += 32) {
            const __m256 s0 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 0),  _mm256_mul_ps(vg, _mm256_load_ps(row + j + 0)));
            const __m256 s1 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 8),  _mm256_mul_ps(vg, _mm256_load_ps(row + j + 8)));
            const __m256 s2 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 16), _mm256_mul_ps(vg, _mm256_load_ps(row + j + 16)));
            const __m256 s3 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 24), _mm256_mul_ps(vg, _mm256_load_ps(row + j + 24)));

            _mm256_store_ps(row + j + 0,  s0);
            _mm256_store_ps(row + j + 8,  s1);
            _mm256_store_ps(row + j + 16, s2);
            _mm256_store_ps(row + j + 24, s3);

            o0 = _mm256_fmadd_ps(s0, _mm256_load_ps(q + j + 0),  o0);
            o1 = _mm256_fmadd_ps(s1, _mm256_load_ps(q + j + 8),  o1);
            o2 = _mm256_fmadd_ps(s2, _mm256_load_ps(q + j + 16), o2);
            o3 = _mm256_fmadd_ps(s3, _mm256_load_ps(q + j + 24), o3);
        }
        out[i] = dn_hsum256_ps(_mm256_add_ps(_mm256_add_ps(o0, o1), _mm256_add_ps(o2, o3)));
    }
}

// Fused AVX2 + FMA3 + F16C FP16-state kernel for one head (32.0 KiB per head -> 12.0 MiB for 24L x 16H!).
// Converts FP16 -> FP32 ONCE into a 512-byte L1D scratch row while computing retrieval dot product,
// updates in FP32, computes output dot product, and converts FP32 -> FP16 ONCE on store!
inline void gated_deltanet2_head_avx2_fp16(
    uint16_t * __restrict S_fp16,
    const float * __restrict q,
    const float * __restrict k,
    const float * __restrict v,
    const float * __restrict gamma,
    const float * __restrict b_erase,
    const float * __restrict w_write,
    float * __restrict out) {
    constexpr int DV = 128;
    constexpr int DK = 128;
    alignas(32) float row_f32[DK]; // 512 bytes: stays 100% resident in L1D!

    for (int i = 0; i < DV; ++i) {
        uint16_t *row_h = S_fp16 + static_cast<std::size_t>(i) * DK;

        // Pass 1: single FP16->FP32 conversion + retrieval dot product
        __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
        __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
        for (int j = 0; j < DK; j += 32) {
            const __m256 s0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(row_h + j + 0)));
            const __m256 s1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(row_h + j + 8)));
            const __m256 s2 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(row_h + j + 16)));
            const __m256 s3 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(row_h + j + 24)));

            _mm256_store_ps(row_f32 + j + 0,  s0);
            _mm256_store_ps(row_f32 + j + 8,  s1);
            _mm256_store_ps(row_f32 + j + 16, s2);
            _mm256_store_ps(row_f32 + j + 24, s3);

            r0 = _mm256_fmadd_ps(s0, _mm256_load_ps(k + j + 0),  r0);
            r1 = _mm256_fmadd_ps(s1, _mm256_load_ps(k + j + 8),  r1);
            r2 = _mm256_fmadd_ps(s2, _mm256_load_ps(k + j + 16), r2);
            r3 = _mm256_fmadd_ps(s3, _mm256_load_ps(k + j + 24), r3);
        }

        const float raw_r = dn_hsum256_ps(_mm256_add_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(r2, r3)));
        const float gi = gamma[i];
        const float delta_i = w_write[i] * v[i] - b_erase[i] * (gi * raw_r);

        const __m256 vg = _mm256_set1_ps(gi);
        const __m256 vd = _mm256_set1_ps(delta_i);

        // Pass 2: fused update + FP32->FP16 store + output readout o_i = dot(S_new, q)
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
        __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
        for (int j = 0; j < DK; j += 32) {
            const __m256 s0 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 0),  _mm256_mul_ps(vg, _mm256_load_ps(row_f32 + j + 0)));
            const __m256 s1 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 8),  _mm256_mul_ps(vg, _mm256_load_ps(row_f32 + j + 8)));
            const __m256 s2 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 16), _mm256_mul_ps(vg, _mm256_load_ps(row_f32 + j + 16)));
            const __m256 s3 = _mm256_fmadd_ps(vd, _mm256_load_ps(k + j + 24), _mm256_mul_ps(vg, _mm256_load_ps(row_f32 + j + 24)));

            _mm_store_si128(reinterpret_cast<__m128i *>(row_h + j + 0),  _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT));
            _mm_store_si128(reinterpret_cast<__m128i *>(row_h + j + 8),  _mm256_cvtps_ph(s1, _MM_FROUND_TO_NEAREST_INT));
            _mm_store_si128(reinterpret_cast<__m128i *>(row_h + j + 16), _mm256_cvtps_ph(s2, _MM_FROUND_TO_NEAREST_INT));
            _mm_store_si128(reinterpret_cast<__m128i *>(row_h + j + 24), _mm256_cvtps_ph(s3, _MM_FROUND_TO_NEAREST_INT));

            o0 = _mm256_fmadd_ps(s0, _mm256_load_ps(q + j + 0),  o0);
            o1 = _mm256_fmadd_ps(s1, _mm256_load_ps(q + j + 8),  o1);
            o2 = _mm256_fmadd_ps(s2, _mm256_load_ps(q + j + 16), o2);
            o3 = _mm256_fmadd_ps(s3, _mm256_load_ps(q + j + 24), o3);
        }
        out[i] = dn_hsum256_ps(_mm256_add_ps(_mm256_add_ps(o0, o1), _mm256_add_ps(o2, o3)));
    }
}

// Multi-layer, multi-head step for full 24-layer x 16-head model (384 heads)
inline void gated_deltanet2_model_step_fp16(
    uint16_t *S_all, // [total_heads, 128, 128]
    const float *Q_all, const float *K_all, const float *V_all,
    const float *G_all, const float *B_all, const float *W_all,
    float *O_all, int total_heads, int num_threads) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int h = 0; h < total_heads; ++h) {
        const std::size_t off_v = static_cast<std::size_t>(h) * 128ULL;
        const std::size_t off_s = static_cast<std::size_t>(h) * 16384ULL;
        gated_deltanet2_head_avx2_fp16(
            S_all + off_s, Q_all + off_v, K_all + off_v, V_all + off_v,
            G_all + off_v, B_all + off_v, W_all + off_v, O_all + off_v);
    }
}

inline void gated_deltanet2_model_step_fp32(
    float *S_all, // [total_heads, 128, 128]
    const float *Q_all, const float *K_all, const float *V_all,
    const float *G_all, const float *B_all, const float *W_all,
    float *O_all, int total_heads, int num_threads) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int h = 0; h < total_heads; ++h) {
        const std::size_t off_v = static_cast<std::size_t>(h) * 128ULL;
        const std::size_t off_s = static_cast<std::size_t>(h) * 16384ULL;
        gated_deltanet2_head_avx2_fp32(
            S_all + off_s, Q_all + off_v, K_all + off_v, V_all + off_v,
            G_all + off_v, B_all + off_v, W_all + off_v, O_all + off_v);
    }
}

} // namespace n100
