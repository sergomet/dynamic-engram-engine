#pragma once

#include "memory_allocator.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "platform/simd.hpp"
#include <omp.h>

namespace n100 {

inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Shift signed int8 x -> uint8 u = x + 128 for vpdpbusd (u8 * s8 -> s32).
inline AlignedBuffer<uint8_t> prepare_vnni_activations(const int8_t *x, int K) {
    AlignedBuffer<uint8_t> u(static_cast<std::size_t>(K), false);
    for (int k = 0; k < K; ++k) {
        u[static_cast<std::size_t>(k)] = static_cast<uint8_t>(static_cast<int>(x[k]) + 128);
    }
    return u;
}

// ============================================================================
// Kernel C1: Classical AVX-VNNI vpdpbusd W8A8 (8.0 bpw)
// Exact zero-point offset subtraction: sum(w * (x+128)) - 128 * sum(w).
// ============================================================================
struct VnniW8Weights {
    int M = 0;
    int K = 0;
    AlignedBuffer<int8_t> data;
    AlignedBuffer<int32_t> row_sum_128; // 128 * sum_k W[m, k]

    std::size_t weight_bytes() const noexcept { return data.byte_size(); }
};

inline VnniW8Weights pack_vnni_w8(const int8_t *w, int M, int K) {
    assert(M % 4 == 0 && K % 32 == 0);
    VnniW8Weights out;
    out.M = M;
    out.K = K;
    out.data = AlignedBuffer<int8_t>(static_cast<std::size_t>(M) * static_cast<std::size_t>(K), true);
    out.row_sum_128 = AlignedBuffer<int32_t>(static_cast<std::size_t>(M), false);

    std::memcpy(out.data.data(), w, out.data.byte_size());
    for (int m = 0; m < M; ++m) {
        int32_t s = 0;
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        for (int k = 0; k < K; ++k) s += row[k];
        out.row_sum_128[static_cast<std::size_t>(m)] = s * 128;
    }
    return out;
}

inline void gemv_vnni_w8a8(
    const VnniW8Weights &W, const uint8_t *x_u8, int32_t *y, int num_threads) {
    const int M = W.M;
    const int K = W.K;
    const int8_t *w_base = W.data.data();
    const int32_t *bias = W.row_sum_128.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const int8_t *r0 = w_base + static_cast<std::size_t>(m + 0) * static_cast<std::size_t>(K);
        const int8_t *r1 = w_base + static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(K);
        const int8_t *r2 = w_base + static_cast<std::size_t>(m + 2) * static_cast<std::size_t>(K);
        const int8_t *r3 = w_base + static_cast<std::size_t>(m + 3) * static_cast<std::size_t>(K);

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();

        for (int k = 0; k < K; k += 32) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + k));
            a0 = _mm256_dpbusd_epi32(a0, xv, _mm256_load_si256(reinterpret_cast<const __m256i *>(r0 + k)));
            a1 = _mm256_dpbusd_epi32(a1, xv, _mm256_load_si256(reinterpret_cast<const __m256i *>(r1 + k)));
            a2 = _mm256_dpbusd_epi32(a2, xv, _mm256_load_si256(reinterpret_cast<const __m256i *>(r2 + k)));
            a3 = _mm256_dpbusd_epi32(a3, xv, _mm256_load_si256(reinterpret_cast<const __m256i *>(r3 + k)));
        }
        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

// ============================================================================
// Kernel C2: Packed 2.0 bpw Ternary On-the-Fly Unpack + AVX-VNNI vpdpbusd (W2A8)
// Apples-to-apples 2.0 bpw bandwidth vs Binary-Plane L1-LUT, using Gracemont VNNI.
// 32 packed bytes hold 128 ternary weights (4 stride-32 planes per 256-bit load).
// ============================================================================
struct VnniW2Weights {
    int M = 0;
    int K = 0;
    AlignedBuffer<uint8_t> data; // M * (K / 4) bytes = exact 2.0 bpw
    AlignedBuffer<int32_t> row_sum_128;

    std::size_t weight_bytes() const noexcept { return data.byte_size(); }
};

inline VnniW2Weights pack_vnni_w2(const int8_t *w, int M, int K) {
    assert(M % 4 == 0 && K % 128 == 0);
    VnniW2Weights out;
    out.M = M;
    out.K = K;
    const std::size_t row_bytes = static_cast<std::size_t>(K / 4);
    out.data = AlignedBuffer<uint8_t>(static_cast<std::size_t>(M) * row_bytes, true);
    out.row_sum_128 = AlignedBuffer<int32_t>(static_cast<std::size_t>(M), false);

    for (int m = 0; m < M; ++m) {
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        uint8_t *dst = out.data.data() + static_cast<std::size_t>(m) * row_bytes;
        int32_t s = 0;
        for (int k = 0; k < K; ++k) s += row[k];
        out.row_sum_128[static_cast<std::size_t>(m)] = s * 128;

        for (int blk = 0; blk < K; blk += 128) {
            uint8_t *bdst = dst + (blk / 4);
            for (int j = 0; j < 32; ++j) {
                const uint8_t c0 = static_cast<uint8_t>(row[blk + j + 0]  + 1);
                const uint8_t c1 = static_cast<uint8_t>(row[blk + j + 32] + 1);
                const uint8_t c2 = static_cast<uint8_t>(row[blk + j + 64] + 1);
                const uint8_t c3 = static_cast<uint8_t>(row[blk + j + 96] + 1);
                bdst[j] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
        }
    }
    return out;
}

inline void gemv_vnni_w2a8(
    const VnniW2Weights &W, const uint8_t *x_u8, int32_t *y, int num_threads) {
    const int M = W.M;
    const int K = W.K;
    const std::size_t row_bytes = static_cast<std::size_t>(K / 4);
    const uint8_t *w_base = W.data.data();
    const int32_t *bias = W.row_sum_128.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const uint8_t *r0 = w_base + static_cast<std::size_t>(m + 0) * row_bytes;
        const uint8_t *r1 = w_base + static_cast<std::size_t>(m + 1) * row_bytes;
        const uint8_t *r2 = w_base + static_cast<std::size_t>(m + 2) * row_bytes;
        const uint8_t *r3 = w_base + static_cast<std::size_t>(m + 3) * row_bytes;

        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i ones    = _mm256_set1_epi8(1);

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();

        for (int k = 0; k < K; k += 128) {
            const int off = k / 4;
            const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + k + 0));
            const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + k + 32));
            const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + k + 64));
            const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + k + 96));

            auto accum_row = [&](__m256i acc, const uint8_t *rp) -> __m256i {
                const __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i *>(rp + off));
                const __m256i w0 = _mm256_sub_epi8(_mm256_and_si256(p, mask_03), ones);
                const __m256i w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p, 2), mask_03), ones);
                const __m256i w2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p, 4), mask_03), ones);
                const __m256i w3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p, 6), mask_03), ones);
                acc = _mm256_dpbusd_epi32(acc, x0, w0);
                acc = _mm256_dpbusd_epi32(acc, x1, w1);
                acc = _mm256_dpbusd_epi32(acc, x2, w2);
                acc = _mm256_dpbusd_epi32(acc, x3, w3);
                return acc;
            };

            a0 = accum_row(a0, r0);
            a1 = accum_row(a1, r1);
            a2 = accum_row(a2, r2);
            a3 = accum_row(a3, r3);
        }
        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

} // namespace n100
