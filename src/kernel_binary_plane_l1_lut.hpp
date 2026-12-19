#pragma once

#include "memory_allocator.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "platform/simd.hpp"
#include <omp.h>

namespace n100 {

// Packed weight matrix for Binary-Plane g=4 decomposition: W = W+ - W-.
// Layout: blocks of 16 rows x pairs of g=4 groups (32 bytes = 16 rows x 2 groups x 4 weights = 128 weights).
// Byte value: low nibble = W+ mask (bits 0..3), high nibble = W- mask (bits 4..7). Exact 2.0 bpw.
struct BinaryPlaneWeights {
    int M = 0;
    int K = 0;
    AlignedBuffer<uint8_t> data;

    std::size_t weight_bytes() const noexcept { return data.byte_size(); }
};

inline BinaryPlaneWeights pack_binary_plane_g4(const int8_t *w, int M, int K) {
    assert(M % 16 == 0 && K % 8 == 0);
    BinaryPlaneWeights out;
    out.M = M;
    out.K = K;
    const std::size_t num_row_blks = static_cast<std::size_t>(M / 16);
    const std::size_t num_pairs = static_cast<std::size_t>(K / 8);
    out.data = AlignedBuffer<uint8_t>(num_row_blks * num_pairs * 32ULL, true);

    for (int rb = 0; rb < M; rb += 16) {
        uint8_t *blk_dst = out.data.data() + static_cast<std::size_t>(rb / 16) * num_pairs * 32ULL;
        for (int p = 0; p < K / 8; ++p) {
            uint8_t *pair_dst = blk_dst + static_cast<std::size_t>(p) * 32ULL;
            const int k0 = p * 8;
            const int k1 = k0 + 4;
            for (int r = 0; r < 16; ++r) {
                const int8_t *row = w + static_cast<std::size_t>(rb + r) * static_cast<std::size_t>(K);
                uint8_t wp0 = 0, wm0 = 0, wp1 = 0, wm1 = 0;
                for (int b = 0; b < 4; ++b) {
                    if (row[k0 + b] > 0) wp0 |= static_cast<uint8_t>(1U << b);
                    else if (row[k0 + b] < 0) wm0 |= static_cast<uint8_t>(1U << b);
                    if (row[k1 + b] > 0) wp1 |= static_cast<uint8_t>(1U << b);
                    else if (row[k1 + b] < 0) wm1 |= static_cast<uint8_t>(1U << b);
                }
                pair_dst[r]      = static_cast<uint8_t>((wm0 << 4) | wp0);
                pair_dst[16 + r] = static_cast<uint8_t>((wm1 << 4) | wp1);
            }
        }
    }
    return out;
}

// ============================================================================
// Variant A1: Exact int16 Binary-Plane L1-LUT (g=4, 32.0 KiB LUT for K=4096)
// Zero multiplications (vpshufb + unpack + sub/add). Exact for int8 x in [-127, 127].
// ============================================================================
struct BinaryPlaneLut16 {
    int K = 0;
    // For each pair p in [0, K/8): 32 bytes lut_lo [g0|g1] followed by 32 bytes lut_hi [g0|g1].
    // Total for K=4096: 512 * 64 = 32,768 bytes = 32.0 KiB (exact Gracemont L1D capacity).
    AlignedBuffer<uint8_t> table;
};

inline BinaryPlaneLut16 build_binary_plane_lut16(const int8_t *x, int K) {
    assert(K % 8 == 0);
    BinaryPlaneLut16 lut;
    lut.K = K;
    const std::size_t num_pairs = static_cast<std::size_t>(K / 8);
    lut.table = AlignedBuffer<uint8_t>(num_pairs * 64ULL, false);

    for (int p = 0; p < K / 8; ++p) {
        uint8_t *dst_lo = lut.table.data() + static_cast<std::size_t>(p) * 64ULL;
        uint8_t *dst_hi = dst_lo + 32;
        for (int lane = 0; lane < 2; ++lane) {
            const int k_base = p * 8 + lane * 4;
            const int16_t x0 = x[k_base + 0];
            const int16_t x1 = x[k_base + 1];
            const int16_t x2 = x[k_base + 2];
            const int16_t x3 = x[k_base + 3];
            for (int mask = 0; mask < 16; ++mask) {
                int16_t s = 0;
                if (mask & 1) s = static_cast<int16_t>(s + x0);
                if (mask & 2) s = static_cast<int16_t>(s + x1);
                if (mask & 4) s = static_cast<int16_t>(s + x2);
                if (mask & 8) s = static_cast<int16_t>(s + x3);
                const uint16_t u = static_cast<uint16_t>(s);
                dst_lo[lane * 16 + mask] = static_cast<uint8_t>(u & 0xFFU);
                dst_hi[lane * 16 + mask] = static_cast<uint8_t>((u >> 8) & 0xFFU);
            }
        }
    }
    return lut;
}

inline void gemv_binary_plane_l1_lut16(
    const BinaryPlaneWeights &W, const BinaryPlaneLut16 &lut, int32_t *y, int num_threads) {
    const int num_row_blks = W.M / 16;
    const int num_pairs = W.K / 8;
    const uint8_t *w_base = W.data.data();
    const uint8_t *lut_base = lut.table.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int rb = 0; rb < num_row_blks; ++rb) {
        const uint8_t *w_ptr = w_base + static_cast<std::size_t>(rb) * static_cast<std::size_t>(num_pairs) * 32ULL;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);

        __m256i acc32_07  = _mm256_setzero_si256();
        __m256i acc32_815 = _mm256_setzero_si256();

        // Flush int16 -> int32 every 32 pairs (max 32 * 508 = 16,256 < 32,767: zero overflow).
        for (int p0 = 0; p0 < num_pairs; p0 += 32) {
            const int p_end = (p0 + 32 < num_pairs) ? (p0 + 32) : num_pairs;
            __m256i acc16_07  = _mm256_setzero_si256();
            __m256i acc16_815 = _mm256_setzero_si256();

            for (int p = p0; p < p_end; ++p) {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_ptr + static_cast<std::size_t>(p) * 32ULL));
                const __m256i idx_p = _mm256_and_si256(w, mask_0f);
                const __m256i idx_m = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_0f);

                const uint8_t *lp = lut_base + static_cast<std::size_t>(p) * 64ULL;
                const __m256i l_lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(lp));
                const __m256i l_hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(lp + 32));

                const __m256i p_lo = _mm256_shuffle_epi8(l_lo, idx_p);
                const __m256i p_hi = _mm256_shuffle_epi8(l_hi, idx_p);
                const __m256i m_lo = _mm256_shuffle_epi8(l_lo, idx_m);
                const __m256i m_hi = _mm256_shuffle_epi8(l_hi, idx_m);

                const __m256i p07  = _mm256_unpacklo_epi8(p_lo, p_hi);
                const __m256i m07  = _mm256_unpacklo_epi8(m_lo, m_hi);
                const __m256i p815 = _mm256_unpackhi_epi8(p_lo, p_hi);
                const __m256i m815 = _mm256_unpackhi_epi8(m_lo, m_hi);

                acc16_07  = _mm256_add_epi16(acc16_07,  _mm256_sub_epi16(p07,  m07));
                acc16_815 = _mm256_add_epi16(acc16_815, _mm256_sub_epi16(p815, m815));
            }

            const __m128i lo07  = _mm256_castsi256_si128(acc16_07);
            const __m128i hi07  = _mm256_extracti128_si256(acc16_07, 1);
            const __m128i lo815 = _mm256_castsi256_si128(acc16_815);
            const __m128i hi815 = _mm256_extracti128_si256(acc16_815, 1);

            acc32_07  = _mm256_add_epi32(acc32_07,
                            _mm256_add_epi32(_mm256_cvtepi16_epi32(lo07),  _mm256_cvtepi16_epi32(hi07)));
            acc32_815 = _mm256_add_epi32(acc32_815,
                            _mm256_add_epi32(_mm256_cvtepi16_epi32(lo815), _mm256_cvtepi16_epi32(hi815)));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16),     acc32_07);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16 + 8), acc32_815);
    }
}

// ============================================================================
// Variant A1-Tiled: Exact int16 Binary-Plane L1-LUT with K-tiling (8 KiB active LUT)
// Keeps active LUT working set to 8.0 KiB (25% of 32 KiB L1D) so incoming cold DDR4
// weight cache lines never evict LUT entries into L2. Zero precision loss, 2x row-block reuse.
// ============================================================================
inline void gemv_binary_plane_l1_lut16_tiled(
    const BinaryPlaneWeights &W, const BinaryPlaneLut16 &lut, int32_t *y, int num_threads) {
    const int num_row_blks = W.M / 16;
    const int num_pairs = W.K / 8;
    const uint8_t *w_base = W.data.data();
    const uint8_t *lut_base = lut.table.data();
    constexpr int PAIRS_PER_TILE = 128; // 128 pairs * 64B = 8.0 KiB active LUT (K_tile = 1024)

    #pragma omp parallel num_threads(num_threads)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const int rb_begin = (num_row_blks * tid) / nthr;
        const int rb_end   = (num_row_blks * (tid + 1)) / nthr;

        for (int m = rb_begin * 16; m < rb_end * 16; ++m) y[m] = 0;

        const __m256i mask_0f = _mm256_set1_epi8(0x0F);

        for (int p_tile = 0; p_tile < num_pairs; p_tile += PAIRS_PER_TILE) {
            const int pt_end = (p_tile + PAIRS_PER_TILE < num_pairs) ? (p_tile + PAIRS_PER_TILE) : num_pairs;

            for (int rb = rb_begin; rb < rb_end; rb += 2) {
                const bool has_second = (rb + 1) < rb_end;
                const uint8_t *w0_ptr = w_base + static_cast<std::size_t>(rb) * static_cast<std::size_t>(num_pairs) * 32ULL;
                const uint8_t *w1_ptr = has_second
                    ? (w_base + static_cast<std::size_t>(rb + 1) * static_cast<std::size_t>(num_pairs) * 32ULL)
                    : w0_ptr;

                __m256i a32_00 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y + rb * 16));
                __m256i a32_01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y + rb * 16 + 8));
                __m256i a32_10 = has_second ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y + (rb + 1) * 16)) : _mm256_setzero_si256();
                __m256i a32_11 = has_second ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y + (rb + 1) * 16 + 8)) : _mm256_setzero_si256();

                for (int p0 = p_tile; p0 < pt_end; p0 += 32) {
                    const int p_end = (p0 + 32 < pt_end) ? (p0 + 32) : pt_end;
                    __m256i a16_00 = _mm256_setzero_si256(), a16_01 = _mm256_setzero_si256();
                    __m256i a16_10 = _mm256_setzero_si256(), a16_11 = _mm256_setzero_si256();

                    for (int p = p0; p < p_end; ++p) {
                        const uint8_t *lp = lut_base + static_cast<std::size_t>(p) * 64ULL;
                        const __m256i l_lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(lp));
                        const __m256i l_hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(lp + 32));

                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w0_ptr + static_cast<std::size_t>(p) * 32ULL));
                        const __m256i ip0 = _mm256_and_si256(w0, mask_0f);
                        const __m256i im0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
                        const __m256i p0_lo = _mm256_shuffle_epi8(l_lo, ip0);
                        const __m256i p0_hi = _mm256_shuffle_epi8(l_hi, ip0);
                        const __m256i m0_lo = _mm256_shuffle_epi8(l_lo, im0);
                        const __m256i m0_hi = _mm256_shuffle_epi8(l_hi, im0);
                        a16_00 = _mm256_add_epi16(a16_00, _mm256_sub_epi16(_mm256_unpacklo_epi8(p0_lo, p0_hi), _mm256_unpacklo_epi8(m0_lo, m0_hi)));
                        a16_01 = _mm256_add_epi16(a16_01, _mm256_sub_epi16(_mm256_unpackhi_epi8(p0_lo, p0_hi), _mm256_unpackhi_epi8(m0_lo, m0_hi)));

                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w1_ptr + static_cast<std::size_t>(p) * 32ULL));
                        const __m256i ip1 = _mm256_and_si256(w1, mask_0f);
                        const __m256i im1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
                        const __m256i p1_lo = _mm256_shuffle_epi8(l_lo, ip1);
                        const __m256i p1_hi = _mm256_shuffle_epi8(l_hi, ip1);
                        const __m256i m1_lo = _mm256_shuffle_epi8(l_lo, im1);
                        const __m256i m1_hi = _mm256_shuffle_epi8(l_hi, im1);
                        a16_10 = _mm256_add_epi16(a16_10, _mm256_sub_epi16(_mm256_unpacklo_epi8(p1_lo, p1_hi), _mm256_unpacklo_epi8(m1_lo, m1_hi)));
                        a16_11 = _mm256_add_epi16(a16_11, _mm256_sub_epi16(_mm256_unpackhi_epi8(p1_lo, p1_hi), _mm256_unpackhi_epi8(m1_lo, m1_hi)));
                    }

                    a32_00 = _mm256_add_epi32(a32_00, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_00)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_00, 1))));
                    a32_01 = _mm256_add_epi32(a32_01, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_01)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_01, 1))));
                    a32_10 = _mm256_add_epi32(a32_10, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_10)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_10, 1))));
                    a32_11 = _mm256_add_epi32(a32_11, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_11)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_11, 1))));
                }

                _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16),     a32_00);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16 + 8), a32_01);
                if (has_second) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + (rb + 1) * 16),     a32_10);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + (rb + 1) * 16 + 8), a32_11);
                }
            }
        }
    }
}

// ============================================================================
// Variant A2: Compact int8 Binary-Plane L1-LUT (g=4, 16.0 KiB LUT for K=4096)
// Uses +128 biased uint8 LUT so (p+128)-(m+128) cancels bias exactly in 2 vpshufb/128 weights!
// Fits in 50% of Gracemont L1D (16 KiB / 32 KiB). Exact when |x[k]| <= 31 (sum of 4 <= 124).
// ============================================================================
struct BinaryPlaneLut8 {
    int K = 0;
    AlignedBuffer<uint8_t> table; // 512 * 32 = 16,384 bytes = 16.0 KiB for K=4096
};

inline BinaryPlaneLut8 build_binary_plane_lut8(const int8_t *x, int K) {
    assert(K % 8 == 0);
    BinaryPlaneLut8 lut;
    lut.K = K;
    const std::size_t num_pairs = static_cast<std::size_t>(K / 8);
    lut.table = AlignedBuffer<uint8_t>(num_pairs * 32ULL, false);

    for (int p = 0; p < K / 8; ++p) {
        uint8_t *dst = lut.table.data() + static_cast<std::size_t>(p) * 32ULL;
        for (int lane = 0; lane < 2; ++lane) {
            const int k_base = p * 8 + lane * 4;
            const int x0 = x[k_base + 0];
            const int x1 = x[k_base + 1];
            const int x2 = x[k_base + 2];
            const int x3 = x[k_base + 3];
            for (int mask = 0; mask < 16; ++mask) {
                int s = 0;
                if (mask & 1) s += x0;
                if (mask & 2) s += x1;
                if (mask & 4) s += x2;
                if (mask & 8) s += x3;
                // Clamp defensively to [-127, 127] then bias by +128
                if (s > 127) s = 127;
                if (s < -127) s = -127;
                dst[lane * 16 + mask] = static_cast<uint8_t>(s + 128);
            }
        }
    }
    return lut;
}

inline void gemv_binary_plane_l1_lut8(
    const BinaryPlaneWeights &W, const BinaryPlaneLut8 &lut, int32_t *y, int num_threads) {
    const int num_row_blks = W.M / 16;
    const int num_pairs = W.K / 8;
    const uint8_t *w_base = W.data.data();
    const uint8_t *lut_base = lut.table.data();

    // Process 2 row-blocks (32 rows) per thread step to reuse each 32-byte LUT load 2x.
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int rb = 0; rb < num_row_blks; rb += 2) {
        const bool has_second = (rb + 1) < num_row_blks;
        const uint8_t *w_ptr0 = w_base + static_cast<std::size_t>(rb) * static_cast<std::size_t>(num_pairs) * 32ULL;
        const uint8_t *w_ptr1 = has_second
            ? (w_base + static_cast<std::size_t>(rb + 1) * static_cast<std::size_t>(num_pairs) * 32ULL)
            : w_ptr0;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();

        __m256i a32_00 = _mm256_setzero_si256(), a32_01 = _mm256_setzero_si256();
        __m256i a32_10 = _mm256_setzero_si256(), a32_11 = _mm256_setzero_si256();

        // Flush int16 -> int32 every 64 pairs (max 64 * 254 = 16,256 < 32,767).
        for (int p0 = 0; p0 < num_pairs; p0 += 64) {
            const int p_end = (p0 + 64 < num_pairs) ? (p0 + 64) : num_pairs;
            __m256i a16_00 = _mm256_setzero_si256(), a16_01 = _mm256_setzero_si256();
            __m256i a16_10 = _mm256_setzero_si256(), a16_11 = _mm256_setzero_si256();

            for (int p = p0; p < p_end; ++p) {
                const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lut_base + static_cast<std::size_t>(p) * 32ULL));

                // Row block 0 (rows 0..15)
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_ptr0 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i p0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w0, mask_0f));
                const __m256i m0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
                a16_00 = _mm256_add_epi16(a16_00, _mm256_sub_epi16(_mm256_unpacklo_epi8(p0_u8, zero), _mm256_unpacklo_epi8(m0_u8, zero)));
                a16_01 = _mm256_add_epi16(a16_01, _mm256_sub_epi16(_mm256_unpackhi_epi8(p0_u8, zero), _mm256_unpackhi_epi8(m0_u8, zero)));

                // Row block 1 (rows 16..31) reusing same lv register!
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_ptr1 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i p1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w1, mask_0f));
                const __m256i m1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
                a16_10 = _mm256_add_epi16(a16_10, _mm256_sub_epi16(_mm256_unpacklo_epi8(p1_u8, zero), _mm256_unpacklo_epi8(m1_u8, zero)));
                a16_11 = _mm256_add_epi16(a16_11, _mm256_sub_epi16(_mm256_unpackhi_epi8(p1_u8, zero), _mm256_unpackhi_epi8(m1_u8, zero)));
            }

            a32_00 = _mm256_add_epi32(a32_00, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_00)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_00, 1))));
            a32_01 = _mm256_add_epi32(a32_01, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_01)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_01, 1))));
            a32_10 = _mm256_add_epi32(a32_10, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_10)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_10, 1))));
            a32_11 = _mm256_add_epi32(a32_11, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_11)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_11, 1))));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16),     a32_00);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16 + 8), a32_01);
        if (has_second) {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + (rb + 1) * 16),     a32_10);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + (rb + 1) * 16 + 8), a32_11);
        }
    }
}

// ============================================================================
// Variant A2-4L: Symmetric 4-Level {-3, -1, +1, +3} Binary-Plane L1-LUT8 (2.00 bpw)
// Exact linear decomposition: w = 4*W_hi + 2*W_lo - 3 (codes 00->-3, 01->-1, 10->+1, 11->+3).
// Reuses the EXACT SAME 16.0 KiB BinaryPlaneLut8 (vpshufb) and 2.00 bpw DDR4 bandwidth as A2,
// while upgrading real-weight SNR from ~6.9 dB (ternary) to ~9.3 dB (4-level Gaussian Lloyd-Max)!
// ============================================================================
inline BinaryPlaneWeights pack_binary_plane_4level_g4(const int8_t *w, int M, int K) {
    assert(M % 16 == 0 && K % 8 == 0);
    BinaryPlaneWeights out;
    out.M = M;
    out.K = K;
    const std::size_t num_row_blks = static_cast<std::size_t>(M / 16);
    const std::size_t num_pairs = static_cast<std::size_t>(K / 8);
    out.data = AlignedBuffer<uint8_t>(num_row_blks * num_pairs * 32ULL, true);

    auto encode_code = [](int8_t v) noexcept -> uint8_t {
        if (v <= -2) return 0U;      // -3 -> hi=0, lo=0
        if (v < 0)   return 1U;      // -1 -> hi=0, lo=1
        if (v <= 2)  return 2U;      // +1 -> hi=1, lo=0
        return 3U;                   // +3 -> hi=1, lo=1
    };

    for (int rb = 0; rb < M; rb += 16) {
        uint8_t *blk_dst = out.data.data() + static_cast<std::size_t>(rb / 16) * num_pairs * 32ULL;
        for (int p = 0; p < K / 8; ++p) {
            uint8_t *pair_dst = blk_dst + static_cast<std::size_t>(p) * 32ULL;
            const int k0 = p * 8;
            const int k1 = k0 + 4;
            for (int r = 0; r < 16; ++r) {
                const int8_t *row = w + static_cast<std::size_t>(rb + r) * static_cast<std::size_t>(K);
                uint8_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t c0 = encode_code(row[k0 + b]);
                    const uint8_t c1 = encode_code(row[k1 + b]);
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
    return out;
}

inline void gemv_binary_plane_4level_l1_lut8_raw(
    const uint8_t *w_base, int M, int K, const BinaryPlaneLut8 &lut, int32_t x_sum, int32_t *y, int num_threads) {
    const int num_row_blks = M / 16;
    const int num_pairs = K / 8;
    const uint8_t *lut_base = lut.table.data();
    const int32_t total_bias = 192 * K + 3 * x_sum;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int rb = 0; rb < num_row_blks; rb += 2) {
        const bool has_second = (rb + 1) < num_row_blks;
        const uint8_t *w_ptr0 = w_base + static_cast<std::size_t>(rb) * static_cast<std::size_t>(num_pairs) * 32ULL;
        const uint8_t *w_ptr1 = has_second
            ? (w_base + static_cast<std::size_t>(rb + 1) * static_cast<std::size_t>(num_pairs) * 32ULL)
            : w_ptr0;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vbias = _mm256_set1_epi32(total_bias);

        __m256i a32_00 = _mm256_setzero_si256(), a32_01 = _mm256_setzero_si256();
        __m256i a32_10 = _mm256_setzero_si256(), a32_11 = _mm256_setzero_si256();

        // Flush int16 -> int32 every 32 pairs (max 32 * 765 = 24,480 < 32,767: zero overflow).
        for (int p0 = 0; p0 < num_pairs; p0 += 32) {
            const int p_end = (p0 + 32 < num_pairs) ? (p0 + 32) : num_pairs;
            __m256i a16_00 = _mm256_setzero_si256(), a16_01 = _mm256_setzero_si256();
            __m256i a16_10 = _mm256_setzero_si256(), a16_11 = _mm256_setzero_si256();

            for (int p = p0; p < p_end; ++p) {
                const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lut_base + static_cast<std::size_t>(p) * 32ULL));

                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_ptr0 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i l0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w0, mask_0f));
                const __m256i h0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
                const __m256i h0_lo = _mm256_unpacklo_epi8(h0_u8, zero);
                const __m256i h0_hi = _mm256_unpackhi_epi8(h0_u8, zero);
                a16_00 = _mm256_add_epi16(a16_00, _mm256_add_epi16(_mm256_add_epi16(h0_lo, h0_lo), _mm256_unpacklo_epi8(l0_u8, zero)));
                a16_01 = _mm256_add_epi16(a16_01, _mm256_add_epi16(_mm256_add_epi16(h0_hi, h0_hi), _mm256_unpackhi_epi8(l0_u8, zero)));

                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_ptr1 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i l1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w1, mask_0f));
                const __m256i h1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
                const __m256i h1_lo = _mm256_unpacklo_epi8(h1_u8, zero);
                const __m256i h1_hi = _mm256_unpackhi_epi8(h1_u8, zero);
                a16_10 = _mm256_add_epi16(a16_10, _mm256_add_epi16(_mm256_add_epi16(h1_lo, h1_lo), _mm256_unpacklo_epi8(l1_u8, zero)));
                a16_11 = _mm256_add_epi16(a16_11, _mm256_add_epi16(_mm256_add_epi16(h1_hi, h1_hi), _mm256_unpackhi_epi8(l1_u8, zero)));
            }

            a32_00 = _mm256_add_epi32(a32_00, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_00)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_00, 1))));
            a32_01 = _mm256_add_epi32(a32_01, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_01)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_01, 1))));
            a32_10 = _mm256_add_epi32(a32_10, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_10)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_10, 1))));
            a32_11 = _mm256_add_epi32(a32_11, _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_11)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_11, 1))));
        }

        a32_00 = _mm256_sub_epi32(_mm256_slli_epi32(a32_00, 1), vbias);
        a32_01 = _mm256_sub_epi32(_mm256_slli_epi32(a32_01, 1), vbias);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16),     a32_00);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + rb * 16 + 8), a32_01);
        if (has_second) {
            a32_10 = _mm256_sub_epi32(_mm256_slli_epi32(a32_10, 1), vbias);
            a32_11 = _mm256_sub_epi32(_mm256_slli_epi32(a32_11, 1), vbias);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + (rb + 1) * 16),     a32_10);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(y + (rb + 1) * 16 + 8), a32_11);
        }
    }
}

inline void gemv_binary_plane_4level_l1_lut8(
    const BinaryPlaneWeights &W, const BinaryPlaneLut8 &lut, int32_t x_sum, int32_t *y, int num_threads) {
    gemv_binary_plane_4level_l1_lut8_raw(W.data.data(), W.M, W.K, lut, x_sum, y, num_threads);
}

} // namespace n100
