#pragma once

#include "kernel_tans_gfni.hpp"
#include "memory_allocator.hpp"

#include <algorithm>
#include <array>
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
// Path 2: Exact 2048-Weight D3 Tile Format (Target ~1.20 bpw @ ~82% zeros)
//
// Layout of each 2048-weight tile (1 row of K=2048):
//   - 256 B presence mask (32 x uint64_t, exact 1.000 bpw)
//   -   4 B header: uint16_t fp16_scale, uint16_t nnz_count
//   - ceil(nnz / 8) B dense sign bitstream (1 bit per nonzero; ~47 B @ 82% zeros)
//   Total per 2048 weights @ 82% zeros: ~307 B -> 1.199 bpw!
//
// Multiple tiles pack into a 4K-aligned SSD Shard (1M params = 512 tiles ~156 KiB)
// or Super-Shard (2M params = 1024 tiles ~312 KiB >= 256 KiB for peak NVMe BW!).
// ============================================================================
struct D3TileHeader {
    uint16_t fp16_scale;
    uint16_t nnz_count;
};
static_assert(sizeof(D3TileHeader) == 4, "D3TileHeader must be exactly 4 bytes");

struct D3ShardHeader {
    uint32_t magic;       // 0x4433324B ("D32K")
    uint32_t M;           // number of 2048-weight tiles (rows)
    uint32_t K;           // must be 2048 (or multiple of 2048; tile_stride_k = 2048)
    uint32_t total_bytes; // payload bytes before 4K alignment
};

inline uint16_t d3_f32_to_f16(float f) noexcept {
    const __m128i h = _mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
}

struct D3FlatShard {
    int M = 0;
    int K = 2048;
    AlignedBuffer<uint8_t> buf; // 4K-aligned self-contained O_DIRECT record!
    std::size_t payload_bytes = 0;

    std::size_t disk_bytes() const noexcept { return buf.byte_size(); }
    double payload_bpw() const noexcept {
        return (static_cast<double>(payload_bytes) * 8.0) / (static_cast<double>(M) * static_cast<double>(K));
    }
    double disk_bpw() const noexcept {
        return (static_cast<double>(disk_bytes()) * 8.0) / (static_cast<double>(M) * static_cast<double>(K));
    }
};

// Serializes M rows x K weights (K multiple of 2048) into a flat 4K-aligned D3 shard:
// [D3ShardHeader(16)] [row_sum_128(M*4)] [tile_byte_off((num_tiles+1)*4)]
// [tile_0: 256B mask | 4B hdr | dense signs] ... [16B zero tail pad]
inline D3FlatShard pack_d3_flat_shard(const int8_t *w, int M, int K, float scale_f32 = 1.0f) {
    assert(M % 4 == 0 && K % 2048 == 0);
    const int tiles_per_row = K / 2048;
    const int total_tiles = M * tiles_per_row;
    const uint16_t scale_f16 = d3_f32_to_f16(scale_f32);

    std::vector<int32_t> row_sum_128(static_cast<std::size_t>(M), 0);
    std::vector<uint32_t> tile_off(static_cast<std::size_t>(total_tiles) + 1ULL, 0);
    std::vector<uint8_t> tile_blob;
    tile_blob.reserve(static_cast<std::size_t>(total_tiles) * 320ULL);

    for (int m = 0; m < M; ++m) {
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        int32_t rsum = 0;
        for (int tr = 0; tr < tiles_per_row; ++tr) {
            const int tidx = m * tiles_per_row + tr;
            tile_off[static_cast<std::size_t>(tidx)] = static_cast<uint32_t>(tile_blob.size());
            const int8_t *seg = row + tr * 2048;

            uint64_t masks[32]{};
            uint8_t signs[256]{};
            uint32_t nnz = 0;

            for (int q = 0; q < 32; ++q) {
                uint64_t m64 = 0;
                for (int b = 0; b < 64; ++b) {
                    const int8_t v = seg[q * 64 + b];
                    rsum += v;
                    if (v != 0) {
                        m64 |= (1ULL << b);
                        if (v < 0) signs[nnz >> 3] |= static_cast<uint8_t>(1U << (nnz & 7U));
                        nnz++;
                    }
                }
                masks[q] = m64;
            }
            const std::size_t sign_bytes = (nnz + 7U) / 8U;
            const D3TileHeader thdr{scale_f16, static_cast<uint16_t>(nnz)};

            const std::size_t old_sz = tile_blob.size();
            tile_blob.resize(old_sz + 256ULL + sizeof(D3TileHeader) + sign_bytes);
            std::memcpy(tile_blob.data() + old_sz, masks, 256ULL);
            std::memcpy(tile_blob.data() + old_sz + 256ULL, &thdr, sizeof(D3TileHeader));
            if (sign_bytes > 0) {
                std::memcpy(tile_blob.data() + old_sz + 256ULL + sizeof(D3TileHeader), signs, sign_bytes);
            }
        }
        row_sum_128[static_cast<std::size_t>(m)] = rsum * 128;
    }
    tile_off[static_cast<std::size_t>(total_tiles)] = static_cast<uint32_t>(tile_blob.size());

    // 16-byte safety padding for branchless 64-bit unaligned loads at end of last tile
    for (int p = 0; p < 16; ++p) tile_blob.push_back(0);

    const std::size_t sz_hdr = sizeof(D3ShardHeader);
    const std::size_t sz_sum = row_sum_128.size() * sizeof(int32_t);
    const std::size_t sz_off = tile_off.size() * sizeof(uint32_t);
    const std::size_t payload = sz_hdr + sz_sum + sz_off + tile_blob.size();
    const std::size_t aligned_4k = ((payload + 4095ULL) / 4096ULL) * 4096ULL;

    D3FlatShard out;
    out.M = M;
    out.K = K;
    out.payload_bytes = payload;
    out.buf = AlignedBuffer<uint8_t>(aligned_4k, true);

    D3ShardHeader shdr{0x4433324BU, static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(payload)};
    std::size_t off = 0;
    auto push = [&](const void *src, std::size_t n) { std::memcpy(out.buf.data() + off, src, n); off += n; };
    push(&shdr, sz_hdr);
    push(row_sum_128.data(), sz_sum);
    push(tile_off.data(), sz_off);
    push(tile_blob.data(), tile_blob.size());
    return out;
}

// ============================================================================
// Pure-SIMD GFNI-PDEP Lookup Table (2.0 KiB in L1D!)
// For each 8-bit mask m in [0..255], PDEP_GFNI_MAT[m] is the 8x8 GF(2) matrix A
// such that VGF2P8AFFINEQB(sign_byte, A, 0) scatters the popcnt(m) low bits of
// sign_byte into the 1-bit positions of m — ZERO scalar pdep instructions!
// ============================================================================
struct GfniPdepLut {
    alignas(64) uint64_t mat[256];
    alignas(64) uint8_t pop[256];

    GfniPdepLut() {
        for (int m = 0; m < 256; ++m) {
            uint64_t A = 0;
            int rank = 0;
            for (int i = 0; i < 8; ++i) {
                if (m & (1 << i)) {
                    // Intel SDM: output bit i = parity(x & A_byte[7 - i])
                    const uint64_t row_byte = static_cast<uint64_t>(1U << rank);
                    A |= (row_byte << ((7 - i) * 8));
                    rank++;
                }
            }
            mat[m] = A;
            pop[m] = static_cast<uint8_t>(rank);
        }
    }
};

inline const GfniPdepLut &get_gfni_pdep_lut() noexcept {
    static const GfniPdepLut lut;
    return lut;
}

// ============================================================================
// Decoder D3-A: 64-bit _pdep_u64 -> YMM -> VGF2P8AFFINEQB -> vpdpbusd
// Processes 64 weights per single _pdep_u64 (2x fewer pdep ops than 32-bit!),
// 4 rows unrolled in parallel to hide scalar/SIMD pipeline latencies!
// ============================================================================
inline void execute_d3_shard_pdep64_gfni(
    const uint8_t *flat_buf, const uint8_t *x_u8, int32_t *y, int num_threads) {
    D3ShardHeader shdr{};
    std::memcpy(&shdr, flat_buf, sizeof(shdr));
    const int M = static_cast<int>(shdr.M);
    const int K = static_cast<int>(shdr.K);
    const int tiles_per_row = K / 2048;
    const int total_tiles = M * tiles_per_row;

    std::size_t off = sizeof(D3ShardHeader);
    const auto *bias = reinterpret_cast<const int32_t *>(flat_buf + off); off += static_cast<std::size_t>(M) * sizeof(int32_t);
    const auto *toff = reinterpret_cast<const uint32_t *>(flat_buf + off); off += (static_cast<std::size_t>(total_tiles) + 1ULL) * sizeof(uint32_t);
    const uint8_t *blob = flat_buf + off;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const __m256i bit_sel = gfni_bit_sel_const();
        const __m256i shuf_A  = gfni_shuf_A_const();

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        for (int tr = 0; tr < tiles_per_row; ++tr) {
            const uint8_t *t0 = blob + toff[(m + 0) * tiles_per_row + tr];
            const uint8_t *t1 = blob + toff[(m + 1) * tiles_per_row + tr];
            const uint8_t *t2 = blob + toff[(m + 2) * tiles_per_row + tr];
            const uint8_t *t3 = blob + toff[(m + 3) * tiles_per_row + tr];

            const auto *mk0 = reinterpret_cast<const uint64_t *>(t0);
            const auto *mk1 = reinterpret_cast<const uint64_t *>(t1);
            const auto *mk2 = reinterpret_cast<const uint64_t *>(t2);
            const auto *mk3 = reinterpret_cast<const uint64_t *>(t3);

            const uint8_t *sg0 = t0 + 260;
            const uint8_t *sg1 = t1 + 260;
            const uint8_t *sg2 = t2 + 260;
            const uint8_t *sg3 = t3 + 260;
            uint64_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;

            const uint8_t *x_tile = x_u8 + static_cast<std::size_t>(tr) * 2048ULL;

            auto step64 = [&](__m256i acc, uint64_t m64, const uint8_t *sg, uint64_t &bp, __m256i x_lo, __m256i x_hi) -> __m256i {
                const uint32_t pop = static_cast<uint32_t>(__builtin_popcountll(m64));
                const uint64_t raw = load_u64_unaligned(sg + (bp >> 3)) >> (bp & 7U);
                bp += pop;
                const uint64_t neg64 = _pdep_u64(raw, m64);

                // Low 32 weights
                const uint64_t ms_lo = (m64 & 0xFFFFFFFFULL) | (neg64 << 32);
                const __m256i w_lo = _mm256_gf2p8affine_epi64_epi8(
                    bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(ms_lo)), shuf_A), 0);
                // High 32 weights
                const uint64_t ms_hi = (m64 >> 32) | (neg64 & 0xFFFFFFFF00000000ULL);
                const __m256i w_hi = _mm256_gf2p8affine_epi64_epi8(
                    bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(ms_hi)), shuf_A), 0);

                acc = _mm256_dpbusd_epi32(acc, x_lo, w_lo);
                acc = _mm256_dpbusd_epi32(acc, x_hi, w_hi);
                return acc;
            };

            for (int q = 0; q < 32; ++q) {
                const __m256i x_lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_tile + q * 64 + 0));
                const __m256i x_hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_tile + q * 64 + 32));
                a0 = step64(a0, mk0[q], sg0, bp0, x_lo, x_hi);
                a1 = step64(a1, mk1[q], sg1, bp1, x_lo, x_hi);
                a2 = step64(a2, mk2[q], sg2, bp2, x_lo, x_hi);
                a3 = step64(a3, mk3[q], sg3, bp3, x_lo, x_hi);
            }
        }

        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

// ============================================================================
// Decoder D3-B: Pure-SIMD GFNI-PDEP + vpshufb + GFNI Expand + vpdpbusd
// ZERO scalar pdep instructions! Uses 2 KiB L1D matrix table PDEP_GFNI_MAT[256]
// so VGF2P8AFFINEQB performs 4-way vectorized 8-bit pdep across YMM lanes!
// ============================================================================
inline void execute_d3_shard_pure_simd_gfni(
    const uint8_t *flat_buf, const uint8_t *x_u8, int32_t *y, int num_threads) {
    D3ShardHeader shdr{};
    std::memcpy(&shdr, flat_buf, sizeof(shdr));
    const int M = static_cast<int>(shdr.M);
    const int K = static_cast<int>(shdr.K);
    const int tiles_per_row = K / 2048;
    const int total_tiles = M * tiles_per_row;
    const GfniPdepLut &plut = get_gfni_pdep_lut();

    std::size_t off = sizeof(D3ShardHeader);
    const auto *bias = reinterpret_cast<const int32_t *>(flat_buf + off); off += static_cast<std::size_t>(M) * sizeof(int32_t);
    const auto *toff = reinterpret_cast<const uint32_t *>(flat_buf + off); off += (static_cast<std::size_t>(total_tiles) + 1ULL) * sizeof(uint32_t);
    const uint8_t *blob = flat_buf + off;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const __m256i bit_sel = gfni_bit_sel_const();
        // Broadcast each qword's byte 0 (neg_q) to bytes 0..6 and keep byte 7 = mask_q (blended via mask)
        const __m256i bcast_neg = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, -1,
            8, 8, 8, 8, 8, 8, 8, -1,
            0, 0, 0, 0, 0, 0, 0, -1,
            8, 8, 8, 8, 8, 8, 8, -1);
        const __m256i place_mask = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, 0,
            -1, -1, -1, -1, -1, -1, -1, 1,
            -1, -1, -1, -1, -1, -1, -1, 2,
            -1, -1, -1, -1, -1, -1, -1, 3);

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        for (int tr = 0; tr < tiles_per_row; ++tr) {
            const uint8_t *t0 = blob + toff[(m + 0) * tiles_per_row + tr];
            const uint8_t *t1 = blob + toff[(m + 1) * tiles_per_row + tr];
            const uint8_t *t2 = blob + toff[(m + 2) * tiles_per_row + tr];
            const uint8_t *t3 = blob + toff[(m + 3) * tiles_per_row + tr];

            const uint8_t *sg0 = t0 + 260, *sg1 = t1 + 260, *sg2 = t2 + 260, *sg3 = t3 + 260;
            uint64_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;
            const uint8_t *x_tile = x_u8 + static_cast<std::size_t>(tr) * 2048ULL;

            auto step32_simd = [&](__m256i acc, const uint8_t *mb, const uint8_t *sg, uint64_t &bp, __m256i xv) -> __m256i {
                const uint8_t b0 = mb[0], b1 = mb[1], b2 = mb[2], b3 = mb[3];
                const uint32_t p0 = plut.pop[b0], p1 = plut.pop[b1], p2 = plut.pop[b2], p3 = plut.pop[b3];
                const uint64_t raw = load_u64_unaligned(sg + (bp >> 3)) >> (bp & 7U);
                bp += p0 + p1 + p2 + p3;

                // Slice compact sign bits for 4 bytes without pdep, scatter via 1 VGF2P8AFFINEQB!
                const uint64_t s0 = raw & 0xFFULL;
                const uint64_t s1 = (raw >> p0) & 0xFFULL;
                const uint64_t s2 = (raw >> (p0 + p1)) & 0xFFULL;
                const uint64_t s3 = (raw >> (p0 + p1 + p2)) & 0xFFULL;

                const __m256i s_vec = _mm256_set_epi64x(
                    static_cast<long long>(s3), static_cast<long long>(s2),
                    static_cast<long long>(s1), static_cast<long long>(s0));
                const __m256i pmat = _mm256_set_epi64x(
                    static_cast<long long>(plut.mat[b3]), static_cast<long long>(plut.mat[b2]),
                    static_cast<long long>(plut.mat[b1]), static_cast<long long>(plut.mat[b0]));

                // Vectorized 4-way 8-bit pdep in ONE GFNI instruction!
                const __m256i scattered = _mm256_gf2p8affine_epi64_epi8(s_vec, pmat, 0);

                // Build 4x 8x8 expansion matrix A = [neg_q * 7, mask_q] purely via vpshufb + vpor
                uint32_t m32 = 0;
                std::memcpy(&m32, mb, 4);
                const __m256i m_placed = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m32)), place_mask);
                const __m256i mat_A = _mm256_or_si256(_mm256_shuffle_epi8(scattered, bcast_neg), m_placed);

                // Expand 32 ternary weights {-1, 0, +1} in ONE GFNI instruction!
                const __m256i w32 = _mm256_gf2p8affine_epi64_epi8(bit_sel, mat_A, 0);
                return _mm256_dpbusd_epi32(acc, xv, w32);
            };

            for (int c = 0; c < 64; ++c) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_tile + c * 32));
                a0 = step32_simd(a0, t0 + c * 4, sg0, bp0, xv);
                a1 = step32_simd(a1, t1 + c * 4, sg1, bp1, xv);
                a2 = step32_simd(a2, t2 + c * 4, sg2, bp2, xv);
                a3 = step32_simd(a3, t3 + c * 4, sg3, bp3, xv);
            }
        }

        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

// ============================================================================
// Fast Walsh-Hadamard Transform (FWHT) & D3 Reconstruction Quality / SNR Suite
// Evaluates exact post-Hadamard deadzone ternary SNR, Relative Frobenius Error,
// and output GEMV cosine/SQNR at 1.20 / 1.25 / 1.30 bpw + 1-2% outlier rescue!
// ============================================================================
inline void fwht_inplace(float *v, int n) noexcept {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv_sqrt_n;
}

struct D3QualityMetrics {
    double target_sparsity = 0.0;
    double actual_sparsity = 0.0;
    double tile_bpw = 0.0;
    double weight_snr_db = 0.0;
    double rel_frob_err = 0.0;
    double gemv_cosine = 0.0;
    double gemv_sqnr_db = 0.0;
};

inline D3QualityMetrics evaluate_d3_wht_quality(
    const std::vector<float> &W_orig, // [M, K], K=2048
    const std::vector<float> &x_orig, // [K]
    int M, int K,
    double target_sparsity,
    bool apply_wht,
    double hot_outlier_channel_frac = 0.0) {
    assert(K == 2048);

    // Deterministic Rademacher diagonal D in {-1, +1}^K
    std::vector<float> diag_d(static_cast<std::size_t>(K));
    SplitMix64 rng(202699);
    for (int k = 0; k < K; ++k) diag_d[k] = (rng.next() & 1ULL) ? 1.0f : -1.0f;

    // Identify top hot outlier input channels (by column L2 norm) to preserve in RAM FP16
    std::vector<bool> is_hot_col(static_cast<std::size_t>(K), false);
    if (hot_outlier_channel_frac > 0.0) {
        std::vector<std::pair<double, int>> col_norms(static_cast<std::size_t>(K));
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int m = 0; m < M; ++m) {
                const double v = W_orig[static_cast<std::size_t>(m) * K + k];
                s += v * v;
            }
            col_norms[k] = {s, k};
        }
        const int n_hot = std::max(1, static_cast<int>(std::round(hot_outlier_channel_frac * K)));
        std::partial_sort(col_norms.begin(), col_norms.begin() + n_hot, col_norms.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        for (int i = 0; i < n_hot; ++i) is_hot_col[col_norms[i].second] = true;
    }

    // Exact FP32 reference y_ref = W * x
    std::vector<double> y_ref(static_cast<std::size_t>(M), 0.0);
    for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        const float *row = W_orig.data() + static_cast<std::size_t>(m) * K;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(row[k]) * static_cast<double>(x_orig[k]);
        y_ref[m] = acc;
    }

    // Rotate x -> x_rot = H * D * x if WHT enabled
    std::vector<float> x_rot = x_orig;
    if (apply_wht) {
        for (int k = 0; k < K; ++k) x_rot[k] *= diag_d[k];
        fwht_inplace(x_rot.data(), K);
    }

    double sig_pow = 0.0, err_pow = 0.0;
    double y_dot = 0.0, y_nref = 0.0, y_nhat = 0.0, y_err = 0.0;
    uint64_t total_nnz = 0;
    std::vector<float> row_work(static_cast<std::size_t>(K));
    std::vector<float> abs_vals(static_cast<std::size_t>(K));

    for (int m = 0; m < M; ++m) {
        const float *w_row = W_orig.data() + static_cast<std::size_t>(m) * K;
        double y_hot_contrib = 0.0;

        for (int k = 0; k < K; ++k) {
            if (is_hot_col[k]) {
                y_hot_contrib += static_cast<double>(w_row[k]) * static_cast<double>(x_orig[k]);
                row_work[k] = 0.0f; // stripped into RAM FP16 outlier branch
            } else {
                row_work[k] = w_row[k];
            }
        }

        if (apply_wht) {
            for (int k = 0; k < K; ++k) row_work[k] *= diag_d[k];
            fwht_inplace(row_work.data(), K);
        }

        // Choose exact per-tile deadzone threshold for target_sparsity
        for (int k = 0; k < K; ++k) abs_vals[k] = std::fabs(row_work[k]);
        const int idx_tau = std::clamp(static_cast<int>(target_sparsity * K), 0, K - 1);
        std::nth_element(abs_vals.begin(), abs_vals.begin() + idx_tau, abs_vals.end());
        const float tau = abs_vals[idx_tau];

        // Optimal least-squares ternary scale alpha = mean(|w_i| for |w_i| > tau)
        double sum_abs_nz = 0.0;
        int nnz = 0;
        for (int k = 0; k < K; ++k) {
            if (std::fabs(row_work[k]) > tau) {
                sum_abs_nz += std::fabs(row_work[k]);
                nnz++;
            }
        }
        const float alpha = (nnz > 0) ? static_cast<float>(sum_abs_nz / nnz) : 0.0f;
        total_nnz += static_cast<uint64_t>(nnz);

        double y_q = 0.0;
        for (int k = 0; k < K; ++k) {
            const float w_true = row_work[k];
            const float w_hat = (std::fabs(w_true) > tau) ? ((w_true > 0.0f) ? alpha : -alpha) : 0.0f;
            const double diff = static_cast<double>(w_true) - static_cast<double>(w_hat);
            sig_pow += static_cast<double>(w_true) * static_cast<double>(w_true);
            err_pow += diff * diff;
            y_q += static_cast<double>(w_hat) * static_cast<double>(x_rot[k]);
        }

        // Account for hot channels' exact signal power too
        for (int k = 0; k < K; ++k) {
            if (is_hot_col[k]) sig_pow += static_cast<double>(w_row[k]) * static_cast<double>(w_row[k]);
        }

        const double y_hat = y_q + y_hot_contrib;
        const double dy = y_ref[m] - y_hat;
        y_dot  += y_ref[m] * y_hat;
        y_nref += y_ref[m] * y_ref[m];
        y_nhat += y_hat * y_hat;
        y_err  += dy * dy;
    }

    const double total_w = static_cast<double>(M) * K;
    const double actual_nnz_frac = static_cast<double>(total_nnz) / total_w;
    // Exact D3Tile2048 bytes: 256B mask + 4B header + ceil(nnz/8) signs
    const double avg_bytes_per_tile = 256.0 + 4.0 + std::ceil((actual_nnz_frac * 2048.0) / 8.0);

    D3QualityMetrics res;
    res.target_sparsity = target_sparsity;
    res.actual_sparsity = 1.0 - actual_nnz_frac;
    res.tile_bpw = (avg_bytes_per_tile * 8.0) / 2048.0;
    res.weight_snr_db = 10.0 * std::log10(sig_pow / std::max(err_pow, 1e-18));
    res.rel_frob_err = std::sqrt(err_pow / std::max(sig_pow, 1e-18));
    res.gemv_cosine = y_dot / (std::sqrt(y_nref) * std::sqrt(std::max(y_nhat, 1e-18)));
    res.gemv_sqnr_db = 10.0 * std::log10(y_nref / std::max(y_err, 1e-18));
    return res;
}

} // namespace n100
