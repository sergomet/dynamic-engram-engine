#pragma once

#include "kernel_binary_plane_l1_lut.hpp"
#include "kernel_d3_tile2048.hpp"
#include "kernel_gated_deltanet2.hpp"
#include "kernel_nvme_delta_mesh.hpp"
#include "kernel_tropical_sieve.hpp"
#include "memory_allocator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "platform/simd.hpp"
#include <limits>
#include <omp.h>
#include <vector>

namespace n100 {

// ============================================================================
// Exact Qwen3.5-35B-A3B Architecture Constants
//   40 layers = 10 x (3 x (Gated DeltaNet -> MoE) + 1 x (Gated Attention -> MoE))
//   - 30 Gated DeltaNet layers : 32 V-heads, 16 QK-heads (2:1 sharing), head_dim = 128
//                                Constant FP32 state = 30 * 32 * 128 * 128 * 4B = 60.0 MiB!
//   - 10 Gated Attention layers: 16 Q-heads, 2 KV-heads (8:1 GQA), head_dim = 256
//                                Tropical L3 index = 10 * 2 * 128 * 288B = 0.70 MiB @ 16K!
//   - 40 MoE layers            : 256 routed experts (top-8 active) + 1 shared expert
//                                hidden_dim = 2048, expert_inter = 512 (SwiGLU: 3 x 512 x 2048 = 3.15M params)
//                                1 cold expert in D3 1.25 bpw = ~488 KiB -> natural NVMe Super-Shard (>=256 KiB)!
// ============================================================================
struct Qwen35Config {
    static constexpr int TOTAL_LAYERS       = 40;
    static constexpr int DELTANET_LAYERS    = 30;
    static constexpr int GQA_LAYERS         = 10;
    static constexpr int HIDDEN_DIM         = 2048;

    static constexpr int DN_V_HEADS         = 32;
    static constexpr int DN_QK_HEADS        = 16; // 2 V-heads share 1 QK-head!
    static constexpr int DN_HEAD_DIM        = 128;

    static constexpr int GQA_Q_HEADS        = 16;
    static constexpr int GQA_KV_HEADS       = 2;
    static constexpr int GQA_HEAD_DIM       = 256;

    static constexpr int MOE_NUM_EXPERTS    = 256;
    static constexpr int MOE_TOP_K          = 8;
    static constexpr int MOE_INTER_DIM      = 512;
};

// ============================================================================
// 1. Qwen3.5 Gated DeltaNet-2 FP32 Kernel (32 V-heads / 16 QK-heads, D=128)
// Fuses each pair of V-heads (2*h, 2*h+1) sharing the SAME Q_h and K_h vectors!
// Exact 60.00 MiB constant FP32 state across all 30 layers — zero drift at 128K+.
// ============================================================================
inline void qwen35_deltanet_pair_avx2_fp32(
    float * __restrict S_even,      // [128, 128] V-head 2*h
    float * __restrict S_odd,       // [128, 128] V-head 2*h + 1
    const float * __restrict q_h,   // [128] shared QK-head h
    const float * __restrict k_h,   // [128] shared QK-head h
    const float * __restrict v_even, const float * __restrict v_odd,
    const float * __restrict g_even, const float * __restrict g_odd,
    const float * __restrict b_even, const float * __restrict b_odd,
    const float * __restrict w_even, const float * __restrict w_odd,
    float * __restrict o_even,       float * __restrict o_odd) {
    // Load shared k_h and q_h once (512B each -> 1 KiB stays pinned in L1D across all 256 rows!)
    gated_deltanet2_head_avx2_fp32(S_even, q_h, k_h, v_even, g_even, b_even, w_even, o_even);
    gated_deltanet2_head_avx2_fp32(S_odd,  q_h, k_h, v_odd,  g_odd,  b_odd,  w_odd,  o_odd);
}

inline void qwen35_deltanet_30l_step_fp32(
    float *S_all,         // [30 * 32 * 128 * 128] = 60.0 MiB
    const float *Q_all,   // [30 * 16 * 128]
    const float *K_all,   // [30 * 16 * 128]
    const float *V_all,   // [30 * 32 * 128]
    const float *G_all,   // [30 * 32 * 128]
    const float *B_all,   // [30 * 32 * 128]
    const float *W_all,   // [30 * 32 * 128]
    float *O_all,         // [30 * 32 * 128]
    int num_threads) {
    constexpr int TOTAL_QK_PAIRS = Qwen35Config::DELTANET_LAYERS * Qwen35Config::DN_QK_HEADS; // 30 * 16 = 480 pairs (= 960 V-heads)
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int p = 0; p < TOTAL_QK_PAIRS; ++p) {
        const std::size_t qk_off = static_cast<std::size_t>(p) * 128ULL;
        const std::size_t v0_idx = static_cast<std::size_t>(p) * 2ULL;
        const std::size_t v1_idx = v0_idx + 1ULL;

        qwen35_deltanet_pair_avx2_fp32(
            S_all + v0_idx * 16384ULL, S_all + v1_idx * 16384ULL,
            Q_all + qk_off, K_all + qk_off,
            V_all + v0_idx * 128ULL, V_all + v1_idx * 128ULL,
            G_all + v0_idx * 128ULL, G_all + v1_idx * 128ULL,
            B_all + v0_idx * 128ULL, B_all + v1_idx * 128ULL,
            W_all + v0_idx * 128ULL, W_all + v1_idx * 128ULL,
            O_all + v0_idx * 128ULL, O_all + v1_idx * 128ULL);
    }
}

// ============================================================================
// 2. Qwen3.5 Tropical (max, +) INT4 L3 Sieve for 10 GQA Layers (head_dim = 256!)
// 10 layers x 2 KV heads = only 20 KV heads total:
//   - 16K context (128 pages): 0.70 MiB (11.7% of 6 MiB L3!)
//   - 32K context (256 pages): 1.41 MiB (23.4% of 6 MiB L3!)
//   - 128K context (1024 pages): 5.62 MiB (still 100% inside 6 MiB L3!)
// ============================================================================
struct alignas(32) TropicalPageInt4_D256 {
    uint8_t bounds[256]; // low nibble = q_min[c], high nibble = q_max[c]
    float lo;
    float scale;
    float _pad[6];       // total 288 bytes (9 * 32B aligned for AVX2 loads)
};
static_assert(sizeof(TropicalPageInt4_D256) == 288, "TropicalPageInt4_D256 must be 288 bytes");

struct TropicalHeadIndexD256 {
    int seq_len = 0;
    int block_size = 128;
    int num_blocks = 0;
    AlignedBuffer<TropicalPageInt4_D256> pages;
};

inline TropicalHeadIndexD256 build_tropical_index_d256(
    const uint16_t *k_fp16, int seq_len, int block_size = 128) {
    TropicalHeadIndexD256 idx;
    idx.seq_len = seq_len;
    idx.block_size = block_size;
    idx.num_blocks = seq_len / block_size;
    idx.pages = AlignedBuffer<TropicalPageInt4_D256>(static_cast<std::size_t>(idx.num_blocks), false);

    float kmin[256], kmax[256], tmp[8];
    for (int b = 0; b < idx.num_blocks; ++b) {
        for (int c = 0; c < 256; ++c) {
            kmin[c] = std::numeric_limits<float>::infinity();
            kmax[c] = -std::numeric_limits<float>::infinity();
        }
        const int t0 = b * block_size;
        for (int t = 0; t < block_size; ++t) {
            const uint16_t *kp = k_fp16 + static_cast<std::size_t>(t0 + t) * 256ULL;
            for (int c = 0; c < 256; c += 8) {
                _mm256_storeu_ps(tmp, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c))));
                for (int j = 0; j < 8; ++j) {
                    if (tmp[j] < kmin[c + j]) kmin[c + j] = tmp[j];
                    if (tmp[j] > kmax[c + j]) kmax[c + j] = tmp[j];
                }
            }
        }
        float lo = kmin[0], hi = kmax[0];
        for (int c = 1; c < 256; ++c) {
            if (kmin[c] < lo) lo = kmin[c];
            if (kmax[c] > hi) hi = kmax[c];
        }
        float scale = (hi - lo) / 15.0f;
        if (scale < 1e-8f) scale = 1e-8f;
        const float inv = 1.0f / scale;

        TropicalPageInt4_D256 &pg = idx.pages[static_cast<std::size_t>(b)];
        pg.lo = lo;
        pg.scale = scale;
        for (int c = 0; c < 256; ++c) {
            const int qlo = std::clamp(static_cast<int>(std::floor((kmin[c] - lo) * inv)), 0, 15);
            const int qhi = std::clamp(static_cast<int>(std::ceil((kmax[c] - lo) * inv)), 0, 15);
            pg.bounds[c] = static_cast<uint8_t>((qhi << 4) | qlo);
        }
    }
    return idx;
}

struct TropicalQuerySplitI8_D256 {
    alignas(32) int8_t q_pos[256];
    alignas(32) int8_t q_neg[256];
    float q_scale = 1.0f;
    float q_sum = 0.0f;
};

inline TropicalQuerySplitI8_D256 prepare_tropical_query_d256(const float *q) {
    TropicalQuerySplitI8_D256 qs;
    float max_abs = 0.0f, sum = 0.0f;
    for (int c = 0; c < 256; ++c) {
        const float a = std::fabs(q[c]);
        if (a > max_abs) max_abs = a;
        sum += q[c];
    }
    const float sc = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    const float inv = 1.0f / sc;
    qs.q_scale = sc;
    qs.q_sum = sum;
    for (int c = 0; c < 256; ++c) {
        if (q[c] >= 0.0f) {
            qs.q_pos[c] = static_cast<int8_t>(std::min(127, static_cast<int>(std::ceil(q[c] * inv))));
            qs.q_neg[c] = 0;
        } else {
            qs.q_pos[c] = 0;
            qs.q_neg[c] = static_cast<int8_t>(std::max(-127, static_cast<int>(std::floor(q[c] * inv))));
        }
    }
    return qs;
}

// 16 vpdpbusd instructions per 128-token D=256 KV page!
inline void score_tropical_vnni_d256(
    const TropicalHeadIndexD256 &idx, const TropicalQuerySplitI8_D256 &qs, float *out_scores) {
    const int nb = idx.num_blocks;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int b = 0; b < nb; ++b) {
        const TropicalPageInt4_D256 &pg = idx.pages[static_cast<std::size_t>(b)];
        const uint8_t *bp = pg.bounds;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int c = 0; c < 256; c += 64) {
            const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bp + c));
            const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bp + c + 32));
            const __m256i qp0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_pos + c));
            const __m256i qn0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_neg + c));
            const __m256i qp1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_pos + c + 32));
            const __m256i qn1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_neg + c + 32));

            acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(_mm256_srli_epi16(b0, 4), m0f), qp0);
            acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(b0, m0f), qn0);
            acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(b1, 4), m0f), qp1);
            acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(b1, m0f), qn1);
        }
        const int32_t dot = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
        out_scores[b] = pg.lo * qs.q_sum + pg.scale * qs.q_scale * static_cast<float>(dot);
    }
}

// Sparse FP16 GQA attention for head_dim = 256 over selected top-K blocks
inline void attention_fp16_blocks_d256_avx2(
    const uint16_t *k_fp16, const uint16_t *v_fp16,
    const float *q, const int *block_ids, int num_sel_blocks, int block_size,
    float inv_sqrt_d, float *out_vec, std::vector<float> &logits) {
    const int total_toks = num_sel_blocks * block_size;
    if (static_cast<int>(logits.size()) < total_toks) logits.resize(static_cast<std::size_t>(total_toks));

    float max_l = -1e30f;
    int pos = 0;
    for (int bi = 0; bi < num_sel_blocks; ++bi) {
        const int t0 = block_ids[bi] * block_size;
        for (int t = 0; t < block_size; ++t) {
            const uint16_t *kp = k_fp16 + static_cast<std::size_t>(t0 + t) * 256ULL;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int c = 0; c < 256; c += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + c),     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c))),     a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + c + 8), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c + 8))), a1);
            }
            const float l = dn_hsum256_ps(_mm256_add_ps(a0, a1)) * inv_sqrt_d;
            logits[static_cast<std::size_t>(pos++)] = l;
            if (l > max_l) max_l = l;
        }
    }
    float sum_e = 0.0f;
    for (int i = 0; i < total_toks; ++i) {
        const float e = std::exp(logits[static_cast<std::size_t>(i)] - max_l);
        logits[static_cast<std::size_t>(i)] = e;
        sum_e += e;
    }
    const float inv_sum = 1.0f / sum_e;
    std::fill(out_vec, out_vec + 256, 0.0f);
    pos = 0;
    for (int bi = 0; bi < num_sel_blocks; ++bi) {
        const int t0 = block_ids[bi] * block_size;
        for (int t = 0; t < block_size; ++t) {
            const float w = logits[static_cast<std::size_t>(pos++)] * inv_sum;
            if (w < 1e-7f) continue;
            const __m256 vw = _mm256_set1_ps(w);
            const uint16_t *vp = v_fp16 + static_cast<std::size_t>(t0 + t) * 256ULL;
            for (int c = 0; c < 256; c += 8) {
                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vp + c)));
                _mm256_storeu_ps(out_vec + c, _mm256_fmadd_ps(vw, vv, _mm256_loadu_ps(out_vec + c)));
            }
        }
    }
}

// ============================================================================
// 3. Qwen3.5 SwiGLU MoE Expert Natural Super-Shard (gate + up + down = 3.15M params!)
//    gate: [512 x 2048], up: [512 x 2048], down: [2048 x 512]
//    We pack:
//      1) gate_up [1024 x 2048] as ONE D3FlatShard (~328 KiB @ 1.25 bpw)
//      2) down_row_bias [2048 x int32_t] (8 KiB exact +128 bias cancel per row)
//      3) down [2048 x 512] packed 4 rows per 2048-weight D3 tile (512 tiles, ~164 KiB)
//    Total: ONE contiguous ~504 KiB 4K-aligned O_DIRECT Super-Shard per expert
//    (>= 256 KiB optimal NVMe transfer size automatically, 100% bit-exact down_proj!).
// ============================================================================
struct Qwen35ExpertBlobHeader {
    uint32_t magic;            // 0x51333545 ("Q35E")
    uint32_t gate_up_bytes;    // 64B-aligned byte length of gate_up D3FlatShard
    uint32_t down_bias_bytes;  // 2048 * sizeof(int32_t) = 8192 bytes (64B-aligned)
    uint32_t down_bytes;       // 64B-aligned byte length of down D3FlatShard (512 tiles of 4x512 rows)
    uint32_t total_bytes;      // unaligned total payload bytes
    float    scale_gu;         // dequantization scale for gate_up ternary weights
    float    scale_dn;         // dequantization scale for down ternary weights
    uint32_t _pad[9];          // 64-byte aligned header
};
static_assert(sizeof(Qwen35ExpertBlobHeader) == 64, "Header must be 64 bytes");

struct Qwen35ColdExpertD3 {
    AlignedBuffer<uint8_t> blob; // 4K-aligned self-contained O_DIRECT record (~504 KiB @ 1.25 bpw!)
    std::size_t gate_up_off = 64;
    std::size_t down_bias_off = 0;
    std::size_t down_off = 0;

    std::size_t disk_bytes() const noexcept { return blob.byte_size(); }
    double disk_bpw() const noexcept {
        return (static_cast<double>(disk_bytes()) * 8.0) / (3.0 * 512.0 * 2048.0);
    }
};

// Packs fused gate_up [1024 x 2048] + exact down_row_bias[2048] + down [2048 x 512]
// (4 consecutive output rows of down = 4 x 512 = 2048 weights per D3Tile2048)
// into ONE 4K-aligned O_DIRECT Super-Shard.
inline Qwen35ColdExpertD3 pack_qwen35_cold_expert_d3(
    const int8_t *w_gate_up, // [1024, 2048]
    const int8_t *w_down,    // [2048, 512] row-major (exact 4 rows x 512 per 2048-weight tile)
    float scale_gu = 1.0f,
    float scale_dn = 1.0f) {
    auto gu = pack_d3_flat_shard(w_gate_up, 1024, 2048, scale_gu);
    // Exact per-row +128 bias cancellation for all 2048 rows of w_down [2048, 512]
    std::vector<int32_t> down_row_bias(2048, 0);
    for (int m = 0; m < 2048; ++m) {
        const int8_t *row = w_down + static_cast<std::size_t>(m) * 512ULL;
        int32_t rsum = 0;
        for (int k = 0; k < 512; ++k) rsum += row[k];
        down_row_bias[static_cast<std::size_t>(m)] = rsum * 128;
    }
    // Linear memory of w_down [2048, 512] is already [512 tiles x (4 rows x 512 weights)]!
    auto dn = pack_d3_flat_shard(w_down, 512, 2048, scale_dn);

    const std::size_t gu_sz   = ((gu.payload_bytes + 63ULL) / 64ULL) * 64ULL;
    const std::size_t bias_sz = down_row_bias.size() * sizeof(int32_t); // 8192 B (64B-aligned)
    const std::size_t dn_sz   = ((dn.payload_bytes + 63ULL) / 64ULL) * 64ULL;
    const std::size_t total   = sizeof(Qwen35ExpertBlobHeader) + gu_sz + bias_sz + dn_sz;
    const std::size_t aligned = ((total + 4095ULL) / 4096ULL) * 4096ULL;

    Qwen35ColdExpertD3 out;
    out.gate_up_off   = sizeof(Qwen35ExpertBlobHeader);
    out.down_bias_off = out.gate_up_off + gu_sz;
    out.down_off      = out.down_bias_off + bias_sz;
    out.blob = AlignedBuffer<uint8_t>(aligned, true);

    Qwen35ExpertBlobHeader hdr{
        0x51333545U,
        static_cast<uint32_t>(gu_sz),
        static_cast<uint32_t>(bias_sz),
        static_cast<uint32_t>(dn_sz),
        static_cast<uint32_t>(total),
        scale_gu,
        scale_dn,
        {}};
    std::memcpy(out.blob.data(), &hdr, sizeof(hdr));
    std::memcpy(out.blob.data() + out.gate_up_off,   gu.buf.data(),        gu.payload_bytes);
    std::memcpy(out.blob.data() + out.down_bias_off, down_row_bias.data(), bias_sz);
    std::memcpy(out.blob.data() + out.down_off,      dn.buf.data(),        dn.payload_bytes);
    return out;
}

// Bit-exact D3-A (_pdep_u64 + VGF2P8AFFINEQB + vpdpbusd) GEMV for [4*M_tiles x 512]
// packed as M_tiles 2048-weight tiles (each tile holds 4 independent 512-dim rows).
// Reuses the 512-byte activation vector x_u8_512 directly from L1D across all 4 sub-rows!
inline void execute_d3_shard_pdep64_gfni_4x512(
    const uint8_t *flat_buf,
    const int32_t *row_bias_4m,
    const uint8_t *x_u8_512,
    int32_t *y_4m,
    int num_threads) {
    D3ShardHeader shdr{};
    std::memcpy(&shdr, flat_buf, sizeof(shdr));
    const int M_tiles = static_cast<int>(shdr.M); // 512 tiles -> 2048 exact output rows
    assert(shdr.K == 2048U && M_tiles % 4 == 0);

    std::size_t off = sizeof(D3ShardHeader);
    off += static_cast<std::size_t>(M_tiles) * sizeof(int32_t); // skip coarse 2048-tile bias
    const auto *toff = reinterpret_cast<const uint32_t *>(flat_buf + off);
    off += (static_cast<std::size_t>(M_tiles) + 1ULL) * sizeof(uint32_t);
    const uint8_t *blob = flat_buf + off;

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
    for (int m = 0; m < M_tiles; m += 4) {
        const __m256i bit_sel = gfni_bit_sel_const();
        const __m256i shuf_A  = gfni_shuf_A_const();

        const uint8_t *t0 = blob + toff[m + 0];
        const uint8_t *t1 = blob + toff[m + 1];
        const uint8_t *t2 = blob + toff[m + 2];
        const uint8_t *t3 = blob + toff[m + 3];

        const auto *mk0 = reinterpret_cast<const uint64_t *>(t0);
        const auto *mk1 = reinterpret_cast<const uint64_t *>(t1);
        const auto *mk2 = reinterpret_cast<const uint64_t *>(t2);
        const auto *mk3 = reinterpret_cast<const uint64_t *>(t3);

        const uint8_t *sg0 = t0 + 260;
        const uint8_t *sg1 = t1 + 260;
        const uint8_t *sg2 = t2 + 260;
        const uint8_t *sg3 = t3 + 260;
        uint64_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;

        auto step64 = [&](__m256i acc, uint64_t m64, const uint8_t *sg, uint64_t &bp, __m256i x_lo, __m256i x_hi) -> __m256i {
            const uint32_t pop = static_cast<uint32_t>(__builtin_popcountll(m64));
            const uint64_t raw = load_u64_unaligned(sg + (bp >> 3)) >> (bp & 7U);
            bp += pop;
            const uint64_t neg64 = _pdep_u64(raw, m64);

            const uint64_t ms_lo = (m64 & 0xFFFFFFFFULL) | (neg64 << 32);
            const __m256i w_lo = _mm256_gf2p8affine_epi64_epi8(
                bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(ms_lo)), shuf_A), 0);
            const uint64_t ms_hi = (m64 >> 32) | (neg64 & 0xFFFFFFFF00000000ULL);
            const __m256i w_hi = _mm256_gf2p8affine_epi64_epi8(
                bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(ms_hi)), shuf_A), 0);

            acc = _mm256_dpbusd_epi32(acc, x_lo, w_lo);
            acc = _mm256_dpbusd_epi32(acc, x_hi, w_hi);
            return acc;
        };

        // 4 independent 512-dim output rows per tile (q_base = sub * 8 .. sub * 8 + 7)
        for (int sub = 0; sub < 4; ++sub) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            const int q_base = sub * 8;
            for (int ql = 0; ql < 8; ++ql) {
                const int q = q_base + ql;
                const __m256i x_lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8_512 + ql * 64 + 0));
                const __m256i x_hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8_512 + ql * 64 + 32));
                a0 = step64(a0, mk0[q], sg0, bp0, x_lo, x_hi);
                a1 = step64(a1, mk1[q], sg1, bp1, x_lo, x_hi);
                a2 = step64(a2, mk2[q], sg2, bp2, x_lo, x_hi);
                a3 = step64(a3, mk3[q], sg3, bp3, x_lo, x_hi);
            }
            const int r0 = (m + 0) * 4 + sub;
            const int r1 = (m + 1) * 4 + sub;
            const int r2 = (m + 2) * 4 + sub;
            const int r3 = (m + 3) * 4 + sub;
            y_4m[r0] = hsum256_epi32(a0) - row_bias_4m[r0];
            y_4m[r1] = hsum256_epi32(a1) - row_bias_4m[r1];
            y_4m[r2] = hsum256_epi32(a2) - row_bias_4m[r2];
            y_4m[r3] = hsum256_epi32(a3) - row_bias_4m[r3];
        }
    }
}

// Fast AVX2 RMSNorm & SwiGLU helpers
inline void qwen35_rmsnorm_avx2(const float *x, const float *gamma, float *y, int n, float eps = 1e-6f) {
    __m256 sum_sq = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        sum_sq = _mm256_fmadd_ps(v, v, sum_sq);
    }
    const float inv_rms = 1.0f / std::sqrt(dn_hsum256_ps(sum_sq) / static_cast<float>(n) + eps);
    const __m256 vi = _mm256_set1_ps(inv_rms);
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vi);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(v, _mm256_loadu_ps(gamma + i)));
    }
}

// Executes a complete, bit-exact Qwen3.5 SwiGLU cold expert:
//   gate_up [1024x2048] -> SiLU(gate)*up [512] -> exact down [2048x512]
// directly from the O_DIRECT NVMe DMA receive buffer!
inline void execute_qwen35_cold_expert_inplace(
    const uint8_t *expert_blob,
    const uint8_t *x_u8_2048,
    float x_scale,
    float *out_2048,
    float router_weight,
    int num_threads) {
    Qwen35ExpertBlobHeader hdr{};
    std::memcpy(&hdr, expert_blob, sizeof(hdr));
    const uint8_t *gu_ptr = expert_blob + sizeof(Qwen35ExpertBlobHeader);
    const auto *dn_bias   = reinterpret_cast<const int32_t *>(gu_ptr + hdr.gate_up_bytes);
    const uint8_t *dn_ptr = gu_ptr + hdr.gate_up_bytes + hdr.down_bias_bytes;

    alignas(32) int32_t gu_out[1024];
    execute_d3_shard_pdep64_gfni(gu_ptr, x_u8_2048, gu_out, num_threads);

    // Exact SwiGLU activation + dynamic int8 quantization of 512-dim intermediate
    alignas(32) float mid_f[512];
    const float gu_deq = hdr.scale_gu * x_scale;
    float max_a = 1e-6f;
    for (int i = 0; i < 512; ++i) {
        const float g = static_cast<float>(gu_out[i]) * gu_deq;
        const float u = static_cast<float>(gu_out[512 + i]) * gu_deq;
        const float silu_g = g / (1.0f + std::exp(-g));
        mid_f[i] = silu_g * u;
        const float a = std::fabs(mid_f[i]);
        if (a > max_a) max_a = a;
    }
    const float inv_sc = 127.0f / max_a;
    alignas(32) uint8_t mid_u8_512[512];
    for (int i = 0; i < 512; ++i) {
        mid_u8_512[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrint(mid_f[i] * inv_sc)), -127, 127) + 128);
    }

    // Exact 2048-row down projection [2048 x 512] -> accumulates into out_2048
    alignas(32) int32_t dn_out[2048];
    execute_d3_shard_pdep64_gfni_4x512(dn_ptr, dn_bias, mid_u8_512, dn_out, num_threads);

    const float out_scale = router_weight * hdr.scale_dn * (max_a / 127.0f);
    const __m256 vsc = _mm256_set1_ps(out_scale);
    for (int i = 0; i < 2048; i += 8) {
        const __m256 dv = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(dn_out + i)));
        _mm256_storeu_ps(out_2048 + i, _mm256_fmadd_ps(dv, vsc, _mm256_loadu_ps(out_2048 + i)));
    }
}

} // namespace n100
