#pragma once

#include "kernel_vnni_dpbusd.hpp"
#include "memory_allocator.hpp"
#include "ternary_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "platform/simd.hpp"
#include <limits>
#include <numeric>
#include <vector>

namespace n100 {

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ============================================================================
// Conservative INT4 Tropical (max, +) Bounding Envelope Page (D = 128)
// Stores component-wise [k_min, k_max] quantized to unsigned INT4 [0..15] with
// floor(min) and ceil(max) so dequantized box strictly encloses all keys in page.
// Size per 128-token page: 128 bytes packed nibbles + 8 bytes metadata = 136 B
// (aligned to 144 B; 128 pages x 8 KV heads x 32 layers = 4.50 MiB < 6 MiB L3!).
// ============================================================================
struct alignas(32) TropicalPageInt4 {
    // 128 dims: low nibble = q_min[c] in [0..15], high nibble = q_max[c] in [0..15]
    uint8_t bounds[128];
    float lo;
    float scale;
    float _pad[6]; // total 160 bytes (5 * 32B aligned for AVX2 loads)
};

static_assert(sizeof(TropicalPageInt4) == 160, "TropicalPageInt4 should be 160 bytes");

struct TropicalHeadIndex {
    int seq_len = 0;
    int block_size = 128;
    int num_blocks = 0;
    int head_dim = 128;
    AlignedBuffer<TropicalPageInt4> pages;
};

inline TropicalHeadIndex build_tropical_index_from_fp16(
    const uint16_t *k_fp16, int seq_len, int block_size = 128, int head_dim = 128) {
    TropicalHeadIndex idx;
    idx.seq_len = seq_len;
    idx.block_size = block_size;
    idx.num_blocks = seq_len / block_size;
    idx.head_dim = head_dim;
    idx.pages = AlignedBuffer<TropicalPageInt4>(static_cast<std::size_t>(idx.num_blocks), false);

    float kmin[128], kmax[128], tmp[8];

    for (int b = 0; b < idx.num_blocks; ++b) {
        for (int c = 0; c < 128; ++c) {
            kmin[c] = std::numeric_limits<float>::infinity();
            kmax[c] = -std::numeric_limits<float>::infinity();
        }
        const int t0 = b * block_size;
        for (int t = 0; t < block_size; ++t) {
            const uint16_t *kp = k_fp16 + static_cast<std::size_t>(t0 + t) * 128ULL;
            for (int c = 0; c < 128; c += 8) {
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c));
                const __m256 f8 = _mm256_cvtph_ps(h8);
                _mm256_storeu_ps(tmp, f8);
                for (int j = 0; j < 8; ++j) {
                    if (tmp[j] < kmin[c + j]) kmin[c + j] = tmp[j];
                    if (tmp[j] > kmax[c + j]) kmax[c + j] = tmp[j];
                }
            }
        }

        float lo = kmin[0], hi = kmax[0];
        for (int c = 1; c < 128; ++c) {
            if (kmin[c] < lo) lo = kmin[c];
            if (kmax[c] > hi) hi = kmax[c];
        }
        float scale = (hi - lo) / 15.0f;
        if (scale < 1e-8f) scale = 1e-8f;
        const float inv_scale = 1.0f / scale;

        TropicalPageInt4 &pg = idx.pages[static_cast<std::size_t>(b)];
        pg.lo = lo;
        pg.scale = scale;

        for (int c = 0; c < 128; ++c) {
            int qlo = static_cast<int>(std::floor((kmin[c] - lo) * inv_scale));
            int qhi = static_cast<int>(std::ceil((kmax[c] - lo) * inv_scale));
            qlo = std::clamp(qlo, 0, 15);
            qhi = std::clamp(qhi, 0, 15);
            pg.bounds[c] = static_cast<uint8_t>((qhi << 4) | qlo);
        }
    }
    return idx;
}

// ============================================================================
// T1: AVX2 FP32 Tropical (max, +) Sieve using explicit _mm256_max_ps!
// Computes exact sum_{c=0}^{127} max(q[c] * k_min_hat[c], q[c] * k_max_hat[c]).
// ============================================================================
inline void score_tropical_avx2_fp32(
    const TropicalHeadIndex &idx, const float *q, float *out_scores) {
    const int nb = idx.num_blocks;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    for (int b = 0; b < nb; ++b) {
        const TropicalPageInt4 &pg = idx.pages[static_cast<std::size_t>(b)];
        const __m256 vlo = _mm256_set1_ps(pg.lo);
        const __m256 vsc = _mm256_set1_ps(pg.scale);
        __m256 acc = _mm256_setzero_ps();

        for (int c = 0; c < 128; c += 8) {
            // Load 8 bytes (8 dims of packed [q_max:4 | q_min:4])
            const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pg.bounds + c));
            const __m128i qlo_u8 = _mm_and_si128(packed, mask_0f);
            const __m128i qhi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);

            const __m256 klo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo_u8)), vsc, vlo);
            const __m256 khi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi_u8)), vsc, vlo);
            const __m256 qv  = _mm256_loadu_ps(q + c);

            const __m256 prod_lo = _mm256_mul_ps(qv, klo);
            const __m256 prod_hi = _mm256_mul_ps(qv, khi);
            acc = _mm256_add_ps(acc, _mm256_max_ps(prod_lo, prod_hi));
        }
        out_scores[b] = hsum256_ps(acc);
    }
}

// ============================================================================
// T2: AVX-VNNI INT4 Tropical (max, +) Sieve using pre-split q_pos / q_neg + vpdpbusd!
// Algebraic identity:
//   sum max(q * (lo + s*qmin), q * (lo + s*qmax))
//   = lo * sum(q) + s * (dot(q_pos, qmax) + dot(q_neg, qmin))
// Only 8 vpdpbusd instructions per 128-token KV page!
// ============================================================================
struct TropicalQuerySplitI8 {
    alignas(32) int8_t q_pos[128]; // >= 0
    alignas(32) int8_t q_neg[128]; // <= 0
    float q_scale = 1.0f;
    float q_sum = 0.0f;
};

inline TropicalQuerySplitI8 prepare_tropical_query_i8(const float *q) {
    TropicalQuerySplitI8 qs;
    float max_abs = 0.0f;
    float sum = 0.0f;
    for (int c = 0; c < 128; ++c) {
        const float a = std::fabs(q[c]);
        if (a > max_abs) max_abs = a;
        sum += q[c];
    }
    const float sc = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    const float inv = 1.0f / sc;
    qs.q_scale = sc;
    qs.q_sum = sum;
    for (int c = 0; c < 128; ++c) {
        if (q[c] >= 0.0f) {
            qs.q_pos[c] = static_cast<int8_t>(std::min(127, static_cast<int>(std::ceil(q[c] * inv))));
            qs.q_neg[c] = 0;
        } else {
            qs.q_pos[c] = 0;
            // Conservative toward -infinity so q_neg * k_min never underestimates
            qs.q_neg[c] = static_cast<int8_t>(std::max(-127, static_cast<int>(std::floor(q[c] * inv))));
        }
    }
    return qs;
}

inline void score_tropical_vnni_i8(
    const TropicalHeadIndex &idx, const TropicalQuerySplitI8 &qs, float *out_scores) {
    const int nb = idx.num_blocks;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    const __m256i qp0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_pos + 0));
    const __m256i qp1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_pos + 32));
    const __m256i qp2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_pos + 64));
    const __m256i qp3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_pos + 96));

    const __m256i qn0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_neg + 0));
    const __m256i qn1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_neg + 32));
    const __m256i qn2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_neg + 64));
    const __m256i qn3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qs.q_neg + 96));

    for (int b = 0; b < nb; ++b) {
        const TropicalPageInt4 &pg = idx.pages[static_cast<std::size_t>(b)];
        const uint8_t *bp = pg.bounds;

        const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bp + 0));
        const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bp + 32));
        const __m256i b2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bp + 64));
        const __m256i b3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bp + 96));

        __m256i acc = _mm256_setzero_si256();
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(b0, 4), mask_0f), qp0);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(b0, mask_0f), qn0);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(b1, 4), mask_0f), qp1);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(b1, mask_0f), qn1);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(b2, 4), mask_0f), qp2);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(b2, mask_0f), qn2);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(b3, 4), mask_0f), qp3);
        acc = _mm256_dpbusd_epi32(acc, _mm256_and_si256(b3, mask_0f), qn3);

        const int32_t dot_i32 = hsum256_epi32(acc);
        out_scores[b] = pg.lo * qs.q_sum + pg.scale * qs.q_scale * static_cast<float>(dot_i32);
    }
}

// ============================================================================
// S0: Naive 64-bit Random Hyperplane SimHash over Block Centroids (Negative Baseline)
// Demonstrates why averaging keys washes out sharp needles!
// ============================================================================
struct SimHashCentroidIndex {
    int num_blocks = 0;
    std::vector<float> hyperplanes; // 64 x 128
    std::vector<uint64_t> hashes;
};

inline SimHashCentroidIndex build_simhash_centroid_index(
    const uint16_t *k_fp16, int seq_len, int block_size = 128, uint64_t seed = 999) {
    SimHashCentroidIndex idx;
    idx.num_blocks = seq_len / block_size;
    idx.hyperplanes.resize(64ULL * 128ULL);
    idx.hashes.resize(static_cast<std::size_t>(idx.num_blocks));

    SplitMix64 rng(seed);
    for (float &v : idx.hyperplanes) {
        // Rademacher +/-1 random projection
        v = (rng.next() & 1ULL) ? 1.0f : -1.0f;
    }

    float mean[128], tmp[8];
    const float inv_bs = 1.0f / static_cast<float>(block_size);
    for (int b = 0; b < idx.num_blocks; ++b) {
        std::fill(mean, mean + 128, 0.0f);
        const int t0 = b * block_size;
        for (int t = 0; t < block_size; ++t) {
            const uint16_t *kp = k_fp16 + static_cast<std::size_t>(t0 + t) * 128ULL;
            for (int c = 0; c < 128; c += 8) {
                _mm256_storeu_ps(tmp, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c))));
                for (int j = 0; j < 8; ++j) mean[c + j] += tmp[j];
            }
        }
        for (int c = 0; c < 128; ++c) mean[c] *= inv_bs;

        uint64_t h = 0;
        for (int bit = 0; bit < 64; ++bit) {
            float dot = 0.0f;
            const float *hp = idx.hyperplanes.data() + static_cast<std::size_t>(bit) * 128ULL;
            for (int c = 0; c < 128; ++c) dot += mean[c] * hp[c];
            if (dot >= 0.0f) h |= (1ULL << bit);
        }
        idx.hashes[static_cast<std::size_t>(b)] = h;
    }
    return idx;
}

inline void score_simhash_centroids(const SimHashCentroidIndex &idx, const float *q, float *out_scores) {
    uint64_t qh = 0;
    for (int bit = 0; bit < 64; ++bit) {
        float dot = 0.0f;
        const float *hp = idx.hyperplanes.data() + static_cast<std::size_t>(bit) * 128ULL;
        for (int c = 0; c < 128; ++c) dot += q[c] * hp[c];
        if (dot >= 0.0f) qh |= (1ULL << bit);
    }
    for (int b = 0; b < idx.num_blocks; ++b) {
        out_scores[b] = static_cast<float>(64 - __builtin_popcountll(qh ^ idx.hashes[static_cast<std::size_t>(b)]));
    }
}

// ============================================================================
// F0: AVX2 + F16C Attention over Selected KV Blocks (or Full 100% Brute-Force)
// ============================================================================
inline void attention_fp16_blocks_avx2(
    const uint16_t *k_fp16,
    const uint16_t *v_fp16,
    const float *q,
    const int *block_ids,
    int num_selected_blocks,
    int block_size,
    float inv_sqrt_d,
    float *out_vec,
    std::vector<float> &logits_scratch) {
    const int total_toks = num_selected_blocks * block_size;
    if (static_cast<int>(logits_scratch.size()) < total_toks) {
        logits_scratch.resize(static_cast<std::size_t>(total_toks));
    }

    // 1. Compute Q * K^T over selected blocks using hardware F16C + FMA3
    float max_logit = -1e30f;
    int pos = 0;
    for (int bi = 0; bi < num_selected_blocks; ++bi) {
        const int t0 = block_ids[bi] * block_size;
        for (int t = 0; t < block_size; ++t) {
            const uint16_t *kp = k_fp16 + static_cast<std::size_t>(t0 + t) * 128ULL;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int c = 0; c < 128; c += 16) {
                const __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c)));
                const __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kp + c + 8)));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + c),     k0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + c + 8), k1, a1);
            }
            const float l = hsum256_ps(_mm256_add_ps(a0, a1)) * inv_sqrt_d;
            logits_scratch[static_cast<std::size_t>(pos++)] = l;
            if (l > max_logit) max_logit = l;
        }
    }

    // 2. Softmax
    float sum_exp = 0.0f;
    for (int i = 0; i < total_toks; ++i) {
        const float e = std::exp(logits_scratch[static_cast<std::size_t>(i)] - max_logit);
        logits_scratch[static_cast<std::size_t>(i)] = e;
        sum_exp += e;
    }
    const float inv_sum = 1.0f / sum_exp;

    // 3. Weighted sum over V
    std::fill(out_vec, out_vec + 128, 0.0f);
    pos = 0;
    for (int bi = 0; bi < num_selected_blocks; ++bi) {
        const int t0 = block_ids[bi] * block_size;
        for (int t = 0; t < block_size; ++t) {
            const float w = logits_scratch[static_cast<std::size_t>(pos++)] * inv_sum;
            if (w < 1e-7f) continue; // fast skip near-zero weights
            const __m256 vw = _mm256_set1_ps(w);
            const uint16_t *vp = v_fp16 + static_cast<std::size_t>(t0 + t) * 128ULL;
            for (int c = 0; c < 128; c += 8) {
                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vp + c)));
                const __m256 cur = _mm256_loadu_ps(out_vec + c);
                _mm256_storeu_ps(out_vec + c, _mm256_fmadd_ps(vw, vv, cur));
            }
        }
    }
}

} // namespace n100
