#pragma once

#include "kernel_vnni_dpbusd.hpp"
#include "memory_allocator.hpp"
#include "ternary_reference.hpp"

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

// Generates sparse ternary weights in {-1, 0, +1} with target zero probability (e.g. 0.70 or 0.80).
inline void fill_sparse_ternary_weights(int8_t *w, std::size_t count, double sparsity, uint64_t seed) {
    SplitMix64 rng(seed);
    const uint64_t zero_thresh = static_cast<uint64_t>(sparsity * 1e9);
    const uint64_t pos_thresh = zero_thresh + static_cast<uint64_t>(((1.0 - sparsity) * 0.5) * 1e9);
    for (std::size_t i = 0; i < count; ++i) {
        const uint64_t r = rng.next() % 1000000000ULL;
        if (r < zero_thresh) w[i] = 0;
        else if (r < pos_thresh) w[i] = 1;
        else w[i] = -1;
    }
}

// ============================================================================
// Core GFNI Primitive: 1-instruction VGF2P8AFFINEQB ternary bit-plane decoder!
// Input:  mask32  (bit j = 1 iff weight j != 0)
//         minus32 (bit j = 1 iff weight j == -1; invariant: (minus32 & ~mask32) == 0)
// Output: 32 exact signed int8 weights in {-1, 0, +1} in a 256-bit YMM register.
// Proof:  For qword q (bytes m_q, s_q), matrix A has A[7]=m_q, A[0..6]=s_q.
//         With x = 0x8040201008040201ULL:
//           (m=0, s=0) -> 0x00 (0)
//           (m=1, s=0) -> 0x01 (+1)
//           (m=1, s=1) -> 0xFF (-1)
// ============================================================================
inline __m256i gfni_decode_ternary32(uint32_t mask32, uint32_t minus32, __m256i bit_sel, __m256i shuf_A) noexcept {
    const uint64_t ms = static_cast<uint64_t>(mask32) | (static_cast<uint64_t>(minus32) << 32);
    const __m256i ms_vec = _mm256_set1_epi64x(static_cast<long long>(ms));
    const __m256i mat_A = _mm256_shuffle_epi8(ms_vec, shuf_A);
    return _mm256_gf2p8affine_epi64_epi8(bit_sel, mat_A, 0);
}

inline __m256i gfni_bit_sel_const() noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
}

inline __m256i gfni_shuf_A_const() noexcept {
    // Lane 0: qword 0 -> [s0*7, m0], qword 1 -> [s1*7, m1]
    // Lane 1: qword 2 -> [s2*7, m2], qword 3 -> [s3*7, m3]
    return _mm256_setr_epi8(
        4, 4, 4, 4, 4, 4, 4, 0,
        5, 5, 5, 5, 5, 5, 5, 1,
        6, 6, 6, 6, 6, 6, 6, 2,
        7, 7, 7, 7, 7, 7, 7, 3);
}

inline uint64_t load_u64_unaligned(const uint8_t *p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// ============================================================================
// Kernel D1: Pure GFNI (VGF2P8AFFINEQB) + AVX-VNNI vpdpbusd (2.00 bpw baseline)
// Isolates pure GFNI bit-plane decode throughput without entropy coding.
// ============================================================================
struct GfniPlaneWeights {
    int M = 0;
    int K = 0;
    // Per row, per 32-weight chunk: {uint32_t mask32, uint32_t minus32} = 8 bytes (2.00 bpw)
    AlignedBuffer<uint64_t> data;
    AlignedBuffer<int32_t> row_sum_128;

    std::size_t weight_bytes() const noexcept { return data.byte_size(); }
};

inline GfniPlaneWeights pack_gfni_plane_2bpw(const int8_t *w, int M, int K) {
    assert(M % 4 == 0 && K % 32 == 0);
    GfniPlaneWeights out;
    out.M = M;
    out.K = K;
    const int chunks = K / 32;
    out.data = AlignedBuffer<uint64_t>(static_cast<std::size_t>(M) * static_cast<std::size_t>(chunks), true);
    out.row_sum_128 = AlignedBuffer<int32_t>(static_cast<std::size_t>(M), false);

    for (int m = 0; m < M; ++m) {
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        uint64_t *dst = out.data.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(chunks);
        int32_t s = 0;
        for (int c = 0; c < chunks; ++c) {
            uint32_t mask32 = 0, minus32 = 0;
            for (int b = 0; b < 32; ++b) {
                const int8_t v = row[c * 32 + b];
                s += v;
                if (v != 0) mask32 |= (1U << b);
                if (v < 0) minus32 |= (1U << b);
            }
            dst[c] = static_cast<uint64_t>(mask32) | (static_cast<uint64_t>(minus32) << 32);
        }
        out.row_sum_128[static_cast<std::size_t>(m)] = s * 128;
    }
    return out;
}

inline void gemv_gfni_2bpw(const GfniPlaneWeights &W, const uint8_t *x_u8, int32_t *y, int num_threads) {
    const int M = W.M;
    const int K = W.K;
    const int chunks = K / 32;
    const uint64_t *w_base = W.data.data();
    const int32_t *bias = W.row_sum_128.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const uint64_t *r0 = w_base + static_cast<std::size_t>(m + 0) * static_cast<std::size_t>(chunks);
        const uint64_t *r1 = w_base + static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(chunks);
        const uint64_t *r2 = w_base + static_cast<std::size_t>(m + 2) * static_cast<std::size_t>(chunks);
        const uint64_t *r3 = w_base + static_cast<std::size_t>(m + 3) * static_cast<std::size_t>(chunks);

        const __m256i bit_sel = gfni_bit_sel_const();
        const __m256i shuf_A = gfni_shuf_A_const();

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        for (int c = 0; c < chunks; ++c) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + c * 32));
            const __m256i w0 = _mm256_gf2p8affine_epi64_epi8(bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(r0[c])), shuf_A), 0);
            const __m256i w1 = _mm256_gf2p8affine_epi64_epi8(bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(r1[c])), shuf_A), 0);
            const __m256i w2 = _mm256_gf2p8affine_epi64_epi8(bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(r2[c])), shuf_A), 0);
            const __m256i w3 = _mm256_gf2p8affine_epi64_epi8(bit_sel, _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(r3[c])), shuf_A), 0);
            a0 = _mm256_dpbusd_epi32(a0, xv, w0);
            a1 = _mm256_dpbusd_epi32(a1, xv, w1);
            a2 = _mm256_dpbusd_epi32(a2, xv, w2);
            a3 = _mm256_dpbusd_epi32(a3, xv, w3);
        }
        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

// ============================================================================
// Kernel D3: Raw 1-bit Mask + Compact Sign Bitstream + BMI2 pdep + GFNI
// Zero entropy state machine! Exact bitrate = (1.0 + density) bpw:
//   70% zeros -> 1.30 bpw | 80% zeros -> 1.20 bpw.
// ============================================================================
struct DenseMaskPdepGfniWeights {
    int M = 0;
    int K = 0;
    // Per row: chunks uint32_t masks (1.0 bpw)
    AlignedBuffer<uint32_t> masks;
    // Compact sign bitstream (only nonzero weights, packed LSB-first, 8-byte tail pad per row)
    AlignedBuffer<uint8_t> signs;
    AlignedBuffer<uint64_t> sign_row_byte_off;
    AlignedBuffer<int32_t> row_sum_128;

    std::size_t weight_bytes() const noexcept {
        return masks.byte_size() + signs.byte_size();
    }
    double effective_bpw() const noexcept {
        return (static_cast<double>(weight_bytes()) * 8.0) / (static_cast<double>(M) * static_cast<double>(K));
    }
};

inline DenseMaskPdepGfniWeights pack_dense_mask_pdep_gfni(const int8_t *w, int M, int K) {
    assert(M % 4 == 0 && K % 32 == 0);
    DenseMaskPdepGfniWeights out;
    out.M = M;
    out.K = K;
    const int chunks = K / 32;
    out.masks = AlignedBuffer<uint32_t>(static_cast<std::size_t>(M) * static_cast<std::size_t>(chunks), true);
    out.sign_row_byte_off = AlignedBuffer<uint64_t>(static_cast<std::size_t>(M) + 1ULL, false);
    out.row_sum_128 = AlignedBuffer<int32_t>(static_cast<std::size_t>(M), false);

    std::vector<uint8_t> sign_vec;
    sign_vec.reserve(static_cast<std::size_t>(M) * static_cast<std::size_t>(K) / 16ULL);

    for (int m = 0; m < M; ++m) {
        out.sign_row_byte_off[static_cast<std::size_t>(m)] = sign_vec.size();
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        uint32_t *mdst = out.masks.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(chunks);
        int32_t s = 0;

        uint64_t bitbuf = 0;
        int nbits = 0;
        for (int c = 0; c < chunks; ++c) {
            uint32_t mask32 = 0;
            for (int b = 0; b < 32; ++b) {
                const int8_t v = row[c * 32 + b];
                s += v;
                if (v != 0) {
                    mask32 |= (1U << b);
                    const uint64_t is_neg = (v < 0) ? 1ULL : 0ULL;
                    bitbuf |= (is_neg << nbits);
                    nbits++;
                    if (nbits == 8) {
                        sign_vec.push_back(static_cast<uint8_t>(bitbuf));
                        bitbuf = 0;
                        nbits = 0;
                    }
                }
            }
            mdst[c] = mask32;
        }
        if (nbits > 0) sign_vec.push_back(static_cast<uint8_t>(bitbuf));
        out.row_sum_128[static_cast<std::size_t>(m)] = s * 128;
    }
    // 16-byte safety padding for unaligned 64-bit loads at the very end
    for (int p = 0; p < 16; ++p) sign_vec.push_back(0);
    out.sign_row_byte_off[static_cast<std::size_t>(M)] = sign_vec.size();

    out.signs = AlignedBuffer<uint8_t>(sign_vec.size(), true);
    std::memcpy(out.signs.data(), sign_vec.data(), sign_vec.size());
    return out;
}

inline void gemv_dense_mask_pdep_gfni(
    const DenseMaskPdepGfniWeights &W, const uint8_t *x_u8, int32_t *y, int num_threads) {
    const int M = W.M;
    const int K = W.K;
    const int chunks = K / 32;
    const uint32_t *m_base = W.masks.data();
    const uint8_t *s_base = W.signs.data();
    const uint64_t *s_off = W.sign_row_byte_off.data();
    const int32_t *bias = W.row_sum_128.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        const uint32_t *mr0 = m_base + static_cast<std::size_t>(m + 0) * static_cast<std::size_t>(chunks);
        const uint32_t *mr1 = m_base + static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(chunks);
        const uint32_t *mr2 = m_base + static_cast<std::size_t>(m + 2) * static_cast<std::size_t>(chunks);
        const uint32_t *mr3 = m_base + static_cast<std::size_t>(m + 3) * static_cast<std::size_t>(chunks);

        const uint8_t *sr0 = s_base + s_off[m + 0];
        const uint8_t *sr1 = s_base + s_off[m + 1];
        const uint8_t *sr2 = s_base + s_off[m + 2];
        const uint8_t *sr3 = s_base + s_off[m + 3];

        uint64_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;

        const __m256i bit_sel = gfni_bit_sel_const();
        const __m256i shuf_A = gfni_shuf_A_const();

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        auto decode_row = [&](uint32_t mask32, const uint8_t *sr, uint64_t &bp) -> __m256i {
            const uint32_t pop = static_cast<uint32_t>(__builtin_popcount(mask32));
            const uint64_t raw = load_u64_unaligned(sr + (bp >> 3)) >> (bp & 7U);
            bp += pop;
            const uint32_t minus32 = _pdep_u32(static_cast<uint32_t>(raw), mask32);
            return gfni_decode_ternary32(mask32, minus32, bit_sel, shuf_A);
        };

        for (int c = 0; c < chunks; ++c) {
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + c * 32));
            a0 = _mm256_dpbusd_epi32(a0, xv, decode_row(mr0[c], sr0, bp0));
            a1 = _mm256_dpbusd_epi32(a1, xv, decode_row(mr1[c], sr1, bp1));
            a2 = _mm256_dpbusd_epi32(a2, xv, decode_row(mr2[c], sr2, bp2));
            a3 = _mm256_dpbusd_epi32(a3, xv, decode_row(mr3[c], sr3, bp3));
        }

        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

// ============================================================================
// Kernel D2: 4-Stream Interleaved tANS (L=256, 1 KiB L1D table) + BMI2 pdep + GFNI
// Exact Shannon-approaching compression:
//   - 4-bit mask nibbles coded via tANS (L=256 states -> 1.0 KiB table in L1D)
//   - Compact sign bits scattered via BMI2 pdep
//   - 32 weights unpacked in 1 instruction via GFNI VGF2P8AFFINEQB -> vpdpbusd
// Effective bitrate: ~1.19 bpw @ 70% zeros | ~0.93 bpw @ 80% zeros!
// ============================================================================
struct TansDecEntry {
    uint16_t base_state;
    uint8_t sym;
    uint8_t nb_bits;
};

struct TansCodec256 {
    static constexpr int TABLE_LOG = 8;
    static constexpr int L = 1 << TABLE_LOG; // 256 states -> 1.0 KiB decode table in L1D
    static constexpr int ALPHABET = 16;      // 4-bit mask nibbles

    std::array<int, ALPHABET> freq{};
    std::array<int, ALPHABET + 1> cumul{};
    std::array<uint8_t, L> enc_state{};      // maps cumul[s] + (occ - freq[s]) -> state in [0..255]
    std::array<TansDecEntry, L> dec_table{}; // 1024 bytes total!

    void build_from_counts(const std::array<uint64_t, ALPHABET> &counts) {
        uint64_t total = 0;
        for (auto c : counts) total += c;
        if (total == 0) total = 1;

        int sum = 0;
        std::array<double, ALPHABET> exact{};
        for (int s = 0; s < ALPHABET; ++s) {
            exact[s] = (static_cast<double>(counts[s]) / static_cast<double>(total)) * static_cast<double>(L);
            freq[s] = std::max(1, static_cast<int>(std::floor(exact[s])));
            sum += freq[s];
        }
        // Adjust frequencies to sum strictly to L = 256
        while (sum < L) {
            int best_s = 0;
            double best_gain = -1e18;
            for (int s = 0; s < ALPHABET; ++s) {
                double gain = exact[s] - static_cast<double>(freq[s]);
                if (gain > best_gain) { best_gain = gain; best_s = s; }
            }
            freq[best_s]++;
            sum++;
        }
        while (sum > L) {
            int best_s = 0;
            double best_loss = 1e18;
            for (int s = 0; s < ALPHABET; ++s) {
                if (freq[s] <= 1) continue;
                double loss = static_cast<double>(freq[s]) - exact[s];
                if (loss < best_loss) { best_loss = loss; best_s = s; }
            }
            freq[best_s]--;
            sum--;
        }

        cumul[0] = 0;
        for (int s = 0; s < ALPHABET; ++s) cumul[s + 1] = cumul[s] + freq[s];

        // Spread symbols uniformly with coprime step = 163
        std::array<uint8_t, L> slot_sym{};
        constexpr int STEP = (L >> 1) + (L >> 3) + 3;
        int pos = 0;
        for (int s = 0; s < ALPHABET; ++s) {
            for (int k = 0; k < freq[s]; ++k) {
                slot_sym[pos] = static_cast<uint8_t>(s);
                pos = (pos + STEP) & (L - 1);
            }
        }

        std::array<int, ALPHABET> next_occ = freq;
        for (int x = 0; x < L; ++x) {
            const uint8_t s = slot_sym[x];
            const int occ = next_occ[s]++;
            enc_state[cumul[s] + (occ - freq[s])] = static_cast<uint8_t>(x);
            const int hb = 31 - __builtin_clz(static_cast<unsigned>(occ));
            const int nb = TABLE_LOG - hb;
            dec_table[x].sym = s;
            dec_table[x].nb_bits = static_cast<uint8_t>(nb);
            dec_table[x].base_state = static_cast<uint16_t>((occ << nb) - L);
        }
    }

    // Encodes a sequence of nibbles into a forward-readable LSB bitstream; returns initial decode state.
    uint8_t encode_stream(const uint8_t *syms, std::size_t n, std::vector<uint8_t> &out_bytes) const {
        struct BitEmit { uint8_t bits; uint8_t nb; };
        std::vector<BitEmit> rev_bits;
        rev_bits.reserve(n);

        int state = 0; // final decoder state after n symbols
        for (std::size_t idx = n; idx > 0; --idx) {
            const uint8_t s = syms[idx - 1];
            const int S = L + state; // in [256, 511]
            const int f = freq[s];
            const int hb_f = 31 - __builtin_clz(static_cast<unsigned>(f));
            int nb = TABLE_LOG - hb_f;
            if ((S >> nb) < f) nb--;
            const int occ = S >> nb;
            assert(occ >= f && occ < 2 * f);
            const uint8_t emit = static_cast<uint8_t>(S & ((1 << nb) - 1));
            rev_bits.push_back({emit, static_cast<uint8_t>(nb)});
            state = enc_state[cumul[s] + (occ - f)];
        }

        // Pack emitted bits in forward decode order (reverse of encode order), LSB-first
        uint64_t bitbuf = 0;
        int nbits = 0;
        for (std::size_t i = rev_bits.size(); i > 0; --i) {
            const auto &be = rev_bits[i - 1];
            bitbuf |= (static_cast<uint64_t>(be.bits) << nbits);
            nbits += be.nb;
            while (nbits >= 8) {
                out_bytes.push_back(static_cast<uint8_t>(bitbuf & 0xFFU));
                bitbuf >>= 8;
                nbits -= 8;
            }
        }
        if (nbits > 0) out_bytes.push_back(static_cast<uint8_t>(bitbuf & 0xFFU));
        return static_cast<uint8_t>(state);
    }
};

struct TansGfniWeights {
    int M = 0;
    int K = 0;
    TansCodec256 codec;
    // All rows' tANS mask bitstreams concatenated + 16B tail pad
    AlignedBuffer<uint8_t> tans_masks;
    AlignedBuffer<uint64_t> mask_row_byte_off;
    AlignedBuffer<uint8_t> init_states;
    // All rows' compact sign bitstreams concatenated + 16B tail pad
    AlignedBuffer<uint8_t> signs;
    AlignedBuffer<uint64_t> sign_row_byte_off;
    AlignedBuffer<int32_t> row_sum_128;

    std::size_t weight_bytes() const noexcept {
        return tans_masks.byte_size() + signs.byte_size();
    }
    double effective_bpw() const noexcept {
        return (static_cast<double>(weight_bytes()) * 8.0) / (static_cast<double>(M) * static_cast<double>(K));
    }
    double mask_bpw() const noexcept {
        return (static_cast<double>(tans_masks.byte_size()) * 8.0) / (static_cast<double>(M) * static_cast<double>(K));
    }
    double sign_bpw() const noexcept {
        return (static_cast<double>(signs.byte_size()) * 8.0) / (static_cast<double>(M) * static_cast<double>(K));
    }
};

inline TansGfniWeights pack_tans_gfni(const int8_t *w, int M, int K) {
    assert(M % 4 == 0 && K % 32 == 0);
    TansGfniWeights out;
    out.M = M;
    out.K = K;
    const int num_nibbles = K / 4;

    // 1. Collect empirical 4-bit mask nibble histogram across the matrix
    std::array<uint64_t, 16> hist{};
    for (int m = 0; m < M; ++m) {
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        for (int n = 0; n < num_nibbles; ++n) {
            uint8_t nib = 0;
            for (int b = 0; b < 4; ++b) {
                if (row[n * 4 + b] != 0) nib |= static_cast<uint8_t>(1U << b);
            }
            hist[nib]++;
        }
    }
    out.codec.build_from_counts(hist);

    out.mask_row_byte_off = AlignedBuffer<uint64_t>(static_cast<std::size_t>(M) + 1ULL, false);
    out.sign_row_byte_off = AlignedBuffer<uint64_t>(static_cast<std::size_t>(M) + 1ULL, false);
    out.init_states = AlignedBuffer<uint8_t>(static_cast<std::size_t>(M), false);
    out.row_sum_128 = AlignedBuffer<int32_t>(static_cast<std::size_t>(M), false);

    std::vector<uint8_t> mask_bytes;
    std::vector<uint8_t> sign_bytes;
    mask_bytes.reserve(static_cast<std::size_t>(M) * static_cast<std::size_t>(K) / 8ULL);
    sign_bytes.reserve(static_cast<std::size_t>(M) * static_cast<std::size_t>(K) / 16ULL);

    std::vector<uint8_t> row_nibbles(static_cast<std::size_t>(num_nibbles));

    for (int m = 0; m < M; ++m) {
        out.mask_row_byte_off[static_cast<std::size_t>(m)] = mask_bytes.size();
        out.sign_row_byte_off[static_cast<std::size_t>(m)] = sign_bytes.size();
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);

        int32_t sum_w = 0;
        uint64_t sbuf = 0;
        int snbits = 0;

        for (int n = 0; n < num_nibbles; ++n) {
            uint8_t nib = 0;
            for (int b = 0; b < 4; ++b) {
                const int8_t v = row[n * 4 + b];
                sum_w += v;
                if (v != 0) {
                    nib |= static_cast<uint8_t>(1U << b);
                    sbuf |= ((v < 0 ? 1ULL : 0ULL) << snbits);
                    snbits++;
                    if (snbits == 8) {
                        sign_bytes.push_back(static_cast<uint8_t>(sbuf));
                        sbuf = 0;
                        snbits = 0;
                    }
                }
            }
            row_nibbles[static_cast<std::size_t>(n)] = nib;
        }
        if (snbits > 0) sign_bytes.push_back(static_cast<uint8_t>(sbuf));
        out.init_states[static_cast<std::size_t>(m)] =
            out.codec.encode_stream(row_nibbles.data(), row_nibbles.size(), mask_bytes);
        out.row_sum_128[static_cast<std::size_t>(m)] = sum_w * 128;
    }

    for (int p = 0; p < 16; ++p) {
        mask_bytes.push_back(0);
        sign_bytes.push_back(0);
    }
    out.mask_row_byte_off[static_cast<std::size_t>(M)] = mask_bytes.size();
    out.sign_row_byte_off[static_cast<std::size_t>(M)] = sign_bytes.size();

    out.tans_masks = AlignedBuffer<uint8_t>(mask_bytes.size(), true);
    out.signs = AlignedBuffer<uint8_t>(sign_bytes.size(), true);
    std::memcpy(out.tans_masks.data(), mask_bytes.data(), mask_bytes.size());
    std::memcpy(out.signs.data(), sign_bytes.data(), sign_bytes.size());
    return out;
}

inline void gemv_tans_gfni(
    const TansGfniWeights &W, const uint8_t *x_u8, int32_t *y, int num_threads) {
    const int M = W.M;
    const int K = W.K;
    const int chunks = K / 32;
    const TansDecEntry *dec = W.codec.dec_table.data();
    const uint8_t *m_base = W.tans_masks.data();
    const uint64_t *m_off = W.mask_row_byte_off.data();
    const uint8_t *init_st = W.init_states.data();
    const uint8_t *s_base = W.signs.data();
    const uint64_t *s_off = W.sign_row_byte_off.data();
    const int32_t *bias = W.row_sum_128.data();

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int m = 0; m < M; m += 4) {
        // 4 independent interleaved tANS streams hide L1D state-dependency latency!
        const uint8_t *mr0 = m_base + m_off[m + 0];
        const uint8_t *mr1 = m_base + m_off[m + 1];
        const uint8_t *mr2 = m_base + m_off[m + 2];
        const uint8_t *mr3 = m_base + m_off[m + 3];

        uint32_t st0 = init_st[m + 0], st1 = init_st[m + 1];
        uint32_t st2 = init_st[m + 2], st3 = init_st[m + 3];
        uint64_t mbp0 = 0, mbp1 = 0, mbp2 = 0, mbp3 = 0;

        const uint8_t *sr0 = s_base + s_off[m + 0];
        const uint8_t *sr1 = s_base + s_off[m + 1];
        const uint8_t *sr2 = s_base + s_off[m + 2];
        const uint8_t *sr3 = s_base + s_off[m + 3];
        uint64_t sbp0 = 0, sbp1 = 0, sbp2 = 0, sbp3 = 0;

        const __m256i bit_sel = gfni_bit_sel_const();
        const __m256i shuf_A = gfni_shuf_A_const();

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        auto tans_step = [&](uint32_t &st, const uint8_t *mr, uint64_t &mbp) -> uint32_t {
            const TansDecEntry e = dec[st];
            const uint64_t raw = load_u64_unaligned(mr + (mbp >> 3)) >> (mbp & 7U);
            const uint32_t bits = static_cast<uint32_t>(_bzhi_u64(raw, e.nb_bits));
            mbp += e.nb_bits;
            st = static_cast<uint32_t>(e.base_state) + bits;
            return static_cast<uint32_t>(e.sym);
        };

        auto finish_row = [&](uint32_t mask32, const uint8_t *sr, uint64_t &sbp) -> __m256i {
            const uint32_t pop = static_cast<uint32_t>(__builtin_popcount(mask32));
            const uint64_t raw = load_u64_unaligned(sr + (sbp >> 3)) >> (sbp & 7U);
            sbp += pop;
            const uint32_t minus32 = _pdep_u32(static_cast<uint32_t>(raw), mask32);
            return gfni_decode_ternary32(mask32, minus32, bit_sel, shuf_A);
        };

        for (int c = 0; c < chunks; ++c) {
            // Interleave 8 nibbles (= 32 weights) across all 4 rows simultaneously
            uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
            for (int n = 0; n < 8; ++n) {
                const int sh = n * 4;
                m0 |= tans_step(st0, mr0, mbp0) << sh;
                m1 |= tans_step(st1, mr1, mbp1) << sh;
                m2 |= tans_step(st2, mr2, mbp2) << sh;
                m3 |= tans_step(st3, mr3, mbp3) << sh;
            }
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i *>(x_u8 + c * 32));
            a0 = _mm256_dpbusd_epi32(a0, xv, finish_row(m0, sr0, sbp0));
            a1 = _mm256_dpbusd_epi32(a1, xv, finish_row(m1, sr1, sbp1));
            a2 = _mm256_dpbusd_epi32(a2, xv, finish_row(m2, sr2, sbp2));
            a3 = _mm256_dpbusd_epi32(a3, xv, finish_row(m3, sr3, sbp3));
        }

        y[m + 0] = hsum256_epi32(a0) - bias[m + 0];
        y[m + 1] = hsum256_epi32(a1) - bias[m + 1];
        y[m + 2] = hsum256_epi32(a2) - bias[m + 2];
        y[m + 3] = hsum256_epi32(a3) - bias[m + 3];
    }
}

} // namespace n100
