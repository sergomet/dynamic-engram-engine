#pragma once
// ============================================================================
// Native NEON kernels for the A2-4L / A2-8L K_tile=256 LUT GEMV/GEMM
// (docs/PORTING_APPLE_M4.md, Phase 3, priority P0).
//
// Bit-exact with the AVX2 kernels in kernel_a2_4l_tile256.hpp:
//   * the integer part (LUT lookups + u16 accumulation) is exact, and
//   * the float epilogue performs the same ops in the same order per row:
//       ws = f16(alpha) * x_scale;  acc = fma(float(d), ws, acc)
// AVX2's 2x128-bit vpshufb lanes map onto two vqtbl1q_u8 lookups: LUT lane 0
// (k = p*8 + 0..3) is indexed by plane bytes 0..15, LUT lane 1 (k = p*8 + 4..7)
// by bytes 16..31. Both lanes are summed into one u16 accumulator per row:
//   A2-4L: per pair <= 2 * (252 + 2*252) = 1512, x32 pairs = 48,384 < 65,536
//   A2-8L: (b0 + 2*b1) the same bound; b2 is kept in a second accumulator.
// ============================================================================

#include "platform/simd.hpp"

#if DEE_ARCH_ARM64

#include <arm_neon.h>
#include <cstddef>
#include <cstdint>

namespace n100::neon {

static constexpr std::size_t A2_4L_TILE_BYTES = 32 + 1024;
static constexpr std::size_t A2_8L_TILE_BYTES = 32 + 1024 + 512;
static constexpr std::size_t A1_SIEVE_TILE_BYTES = 32 + 512; // FullRank1BitLmSieve::TILE_BYTES

// Shared epilogue: rows [0..7] in acc_lo, [8..15] in acc_hi (u32 already
// combined), alpha f16[16] at `t0`.
inline void a2_epilogue_(const uint32x4_t tot[4], const uint8_t *t0, int32_t bias, float xs,
                         float32x4_t f[4]) noexcept {
    const int32x4_t vb = vdupq_n_s32(bias);
    const float32x4_t vxs = vdupq_n_f32(xs);
    const uint16x8_t a_lo = vld1q_u16(reinterpret_cast<const uint16_t *>(t0));
    const uint16x8_t a_hi = vld1q_u16(reinterpret_cast<const uint16_t *>(t0 + 16));
    const float32x4_t al[4] = {
        vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(a_lo))),
        vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(a_lo))),
        vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(a_hi))),
        vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(a_hi))),
    };
    for (int q = 0; q < 4; ++q) {
        const int32x4_t d = vsubq_s32(vshlq_n_s32(vreinterpretq_s32_u32(tot[q]), 1), vb);
        const float32x4_t ws = vmulq_f32(al[q], vxs);
        f[q] = vfmaq_f32(f[q], vcvtq_f32_s32(d), ws);
    }
}

// One 16-row block of A2-4L for BB (1..4) activations sharing the weights.
template <int BB>
inline void a2_4l_rb(const uint8_t *rb0, int ng,
                     const uint8_t *const *luts, const float *const *xs, const int32_t *const *xb,
                     float *const *y_rb) noexcept {
    static_assert(BB >= 1 && BB <= 4, "BB must be 1..4");
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x8_t two8 = vdup_n_u8(2);
    const uint8x16_t two16 = vdupq_n_u8(2);

    float32x4_t f[BB][4];
    for (int b = 0; b < BB; ++b)
        for (int q = 0; q < 4; ++q) f[b][q] = vdupq_n_f32(0.0f);

    for (int g = 0; g < ng; ++g) {
        const uint8_t *t0 = rb0 + static_cast<std::size_t>(g) * A2_4L_TILE_BYTES;
        const uint8_t *p0 = t0 + 32;
        uint16x8_t a_lo[BB], a_hi[BB];
        for (int b = 0; b < BB; ++b) { a_lo[b] = vdupq_n_u16(0); a_hi[b] = vdupq_n_u16(0); }

        for (int p = 0; p < 32; ++p) {
            const uint8x16_t wa = vld1q_u8(p0 + static_cast<std::size_t>(p) * 32U);
            const uint8x16_t wb = vld1q_u8(p0 + static_cast<std::size_t>(p) * 32U + 16U);
            const uint8x16_t ia_l = vandq_u8(wa, m0f), ia_h = vshrq_n_u8(wa, 4);
            const uint8x16_t ib_l = vandq_u8(wb, m0f), ib_h = vshrq_n_u8(wb, 4);
            for (int b = 0; b < BB; ++b) {
                const uint8_t *lp = luts[b] + static_cast<std::size_t>(g) * 1024U + static_cast<std::size_t>(p) * 32U;
                const uint8x16_t ta = vld1q_u8(lp), tb = vld1q_u8(lp + 16);
                const uint8x16_t la = vqtbl1q_u8(ta, ia_l), ha = vqtbl1q_u8(ta, ia_h);
                const uint8x16_t lb = vqtbl1q_u8(tb, ib_l), hb = vqtbl1q_u8(tb, ib_h);
                uint16x8_t lo = vaddw_u8(a_lo[b], vget_low_u8(la));
                lo = vaddw_u8(lo, vget_low_u8(lb));
                lo = vmlal_u8(lo, vget_low_u8(ha), two8);
                a_lo[b] = vmlal_u8(lo, vget_low_u8(hb), two8);
                uint16x8_t hi = vaddw_high_u8(a_hi[b], la);
                hi = vaddw_high_u8(hi, lb);
                hi = vmlal_high_u8(hi, ha, two16);
                a_hi[b] = vmlal_high_u8(hi, hb, two16);
            }
        }
        for (int b = 0; b < BB; ++b) {
            const uint32x4_t tot[4] = {
                vmovl_u16(vget_low_u16(a_lo[b])), vmovl_high_u16(a_lo[b]),
                vmovl_u16(vget_low_u16(a_hi[b])), vmovl_high_u16(a_hi[b]),
            };
            a2_epilogue_(tot, t0, xb[b][g], xs[b][g], f[b]);
        }
    }
    for (int b = 0; b < BB; ++b)
        for (int q = 0; q < 4; ++q) vst1q_f32(y_rb[b] + q * 4, f[b][q]);
}

// One 16-row block of A2-8L for BB (1..4) activations sharing the weights.
template <int BB>
inline void a2_8l_rb(const uint8_t *rb0, int ng,
                     const uint8_t *const *luts, const float *const *xs, const int32_t *const *xb,
                     float *const *y_rb) noexcept {
    static_assert(BB >= 1 && BB <= 4, "BB must be 1..4");
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x8_t two8 = vdup_n_u8(2);
    const uint8x16_t two16 = vdupq_n_u8(2);

    float32x4_t f[BB][4];
    for (int b = 0; b < BB; ++b)
        for (int q = 0; q < 4; ++q) f[b][q] = vdupq_n_f32(0.0f);

    for (int g = 0; g < ng; ++g) {
        const uint8_t *t0  = rb0 + static_cast<std::size_t>(g) * A2_8L_TILE_BYTES;
        const uint8_t *p01 = t0 + 32;
        const uint8_t *p2  = t0 + 32 + 1024;
        uint16x8_t a_lo[BB], a_hi[BB], c_lo[BB], c_hi[BB];
        for (int b = 0; b < BB; ++b) {
            a_lo[b] = vdupq_n_u16(0); a_hi[b] = vdupq_n_u16(0);
            c_lo[b] = vdupq_n_u16(0); c_hi[b] = vdupq_n_u16(0);
        }

        for (int p = 0; p < 32; ++p) {
            const uint8x16_t wa = vld1q_u8(p01 + static_cast<std::size_t>(p) * 32U);
            const uint8x16_t wb = vld1q_u8(p01 + static_cast<std::size_t>(p) * 32U + 16U);
            const uint8x16_t w2 = vld1q_u8(p2 + static_cast<std::size_t>(p) * 16U);
            const uint8x16_t i0a = vandq_u8(wa, m0f), i1a = vshrq_n_u8(wa, 4);
            const uint8x16_t i0b = vandq_u8(wb, m0f), i1b = vshrq_n_u8(wb, 4);
            const uint8x16_t i2a = vandq_u8(w2, m0f), i2b = vshrq_n_u8(w2, 4);
            for (int b = 0; b < BB; ++b) {
                const uint8_t *lp = luts[b] + static_cast<std::size_t>(g) * 1024U + static_cast<std::size_t>(p) * 32U;
                const uint8x16_t ta = vld1q_u8(lp), tb = vld1q_u8(lp + 16);
                const uint8x16_t v0a = vqtbl1q_u8(ta, i0a), v1a = vqtbl1q_u8(ta, i1a), v2a = vqtbl1q_u8(ta, i2a);
                const uint8x16_t v0b = vqtbl1q_u8(tb, i0b), v1b = vqtbl1q_u8(tb, i1b), v2b = vqtbl1q_u8(tb, i2b);
                uint16x8_t lo = vaddw_u8(a_lo[b], vget_low_u8(v0a));
                lo = vaddw_u8(lo, vget_low_u8(v0b));
                lo = vmlal_u8(lo, vget_low_u8(v1a), two8);
                a_lo[b] = vmlal_u8(lo, vget_low_u8(v1b), two8);
                uint16x8_t hi = vaddw_high_u8(a_hi[b], v0a);
                hi = vaddw_high_u8(hi, v0b);
                hi = vmlal_high_u8(hi, v1a, two16);
                a_hi[b] = vmlal_high_u8(hi, v1b, two16);
                c_lo[b] = vaddw_u8(vaddw_u8(c_lo[b], vget_low_u8(v2a)), vget_low_u8(v2b));
                c_hi[b] = vaddw_high_u8(vaddw_high_u8(c_hi[b], v2a), v2b);
            }
        }
        for (int b = 0; b < BB; ++b) {
            const uint32x4_t tot[4] = {
                vaddq_u32(vmovl_u16(vget_low_u16(a_lo[b])), vshlq_n_u32(vmovl_u16(vget_low_u16(c_lo[b])), 2)),
                vaddq_u32(vmovl_high_u16(a_lo[b]),          vshlq_n_u32(vmovl_high_u16(c_lo[b]), 2)),
                vaddq_u32(vmovl_u16(vget_low_u16(a_hi[b])), vshlq_n_u32(vmovl_u16(vget_low_u16(c_hi[b])), 2)),
                vaddq_u32(vmovl_high_u16(a_hi[b]),          vshlq_n_u32(vmovl_high_u16(c_hi[b]), 2)),
            };
            const int32_t x_sum = (xb[b][g] - 192 * 256) / 3;
            a2_epilogue_(tot, t0, 114688 + 7 * x_sum, xs[b][g], f[b]);
        }
    }
    for (int b = 0; b < BB; ++b)
        for (int q = 0; q < 4; ++q) vst1q_f32(y_rb[b] + q * 4, f[b][q]);
}

// One 16-row block of the 1-bit FWHT lm_head sieve (FullRank1BitLmSieve):
// a single sign plane per pair, 16 B: lo nibble -> LUT lane 0, hi -> lane 1.
// Integer dot = 2 * S - (16384 + x_sum), same epilogue as A2.
template <int BB>
inline void a1_rb(const uint8_t *rb0, int ng,
                  const uint8_t *const *luts, const float *const *xs, const int32_t *const *xb,
                  float *const *y_rb) noexcept {
    static_assert(BB >= 1 && BB <= 4, "BB must be 1..4");
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t f[BB][4];
    for (int b = 0; b < BB; ++b)
        for (int q = 0; q < 4; ++q) f[b][q] = vdupq_n_f32(0.0f);

    for (int g = 0; g < ng; ++g) {
        const uint8_t *t0 = rb0 + static_cast<std::size_t>(g) * A1_SIEVE_TILE_BYTES;
        const uint8_t *p0 = t0 + 32;
        uint16x8_t a_lo[BB], a_hi[BB];
        for (int b = 0; b < BB; ++b) { a_lo[b] = vdupq_n_u16(0); a_hi[b] = vdupq_n_u16(0); }
        for (int p = 0; p < 32; ++p) {
            const uint8x16_t w = vld1q_u8(p0 + static_cast<std::size_t>(p) * 16U);
            const uint8x16_t ia = vandq_u8(w, m0f), ib = vshrq_n_u8(w, 4);
            for (int b = 0; b < BB; ++b) {
                const uint8_t *lp = luts[b] + static_cast<std::size_t>(g) * 1024U + static_cast<std::size_t>(p) * 32U;
                const uint8x16_t va = vqtbl1q_u8(vld1q_u8(lp), ia);
                const uint8x16_t vb = vqtbl1q_u8(vld1q_u8(lp + 16), ib);
                a_lo[b] = vaddw_u8(vaddw_u8(a_lo[b], vget_low_u8(va)), vget_low_u8(vb));
                a_hi[b] = vaddw_high_u8(vaddw_high_u8(a_hi[b], va), vb);
            }
        }
        for (int b = 0; b < BB; ++b) {
            const uint32x4_t tot[4] = {
                vmovl_u16(vget_low_u16(a_lo[b])), vmovl_high_u16(a_lo[b]),
                vmovl_u16(vget_low_u16(a_hi[b])), vmovl_high_u16(a_hi[b]),
            };
            const int32_t x_sum = (xb[b][g] - 192 * 256) / 3;
            a2_epilogue_(tot, t0, 16384 + x_sum, xs[b][g], f[b]);
        }
    }
    for (int b = 0; b < BB; ++b)
        for (int q = 0; q < 4; ++q) vst1q_f32(y_rb[b] + q * 4, f[b][q]);
}

// Full GEMM over M rows for B (1..8) activations; tokens are processed in
// groups of up to 4 so the accumulators stay in the 32 NEON registers.
// LEVELS: 2 = 1-bit sieve, 4 = A2-4L, 8 = A2-8L.
template <int LEVELS>
inline void lut_gemm(const uint8_t *w_base, int M, int K,
                     const uint8_t *const *luts, const float *const *xs, const int32_t *const *xb,
                     int B, float *const *ys, int num_threads) {
    static_assert(LEVELS == 2 || LEVELS == 4 || LEVELS == 8, "LEVELS must be 2, 4 or 8");
    const int n_rb = M / 16;
    const int ng = K / 256;
    const std::size_t tile = LEVELS == 8 ? A2_8L_TILE_BYTES : (LEVELS == 4 ? A2_4L_TILE_BYTES : A1_SIEVE_TILE_BYTES);
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * tile;

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
    for (int rb = 0; rb < n_rb; ++rb) {
        const uint8_t *rb0 = w_base + static_cast<std::size_t>(rb) * rb_stride;
        if (rb + 1 < n_rb) __builtin_prefetch(rb0 + rb_stride, 0, 3);
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bb = (B - b0) < 4 ? (B - b0) : 4;
            float *y_rb[4];
            for (int j = 0; j < bb; ++j) y_rb[j] = ys[b0 + j] + rb * 16;
            const uint8_t *const *L = luts + b0;
            const float *const *S = xs + b0;
            const int32_t *const *X = xb + b0;
            if constexpr (LEVELS == 2) {
                switch (bb) {
                    case 1: a1_rb<1>(rb0, ng, L, S, X, y_rb); break;
                    case 2: a1_rb<2>(rb0, ng, L, S, X, y_rb); break;
                    case 3: a1_rb<3>(rb0, ng, L, S, X, y_rb); break;
                    default: a1_rb<4>(rb0, ng, L, S, X, y_rb); break;
                }
            } else if constexpr (LEVELS == 8) {
                switch (bb) {
                    case 1: a2_8l_rb<1>(rb0, ng, L, S, X, y_rb); break;
                    case 2: a2_8l_rb<2>(rb0, ng, L, S, X, y_rb); break;
                    case 3: a2_8l_rb<3>(rb0, ng, L, S, X, y_rb); break;
                    default: a2_8l_rb<4>(rb0, ng, L, S, X, y_rb); break;
                }
            } else {
                switch (bb) {
                    case 1: a2_4l_rb<1>(rb0, ng, L, S, X, y_rb); break;
                    case 2: a2_4l_rb<2>(rb0, ng, L, S, X, y_rb); break;
                    case 3: a2_4l_rb<3>(rb0, ng, L, S, X, y_rb); break;
                    default: a2_4l_rb<4>(rb0, ng, L, S, X, y_rb); break;
                }
            }
        }
    }
}

template <bool EIGHT_LEVEL>
inline void a2_gemm(const uint8_t *w_base, int M, int K,
                    const uint8_t *const *luts, const float *const *xs, const int32_t *const *xb,
                    int B, float *const *ys, int num_threads) {
    lut_gemm<EIGHT_LEVEL ? 8 : 4>(w_base, M, K, luts, xs, xb, B, ys, num_threads);
}

} // namespace n100::neon

#endif // DEE_ARCH_ARM64
