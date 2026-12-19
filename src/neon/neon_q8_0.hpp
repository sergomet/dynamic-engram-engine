#pragma once
// ============================================================================
// Native NEON Q8_0 activation quantizer and Q8_0 x Q8_0 / Q4_0 x Q8_0 dot
// products (docs/PORTING_APPLE_M4.md, Phase 3, priority P0).
//
// Bit-exact with the AVX-VNNI kernels in kernel_gguf_qk.hpp:
//   * vpdpbusd sums 4 consecutive byte products per 32-bit lane; SDOT
//     (vdotq_s32) uses exactly the same grouping, so the 8 int32 lanes match.
//       Q8_0 x Q8_0: dpbusd(|x|, sign(w, x)) == sum x*w  (w clamped to >= -127)
//       Q4_0 x Q8_0: dpbusd(q_u4, x) == sdot(q_u4 as s8, x)  (q in 0..15)
//   * the 8 float lanes are kept as two float32x4 (lanes 0-3 / 4-7) and the
//     final reduction reproduces hsum256_ps_qk: (lo+hi) then two pairwise adds.
//   * vcvtnq_s32_f32 == _mm256_cvtps_epi32 under the default round-to-even.
// This header is included from kernel_gguf_qk.hpp after BlockQ8_0 is defined.
// ============================================================================

#include "platform/simd.hpp"

#if DEE_ARCH_ARM64

#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace n100::neon {

static constexpr std::size_t Q8_0_BYTES = 34;
static constexpr std::size_t Q4_0_BYTES = 18;

// Mirrors hsum256_ps_qk(lo:hi).
inline float hsum8_(float32x4_t lo, float32x4_t hi) noexcept {
    float32x4_t s = vaddq_f32(lo, hi);
    s = vpaddq_f32(s, s);
    s = vpaddq_f32(s, s);
    return vgetq_lane_f32(s, 0);
}

inline float f16_bits_to_f32_(const uint8_t *p) noexcept {
    __fp16 h;
    std::memcpy(&h, p, sizeof(h));
    return static_cast<float>(h);
}

template <typename BlockQ8_0T>
inline void quantize_row_q8_0(const float *x, BlockQ8_0T *dst, int K) noexcept {
    const int nb = K / 32;
    const int8x16_t m127 = vdupq_n_s8(-127);
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + static_cast<std::size_t>(b) * 32U;
        float32x4_t v[8];
        for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(xb + 4 * i);
        float32x4_t mx = vabsq_f32(v[0]);
        for (int i = 1; i < 8; ++i) mx = vmaxq_f32(mx, vabsq_f32(v[i]));
        const float amax = vmaxvq_f32(mx);
        const float d   = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        const float32x4_t vinv = vdupq_n_f32(inv);
        int16x8_t h[4];
        for (int i = 0; i < 4; ++i) {
            const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(v[2 * i], vinv));
            const int32x4_t c = vcvtnq_s32_f32(vmulq_f32(v[2 * i + 1], vinv));
            h[i] = vcombine_s16(vqmovn_s32(a), vqmovn_s32(c));
        }
        const int8x16_t q0 = vmaxq_s8(vcombine_s8(vqmovn_s16(h[0]), vqmovn_s16(h[1])), m127);
        const int8x16_t q1 = vmaxq_s8(vcombine_s8(vqmovn_s16(h[2]), vqmovn_s16(h[3])), m127);
        vst1q_s8(dst[b].qs, q0);
        vst1q_s8(dst[b].qs + 16, q1);
        vst1q_u8(dst[b].aqs, vreinterpretq_u8_s8(vabsq_s8(q0)));
        vst1q_u8(dst[b].aqs + 16, vreinterpretq_u8_s8(vabsq_s8(q1)));
        const int32_t sum = static_cast<int32_t>(vaddlvq_s8(q0)) + static_cast<int32_t>(vaddlvq_s8(q1));
        dst[b].bias_q4 = -8.0f * d * static_cast<float>(sum);
    }
}

// ---- Q8_0 weights --------------------------------------------------------
inline void q8_0_block_(const uint8_t *bp, const int8_t *xqs, int32x4_t &lo, int32x4_t &hi) noexcept {
    const int8x16_t m127 = vdupq_n_s8(-127);
    const int8x16_t w0 = vmaxq_s8(vld1q_s8(reinterpret_cast<const int8_t *>(bp + 2)), m127);
    const int8x16_t w1 = vmaxq_s8(vld1q_s8(reinterpret_cast<const int8_t *>(bp + 18)), m127);
    lo = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xqs));
    hi = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(xqs + 16));
}

// B activations (1..8) against one Q8_0 row, same accumulation schedule as
// vec_dot_q8_0_q8_0_vnni / _xB (2-block unroll into acc0 / acc1).
template <int B, typename BlockQ8_0T>
inline void dot_q8_0_q8_0(const uint8_t *row, const BlockQ8_0T *const *xqs, int K, float *out) noexcept {
    const int nb = K / 32;
    float32x4_t a0l[B], a0h[B], a1l[B], a1h[B];
    for (int j = 0; j < B; ++j) a0l[j] = a0h[j] = a1l[j] = a1h[j] = vdupq_n_f32(0.0f);
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *bp0 = row + static_cast<std::size_t>(b) * Q8_0_BYTES;
        const uint8_t *bp1 = bp0 + Q8_0_BYTES;
        const float wd0 = f16_bits_to_f32_(bp0), wd1 = f16_bits_to_f32_(bp1);
        for (int j = 0; j < B; ++j) {
            int32x4_t p0l, p0h, p1l, p1h;
            q8_0_block_(bp0, xqs[j][b].qs, p0l, p0h);
            q8_0_block_(bp1, xqs[j][b + 1].qs, p1l, p1h);
            const float32x4_t s0 = vdupq_n_f32(wd0 * xqs[j][b].d);
            const float32x4_t s1 = vdupq_n_f32(wd1 * xqs[j][b + 1].d);
            a0l[j] = vfmaq_f32(a0l[j], s0, vcvtq_f32_s32(p0l));
            a0h[j] = vfmaq_f32(a0h[j], s0, vcvtq_f32_s32(p0h));
            a1l[j] = vfmaq_f32(a1l[j], s1, vcvtq_f32_s32(p1l));
            a1h[j] = vfmaq_f32(a1h[j], s1, vcvtq_f32_s32(p1h));
        }
    }
    if (b < nb) {
        const uint8_t *bp0 = row + static_cast<std::size_t>(b) * Q8_0_BYTES;
        const float wd0 = f16_bits_to_f32_(bp0);
        for (int j = 0; j < B; ++j) {
            int32x4_t p0l, p0h;
            q8_0_block_(bp0, xqs[j][b].qs, p0l, p0h);
            const float32x4_t s0 = vdupq_n_f32(wd0 * xqs[j][b].d);
            a0l[j] = vfmaq_f32(a0l[j], s0, vcvtq_f32_s32(p0l));
            a0h[j] = vfmaq_f32(a0h[j], s0, vcvtq_f32_s32(p0h));
        }
    }
    for (int j = 0; j < B; ++j) out[j] = hsum8_(vaddq_f32(a0l[j], a1l[j]), vaddq_f32(a0h[j], a1h[j]));
}

// ---- Q4_0 weights --------------------------------------------------------
inline void q4_0_unpack_(const uint8_t *bp, int8x16_t &lo, int8x16_t &hi) noexcept {
    const uint8x16_t r = vld1q_u8(bp + 2);
    lo = vreinterpretq_s8_u8(vandq_u8(r, vdupq_n_u8(0x0F)));
    hi = vreinterpretq_s8_u8(vshrq_n_u8(r, 4));
}

// Same schedule as vec_dot_q4_0_q8_0_vnni / _xB (2-block unroll, scalar bias).
template <int B, typename BlockQ8_0T>
inline void dot_q4_0_q8_0(const uint8_t *row, const BlockQ8_0T *const *xqs, int K, float *out) noexcept {
    const int nb = K / 32;
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t a0l[B], a0h[B], a1l[B], a1h[B];
    float bias[B];
    for (int j = 0; j < B; ++j) { a0l[j] = a0h[j] = a1l[j] = a1h[j] = vdupq_n_f32(0.0f); bias[j] = 0.0f; }
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *bp0 = row + static_cast<std::size_t>(b) * Q4_0_BYTES;
        const uint8_t *bp1 = bp0 + Q4_0_BYTES;
        const float wd0 = f16_bits_to_f32_(bp0), wd1 = f16_bits_to_f32_(bp1);
        int8x16_t q0l, q0h, q1l, q1h;
        q4_0_unpack_(bp0, q0l, q0h);
        q4_0_unpack_(bp1, q1l, q1h);
        for (int j = 0; j < B; ++j) {
            const int8_t *x0 = xqs[j][b].qs, *x1 = xqs[j][b + 1].qs;
            const float32x4_t s0 = vdupq_n_f32(wd0 * xqs[j][b].d);
            const float32x4_t s1 = vdupq_n_f32(wd1 * xqs[j][b + 1].d);
            a0l[j] = vfmaq_f32(a0l[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0l, vld1q_s8(x0))));
            a0h[j] = vfmaq_f32(a0h[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0h, vld1q_s8(x0 + 16))));
            a1l[j] = vfmaq_f32(a1l[j], s1, vcvtq_f32_s32(vdotq_s32(z, q1l, vld1q_s8(x1))));
            a1h[j] = vfmaq_f32(a1h[j], s1, vcvtq_f32_s32(vdotq_s32(z, q1h, vld1q_s8(x1 + 16))));
            bias[j] += wd0 * xqs[j][b].bias_q4 + wd1 * xqs[j][b + 1].bias_q4;
        }
    }
    if (b < nb) {
        const uint8_t *bp0 = row + static_cast<std::size_t>(b) * Q4_0_BYTES;
        const float wd0 = f16_bits_to_f32_(bp0);
        int8x16_t q0l, q0h;
        q4_0_unpack_(bp0, q0l, q0h);
        for (int j = 0; j < B; ++j) {
            const int8_t *x0 = xqs[j][b].qs;
            const float32x4_t s0 = vdupq_n_f32(wd0 * xqs[j][b].d);
            a0l[j] = vfmaq_f32(a0l[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0l, vld1q_s8(x0))));
            a0h[j] = vfmaq_f32(a0h[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0h, vld1q_s8(x0 + 16))));
            bias[j] += wd0 * xqs[j][b].bias_q4;
        }
    }
    for (int j = 0; j < B; ++j) out[j] = hsum8_(vaddq_f32(a0l[j], a1l[j]), vaddq_f32(a0h[j], a1h[j])) + bias[j];
}

// Same schedule as vec_dot_q4_0_q8_0_vnni_x8 (no unroll, single accumulator).
template <typename BlockQ8_0T>
inline void dot_q4_0_q8_0_x8(const uint8_t *row, const BlockQ8_0T *const *xqs, int K, float *out8) noexcept {
    const int nb = K / 32;
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t al[8], ah[8];
    float bias[8];
    for (int j = 0; j < 8; ++j) { al[j] = ah[j] = vdupq_n_f32(0.0f); bias[j] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp0 = row + static_cast<std::size_t>(b) * Q4_0_BYTES;
        const float wd0 = f16_bits_to_f32_(bp0);
        int8x16_t ql, qh;
        q4_0_unpack_(bp0, ql, qh);
        for (int j = 0; j < 8; ++j) {
            const int8_t *x0 = xqs[j][b].qs;
            const float32x4_t s0 = vdupq_n_f32(wd0 * xqs[j][b].d);
            al[j] = vfmaq_f32(al[j], s0, vcvtq_f32_s32(vdotq_s32(z, ql, vld1q_s8(x0))));
            ah[j] = vfmaq_f32(ah[j], s0, vcvtq_f32_s32(vdotq_s32(z, qh, vld1q_s8(x0 + 16))));
            bias[j] += wd0 * xqs[j][b].bias_q4;
        }
    }
    for (int j = 0; j < 8; ++j) out8[j] = hsum8_(al[j], ah[j]) + bias[j];
}

// ---- Q8_0 weights x float activations (gemv_ggml_avx2 type 8) ------------
// Mirrors vec_dot_q8_0_avx2: per block bacc = sum_i fma(float(w8), x, bacc)
// over 4 groups of 8, then acc = fma(d, bacc, acc); 8 lanes as lo/hi halves.
inline float dot_q8_0_f32(const uint8_t *row, const float *x, int K) noexcept {
    const int nb = K / 32;
    float32x4_t al = vdupq_n_f32(0.0f), ah = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row + static_cast<std::size_t>(b) * Q8_0_BYTES;
        const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_(bp));
        const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
        const float *xb = x + static_cast<std::size_t>(b) * 32U;
        float32x4_t bl = vdupq_n_f32(0.0f), bh = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            const int16x8_t w16 = vmovl_s8(vld1_s8(qs + i));
            const float32x4_t wl = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
            const float32x4_t wh = vcvtq_f32_s32(vmovl_high_s16(w16));
            bl = vfmaq_f32(bl, wl, vld1q_f32(xb + i));
            bh = vfmaq_f32(bh, wh, vld1q_f32(xb + i + 4));
        }
        al = vfmaq_f32(al, vd, bl);
        ah = vfmaq_f32(ah, vd, bh);
    }
    return hsum8_(al, ah);
}

// ---- Q4_0 rows pre-unpacked to 32 x u8 (HC prefill) ------------------------
// Mirrors q4_dot_unpacked_vnni_xB: q bytes 0..15 = w[0..15], 16..31 = w[16..31]
// (values 0..15), per-block float scale wd[], 2-block unroll, scalar bias.
template <int B, typename BlockQ8_0T>
inline void dot_q4_unpacked_q8_0(const float *wd, const uint8_t *q_unp, const BlockQ8_0T *const *xptrs,
                                 int nb, float *out) noexcept {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t a0l[B], a0h[B], a1l[B], a1h[B];
    float bias[B];
    for (int j = 0; j < B; ++j) { a0l[j] = a0h[j] = a1l[j] = a1h[j] = vdupq_n_f32(0.0f); bias[j] = 0.0f; }
    int blk = 0;
    for (; blk + 1 < nb; blk += 2) {
        const float wd0 = wd[blk], wd1 = wd[blk + 1];
        const uint8_t *q0 = q_unp + static_cast<std::size_t>(blk) * 32U;
        const int8x16_t q0l = vreinterpretq_s8_u8(vld1q_u8(q0)), q0h = vreinterpretq_s8_u8(vld1q_u8(q0 + 16));
        const int8x16_t q1l = vreinterpretq_s8_u8(vld1q_u8(q0 + 32)), q1h = vreinterpretq_s8_u8(vld1q_u8(q0 + 48));
        for (int j = 0; j < B; ++j) {
            const BlockQ8_0T *xj = xptrs[j] + blk;
            const float32x4_t s0 = vdupq_n_f32(wd0 * xj[0].d);
            const float32x4_t s1 = vdupq_n_f32(wd1 * xj[1].d);
            a0l[j] = vfmaq_f32(a0l[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0l, vld1q_s8(xj[0].qs))));
            a0h[j] = vfmaq_f32(a0h[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0h, vld1q_s8(xj[0].qs + 16))));
            a1l[j] = vfmaq_f32(a1l[j], s1, vcvtq_f32_s32(vdotq_s32(z, q1l, vld1q_s8(xj[1].qs))));
            a1h[j] = vfmaq_f32(a1h[j], s1, vcvtq_f32_s32(vdotq_s32(z, q1h, vld1q_s8(xj[1].qs + 16))));
            bias[j] += wd0 * xj[0].bias_q4 + wd1 * xj[1].bias_q4;
        }
    }
    if (blk < nb) {
        const float wd0 = wd[blk];
        const uint8_t *q0 = q_unp + static_cast<std::size_t>(blk) * 32U;
        const int8x16_t q0l = vreinterpretq_s8_u8(vld1q_u8(q0)), q0h = vreinterpretq_s8_u8(vld1q_u8(q0 + 16));
        for (int j = 0; j < B; ++j) {
            const BlockQ8_0T *xj = xptrs[j] + blk;
            const float32x4_t s0 = vdupq_n_f32(wd0 * xj[0].d);
            a0l[j] = vfmaq_f32(a0l[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0l, vld1q_s8(xj[0].qs))));
            a0h[j] = vfmaq_f32(a0h[j], s0, vcvtq_f32_s32(vdotq_s32(z, q0h, vld1q_s8(xj[0].qs + 16))));
            bias[j] += wd0 * xj[0].bias_q4;
        }
    }
    for (int j = 0; j < B; ++j) out[j] = hsum8_(vaddq_f32(a0l[j], a1l[j]), vaddq_f32(a0h[j], a1h[j])) + bias[j];
}

// ---- QSA attention scores (D = 256, 8 GQA heads share one INT8 K row) -------
// The AVX-VNNI kernel computes dpbusd(q_s8 + 128, k) - 128 * sum(k), which is
// exactly sum(q_s8 * k): SDOT gives the identical int32 directly.
// |sum| <= 256 * 127 * 128, no overflow. q_s8 = q_u8 ^ 0x80.
inline void qsa_q_u8_to_s8(const uint8_t *q_u8, int8_t *q_s8, int n) noexcept {
    const uint8x16_t m80 = vdupq_n_u8(0x80);
    for (int i = 0; i < n; i += 16) vst1q_s8(q_s8 + i, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q_u8 + i), m80)));
}

inline void qsa_dot8_s8_d256(const int8_t *q_s8_8h, const int8_t *kp, int32_t out[8]) noexcept {
    int8x16_t k[16];
    for (int c = 0; c < 16; ++c) k[c] = vld1q_s8(kp + 16 * c);
    for (int g = 0; g < 8; ++g) {
        const int8_t *q = q_s8_8h + g * 256;
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int c = 0; c < 16; c += 4) {
            a0 = vdotq_s32(a0, vld1q_s8(q + 16 * c),      k[c]);
            a1 = vdotq_s32(a1, vld1q_s8(q + 16 * c + 16), k[c + 1]);
            a2 = vdotq_s32(a2, vld1q_s8(q + 16 * c + 32), k[c + 2]);
            a3 = vdotq_s32(a3, vld1q_s8(q + 16 * c + 48), k[c + 3]);
        }
        out[g] = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    }
}

// ---- Gated DeltaNet FP16-state recurrence (one head, decode) ---------------
// Same ops in the same order as qwen4_dn_head_recurrence_f16's AVX2 loop,
// 8 lanes as lo/hi halves; f32->f16 uses the default round-to-nearest-even
// (== _MM_FROUND_TO_NEAREST_INT).
inline void dn_head_recurrence_f16(uint16_t *S, const float *qh, const float *kh, const float *vh_p,
                                   float decay, float beta, float *oh, int hd) noexcept {
    const float32x4_t vdec = vdupq_n_f32(decay);
    alignas(16) float sr_f[256];
    for (int r = 0; r < hd; ++r) {
        uint16_t *Sr = S + static_cast<std::size_t>(r) * static_cast<std::size_t>(hd);
        float32x4_t ml = vdupq_n_f32(0.0f), mh = vdupq_n_f32(0.0f);
        for (int c = 0; c < hd; c += 8) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(Sr + c));
            const float32x4_t sl = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vdec);
            const float32x4_t sh = vmulq_f32(vcvt_high_f32_f16(h), vdec);
            vst1q_f32(sr_f + c, sl);
            vst1q_f32(sr_f + c + 4, sh);
            ml = vfmaq_f32(ml, sl, vld1q_f32(kh + c));
            mh = vfmaq_f32(mh, sh, vld1q_f32(kh + c + 4));
        }
        const float delta = beta * (vh_p[r] - hsum8_(ml, mh));
        const float32x4_t vdel = vdupq_n_f32(delta);
        float32x4_t ol = vdupq_n_f32(0.0f), oh4 = vdupq_n_f32(0.0f);
        for (int c = 0; c < hd; c += 8) {
            const float32x4_t sl = vfmaq_f32(vld1q_f32(sr_f + c), vdel, vld1q_f32(kh + c));
            const float32x4_t sh = vfmaq_f32(vld1q_f32(sr_f + c + 4), vdel, vld1q_f32(kh + c + 4));
            vst1q_u16(Sr + c, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(sl), sh)));
            ol = vfmaq_f32(ol, sl, vld1q_f32(qh + c));
            oh4 = vfmaq_f32(oh4, sh, vld1q_f32(qh + c + 4));
        }
        oh[r] = hsum8_(ol, oh4);
    }
}

// Batched variant (qwen4_dn_head_recurrence_f16_batch): same op order per token.
inline void dn_head_recurrence_f16_batch(uint16_t *S, int B, const float * const *qh_b, const float * const *kh_b,
                                         const float * const *vh_b, const float *decay, const float *beta,
                                         float * const *oh_b, uint16_t * const *S_snaps, int hd) noexcept {
    alignas(16) float sr_f[256];
    for (int r = 0; r < hd; ++r) {
        uint16_t *Sr = S + static_cast<std::size_t>(r) * static_cast<std::size_t>(hd);
        for (int c = 0; c < hd; c += 8) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(Sr + c));
            vst1q_f32(sr_f + c, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(sr_f + c + 4, vcvt_high_f32_f16(h));
        }
        for (int b = 0; b < B; ++b) {
            const float32x4_t vdec = vdupq_n_f32(decay[b]);
            const float *kh = kh_b[b];
            const float *qh = qh_b[b];
            float32x4_t ml = vdupq_n_f32(0.0f), mh = vdupq_n_f32(0.0f);
            for (int c = 0; c < hd; c += 8) {
                const float32x4_t sl = vmulq_f32(vld1q_f32(sr_f + c), vdec);
                const float32x4_t sh = vmulq_f32(vld1q_f32(sr_f + c + 4), vdec);
                vst1q_f32(sr_f + c, sl);
                vst1q_f32(sr_f + c + 4, sh);
                ml = vfmaq_f32(ml, sl, vld1q_f32(kh + c));
                mh = vfmaq_f32(mh, sh, vld1q_f32(kh + c + 4));
            }
            const float delta = beta[b] * (vh_b[b][r] - hsum8_(ml, mh));
            const float32x4_t vdel = vdupq_n_f32(delta);
            float32x4_t ol = vdupq_n_f32(0.0f), oh4 = vdupq_n_f32(0.0f);
            uint16_t *Sr_snap = S_snaps[b] ? (S_snaps[b] + static_cast<std::size_t>(r) * static_cast<std::size_t>(hd)) : nullptr;
            for (int c = 0; c < hd; c += 8) {
                const float32x4_t sl = vfmaq_f32(vld1q_f32(sr_f + c), vdel, vld1q_f32(kh + c));
                const float32x4_t sh = vfmaq_f32(vld1q_f32(sr_f + c + 4), vdel, vld1q_f32(kh + c + 4));
                vst1q_f32(sr_f + c, sl);
                vst1q_f32(sr_f + c + 4, sh);
                if (Sr_snap) vst1q_u16(Sr_snap + c, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(sl), sh)));
                ol = vfmaq_f32(ol, sl, vld1q_f32(qh + c));
                oh4 = vfmaq_f32(oh4, sh, vld1q_f32(qh + c + 4));
            }
            oh_b[b][r] = hsum8_(ol, oh4);
        }
        for (int c = 0; c < hd; c += 8) {
            const float32x4_t sl = vld1q_f32(sr_f + c), sh = vld1q_f32(sr_f + c + 4);
            vst1q_u16(Sr + c, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(sl), sh)));
        }
    }
}

// ---- Q6_K weights x Q8_K activations -------------------------------------
// Integer-exact with vec_dot_q6_k_q8_k_vnni: per 16-element sub-block the
// unsigned 6-bit codes (q6 + 32 in 0..63, so they fit s8) are dotted with the
// Q8_K bytes, corrected by -32 * bsum and scaled by the int8 sub-block scale.
// Integer addition is associative, so the block sum is identical; the float
// epilogue `total += d * float(isum)` is the same expression.
template <typename BlockQ8KT>
inline float dot_q6_k_q8_k(const uint8_t *row, const BlockQ8KT *xq, int K) noexcept {
    static constexpr std::size_t Q6_K_BYTES = 210;
    const int nb = K / 256;
    const uint8x16_t m0f = vdupq_n_u8(0x0F), m03 = vdupq_n_u8(0x03);
    const int32x4_t z = vdupq_n_s32(0);
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row + static_cast<std::size_t>(b) * Q6_K_BYTES;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t *sc = reinterpret_cast<const int8_t *>(bp + 192);
        const float d = f16_bits_to_f32_(bp + 208) * xq[b].d;
        const int8_t *q8 = xq[b].qs;
        const int16_t *bs = xq[b].bsums;
        int32x4_t acc = z;
        for (int n = 0; n < 2; ++n) {
            int8x16_t q[8];
            for (int h = 0; h < 2; ++h) {
                const uint8x16_t l0 = vld1q_u8(ql + 16 * h);
                const uint8x16_t l1 = vld1q_u8(ql + 32 + 16 * h);
                const uint8x16_t hb = vld1q_u8(qh + 16 * h);
                q[0 + h] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m0f), vshlq_n_u8(vandq_u8(hb, m03), 4)));
                q[2 + h] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(hb, 2), m03), 4)));
                q[4 + h] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hb, 4), m03), 4)));
                q[6 + h] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(hb, 6), 4)));
            }
            int32x4_t p[8];
            for (int k = 0; k < 8; ++k) p[k] = vdotq_s32(z, q[k], vld1q_s8(q8 + 16 * k));
            const int32x4_t s03 = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            const int32x4_t s47 = vpaddq_s32(vpaddq_s32(p[4], p[5]), vpaddq_s32(p[6], p[7]));
            const int16x8_t bsv = vld1q_s16(bs);
            const int16x8_t scv = vmovl_s8(vld1_s8(sc));
            const int32x4_t d03 = vsubq_s32(s03, vshlq_n_s32(vmovl_s16(vget_low_s16(bsv)), 5));
            const int32x4_t d47 = vsubq_s32(s47, vshlq_n_s32(vmovl_high_s16(bsv), 5));
            acc = vmlaq_s32(acc, vmovl_s16(vget_low_s16(scv)), d03);
            acc = vmlaq_s32(acc, vmovl_high_s16(scv), d47);
            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
            bs += 8;
        }
        total += d * static_cast<float>(vaddvq_s32(acc));
    }
    return total;
}

} // namespace n100::neon

#endif // DEE_ARCH_ARM64
