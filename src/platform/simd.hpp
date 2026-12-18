#pragma once
// ============================================================================
// Portable SIMD entry point.
//   x86_64 : native <immintrin.h> (AVX2 + FMA + F16C + AVX-VNNI + GFNI + BMI2).
//   arm64  : SIMDe translation of the same x86 intrinsics onto NEON
//            (Phase 2 bring-up of docs/PORTING_APPLE_M4.md). Hot kernels get
//            native NEON paths behind DEE_ARCH_ARM64 (Phase 3).
// Every kernel header includes this file instead of <immintrin.h>.
// ============================================================================

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#  define DEE_ARCH_X86 1
#  include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#  define DEE_ARCH_ARM64 1
#  ifndef SIMDE_ENABLE_NATIVE_ALIASES
#    define SIMDE_ENABLE_NATIVE_ALIASES
#  endif
#  if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wpedantic"
#    pragma clang diagnostic ignored "-Wunused-parameter"
#  endif
#  include "simde/x86/avx2.h"
#  include "simde/x86/fma.h"
#  include "simde/x86/f16c.h"
#  include "simde/x86/gfni.h"
#  include "simde/x86/avx512/dpbusd.h"
#  if defined(__clang__)
#    pragma clang diagnostic pop
#  endif
#  include <arm_neon.h>
// SIMDe pulls in <complex.h>, whose `I` macro collides with members named I.
#  ifdef I
#    undef I
#  endif
#  ifndef _MM_FROUND_NO_EXC
#    define _MM_FROUND_NO_EXC 0x08 // exceptions are never raised by SIMDe/NEON rounding
#  endif

// ---- scalar intrinsics that SIMDe does not alias ---------------------------
static inline float _cvtsh_ss(unsigned short h) noexcept {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
}

static inline unsigned short _cvtss_sh(float f, int /*rounding*/) noexcept {
    const __fp16 v = static_cast<__fp16>(f); // round-to-nearest-even, same as _MM_FROUND_TO_NEAREST_INT
    unsigned short h;
    std::memcpy(&h, &v, sizeof(h));
    return h;
}

static inline uint64_t _pdep_u64(uint64_t src, uint64_t mask) noexcept {
    uint64_t out = 0;
    for (uint64_t bb = 1; mask != 0; bb += bb) {
        if (src & bb) out |= mask & (0 - mask);
        mask &= mask - 1;
    }
    return out;
}

static inline uint32_t _pdep_u32(uint32_t src, uint32_t mask) noexcept {
    return static_cast<uint32_t>(_pdep_u64(src, mask));
}

// SIMDe implements _mm256_sign_epi8 as a branchy scalar loop (~25x slower
// than any other intrinsic on M4). psignb is exact integer logic, so this NEON
// version is a drop-in replacement: b<0 -> -a (wrapping), b==0 -> 0, else a.
static inline simde__m256i dee_mm256_sign_epi8_(simde__m256i a, simde__m256i b) noexcept {
    simde__m256i_private a_ = simde__m256i_to_private(a), b_ = simde__m256i_to_private(b), r_;
    for (int i = 0; i < 2; ++i) {
        const int8x16_t av = simde__m128i_to_neon_i8(a_.m128i[i]);
        const int8x16_t bv = simde__m128i_to_neon_i8(b_.m128i[i]);
        const int8x16_t neg = vnegq_s8(av);
        const int8x16_t sel = vbslq_s8(vcltzq_s8(bv), neg, av);
        r_.m128i[i] = simde__m128i_from_neon_i8(vandq_s8(sel, vreinterpretq_s8_u8(vtstq_s8(bv, bv))));
    }
    return simde__m256i_from_private(r_);
}
#  undef _mm256_sign_epi8
#  define _mm256_sign_epi8(a, b) dee_mm256_sign_epi8_(a, b)

namespace n100::simd {
// Runtime switch between native NEON kernels (default) and the SIMDe
// translation of the original AVX2 kernels.  The SIMDe path is the numerical
// oracle for the NEON kernels: `DEE_FORCE_SIMDE=1` selects it for a whole run,
// tests flip it in-process to compare both paths bit-for-bit.
inline bool g_use_neon = [] {
    const char *e = std::getenv("DEE_FORCE_SIMDE");
    return !(e && e[0] == '1');
}();
} // namespace n100::simd

static inline uint64_t _bzhi_u64(uint64_t src, uint32_t index) noexcept {
    index &= 0xFFu;
    return index >= 64 ? src : (src & ((uint64_t{1} << index) - 1));
}
#else
#  error "dynamic-engram-engine: unsupported architecture (need x86_64 or arm64)"
#endif

// DEE_NEON_ENABLED(): true when the native NEON kernel should handle a call.
#if DEE_ARCH_ARM64
#  define DEE_NEON_ENABLED() (::n100::simd::g_use_neon)
#else
#  define DEE_NEON_ENABLED() (false)
#endif
