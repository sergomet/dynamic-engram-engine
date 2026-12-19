// ============================================================================
// Kernel parity + micro-benchmark (docs/PORTING_APPLE_M4.md, Phases 0 and 3).
//
// arm64 : every native NEON kernel is checked BIT-FOR-BIT against the original
//         AVX2 kernel compiled through SIMDe (the numerical oracle), on random
//         weights / activations with production shapes, then both are timed.
// x86_64: there is only one path; the test still runs every kernel (sanity +
//         timings) so the same binary documents N100 numbers.
//
//   ./kernel_parity_test            parity only (fast; used by ctest)
//   ./kernel_parity_test --bench    parity + timings
// ============================================================================

#include "kernel_a2_4l_tile256.hpp"
#include "kernel_gguf_qk.hpp"
#include "lm_head_1bit_sieve.hpp"
#include "qwen4_kernels.hpp"
#include "platform/simd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace n100;

namespace {

int g_failures = 0;
bool g_bench = false;

void set_neon(bool on) {
#if DEE_ARCH_ARM64
    simd::g_use_neon = on;
#else
    (void)on;
#endif
}

double time_ms(const std::function<void()> &fn) {
    fn(); // warm-up
    std::vector<double> t;
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (t.size() < 5 || (std::chrono::steady_clock::now() < t_end && t.size() < 200)) {
        const auto a = std::chrono::steady_clock::now();
        fn();
        const auto b = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// Runs `fn` on the oracle path and on the NEON path, compares `out` bitwise.
void check(const std::string &name, std::vector<float> &out, const std::function<void()> &fn,
           bool outputs_are_floats = true) {
    set_neon(false);
    std::fill(out.begin(), out.end(), -12345.0f);
    fn();
    const std::vector<float> ref = out;
    set_neon(true);
    std::fill(out.begin(), out.end(), -12345.0f);
    fn();

    std::size_t bad = 0, first = 0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (std::memcmp(&out[i], &ref[i], sizeof(float)) != 0) {
            if (bad++ == 0) first = i;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(out[i] - ref[i])));
        }
    }
    bool sane = true;
    if (outputs_are_floats)
        for (float v : ref) if (!std::isfinite(v) || v == -12345.0f) { sane = false; break; }

    const bool ok = (bad == 0) && sane;
    if (!ok) ++g_failures;
    std::printf("  %-44s %s", name.c_str(), ok ? "bit-exact" : "MISMATCH ");
    if (bad) std::printf(" (%zu/%zu differ, first #%zu: %.9g vs %.9g, max |d|=%.3g)", bad, out.size(), first,
                         static_cast<double>(out[first]), static_cast<double>(ref[first]), max_abs);
    if (!sane) std::printf(" (oracle produced non-finite/unwritten output)");
    if (g_bench) {
        set_neon(false);
        const double t_ref = time_ms(fn);
        set_neon(true);
        const double t_neon = time_ms(fn);
#if DEE_ARCH_ARM64
        std::printf("  | simde %8.3f ms  neon %8.3f ms  x%.2f", t_ref, t_neon, t_ref / t_neon);
#else
        (void)t_ref;
        std::printf("  | %8.3f ms", t_neon);
#endif
    }
    std::printf("\n");
    set_neon(true);
}

std::mt19937_64 rng(0x4D34'2026ULL);

std::vector<float> randn(std::size_t n, float sigma = 1.0f) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> v(n);
    for (auto &x : v) x = d(rng);
    return v;
}

// --------------------------------------------------------------------------
void test_a2(int threads) {
    std::printf("[A2-4L / A2-8L K_tile=256 LUT GEMV/GEMM]\n");
    struct Shape { int M, K; const char *what; };
    const Shape shapes[] = {{512, 2048, "expert gate/up 512x2048"}, {2048, 512, "expert down 2048x512"},
                            {2048, 4096, "dense 2048x4096"}};
    for (const auto &s : shapes) {
        const std::vector<float> W = randn(static_cast<std::size_t>(s.M) * s.K, 0.02f);
        const A24LTile256Matrix W4 = pack_a2_4l_tile256_from_f32(W.data(), s.M, s.K, true, 77, threads);
        const A28LTile256Matrix W8 = pack_a2_8l_tile256_from_f32(W.data(), s.M, s.K, true, 77, threads);

        std::vector<A24LTile256Activation> acts(8);
        for (int b = 0; b < 8; ++b) {
            const std::vector<float> x = randn(static_cast<std::size_t>(s.K));
            prepare_a2_4l_tile256_act(x.data(), s.K, true, 77, acts[static_cast<std::size_t>(b)]);
        }
        const A24LTile256Activation *ap[8];
        for (int b = 0; b < 8; ++b) ap[b] = &acts[static_cast<std::size_t>(b)];

        for (int B : {1, 2, 3, 4, 6, 8}) {
            std::vector<float> o(static_cast<std::size_t>(s.M) * B);
            float *yb[8];
            for (int b = 0; b < B; ++b) yb[b] = o.data() + static_cast<std::size_t>(b) * s.M;
            char nm[128];
            std::snprintf(nm, sizeof(nm), "4L %s B=%d", s.what, B);
            check(nm, o, [&] { gemm_a2_4l_tile256_batch_ptrs(W4.data.data(), s.M, s.K, ap, B, yb, threads); });
            std::snprintf(nm, sizeof(nm), "8L %s B=%d", s.what, B);
            check(nm, o, [&] { gemm_a2_8l_tile256_batch_ptrs(W8.data.data(), s.M, s.K, ap, B, yb, threads); });
        }
    }
}

// --------------------------------------------------------------------------
void test_q8_0_q4_0(int threads) {
    std::printf("[Q8_0 activation quant + Q8_0 / Q4_0 x Q8_0 SDOT GEMV/GEMM]\n");
    struct Shape { int M, K; const char *what; };
    const Shape shapes[] = {{2048, 2048, "2048x2048"}, {512, 2048, "512x2048"}, {2048, 4096, "2048x4096"},
                            {256, 1056, "256x1056 (odd nb)"}};
    for (const auto &s : shapes) {
        const std::vector<float> W = randn(static_cast<std::size_t>(s.M) * s.K, 0.02f);
        const auto *wraw = reinterpret_cast<const uint8_t *>(W.data());
        std::vector<uint8_t> w8(static_cast<std::size_t>(s.M) * (s.K / 32) * Q8_0_BLOCK_BYTES);
        std::vector<uint8_t> w4(static_cast<std::size_t>(s.M) * (s.K / 32) * Q4_0_BLOCK_BYTES);
        convert_ggml_mat_to_q8_0(wraw, 0, s.M, s.K, w8.data(), threads);
        convert_ggml_mat_to_q4_0(wraw, 0, s.M, s.K, w4.data(), threads);

        std::vector<std::vector<float>> xs(8);
        const float *xp[8];
        for (int b = 0; b < 8; ++b) { xs[b] = randn(static_cast<std::size_t>(s.K)); xp[b] = xs[b].data(); }

        // Quantizer: compare the BlockQ8_0 bytes through their float view.
        {
            std::vector<BlockQ8_0> q(static_cast<std::size_t>(s.K / 32));
            std::vector<float> view(q.size() * sizeof(BlockQ8_0) / sizeof(float));
            char nm[96];
            std::snprintf(nm, sizeof(nm), "quantize_row_q8_0 K=%d", s.K);
            check(nm, view, [&] {
                quantize_row_q8_0_fast(xp[0], q.data(), s.K);
                std::memcpy(view.data(), q.data(), view.size() * sizeof(float));
            }, /*outputs_are_floats=*/false);
        }

        for (int B : {1, 2, 3, 4}) {
            std::vector<float> o(static_cast<std::size_t>(s.M) * B);
            float *yb[4];
            for (int b = 0; b < B; ++b) yb[b] = o.data() + static_cast<std::size_t>(b) * s.M;
            char nm[96];
            std::snprintf(nm, sizeof(nm), "Q8_0 %s B=%d", s.what, B);
            check(nm, o, [&] { gemm_q8_0_vnni_batch(w8.data(), xp, B, yb, s.M, s.K, threads); });
            std::snprintf(nm, sizeof(nm), "Q4_0 %s B=%d", s.what, B);
            check(nm, o, [&] { gemm_q4_0_vnni_batch(w4.data(), xp, B, yb, s.M, s.K, threads); });
        }
        {
            std::vector<BlockQ8_0> qb(static_cast<std::size_t>(8) * (s.K / 32));
            const BlockQ8_0 *xq[8];
            for (int b = 0; b < 8; ++b) {
                quantize_row_q8_0_fast(xp[b], qb.data() + static_cast<std::size_t>(b) * (s.K / 32), s.K);
                xq[b] = qb.data() + static_cast<std::size_t>(b) * (s.K / 32);
            }
            const std::size_t rb = static_cast<std::size_t>(s.K / 32) * Q4_0_BLOCK_BYTES;
            std::vector<float> o(static_cast<std::size_t>(s.M) * 8);
            char nm[96];
            std::snprintf(nm, sizeof(nm), "Q4_0 x8 %s", s.what);
            check(nm, o, [&] {
                for (int m = 0; m < s.M; ++m)
                    vec_dot_q4_0_q8_0_vnni_x8(w4.data() + static_cast<std::size_t>(m) * rb, xq, s.K,
                                              o.data() + static_cast<std::size_t>(m) * 8);
            });
        }
    }
}

// --------------------------------------------------------------------------
// gemv_ggml_avx2 float-activation paths used by the dense Qwen4 tensors
// (413 of 911 tensors in UD-Q4_K_M are Q8_0; routers are F32).
void test_ggml_float(int threads) {
    std::printf("[gemv_ggml_avx2: Q8_0 x f32, F32 x f32]\n");
    for (const auto &[M, K] : std::vector<std::pair<int, int>>{{8192, 2048}, {2048, 4096}, {256, 2048}}) {
        const std::vector<float> W = randn(static_cast<std::size_t>(M) * K, 0.02f);
        std::vector<uint8_t> w8(static_cast<std::size_t>(M) * (K / 32) * Q8_0_BLOCK_BYTES);
        convert_ggml_mat_to_q8_0(reinterpret_cast<const uint8_t *>(W.data()), 0, M, K, w8.data(), threads);
        const std::vector<float> x = randn(static_cast<std::size_t>(K));
        std::vector<float> o(static_cast<std::size_t>(M));
        char nm[96];
        std::snprintf(nm, sizeof(nm), "Q8_0 x f32 %dx%d", M, K);
        check(nm, o, [&] { gemv_ggml_avx2(w8.data(), 8, x.data(), o.data(), M, K, threads); });
        std::snprintf(nm, sizeof(nm), "F32 x f32 %dx%d", M, K);
        check(nm, o, [&] { gemv_ggml_avx2(reinterpret_cast<const uint8_t *>(W.data()), 0, x.data(), o.data(), M, K, threads); });
    }
}

// --------------------------------------------------------------------------
// Random but valid Q6_K rows: arbitrary ql/qh/scales bytes, finite fp16 d.
void test_q6_k(int threads) {
    std::printf("[Q6_K x Q8_K SDOT GEMV/GEMM]\n");
    std::uniform_int_distribution<int> byte(0, 255);
    for (const auto &[M, K] : std::vector<std::pair<int, int>>{{2048, 2048}, {4096, 512}, {1024, 4096}}) {
        const std::size_t rb = static_cast<std::size_t>(K / 256) * Q6_K_BLOCK_BYTES;
        std::vector<uint8_t> w(static_cast<std::size_t>(M) * rb);
        for (auto &v : w) v = static_cast<uint8_t>(byte(rng));
        std::normal_distribution<float> dd(0.0f, 0.002f);
        for (std::size_t r = 0; r < w.size() / Q6_K_BLOCK_BYTES; ++r) {
            const uint16_t h = gguf_f32_to_f16(dd(rng));
            std::memcpy(w.data() + r * Q6_K_BLOCK_BYTES + 208, &h, 2);
        }
        std::vector<std::vector<float>> xs(4);
        const float *xp[4];
        for (int b = 0; b < 4; ++b) { xs[b] = randn(static_cast<std::size_t>(K)); xp[b] = xs[b].data(); }
        for (int B : {1, 4}) {
            std::vector<float> o(static_cast<std::size_t>(M) * B);
            float *yb[4];
            for (int b = 0; b < B; ++b) yb[b] = o.data() + static_cast<std::size_t>(b) * M;
            char nm[96];
            std::snprintf(nm, sizeof(nm), "Q6_K %dx%d B=%d", M, K, B);
            check(nm, o, [&] { gemm_q6_k_vnni_batch(w.data(), xp, B, yb, M, K, nullptr, threads); });
        }
    }
}

// --------------------------------------------------------------------------
void test_lm_sieve(int threads) {
    std::printf("[lm_head 1-bit FWHT sieve coarse scan]\n");
    const int V = 32768, K = 2048;
    const std::vector<float> W = randn(static_cast<std::size_t>(V) * K, 0.02f);
    FullRank1BitLmSieve sv;
    sv.build_from_ggml(reinterpret_cast<const uint8_t *>(W.data()), 0, V, K, nullptr, threads);
    std::vector<std::vector<float>> xs(8);
    const float *xp[8];
    for (int b = 0; b < 8; ++b) { xs[b] = randn(static_cast<std::size_t>(K)); xp[b] = xs[b].data(); }
    {
        std::vector<float> o(static_cast<std::size_t>(sv.n_padded));
        check("sieve coarse 32768x2048 B=1", o, [&] { sv.compute_coarse_scores(xp[0], o.data(), threads); });
    }
    for (int B : {2, 4, 8}) {
        std::vector<float> o(static_cast<std::size_t>(sv.n_padded) * B);
        float *yb[8];
        for (int b = 0; b < B; ++b) yb[b] = o.data() + static_cast<std::size_t>(b) * sv.n_padded;
        char nm[96];
        std::snprintf(nm, sizeof(nm), "sieve coarse 32768x2048 B=%d", B);
        check(nm, o, [&] { sv.compute_coarse_scores_batch(xp, B, yb, threads); });
    }
}

// --------------------------------------------------------------------------
// Qwen4 QSA flash attention (INT8 KV, 8 GQA heads, D=256) and HC Q4_0 prefill.
void test_qwen4(int threads) {
    std::printf("[Qwen4 QSA flash attention + HC Q4_0 prefill]\n");
    const int D = 256, n_kv_h = 2, max_seq = 1536;
    std::vector<int8_t> kc(static_cast<std::size_t>(max_seq) * n_kv_h * D), vc(kc.size());
    std::vector<uint16_t> ks(static_cast<std::size_t>(max_seq) * n_kv_h), vs(ks.size());
    for (int t = 0; t < max_seq * n_kv_h; ++t) {
        const std::vector<float> k = randn(D), v = randn(D);
        q4_quantize_kv_head_i8(k.data(), kc.data() + static_cast<std::size_t>(t) * D, &ks[static_cast<std::size_t>(t)], D);
        q4_quantize_kv_head_i8(v.data(), vc.data() + static_cast<std::size_t>(t) * D, &vs[static_cast<std::size_t>(t)], D);
    }
    const float scale = 1.0f / 16.0f;
    std::vector<std::vector<float>> q(8), g(8);
    for (int b = 0; b < 8; ++b) { q[b] = randn(8 * D, 2.0f); g[b] = randn(8 * D); }

    for (int n_att : {37, 512, 1500}) {
        std::vector<float> o(8 * D);
        char nm[96];
        std::snprintf(nm, sizeof(nm), "QSA flash dense n_att=%d", n_att);
        check(nm, o, [&] { qwen4_qsa_flash_vnni_gqa8(q[0].data(), g[0].data(), kc.data(), ks.data(), vc.data(), vs.data(),
                                                     1, n_kv_h, D, scale, nullptr, n_att, o.data()); });
    }
    {
        std::vector<int> sel;
        for (int t = 3; t < max_seq; t += 7) sel.push_back(t);
        std::vector<float> o(8 * D);
        check("QSA flash sparse 219 positions", o, [&] {
            qwen4_qsa_flash_vnni_gqa8(q[1].data(), nullptr, kc.data(), ks.data(), vc.data(), vs.data(), 0, n_kv_h, D, scale,
                                      sel.data(), static_cast<int>(sel.size()), o.data()); });
    }
    for (int Bq : {1, 3, 8}) {
        std::vector<float> o(static_cast<std::size_t>(Bq) * 8 * D);
        const float *qp[8], *gp[8];
        float *op[8];
        for (int b = 0; b < Bq; ++b) { qp[b] = q[b].data(); gp[b] = g[b].data(); op[b] = o.data() + static_cast<std::size_t>(b) * 8 * D; }
        char nm[96];
        std::snprintf(nm, sizeof(nm), "QSA flash causal batch B_q=%d pos=700", Bq);
        check(nm, o, [&] { qwen4_qsa_flash_vnni_gqa8_causal_batch(qp, gp, Bq, 700, kc.data(), ks.data(), vc.data(), vs.data(),
                                                                  1, n_kv_h, scale, op); });
    }

    // Gated DeltaNet recurrence: 32 heads x [128 x 128] FP16 state, 4 decode steps.
    {
        const int H = 32, hd = 128;
        std::vector<uint16_t> S0(static_cast<std::size_t>(H) * hd * hd);
        {
            const std::vector<float> s0 = randn(S0.size(), 0.05f);
            for (std::size_t i = 0; i < S0.size(); ++i) S0[i] = gguf_f32_to_f16(s0[i]);
        }
        std::vector<uint16_t> S;
        std::vector<std::vector<float>> qv(4), kv(4), vv(4);
        for (int t = 0; t < 4; ++t) { qv[t] = randn(hd, 0.1f); kv[t] = randn(hd, 0.09f); vv[t] = randn(static_cast<std::size_t>(H) * hd); }
        // Output = 4 steps of o[H*hd] followed by the final state viewed as floats.
        std::vector<float> o(static_cast<std::size_t>(4) * H * hd + S0.size() / 2);
        check("Gated DeltaNet f16 recurrence 32h x 4 steps", o, [&] {
            S = S0;
            for (int t = 0; t < 4; ++t)
                for (int h = 0; h < H; ++h)
                    qwen4_dn_head_recurrence_f16(S.data() + static_cast<std::size_t>(h) * hd * hd, qv[t].data(), kv[t].data(),
                                                 vv[t].data() + static_cast<std::size_t>(h) * hd, 0.97f, 0.6f,
                                                 o.data() + (static_cast<std::size_t>(t) * H + h) * hd, hd);
            std::memcpy(o.data() + static_cast<std::size_t>(4) * H * hd, S.data(), S.size() * sizeof(uint16_t));
        }, /*outputs_are_floats=*/false);
    }

    // Batched DeltaNet (MTP/speculative verify): B tokens per head, snapshots for b < 7.
    {
        const int H = 32, hd = 128;
        const std::size_t hs = static_cast<std::size_t>(hd) * hd;
        std::vector<uint16_t> S0(static_cast<std::size_t>(H) * hs);
        {
            const std::vector<float> s0 = randn(S0.size(), 0.05f);
            for (std::size_t i = 0; i < S0.size(); ++i) S0[i] = gguf_f32_to_f16(s0[i]);
        }
        for (int B : {1, 5, 8}) {
            const std::vector<float> qkv = randn(static_cast<std::size_t>(B) * 3 * hd, 0.1f);
            const std::vector<float> vv = randn(static_cast<std::size_t>(B) * H * hd);
            const std::vector<float> dec = randn(static_cast<std::size_t>(B) * H, 0.02f);
            const int n_snap = B < 7 ? B : 7;
            // Output = o[B][H][hd], then final state, then snapshots, all viewed as floats.
            std::vector<float> o(static_cast<std::size_t>(B) * H * hd + (S0.size() + static_cast<std::size_t>(n_snap) * S0.size()) / 2);
            std::vector<uint16_t> S, snaps(static_cast<std::size_t>(n_snap) * S0.size());
            char nm[96];
            std::snprintf(nm, sizeof(nm), "Gated DeltaNet f16 batch B=%d (%d snaps)", B, n_snap);
            check(nm, o, [&] {
                S = S0;
                for (int h = 0; h < H; ++h) {
                    const float *qh[8], *kh[8], *vh[8];
                    float *oh[8], d[8], be[8];
                    uint16_t *sn[8];
                    for (int b = 0; b < B; ++b) {
                        qh[b] = qkv.data() + static_cast<std::size_t>(b) * 3 * hd;
                        kh[b] = qh[b] + hd;
                        vh[b] = vv.data() + (static_cast<std::size_t>(b) * H + h) * hd;
                        oh[b] = o.data() + (static_cast<std::size_t>(b) * H + h) * hd;
                        d[b] = 0.97f + dec[static_cast<std::size_t>(b) * H + h];
                        be[b] = 0.4f + 0.05f * static_cast<float>(b);
                        sn[b] = b < n_snap ? snaps.data() + static_cast<std::size_t>(b) * S0.size() + static_cast<std::size_t>(h) * hs : nullptr;
                    }
                    qwen4_dn_head_recurrence_f16_batch(S.data() + static_cast<std::size_t>(h) * hs, B, qh, kh, vh, d, be, oh, sn, hd);
                }
                float *tail = o.data() + static_cast<std::size_t>(B) * H * hd;
                std::memcpy(tail, S.data(), S.size() * sizeof(uint16_t));
                std::memcpy(reinterpret_cast<uint16_t *>(tail) + S.size(), snaps.data(), snaps.size() * sizeof(uint16_t));
            }, /*outputs_are_floats=*/false);
        }
    }

    // HC prefill: hc = 4, n_embd = 2048, hc_lr = 256 (Q4_0 weights).
    const int hc = 4, n_embd = 2048, hc_lr = 256, hc_dim = hc * n_embd;
    std::vector<uint8_t> w_dn(static_cast<std::size_t>(hc_lr + hc) * (hc_dim / 32) * Q4_0_BLOCK_BYTES);
    std::vector<uint8_t> w_up(static_cast<std::size_t>(hc_dim) * (hc_lr / 32) * Q4_0_BLOCK_BYTES);
    {
        const std::vector<float> a = randn(static_cast<std::size_t>(hc_lr + hc) * hc_dim, 0.02f);
        const std::vector<float> c = randn(static_cast<std::size_t>(hc_dim) * hc_lr, 0.05f);
        convert_ggml_mat_to_q4_0(reinterpret_cast<const uint8_t *>(a.data()), 0, hc_lr + hc, hc_dim, w_dn.data(), threads);
        convert_ggml_mat_to_q4_0(reinterpret_cast<const uint8_t *>(c.data()), 0, hc_dim, hc_lr, w_up.data(), threads);
    }
    const std::vector<float> w_norm = randn(static_cast<std::size_t>(hc_dim), 0.1f);
    for (int B : {1, 6}) {
        const std::vector<float> res = randn(static_cast<std::size_t>(B) * hc_dim);
        std::vector<float> o(static_cast<std::size_t>(B) * (n_embd + hc));
        char nm[96];
        std::snprintf(nm, sizeof(nm), "HC mix Q4_0 prefill B=%d", B);
        check(nm, o, [&] { qwen4_hc_mix_q4_0_prefill(res.data(), B, w_norm.data(), w_dn.data(), nullptr, w_up.data(),
                                                     n_embd, hc, hc_lr, 1e-6f, o.data(), o.data() + static_cast<std::size_t>(B) * n_embd,
                                                     threads); });
    }
}

} // namespace

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") g_bench = true;
    const int threads = 1;
#if DEE_ARCH_ARM64
    std::printf("kernel parity: arm64 NEON vs SIMDe(AVX2) oracle%s\n", g_bench ? " + bench (1 thread)" : "");
#else
    std::printf("kernel parity: x86_64 (single path)%s\n", g_bench ? " + bench (1 thread)" : "");
#endif
    test_a2(threads);
    test_q8_0_q4_0(threads);
    test_q6_k(threads);
    test_ggml_float(threads);
    test_lm_sieve(threads);
    test_qwen4(threads);
    if (!g_bench) {
        std::printf("--- multi-threaded (OpenMP, 4 threads) ---\n");
        test_a2(4);
        test_lm_sieve(4);
    }
    if (g_failures) {
        std::printf("KERNEL PARITY FAILED: %d kernel(s) differ\n", g_failures);
        return 1;
    }
    std::printf("ALL KERNELS BIT-EXACT\n");
    return 0;
}
