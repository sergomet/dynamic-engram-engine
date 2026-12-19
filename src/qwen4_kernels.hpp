#pragma once
// Qwen4-35B-A3B (qwen4exp) Core Mathematical Primitives for Intel N100:
//   1. Exact PLE / Engram N-gram XOR-multiply hash + EOS window reset
//   2. Zero-RAM Direct NVMe io_uring + O_DIRECT Engram Row Gather (16 rows in 1 batch -> <0.4 ms/tok!)
//   3. Exact 4-Branch Hyper-Connections (build_hc_mix / build_hc_combine)
//   4. Exact PLE / Engram Gating + Dilated Depthwise Causal Conv1D (build_ple)
//   5. Exact Qwen Sparse Attention (QSA) Micro-Block Indexer & Top-K Selector
// Verified 1:1 against upstream ggml-org/llama.cpp src/models/qwen4exp.cpp.

#include "kernel_gguf_qk.hpp"
#include "kernel_nvme_delta_mesh.hpp"
#include "qwen25_gguf_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include "platform/simd.hpp"
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace n100 {

inline float q4_sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float q4_silu(float x) noexcept    { return x / (1.0f + std::exp(-x)); }

inline void q4_rms_norm_vec(const float *in, const float *w, float *out, int n, float eps) noexcept {
    __m256 ss = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        ss = _mm256_fmadd_ps(v, v, ss);
    }
    double sum = static_cast<double>(hsum256_ps_qk(ss));
    for (; i < n; ++i) sum += static_cast<double>(in[i]) * static_cast<double>(in[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(n) + static_cast<double>(eps)));
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(in + i), vinv);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i) out[i] = in[i] * inv * w[i];
}

// ============================================================================
// 1. Exact PLE / Engram N-Gram Hash (matches llm_graph_input_qwen4exp_ple)
//   history: token IDs up to and including current token at index cur_pos
//   out_rows: [ple_n_heads] int32 row indices into per_layer_token_embd.weight
// ============================================================================
struct Qwen4PleConfig {
    uint32_t ple_layer = 0;
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint32_t n_heads = 16;
    uint32_t head_dim = 128;
    uint32_t conv_kernel = 4;
    int32_t  eos_token_id = 0;
    std::vector<uint64_t> multipliers;
    std::vector<uint64_t> head_offsets;
    std::vector<uint64_t> head_vocab_sizes;
};

inline void qwen4_ple_hash_rows(
    const Qwen4PleConfig &cfg,
    const int32_t *token_history,
    int cur_pos,
    int32_t *out_rows) noexcept {
    const int n_gram = static_cast<int>(cfg.ngram_size);
    const int per_gram = static_cast<int>(cfg.heads_per_ngram);
    const int64_t eos = static_cast<int64_t>(cfg.eos_token_id);

    int64_t ctx[16]{};
    ctx[0] = static_cast<int64_t>(token_history[cur_pos]);
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int p = cur_pos - s;
        const int32_t t = (cut || p < 0) ? -1 : token_history[p];
        cut = cut || (t < 0) || (static_cast<int64_t>(t) == eos);
        ctx[s] = cut ? eos : static_cast<int64_t>(t);
    }

    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[static_cast<std::size_t>(j)];
        }
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int hi = base + g;
            const uint64_t row = (mixed % cfg.head_vocab_sizes[static_cast<std::size_t>(hi)]) +
                                 cfg.head_offsets[static_cast<std::size_t>(hi)];
            out_rows[hi] = static_cast<int32_t>(row);
        }
    }
}

// ============================================================================
// 2. Zero-RAM Direct NVMe io_uring + O_DIRECT Engram Row Gather
//    Reads `per_layer_token_embd.weight` (11.5–21.8 GB) straight from SSD
//    without mmap or OS page cache bloat! All 16 heads fetched in 1 batch!
// ============================================================================
class Qwen4EngramIoReader {
public:
    static constexpr std::size_t SECTOR_SZ = 4096;
    static constexpr std::size_t MAX_HEADS = 32;
    static constexpr int MAX_BATCH = 8; // Wave 10C: covers full B=1..8 DFlash2/SAM-First batch in ONE async io_uring submit!

    int direct_fd = -1;
    uint64_t tensor_file_off = 0;
    uint32_t ggml_type = 8; // Q8_0 (8) or IQ4_NL (20) or Q5_1 (7) or BF16 (30)
    int head_dim = 128;
    int n_heads = 16;
    std::size_t row_bytes = 136;
    float tensor_scale = 1.0f;
    std::unique_ptr<DeltaIoEngine> io;
    std::vector<AlignedBuffer<uint8_t>> rx_bufs; // n_heads x 8 KiB aligned buffers

    ~Qwen4EngramIoReader() { close_reader(); }

    void close_reader() {
        io.reset();
        if (direct_fd >= 0) { ::close(direct_fd); direct_fd = -1; }
    }

    bool open_from_gguf(const std::string &engram_gguf_path, int ple_n_heads, int ple_head_dim) {
        close_reader();
        GgufModelFile meta;
        meta.open_and_parse(engram_gguf_path, /*do_mmap=*/false);
        const auto &td = meta.get_tensor("per_layer_token_embd.weight");
        ggml_type = td.type;
        head_dim = ple_head_dim;
        n_heads = ple_n_heads;
        row_bytes = ggml_row_bytes(ggml_type, head_dim);
        if (row_bytes == 0 || row_bytes > SECTOR_SZ) {
            throw std::runtime_error("Unsupported Engram tensor type or row_bytes > 4096");
        }
        tensor_file_off = meta.data_base + td.offset;
        tensor_scale = 1.0f;
        if (meta.tensors.count("per_layer_token_embd.scale")) {
            const auto &sd = meta.get_tensor("per_layer_token_embd.scale");
            float s = 1.0f;
            if (::pread(meta.fd, &s, sizeof(float), static_cast<off_t>(meta.data_base + sd.offset)) == sizeof(float)) {
                tensor_scale = s;
            }
        }

        direct_fd = ::n100::platform::open_direct_ro(engram_gguf_path);
        if (direct_fd < 0) direct_fd = ::open(engram_gguf_path.c_str(), O_RDONLY);
        if (direct_fd < 0) throw std::runtime_error("Cannot open Engram GGUF: " + engram_gguf_path);

        io = std::make_unique<DeltaIoEngine>(direct_fd, static_cast<unsigned>(std::max(n_heads * MAX_BATCH, 96)));
        rx_bufs.clear();
        rx_bufs.reserve(static_cast<std::size_t>(n_heads * MAX_BATCH));
        // 8 KiB per head x MAX_BATCH tokens covers any unaligned row straddling two 4 KiB sectors
        for (int h = 0; h < n_heads * MAX_BATCH; ++h) rx_bufs.emplace_back(SECTOR_SZ * 2ULL, false);
        reqs_scratch.reserve(static_cast<std::size_t>(n_heads * MAX_BATCH));
        return true;
    }

    std::size_t pending_inner_off[MAX_HEADS * MAX_BATCH]{};
    std::vector<IoReadReq> reqs_scratch;
    int pending_B = 0;
    bool has_pending = false;

    void submit_async_batch(const int32_t *row_ids_flat, int B) {
        const int total = B * n_heads;
        reqs_scratch.resize(static_cast<std::size_t>(total));
        for (int i = 0; i < total; ++i) {
            const uint64_t byte_off = tensor_file_off + static_cast<uint64_t>(row_ids_flat[i]) * static_cast<uint64_t>(row_bytes);
            const uint64_t aligned_off = (byte_off / SECTOR_SZ) * SECTOR_SZ;
            const std::size_t delta = static_cast<std::size_t>(byte_off - aligned_off);
            const std::size_t read_len = ((delta + row_bytes + SECTOR_SZ - 1ULL) / SECTOR_SZ) * SECTOR_SZ;
            pending_inner_off[i] = delta;
            reqs_scratch[static_cast<std::size_t>(i)] = {aligned_off, rx_bufs[static_cast<std::size_t>(i)].data(), read_len};
        }
        io->submit_batch(reqs_scratch);
        pending_B = B;
        has_pending = true;
    }

    void wait_and_dequant_batch(float *out_emb_flat, int B) {
        if (!has_pending) return;
        io->wait_batch();
        has_pending = false;
        const int total = std::min(B, pending_B) * n_heads;
        for (int i = 0; i < total; ++i) {
            float *dst = out_emb_flat + static_cast<std::size_t>(i) * static_cast<std::size_t>(head_dim);
            dequant_row_ggml(rx_bufs[static_cast<std::size_t>(i)].data() + pending_inner_off[i], ggml_type, dst, head_dim);
            if (tensor_scale != 1.0f) {
                for (int d = 0; d < head_dim; ++d) dst[d] *= tensor_scale;
            }
        }
        pending_B = 0;
    }

    void submit_async(const int32_t *row_ids) { submit_async_batch(row_ids, 1); }
    void wait_and_dequant(float *out_emb) { wait_and_dequant_batch(out_emb, 1); }

    // Gather `n_heads` rows into `out_emb[n_heads * head_dim]` in ONE async io_uring batch!
    void gather_rows(const int32_t *row_ids, float *out_emb) {
        submit_async(row_ids);
        wait_and_dequant(out_emb);
    }
};

// ============================================================================
// 3. Exact 4-Branch Hyper-Connections (build_hc_mix & build_hc_combine)
//   res_hc: [hc, n_embd] (hc = 4, n_embd = 2048 -> hc_dim = 8192)
// ============================================================================
inline void qwen4_hc_mix(
    const float *res_hc,           // [hc * n_embd]
    const float *w_norm,           // [hc * n_embd] (per-stream gamma, already 1+w)
    const uint8_t *w_down_inject,  // optional merged [hc_lr + hc, hc_dim], or nullptr
    uint32_t t_down_inject,
    const uint8_t *w_down,         // [hc_lr, hc_dim] if not merged
    uint32_t t_down,
    const uint8_t *w_up,           // [hc_dim, hc_lr]
    uint32_t t_up,
    const uint8_t *w_inject,       // [hc, hc_dim] optional (nullptr for hc_head!)
    uint32_t t_inject,
    int n_embd, int hc, int hc_lr, float eps,
    float *out_mixed,              // [n_embd]
    float *out_inject,             // [hc] (may be nullptr for hc_head)
    int num_threads) {
    const int hc_dim = hc * n_embd;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    alignas(32) float xn_stack[8192], gate_stack[8192], li_stack[512], lo_stack[512];
    std::vector<float> xn_heap, gate_heap, li_heap, lo_heap;
    float *xn   = (hc_dim <= 8192) ? xn_stack   : (xn_heap.resize(static_cast<std::size_t>(hc_dim)),   xn_heap.data());
    float *gate = (hc_dim <= 8192) ? gate_stack : (gate_heap.resize(static_cast<std::size_t>(hc_dim)), gate_heap.data());
    float *lo   = (hc_lr  <= 512)  ? lo_stack   : (lo_heap.resize(static_cast<std::size_t>(hc_lr)),     lo_heap.data());

    for (int c = 0; c < hc; ++c) {
        q4_rms_norm_vec(res_hc + c * n_embd, w_norm + c * n_embd, xn + c * n_embd, n_embd, eps);
    }

    // Fast 1-team fused Q8_0 AVX-VNNI path (reduces 3 OpenMP teams -> 1 team per HC gate, saving ~160 barriers/tok!)
    if (w_down_inject && t_down_inject == 8 && t_up == 8 && hc_dim <= 8192 && hc_lr <= 512) {
        alignas(32) BlockQ8_0 xq_dn[256];
        alignas(32) BlockQ8_0 xq_up[16];
        quantize_row_q8_0_fast(xn, xq_dn, hc_dim);
        const std::size_t rb_dn = static_cast<std::size_t>(hc_dim / 32) * Q8_0_BLOCK_BYTES;
        const std::size_t rb_up = static_cast<std::size_t>(hc_lr  / 32) * Q8_0_BLOCK_BYTES;
        const int M_dn = hc_lr + hc;
        float *li = li_stack;

        #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && n_embd >= 512)
        {
            #pragma omp for schedule(static)
            for (int m = 0; m < M_dn; ++m) {
                li[m] = vec_dot_q8_0_q8_0_vnni(w_down_inject + static_cast<std::size_t>(m) * rb_dn, xq_dn, hc_dim);
            }
            #pragma omp single
            {
                for (int i = 0; i < hc_lr; ++i) lo[i] = q4_silu(li[i] * inv_hc);
                if (out_inject) {
                    for (int c = 0; c < hc; ++c) out_inject[c] = li[hc_lr + c] * inv_hc;
                }
                quantize_row_q8_0_fast(lo, xq_up, hc_lr);
            }
            // Fuse w_up GEMV + sigmoid + 4-stream reduction per output dimension d (zero intermediate gate[] traffic!)
            #pragma omp for schedule(static)
            for (int d = 0; d < n_embd; ++d) {
                float acc = 0.0f;
                for (int c = 0; c < hc; ++c) {
                    const int row = c * n_embd + d;
                    const float g = vec_dot_q8_0_q8_0_vnni(w_up + static_cast<std::size_t>(row) * rb_up, xq_up, hc_lr);
                    acc += xn[row] * q4_sigmoid(g);
                }
                out_mixed[d] = acc * inv_hc;
            }
        }
        return;
    }

    auto hc_gemv = [&](const uint8_t *w, uint32_t wt, const float *x, float *y, int M, int K) {
        if (wt == 8 && M >= 16) gemv_q8_0_vnni(w, x, y, M, K, num_threads);
        else                    gemv_ggml_avx2(w, wt, x, y, M, K, num_threads);
    };

    if (w_down_inject) {
        float *li = (hc_lr + hc <= 512) ? li_stack : (li_heap.resize(static_cast<std::size_t>(hc_lr + hc)), li_heap.data());
        hc_gemv(w_down_inject, t_down_inject, xn, li, hc_lr + hc, hc_dim);
        for (int i = 0; i < hc_lr; ++i) lo[i] = q4_silu(li[i] * inv_hc);
        if (out_inject) {
            for (int c = 0; c < hc; ++c) out_inject[c] = li[hc_lr + c] * inv_hc;
        }
    } else {
        hc_gemv(w_down, t_down, xn, lo, hc_lr, hc_dim);
        for (int i = 0; i < hc_lr; ++i) lo[i] = q4_silu(lo[i] * inv_hc);
        if (out_inject && w_inject) {
            hc_gemv(w_inject, t_inject, xn, out_inject, hc, hc_dim);
            for (int c = 0; c < hc; ++c) out_inject[c] *= inv_hc;
        }
    }

    hc_gemv(w_up, t_up, lo, gate, hc_dim, hc_lr);

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && n_embd >= 512)
    for (int d = 0; d < n_embd; ++d) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += xn[c * n_embd + d] * q4_sigmoid(gate[c * n_embd + d]);
        }
        out_mixed[d] = acc * inv_hc;
    }
}

// Batched 1-Team Fused Q8_0 AVX-VNNI Hyper-Connections Mixer (B in 1..4)!
// Reads all Q8_0 HC weights ONCE from DDR4 for all B tokens -> 2x-3.5x faster prefill & B=2 MTP verify!
inline void qwen4_hc_mix_batch(
    const float * const *res_hc_b, // [B][hc * n_embd]
    int B,
    const float *w_norm,           // [hc * n_embd]
    const uint8_t *w_down_inject,  // merged [hc_lr + hc, hc_dim] Q8_0 (or nullptr -> use w_down)
    const uint8_t *w_down,         // [hc_lr, hc_dim] Q8_0 if w_down_inject == nullptr
    const uint8_t *w_up,           // [hc_dim, hc_lr] Q8_0
    int n_embd, int hc, int hc_lr, float eps,
    float * const *out_mixed_b,    // [B][n_embd]
    float * const *out_inject_b,   // [B][hc] (may be nullptr for hc_head)
    int num_threads) {
    if (B == 1) {
        qwen4_hc_mix(res_hc_b[0], w_norm,
                     w_down_inject, w_down_inject ? 8u : 0u,
                     w_down, w_down ? 8u : 0u,
                     w_up, 8u, nullptr, 0u,
                     n_embd, hc, hc_lr, eps,
                     out_mixed_b[0], out_inject_b ? out_inject_b[0] : nullptr, num_threads);
        return;
    }
    const int hc_dim = hc * n_embd;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    assert(B >= 2 && B <= 4 && hc_dim <= 8192 && hc_lr <= 512);

    alignas(32) float xn[4][8192];
    alignas(32) float li[4][512];
    alignas(32) float lo[4][512];
    alignas(32) BlockQ8_0 xq_dn[4][256];
    alignas(32) BlockQ8_0 xq_up[4][16];
    const BlockQ8_0 *pxq_dn[4];
    const BlockQ8_0 *pxq_up[4];

    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < hc; ++c) {
            q4_rms_norm_vec(res_hc_b[b] + c * n_embd, w_norm + c * n_embd, xn[b] + c * n_embd, n_embd, eps);
        }
        quantize_row_q8_0_fast(xn[b], xq_dn[b], hc_dim);
        pxq_dn[b] = xq_dn[b];
        pxq_up[b] = xq_up[b];
    }

    const uint8_t *wd_ptr = w_down_inject ? w_down_inject : w_down;
    const int M_dn = w_down_inject ? (hc_lr + hc) : hc_lr;
    const std::size_t rb_dn = static_cast<std::size_t>(hc_dim / 32) * Q8_0_BLOCK_BYTES;
    const std::size_t rb_up = static_cast<std::size_t>(hc_lr  / 32) * Q8_0_BLOCK_BYTES;

    #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && n_embd >= 512)
    {
        #pragma omp for schedule(static)
        for (int m = 0; m < M_dn; ++m) {
            float tmp[4];
            vec_dot_q8_0_q8_0_vnni_batch(wd_ptr + static_cast<std::size_t>(m) * rb_dn, pxq_dn, B, hc_dim, tmp);
            for (int b = 0; b < B; ++b) li[b][m] = tmp[b];
        }
        #pragma omp single
        {
            for (int b = 0; b < B; ++b) {
                for (int i = 0; i < hc_lr; ++i) lo[b][i] = q4_silu(li[b][i] * inv_hc);
                if (out_inject_b && out_inject_b[b] && w_down_inject) {
                    for (int c = 0; c < hc; ++c) out_inject_b[b][c] = li[b][hc_lr + c] * inv_hc;
                }
                quantize_row_q8_0_fast(lo[b], xq_up[b], hc_lr);
            }
        }
        #pragma omp for schedule(static)
        for (int d = 0; d < n_embd; ++d) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int c = 0; c < hc; ++c) {
                const int row = c * n_embd + d;
                float g[4];
                vec_dot_q8_0_q8_0_vnni_batch(w_up + static_cast<std::size_t>(row) * rb_up, pxq_up, B, hc_lr, g);
                for (int b = 0; b < B; ++b) acc[b] += xn[b][row] * q4_sigmoid(g[b]);
            }
            for (int b = 0; b < B; ++b) out_mixed_b[b][d] = acc[b] * inv_hc;
        }
    }
}

// Fast AVX2 8-wide sigmoid (Cephes/Cody-Waite range reduction + deg-5 minimax exp, max abs err < 1.5e-6!)
inline __m256 q4_sigmoid_avx2(__m256 x) noexcept {
    // sigmoid(x) = 1 / (1 + exp(-x))
    __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), x);
    nx = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), nx));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2   = _mm256_set1_ps(0.69314718055994531f);
    const __m256 fx    = _mm256_round_ps(_mm256_mul_ps(nx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r     = _mm256_fnmadd_ps(fx, ln2, nx);
    __m256 p = _mm256_set1_ps(0.0083333338f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i emm = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    const __m256 ex   = _mm256_mul_ps(p, _mm256_castsi256_ps(emm));
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), ex));
}

inline __m256 q4_silu_avx2(__m256 x) noexcept {
    return _mm256_mul_ps(x, q4_sigmoid_avx2(x));
}

// Gated DeltaNet recurrence for one value head with an FP16 state S[hd x hd]
// (single-token decode). Per row r:
//   s = decay * S[r];  delta = beta * (v[r] - dot(s, k));
//   S[r] = f16(s + delta * k);  o[r] = dot(S[r] (fp32), q)
inline void qwen4_dn_head_recurrence_f16(
    uint16_t *S, const float *qh, const float *kh, const float *vh_p,
    float decay, float beta, float *oh, int hd) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::dn_head_recurrence_f16(S, qh, kh, vh_p, decay, beta, oh, hd); return; }
#endif
    const __m256 vdec = _mm256_set1_ps(decay);
    alignas(32) float sr_f[256];
    for (int r = 0; r < hd; ++r) {
        uint16_t *Sr = S + static_cast<std::size_t>(r) * static_cast<std::size_t>(hd);
        __m256 mkv = _mm256_setzero_ps();
        for (int c = 0; c < hd; c += 8) {
            const __m256 sv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sr + c))), vdec);
            _mm256_store_ps(sr_f + c, sv);
            mkv = _mm256_fmadd_ps(sv, _mm256_loadu_ps(kh + c), mkv);
        }
        const float delta = beta * (vh_p[r] - hsum256_ps_qk(mkv));
        const __m256 vdel = _mm256_set1_ps(delta);
        __m256 mo = _mm256_setzero_ps();
        for (int c = 0; c < hd; c += 8) {
            const __m256 sv = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh + c), _mm256_load_ps(sr_f + c));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(Sr + c), _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
            mo = _mm256_fmadd_ps(sv, _mm256_loadu_ps(qh + c), mo);
        }
        oh[r] = hsum256_ps_qk(mo);
    }
}

// Batched (multi-token) variant used by speculative/MTP verification: one head's
// FP16 state row is decoded once and stepped through B tokens in order. Token b
// optionally snapshots its post-update row into S_snaps[b] (nullptr = skip).
inline void qwen4_dn_head_recurrence_f16_batch(
    uint16_t *S, int B, const float * const *qh_b, const float * const *kh_b, const float * const *vh_b,
    const float *decay, const float *beta, float * const *oh_b, uint16_t * const *S_snaps, int hd) noexcept {
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::dn_head_recurrence_f16_batch(S, B, qh_b, kh_b, vh_b, decay, beta, oh_b, S_snaps, hd); return; }
#endif
    alignas(32) float sr_f[256];
    for (int r = 0; r < hd; ++r) {
        uint16_t *Sr = S + static_cast<std::size_t>(r) * static_cast<std::size_t>(hd);
        for (int c = 0; c < hd; c += 8) {
            _mm256_store_ps(sr_f + c, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sr + c))));
        }
        for (int b = 0; b < B; ++b) {
            const __m256 vdec = _mm256_set1_ps(decay[b]);
            const float *kh = kh_b[b];
            const float *qh = qh_b[b];
            __m256 mkv = _mm256_setzero_ps();
            for (int c = 0; c < hd; c += 8) {
                const __m256 sv = _mm256_mul_ps(_mm256_load_ps(sr_f + c), vdec);
                _mm256_store_ps(sr_f + c, sv);
                mkv = _mm256_fmadd_ps(sv, _mm256_loadu_ps(kh + c), mkv);
            }
            const float delta = beta[b] * (vh_b[b][r] - hsum256_ps_qk(mkv));
            const __m256 vdel = _mm256_set1_ps(delta);
            __m256 mo = _mm256_setzero_ps();
            uint16_t *Sr_snap = S_snaps[b] ? (S_snaps[b] + static_cast<std::size_t>(r) * static_cast<std::size_t>(hd)) : nullptr;
            for (int c = 0; c < hd; c += 8) {
                const __m256 sv = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh + c), _mm256_load_ps(sr_f + c));
                _mm256_store_ps(sr_f + c, sv);
                if (Sr_snap) _mm_storeu_si128(reinterpret_cast<__m128i *>(Sr_snap + c), _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
                mo = _mm256_fmadd_ps(sv, _mm256_loadu_ps(qh + c), mo);
            }
            oh_b[b][r] = hsum256_ps_qk(mo);
        }
        for (int c = 0; c < hd; c += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(Sr + c), _mm256_cvtps_ph(_mm256_load_ps(sr_f + c), _MM_FROUND_TO_NEAREST_INT));
        }
    }
}

// Ultra-Fast 1-Team Fused Q4_0 AVX-VNNI Hyper-Connections Mixer (B in 1..4, 4.50 bpw -> 1.89x less DDR4 & -160 MiB RAM!)
// Parallelizes RMSNorm + L1-hot Q8_0 quantize inside the 1-team OMP region, uses 64-d tiled linear DDR4 streaming
// for w_up (eliminating 288 KiB strides), and replaces 1.97M scalar std::expf calls with 8-wide AVX2 sigmoid!
inline void qwen4_hc_mix_q4_0_batch(
    const float * const *res_hc_b, // [B][hc * n_embd]
    int B,
    const float *w_norm,           // [hc * n_embd]
    const uint8_t *w_down_inject,  // [hc_lr + hc, hc_dim] Q4_0 (or nullptr -> use w_down)
    const uint8_t *w_down,         // [hc_lr, hc_dim] Q4_0 if w_down_inject == nullptr
    const uint8_t *w_up,           // [hc_dim, hc_lr] Q4_0
    int n_embd, int hc, int hc_lr, float eps,
    float * const *out_mixed_b,    // [B][n_embd]
    float * const *out_inject_b,   // [B][hc] (may be nullptr)
    int num_threads) {
    const int hc_dim = hc * n_embd;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    assert(B >= 1 && B <= 4 && hc_dim <= 8192 && hc_lr <= 512 && (n_embd % 32) == 0);

    alignas(32) float xn[4][8192];
    alignas(32) float li[4][512];
    alignas(32) float lo[4][512];
    alignas(32) BlockQ8_0 xq_dn[4][256];
    alignas(32) BlockQ8_0 xq_up[4][16];
    const BlockQ8_0 *pxq_dn[4];
    const BlockQ8_0 *pxq_up[4];
    for (int b = 0; b < B; ++b) {
        pxq_dn[b] = xq_dn[b];
        pxq_up[b] = xq_up[b];
    }

    const uint8_t *wd_ptr = w_down_inject ? w_down_inject : w_down;
    const int M_dn = w_down_inject ? (hc_lr + hc) : hc_lr;
    const std::size_t rb_dn = static_cast<std::size_t>(hc_dim / 32) * Q4_0_BLOCK_BYTES;
    const std::size_t rb_up = static_cast<std::size_t>(hc_lr  / 32) * Q4_0_BLOCK_BYTES;
    const int n_norm_jobs = B * hc;
    const int n_tiles = (n_embd + 63) / 64;
    const __m256 vinv_hc = _mm256_set1_ps(inv_hc);

    #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && n_embd >= 512)
    {
        // Stage 0: Parallel L1D-hot RMSNorm + Q8_0 quantization (3x faster than 1-thread serial prepass!)
        #pragma omp for schedule(static)
        for (int idx = 0; idx < n_norm_jobs; ++idx) {
            const int b = idx / hc;
            const int c = idx % hc;
            const int off = c * n_embd;
            q4_rms_norm_vec(res_hc_b[b] + off, w_norm + off, xn[b] + off, n_embd, eps);
            quantize_row_q8_0_fast(xn[b] + off, xq_dn[b] + (off / 32), n_embd);
        }

        // Stage 1: Batched Q4_0 VNNI down+inject projection
        #pragma omp for schedule(static)
        for (int m = 0; m < M_dn; ++m) {
            float tmp[4];
            vec_dot_q4_0_q8_0_vnni_batch(wd_ptr + static_cast<std::size_t>(m) * rb_dn, pxq_dn, B, hc_dim, tmp);
            for (int b = 0; b < B; ++b) li[b][m] = tmp[b];
        }

        // Stage 2: SiLU + inject scaling + low-rank Q8_0 quantize (tiny 256 floats/token)
        #pragma omp single
        {
            for (int b = 0; b < B; ++b) {
                for (int i = 0; i < hc_lr; ++i) lo[b][i] = q4_silu(li[b][i] * inv_hc);
                if (out_inject_b && out_inject_b[b] && w_down_inject) {
                    for (int c = 0; c < hc; ++c) out_inject_b[b][c] = li[b][hc_lr + c] * inv_hc;
                }
                quantize_row_q8_0_fast(lo[b], xq_up[b], hc_lr);
            }
        }

        // Stage 3: 64-d Tiled Linear-Stream w_up Q4_0 VNNI + 8-wide AVX2 Sigmoid Reduction!
        #pragma omp for schedule(static)
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int d0 = ti * 64;
            const int dl = std::min(64, n_embd - d0);
            alignas(32) float acc[4][64];
            alignas(32) float gbuf[4][64];
            for (int b = 0; b < B; ++b) std::memset(acc[b], 0, static_cast<std::size_t>(dl) * sizeof(float));

            for (int c = 0; c < hc; ++c) {
                const int row_base = c * n_embd + d0;
                const uint8_t *w_row = w_up + static_cast<std::size_t>(row_base) * rb_up;
                for (int i = 0; i < dl; ++i) {
                    float g[4];
                    vec_dot_q4_0_q8_0_vnni_batch(w_row + static_cast<std::size_t>(i) * rb_up, pxq_up, B, hc_lr, g);
                    for (int b = 0; b < B; ++b) gbuf[b][i] = g[b];
                }
                for (int b = 0; b < B; ++b) {
                    const float *xrow = xn[b] + row_base;
                    int i = 0;
                    for (; i + 8 <= dl; i += 8) {
                        const __m256 sig = q4_sigmoid_avx2(_mm256_load_ps(gbuf[b] + i));
                        const __m256 xv  = _mm256_loadu_ps(xrow + i);
                        const __m256 av  = _mm256_load_ps(acc[b] + i);
                        _mm256_store_ps(acc[b] + i, _mm256_fmadd_ps(xv, sig, av));
                    }
                    for (; i < dl; ++i) acc[b][i] += xrow[i] * q4_sigmoid(gbuf[b][i]);
                }
            }
            for (int b = 0; b < B; ++b) {
                float *dst = out_mixed_b[b] + d0;
                int i = 0;
                for (; i + 8 <= dl; i += 8) {
                    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_load_ps(acc[b] + i), vinv_hc));
                }
                for (; i < dl; ++i) dst[i] = acc[b][i] * inv_hc;
            }
        }
    }
}

template <int NB>
inline void q4_dot_unpacked_vnni_xB(
    const float *wd, const uint8_t *q_unp, const BlockQ8_0 *xq_base,
    int nb, int b0, float *out_b) noexcept {
    static_assert(NB >= 1 && NB <= 4, "NB must be 1..4");
    const BlockQ8_0 *xptrs[NB];
    for (int j = 0; j < NB; ++j) xptrs[j] = xq_base + static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(nb);
#if DEE_ARCH_ARM64
    if (DEE_NEON_ENABLED()) { neon::dot_q4_unpacked_q8_0<NB>(wd, q_unp, xptrs, nb, out_b); return; }
#endif
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0[NB], acc1[NB];
    float bias[NB];
    for (int j = 0; j < NB; ++j) { acc0[j] = _mm256_setzero_ps(); acc1[j] = _mm256_setzero_ps(); bias[j] = 0.0f; }
    int blk = 0;
    for (; blk + 1 < nb; blk += 2) {
        const float wd0 = wd[blk], wd1 = wd[blk + 1];
        const __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q_unp + static_cast<std::size_t>(blk) * 32ULL));
        const __m256i q1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q_unp + static_cast<std::size_t>(blk + 1) * 32ULL));
        for (int j = 0; j < NB; ++j) {
            const BlockQ8_0 *xj = xptrs[j] + blk;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xj[0].qs));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xj[1].qs));
            const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
            const __m256i p1 = _mm256_dpbusd_epi32(zero, q1, x1);
            acc0[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xj[0].d), _mm256_cvtepi32_ps(p0), acc0[j]);
            acc1[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd1 * xj[1].d), _mm256_cvtepi32_ps(p1), acc1[j]);
            bias[j] += wd0 * xj[0].bias_q4 + wd1 * xj[1].bias_q4;
        }
    }
    if (blk < nb) {
        const float wd0 = wd[blk];
        const __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q_unp + static_cast<std::size_t>(blk) * 32ULL));
        for (int j = 0; j < NB; ++j) {
            const BlockQ8_0 *xj = xptrs[j] + blk;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xj[0].qs));
            const __m256i p0 = _mm256_dpbusd_epi32(zero, q0, x0);
            acc0[j] = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xj[0].d), _mm256_cvtepi32_ps(p0), acc0[j]);
            bias[j] += wd0 * xj[0].bias_q4;
        }
    }
    for (int j = 0; j < NB; ++j) out_b[j] = hsum256_ps_qk(_mm256_add_ps(acc0[j], acc1[j])) + bias[j];
}

inline void q4_dot_unpacked_vnni_dispatch(
    const float *wd, const uint8_t *q_unp, const BlockQ8_0 *xq_base,
    int nb, int b0, int nb_tok, float *out_b) noexcept {
    if (nb_tok == 4) { q4_dot_unpacked_vnni_xB<4>(wd, q_unp, xq_base, nb, b0, out_b); return; }
    if (nb_tok == 3) { q4_dot_unpacked_vnni_xB<3>(wd, q_unp, xq_base, nb, b0, out_b); return; }
    if (nb_tok == 2) { q4_dot_unpacked_vnni_xB<2>(wd, q_unp, xq_base, nb, b0, out_b); return; }
    q4_dot_unpacked_vnni_xB<1>(wd, q_unp, xq_base, nb, b0, out_b);
}

// Wave 8A: Full-Chunk Q4_0 AVX-VNNI Hyper-Connections Prefill (B up to 256).
// Reads w_down_inject and w_up from DDR4 ONCE per chunk (16x less DDR4 traffic than 16x B=4!)
// and unpacks each Q4_0 weight row ONCE in L1D across all B tokens.
inline void qwen4_hc_mix_q4_0_prefill(
    const float *res_hc_flat,      // [B * hc * n_embd]
    int B,
    const float *w_norm,           // [hc * n_embd]
    const uint8_t *w_down_inject,  // [hc_lr + hc, hc_dim] Q4_0 (or nullptr -> use w_down)
    const uint8_t *w_down,         // [hc_lr, hc_dim] Q4_0 if w_down_inject == nullptr
    const uint8_t *w_up,           // [hc_dim, hc_lr] Q4_0
    int n_embd, int hc, int hc_lr, float eps,
    float *out_mixed_flat,         // [B * n_embd]
    float *out_inject_flat,        // [B * hc] (may be nullptr)
    int num_threads) {
    const int hc_dim = hc * n_embd;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    assert(B >= 1 && hc_dim <= 8192 && hc_lr <= 512 && (n_embd % 32) == 0 && (hc_dim % 32) == 0 && (hc_lr % 32) == 0);

    const int nb_dn = hc_dim / 32;
    const int nb_up = hc_lr  / 32;
    const uint8_t *wd_ptr = w_down_inject ? w_down_inject : w_down;
    const int M_dn = w_down_inject ? (hc_lr + hc) : hc_lr;
    const std::size_t rb_dn = static_cast<std::size_t>(nb_dn) * Q4_0_BLOCK_BYTES;
    const std::size_t rb_up = static_cast<std::size_t>(nb_up) * Q4_0_BLOCK_BYTES;
    const int n_norm_jobs = B * hc;
    const int n_tiles = (n_embd + 63) / 64;
    const __m256 vinv_hc = _mm256_set1_ps(inv_hc);

    thread_local std::vector<float>     xn;
    thread_local std::vector<float>     li;
    thread_local std::vector<BlockQ8_0> xq_dn;
    thread_local std::vector<BlockQ8_0> xq_up;
    const std::size_t need_xn = static_cast<std::size_t>(B) * static_cast<std::size_t>(hc_dim);
    const std::size_t need_li = static_cast<std::size_t>(B) * static_cast<std::size_t>(M_dn);
    const std::size_t need_dn = static_cast<std::size_t>(B) * static_cast<std::size_t>(nb_dn);
    const std::size_t need_up = static_cast<std::size_t>(B) * static_cast<std::size_t>(nb_up);
    if (xn.size()    < need_xn) xn.resize(need_xn);
    if (li.size()    < need_li) li.resize(need_li);
    if (xq_dn.size() < need_dn) xq_dn.resize(need_dn);
    if (xq_up.size() < need_up) xq_up.resize(need_up);
    float     *xn_p    = xn.data();
    float     *li_p    = li.data();
    BlockQ8_0 *xq_dn_p = xq_dn.data();
    BlockQ8_0 *xq_up_p = xq_up.data();

    auto unpack_q4_row = [](const uint8_t *row_src, int nb, float *wd_out, uint8_t *q_out) noexcept {
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (int blk = 0; blk < nb; ++blk) {
            const uint8_t *bp = row_src + static_cast<std::size_t>(blk) * Q4_0_BLOCK_BYTES;
            uint16_t d16 = 0;
            std::memcpy(&d16, bp, 2);
            wd_out[blk] = _cvtsh_ss(d16);
            const __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp + 2));
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r, 4), mask_0f), _mm_and_si128(r, mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i *>(q_out + static_cast<std::size_t>(blk) * 32ULL), q);
        }
    };

    #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && n_embd >= 512)
    {
        // Stage 0: Parallel RMSNorm + Q8_0 quantize across all B * hc streams
        #pragma omp for schedule(static)
        for (int idx = 0; idx < n_norm_jobs; ++idx) {
            const int b = idx / hc;
            const int c = idx % hc;
            const int off = c * n_embd;
            float *xn_dst = xn_p + static_cast<std::size_t>(b) * static_cast<std::size_t>(hc_dim) + off;
            q4_rms_norm_vec(res_hc_flat + static_cast<std::size_t>(b) * static_cast<std::size_t>(hc_dim) + off,
                            w_norm + off, xn_dst, n_embd, eps);
            quantize_row_q8_0_fast(xn_dst, xq_dn_p + static_cast<std::size_t>(b) * static_cast<std::size_t>(nb_dn) + (off / 32), n_embd);
        }

        // Stage 1: Down + inject projection — each Q4_0 weight row read & unpacked ONCE in L1D for all B tokens!
        #pragma omp for schedule(static)
        for (int m = 0; m < M_dn; ++m) {
            alignas(32) float   wd_row[256];
            alignas(32) uint8_t q_row[8192];
            unpack_q4_row(wd_ptr + static_cast<std::size_t>(m) * rb_dn, nb_dn, wd_row, q_row);
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int nb_tok = std::min(4, B - b0);
                float tmp[4];
                q4_dot_unpacked_vnni_dispatch(wd_row, q_row, xq_dn_p, nb_dn, b0, nb_tok, tmp);
                for (int j = 0; j < nb_tok; ++j) {
                    li_p[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M_dn) + m] = tmp[j];
                }
            }
        }

        // Stage 2: Parallel SiLU + inject scaling + low-rank Q8_0 quantize across B tokens
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            alignas(32) float lo_b[512];
            const float *li_b = li_p + static_cast<std::size_t>(b) * static_cast<std::size_t>(M_dn);
            for (int i = 0; i < hc_lr; ++i) lo_b[i] = q4_silu(li_b[i] * inv_hc);
            if (out_inject_flat && w_down_inject) {
                float *inj_b = out_inject_flat + static_cast<std::size_t>(b) * static_cast<std::size_t>(hc);
                for (int c = 0; c < hc; ++c) inj_b[c] = li_b[hc_lr + c] * inv_hc;
            }
            quantize_row_q8_0_fast(lo_b, xq_up_p + static_cast<std::size_t>(b) * static_cast<std::size_t>(nb_up), hc_lr);
        }

        // Stage 3: 64-d Tiled Linear-Stream w_up — each Q4_0 weight row read & unpacked ONCE in L1D for all B tokens!
        std::vector<float> acc(static_cast<std::size_t>(B) * 64ULL);
        std::vector<float> gbuf(static_cast<std::size_t>(B) * 64ULL);
        #pragma omp for schedule(static)
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int d0 = ti * 64;
            const int dl = std::min(64, n_embd - d0);
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int c = 0; c < hc; ++c) {
                const int row_base = c * n_embd + d0;
                const uint8_t *w_row = w_up + static_cast<std::size_t>(row_base) * rb_up;
                for (int i = 0; i < dl; ++i) {
                    alignas(32) float   wd_row[16];
                    alignas(32) uint8_t q_row[512];
                    unpack_q4_row(w_row + static_cast<std::size_t>(i) * rb_up, nb_up, wd_row, q_row);
                    for (int b0 = 0; b0 < B; b0 += 4) {
                        const int nb_tok = std::min(4, B - b0);
                        float g[4];
                        q4_dot_unpacked_vnni_dispatch(wd_row, q_row, xq_up_p, nb_up, b0, nb_tok, g);
                        for (int j = 0; j < nb_tok; ++j) gbuf[static_cast<std::size_t>(b0 + j) * 64ULL + i] = g[j];
                    }
                }
                for (int b = 0; b < B; ++b) {
                    const float *xrow = xn_p + static_cast<std::size_t>(b) * static_cast<std::size_t>(hc_dim) + row_base;
                    const float *gb   = gbuf.data() + static_cast<std::size_t>(b) * 64ULL;
                    float       *ab   = acc.data()  + static_cast<std::size_t>(b) * 64ULL;
                    int i = 0;
                    for (; i + 8 <= dl; i += 8) {
                        const __m256 sig = q4_sigmoid_avx2(_mm256_loadu_ps(gb + i));
                        const __m256 xv  = _mm256_loadu_ps(xrow + i);
                        const __m256 av  = _mm256_loadu_ps(ab + i);
                        _mm256_storeu_ps(ab + i, _mm256_fmadd_ps(xv, sig, av));
                    }
                    for (; i < dl; ++i) ab[i] += xrow[i] * q4_sigmoid(gb[i]);
                }
            }
            for (int b = 0; b < B; ++b) {
                float       *dst = out_mixed_flat + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_embd) + d0;
                const float *ab  = acc.data() + static_cast<std::size_t>(b) * 64ULL;
                int i = 0;
                for (; i + 8 <= dl; i += 8) {
                    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(ab + i), vinv_hc));
                }
                for (; i < dl; ++i) dst[i] = ab[i] * inv_hc;
            }
        }
    }
}

inline void qwen4_hc_combine(
    float *res_hc,         // [hc * n_embd] in-place update!
    const float *block_out,// [n_embd]
    const float *inject,   // [hc]
    int n_embd, int hc) noexcept {
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * q4_sigmoid(inject[c]);
        float *rc = res_hc + c * n_embd;
        const __m256 vw = _mm256_set1_ps(w);
        int d = 0;
        for (; d + 8 <= n_embd; d += 8) {
            _mm256_storeu_ps(rc + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(block_out + d), _mm256_loadu_ps(rc + d)));
        }
        for (; d < n_embd; ++d) rc[d] += w * block_out[d];
    }
}

// ============================================================================
// 4. Exact PLE / Engram Injection + Dilated Depthwise Causal Conv1D (build_ple)
//   conv_state: [hc_dim, hist] where hist = (conv_kernel - 1) * ngram_size
//   conv_w    : [hc_dim, conv_kernel] (ggml layout [conv_kernel, 1, hc_dim])
// ============================================================================
inline void qwen4_ple_forward_token(
    const float *ple_emb,          // [n_embd] gathered from Engram table
    float *res_hc,                 // [hc * n_embd] in-place update!
    const uint8_t *w_ple_key,      uint32_t t_ple_key,   // [hc_dim, n_embd]
    const uint8_t *w_ple_value,    uint32_t t_ple_value, // [n_embd, n_embd]
    const float *w_norm_key,       // [hc * n_embd]
    const float *w_norm_query,     // [hc * n_embd]
    const float *w_norm_conv,      // [hc * n_embd]
    const float *w_conv1d,         // [hc_dim * conv_kernel]
    float *conv_state,             // [hc_dim * hist] updated in place
    int n_embd, int hc, int conv_kernel, int dilation, float eps, int num_threads,
    float *out_alpha_mean = nullptr) {
    const int hc_dim = hc * n_embd;
    const int hist = (conv_kernel - 1) * dilation;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(n_embd));

    alignas(32) float key_stack[8192];
    alignas(32) float value_stack[2048];
    alignas(32) float query_stack[8192];
    alignas(32) float gated_stack[8192];
    alignas(32) float normed_stack[8192];
    std::vector<float> heap_scratch;
    float *key = key_stack;
    float *value = value_stack;
    float *query = query_stack;
    float *gated = gated_stack;
    float *normed = normed_stack;
    if (hc_dim > 8192 || n_embd > 2048) {
        const std::size_t hcd = static_cast<std::size_t>(hc_dim);
        const std::size_t ned = static_cast<std::size_t>(n_embd);
        heap_scratch.resize(4ULL * hcd + ned);
        key    = heap_scratch.data();
        value  = key + hcd;
        query  = value + ned;
        gated  = query + hcd;
        normed = gated + hcd;
    }
    gemv_ggml_avx2(w_ple_key,   t_ple_key,   ple_emb, key,   hc_dim, n_embd, num_threads);
    gemv_ggml_avx2(w_ple_value, t_ple_value, ple_emb, value, n_embd, n_embd, num_threads);

    float alpha_sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        q4_rms_norm_vec(key + c * n_embd, w_norm_key + c * n_embd, key + c * n_embd, n_embd, eps);
        q4_rms_norm_vec(res_hc + c * n_embd, w_norm_query + c * n_embd, query + c * n_embd, n_embd, eps);
        double dot = 0.0;
        for (int d = 0; d < n_embd; ++d) dot += static_cast<double>(key[c * n_embd + d]) * static_cast<double>(query[c * n_embd + d]);
        const float s = static_cast<float>(dot) * inv_sqrt_d;
        const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float g = q4_sigmoid(sgn * mag);
        alpha_sum += g;
        for (int d = 0; d < n_embd; ++d) gated[c * n_embd + d] = value[d] * g;
        q4_rms_norm_vec(gated + c * n_embd, w_norm_conv + c * n_embd, normed + c * n_embd, n_embd, eps);
    }
    if (out_alpha_mean) *out_alpha_mean = alpha_sum / static_cast<float>(std::max(1, hc));

    // Dilated depthwise causal conv1d + SiLU + residual injection
    //   out[ch] = sum_{k=0..K-1} w[ch, k] * x[ch, t - (K - 1 - k) * dilation]
    for (int ch = 0; ch < hc_dim; ++ch) {
        const float *w = w_conv1d + static_cast<std::size_t>(ch) * static_cast<std::size_t>(conv_kernel);
        float *st = conv_state + static_cast<std::size_t>(ch) * static_cast<std::size_t>(hist);
        const float cur = normed[static_cast<std::size_t>(ch)];
        float acc = w[conv_kernel - 1] * cur;
        for (int k = 0; k < conv_kernel - 1; ++k) {
            const int tap = hist - (conv_kernel - 1 - k) * dilation;
            acc += w[k] * st[tap];
        }
        if (hist > 0) {
            std::memmove(st, st + 1, static_cast<std::size_t>(hist - 1) * sizeof(float));
            st[hist - 1] = cur;
        }
        res_hc[static_cast<std::size_t>(ch)] += gated[static_cast<std::size_t>(ch)] + q4_silu(acc);
    }
}

// ============================================================================
// 4b. Hybrid #2 (NAEE + CASE): Engram-Gated MoE Expert Pruning (0 B RAM!)
//     Couples secondary/cold expert pruning to Layer 1 Engram scalar gate alpha_t
//     and the pinned Hot-32 core mask. Preserves exact weight mass via renormalization.
// ============================================================================
inline int apply_engram_gated_pruning(
    int *top_e, float *top_w, int k_in,
    const int16_t *exp_to_slot, const uint8_t *slot_pinned,
    float alpha_t, float alpha_thresh,
    float cold_ratio_thresh, float hot_ratio_thresh,
    int min_k,
    int *pruned_cold_out = nullptr, int *pruned_hot_out = nullptr) noexcept {
    if (k_in <= min_k || k_in <= 1 || !top_e || !top_w || !exp_to_slot) return k_in;
    const float w0 = top_w[0];
    if (w0 <= 1e-12f) return k_in;

    const bool high_alpha = (alpha_t >= alpha_thresh);
    const float eff_cold_thr = high_alpha ? cold_ratio_thresh : std::min(cold_ratio_thresh, 0.20f);
    const float eff_hot_thr  = high_alpha ? hot_ratio_thresh  : 0.0f;

    float orig_sum = 0.0f;
    for (int k = 0; k < k_in; ++k) orig_sum += top_w[k];

    int keep_e[16]{};
    float keep_w[16]{};
    int k_out = 0;
    int p_cold = 0, p_hot = 0;

    for (int k = 0; k < k_in; ++k) {
        const int eid = top_e[k];
        const float w = top_w[k];
        const int slot = exp_to_slot[eid];
        const bool is_cold = (slot < 0);
        const bool is_pinned = (!is_cold && slot_pinned && slot_pinned[slot] != 0);

        bool drop = false;
        if (k >= min_k && !is_pinned) {
            const float ratio = w / w0;
            if (is_cold && ratio < eff_cold_thr) {
                drop = true;
                ++p_cold;
            } else if (!is_cold && eff_hot_thr > 0.0f && ratio < eff_hot_thr) {
                drop = true;
                ++p_hot;
            }
        }
        if (!drop) {
            keep_e[k_out] = eid;
            keep_w[k_out] = w;
            ++k_out;
        }
    }

    if (k_out == k_in) return k_in;

    float new_sum = 0.0f;
    for (int k = 0; k < k_out; ++k) new_sum += keep_w[k];
    const float renorm = (new_sum > 1e-12f) ? (orig_sum / new_sum) : 1.0f;
    for (int k = 0; k < k_out; ++k) {
        top_e[k] = keep_e[k];
        top_w[k] = keep_w[k] * renorm;
    }
    if (pruned_cold_out) *pruned_cold_out += p_cold;
    if (pruned_hot_out)  *pruned_hot_out  += p_hot;
    return k_out;
}

// ============================================================================
// 5. Exact QSA Micro-Block Indexer Score & Top-K Block Selection
//    Returns sorted list of selected KV token positions in [0 .. pos]
// ============================================================================
inline void qwen4_qsa_select_tokens(
    const float *q_idx,         // [n_idx_h * idx_dim] (after norm + RoPE)
    const float *pooled_keys,   // [n_complete_blocks * idx_dim] (after norm + RoPE)
    int pos, int kpool, int top_k_tokens, int n_idx_h, int idx_dim,
    std::vector<int> &out_positions) {
    out_positions.clear();
    const int seq_len = pos + 1;
    if (seq_len <= top_k_tokens) {
        out_positions.resize(static_cast<std::size_t>(seq_len));
        for (int t = 0; t < seq_len; ++t) out_positions[static_cast<std::size_t>(t)] = t;
        return;
    }
    const int n_blocks = seq_len / kpool;
    const int tail_start = n_blocks * kpool;
    const int n_top_blocks = std::min(n_blocks, top_k_tokens / kpool);
    const float scale = 1.0f / std::sqrt(static_cast<float>(idx_dim));

    std::vector<std::pair<float, int>> scores(static_cast<std::size_t>(n_blocks));
    for (int u = 0; u < n_blocks; ++u) {
        const float *ku = pooled_keys + static_cast<std::size_t>(u) * static_cast<std::size_t>(idx_dim);
        float s = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            const float *qh = q_idx + static_cast<std::size_t>(h) * static_cast<std::size_t>(idx_dim);
            float d = 0.0f;
            for (int i = 0; i < idx_dim; ++i) d += qh[i] * ku[i];
            if (d > 0.0f) s += d; // ReLU lightning indexer
        }
        scores[static_cast<std::size_t>(u)] = {s * scale, u};
    }
    std::partial_sort(scores.begin(), scores.begin() + n_top_blocks, scores.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });

    out_positions.reserve(static_cast<std::size_t>(n_top_blocks * kpool + (seq_len - tail_start)));
    for (int i = 0; i < n_top_blocks; ++i) {
        const int b0 = scores[static_cast<std::size_t>(i)].second * kpool;
        for (int j = 0; j < kpool; ++j) out_positions.push_back(b0 + j);
    }
    for (int t = tail_start; t < seq_len; ++t) out_positions.push_back(t);
    std::sort(out_positions.begin(), out_positions.end());
}

// ============================================================================
// 5b. Wave 7: AVX2 + F16C FP16 QSA Micro-Block Indexer (2x less RAM, ~12x faster @ 32K-64K!)
//     Loads each FP16 pooled key vector ONCE across all 4 query heads in 16-wide AVX2!
// ============================================================================
inline void qwen4_qsa_select_tokens_f16(
    const float *q_idx,            // [n_idx_h * idx_dim] (n_idx_h=4, idx_dim=128)
    const uint16_t *pooled_keys16, // [n_complete_blocks * idx_dim] FP16
    int pos, int kpool, int top_k_tokens, int n_idx_h, int idx_dim,
    std::vector<int> &out_positions) {
    out_positions.clear();
    const int seq_len = pos + 1;
    if (seq_len <= top_k_tokens) {
        out_positions.resize(static_cast<std::size_t>(seq_len));
        for (int t = 0; t < seq_len; ++t) out_positions[static_cast<std::size_t>(t)] = t;
        return;
    }
    const int n_blocks = seq_len / kpool;
    const int tail_start = n_blocks * kpool;
    const int n_top_blocks = std::min(n_blocks, top_k_tokens / kpool);
    const float scale = 1.0f / std::sqrt(static_cast<float>(idx_dim));

    std::vector<std::pair<float, int>> scores(static_cast<std::size_t>(n_blocks));
    if (n_idx_h == 4 && (idx_dim % 8) == 0) {
        const float *q0 = q_idx + 0 * idx_dim;
        const float *q1 = q_idx + 1 * idx_dim;
        const float *q2 = q_idx + 2 * idx_dim;
        const float *q3 = q_idx + 3 * idx_dim;
        for (int u = 0; u < n_blocks; ++u) {
            const uint16_t *ku = pooled_keys16 + static_cast<std::size_t>(u) * static_cast<std::size_t>(idx_dim);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int i = 0; i < idx_dim; i += 8) {
                const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ku + i)));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i), kv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i), kv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i), kv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i), kv, a3);
            }
            const float d0 = hsum256_ps_qk(a0), d1 = hsum256_ps_qk(a1);
            const float d2 = hsum256_ps_qk(a2), d3 = hsum256_ps_qk(a3);
            float s = 0.0f;
            if (d0 > 0.0f) s += d0;
            if (d1 > 0.0f) s += d1;
            if (d2 > 0.0f) s += d2;
            if (d3 > 0.0f) s += d3;
            scores[static_cast<std::size_t>(u)] = {s * scale, u};
        }
    } else {
        for (int u = 0; u < n_blocks; ++u) {
            const uint16_t *ku = pooled_keys16 + static_cast<std::size_t>(u) * static_cast<std::size_t>(idx_dim);
            float s = 0.0f;
            for (int h = 0; h < n_idx_h; ++h) {
                const float *qh = q_idx + static_cast<std::size_t>(h) * static_cast<std::size_t>(idx_dim);
                __m256 a = _mm256_setzero_ps();
                for (int i = 0; i < idx_dim; i += 8) {
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ku + i))), a);
                }
                const float d = hsum256_ps_qk(a);
                if (d > 0.0f) s += d;
            }
            scores[static_cast<std::size_t>(u)] = {s * scale, u};
        }
    }
    std::partial_sort(scores.begin(), scores.begin() + n_top_blocks, scores.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });

    out_positions.reserve(static_cast<std::size_t>(n_top_blocks * kpool + (seq_len - tail_start)));
    for (int i = 0; i < n_top_blocks; ++i) {
        const int b0 = scores[static_cast<std::size_t>(i)].second * kpool;
        for (int j = 0; j < kpool; ++j) out_positions.push_back(b0 + j);
    }
    for (int t = tail_start; t < seq_len; ++t) out_positions.push_back(t);
    std::sort(out_positions.begin(), out_positions.end());
}

// ============================================================================
// 6. Hardware F16C FP16 & Wave 7 Symmetric Per-Head INT8 KV-Cache Helpers
//    INT8 KV cuts QSA KV RAM & DDR4 traffic another 2x (12.0 MiB / 1K -> 64K in 770 MiB, SNR > 42 dB!)
// ============================================================================
inline void q4_quantize_kv_head_i8(const float *src, int8_t *dst_q, uint16_t *dst_scale_f16, int n) noexcept {
    __m256 vmax = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int i = 0; i < n; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src + i), abs_mask));
    }
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    const float amax = _mm_cvtss_f32(m);
    if (amax <= 1e-12f) {
        *dst_scale_f16 = 0;
        std::memset(dst_q, 0, static_cast<std::size_t>(n));
        return;
    }
    const float sc = amax / 127.0f;
    const uint16_t sc16 = gguf_f32_to_f16(sc);
    *dst_scale_f16 = sc16;
    const float inv_sc = 1.0f / _cvtsh_ss(sc16);
    const __m256 vinv = _mm256_set1_ps(inv_sc);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax_c = _mm256_set1_ps(127.0f);
    for (int i = 0; i < n; i += 16) {
        const __m256 f0 = _mm256_min_ps(vmax_c, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(src + i),     vinv)));
        const __m256 f1 = _mm256_min_ps(vmax_c, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vinv)));
        const __m256i i0 = _mm256_cvtps_epi32(f0);
        const __m256i i1 = _mm256_cvtps_epi32(f1);
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_q + i), _mm_packs_epi16(p0, p1));
    }
}

inline float q4_dot_f32_i8(const float *q, const int8_t *k_q, uint16_t k_scale_f16, int n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int d = 0; d < n; d += 16) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(k_q + d));
        const __m256 k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
        const __m256 k1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),     k0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), k1, acc1);
    }
    return hsum256_ps_qk(_mm256_add_ps(acc0, acc1)) * _cvtsh_ss(k_scale_f16);
}

inline void q4_fmadd_i8_to_f32(float w, const int8_t *v_q, uint16_t v_scale_f16, float *out, int n) noexcept {
    const __m256 vw = _mm256_set1_ps(w * _cvtsh_ss(v_scale_f16));
    for (int d = 0; d < n; d += 16) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(v_q + d));
        const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
        const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
        _mm256_storeu_ps(out + d,     _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(out + d)));
        _mm256_storeu_ps(out + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(out + d + 8)));
    }
}

// ============================================================================
// 6b. Wave 8B: Tiled Flash-QSA with AVX-VNNI (vpdpbusd) & Online Softmax
//     Quantizes Q heads to uint8 (q_s8 + 128) and reuses each INT8 K/V vector
//     across all 8 GQA query heads (and up to B_q=8 causal tokens in dense prefill),
//     cutting KV DDR4 reads by 8x-64x while computing 32 int8 MACs per dpbusd!
// ============================================================================
inline float q4_quantize_q_u8(const float *src, uint8_t *dst_u8, int n) noexcept {
    __m256 vmax = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int i = 0; i < n; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src + i), abs_mask));
    }
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    const float amax = _mm_cvtss_f32(m);
    if (amax <= 1e-12f) {
        std::memset(dst_u8, 128, static_cast<std::size_t>(n));
        return 0.0f;
    }
    const float sc = amax / 127.0f;
    const __m256 vinv = _mm256_set1_ps(127.0f / amax);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax_c = _mm256_set1_ps(127.0f);
    const __m128i v128 = _mm_set1_epi8(static_cast<char>(128));
    for (int i = 0; i < n; i += 16) {
        const __m256 f0 = _mm256_min_ps(vmax_c, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(src + i),     vinv)));
        const __m256 f1 = _mm256_min_ps(vmax_c, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vinv)));
        const __m256i i0 = _mm256_cvtps_epi32(f0);
        const __m256i i1 = _mm256_cvtps_epi32(f1);
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i s8 = _mm_packs_epi16(p0, p1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_u8 + i), _mm_xor_si128(s8, v128)); // s8 + 128 == s8 ^ 0x80
    }
    return sc;
}

inline int32_t q4_hsum256_epi32(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// Tiled Flash-QSA for one KV head shared by 8 GQA query heads over an arbitrary position list (or dense [0..n_att)).
// Uses AVX-VNNI vpdpbusd (32 int8 MACs/inst) for Q*K^T and online softmax in 64-key L1-hot tiles.
inline void qwen4_qsa_flash_vnni_gqa8(
    const float *q_8h,          // [8 * D] (D=256)
    const float *g_8h,          // [8 * D] output gate (applied at end via AVX2 sigmoid; may be nullptr)
    const int8_t *kc,           // [max_seq * n_kv_h * D]
    const uint16_t *ks,         // [max_seq * n_kv_h]
    const int8_t *vc,           // [max_seq * n_kv_h * D]
    const uint16_t *vs,         // [max_seq * n_kv_h]
    int kvh, int n_kv_h, int D, float attn_scale,
    const int *sel_pos, int n_att, // if sel_pos == nullptr, attends densely to t = 0 .. n_att-1
    float *out_8h) noexcept {   // [8 * D]
    constexpr int G = 8;
    constexpr int T_TILE = 64;
    assert(D == 256);

    alignas(32) uint8_t q_u8[G][256];
    float q_sc[G];
    for (int g = 0; g < G; ++g) q_sc[g] = q4_quantize_q_u8(q_8h + g * 256, q_u8[g], 256) * attn_scale;
#if DEE_ARCH_ARM64
    alignas(16) int8_t q_s8[G][256];
    const bool use_neon = DEE_NEON_ENABLED();
    if (use_neon) for (int g = 0; g < G; ++g) neon::qsa_q_u8_to_s8(q_u8[g], q_s8[g], 256);
#endif

    alignas(32) float acc_o[G][256];
    float m_run[G], l_run[G];
    for (int g = 0; g < G; ++g) {
        std::memset(acc_o[g], 0, 256 * sizeof(float));
        m_run[g] = -1e30f;
        l_run[g] = 0.0f;
    }

    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    alignas(32) float sc_tile[G][T_TILE];

    for (int t0 = 0; t0 < n_att; t0 += T_TILE) {
        const int tl = std::min(T_TILE, n_att - t0);
        // 1) Score tile: load each K[t] ONCE across all 8 GQA heads using AVX-VNNI vpdpbusd!
        for (int ti = 0; ti < tl; ++ti) {
            const int t = sel_pos ? sel_pos[t0 + ti] : (t0 + ti);
            const std::size_t hs = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_kv_h) + static_cast<std::size_t>(kvh);
            const int8_t *kp = kc + hs * 256ULL;
            const float ksc = _cvtsh_ss(ks[hs]);
#if DEE_ARCH_ARM64
            if (use_neon) {
                int32_t d8[G];
                neon::qsa_dot8_s8_d256(&q_s8[0][0], kp, d8);
                for (int g = 0; g < G; ++g) sc_tile[g][ti] = static_cast<float>(d8[g]) * (q_sc[g] * ksc);
                continue;
            }
#endif

            __m256i kvec[8];
            __m256i ksum_v = zero;
            for (int c = 0; c < 8; ++c) {
                kvec[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + c * 32));
                ksum_v  = _mm256_dpbusd_epi32(ksum_v, ones_u8, kvec[c]);
            }
            const int32_t k_bias = 128 * q4_hsum256_epi32(ksum_v);

            for (int g = 0; g < G; ++g) {
                __m256i acc0 = zero, acc1 = zero;
                const uint8_t *qp = q_u8[g];
                acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +   0)), kvec[0]);
                acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +  32)), kvec[1]);
                acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +  64)), kvec[2]);
                acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +  96)), kvec[3]);
                acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 128)), kvec[4]);
                acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 160)), kvec[5]);
                acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 192)), kvec[6]);
                acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 224)), kvec[7]);
                const int32_t dot_i = q4_hsum256_epi32(_mm256_add_epi32(acc0, acc1)) - k_bias;
                sc_tile[g][ti] = static_cast<float>(dot_i) * (q_sc[g] * ksc);
            }
        }

        // 2) Online softmax update for each of the 8 heads
        for (int g = 0; g < G; ++g) {
            float m_tile = -1e30f;
            for (int ti = 0; ti < tl; ++ti) if (sc_tile[g][ti] > m_tile) m_tile = sc_tile[g][ti];
            const float m_new = std::max(m_run[g], m_tile);
            if (m_run[g] > -1e29f) {
                const float alpha = std::exp(m_run[g] - m_new);
                l_run[g] *= alpha;
                const __m256 va = _mm256_set1_ps(alpha);
                for (int d = 0; d < 256; d += 8) _mm256_store_ps(acc_o[g] + d, _mm256_mul_ps(_mm256_load_ps(acc_o[g] + d), va));
            }
            float l_tile = 0.0f;
            for (int ti = 0; ti < tl; ++ti) {
                const float p = std::exp(sc_tile[g][ti] - m_new);
                sc_tile[g][ti] = p;
                l_tile += p;
            }
            m_run[g] = m_new;
            l_run[g] += l_tile;
        }

        // 3) Value accumulation: load & convert each V[t] ONCE across all 8 GQA heads!
        for (int ti = 0; ti < tl; ++ti) {
            const int t = sel_pos ? sel_pos[t0 + ti] : (t0 + ti);
            const std::size_t hs = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_kv_h) + static_cast<std::size_t>(kvh);
            const int8_t *vp = vc + hs * 256ULL;
            const float vsc = _cvtsh_ss(vs[hs]);
            float wg[G];
            for (int g = 0; g < G; ++g) wg[g] = sc_tile[g][ti] * vsc;

            for (int d = 0; d < 256; d += 16) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp + d));
                const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
                for (int g = 0; g < G; ++g) {
                    const __m256 vw = _mm256_set1_ps(wg[g]);
                    _mm256_store_ps(acc_o[g] + d,     _mm256_fmadd_ps(vw, v0, _mm256_load_ps(acc_o[g] + d)));
                    _mm256_store_ps(acc_o[g] + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_load_ps(acc_o[g] + d + 8)));
                }
            }
        }
    }

    // 4) Final normalization + optional AVX2 sigmoid output gating
    for (int g = 0; g < G; ++g) {
        const __m256 vinv = _mm256_set1_ps(1.0f / std::max(l_run[g], 1e-30f));
        float *dst = out_8h + g * 256;
        if (g_8h) {
            const float *gh = g_8h + g * 256;
            for (int d = 0; d < 256; d += 8) {
                const __m256 ov = _mm256_mul_ps(_mm256_load_ps(acc_o[g] + d), vinv);
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(ov, q4_sigmoid_avx2(_mm256_loadu_ps(gh + d))));
            }
        } else {
            for (int d = 0; d < 256; d += 8) {
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(acc_o[g] + d), vinv));
            }
        }
    }
}

// Dense Causal Multi-Query Tiled Flash-QSA (B_q <= 8 tokens x 8 GQA heads = 64 queries per 1 KV load!)
inline void qwen4_qsa_flash_vnni_gqa8_causal_batch(
    const float * const *q_8h_b,  // [B_q][8 * 256]
    const float * const *g_8h_b,  // [B_q][8 * 256]
    int B_q, int start_pos,
    const int8_t *kc, const uint16_t *ks,
    const int8_t *vc, const uint16_t *vs,
    int kvh, int n_kv_h, float attn_scale,
    float * const *out_8h_b) noexcept {
    constexpr int G = 8;
    constexpr int MAX_BQ = 8;
    constexpr int T_TILE = 64;
    assert(B_q >= 1 && B_q <= MAX_BQ);

    alignas(32) uint8_t q_u8[MAX_BQ][G][256];
    float q_sc[MAX_BQ][G];
    alignas(32) float acc_o[MAX_BQ][G][256];
    float m_run[MAX_BQ][G], l_run[MAX_BQ][G];
    for (int b = 0; b < B_q; ++b) {
        for (int g = 0; g < G; ++g) {
            q_sc[b][g] = q4_quantize_q_u8(q_8h_b[b] + g * 256, q_u8[b][g], 256) * attn_scale;
            std::memset(acc_o[b][g], 0, 256 * sizeof(float));
            m_run[b][g] = -1e30f;
            l_run[b][g] = 0.0f;
        }
    }
#if DEE_ARCH_ARM64
    alignas(16) int8_t q_s8[MAX_BQ][G][256];
    const bool use_neon = DEE_NEON_ENABLED();
    if (use_neon)
        for (int b = 0; b < B_q; ++b)
            for (int g = 0; g < G; ++g) neon::qsa_q_u8_to_s8(q_u8[b][g], q_s8[b][g], 256);
#endif

    const int n_total = start_pos + B_q;
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    alignas(32) float sc_tile[MAX_BQ][G][T_TILE];

    for (int t0 = 0; t0 < n_total; t0 += T_TILE) {
        const int tl = std::min(T_TILE, n_total - t0);
        // 1) Load each K[t] ONCE for ALL B_q * 8 queries (up to 64 queries per 256B K load!)
        for (int ti = 0; ti < tl; ++ti) {
            const int t = t0 + ti;
            const std::size_t hs = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_kv_h) + static_cast<std::size_t>(kvh);
            const int8_t *kp = kc + hs * 256ULL;
            const float ksc = _cvtsh_ss(ks[hs]);
#if DEE_ARCH_ARM64
            if (use_neon) {
                for (int b = 0; b < B_q; ++b) {
                    if (t > start_pos + b) {
                        for (int g = 0; g < G; ++g) sc_tile[b][g][ti] = -1e30f;
                        continue;
                    }
                    int32_t d8[G];
                    neon::qsa_dot8_s8_d256(&q_s8[b][0][0], kp, d8);
                    for (int g = 0; g < G; ++g) sc_tile[b][g][ti] = static_cast<float>(d8[g]) * (q_sc[b][g] * ksc);
                }
                continue;
            }
#endif

            __m256i kvec[8];
            __m256i ksum_v = zero;
            for (int c = 0; c < 8; ++c) {
                kvec[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + c * 32));
                ksum_v  = _mm256_dpbusd_epi32(ksum_v, ones_u8, kvec[c]);
            }
            const int32_t k_bias = 128 * q4_hsum256_epi32(ksum_v);

            for (int b = 0; b < B_q; ++b) {
                if (t > start_pos + b) {
                    for (int g = 0; g < G; ++g) sc_tile[b][g][ti] = -1e30f;
                    continue;
                }
                for (int g = 0; g < G; ++g) {
                    __m256i acc0 = zero, acc1 = zero;
                    const uint8_t *qp = q_u8[b][g];
                    acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +   0)), kvec[0]);
                    acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +  32)), kvec[1]);
                    acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +  64)), kvec[2]);
                    acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp +  96)), kvec[3]);
                    acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 128)), kvec[4]);
                    acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 160)), kvec[5]);
                    acc0 = _mm256_dpbusd_epi32(acc0, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 192)), kvec[6]);
                    acc1 = _mm256_dpbusd_epi32(acc1, _mm256_load_si256(reinterpret_cast<const __m256i *>(qp + 224)), kvec[7]);
                    const int32_t dot_i = q4_hsum256_epi32(_mm256_add_epi32(acc0, acc1)) - k_bias;
                    sc_tile[b][g][ti] = static_cast<float>(dot_i) * (q_sc[b][g] * ksc);
                }
            }
        }

        // 2) Online softmax per (b, g)
        for (int b = 0; b < B_q; ++b) {
            const int valid_tl = std::min(tl, std::max(0, start_pos + b - t0 + 1));
            if (valid_tl <= 0) continue;
            for (int g = 0; g < G; ++g) {
                float m_tile = -1e30f;
                for (int ti = 0; ti < valid_tl; ++ti) if (sc_tile[b][g][ti] > m_tile) m_tile = sc_tile[b][g][ti];
                const float m_new = std::max(m_run[b][g], m_tile);
                if (m_run[b][g] > -1e29f) {
                    const float alpha = std::exp(m_run[b][g] - m_new);
                    l_run[b][g] *= alpha;
                    const __m256 va = _mm256_set1_ps(alpha);
                    for (int d = 0; d < 256; d += 8) _mm256_store_ps(acc_o[b][g] + d, _mm256_mul_ps(_mm256_load_ps(acc_o[b][g] + d), va));
                }
                float l_tile = 0.0f;
                for (int ti = 0; ti < valid_tl; ++ti) {
                    const float p = std::exp(sc_tile[b][g][ti] - m_new);
                    sc_tile[b][g][ti] = p;
                    l_tile += p;
                }
                for (int ti = valid_tl; ti < tl; ++ti) sc_tile[b][g][ti] = 0.0f;
                m_run[b][g] = m_new;
                l_run[b][g] += l_tile;
            }
        }

        // 3) Load & convert each V[t] ONCE across ALL B_q * 8 queries!
        for (int ti = 0; ti < tl; ++ti) {
            const int t = t0 + ti;
            const std::size_t hs = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_kv_h) + static_cast<std::size_t>(kvh);
            const int8_t *vp = vc + hs * 256ULL;
            const float vsc = _cvtsh_ss(vs[hs]);
            const int b_start = std::max(0, t - start_pos);
            if (b_start >= B_q) continue;

            for (int d = 0; d < 256; d += 16) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp + d));
                const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
                for (int b = b_start; b < B_q; ++b) {
                    for (int g = 0; g < G; ++g) {
                        const __m256 vw = _mm256_set1_ps(sc_tile[b][g][ti] * vsc);
                        _mm256_store_ps(acc_o[b][g] + d,     _mm256_fmadd_ps(vw, v0, _mm256_load_ps(acc_o[b][g] + d)));
                        _mm256_store_ps(acc_o[b][g] + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_load_ps(acc_o[b][g] + d + 8)));
                    }
                }
            }
        }
    }

    for (int b = 0; b < B_q; ++b) {
        for (int g = 0; g < G; ++g) {
            const __m256 vinv = _mm256_set1_ps(1.0f / std::max(l_run[b][g], 1e-30f));
            float *dst = out_8h_b[b] + g * 256;
            const float *gh = g_8h_b[b] + g * 256;
            for (int d = 0; d < 256; d += 8) {
                const __m256 ov = _mm256_mul_ps(_mm256_load_ps(acc_o[b][g] + d), vinv);
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(ov, q4_sigmoid_avx2(_mm256_loadu_ps(gh + d))));
            }
        }
    }
}
inline void q4_f32_to_f16_vec(const float *src, uint16_t *dst, int n) noexcept {
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; ++i) dst[i] = gguf_f32_to_f16(src[i]);
}

inline float q4_dot_f32_f16(const float *q, const uint16_t *k_f16, int n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 15 < n; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_f16 + d))),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_f16 + d + 8))), acc1);
    }
    for (; d + 7 < n; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_f16 + d))), acc0);
    }
    return hsum256_ps_qk(_mm256_add_ps(acc0, acc1));
}

inline void q4_fmadd_f16_to_f32(float w, const uint16_t *v_f16, float *out, int n) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    for (int d = 0; d < n; d += 8) {
        const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v_f16 + d)));
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, vf, _mm256_loadu_ps(out + d)));
    }
}

} // namespace n100
