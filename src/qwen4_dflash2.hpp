#pragma once
// Wave 10: DFlash2 Parallel Block-Diffusion Speculative Drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
// Zero-dependency C++20 / AVX2 + AVX-VNNI implementation matching SGLang commit c19e9c7d19a873498c4fee1d789596c1a2b6e6f0.
//
// Memory & Bandwidth Design for Intel N100 (16 GB 1xDDR4 ~19 GB/s):
//   - Zero-copy mmap of `.n100df2` (magic "0DF2", 4K-aligned):
//       * 0.41 MiB FP32 norms & grouped conv base_kernels
//       * 143.72 MiB Q4_0 AVX-VNNI projection matrices (madvise WILLNEED)
//       * 128.83 MiB Q8_0 CandidateSelector codebooks (lazy mmap — only 1 + 16 rows touched per slot!)
//       * ~10.0 MiB FP16 sliding-window 2,048-token KV cache across 5 GQA layers
//   - Single B=8 parallel draft pass reads 132.2 MiB of layer weights ONCE for all 8 positions (~10-14 ms)!

#include "kernel_gguf_qk.hpp"
#include "qwen4_kernels.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include "platform/simd.hpp"
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace n100 {

struct __attribute__((packed)) DFlash2FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t block_size;
    uint32_t mask_token_id;
    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t vocab_size;
    uint32_t num_target_layers;
    uint32_t target_layer_ids[8];
    float    rms_norm_eps;
    float    rope_theta;
    float    output_multiplier;
    uint32_t n_tensors;
    uint64_t off_toc;
    uint64_t off_fp32;
    uint64_t off_q4_0;
    uint64_t off_codebooks_q8_0;
    uint64_t total_file_bytes;
};

struct __attribute__((packed)) DFlash2TocEntry {
    char     name[64];
    uint32_t dtype; // 0 = F32, 1 = Q4_0, 2 = Q8_0
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
    uint64_t reserved;
};

class Qwen4DFlash2Engine {
public:
    static constexpr uint32_t MAGIC   = 0x32464430U; // "0DF2"
    static constexpr uint32_t VERSION = 1U;
    static constexpr int MAX_LAYERS   = 8;
    static constexpr int MAX_BLOCK    = 8;
    static constexpr int MAX_TAPS     = 4;

    DFlash2FileHeader hdr{};
    bool loaded = false;

    int H = 2048, I = 6144, L = 5, NH = 16, NKV = 2, HD = 128;
    int SW = 2048, BS = 8, TAPS = 2, GSIZE = 16, NGROUPS = 128;
    int SRANK = 256, STOPK = 16, V = 248320, NTGT = 5;
    int32_t mask_token_id = 248077;
    int target_layers[8]{};

    struct LayerWeights {
        const float   *input_ln = nullptr;
        const float   *post_attn_ln = nullptr;
        const float   *q_norm = nullptr;
        const float   *k_norm = nullptr;
        const float   *attn_conv_base = nullptr; // [2, TAPS, H]
        const float   *mlp_conv_base  = nullptr; // [2, TAPS, H]
        const uint8_t *attn_conv_proj = nullptr; // Q4_0 [2*TAPS*NGROUPS, H]
        const uint8_t *mlp_conv_proj  = nullptr; // Q4_0 [2*TAPS*NGROUPS, H]
        const uint8_t *q_proj = nullptr;         // Q4_0 [H, H]
        const uint8_t *k_proj = nullptr;         // Q4_0 [NKV*HD, H]
        const uint8_t *v_proj = nullptr;         // Q4_0 [NKV*HD, H]
        const uint8_t *o_proj = nullptr;         // Q4_0 [H, H]
        const uint8_t *gate_proj = nullptr;      // Q4_0 [I, H]
        const uint8_t *up_proj   = nullptr;      // Q4_0 [I, H]
        const uint8_t *down_proj = nullptr;      // Q4_0 [H, I]
    };

    const uint8_t *fc_w = nullptr;            // Q4_0 [H, NTGT*H]
    const float   *hidden_norm_w = nullptr;   // F32  [H]
    const float   *final_norm_w  = nullptr;   // F32  [H]
    const uint8_t *sel_hproj_w   = nullptr;   // Q4_0 [SRANK, H]
    const uint8_t *sel_pred_cb   = nullptr;   // Q8_0 [V, SRANK] (mmap)
    const uint8_t *sel_succ_cb   = nullptr;   // Q8_0 [V, SRANK] (mmap)
    LayerWeights layers[MAX_LAYERS];

    // Sliding-window 2,048-token FP16 KV ring cache per layer: [L][SW * NKV * HD]
    std::vector<std::vector<uint16_t>> k_ring;
    std::vector<std::vector<uint16_t>> v_ring;
    int kv_len = 0; // Total committed context positions [0 .. kv_len - 1]

    // Precomputed full-HD NeoX RoPE inv_freq [HD/2]
    std::vector<float> rope_inv_freq;

    ~Qwen4DFlash2Engine() { close_engine(); }

    void close_engine() {
        if (map_ptr_ && map_ptr_ != MAP_FAILED) {
            ::munmap(map_ptr_, map_size_);
            map_ptr_ = nullptr;
            map_size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        loaded = false;
    }

    bool open_and_map(const std::string &path) {
        close_engine();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(DFlash2FileHeader))) {
            close_engine();
            return false;
        }
        map_size_ = static_cast<std::size_t>(st.st_size);
        map_ptr_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ptr_ == MAP_FAILED) {
            map_ptr_ = nullptr;
            close_engine();
            return false;
        }

        const auto *base = static_cast<const uint8_t *>(map_ptr_);
        std::memcpy(&hdr, base, sizeof(DFlash2FileHeader));
        if (hdr.magic != MAGIC || hdr.version != VERSION || hdr.total_file_bytes != map_size_) {
            close_engine();
            return false;
        }

        H = static_cast<int>(hdr.hidden_size);
        I = static_cast<int>(hdr.intermediate_size);
        L = static_cast<int>(hdr.num_layers);
        NH = static_cast<int>(hdr.num_heads);
        NKV = static_cast<int>(hdr.num_kv_heads);
        HD = static_cast<int>(hdr.head_dim);
        SW = static_cast<int>(hdr.sliding_window);
        BS = static_cast<int>(hdr.block_size);
        TAPS = static_cast<int>(hdr.conv_kernel_size);
        GSIZE = static_cast<int>(hdr.conv_group_size);
        NGROUPS = H / GSIZE;
        SRANK = static_cast<int>(hdr.selector_rank);
        STOPK = static_cast<int>(hdr.selector_top_k);
        V = static_cast<int>(hdr.vocab_size);
        NTGT = static_cast<int>(hdr.num_target_layers);
        mask_token_id = static_cast<int32_t>(hdr.mask_token_id);
        for (int i = 0; i < 8; ++i) target_layers[i] = static_cast<int>(hdr.target_layer_ids[i]);
        assert(L <= MAX_LAYERS && BS <= MAX_BLOCK && TAPS <= MAX_TAPS && (H % 32 == 0) && (I % 32 == 0));

        // Hint OS to prefetch only the active FP32 + Q4_0 section (~144 MiB), keep Q8_0 codebooks lazy-paged!
        ::madvise(const_cast<uint8_t *>(base + hdr.off_fp32), hdr.off_codebooks_q8_0 - hdr.off_fp32, MADV_WILLNEED);

        // Parse TOC
        std::unordered_map<std::string, DFlash2TocEntry> toc;
        toc.reserve(hdr.n_tensors * 2);
        for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
            DFlash2TocEntry ent{};
            std::memcpy(&ent, base + hdr.off_toc + static_cast<std::size_t>(i) * sizeof(DFlash2TocEntry), sizeof(ent));
            ent.name[63] = '\0';
            toc.emplace(std::string(ent.name), ent);
        }

        auto get_f32 = [&](const std::string &n) -> const float * {
            const auto it = toc.find(n);
            if (it == toc.end() || it->second.dtype != 0) throw std::runtime_error("Missing F32 tensor: " + n);
            return reinterpret_cast<const float *>(base + it->second.offset);
        };
        auto get_q4 = [&](const std::string &n) -> const uint8_t * {
            const auto it = toc.find(n);
            if (it == toc.end() || it->second.dtype != 1) throw std::runtime_error("Missing Q4_0 tensor: " + n);
            return base + it->second.offset;
        };
        auto get_q8 = [&](const std::string &n) -> const uint8_t * {
            const auto it = toc.find(n);
            if (it == toc.end() || it->second.dtype != 2) throw std::runtime_error("Missing Q8_0 tensor: " + n);
            return base + it->second.offset;
        };

        fc_w          = get_q4("fc.weight");
        hidden_norm_w = get_f32("hidden_norm.weight");
        final_norm_w  = get_f32("norm.weight");
        sel_hproj_w   = get_q4("candidate_selector.hidden_projection.weight");
        sel_pred_cb   = get_q8("candidate_selector.predecessor_codebook");
        sel_succ_cb   = get_q8("candidate_selector.successor_codebook");

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l);
            auto &W = layers[l];
            W.input_ln       = get_f32(p + ".input_layernorm.weight");
            W.post_attn_ln   = get_f32(p + ".post_attention_layernorm.weight");
            W.q_norm         = get_f32(p + ".self_attn.q_norm.weight");
            W.k_norm         = get_f32(p + ".self_attn.k_norm.weight");
            W.attn_conv_base = get_f32(p + ".attention_conv.base_kernel");
            W.mlp_conv_base  = get_f32(p + ".mlp_conv.base_kernel");
            W.attn_conv_proj = get_q4(p + ".attention_conv.kernel_projection.weight");
            W.mlp_conv_proj  = get_q4(p + ".mlp_conv.kernel_projection.weight");
            W.q_proj         = get_q4(p + ".self_attn.q_proj.weight");
            W.k_proj         = get_q4(p + ".self_attn.k_proj.weight");
            W.v_proj         = get_q4(p + ".self_attn.v_proj.weight");
            W.o_proj         = get_q4(p + ".self_attn.o_proj.weight");
            W.gate_proj      = get_q4(p + ".mlp.gate_proj.weight");
            W.up_proj        = get_q4(p + ".mlp.up_proj.weight");
            W.down_proj      = get_q4(p + ".mlp.down_proj.weight");
        }

        // Allocate 2,048-slot FP16 sliding-window ring KV cache (~10 MiB total across 5 layers!)
        const std::size_t ring_elems = static_cast<std::size_t>(SW) * static_cast<std::size_t>(NKV * HD);
        k_ring.assign(static_cast<std::size_t>(L), std::vector<uint16_t>(ring_elems, 0));
        v_ring.assign(static_cast<std::size_t>(L), std::vector<uint16_t>(ring_elems, 0));
        kv_len = 0;

        // Precompute RoPE inverse frequencies (full head_dim NeoX style, theta = 1e7)
        rope_inv_freq.resize(static_cast<std::size_t>(HD / 2));
        for (int i = 0; i < HD / 2; ++i) {
            rope_inv_freq[static_cast<std::size_t>(i)] =
                1.0f / std::pow(hdr.rope_theta, static_cast<float>(2 * i) / static_cast<float>(HD));
        }

        loaded = true;
        return true;
    }

    void reset_state() noexcept { kv_len = 0; }

    // ------------------------------------------------------------------------
    // Batched Q4_0 AVX-VNNI GEMM reading each weight row ONCE across B <= 8 tokens!
    // ------------------------------------------------------------------------
    static void gemm_q4_0_batch(
        const uint8_t *W_q4, const float *X_flat, int B, int M, int K,
        float *Y_flat, int num_threads) {
        assert(B >= 1 && B <= MAX_BLOCK && (K % 32 == 0));
        const int nb = K / 32;
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q4_0_BLOCK_BYTES;

        // Quantize all B input rows once into stack/vector BlockQ8_0
        std::vector<BlockQ8_0> xq(static_cast<std::size_t>(B) * static_cast<std::size_t>(nb));
        const BlockQ8_0 *xptrs[MAX_BLOCK];
        for (int b = 0; b < B; ++b) {
            BlockQ8_0 *dst = xq.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(nb);
            quantize_row_q8_0_fast(X_flat + static_cast<std::size_t>(b) * static_cast<std::size_t>(K), dst, K);
            xptrs[b] = dst;
        }

        #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 64)
        for (int m = 0; m < M; ++m) {
            const uint8_t *rp = W_q4 + static_cast<std::size_t>(m) * row_bytes;
            if (m + 1 < M) _mm_prefetch(reinterpret_cast<const char *>(rp + row_bytes), _MM_HINT_T0);
            int b0 = 0;
            while (b0 < B) {
                const int rem = B - b0;
                float out4[4];
                if (rem >= 4) {
                    vec_dot_q4_0_q8_0_vnni_xB<4>(rp, xptrs + b0, K, out4);
                    for (int j = 0; j < 4; ++j) Y_flat[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M) + static_cast<std::size_t>(m)] = out4[j];
                    b0 += 4;
                } else if (rem == 3) {
                    vec_dot_q4_0_q8_0_vnni_xB<3>(rp, xptrs + b0, K, out4);
                    for (int j = 0; j < 3; ++j) Y_flat[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M) + static_cast<std::size_t>(m)] = out4[j];
                    b0 += 3;
                } else if (rem == 2) {
                    vec_dot_q4_0_q8_0_vnni_xB<2>(rp, xptrs + b0, K, out4);
                    for (int j = 0; j < 2; ++j) Y_flat[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M) + static_cast<std::size_t>(m)] = out4[j];
                    b0 += 2;
                } else {
                    Y_flat[static_cast<std::size_t>(b0) * static_cast<std::size_t>(M) + static_cast<std::size_t>(m)] = vec_dot_q4_0_q8_0_vnni(rp, xptrs[b0], K);
                    b0 += 1;
                }
            }
        }
    }

    static void rmsnorm_row(const float *x, const float *w, float *y, int n, float eps) noexcept {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    void apply_neox_rope_inplace(float *vec, int n_heads, int pos) const noexcept {
        const int half = HD / 2;
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(pos) * rope_inv_freq[static_cast<std::size_t>(i)];
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            for (int h = 0; h < n_heads; ++h) {
                float *vh = vec + static_cast<std::size_t>(h) * static_cast<std::size_t>(HD);
                const float x0 = vh[i];
                const float x1 = vh[i + half];
                vh[i]        = x0 * c - x1 * s;
                vh[i + half] = x1 * c + x0 * s;
            }
        }
    }

    // Exact SGLang `_grouped_conv`:
    //   base_side : [TAPS, H]
    //   delta_side: [B, TAPS, NGROUPS] (strided inside full coeff [B, 2, TAPS, NGROUPS])
    //   x_in      : [B, H]
    //   y_out     : [B, H]
    void apply_grouped_conv(
        const float *x_in, const float *coeff_full, int side,
        const float *base_kernel, int B, float *y_out) const noexcept {
        const int side_stride = TAPS * NGROUPS;
        const int row_stride  = 2 * side_stride;
        const float *base_s   = base_kernel + static_cast<std::size_t>(side) * static_cast<std::size_t>(TAPS * H);

        for (int b = 0; b < B; ++b) {
            const float *cb = coeff_full + static_cast<std::size_t>(b) * static_cast<std::size_t>(row_stride)
                              + static_cast<std::size_t>(side) * static_cast<std::size_t>(side_stride);
            const float *xb0 = x_in + static_cast<std::size_t>(b) * static_cast<std::size_t>(H);
            float *yb = y_out + static_cast<std::size_t>(b) * static_cast<std::size_t>(H);

            // tap 0
            for (int g = 0; g < NGROUPS; ++g) {
                const float d0 = cb[g];
                const int d_base = g * GSIZE;
                for (int c = 0; c < GSIZE; ++c) {
                    const int d = d_base + c;
                    yb[d] = (base_s[d] + d0) * xb0[d];
                }
            }
            // taps 1 .. TAPS-1 (causal within block: position b >= tap)
            for (int tap = 1; tap < TAPS; ++tap) {
                if (b < tap) continue;
                const float *xbt = x_in + static_cast<std::size_t>(b - tap) * static_cast<std::size_t>(H);
                const float *cbt = cb + static_cast<std::size_t>(tap) * static_cast<std::size_t>(NGROUPS);
                const float *bt  = base_s + static_cast<std::size_t>(tap) * static_cast<std::size_t>(H);
                for (int g = 0; g < NGROUPS; ++g) {
                    const float dt = cbt[g];
                    const int d_base = g * GSIZE;
                    for (int c = 0; c < GSIZE; ++c) {
                        const int d = d_base + c;
                        yb[d] += (bt[d] + dt) * xbt[d];
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 1: Project newly committed target hidden states [n_toks, NTGT*H]
    //         and materialize K/V into the 5-layer 2,048-token sliding ring KV!
    // ------------------------------------------------------------------------
    void commit_target_hidden(
        const float *target_h_flat, int n_toks, int start_pos, int num_threads) {
        assert(loaded && n_toks >= 1);
        const int in_dim = NTGT * H;
        const int kv_dim = NKV * HD;
        std::vector<float> ctx_raw(static_cast<std::size_t>(MAX_BLOCK) * static_cast<std::size_t>(H));
        std::vector<float> ctx_norm(static_cast<std::size_t>(MAX_BLOCK) * static_cast<std::size_t>(H));
        std::vector<float> k_buf(static_cast<std::size_t>(MAX_BLOCK) * static_cast<std::size_t>(kv_dim));
        std::vector<float> v_buf(static_cast<std::size_t>(MAX_BLOCK) * static_cast<std::size_t>(kv_dim));

        for (int off = 0; off < n_toks; off += MAX_BLOCK) {
            const int ch = std::min(MAX_BLOCK, n_toks - off);
            gemm_q4_0_batch(fc_w, target_h_flat + static_cast<std::size_t>(off) * static_cast<std::size_t>(in_dim),
                            ch, H, in_dim, ctx_raw.data(), num_threads);
            for (int b = 0; b < ch; ++b) {
                rmsnorm_row(ctx_raw.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                            hidden_norm_w,
                            ctx_norm.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                            H, hdr.rms_norm_eps);
            }
            for (int l = 0; l < L; ++l) {
                const auto &W = layers[l];
                gemm_q4_0_batch(W.k_proj, ctx_norm.data(), ch, kv_dim, H, k_buf.data(), num_threads);
                gemm_q4_0_batch(W.v_proj, ctx_norm.data(), ch, kv_dim, H, v_buf.data(), num_threads);
                for (int b = 0; b < ch; ++b) {
                    float *kb = k_buf.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_dim);
                    float *vb = v_buf.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_dim);
                    for (int kh = 0; kh < NKV; ++kh) {
                        rmsnorm_row(kb + kh * HD, W.k_norm, kb + kh * HD, HD, hdr.rms_norm_eps);
                    }
                    const int pos = start_pos + off + b;
                    apply_neox_rope_inplace(kb, NKV, pos);
                    const std::size_t slot = static_cast<std::size_t>(pos % SW) * static_cast<std::size_t>(kv_dim);
                    q4_f32_to_f16_vec(kb, k_ring[static_cast<std::size_t>(l)].data() + slot, kv_dim);
                    q4_f32_to_f16_vec(vb, v_ring[static_cast<std::size_t>(l)].data() + slot, kv_dim);
                }
            }
        }
        kv_len = std::max(kv_len, start_pos + n_toks);
    }

    // ------------------------------------------------------------------------
    // Step 2: Parallel B-token DFlash2 forward pass (B = 8: 1 anchor + 7 masks)
    //         Writes normalized output hidden states [B, H] into out_hidden_flat.
    // ------------------------------------------------------------------------
    void forward_block(
        const float *block_embeds, int B, int anchor_pos,
        float *out_hidden_flat, int num_threads) {
        assert(loaded && B >= 1 && B <= MAX_BLOCK);
        const int kv_dim = NKV * HD;
        const int conv_dim = 2 * TAPS * NGROUPS;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const int gqa_group = NH / NKV; // 8

        std::vector<float> res(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> h(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> x(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> x_conv(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> coeff(static_cast<std::size_t>(B) * static_cast<std::size_t>(conv_dim));
        std::vector<float> q_buf(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> k_blk(static_cast<std::size_t>(B) * static_cast<std::size_t>(kv_dim));
        std::vector<float> v_blk(static_cast<std::size_t>(B) * static_cast<std::size_t>(kv_dim));
        std::vector<float> attn_out(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> o_out(static_cast<std::size_t>(B) * static_cast<std::size_t>(H));
        std::vector<float> gate_buf(static_cast<std::size_t>(B) * static_cast<std::size_t>(I));
        std::vector<float> up_buf(static_cast<std::size_t>(B) * static_cast<std::size_t>(I));

        std::memcpy(h.data(), block_embeds, static_cast<std::size_t>(B) * static_cast<std::size_t>(H) * sizeof(float));

        const int ctx_end   = std::min(kv_len, anchor_pos);
        const int ctx_start = std::max(0, ctx_end - SW);
        const int n_ctx     = ctx_end - ctx_start;

        for (int l = 0; l < L; ++l) {
            const auto &W = layers[l];

            // Pre-attention residual + RMSNorm
            if (l == 0) {
                std::memcpy(res.data(), h.data(), res.size() * sizeof(float));
            } else {
                for (std::size_t i = 0; i < res.size(); ++i) res[i] += h[i];
            }
            for (int b = 0; b < B; ++b) {
                rmsnorm_row(res.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                            W.input_ln,
                            x.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                            H, hdr.rms_norm_eps);
            }

            // Attention Grouped Conv prepare
            gemm_q4_0_batch(W.attn_conv_proj, x.data(), B, conv_dim, H, coeff.data(), num_threads);
            apply_grouped_conv(x.data(), coeff.data(), 0, W.attn_conv_base, B, x_conv.data());

            // Q, K, V projections + QK RMSNorm + NeoX RoPE
            gemm_q4_0_batch(W.q_proj, x_conv.data(), B, H,      H, q_buf.data(), num_threads);
            gemm_q4_0_batch(W.k_proj, x_conv.data(), B, kv_dim, H, k_blk.data(), num_threads);
            gemm_q4_0_batch(W.v_proj, x_conv.data(), B, kv_dim, H, v_blk.data(), num_threads);
            for (int b = 0; b < B; ++b) {
                float *qb = q_buf.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H);
                float *kb = k_blk.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_dim);
                for (int qh = 0; qh < NH;  ++qh) rmsnorm_row(qb + qh * HD, W.q_norm, qb + qh * HD, HD, hdr.rms_norm_eps);
                for (int kh = 0; kh < NKV; ++kh) rmsnorm_row(kb + kh * HD, W.k_norm, kb + kh * HD, HD, hdr.rms_norm_eps);
                apply_neox_rope_inplace(qb, NH,  anchor_pos + b);
                apply_neox_rope_inplace(kb, NKV, anchor_pos + b);
            }

            // Causal Sliding-Window GQA Attention over [ctx_start..ctx_end-1] U [0..b]
            const uint16_t *kr = k_ring[static_cast<std::size_t>(l)].data();
            const uint16_t *vr = v_ring[static_cast<std::size_t>(l)].data();
            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
            for (int qh = 0; qh < NH; ++qh) {
                const int kh = qh / gqa_group;
                std::vector<float> scores(static_cast<std::size_t>(n_ctx + B));
                for (int b = 0; b < B; ++b) {
                    const float *q = q_buf.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + qh * HD;
                    const int n_tot = n_ctx + b + 1;
                    float m_max = -1e30f;
                    for (int t = 0; t < n_ctx; ++t) {
                        const int slot = (ctx_start + t) % SW;
                        const uint16_t *kp = kr + (static_cast<std::size_t>(slot) * static_cast<std::size_t>(NKV) + static_cast<std::size_t>(kh)) * static_cast<std::size_t>(HD);
                        const float s = q4_dot_f32_f16(q, kp, HD) * attn_scale;
                        scores[static_cast<std::size_t>(t)] = s;
                        if (s > m_max) m_max = s;
                    }
                    for (int j = 0; j <= b; ++j) {
                        const float *kp = k_blk.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(kv_dim) + kh * HD;
                        float s = 0.0f;
                        for (int d = 0; d < HD; ++d) s += q[d] * kp[d];
                        s *= attn_scale;
                        scores[static_cast<std::size_t>(n_ctx + j)] = s;
                        if (s > m_max) m_max = s;
                    }
                    float se = 0.0f;
                    for (int i = 0; i < n_tot; ++i) {
                        const float e = std::exp(scores[static_cast<std::size_t>(i)] - m_max);
                        scores[static_cast<std::size_t>(i)] = e;
                        se += e;
                    }
                    const float inv_se = 1.0f / std::max(se, 1e-30f);
                    float *out_h = attn_out.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H) + qh * HD;
                    std::memset(out_h, 0, static_cast<std::size_t>(HD) * sizeof(float));
                    for (int t = 0; t < n_ctx; ++t) {
                        const float w = scores[static_cast<std::size_t>(t)] * inv_se;
                        const int slot = (ctx_start + t) % SW;
                        const uint16_t *vp = vr + (static_cast<std::size_t>(slot) * static_cast<std::size_t>(NKV) + static_cast<std::size_t>(kh)) * static_cast<std::size_t>(HD);
                        q4_fmadd_f16_to_f32(w, vp, out_h, HD);
                    }
                    for (int j = 0; j <= b; ++j) {
                        const float w = scores[static_cast<std::size_t>(n_ctx + j)] * inv_se;
                        const float *vp = v_blk.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(kv_dim) + kh * HD;
                        for (int d = 0; d < HD; ++d) out_h[d] += w * vp[d];
                    }
                }
            }

            // O proj + Attention Grouped Conv finish + Post-Attention residual & RMSNorm
            gemm_q4_0_batch(W.o_proj, attn_out.data(), B, H, H, o_out.data(), num_threads);
            apply_grouped_conv(o_out.data(), coeff.data(), 1, W.attn_conv_base, B, x_conv.data());
            for (std::size_t i = 0; i < res.size(); ++i) res[i] += x_conv[i];
            for (int b = 0; b < B; ++b) {
                rmsnorm_row(res.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                            W.post_attn_ln,
                            x.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                            H, hdr.rms_norm_eps);
            }

            // MLP Grouped Conv prepare -> SwiGLU MLP -> Grouped Conv finish
            gemm_q4_0_batch(W.mlp_conv_proj, x.data(), B, conv_dim, H, coeff.data(), num_threads);
            apply_grouped_conv(x.data(), coeff.data(), 0, W.mlp_conv_base, B, x_conv.data());
            gemm_q4_0_batch(W.gate_proj, x_conv.data(), B, I, H, gate_buf.data(), num_threads);
            gemm_q4_0_batch(W.up_proj,   x_conv.data(), B, I, H, up_buf.data(),   num_threads);
            const std::size_t n_inter = static_cast<std::size_t>(B) * static_cast<std::size_t>(I);
            for (std::size_t i = 0; i < n_inter; ++i) {
                gate_buf[i] = q4_silu(gate_buf[i]) * up_buf[i];
            }
            gemm_q4_0_batch(W.down_proj, gate_buf.data(), B, H, I, o_out.data(), num_threads);
            apply_grouped_conv(o_out.data(), coeff.data(), 1, W.mlp_conv_base, B, h.data());
        }

        // Final residual add + RMSNorm
        for (std::size_t i = 0; i < res.size(); ++i) res[i] += h[i];
        for (int b = 0; b < B; ++b) {
            rmsnorm_row(res.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                        final_norm_w,
                        out_hidden_flat + static_cast<std::size_t>(b) * static_cast<std::size_t>(H),
                        H, hdr.rms_norm_eps);
        }
    }

    // ------------------------------------------------------------------------
    // Step 3: CandidateSelector sequential path walk over top_k = 16 candidates
    //   proposal_hidden: [n_slots, H] (slots 1..7 from forward_block)
    //   cand_ids       : [n_slots, STOPK]
    //   unary_logits   : [n_slots, STOPK]
    //   out_toks       : [n_slots]
    // ------------------------------------------------------------------------
    void select_candidates(
        const float *proposal_hidden, const int32_t *cand_ids, const float *unary_logits,
        int n_slots, int32_t anchor_tok, int32_t *out_toks,
        float temp = 0.0f, std::mt19937 *rng = nullptr) const {
        assert(loaded && n_slots >= 1 && n_slots < MAX_BLOCK);
        const std::size_t cb_rb = ggml_row_bytes(8, SRANK);

        // Project all n_slots hidden states -> [n_slots, SRANK] in one Q4_0 batch
        std::vector<float> hp(static_cast<std::size_t>(n_slots) * static_cast<std::size_t>(SRANK));
        gemm_q4_0_batch(sel_hproj_w, proposal_hidden, n_slots, SRANK, H, hp.data(), 1);

        std::vector<float> pred_row(static_cast<std::size_t>(SRANK));
        std::vector<float> u_vec(static_cast<std::size_t>(SRANK));
        std::vector<BlockQ8_0> u_q8(static_cast<std::size_t>(SRANK / 32));
        std::vector<float> scores(static_cast<std::size_t>(STOPK));

        int32_t pred = anchor_tok;
        for (int e = 0; e < n_slots; ++e) {
            const int32_t p_clamped = std::clamp(pred, 0, V - 1);
            dequant_row_ggml(sel_pred_cb + static_cast<std::size_t>(p_clamped) * cb_rb, 8, pred_row.data(), SRANK);
            const float *he = hp.data() + static_cast<std::size_t>(e) * static_cast<std::size_t>(SRANK);
            for (int r = 0; r < SRANK; ++r) u_vec[static_cast<std::size_t>(r)] = pred_row[static_cast<std::size_t>(r)] * he[r];
            quantize_row_q8_0_fast(u_vec.data(), u_q8.data(), SRANK);

            const int32_t *cids = cand_ids + static_cast<std::size_t>(e) * static_cast<std::size_t>(STOPK);
            const float   *ulog = unary_logits + static_cast<std::size_t>(e) * static_cast<std::size_t>(STOPK);
            int best_c = 0;
            float best_s = -1e30f;
            for (int c = 0; c < STOPK; ++c) {
                const int32_t cid = std::clamp(cids[c], 0, V - 1);
                const float trans = vec_dot_q8_0_q8_0_vnni(
                    sel_succ_cb + static_cast<std::size_t>(cid) * cb_rb, u_q8.data(), SRANK);
                const float s = ulog[c] * hdr.output_multiplier + trans;
                scores[static_cast<std::size_t>(c)] = s;
                if (s > best_s) { best_s = s; best_c = c; }
            }

            int chosen_c = best_c;
            if (temp > 1e-4f && rng != nullptr) {
                float se = 0.0f;
                for (int c = 0; c < STOPK; ++c) {
                    scores[static_cast<std::size_t>(c)] = std::exp((scores[static_cast<std::size_t>(c)] - best_s) / temp);
                    se += scores[static_cast<std::size_t>(c)];
                }
                std::uniform_real_distribution<float> ud(0.0f, se);
                float r = ud(*rng);
                chosen_c = STOPK - 1;
                for (int c = 0; c < STOPK; ++c) {
                    r -= scores[static_cast<std::size_t>(c)];
                    if (r <= 0.0f) { chosen_c = c; break; }
                }
            }
            pred = cids[chosen_c];
            out_toks[e] = pred;
        }
    }

private:
    int fd_ = -1;
    void *map_ptr_ = nullptr;
    std::size_t map_size_ = 0;
};

} // namespace n100
