#pragma once

#include "kernel_a2_4l_tile256.hpp"
#include "kernel_nvme_delta_mesh.hpp"
#include "qwen25_gguf_tokenizer.hpp"
#include "qwen35_geometry_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace n100 {

enum class Qwen35ColdFormat : uint32_t {
    A2_8L      = 0, // 3.0625 bpw (1,204,224 B = 294 x 4K exact, universal hot/cold!)
    D3A_125    = 1, // 1.25 bpw D3-A Super-Shard (504 KiB 4K-aligned)
    D3A_130    = 2, // 1.30 bpw D3-A Super-Shard (528 KiB 4K-aligned)
    HYBRID_25B = 3  // 2.396 bpw (A2-4L gate/up + A2-8L down = 942,080 B = 920 KiB = 230 x 4K exact!)
};

// Exact byte sizes for A2-4L & A2-8L K_tile=256 Qwen3.5-35B-A3B matrices:
constexpr std::size_t q35_a2_4l_bytes(int M, int K) noexcept {
    return static_cast<std::size_t>(M / 16) * static_cast<std::size_t>(K / 256) * A24LTile256Matrix::TILE_BYTES;
}
constexpr std::size_t q35_a2_8l_bytes(int M, int K) noexcept {
    return static_cast<std::size_t>(M / 16) * static_cast<std::size_t>(K / 256) * A28LTile256Matrix::TILE_BYTES;
}

// Single routed expert in A2-8L: gate [512x2048] + up [512x2048] + down [2048x512]
//   = 3 * (401,408 B) = 1,204,224 B = exact 294 * 4096 B (naturally 4K O_DIRECT aligned!)
constexpr std::size_t Q35_EXPERT_A2_8L_GATE_BYTES = q35_a2_8l_bytes(512, 2048);  // 401,408 B
constexpr std::size_t Q35_EXPERT_A2_8L_UP_BYTES   = q35_a2_8l_bytes(512, 2048);  // 401,408 B
constexpr std::size_t Q35_EXPERT_A2_8L_DOWN_BYTES = q35_a2_8l_bytes(2048, 512);  // 401,408 B
constexpr std::size_t Q35_EXPERT_A2_8L_TOTAL      = Q35_EXPERT_A2_8L_GATE_BYTES + Q35_EXPERT_A2_8L_UP_BYTES + Q35_EXPERT_A2_8L_DOWN_BYTES; // 1,204,224 B

// Single routed expert in HYBRID_25B: A2-4L gate [270,336 B] + A2-4L up [270,336 B] + A2-8L down [401,408 B]
//   = 942,080 B = exact 920.0 KiB = exact 230 * 4096 B (-21.8% smaller, zero O_DIRECT padding!)
constexpr std::size_t Q35_EXPERT_H25_GATE_BYTES = q35_a2_4l_bytes(512, 2048);    // 270,336 B
constexpr std::size_t Q35_EXPERT_H25_UP_BYTES   = q35_a2_4l_bytes(512, 2048);    // 270,336 B
constexpr std::size_t Q35_EXPERT_H25_DOWN_BYTES = q35_a2_8l_bytes(2048, 512);    // 401,408 B
constexpr std::size_t Q35_EXPERT_H25_TOTAL      = Q35_EXPERT_H25_GATE_BYTES + Q35_EXPERT_H25_UP_BYTES + Q35_EXPERT_H25_DOWN_BYTES; // 942,080 B

constexpr std::size_t q35_align_4k(std::size_t n) noexcept { return (n + 4095ULL) & ~4095ULL; }

struct Qwen35CacheHeader {
    char     magic[8];          // "N100Q35C"
    uint32_t version;           // 1
    uint32_t cold_fmt;          // Qwen35ColdFormat
    uint32_t n_layers;          // 40
    uint32_t n_experts;         // 256
    uint32_t build_hot_count;   // number of A2-8L hot experts per layer when cold_fmt != A2_8L (256 when A2_8L)
    uint32_t reserved0;

    uint64_t hot_expert_bytes;  // 1,204,224 (4K aligned)
    uint64_t cold_expert_bytes; // 1,204,224 (A2-8L) or 512,000 / 532,480 (D3-A 4K aligned)
    uint64_t smooth_table_off;  // 4K aligned
    uint64_t hot_order_off;     // 4K aligned: uint16_t hot_order[40][256] (rank -> expert_id)
    uint64_t dense_off;         // 4K aligned: 40 layers of dense A2-8L weights
    uint64_t experts_off;       // 4K aligned: 40 layers x (hot A2-8L records + cold records)
    uint64_t layer_expert_stride; // exact byte stride per layer in experts section (4K aligned)
    uint64_t total_file_bytes;

    // Dense offsets within each layer's dense block (exact deterministic sizes)
    uint64_t dense_layer_off[40];

    // Optional embedded LmHeadSieve section (0 in legacy v1 files -> 100% backwards-compatible!)
    uint64_t sieve_off;         // 4K aligned offset in cache file
    uint64_t sieve_bytes;       // serialized LmHeadSieve byte length (~17.56 MiB)
};
static_assert(sizeof(Qwen35CacheHeader) <= 4096, "Cache header must fit in 4 KiB page");

// Per-layer SmoothQuant inverse scales saved in cache:
//   inv_s_attn[2048]     (input to attn_qkv/attn_gate/ssm_alpha/ssm_beta OR attn_q/k/v)
//   inv_s_out[4096]      (input to ssm_out OR attn_output)
//   inv_s_moe[2048]      (input to ffn_gate/up routed & shared experts)
//   inv_s_shexp_dn[512]  (input to ffn_down_shexp)
//   inv_s_exp_dn[512]    (input to routed ffn_down_exps)
struct Qwen35LayerSmoothScales {
    float inv_s_attn[2048];
    float inv_s_out[4096];
    float inv_s_moe[2048];
    float inv_s_shexp_dn[512];
    float inv_s_exp_dn[512];
};

inline uint64_t q35_layer_seed(int l, int sub) noexcept {
    return 0x35A3B000ULL + static_cast<uint64_t>(l) * 16ULL + static_cast<uint64_t>(sub);
}

// Compute dense A2-8L byte size for layer l (DeltaNet vs Gated Attention + Shared Expert)
inline std::size_t q35_dense_layer_bytes(int l) noexcept {
    const bool is_full_attn = ((l + 1) % 4 == 0);
    std::size_t sz = 0;
    if (is_full_attn) {
        sz += q35_a2_8l_bytes(8192, 2048); // attn_q
        sz += q35_a2_8l_bytes(512,  2048); // attn_k
        sz += q35_a2_8l_bytes(512,  2048); // attn_v
        sz += q35_a2_8l_bytes(2048, 4096); // attn_output
    } else {
        sz += q35_a2_8l_bytes(8192, 2048); // attn_qkv
        sz += q35_a2_8l_bytes(4096, 2048); // attn_gate
        sz += q35_a2_8l_bytes(2048, 4096); // ssm_out
    }
    sz += q35_a2_8l_bytes(512,  2048); // ffn_gate_shexp
    sz += q35_a2_8l_bytes(512,  2048); // ffn_up_shexp
    sz += q35_a2_8l_bytes(2048, 512);  // ffn_down_shexp
    return q35_align_4k(sz);
}

// Write exact byte count reliably
inline void write_all_fd(int fd, const void *buf, std::size_t len) {
    const auto *p = static_cast<const uint8_t *>(buf);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t w = ::write(fd, p + done, len - done);
        if (w <= 0) throw std::runtime_error("write() failed while building Qwen3.5 SSD cache");
        done += static_cast<std::size_t>(w);
    }
}

// Quantize & pack one routed expert (gate [512x2048], up [512x2048], down [2048x512]) into A2-8L [1,204,224 B]
inline void pack_q35_expert_a2_8l_into(
    const uint8_t *raw_gate, uint32_t t_gate,
    const uint8_t *raw_up,   uint32_t t_up,
    const uint8_t *raw_down, uint32_t t_down,
    const float *s_moe_2048, const float *s_dn_512,
    uint64_t seed_gu, uint64_t seed_dn,
    uint8_t *dst_1204k) {
    alignas(32) float r256_gu[256], r256_dn[256];
    fill_rademacher_256(r256_gu, seed_gu);
    fill_rademacher_256(r256_dn, seed_dn);

    auto pack_mat = [&](const uint8_t *raw, uint32_t ttype, int M, int K,
                        const float *sm, const float *rad, uint8_t *dst) {
        const std::size_t src_rb = ggml_row_bytes(ttype, K);
        const std::size_t ng = static_cast<std::size_t>(K / 256);
        std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
        for (int rb = 0; rb < M / 16; ++rb) {
            for (int r = 0; r < 16; ++r) {
                float *drow = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
                dequant_row_ggml(raw + static_cast<std::size_t>(rb * 16 + r) * src_rb, ttype, drow, K);
                if (sm) { for (int k = 0; k < K; ++k) drow[k] *= sm[k]; }
            }
            quantize_pack_a2_8l_row_block_16(rows16.data(), K, true, rad,
                                             dst + static_cast<std::size_t>(rb) * ng * A28LTile256Matrix::TILE_BYTES);
        }
    };

    pack_mat(raw_gate, t_gate, 512,  2048, s_moe_2048, r256_gu, dst_1204k);
    pack_mat(raw_up,   t_up,   512,  2048, s_moe_2048, r256_gu, dst_1204k + Q35_EXPERT_A2_8L_GATE_BYTES);
    pack_mat(raw_down, t_down, 2048, 512,  s_dn_512,   r256_dn, dst_1204k + Q35_EXPERT_A2_8L_GATE_BYTES + Q35_EXPERT_A2_8L_UP_BYTES);
}

// Quantize & pack one routed expert into HYBRID_25B [942,080 B = 920 KiB exact 4K]:
//   gate & up in A2-4L (2.06 bpw, 264 KiB each), down in A2-8L (3.06 bpw, 392 KiB) -> 2.396 bpw!
inline void pack_q35_expert_hybrid25_into(
    const uint8_t *raw_gate, uint32_t t_gate,
    const uint8_t *raw_up,   uint32_t t_up,
    const uint8_t *raw_down, uint32_t t_down,
    const float *s_moe_2048, const float *s_dn_512,
    uint64_t seed_gu, uint64_t seed_dn,
    uint8_t *dst_920k) {
    alignas(32) float r256_gu[256], r256_dn[256];
    fill_rademacher_256(r256_gu, seed_gu);
    fill_rademacher_256(r256_dn, seed_dn);

    auto pack_a2_4l = [&](const uint8_t *raw, uint32_t ttype, int M, int K,
                          const float *sm, const float *rad, uint8_t *dst) {
        const std::size_t src_rb = ggml_row_bytes(ttype, K);
        const std::size_t ng = static_cast<std::size_t>(K / 256);
        std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
        for (int rb = 0; rb < M / 16; ++rb) {
            for (int r = 0; r < 16; ++r) {
                float *drow = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
                dequant_row_ggml(raw + static_cast<std::size_t>(rb * 16 + r) * src_rb, ttype, drow, K);
                if (sm) { for (int k = 0; k < K; ++k) drow[k] *= sm[k]; }
            }
            quantize_pack_a2_4l_row_block_16(rows16.data(), K, true, rad,
                                             dst + static_cast<std::size_t>(rb) * ng * A24LTile256Matrix::TILE_BYTES);
        }
    };
    auto pack_a2_8l = [&](const uint8_t *raw, uint32_t ttype, int M, int K,
                          const float *sm, const float *rad, uint8_t *dst) {
        const std::size_t src_rb = ggml_row_bytes(ttype, K);
        const std::size_t ng = static_cast<std::size_t>(K / 256);
        std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
        for (int rb = 0; rb < M / 16; ++rb) {
            for (int r = 0; r < 16; ++r) {
                float *drow = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
                dequant_row_ggml(raw + static_cast<std::size_t>(rb * 16 + r) * src_rb, ttype, drow, K);
                if (sm) { for (int k = 0; k < K; ++k) drow[k] *= sm[k]; }
            }
            quantize_pack_a2_8l_row_block_16(rows16.data(), K, true, rad,
                                             dst + static_cast<std::size_t>(rb) * ng * A28LTile256Matrix::TILE_BYTES);
        }
    };

    pack_a2_4l(raw_gate, t_gate, 512,  2048, s_moe_2048, r256_gu, dst_920k);
    pack_a2_4l(raw_up,   t_up,   512,  2048, s_moe_2048, r256_gu, dst_920k + Q35_EXPERT_H25_GATE_BYTES);
    pack_a2_8l(raw_down, t_down, 2048, 512,  s_dn_512,   r256_dn, dst_920k + Q35_EXPERT_H25_GATE_BYTES + Q35_EXPERT_H25_UP_BYTES);
}

// Quantize & pack one routed expert into D3-A Super-Shard (1.25 or 1.30 bpw, fixed target_disk_bytes 4K-aligned!)
inline void pack_q35_expert_d3a_into(
    const uint8_t *raw_gate, uint32_t t_gate,
    const uint8_t *raw_up,   uint32_t t_up,
    const uint8_t *raw_down, uint32_t t_down,
    const float *s_moe_2048, const float *s_dn_512,
    double target_sparsity,
    uint8_t *dst_blob, std::size_t fixed_disk_bytes) {
    // Dequantize gate [512x2048], up [512x2048] -> stacked [1024x2048], and down [2048x512]
    std::vector<float> f_gu(1024ULL * 2048ULL), f_dn(2048ULL * 512ULL);
    const std::size_t rb_g = ggml_row_bytes(t_gate, 2048);
    const std::size_t rb_u = ggml_row_bytes(t_up,   2048);
    const std::size_t rb_d = ggml_row_bytes(t_down, 512);
    for (int m = 0; m < 512; ++m) {
        dequant_row_ggml(raw_gate + static_cast<std::size_t>(m) * rb_g, t_gate, f_gu.data() + static_cast<std::size_t>(m) * 2048ULL, 2048);
        dequant_row_ggml(raw_up   + static_cast<std::size_t>(m) * rb_u, t_up,   f_gu.data() + static_cast<std::size_t>(512 + m) * 2048ULL, 2048);
    }
    for (int m = 0; m < 2048; ++m) {
        dequant_row_ggml(raw_down + static_cast<std::size_t>(m) * rb_d, t_down, f_dn.data() + static_cast<std::size_t>(m) * 512ULL, 512);
    }
    if (s_moe_2048) {
        for (int m = 0; m < 1024; ++m) {
            float *row = f_gu.data() + static_cast<std::size_t>(m) * 2048ULL;
            for (int k = 0; k < 2048; ++k) row[k] *= s_moe_2048[k];
        }
    }
    if (s_dn_512) {
        for (int m = 0; m < 2048; ++m) {
            float *row = f_dn.data() + static_cast<std::size_t>(m) * 512ULL;
            for (int k = 0; k < 512; ++k) row[k] *= s_dn_512[k];
        }
    }

    auto quant_ternary = [&](const std::vector<float> &src, std::vector<int8_t> &q_out, float &scale_out) {
        std::vector<float> absv(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) absv[i] = std::fabs(src[i]);
        const std::size_t idx = std::min(src.size() - 1, static_cast<std::size_t>(target_sparsity * static_cast<double>(src.size())));
        std::nth_element(absv.begin(), absv.begin() + static_cast<std::ptrdiff_t>(idx), absv.end());
        const float tau = absv[idx];
        double sum_a = 0.0; std::size_t nnz = 0;
        q_out.resize(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) {
            const float v = src[i];
            if (std::fabs(v) > tau) { q_out[i] = (v > 0.0f) ? 1 : -1; sum_a += std::fabs(v); nnz++; }
            else q_out[i] = 0;
        }
        scale_out = (nnz > 0) ? static_cast<float>(sum_a / static_cast<double>(nnz)) : 1.0f;
    };

    std::vector<int8_t> q_gu, q_dn;
    float sc_gu = 1.0f, sc_dn = 1.0f;
    quant_ternary(f_gu, q_gu, sc_gu);
    quant_ternary(f_dn, q_dn, sc_dn);
    auto packed = pack_qwen35_cold_expert_d3(q_gu.data(), q_dn.data(), sc_gu, sc_dn);
    std::memset(dst_blob, 0, fixed_disk_bytes);
    const std::size_t copy_n = std::min(packed.disk_bytes(), fixed_disk_bytes);
    std::memcpy(dst_blob, packed.blob.data(), copy_n);
}

// Opened SSD Cache handle: mmap (dense + hot RAM) + O_DIRECT fd (io_uring cold experts!)
class Qwen35CacheReader {
public:
    Qwen35CacheHeader hdr{};
    const uint8_t *mapped = nullptr;
    std::size_t file_size = 0;
    int mmap_fd = -1;
    int direct_fd = -1;

    ~Qwen35CacheReader() { close_all(); }
    Qwen35CacheReader() = default;
    Qwen35CacheReader(const Qwen35CacheReader &) = delete;
    Qwen35CacheReader &operator=(const Qwen35CacheReader &) = delete;

    void close_all() {
        if (mapped && mapped != MAP_FAILED) { munmap(const_cast<uint8_t *>(mapped), file_size); mapped = nullptr; }
        if (mmap_fd >= 0) { ::close(mmap_fd); mmap_fd = -1; }
        if (direct_fd >= 0) { ::close(direct_fd); direct_fd = -1; }
    }

    void open(const std::string &path) {
        close_all();
        mmap_fd = ::open(path.c_str(), O_RDONLY);
        if (mmap_fd < 0) throw std::runtime_error("Cannot open Qwen3.5 cache: " + path);
        struct stat st{};
        fstat(mmap_fd, &st);
        file_size = static_cast<std::size_t>(st.st_size);
        void *p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, mmap_fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap() failed on Qwen3.5 cache");
        mapped = static_cast<const uint8_t *>(p);
        std::memcpy(&hdr, mapped, sizeof(hdr));
        if (std::memcmp(hdr.magic, "N100Q35C", 8) != 0 || hdr.version != 1) {
            throw std::runtime_error("Invalid Qwen3.5 cache magic/version");
        }
        direct_fd = ::n100::platform::open_direct_ro(path);
        if (direct_fd < 0) direct_fd = ::open(path.c_str(), O_RDONLY);
    }

    const Qwen35LayerSmoothScales &smooth_scales(int l) const noexcept {
        return reinterpret_cast<const Qwen35LayerSmoothScales *>(mapped + hdr.smooth_table_off)[l];
    }

    const uint16_t *hot_order(int l) const noexcept {
        return reinterpret_cast<const uint16_t *>(mapped + hdr.hot_order_off) + static_cast<std::size_t>(l) * 256ULL;
    }

    const uint8_t *dense_layer_ptr(int l) const noexcept {
        return mapped + hdr.dense_off + hdr.dense_layer_off[l];
    }

    uint64_t expert_file_offset(int l, int rank) const noexcept {
        const uint64_t layer_base = hdr.experts_off + static_cast<uint64_t>(l) * hdr.layer_expert_stride;
        if (static_cast<uint32_t>(rank) < hdr.build_hot_count) {
            return layer_base + static_cast<uint64_t>(rank) * hdr.hot_expert_bytes;
        }
        const uint64_t hot_sec = static_cast<uint64_t>(hdr.build_hot_count) * hdr.hot_expert_bytes;
        return layer_base + hot_sec + static_cast<uint64_t>(rank - static_cast<int>(hdr.build_hot_count)) * hdr.cold_expert_bytes;
    }

    uint64_t expert_record_bytes(int rank) const noexcept {
        return (static_cast<uint32_t>(rank) < hdr.build_hot_count) ? hdr.hot_expert_bytes : hdr.cold_expert_bytes;
    }
};

} // namespace n100
