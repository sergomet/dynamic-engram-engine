#pragma once
// Qwen4-35B-A3B (qwen4exp) SmoothQuant (a=0.80) + FWHT-256 SSD Cache Format
// Packs:
//   - 40L Dense A2-8L (DeltaNet/QSA + Shared Expert + 4-branch Hyper-Connection down/up) = ~663 MiB
//   - 40L x 256 Routed Experts in HYBRID_25B (920 KiB exact 4K/expert) = 9.00 GiB
//   - Total cache ~9.65 GiB on SSD; Engram 20.5B table stays untouched on SSD (0 B RAM!)

#include "qwen35_moe_cache.hpp"

namespace n100 {

struct Qwen4CacheHeader {
    char     magic[8];          // "N100Q4EC"
    uint32_t version;           // 1 (uniform HYBRID_25B) or 2 (per-layer precision tiering: A2-8L edges + HYBRID_25B core)
    uint32_t cold_fmt;          // Qwen35ColdFormat::HYBRID_25B (3)
    uint32_t n_layers;          // 40
    uint32_t n_experts;         // 256
    uint32_t hc_mult;           // 4
    uint32_t hc_low_rank;       // 256

    uint64_t hot_expert_bytes;  // default/max expert bytes (942,080 in v1; 1,204,224 in v2)
    uint64_t cold_expert_bytes; // 942,080
    uint64_t smooth_table_off;  // 4K aligned: Qwen35LayerSmoothScales[40]
    uint64_t hot_order_off;     // 4K aligned: uint16_t hot_order[40][256]
    uint64_t dense_off;         // 4K aligned: 40 layers dense + HC A2-8L
    uint64_t experts_off;       // 4K aligned: 40 layers x 256 experts
    uint64_t layer_expert_stride;
    uint64_t total_file_bytes;

    uint64_t dense_layer_off[40];

    // v2 per-layer precision tiering (0 in v1 -> auto-filled on open_existing!)
    uint32_t layer_exp_fmt[40];   // 0 = HYBRID_25B (920 KiB), 1 = A2_8L (1,204,224 B)
    uint64_t layer_exp_bytes[40]; // exact 4K-aligned bytes per expert in layer l
    uint64_t layer_exp_off[40];   // exact 4K-aligned file offset of layer l's 256 experts
};
static_assert(sizeof(Qwen4CacheHeader) <= 4096, "Qwen4CacheHeader must fit in 4 KiB page");

inline uint64_t q4_layer_seed(int l, int sub) noexcept {
    return 0x40A3B000ULL + static_cast<uint64_t>(l) * 16ULL + static_cast<uint64_t>(sub);
}

inline std::size_t q4_dense_core_layer_bytes(int l) noexcept {
    const bool is_full_attn = ((l + 1) % 4 == 0);
    std::size_t sz = 0;
    if (is_full_attn) {
        sz += q35_a2_8l_bytes(8192, 2048); // attn_q
        sz += q35_a2_8l_bytes(512,  2048); // attn_k
        sz += q35_a2_8l_bytes(512,  2048); // attn_v
        sz += q35_a2_8l_bytes(2048, 4096); // attn_output
    } else {
        sz += q35_a2_8l_bytes(8192, 2048); // attn_qkv  (rows 0..8191 of attn_qkv_gate)
        sz += q35_a2_8l_bytes(4096, 2048); // attn_gate (rows 8192..12287 of attn_qkv_gate)
        sz += q35_a2_8l_bytes(2048, 4096); // ssm_out
    }
    sz += q35_a2_8l_bytes(512,  2048); // ffn_gate_shexp
    sz += q35_a2_8l_bytes(512,  2048); // ffn_up_shexp
    sz += q35_a2_8l_bytes(2048, 512);  // ffn_down_shexp
    return sz;
}

inline std::size_t q4_dense_layer_bytes(int l) noexcept {
    std::size_t sz = q4_dense_core_layer_bytes(l);
    // 4-Branch Hyper-Connections low-rank down/up in A2-8L (used only when !use_exact_q8_hc)
    sz += q35_a2_8l_bytes(256,  8192); // hc_attn_down
    sz += q35_a2_8l_bytes(8192, 256);  // hc_attn_up
    sz += q35_a2_8l_bytes(256,  8192); // hc_ffn_down
    sz += q35_a2_8l_bytes(8192, 256);  // hc_ffn_up
    return q35_align_4k(sz);
}

class Qwen4SsdCache {
public:
    Qwen4CacheHeader hdr{};
    const uint8_t *mapped = nullptr;
    std::size_t file_size = 0;
    int mmap_fd = -1;
    int direct_fd = -1;

    ~Qwen4SsdCache() { close_cache(); }

    void close_cache() {
        if (mapped && mapped != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(mapped), file_size);
            mapped = nullptr;
        }
        if (mmap_fd >= 0)   { ::close(mmap_fd);   mmap_fd = -1; }
        if (direct_fd >= 0) { ::close(direct_fd); direct_fd = -1; }
    }

    bool open_existing(const std::string &path) {
        close_cache();
        mmap_fd = ::open(path.c_str(), O_RDONLY);
        if (mmap_fd < 0) return false;
        struct stat st{};
        if (fstat(mmap_fd, &st) != 0 || static_cast<std::size_t>(st.st_size) < sizeof(Qwen4CacheHeader)) {
            close_cache();
            return false;
        }
        file_size = static_cast<std::size_t>(st.st_size);
        void *p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, mmap_fd, 0);
        if (p == MAP_FAILED) { close_cache(); return false; }
        mapped = static_cast<const uint8_t *>(p);
        std::memcpy(&hdr, mapped, sizeof(Qwen4CacheHeader));
        if (std::memcmp(hdr.magic, "N100Q4EC", 8) != 0 || (hdr.version != 1 && hdr.version != 2) || hdr.total_file_bytes != file_size) {
            close_cache();
            return false;
        }
        if (hdr.version == 1) {
            for (int l = 0; l < 40; ++l) {
                hdr.layer_exp_fmt[l]   = 0;
                hdr.layer_exp_bytes[l] = hdr.hot_expert_bytes;
                hdr.layer_exp_off[l]   = hdr.experts_off + static_cast<uint64_t>(l) * hdr.layer_expert_stride;
            }
        }
        direct_fd = ::n100::platform::open_direct_ro(path);
        if (direct_fd < 0) direct_fd = ::open(path.c_str(), O_RDONLY);
        return (direct_fd >= 0);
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

    bool layer_is_a2_8l(int l) const noexcept { return hdr.layer_exp_fmt[l] == 1; }
    uint64_t layer_expert_bytes(int l) const noexcept { return hdr.layer_exp_bytes[l]; }
    uint64_t max_expert_bytes() const noexcept {
        uint64_t m = hdr.hot_expert_bytes;
        for (int l = 0; l < 40; ++l) m = std::max(m, hdr.layer_exp_bytes[l]);
        return m;
    }

    uint64_t expert_file_offset(int l, int rank) const noexcept {
        return hdr.layer_exp_off[l] + static_cast<uint64_t>(rank) * hdr.layer_exp_bytes[l];
    }
};

} // namespace n100
