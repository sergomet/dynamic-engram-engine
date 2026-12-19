#pragma once
// Dynamic User-Engram (.engram_delta) — Writable NVMe Memory Layer for Qwen4-35B-A3B on Intel N100
//   - 4 KiB sector-aligned buckets for zero-overhead O_DIRECT + io_uring reads (1 sector = 1 full entry)
//   - Tiny L1 occupancy bitmap in RAM (<= 8 KiB) avoids NVMe reads on empty buckets (0 wasted IOPS)
//   - L2-norm-matched blending into ple_emb[2048] BEFORE qwen4_ple_forward_token with hard gate <= 0.30
//   - Built-in high-surprise token span section to seed the lossless SAM suffix speculator!

#include "kernel_gguf_qk.hpp"
#include "kernel_nvme_delta_mesh.hpp"
#include "memory_allocator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace n100 {

static constexpr uint32_t USER_ENGRAM_MAGIC   = 0x31444555U; // "UED1"
static constexpr uint32_t USER_ENGRAM_VERSION = 1U;
static constexpr std::size_t USER_ENGRAM_SECTOR = 4096ULL;
static constexpr int USER_ENGRAM_D_MODEL = 2048;
static constexpr std::size_t USER_ENGRAM_Q8_BYTES = (USER_ENGRAM_D_MODEL / 32) * 34ULL; // 2176 B

struct UserEngramHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t d_model;
    uint32_t n_buckets;        // power of two
    uint32_t n_entries;        // non-empty buckets
    uint32_t n_sam_tokens;     // token spans for SAM seeding
    uint64_t tokens_ingested;
    uint32_t overlap_tokens;
    float    avg_surprise;
    float    max_surprise;
    uint32_t reserved0;
    uint64_t buckets_file_off; // 4096-byte aligned
    uint64_t sam_file_off;     // 4096-byte aligned
    uint64_t checksum_fnv1a;
    uint8_t  pad[USER_ENGRAM_SECTOR - 72];
};
static_assert(sizeof(UserEngramHeader) == USER_ENGRAM_SECTOR, "UserEngramHeader must be 4096 B");

struct UserEngramBucket {
    uint64_t ngram_hash;       // 0 = empty slot
    float    surprise_weight;  // normalized [0.0 .. 1.0]
    float    vec_l2_norm;
    uint32_t hit_count;
    uint32_t reserved[3];
    uint8_t  q8_vec[USER_ENGRAM_Q8_BYTES];
    uint8_t  pad[USER_ENGRAM_SECTOR - 32 - USER_ENGRAM_Q8_BYTES];
};
static_assert(sizeof(UserEngramBucket) == USER_ENGRAM_SECTOR, "UserEngramBucket must be 4096 B");

// 64-bit FNV-1a + SplitMix64 hash for (t_{i-2}, t_{i-1}, t_i) trigram (never returns 0).
inline uint64_t user_engram_ngram_hash(const int32_t *hist, int pos, int32_t eos_id = -1) noexcept {
    const int64_t t0 = (pos >= 0) ? static_cast<int64_t>(hist[pos]) : -1;
    int64_t t1 = (pos >= 1) ? static_cast<int64_t>(hist[pos - 1]) : -1;
    int64_t t2 = (pos >= 2) ? static_cast<int64_t>(hist[pos - 2]) : -1;
    if (eos_id >= 0) {
        if (t1 == eos_id) { t1 = -1; t2 = -1; }
        else if (t2 == eos_id) { t2 = -1; }
    }
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    auto mix = [&](uint64_t x) {
        h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        h = h ^ (h >> 31);
    };
    mix(static_cast<uint64_t>(t0));
    mix(static_cast<uint64_t>(t1) ^ 0x517cc1b727220a95ULL);
    mix(static_cast<uint64_t>(t2) ^ 0x2545f4914f6cdd1dULL);
    return (h == 0ULL) ? 1ULL : h;
}

inline uint64_t fnv1a_update(uint64_t h, const void *data, std::size_t n) noexcept {
    const auto *p = static_cast<const uint8_t *>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Quantize a single float[2048] row into standard GGUF Q8_0 (64 blocks * 34 B = 2176 B).
inline void user_engram_quantize_q8_0(const float *src, uint8_t *dst) noexcept {
    for (int b = 0; b < USER_ENGRAM_D_MODEL / 32; ++b) {
        const float *x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t *out = dst + static_cast<std::size_t>(b) * 34ULL;
        const uint16_t dh = gguf_f32_to_f16(d);
        std::memcpy(out, &dh, 2);
        auto *qs = reinterpret_cast<int8_t *>(out + 2);
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lrintf(x[i] * id));
            qs[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

inline void user_engram_dequant_q8_0(const uint8_t *src, float *dst) noexcept {
    dequant_row_ggml(src, 8 /* Q8_0 */, dst, USER_ENGRAM_D_MODEL);
}

// ============================================================================
// 1. Streaming User-Engram Builder (fixed O(1) RAM regardless of document size!)
// ============================================================================
class UserEngramBuilder {
public:
    explicit UserEngramBuilder(uint32_t n_buckets = 4096, uint32_t max_sam_tokens = 262144)
        : n_buckets_(next_pow2(std::max<uint32_t>(256, n_buckets))),
          max_sam_tokens_(max_sam_tokens) {
        buckets_.resize(n_buckets_);
        std::memset(buckets_.data(), 0, buckets_.size() * sizeof(UserEngramBucket));
        sam_tokens_.reserve(std::min<std::size_t>(max_sam_tokens_, 65536));
    }

    void observe_token(int32_t tok_id, uint64_t ngram_hash, const float *ctx_vec, float surprise) {
        ++tokens_ingested_;
        if (sam_tokens_.size() < max_sam_tokens_) {
            sam_tokens_.push_back(tok_id);
        }
        const float s_clamped = std::clamp(surprise, 0.05f, 1.0f);
        sum_surprise_ += static_cast<double>(s_clamped);
        if (s_clamped > max_surprise_) max_surprise_ = s_clamped;

        double n2 = 0.0;
        for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) n2 += static_cast<double>(ctx_vec[d]) * static_cast<double>(ctx_vec[d]);
        const float l2 = static_cast<float>(std::sqrt(n2));
        if (l2 < 1e-8f) return;

        const uint32_t idx = static_cast<uint32_t>(ngram_hash & static_cast<uint64_t>(n_buckets_ - 1U));
        UserEngramBucket &slot = buckets_[idx];
        if (slot.ngram_hash == 0ULL) {
            slot.ngram_hash = ngram_hash;
            slot.surprise_weight = s_clamped;
            slot.vec_l2_norm = l2;
            slot.hit_count = 1U;
            user_engram_quantize_q8_0(ctx_vec, slot.q8_vec);
            ++n_entries_;
        } else if (slot.ngram_hash == ngram_hash) {
            // Exponential moving average blend for repeated n-grams in the document
            alignas(32) float prev[USER_ENGRAM_D_MODEL];
            user_engram_dequant_q8_0(slot.q8_vec, prev);
            double new_n2 = 0.0;
            for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) {
                prev[d] = 0.70f * prev[d] + 0.30f * ctx_vec[d];
                new_n2 += static_cast<double>(prev[d]) * static_cast<double>(prev[d]);
            }
            slot.vec_l2_norm = static_cast<float>(std::sqrt(new_n2));
            slot.surprise_weight = std::max(slot.surprise_weight, s_clamped);
            slot.hit_count++;
            user_engram_quantize_q8_0(prev, slot.q8_vec);
        } else if (s_clamped > slot.surprise_weight) {
            // Surprise-gated replacement on hash collision
            slot.ngram_hash = ngram_hash;
            slot.surprise_weight = s_clamped;
            slot.vec_l2_norm = l2;
            slot.hit_count = 1U;
            user_engram_quantize_q8_0(ctx_vec, slot.q8_vec);
        }
    }

    bool save_atomic(const std::string &path, uint32_t overlap_tokens,
                     std::size_t *bytes_written_out = nullptr, std::string *err_out = nullptr) const {
        const std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            if (err_out) *err_out = "Cannot open file for writing: " + tmp;
            return false;
        }
        UserEngramHeader hdr{};
        hdr.magic            = USER_ENGRAM_MAGIC;
        hdr.version          = USER_ENGRAM_VERSION;
        hdr.d_model          = USER_ENGRAM_D_MODEL;
        hdr.n_buckets        = n_buckets_;
        hdr.n_entries        = n_entries_;
        hdr.n_sam_tokens     = static_cast<uint32_t>(sam_tokens_.size());
        hdr.tokens_ingested  = tokens_ingested_;
        hdr.overlap_tokens   = overlap_tokens;
        hdr.avg_surprise     = (tokens_ingested_ > 0) ? static_cast<float>(sum_surprise_ / static_cast<double>(tokens_ingested_)) : 0.0f;
        hdr.max_surprise     = max_surprise_;
        hdr.buckets_file_off = USER_ENGRAM_SECTOR;
        hdr.sam_file_off     = USER_ENGRAM_SECTOR + static_cast<uint64_t>(n_buckets_) * USER_ENGRAM_SECTOR;

        uint64_t cksum = 14695981039346656037ULL;
        cksum = fnv1a_update(cksum, buckets_.data(), buckets_.size() * sizeof(UserEngramBucket));
        if (!sam_tokens_.empty()) {
            cksum = fnv1a_update(cksum, sam_tokens_.data(), sam_tokens_.size() * sizeof(int32_t));
        }
        hdr.checksum_fnv1a = cksum;

        f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char *>(buckets_.data()),
                static_cast<std::streamsize>(buckets_.size() * sizeof(UserEngramBucket)));
        const std::size_t sam_bytes = sam_tokens_.size() * sizeof(int32_t);
        if (sam_bytes > 0) {
            f.write(reinterpret_cast<const char *>(sam_tokens_.data()), static_cast<std::streamsize>(sam_bytes));
        }
        const std::size_t rem = sam_bytes % USER_ENGRAM_SECTOR;
        if (rem != 0) {
            std::vector<uint8_t> zpad(USER_ENGRAM_SECTOR - rem, 0);
            f.write(reinterpret_cast<const char *>(zpad.data()), static_cast<std::streamsize>(zpad.size()));
        }
        f.flush();
        if (!f) {
            if (err_out) *err_out = "Write failed for: " + tmp;
            return false;
        }
        f.close();
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            if (err_out) *err_out = "Atomic rename failed: " + ec.message();
            return false;
        }
        if (bytes_written_out) {
            const std::size_t sam_aligned = ((sam_bytes + USER_ENGRAM_SECTOR - 1ULL) / USER_ENGRAM_SECTOR) * USER_ENGRAM_SECTOR;
            *bytes_written_out = USER_ENGRAM_SECTOR + buckets_.size() * USER_ENGRAM_SECTOR + sam_aligned;
        }
        return true;
    }

    uint32_t n_buckets() const noexcept { return n_buckets_; }
    uint32_t n_entries() const noexcept { return n_entries_; }
    uint64_t tokens_ingested() const noexcept { return tokens_ingested_; }
    std::size_t sam_size() const noexcept { return sam_tokens_.size(); }
    float avg_surprise() const noexcept {
        return (tokens_ingested_ > 0) ? static_cast<float>(sum_surprise_ / static_cast<double>(tokens_ingested_)) : 0.0f;
    }

private:
    static uint32_t next_pow2(uint32_t v) noexcept {
        uint32_t p = 1U;
        while (p < v && p < (1U << 20)) p <<= 1U;
        return p;
    }

    uint32_t n_buckets_ = 4096;
    uint32_t max_sam_tokens_ = 262144;
    uint32_t n_entries_ = 0;
    uint64_t tokens_ingested_ = 0;
    double   sum_surprise_ = 0.0;
    float    max_surprise_ = 0.0f;
    std::vector<UserEngramBucket> buckets_;
    std::vector<int32_t> sam_tokens_;
};

// ============================================================================
// 2. Parallel io_uring + O_DIRECT User-Engram Reader (0 B weight RAM!)
// ============================================================================
class UserEngramIoReader {
public:
    static constexpr int MAX_BATCH = 8;

    bool loaded = false;
    UserEngramHeader hdr{};
    std::size_t file_bytes = 0;
    float max_gate = 0.30f; // Hard cap <= 0.30 to protect Layer 1 W_key/W_value projections!
    std::vector<int32_t> sam_tokens;

    int direct_fd = -1;
    std::unique_ptr<DeltaIoEngine> io;
    std::vector<AlignedBuffer<uint8_t>> rx_bufs; // MAX_BATCH * 4 KiB aligned buffers
    std::vector<uint64_t> occupancy_bits;        // 1 bit per bucket (8 KiB for 64K buckets)

    ~UserEngramIoReader() { close_reader(); }

    void close_reader() {
        io.reset();
        if (direct_fd >= 0) { ::close(direct_fd); direct_fd = -1; }
        loaded = false;
        sam_tokens.clear();
        occupancy_bits.clear();
        pending_cnt_ = 0;
        has_pending_ = false;
    }

    bool open_delta(const std::string &path, std::string *err_out = nullptr) {
        close_reader();
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            if (err_out) *err_out = "Cannot open User-Engram file: " + path;
            return false;
        }
        std::error_code ec;
        file_bytes = static_cast<std::size_t>(std::filesystem::file_size(path, ec));
        if (ec || file_bytes < sizeof(hdr)) {
            if (err_out) *err_out = "Invalid/truncated .engram_delta file size: " + path;
            return false;
        }
        f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!f || hdr.magic != USER_ENGRAM_MAGIC || hdr.version != USER_ENGRAM_VERSION ||
            hdr.d_model != USER_ENGRAM_D_MODEL || hdr.n_buckets == 0 ||
            hdr.n_buckets > (1U << 20) || (hdr.n_buckets & (hdr.n_buckets - 1U)) != 0U ||
            hdr.n_sam_tokens > (1U << 24)) {
            if (err_out) *err_out = "Invalid .engram_delta header: " + path;
            return false;
        }
        const uint64_t bkt_end = hdr.buckets_file_off + static_cast<uint64_t>(hdr.n_buckets) * USER_ENGRAM_SECTOR;
        const uint64_t sam_end = hdr.sam_file_off + static_cast<uint64_t>(hdr.n_sam_tokens) * sizeof(int32_t);
        if (bkt_end > file_bytes || (hdr.n_sam_tokens > 0 && sam_end > file_bytes)) {
            if (err_out) *err_out = "Truncated .engram_delta payload: " + path;
            return false;
        }

        // Build compact L1 occupancy bitmap (reads only first 8 B of each 4 KiB bucket once at startup)
        occupancy_bits.assign((static_cast<std::size_t>(hdr.n_buckets) + 63ULL) / 64ULL, 0ULL);
        for (uint32_t b = 0; b < hdr.n_buckets; ++b) {
            f.seekg(static_cast<std::streamoff>(hdr.buckets_file_off + static_cast<uint64_t>(b) * USER_ENGRAM_SECTOR));
            uint64_t h = 0ULL;
            if (!f.read(reinterpret_cast<char *>(&h), sizeof(h))) {
                close_reader();
                if (err_out) *err_out = "Truncated .engram_delta bucket header: " + path;
                return false;
            }
            if (h != 0ULL) occupancy_bits[b >> 6] |= (1ULL << (b & 63U));
        }

        if (hdr.n_sam_tokens > 0) {
            sam_tokens.resize(hdr.n_sam_tokens);
            f.seekg(static_cast<std::streamoff>(hdr.sam_file_off));
            if (!f.read(reinterpret_cast<char *>(sam_tokens.data()),
                        static_cast<std::streamsize>(sam_tokens.size() * sizeof(int32_t)))) {
                close_reader();
                if (err_out) *err_out = "Truncated .engram_delta SAM token pool: " + path;
                return false;
            }
        }
        f.close();

        direct_fd = ::n100::platform::open_direct_ro(path);
        if (direct_fd < 0) direct_fd = ::open(path.c_str(), O_RDONLY);
        if (direct_fd < 0) {
            if (err_out) *err_out = "Cannot open O_DIRECT fd: " + path;
            return false;
        }
        io = std::make_unique<DeltaIoEngine>(direct_fd, 16);
        rx_bufs.clear();
        rx_bufs.reserve(MAX_BATCH);
        for (int i = 0; i < MAX_BATCH; ++i) rx_bufs.emplace_back(USER_ENGRAM_SECTOR, false);
        reqs_scratch_.reserve(MAX_BATCH);
        loaded = true;
        return true;
    }

    // Submits async O_DIRECT io_uring reads ONLY for occupied buckets in the batch!
    void submit_async_batch(const uint64_t *hashes, int B) {
        pending_cnt_ = 0;
        has_pending_ = false;
        pending_tries_ = B;
        if (!loaded || B <= 0) return;
        const int nb = std::min(B, MAX_BATCH);
        reqs_scratch_.clear();
        const uint64_t mask = static_cast<uint64_t>(hdr.n_buckets - 1U);
        for (int b = 0; b < nb; ++b) {
            const uint64_t h = hashes[b];
            if (h == 0ULL) continue;
            const uint32_t idx = static_cast<uint32_t>(h & mask);
            if ((occupancy_bits[idx >> 6] & (1ULL << (idx & 63U))) == 0ULL) continue;
            pending_slot_b_[pending_cnt_] = b;
            pending_hash_[pending_cnt_] = h;
            reqs_scratch_.push_back({
                hdr.buckets_file_off + static_cast<uint64_t>(idx) * USER_ENGRAM_SECTOR,
                rx_bufs[static_cast<std::size_t>(pending_cnt_)].data(),
                USER_ENGRAM_SECTOR
            });
            ++pending_cnt_;
        }
        if (pending_cnt_ > 0) {
            io->submit_batch(reqs_scratch_);
            has_pending_ = true;
        }
    }

    // Waits for io_uring, verifies exact 64-bit n-gram hash, normalizes user_vec to ple_emb L2 norm,
    // and blends with hard gate <= max_gate (0.30) BEFORE qwen4_ple_forward_token!
    int wait_and_blend_batch(float *ple_emb_flat, int B, int *tries_out = nullptr) {
        if (tries_out) *tries_out += pending_tries_;
        if (!has_pending_ || pending_cnt_ <= 0) {
            pending_cnt_ = 0;
            pending_tries_ = 0;
            return 0;
        }
        io->wait_batch();
        has_pending_ = false;
        const float gate_cap = std::clamp(max_gate, 0.0f, 0.30f);
        int hits = 0;
        alignas(32) float uvec[USER_ENGRAM_D_MODEL];

        for (int i = 0; i < pending_cnt_; ++i) {
            const int b = pending_slot_b_[i];
            if (b >= B) continue;
            const auto *bkt = reinterpret_cast<const UserEngramBucket *>(rx_bufs[static_cast<std::size_t>(i)].data());
            if (bkt->ngram_hash != pending_hash_[i]) continue; // hash collision guard

            user_engram_dequant_q8_0(bkt->q8_vec, uvec);
            float *dst = ple_emb_flat + static_cast<std::size_t>(b) * USER_ENGRAM_D_MODEL;

            double ple_n2 = 0.0, u_n2 = 0.0;
            for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) {
                ple_n2 += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                u_n2   += static_cast<double>(uvec[d]) * static_cast<double>(uvec[d]);
            }
            const float ple_norm = static_cast<float>(std::sqrt(ple_n2));
            const float u_norm   = static_cast<float>(std::sqrt(u_n2));
            if (u_norm < 1e-8f) continue;

            const float scale = (ple_norm > 1e-6f) ? (ple_norm / u_norm) : 1.0f;
            const float g = std::clamp(bkt->surprise_weight * gate_cap, 0.0f, gate_cap);
            const float keep = 1.0f - g;
            const float add_s = g * scale;
            for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) {
                dst[d] = keep * dst[d] + add_s * uvec[d];
            }
            ++hits;
        }
        pending_cnt_ = 0;
        pending_tries_ = 0;
        return hits;
    }

private:
    std::vector<IoReadReq> reqs_scratch_;
    int pending_slot_b_[MAX_BATCH]{};
    uint64_t pending_hash_[MAX_BATCH]{};
    int pending_cnt_ = 0;
    int pending_tries_ = 0;
    bool has_pending_ = false;
};

// ============================================================================
// 3. Stage 4: Live Session Append (/remember <fact/rule>)
//    Appends new tokens + 4 KiB hash buckets into an existing (or newly created)
//    .engram_delta file atomically (.tmp -> rename) with zero persistent RAM growth!
// ============================================================================
inline bool append_live_note_to_engram_delta(
    const std::string &path,
    const std::vector<int32_t> &note_tokens,
    const float *ctx_vec_2048,
    int32_t eos_id = -1,
    uint32_t default_buckets_if_new = 1024,
    std::string *err_out = nullptr) {
    if (note_tokens.empty() || !ctx_vec_2048) {
        if (err_out) *err_out = "Empty note tokens or null context vector";
        return false;
    }

    UserEngramHeader hdr{};
    std::vector<UserEngramBucket> buckets;
    std::vector<int32_t> sam_tokens;

    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec) && std::filesystem::is_regular_file(path, ec);
    if (exists) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            if (err_out) *err_out = "Cannot open .engram_delta for append: " + path;
            return false;
        }
        in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!in || hdr.magic != USER_ENGRAM_MAGIC || hdr.version != USER_ENGRAM_VERSION ||
            hdr.d_model != USER_ENGRAM_D_MODEL || hdr.n_buckets == 0 || (hdr.n_buckets & (hdr.n_buckets - 1U)) != 0U) {
            if (err_out) *err_out = "Invalid existing .engram_delta header: " + path;
            return false;
        }
        buckets.resize(hdr.n_buckets);
        in.seekg(static_cast<std::streamoff>(hdr.buckets_file_off));
        in.read(reinterpret_cast<char *>(buckets.data()),
                static_cast<std::streamsize>(buckets.size() * sizeof(UserEngramBucket)));
        if (hdr.n_sam_tokens > 0) {
            sam_tokens.resize(hdr.n_sam_tokens);
            in.seekg(static_cast<std::streamoff>(hdr.sam_file_off));
            in.read(reinterpret_cast<char *>(sam_tokens.data()),
                    static_cast<std::streamsize>(sam_tokens.size() * sizeof(int32_t)));
        }
        if (!in) {
            if (err_out) *err_out = "Failed reading existing .engram_delta: " + path;
            return false;
        }
    } else {
        std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
        uint32_t nb = 1U;
        while (nb < std::max<uint32_t>(256U, default_buckets_if_new)) nb <<= 1U;
        hdr.magic            = USER_ENGRAM_MAGIC;
        hdr.version          = USER_ENGRAM_VERSION;
        hdr.d_model          = USER_ENGRAM_D_MODEL;
        hdr.n_buckets        = nb;
        hdr.n_entries        = 0;
        hdr.n_sam_tokens     = 0;
        hdr.tokens_ingested  = 0;
        hdr.overlap_tokens   = 0;
        hdr.avg_surprise     = 0.95f;
        hdr.max_surprise     = 0.95f;
        hdr.buckets_file_off = USER_ENGRAM_SECTOR;
        buckets.resize(nb);
        std::memset(buckets.data(), 0, buckets.size() * sizeof(UserEngramBucket));
    }

    double n2 = 0.0;
    for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) n2 += static_cast<double>(ctx_vec_2048[d]) * static_cast<double>(ctx_vec_2048[d]);
    const float l2 = static_cast<float>(std::sqrt(n2));
    uint8_t q8_note[USER_ENGRAM_Q8_BYTES]{};
    user_engram_quantize_q8_0(ctx_vec_2048, q8_note);

    const std::size_t base_pos = sam_tokens.size();
    sam_tokens.insert(sam_tokens.end(), note_tokens.begin(), note_tokens.end());
    const uint64_t mask = static_cast<uint64_t>(hdr.n_buckets - 1U);

    for (std::size_t i = 0; i < note_tokens.size(); ++i) {
        const int gpos = static_cast<int>(base_pos + i);
        const uint64_t nh = user_engram_ngram_hash(sam_tokens.data(), gpos, eos_id);
        UserEngramBucket &slot = buckets[static_cast<std::size_t>(nh & mask)];
        if (slot.ngram_hash == 0ULL) ++hdr.n_entries;
        slot.ngram_hash = nh;
        slot.surprise_weight = 0.95f;
        slot.vec_l2_norm = l2;
        slot.hit_count = std::max<uint32_t>(1U, slot.hit_count + 1U);
        std::memcpy(slot.q8_vec, q8_note, USER_ENGRAM_Q8_BYTES);
    }

    hdr.tokens_ingested += static_cast<uint64_t>(note_tokens.size());
    hdr.n_sam_tokens = static_cast<uint32_t>(sam_tokens.size());
    hdr.sam_file_off = USER_ENGRAM_SECTOR + static_cast<uint64_t>(hdr.n_buckets) * USER_ENGRAM_SECTOR;
    hdr.max_surprise = std::max(hdr.max_surprise, 0.95f);

    uint64_t cksum = 14695981039346656037ULL;
    cksum = fnv1a_update(cksum, buckets.data(), buckets.size() * sizeof(UserEngramBucket));
    if (!sam_tokens.empty()) {
        cksum = fnv1a_update(cksum, sam_tokens.data(), sam_tokens.size() * sizeof(int32_t));
    }
    hdr.checksum_fnv1a = cksum;

    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (err_out) *err_out = "Cannot open temp file for atomic append: " + tmp;
        return false;
    }
    out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char *>(buckets.data()),
              static_cast<std::streamsize>(buckets.size() * sizeof(UserEngramBucket)));
    const std::size_t sam_bytes = sam_tokens.size() * sizeof(int32_t);
    if (sam_bytes > 0) {
        out.write(reinterpret_cast<const char *>(sam_tokens.data()), static_cast<std::streamsize>(sam_bytes));
    }
    const std::size_t rem = sam_bytes % USER_ENGRAM_SECTOR;
    if (rem != 0) {
        std::vector<uint8_t> zpad(USER_ENGRAM_SECTOR - rem, 0);
        out.write(reinterpret_cast<const char *>(zpad.data()), static_cast<std::streamsize>(zpad.size()));
    }
    out.flush();
    if (!out) {
        if (err_out) *err_out = "Write failed during live append: " + tmp;
        return false;
    }
    out.close();
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        if (err_out) *err_out = "Atomic rename failed: " + ec.message();
        return false;
    }
    return true;
}

} // namespace n100
