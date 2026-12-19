#include "cli_line_editor.hpp"
#include "platform/os.hpp"
#include "cli_tui_renderer.hpp"
#include "qwen4_cross_session_sam.hpp"
#include "qwen4_hot_profile.hpp"
#include "qwen4_moe_runtime.hpp"
#include "qwen4_sam_seed.hpp"
#include "qwen4_session_state.hpp"
#include "user_engram_context.hpp"
#include "user_engram_doc_extract.hpp"
#include "user_engram_ingest_v2.hpp"
#include "user_engram_kb_ops.hpp"
#include "user_engram_library.hpp"
#include "user_engram_qsa_kv.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using namespace n100;

static volatile sig_atomic_t g_stop_gen = 0;
static volatile sig_atomic_t g_in_gen = 0;
static volatile sig_atomic_t g_bpaste_on = 0;
static void handle_sigusr1(int) noexcept { g_stop_gen = 1; }
static void handle_sigint_chat(int) noexcept {
    if (g_in_gen) {
        g_stop_gen = 1;
    } else {
        if (g_bpaste_on) {
            const char off_seq[] = "\033[?2004l\n";
            if (::write(STDOUT_FILENO, off_seq, sizeof(off_seq) - 1) < 0) {}
        }
        std::_Exit(0);
    }
}

static double read_cpu_temp_c() { return n100::platform::max_cpu_temp_c(); }

static int read_process_swap_mib() { return static_cast<int>(n100::platform::process_swap_mib()); }

enum class StatsMode { COMPACT, FULL, OFF };

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if      (c == '\\') out += "\\\\";
        else if (c == '"')  out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

static std::string unescape_msg_line(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char n = s[++i];
            if      (n == 'n')  out.push_back('\n');
            else if (n == 'r')  out.push_back('\r');
            else if (n == 't')  out.push_back('\t');
            else if (n == '\\') out.push_back('\\');
            else if (n == '"')  out.push_back('"');
            else { out.push_back('\\'); out.push_back(n); }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

static double read_vmrss_mib() { return n100::platform::process_rss_mib(); }

static double read_mem_available_mib() { return n100::platform::system_available_mib(); }

static void build_top_kp_dist(
    const float *logits, int V, float temp, int top_k, float top_p,
    float repeat_penalty, float presence_penalty, const std::vector<int32_t> &recent_toks,
    std::vector<std::pair<int32_t, float>> &out_probs) {
    out_probs.clear();
    const bool use_pen = !recent_toks.empty() && (repeat_penalty > 1.0001f || presence_penalty > 1e-4f);
    std::unordered_set<int32_t> seen;
    if (use_pen) {
        seen.reserve(recent_toks.size() * 2);
        for (int32_t rt : recent_toks) seen.insert(rt);
    }
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<std::size_t>(std::min(V, 256)));
    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if (v < -1e8f) continue;
        if (use_pen && seen.count(i)) {
            if (repeat_penalty > 1.0001f) v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
            v -= presence_penalty;
        }
        cand.push_back({v, i});
    }
    const int k = std::min<int>(static_cast<int>(cand.size()), std::max(1, top_k));
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });
    cand.resize(static_cast<std::size_t>(k));
    const float mx = cand[0].first;
    float sum = 0.0f;
    for (auto &c : cand) { c.first = std::exp((c.first - mx) / temp); sum += c.first; }
    for (auto &c : cand) c.first /= sum;
    float cum = 0.0f;
    std::size_t keep = 0;
    for (; keep < cand.size(); ++keep) { cum += cand[keep].first; if (cum >= top_p) { ++keep; break; } }
    if (keep == 0) keep = 1;
    out_probs.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) out_probs.push_back({cand[i].second, cand[i].first / cum});
}

static int32_t sample_from_dist(const std::vector<std::pair<int32_t, float>> &dist, std::mt19937 &rng) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng);
    for (const auto &kv : dist) { r -= kv.second; if (r <= 0.0f) return kv.first; }
    return dist.back().first;
}

static float lookup_prob(const std::vector<std::pair<int32_t, float>> &dist, int32_t id) {
    for (const auto &kv : dist) if (kv.first == id) return kv.second;
    return 0.0f;
}

static int32_t sample_token(
    const float *logits, int V, float temp, int top_k, float top_p,
    float repeat_penalty, float presence_penalty, const std::vector<int32_t> &recent_toks, std::mt19937 &rng) {
    const bool use_pen = !recent_toks.empty() && (repeat_penalty > 1.0001f || presence_penalty > 1e-4f);
    if (temp <= 1e-4f && !use_pen) {
        int32_t best = 0; float bv = logits[0];
        for (int i = 1; i < V; ++i) { if (logits[i] > bv) { bv = logits[i]; best = i; } }
        return best;
    }
    if (temp <= 1e-4f) {
        std::unordered_set<int32_t> seen;
        seen.reserve(recent_toks.size() * 2);
        for (int32_t rt : recent_toks) seen.insert(rt);
        int32_t best = 0; float bv = -1e30f;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (v < -1e8f) continue;
            if (seen.count(i)) {
                if (repeat_penalty > 1.0001f) v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
                v -= presence_penalty;
            }
            if (v > bv) { bv = v; best = i; }
        }
        return best;
    }
    std::vector<std::pair<int32_t, float>> dist;
    build_top_kp_dist(logits, V, temp, top_k, top_p, repeat_penalty, presence_penalty, recent_toks, dist);
    return sample_from_dist(dist, rng);
}

static bool load_document_text_file(const std::string &path, std::string &out,
                                    bool pdf_layout = true, std::string *err_out = nullptr) {
    return extract_document_text(path, out, pdf_layout, err_out);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <qwen4-core-00001.gguf> [options]\n"
            "  --engram <path>       Path to Qwen4 Engram GGUF (Q8_0/IQ4_NL, 0 B RAM via io_uring!)\n"
            "  --cache <path>        Path to Qwen4 HYBRID_25B / Tiered v2 SSD cache\n"
            "  --build-cache         Build SmoothQuant+FWHT Tiered v2 cache and exit\n"
            "  --native              Run native GGUF mmap (no cache)\n"
            "  --chat                Interactive multi-turn chat\n"
            "  --json-chat           Machine-readable NDJSON streaming chat (for local Web GUI)\n"
            "  --prompt <text>       Single prompt generation\n"
            "  --prompt-file <path>  Load prompt text from a UTF-8 file (for long-context tests)\n"
            "  --system <text>       Custom system prompt\n"
            "  --no-think            Append <think></think> to skip reasoning tokens\n"
            "  --think-budget <N>    Max reasoning tokens inside <think> before forcing </think> (default: 512 in --chat, 0=unlimited)\n"
            "  --ue-think-budget <N> Tighter <think> budget when UE-ctx is injected (default: 48, 0=use --think-budget)\n"
            "  --mtp / --no-mtp      Enable/disable built-in MTP blk.40 B=2/B=3 lossless speculation (default: ON in cache mode)\n"
            "  --sam-only            Disable MTP blk.40 (~528 MiB saved) but keep SAM-First B=3..6 batch verify (min_suf=2; rec. --hot-experts <= 152)\n"
            "  --mtp-conf <F>        Confidence gate p_draft >= F for B=2 verify (default: 0.55; 0 disables gate)\n"
            "  --mtp-k2-conf <F>     Confidence gate p_draft1 >= F to chain K=2 (B=3 verify, default: 0.90; 0/--no-mtp-k2 off)\n"
            "  --mtp-pos-off <N>     RoPE/KV position offset for blk.40 (default: 0)\n"
            "  --no-batch-prefill    Disable B=4/iGPU batched prefill (fallback to B=1 prefill)\n"
            "  --no-igpu             Disable Zero-Copy Intel UHD Xe-LP Vulkan DP4A prefill (use CPU B=4)\n"
            "  --igpu-decode         Experimental: also run B=2..4 decode QKV+Gate/QKV on iGPU (higher-TDP boards; throttles 6W N100 PL1)\n"
            "  --exact-q8-hc         Keep 80 trunk Hyper-Connection gates in exact Q8_0 (default: Q4_0 VNNI, -160 MiB RAM)\n"
            "  --moe-top-p <F>       Dynamic Top-P MoE expert routing mass (default: 1.00 = exact Top-8; experimental <1.0)\n"
            "  --moe-min-k <N>       Minimum routed experts per layer for Dynamic Top-P (default: 4)\n"
            "  --moe-spec-budget <N> Wave 9B MoE-Spec max unique experts/layer in B>=4 verify (default: 16, b=0 exact 8/8; 0=off)\n"
            "  --engram-prune        Hybrid #2 (NAEE+CASE): Engram-gated MoE pruning (0 MiB RAM, protects Hot-32 & edge layers)\n"
            "  --engram-prune-alpha <F> Layer 1 Engram gate alpha_t threshold for aggressive pruning (default: 0.55)\n"
            "  --engram-prune-cold <F>  Cold NVMe expert weight ratio threshold vs top-1 (default: 0.45)\n"
            "  --engram-prune-hot <F>   Unpinned hot RAM expert weight ratio threshold vs top-1 (default: 0.25)\n"
            "  --no-suffix           Disable Wave 9A zero-RAM suffix N-gram speculative lookup\n"
            "  --no-fr-spec          Disable Wave 9.2 FR-Spec compact draft lm_head sieve for blk.40 MTP\n"
            "  --dflash2 <path>      Wave 10: Enable DFlash2 Q4_0 block-diffusion drafter (.n100df2, disables blk.40 MTP)\n"
            "  --dflash-hook <0|1|2> Wave 10: Target hook mode (0=pre-attn mixed_x at l+1, 1=mean 4-HC, 2=stream 0)\n"
            "  --dflash-verify-b <N> Wave 11B: DFlash2 block verify width 2..8 (default: 4 on N100 for optimal ALU/DDR4 balance)\n"
            "  --load-state <name>   Wave 11A: Restore saved NVMe session snapshot (.n100state) at startup (<0.5 s!)\n"
            "  --ingest <txt|pdf>    Dynamic User-Engram: Stream document in B=256 windows (O(1) RAM) into .engram_delta\n"
            "  --precompile-qsa-kv   With --ingest: also precompile 10L QSA INT8 KV chunks into <name>.qsa_kv\n"
            "  --moe-sem-thresh <F>  2-phase MoE Router Fingerprinting fallback threshold (default: 0.34, 0=off)\n"
            "  --save-engram <path>  Output .engram_delta path for --ingest\n"
            "  --ingest-overlap <N>  Token overlap between B=256 ingest windows (default: 48, range 32..64)\n"
            "  --engram-buckets <N>  Number of 4 KiB hash buckets in .engram_delta (default: 4096 = 16 MiB)\n"
            "  --user-engram <path>  Attach dynamic .engram_delta for parallel io_uring lookup + SAM seeding\n"
            "  --user-engram-dir <d> Load a directory of *.engram_delta files (AUTO routing + live /engram switching)\n"
            "  --user-engram-gate <F> Max L2-normalized blend gate into Layer 1 PLE (default: 0.30, max: 0.30)\n"
            "  --ue-inject-chunks <N> SAM-Context Injection chunks from user_sam_tokens (default: 3, 0=off)\n"
            "  --ue-chunk-toks <N>   Token window per injected SAM-Context chunk (default: 160, 20%% pre / 80%% post)\n"
            "  --ue-max-ctx <N>      Max total injected SAM-Context token budget (default: 1024, range 128..4096)\n"
            "  --ue-min-score <F>    Min IDF relevance score to inject SAM-Context chunks (default: 4.5)\n"
            "  --ue-min-gap <N>      Min token gap between injected chunks for diversity (default: auto = chunk_toks)\n"
            "  --pdf-layout / --no-pdf-layout  Preserve multi-column PDF tables via pdftotext -layout (default: ON)\n"
            "  --probe-teal          Measure real SiLU(gate)*up channel sparsity & bottom-40%% L2 energy at exit\n"
            "  --profile-dense       Print micro-breakdown of dense_ms (prep/gemm/conv/rec/qsa) per token\n"
            "  --hot-experts <N>     Pinned hot experts/layer (default: 144; macOS: 256), auto-capped by [MEM-GUARD]\n"
            "  --threads <N>         CPU OpenMP threads (default: 3; macOS: number of P-cores)\n"
            "  --gen <N>             Max generated tokens (default: 256, or 512 in --chat)\n"
            "  --max-seq <N>         Max context length (default: 2048)\n"
            "  --temp <F>            Sampling temperature (default: 0.00 prompt / 0.60 chat)\n"
            "  --repeat-penalty <F>  Assistant repetition penalty (default: 1.00 prompt / 1.08 chat)\n",
            argv[0]);
        return 1;
    }

    const std::string model_path = argv[1];
    std::string engram_path;
    std::string dflash2_path;
    std::string load_state_arg;
    std::string ingest_path;
    std::string save_engram_path;
    std::string user_engram_path;
    std::string user_engram_dir;
    int ingest_overlap = 48;
    uint32_t engram_buckets = 4096;
    float user_engram_gate = 0.30f;
    int ue_inject_chunks = 2;
    int ue_chunk_toks = 180;
    int ue_max_ctx = 420;
    double ue_min_score = 4.5;
    int ue_min_gap = -1;
    bool pdf_layout = true;
    bool precompile_qsa_kv = false;
    float moe_sem_thresh = 0.34f;
    int dflash_hook_mode = 0;
    int dflash_verify_b = 4;
    std::string cache_path = model_path + ".hybrid25.n100cache";
    std::string prompt;
    std::string system_prompt = "You are a helpful, concise assistant. Always reply in the same language as the user.";
    bool build_cache = false, native_mode = false, chat_mode = false, json_chat = false, no_think = false;
#if DEE_OS_DARWIN
    // No Vulkan iGPU path on macOS (Metal backend is Phase 5 of docs/PORTING_APPLE_M4.md): CPU B=4 prefill.
    bool use_mtp = true, use_mtp_k2 = true, use_batch_prefill = true, use_igpu = false, use_igpu_decode = false;
#else
    bool use_mtp = true, use_mtp_k2 = true, use_batch_prefill = true, use_igpu = true, use_igpu_decode = false;
#endif
    bool use_q4_hc = true, probe_teal = false, profile_dense = false, use_suffix_spec = true, use_fr_spec_draft = true;
    bool engram_prune = false;
    float engram_prune_alpha = 0.025f, engram_prune_cold = 0.45f, engram_prune_hot = 0.25f;
    float moe_top_p = 1.00f;
    int moe_min_k = 4, moe_spec_budget = 16;
    int mtp_pos_off = 0, mtp_cap_exps = 256;
    float mtp_conf_thresh = 0.55f, mtp_k2_conf = 0.90f;
    bool gen_set = false, temp_set = false, rp_set = false, pres_set = false, think_budget_set = false;
#if DEE_OS_DARWIN
    // Apple Silicon: one compute thread per P-core (E-cores stall OpenMP barriers).
    // Default to all 256 experts hot; [MEM-GUARD] below caps it to what the
    // unified memory can hold (16 GB -> ~150, >= 24 GB -> all 256, no cold I/O).
    int hot_experts = 256, threads = n100::platform::performance_core_count(), max_gen = 256, max_seq = 2048, think_budget = 0, ue_think_budget = 48;
#else
    int hot_experts = 144, threads = 3, max_gen = 256, max_seq = 2048, think_budget = 0, ue_think_budget = 48;
#endif
    float temp = 0.0f, repeat_penalty = 1.0f, presence_penalty = 0.0f;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--engram" && i + 1 < argc)         engram_path = argv[++i];
        else if (a == "--cache" && i + 1 < argc)          cache_path = argv[++i];
        else if (a == "--build-cache")                    build_cache = true;
        else if (a == "--native")                         native_mode = true;
        else if (a == "--chat")                           chat_mode = true;
        else if (a == "--json-chat")                      { json_chat = true; chat_mode = true; }
        else if (a == "--no-think")                       no_think = true;
        else if (a == "--think-budget" && i + 1 < argc)   { think_budget = std::atoi(argv[++i]); think_budget_set = true; }
        else if (a == "--ue-think-budget" && i + 1 < argc) { ue_think_budget = std::clamp(std::atoi(argv[++i]), 0, 4096); }
        else if (a == "--mtp")                            use_mtp = true;
        else if (a == "--no-mtp")                         use_mtp = false;
        else if (a == "--sam-only")                       { use_mtp = false; use_suffix_spec = true; }
        else if (a == "--mtp-pos-off" && i + 1 < argc)    mtp_pos_off = std::atoi(argv[++i]);
        else if (a == "--mtp-conf" && i + 1 < argc)       mtp_conf_thresh = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--mtp-k2-conf" && i + 1 < argc)    { mtp_k2_conf = static_cast<float>(std::atof(argv[++i])); use_mtp_k2 = (mtp_k2_conf > 0.0f && mtp_k2_conf <= 1.0f); }
        else if (a == "--no-mtp-k2")                      use_mtp_k2 = false;
        else if (a == "--mtp-cap" && i + 1 < argc)        mtp_cap_exps = std::atoi(argv[++i]);
        else if (a == "--no-batch-prefill")               use_batch_prefill = false;
        else if (a == "--no-igpu")                        { use_igpu = false; use_igpu_decode = false; }
        else if (a == "--igpu-decode")                    use_igpu_decode = true;
        else if (a == "--exact-q8-hc")                    use_q4_hc = false;
        else if (a == "--moe-top-p" && i + 1 < argc)      moe_top_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--moe-min-k" && i + 1 < argc)      moe_min_k = std::atoi(argv[++i]);
        else if (a == "--moe-spec-budget" && i + 1 < argc) moe_spec_budget = std::atoi(argv[++i]);
        else if (a == "--engram-prune")                    engram_prune = true;
        else if (a == "--engram-prune-alpha" && i + 1 < argc) engram_prune_alpha = std::clamp(static_cast<float>(std::atof(argv[++i])), 0.0f, 1.0f);
        else if (a == "--engram-prune-cold" && i + 1 < argc)  engram_prune_cold  = std::clamp(static_cast<float>(std::atof(argv[++i])), 0.0f, 0.95f);
        else if (a == "--engram-prune-hot" && i + 1 < argc)   engram_prune_hot   = std::clamp(static_cast<float>(std::atof(argv[++i])), 0.0f, 0.95f);
        else if (a == "--no-suffix")                      use_suffix_spec = false;
        else if (a == "--no-fr-spec")                     use_fr_spec_draft = false;
        else if (a == "--dflash2" && i + 1 < argc)        { dflash2_path = argv[++i]; use_mtp = false; }
        else if (a == "--dflash-hook" && i + 1 < argc)    dflash_hook_mode = std::atoi(argv[++i]);
        else if (a == "--dflash-verify-b" && i + 1 < argc) dflash_verify_b = std::clamp(std::atoi(argv[++i]), 2, Qwen4MoeRuntime::MAX_VB);
        else if (a == "--load-state" && i + 1 < argc)      load_state_arg = argv[++i];
        else if (a == "--ingest" && i + 1 < argc)          ingest_path = argv[++i];
        else if (a == "--save-engram" && i + 1 < argc)     save_engram_path = argv[++i];
        else if (a == "--ingest-overlap" && i + 1 < argc)  ingest_overlap = std::clamp(std::atoi(argv[++i]), 32, 64);
        else if (a == "--engram-buckets" && i + 1 < argc)  engram_buckets = static_cast<uint32_t>(std::max(256, std::atoi(argv[++i])));
        else if (a == "--user-engram" && i + 1 < argc)     user_engram_path = argv[++i];
        else if (a == "--user-engram-dir" && i + 1 < argc) user_engram_dir = argv[++i];
        else if (a == "--user-engram-gate" && i + 1 < argc) user_engram_gate = std::clamp(static_cast<float>(std::atof(argv[++i])), 0.0f, 0.30f);
        else if (a == "--ue-inject-chunks" && i + 1 < argc) ue_inject_chunks = std::clamp(std::atoi(argv[++i]), 0, 8);
        else if (a == "--ue-chunk-toks" && i + 1 < argc)    ue_chunk_toks = std::clamp(std::atoi(argv[++i]), 48, 512);
        else if (a == "--ue-max-ctx" && i + 1 < argc)       ue_max_ctx = std::clamp(std::atoi(argv[++i]), 128, 4096);
        else if (a == "--ue-min-score" && i + 1 < argc)     ue_min_score = std::clamp(std::atof(argv[++i]), 0.5, 50.0);
        else if (a == "--ue-min-gap" && i + 1 < argc)       ue_min_gap = std::clamp(std::atoi(argv[++i]), 0, 4096);
        else if (a == "--pdf-layout")                       pdf_layout = true;
        else if (a == "--no-pdf-layout")                    pdf_layout = false;
        else if (a == "--precompile-qsa-kv")                precompile_qsa_kv = true;
        else if (a == "--moe-sem-thresh" && i + 1 < argc)   moe_sem_thresh = std::clamp(static_cast<float>(std::atof(argv[++i])), 0.0f, 1.0f);
        else if (a == "--probe-teal")                     probe_teal = true;
        else if (a == "--profile-dense")                  profile_dense = true;
        else if (a == "--prompt" && i + 1 < argc)         prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) {
            const std::string ppath = argv[++i];
            std::ifstream pf(ppath, std::ios::binary);
            if (!pf) { std::fprintf(stderr, "Cannot open --prompt-file: %s\n", ppath.c_str()); return 1; }
            prompt.assign(std::istreambuf_iterator<char>(pf), std::istreambuf_iterator<char>());
        }
        else if (a == "--system" && i + 1 < argc)         system_prompt = argv[++i];
        else if (a == "--hot-experts" && i + 1 < argc)    hot_experts = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc)        threads = std::atoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc)            { max_gen = std::atoi(argv[++i]); gen_set = true; }
        else if (a == "--max-seq" && i + 1 < argc)        max_seq = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc)           { temp = static_cast<float>(std::atof(argv[++i])); temp_set = true; }
        else if (a == "--repeat-penalty" && i + 1 < argc) { repeat_penalty = static_cast<float>(std::atof(argv[++i])); rp_set = true; }
        else if (a == "--presence-penalty" && i + 1 < argc) { presence_penalty = static_cast<float>(std::atof(argv[++i])); pres_set = true; }
    }
    if (native_mode) { use_mtp = false; use_batch_prefill = false; }
    if (chat_mode) {
        if (!gen_set) max_gen = 768;
        if (!temp_set) temp = 0.70f;
        if (!rp_set) repeat_penalty = 1.10f;
        if (!pres_set) presence_penalty = (temp <= 1e-4f) ? 0.0f : (temp < 0.4f ? 0.15f : 0.50f);
        if (!think_budget_set && !json_chat) think_budget = 512;
    }

    const double t0 = Qwen4MoeRuntime::now_ms();
    GgufModelFile gguf;
    gguf.open_and_parse(model_path);
    const double t_parse = Qwen4MoeRuntime::now_ms() - t0;

    if (build_cache) {
        Qwen4MoeRuntime::build_cache_from_gguf(gguf, engram_path, cache_path, 0.80f, std::max(threads, 4));
        return 0;
    }

    // Automatic [MEM-GUARD] based on available system memory (Linux MemAvailable / macOS free+inactive+purgeable)
    if (!native_mode && hot_experts > 0) {
        const double avail_mib = read_mem_available_mib();
        const double mtp_mib = use_mtp ? (55.0 + static_cast<double>(mtp_cap_exps) * 1.69) : 0.0;
        const double sam_snap_mib = (!use_mtp && use_suffix_spec) ? 180.0 : 0.0; // lazy B=3..6 dn_state_snap + batch_logits
        // Wave 7: INT8 KV (11 QSA layers incl. blk.40) + FP16 pooled idx_k + RoPE tables ~= 12.0 MiB per 1K tokens.
        const double kv_mib = (static_cast<double>(max_seq) / 1024.0) * (use_mtp ? 12.1 : 11.0);
        const double base_mib = (use_q4_hc ? 1890.0 : 2050.0) + mtp_mib + sam_snap_mib + kv_mib;
        const double per_exp_mib = (6.0 * static_cast<double>(Q35_EXPERT_A2_8L_TOTAL) +
                                    34.0 * static_cast<double>(Q35_EXPERT_H25_TOTAL)) / (1024.0 * 1024.0); // 37.44 MiB
        if (avail_mib > 0.0) {
            const double budget = avail_mib - 1100.0 - base_mib;
            const int safe_max = std::max(16, static_cast<int>(budget / per_exp_mib));
            if (hot_experts > safe_max) {
                std::fprintf(stderr, "[MEM-GUARD] MemAvailable=%.0f MiB -> capping --hot-experts %d -> %d to prevent OOM/swap.\n",
                             avail_mib, hot_experts, safe_max);
                hot_experts = safe_max;
            }
        }
        if (!use_mtp && use_suffix_spec && hot_experts > 152 && n100::platform::system_total_mib() < 20000.0) {
            std::fprintf(stderr, "[SAM-ONLY] Note: --hot-experts %d > 152; lazy B=3..6 snapshots use ~180 MiB (recommended <= 152 to avoid swap on 16 GB RAM).\n", hot_experts);
        }
    }

#if DEE_OS_DARWIN
    // macOS has no CPU affinity: tag the main thread and every OpenMP worker
    // as user-interactive compute so the scheduler keeps them on P-cores.
    n100::platform::set_compute_thread_qos();
    #pragma omp parallel num_threads(std::max(threads, 1))
    { n100::platform::set_compute_thread_qos(); }
#endif

    Qwen4MoeRuntime rt;
    rt.use_igpu_prefill = use_igpu && use_batch_prefill && !native_mode;
    rt.use_igpu_decode  = use_igpu_decode && rt.use_igpu_prefill;
    rt.use_q4_hc = use_q4_hc;
    rt.use_fr_spec_draft = use_fr_spec_draft;
    rt.dflash_hook_mode = dflash_hook_mode;
    rt.moe_top_p = moe_top_p;
    rt.moe_min_k = moe_min_k;
    rt.moe_spec_budget = moe_spec_budget;
    rt.engram_prune = engram_prune;
    rt.engram_prune_alpha = engram_prune_alpha;
    rt.engram_prune_cold_ratio = engram_prune_cold;
    rt.engram_prune_hot_ratio = engram_prune_hot;
    rt.engram_prune_min_k = moe_min_k;
    rt.probe_teal = probe_teal;
    rt.profile_dense = profile_dense;
    const std::string hot_profile_path = default_hot_profile_path();
    int hot_profile_swaps = 0;
    if (native_mode) {
        rt.load_native(gguf, engram_path, threads, max_seq);
    } else {
        rt.load_cache(gguf, engram_path, cache_path, hot_experts, threads, max_seq);
        hot_profile_swaps = apply_hot_expert_profile(rt, hot_profile_path, 32);
        if (hot_profile_swaps > 0 && !json_chat) {
            std::fprintf(stderr, "[HOT-PROFILE] Applied persistent Polish/code profile (%d delta swaps, top-32/L pinned).\n",
                         hot_profile_swaps);
        }
    }
    const std::vector<int32_t> sam_seed_tokens = use_suffix_spec ? gguf.encode(qwen4_sam_seed_corpus()) : std::vector<int32_t>{};
    const std::string cross_sam_path = default_cross_sam_path();
    CrossSessionSamCorpus cross_sam;
    if (use_suffix_spec && cross_sam.load(cross_sam_path, static_cast<uint32_t>(rt.vocab_size)) && !json_chat) {
        std::fprintf(stderr, "[CROSS-SAM] Loaded %zu cross-session SAM tokens (%.1f KiB)\n",
                     cross_sam.tokens.size(), static_cast<double>(cross_sam.tokens.size() * sizeof(int32_t)) / 1024.0);
    }
    std::vector<int32_t> active_ue_sam_tokens;

    // Shared streaming O(1)-RAM document ingest helper (used by --ingest, inbox auto-ingest, and live /ingest)
    struct IngestSummary {
        std::size_t out_bytes = 0;
        uint64_t tokens_ingested = 0;
        uint32_t n_entries = 0;
        uint32_t n_buckets = 0;
        std::size_t sam_tokens = 0;
        float avg_surprise = 0.0f;
        double elapsed_ms = 0.0;
        double rss_before = 0.0;
        double rss_after = 0.0;
    };
    auto run_ingest_document = [&](const std::string &src_path, const std::string &dst_path,
                                   IngestSummary *sum_out, std::string *err_out) -> bool {
        std::string doc_text, doc_err;
        if (!load_document_text_file(src_path, doc_text, pdf_layout, &doc_err)) {
            if (err_out) *err_out = doc_err;
            return false;
        }
        const std::vector<int32_t> doc_toks = gguf.encode(doc_text);
        if (doc_toks.empty()) {
            if (err_out) *err_out = "Empty document after text extraction: " + src_path;
            return false;
        }
        const double rss_before = read_vmrss_mib();
        std::fprintf(stderr, "[USER-ENGRAM INGEST] File=%s (%zu B -> %zu tokens) | B=256 overlap=%d | buckets=%u | VmRSS_before=%.1f MiB\n",
                     src_path.c_str(), doc_text.size(), doc_toks.size(), ingest_overlap, engram_buckets, rss_before);
        UserEngramBuilder builder(engram_buckets);
        const double ti0 = Qwen4MoeRuntime::now_ms();
        auto ingest_prog = [](int done, int total, double elapsed_ms) {
            std::fprintf(stderr, "\r[USER-ENGRAM INGEST] %d/%d tok (%.1f tok/s, %.1f s, VmRSS=%.0f MiB)%s",
                         done, total, 1000.0 * static_cast<double>(done) / std::max(elapsed_ms, 1.0),
                         elapsed_ms / 1e3, read_vmrss_mib(), (done >= total) ? "\n" : "");
            std::fflush(stderr);
        };
        rt.ingest_tokens_to_user_engram(doc_toks, builder, 256, ingest_overlap, ingest_prog);
        const double ti_ms = Qwen4MoeRuntime::now_ms() - ti0;
        const double rss_after = read_vmrss_mib();
        std::size_t out_bytes = 0;
        std::string save_err;
        std::error_code ec;
        const auto parent_dir = std::filesystem::path(dst_path).parent_path();
        if (!parent_dir.empty()) std::filesystem::create_directories(parent_dir, ec);
        if (!builder.save_atomic(dst_path, static_cast<uint32_t>(ingest_overlap), &out_bytes, &save_err)) {
            if (err_out) *err_out = save_err;
            return false;
        }
        if (sum_out) {
            sum_out->out_bytes = out_bytes;
            sum_out->tokens_ingested = builder.tokens_ingested();
            sum_out->n_entries = builder.n_entries();
            sum_out->n_buckets = builder.n_buckets();
            sum_out->sam_tokens = builder.sam_size();
            sum_out->avg_surprise = builder.avg_surprise();
            sum_out->elapsed_ms = ti_ms;
            sum_out->rss_before = rss_before;
            sum_out->rss_after = rss_after;
        }
        return true;
    };

    // Dynamic User-Engram: Streaming O(1)-RAM document ingest mode (--ingest -> --save-engram)
    if (!ingest_path.empty()) {
        if (save_engram_path.empty()) save_engram_path = ingest_path + ".engram_delta";
        IngestSummary isum{};
        std::string ierr;
        if (!run_ingest_document(ingest_path, save_engram_path, &isum, &ierr)) {
            std::fprintf(stderr, "[INGEST-ERR] %s\n", ierr.c_str());
            return 1;
        }
        std::printf("[USER-ENGRAM SAVED] path=%s | size=%.2f MiB | tokens=%llu | entries=%u/%u | sam_tokens=%zu | avg_surprise=%.3f | time=%.2f s (%.1f tok/s) | VmRSS=%.1f -> %.1f MiB\n",
                    save_engram_path.c_str(), static_cast<double>(isum.out_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(isum.tokens_ingested),
                    isum.n_entries, isum.n_buckets, isum.sam_tokens,
                    isum.avg_surprise, isum.elapsed_ms / 1e3,
                    1000.0 * static_cast<double>(isum.tokens_ingested) / std::max(isum.elapsed_ms, 1.0),
                    isum.rss_before, isum.rss_after);
        if (precompile_qsa_kv && !native_mode) {
            std::string doc_text, doc_err;
            if (load_document_text_file(ingest_path, doc_text, pdf_layout, &doc_err)) {
                const auto doc_toks = gguf.encode(doc_text);
                const std::string qsa_path = qsa_kv_companion_path(save_engram_path);
                const std::string fp_path  = moe_fp_companion_path(save_engram_path);
                const std::string doc_stem = std::filesystem::path(save_engram_path).stem().string();
                const int win = std::max(64, ue_chunk_toks);
                const int n_tot = static_cast<int>(doc_toks.size());
                int n_chunks = 0;
                MoeFpIndex fp_idx;
                std::error_code ec_rm;
                std::filesystem::remove(qsa_path, ec_rm);
                const double tq0 = Qwen4MoeRuntime::now_ms();
                // Prime chat prefix (system + single USER-ENGRAM header) once so precompiled QSA KV
                // avoids pos=0 attention-sink distortion and matches Exp #11D Fast Path layout identically.
                std::string chat_pre;
                if (!system_prompt.empty()) chat_pre += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
                chat_pre += "[USER-ENGRAM MEMORY]\n";
                const auto pre_toks = gguf.encode(chat_pre);
                const int pre_len = static_cast<int>(pre_toks.size());
                rt.reset_state();
                if (pre_len > 0 && pre_len + win + 64 < Qwen4MoeRuntime::QSA_TOP_K) {
                    rt.prefill_tokens(pre_toks.data(), pre_len, 0, false, nullptr);
                }
                if (rt.dn_state_snap[0].size() != rt.dn_state.size()) {
                    rt.dn_state_snap[0] = AlignedBuffer<uint16_t>(rt.dn_state.size(), false);
                    rt.dn_conv_state_snap[0] = AlignedBuffer<float>(rt.dn_conv_state.size(), false);
                }
                std::memcpy(rt.dn_state_snap[0].data(), rt.dn_state.data(), rt.dn_state.byte_size());
                std::memcpy(rt.dn_conv_state_snap[0].data(), rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());
                std::vector<float> pre_ple_conv(rt.ple_conv_state.data(), rt.ple_conv_state.data() + rt.ple_conv_state.size());
                for (int off = 0; off < n_tot; off += win) {
                    const int len = std::min(win, n_tot - off);
                    std::string body = "[Source: " + doc_stem + "]\n";
                    for (int j = 0; j < len; ++j) body += gguf.decode_token(doc_toks[static_cast<std::size_t>(off + j)]);
                    const std::string wrapped = "\n---\n[DOCUMENT: " + doc_stem + "]\n" + body + "\n";
                    const auto ctoks = gguf.encode(wrapped);
                    if (ctoks.empty() || pre_len + static_cast<int>(ctoks.size()) > Qwen4MoeRuntime::QSA_TOP_K) continue;
                    std::memcpy(rt.dn_state.data(), rt.dn_state_snap[0].data(), rt.dn_state.byte_size());
                    std::memcpy(rt.dn_conv_state.data(), rt.dn_conv_state_snap[0].data(), rt.dn_conv_state.byte_size());
                    std::memcpy(rt.ple_conv_state.data(), pre_ple_conv.data(), pre_ple_conv.size() * sizeof(float));
                    for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) rt.layers[static_cast<std::size_t>(l)].exp_profile_hits.fill(0);
                    rt.prefill_tokens(ctoks.data(), static_cast<int>(ctoks.size()), pre_len, false, nullptr);
                    std::array<std::array<uint32_t, 256>, 40> lhits{};
                    for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) lhits[static_cast<std::size_t>(l)] = rt.layers[static_cast<std::size_t>(l)].exp_profile_hits;
                    MoeFpRecord frec{};
                    frec.start_tok = off;
                    frec.end_tok   = off + len;
                    const MoeFpSig fsig = moe_fp_build_signature(lhits, static_cast<int>(ctoks.size()));
                    std::memcpy(frec.top_ids, fsig.data(), MOE_FP_SIG_BYTES);
                    fp_idx.records.push_back(frec);

                    const uint64_t key = qsa_kv_hash_key(wrapped);
                    const auto blk = qsa_kv_extract_pre_rope(rt, pre_len, static_cast<int>(ctoks.size()), key);
                    if (qsa_kv_append_chunk(qsa_path, blk, static_cast<uint32_t>(rt.vocab_size))) ++n_chunks;
                }
                fp_idx.save_atomic(fp_path);
                std::error_code ec;
                const double qmib = static_cast<double>(std::filesystem::file_size(qsa_path, ec)) / (1024.0 * 1024.0);
                std::printf("[QSA-KV+MOE-FP PRECOMPILE] path=%s | chunks=%d | qsa=%.2f MiB | fp=%.1f KiB | time=%.1f s\n",
                            qsa_path.c_str(), n_chunks, qmib,
                            static_cast<double>(fp_idx.records.size() * sizeof(MoeFpRecord)) / 1024.0,
                            (Qwen4MoeRuntime::now_ms() - tq0) / 1e3);
            }
        }
        return 0;
    }

    UserEngramLibrary ue_lib;
    UserEngramInjectResult last_ue_inj{};
    int last_qsa_splice_hits = 0;
    int last_qsa_splice_total = 0;
    double last_qsa_splice_ms = 0.0;
    int last_qsa_lazy_saved = 0;
    float last_moe_sem_score = 0.0f;
    auto decode_tok_fn = [&](int32_t id) { return gguf.decode_token(id); };

    auto sync_active_user_engram = [&](int target_idx) {
        if (target_idx == ue_lib.active_io_idx) return;
        if (target_idx < 0 || static_cast<std::size_t>(target_idx) >= ue_lib.entries().size()) {
            rt.disable_user_engram();
            ue_lib.active_io_idx = -1;
            return;
        }
        std::string ue_err;
        if (rt.enable_user_engram(ue_lib.entries()[static_cast<std::size_t>(target_idx)].path, user_engram_gate, &ue_err)) {
            ue_lib.active_io_idx = target_idx;
        } else {
            std::fprintf(stderr, "[WARN] %s\n", ue_err.c_str());
        }
    };

    if (!user_engram_dir.empty()) {
        std::string dpath = expand_and_unquote_path(user_engram_dir);
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(dpath) / "inbox", ec);
        // Zero-friction inbox auto-ingest: compile any new .pdf/.txt/.md dropped into <dir>/inbox/
        const auto inbox_files = scan_inbox_documents(dpath);
        if (!inbox_files.empty()) {
            int n_inbox_ok = 0;
            for (const std::string &src_file : inbox_files) {
                const std::string stem = sanitize_engram_stem(std::filesystem::path(src_file).stem().string());
                const std::string dst_file = (std::filesystem::path(dpath) / (stem + ".engram_delta")).string();
                IngestSummary isum{};
                std::string ierr;
                if (run_ingest_document(src_file, dst_file, &isum, &ierr)) {
                    std::string arch_path, aerr;
                    archive_inbox_document(src_file, (std::filesystem::path(dpath) / "inbox").string(), &arch_path, &aerr);
                    ++n_inbox_ok;
                    if (!json_chat) {
                        std::fprintf(stderr, "[USER-ENGRAM-INBOX] Compiled %s -> %s.engram_delta (%.2f MiB, %zu SAM tok, %.1f s)\n",
                                     std::filesystem::path(src_file).filename().c_str(), stem.c_str(),
                                     static_cast<double>(isum.out_bytes) / (1024.0 * 1024.0),
                                     isum.sam_tokens, isum.elapsed_ms / 1e3);
                    }
                } else {
                    std::fprintf(stderr, "[USER-ENGRAM-INBOX WARN] %s: %s\n", src_file.c_str(), ierr.c_str());
                }
            }
            if (n_inbox_ok > 0) rt.reset_state();
        }
        const int n_dir = ue_lib.scan_directory(dpath, decode_tok_fn);
        if (!json_chat) {
            std::fprintf(stderr, "[USER-ENGRAM-DIR] Scanned %s -> %d .engram_delta file(s) (mode=AUTO, min_score=%.1f)\n",
                         dpath.c_str(), n_dir, ue_min_score);
        }
    }
    if (!user_engram_path.empty()) {
        std::string ue_err;
        const int idx = ue_lib.add_file(user_engram_path, decode_tok_fn, &ue_err);
        if (idx < 0) {
            std::fprintf(stderr, "[WARN] %s\n", ue_err.c_str());
        } else {
            ue_lib.pinned_idx = idx;
            ue_lib.mode = UserEngramLibMode::PINNED;
            sync_active_user_engram(idx);
            if (!json_chat && rt.user_engram_enabled) {
                std::fprintf(stderr, "[USER-ENGRAM] Loaded %s (%.2f MiB, %u/%u entries, %zu SAM tok, gate<=%.2f, ctx-inject=%dx%dt<=%dt min_score=%.1f, %s)\n",
                             user_engram_path.c_str(),
                             static_cast<double>(rt.user_engram_io.file_bytes) / (1024.0 * 1024.0),
                             rt.user_engram_io.hdr.n_entries, rt.user_engram_io.hdr.n_buckets,
                             rt.user_engram_io.sam_tokens.size(), rt.user_engram_io.max_gate,
                             ue_inject_chunks, ue_chunk_toks, ue_max_ctx, ue_min_score,
                             (rt.user_engram_io.io && rt.user_engram_io.io->using_io_uring) ? "io_uring O_DIRECT" : "pread O_DIRECT");
            }
        }
    } else if (!ue_lib.empty()) {
        // Pre-open the first document so io_uring is warm immediately (AUTO will switch on demand in < 1 ms)
        sync_active_user_engram(0);
    }
    rt.build_1bit_lm_sieve(std::max(threads, 4));
    rt.mtp_pos_offset = mtp_pos_off;
    bool mtp_active = false;
    bool dflash2_active = false;
    bool sam_only_active = false;
    if (!dflash2_path.empty() && !native_mode) {
        dflash2_active = rt.enable_dflash2(dflash2_path);
        if (!dflash2_active) {
            std::fprintf(stderr, "[WARN] Cannot open DFlash2 file: %s\n", dflash2_path.c_str());
        }
    } else if (use_mtp && !native_mode) {
        mtp_active = rt.enable_mtp(mtp_cap_exps);
    } else if (use_suffix_spec && !native_mode) {
        sam_only_active = true;
        rt.ensure_batch_verify_buffers(1);
    }
    const double t_load = Qwen4MoeRuntime::now_ms() - t0;

    const bool use_ansi = chat_mode && !json_chat && (::isatty(STDOUT_FILENO) != 0);
    const n100_tui::Palette pal = n100_tui::Palette::create(use_ansi);

    if (json_chat) {
        std::printf("{\"type\":\"ready\",\"startup_s\":%.2f,\"rss_mib\":%.1f,\"threads\":%d,\"engram\":%s,\"io_uring\":%s,\"igpu\":%s,\"igpu_name\":\"%s\",\"hot_experts\":%d,\"max_seq\":%d,\"mtp\":%s,\"mtp_k2\":%s,\"no_think\":%s}\n",
                    t_load / 1e3, read_vmrss_mib(), threads,
                    rt.engram_enabled ? "true" : "false",
                    (!native_mode && rt.cold_io && rt.cold_io->using_io_uring) ? "true" : "false",
                    rt.igpu_prefill.ready ? "true" : "false",
                    json_escape(rt.igpu_prefill.device_name).c_str(),
                    rt.hot_experts_per_layer, max_seq,
                    mtp_active ? "true" : "false",
                    (mtp_active && use_mtp_k2) ? "true" : "false",
                    no_think ? "true" : "false");
        std::fflush(stdout);
    } else if (chat_mode && use_ansi) {
        const double rss_gib = read_vmrss_mib() / 1024.0;
        const double tc0 = read_cpu_temp_c();
        std::printf("\033]0;Qwen4-57B Studio — Intel N100\007");
        std::printf("\n%s╭─ %sQwen4-35B-A3B%s %s(57B + 20.5B Engram)%s %s─────────────────────────────────────────╮%s\n",
                    pal.border, pal.hdr, pal.rst, pal.accent, pal.rst, pal.border, pal.rst);
        std::printf("%s│%s  %sEngine%s  Intel N100 • %dT • %s • %s\n",
                    pal.border, pal.rst, pal.think, pal.rst, threads,
                    (use_batch_prefill && rt.igpu_prefill.ready) ? "iGPU Vulkan B=256" : "CPU B=4",
                    (!native_mode && rt.cold_io && rt.cold_io->using_io_uring) ? "io_uring O_DIRECT" : "pread");
        std::printf("%s│%s  %sMemory%s  Start %s%.1f s%s • RAM %s%.2f GiB%s • Context %s%dK%s (INT8 KV)",
                    pal.border, pal.rst, pal.think, pal.rst,
                    pal.ok, t_load / 1e3, pal.rst,
                    pal.hdr, rss_gib, pal.rst,
                    pal.accent, max_seq / 1024, pal.rst);
        if (tc0 > 0.0) std::printf(" • CPU %.0f°C", tc0);
        std::printf("\n");
        std::printf("%s│%s  %sMode%s    %s%s%s • MoE Top-P %.2f • Temp %.2f • ",
                    pal.border, pal.rst, pal.think, pal.rst,
                    pal.asst,
                    dflash2_active ? "DFlash2 Q4_0 + SAM-First"
                                   : (mtp_active ? "MTP blk.40 + SAM-First + FR-Spec"
                                                 : (sam_only_active ? "SAM-Only (No MTP, MoE-Spec)" : "Standard B=1")),
                    pal.rst, rt.moe_top_p, temp);
        if (no_think) std::printf("Think OFF\n");
        else          std::printf("Think limit %d\n", think_budget);
        if (!ue_lib.empty()) {
            const char *mstr = (ue_lib.mode == UserEngramLibMode::AUTO) ? "AUTO"
                             : (ue_lib.mode == UserEngramLibMode::PINNED ? "PINNED" : "OFF");
            std::printf("%s│%s  %sU-Engram%s %zu doc(s) (%s, active: %s, gate<=%.2f, %s)\n",
                        pal.border, pal.rst, pal.think, pal.rst,
                        ue_lib.entries().size(), mstr, ue_lib.active_name().c_str(),
                        user_engram_gate,
                        (rt.user_engram_enabled && rt.user_engram_io.io && rt.user_engram_io.io->using_io_uring) ? "io_uring" : "pread");
        }
        std::printf("%s╰───────────────────────────────────────────────────────────────────────────────╯%s\n",
                    pal.border, pal.rst);
        std::fflush(stdout);
    } else {
        std::printf("====================================================================================================\n");
        std::printf("QWEN4-35B-A3B (57B Total w/ Engram) ON INTEL N100 | Mode: %s\n",
                    native_mode ? "NATIVE GGUF"
                                : (rt.cache.hdr.version >= 2 ? "SSD CACHE v2 TIERED (6L A2-8L edges + 34L HYBRID_25B, SQ a=0.80)"
                                                             : "SSD CACHE v1 HYBRID_25B (SmoothQuant a=0.80 + FWHT-256)"));
        std::printf("  Startup: %.2f s (GGUF %.2f s + load %.2f s) | VmRSS: %.1f MiB | Threads: %d\n",
                    t_load / 1e3, t_parse / 1e3, (t_load - t_parse) / 1e3, read_vmrss_mib(), threads);
        std::printf("  Engram 20.5B N-Gram: %s (%s, 0 B RAM!) | 4-Branch HC: %s\n",
                    rt.engram_enabled ? "ACTIVE" : "OFF",
                    rt.engram_enabled ? (rt.engram_io.io->using_io_uring ? "io_uring + O_DIRECT" : "pread + O_DIRECT") : "disabled",
                    rt.use_exact_q8_hc ? (rt.use_q4_hc ? "Q4_0 VNNI (1-Team F16C, -160 MiB)" : "Exact Q8_0 VNNI (1-Team F16C)") : "A2-8L");
        if (!native_mode) {
            std::size_t hot_b = 0;
            for (int l = 0; l < Qwen4MoeRuntime::N_LAYERS; ++l) hot_b += static_cast<std::size_t>(rt.hot_experts_per_layer) * rt.cache.layer_expert_bytes(l);
            std::printf("  Hot RAM Experts: %d/256 per layer (%.2f GiB) | Cold NVMe: %s\n",
                        rt.hot_experts_per_layer, static_cast<double>(hot_b) / (1024.0 * 1024.0 * 1024.0),
                        rt.cold_io->using_io_uring ? "io_uring + O_DIRECT" : "pread + O_DIRECT");
        }
        if (rt.lm_1bit_sieve_draft.loaded) {
            std::printf("  lm_head: Full-Rank 1-Bit FWHT-256 Sieve (%.1f MiB -> Top-%d | FR-Spec Draft %.1f MiB %dk -> Top-256) | 30L DeltaNet FP16 + 10L QSA INT8 KV (max_seq=%d, ~%.0f MiB)\n",
                        static_cast<double>(rt.lm_1bit_sieve.packed.size()) / (1024.0 * 1024.0), rt.sieve_k_cand,
                        static_cast<double>(rt.lm_1bit_sieve_draft.packed.size()) / (1024.0 * 1024.0),
                        (rt.lm_1bit_sieve_draft.n_active + 500) / 1000,
                        max_seq, (static_cast<double>(max_seq) / 1024.0) * (use_mtp ? 12.1 : 11.0));
        } else {
            std::printf("  lm_head: Full-Rank 1-Bit FWHT-256 Sieve (%.1f MiB -> Exact Q8_0 Top-%d) | 30L DeltaNet FP16 + 10L QSA INT8 KV (max_seq=%d, ~%.0f MiB)\n",
                        static_cast<double>(rt.lm_1bit_sieve.packed.size()) / (1024.0 * 1024.0),
                        rt.sieve_k_cand, max_seq, (static_cast<double>(max_seq) / 1024.0) * (use_mtp ? 12.1 : 11.0));
        }
        std::printf("  Wave 10 : Prefill=%s%s | ",
                    use_batch_prefill ? (rt.igpu_prefill.ready ? "Zero-Copy iGPU Vulkan B=256 (" : "CPU Batched B=4") : "Sequential B=1",
                    (use_batch_prefill && rt.igpu_prefill.ready) ? (rt.igpu_prefill.device_name + ")").c_str() : "");
        if (dflash2_active) {
            std::printf("DFlash2 Q4_0=ACTIVE (B=%d, hook=%d, suffix=%s, MoE-Spec=%d)",
                        dflash_verify_b, rt.dflash_hook_mode, use_suffix_spec ? "ON" : "OFF", rt.moe_spec_budget);
        } else if (sam_only_active) {
            std::printf("MTP blk.40=OFF | SAM-Only=ACTIVE (B=3..6, min_suf=2, MoE-Spec=%d)", rt.moe_spec_budget);
        } else {
            std::printf("MTP blk.40=%s", mtp_active ? (use_mtp_k2 ? "ACTIVE (Adaptive B=2..6" : "ACTIVE (Lossless B=2..6") : "OFF");
            if (mtp_active) {
                std::printf(", conf>=%.2f", mtp_conf_thresh);
                if (use_mtp_k2) std::printf(", k2>=%.2f", mtp_k2_conf);
                std::printf(", suffix=%s, MoE-Spec=%d)", use_suffix_spec ? "ON" : "OFF", rt.moe_spec_budget);
            }
        }
        std::printf(" | MoE Top-P=%.2f (min_k=%d) | L1D-Fused DeltaNet\n", rt.moe_top_p, rt.moe_min_k);
        std::printf("====================================================================================================\n");
    }

    std::signal(SIGUSR1, handle_sigusr1);
    const int32_t im_end_id = gguf.token_to_id.count("<|im_end|>") ? gguf.token_to_id.at("<|im_end|>") : gguf.eos_id;
    const int32_t think_end_id = gguf.token_to_id.count("</think>") ? gguf.token_to_id.at("</think>") : -1;
    std::mt19937 rng(42);

    const char *C_RST  = pal.rst;
    const char *C_DIM  = pal.think;
    const char *C_CYAN = pal.user;
    const char *C_GRN  = pal.asst;
    const char *C_YLW  = pal.warn;
    const char *C_RED  = pal.err;

    int think_view = no_think ? 0 : 1; // 0=off (no_think), 1=dim (gray), 2=hide (counter only)
    StatsMode stats_mode = StatsMode::COMPACT;
    constexpr std::size_t PENALTY_WINDOW = 256;
    std::vector<int32_t> assistant_history;
    std::string last_answer_text;

    if (chat_mode && !json_chat) {
        std::signal(SIGINT, handle_sigint_chat);
    }

    auto run_turn = [&](const std::vector<int32_t> &in_toks, int &pos, bool stream_out,
                        PrefillSurpriseSlice *surprise_slice = nullptr,
                        const std::function<void()> &on_after_prefill = nullptr,
                        bool prefill_already_done = false,
                        double prefill_done_ms = 0.0) {
        g_stop_gen = 0;
        g_in_gen = 1;
        last_answer_text.clear();
        const double tp0 = Qwen4MoeRuntime::now_ms();
        const int n_in = prefill_already_done
            ? static_cast<int>(in_toks.size())
            : std::min<int>(static_cast<int>(in_toks.size()), std::max(0, max_seq - 1 - pos));
        const bool show_pref_prog = (!prefill_already_done && n_in >= (chat_mode && use_ansi ? 48 : 256));
        const bool has_ue_ctx = (last_ue_inj.num_chunks > 0);
        if (!prefill_already_done && use_batch_prefill && !native_mode) {
            if (show_pref_prog && chat_mode && use_ansi && !json_chat) {
                const std::string bar0 = n100_tui::make_bar(0.0, 16);
                std::fprintf(stderr, "\r\033[38;2;96;165;250m  %s [%s]\033[0m \033[38;2;125;133;144m0/%d tok...\033[0m",
                             has_ue_ctx ? "Reading document + prompt" : "Processing prompt", bar0.c_str(), n_in);
                std::fflush(stderr);
            }
            auto prog = [](int done, int total, double elapsed_ms) {
                if (total >= 256 && ((done % 64 == 0) || done >= total)) {
                    std::fprintf(stderr, "\r[PREFILL] %d/%d tok (%.1f tok/s, %.1f s)%s",
                                 done, total, 1000.0 * static_cast<double>(done) / std::max(elapsed_ms, 1.0),
                                 elapsed_ms / 1e3, (done >= total) ? "\n" : "");
                    std::fflush(stderr);
                }
            };
            auto prog_tui = [](int done, int total, double elapsed_ms) {
                if ((done % 64 == 0) || done >= total) {
                    if (done >= total) {
                        std::fprintf(stderr, "\r\033[K");
                    } else {
                        const double pct = 100.0 * static_cast<double>(done) / std::max(1, total);
                        const double tps = 1000.0 * static_cast<double>(done) / std::max(elapsed_ms, 1.0);
                        const std::string bar = n100_tui::make_bar(pct, 16);
                        std::fprintf(stderr, "\r\033[38;2;96;165;250m  Processing [%s]\033[0m \033[38;2;125;133;144m%d/%d tok • %.1f tok/s\033[0m",
                                     bar.c_str(), done, total, tps);
                    }
                    std::fflush(stderr);
                }
            };
            auto prog_json = [](int done, int total, double elapsed_ms) {
                if ((done % 32 == 0) || done >= total) {
                    std::printf("{\"type\":\"prefill\",\"done\":%d,\"total\":%d,\"tok_s\":%.1f}\n",
                                done, total, 1000.0 * static_cast<double>(done) / std::max(elapsed_ms, 1.0));
                    std::fflush(stdout);
                }
            };
            rt.prefill_tokens(in_toks.data(), n_in, pos, true,
                              json_chat ? +prog_json : (show_pref_prog ? ((chat_mode && use_ansi) ? +prog_tui : +prog) : nullptr),
                              surprise_slice);
            pos += n_in;
        } else if (!prefill_already_done) {
            for (int i = 0; i < n_in; ++i) {
                const bool last = (i + 1 == n_in);
                rt.forward_token(in_toks[static_cast<std::size_t>(i)], pos++, last);
                if (show_pref_prog && (((i + 1) % 64 == 0) || last)) {
                    const double el = Qwen4MoeRuntime::now_ms() - tp0;
                    std::fprintf(stderr, "\r[PREFILL] %d/%d tok (%.1f tok/s, %.1f s)%s",
                                 i + 1, n_in, 1000.0 * static_cast<double>(i + 1) / std::max(el, 1.0),
                                 el / 1e3, last ? "\n" : "");
                    std::fflush(stderr);
                }
            }
        }
        const double pref_ms = prefill_already_done ? prefill_done_ms : (Qwen4MoeRuntime::now_ms() - tp0);
        if (on_after_prefill) on_after_prefill();

        std::vector<double> step_ms_per_tok;
        double sum_dense = 0, sum_hc = 0, sum_ple = 0, sum_moe = 0, sum_io = 0, sum_lm = 0, sum_mtp = 0;
        double sum_d_prep = 0, sum_d_gemm = 0, sum_d_conv = 0, sum_d_rec = 0, sum_d_qsa = 0;
        double total_dec_wall_ms = 0.0;
        int tot_hits = 0, tot_cold = 0, tot_active_exp = 0, tot_trunk_toks = 0;
        int tot_ue_hits = 0, tot_ue_tries = 0;
        double sum_ue_io_ms = 0.0;
        double sum_ep_alpha = 0.0;
        int tot_ep_alpha_cnt = 0, tot_ep_cold = 0, tot_ep_hot = 0;
        int mtp_accepts = 0, mtp_tries = 0, mtp_skipped = 0;
        int mtp_k2_accepts = 0, mtp_k2_tries = 0;
        int suf_accepts = 0, suf_tries = 0;
        int df_blocks = 0, df_accepts = 0, df_tries = 0;
        double sum_df_ms = 0.0;

        bool in_think = (!no_think);
        int think_tok_cnt = 0;
        n100_tui::ThinkBlockPrinter think_printer(pal);
        n100_tui::StreamingMarkdownPrinter md_printer(pal);

        std::vector<int32_t> turn_gen_tokens;
        turn_gen_tokens.reserve(static_cast<std::size_t>(std::min(max_gen, 512)));
        auto emit_piece = [&](int32_t tok) {
            std::string piece = gguf.decode_token(tok);
            if (tok != im_end_id && tok != gguf.eos_id) turn_gen_tokens.push_back(tok);
            assistant_history.push_back(tok);
            if (assistant_history.size() > PENALTY_WINDOW) assistant_history.erase(assistant_history.begin());

            if (json_chat) {
                if (!(no_think && (piece == "<think>" || piece == "</think>"))) {
                    std::printf("{\"type\":\"tok\",\"text\":\"%s\"}\n", json_escape(piece).c_str());
                    std::fflush(stdout);
                }
                return;
            }
            if (!stream_out) return;

            // Plain non-interactive (--prompt) keeps raw stdout unchanged for scripts & benchmarks
            if (!chat_mode) {
                if (!(no_think && (piece == "<think>" || piece == "</think>"))) {
                    std::printf("%s", piece.c_str());
                    std::fflush(stdout);
                }
                return;
            }

            // Interactive --chat formatting: modern framed <think> + live Markdown ANSI rendering
            if (in_think) {
                const std::size_t end_pos = piece.find("</think>");
                if (end_pos != std::string::npos) {
                    const std::string before = piece.substr(0, end_pos);
                    const std::string after  = piece.substr(end_pos + 8);
                    if (think_view == 1 && !before.empty()) think_printer.push(before, think_view);
                    think_printer.finish(think_view);
                    in_think = false;
                    std::printf("%s● Qwen4-57B%s\n", pal.asst, pal.rst);
                    std::fflush(stdout);
                    if (!after.empty()) {
                        md_printer.push(after);
                        last_answer_text += after;
                    }
                    return;
                }
                if (piece == "<think>") return;
                ++think_tok_cnt;
                think_printer.push(piece, think_view);
                return;
            }

            if (piece == "<think>" || piece == "</think>") return;
            md_printer.push(piece);
            last_answer_text += piece;
        };

        int32_t next_tok = sample_token(rt.logits.data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
        int gen = 0;
        const int eff_think_budget = (last_ue_inj.num_chunks > 0 && ue_think_budget > 0)
                                         ? (think_budget > 0 ? std::min(think_budget, ue_think_budget) : ue_think_budget)
                                         : think_budget;
        const std::vector<int32_t> forced_think_close_seq = [&]() {
            std::vector<int32_t> seq;
            if (think_end_id >= 0) {
                auto bridge = gguf.encode("\n\nLet's write the complete solution now.\n");
                seq.insert(seq.end(), bridge.begin(), bridge.end());
                seq.push_back(think_end_id);
                auto nl = gguf.encode("\n");
                seq.insert(seq.end(), nl.begin(), nl.end());
            }
            return seq;
        }();
        bool forced_close_active = false;
        std::size_t forced_close_idx = 0;

        if (!mtp_active && !dflash2_active && !sam_only_active) {
            while (gen < max_gen && pos < max_seq - 1 && !g_stop_gen) {
                if (next_tok == im_end_id || next_tok == gguf.eos_id) break;
                if (!forced_close_active && eff_think_budget > 0 && in_think &&
                    think_tok_cnt >= eff_think_budget && !forced_think_close_seq.empty() && next_tok != think_end_id) {
                    forced_close_active = true;
                    forced_close_idx = 1;
                    next_tok = forced_think_close_seq[0];
                }
                emit_piece(next_tok);
                ++gen;
                if (gen >= max_gen || pos >= max_seq - 1) break;

                auto st = rt.forward_token(next_tok, pos++, true);
                step_ms_per_tok.push_back(st.total_ms);
                total_dec_wall_ms += st.total_ms;
                sum_dense += st.dense_ms; sum_hc += st.hc_ms; sum_ple += st.ple_ms;
                sum_moe += st.moe_cpu_ms; sum_io += st.io_wait_ms; sum_lm += st.lm_head_ms;
                tot_hits += st.hot_expert_hits; tot_cold += st.cold_expert_reads;
                tot_active_exp += st.active_experts; tot_trunk_toks += 1;
                tot_ue_hits += st.user_engram_hits; tot_ue_tries += st.user_engram_tries; sum_ue_io_ms += st.user_engram_io_ms;
                sum_ep_alpha += st.sum_engram_alpha; tot_ep_alpha_cnt += st.engram_alpha_cnt;
                tot_ep_cold += st.engram_pruned_cold; tot_ep_hot += st.engram_pruned_hot;
                if (forced_close_active) {
                    if (forced_close_idx < forced_think_close_seq.size()) {
                        next_tok = forced_think_close_seq[forced_close_idx++];
                    } else {
                        forced_close_active = false;
                        next_tok = sample_token(rt.logits.data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
                    }
                } else {
                    next_tok = sample_token(rt.logits.data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
                }
            }
        } else {
            // Wave 5.2/5.3: Adaptive Confidence-Gated Lossless MTP blk.40 (B=1 skip / B=2 / Chained K=2 B=3)!
            auto draft_sample_and_conf = [&](const float *d_logits, const std::vector<int32_t> &rec,
                                             std::vector<std::pair<int32_t, float>> &q_out, float &p_conf_out) -> int32_t {
                q_out.clear();
                if (temp <= 1e-4f) {
                    const int32_t dt = sample_token(d_logits, rt.vocab_size, 0.0f, 1, 1.0f, repeat_penalty, presence_penalty, rec, rng);
                    if (mtp_conf_thresh > 0.0f || use_mtp_k2) {
                        const float mx = d_logits[static_cast<std::size_t>(dt)];
                        float denom = 0.0f;
                        for (int i = 0; i < rt.vocab_size; ++i) {
                            const float v = d_logits[static_cast<std::size_t>(i)];
                            if (v > -1e8f && (v - mx) > -18.0f) denom += std::exp(v - mx);
                        }
                        p_conf_out = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
                    } else {
                        p_conf_out = 1.0f;
                    }
                    return dt;
                }
                build_top_kp_dist(d_logits, rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, rec, q_out);
                const int32_t dt = sample_from_dist(q_out, rng);
                p_conf_out = lookup_prob(q_out, dt);
                return dt;
            };

            auto verify_draft_tok = [&](const float *t_logits, int32_t d_tok,
                                        const std::vector<std::pair<int32_t, float>> &q_dist,
                                        const std::vector<int32_t> &rec, int32_t &true_tok_out) -> bool {
                if (temp <= 1e-4f) {
                    true_tok_out = sample_token(t_logits, rt.vocab_size, 0.0f, 1, 1.0f, repeat_penalty, presence_penalty, rec, rng);
                    return (true_tok_out == d_tok);
                }
                std::vector<std::pair<int32_t, float>> p_dist;
                build_top_kp_dist(t_logits, rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, rec, p_dist);
                const float p_d = lookup_prob(p_dist, d_tok);
                const float q_d = std::max(lookup_prob(q_dist, d_tok), 1e-12f);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                if (p_d > 0.0f && u(rng) <= std::min(1.0f, p_d / q_d)) {
                    true_tok_out = d_tok;
                    return true;
                }
                std::vector<std::pair<int32_t, float>> res_dist;
                float rsum = 0.0f;
                for (const auto &kv : p_dist) {
                    const float diff = std::max(0.0f, kv.second - lookup_prob(q_dist, kv.first));
                    if (diff > 0.0f) { res_dist.push_back({kv.first, diff}); rsum += diff; }
                }
                if (rsum > 1e-9f) {
                    for (auto &kv : res_dist) kv.second /= rsum;
                    true_tok_out = sample_from_dist(res_dist, rng);
                } else {
                    true_tok_out = sample_from_dist(p_dist, rng);
                }
                return false;
            };

            // Dynamic catch-up queue for blk.40 MTP: handles arbitrary consecutive SAM-First Bypass steps cleanly!
            std::vector<std::vector<float>> h_catchup_vec;
            std::vector<int32_t> tok_catchup_vec;
            int pos_catchup_start = -1;
            auto push_catchup = [&](int p_item, const float *h_ptr, int32_t tok_id) {
                if (tok_catchup_vec.empty()) pos_catchup_start = p_item;
                std::vector<float> hv(Qwen4MoeRuntime::HC_DIM);
                std::memcpy(hv.data(), h_ptr, Qwen4MoeRuntime::HC_DIM * sizeof(float));
                h_catchup_vec.push_back(std::move(hv));
                tok_catchup_vec.push_back(tok_id);
            };

            while (gen < max_gen && pos < max_seq - 1 && !g_stop_gen) {
                if (next_tok == im_end_id || next_tok == gguf.eos_id) break;
                if (!forced_close_active && eff_think_budget > 0 && in_think &&
                    think_tok_cnt >= eff_think_budget && !forced_think_close_seq.empty() && next_tok != think_end_id) {
                    forced_close_active = true;
                    forced_close_idx = 1;
                    next_tok = forced_think_close_seq[0];
                }
                emit_piece(next_tok);
                ++gen;
                if (gen >= max_gen || pos >= max_seq - 1) break;

                if (forced_close_active || pos + 1 >= max_seq - 1 || gen + 1 >= max_gen) {
                    if (mtp_active) push_catchup(pos - 1, rt.last_trunk_h.data(), next_tok);
                    auto st = rt.forward_token(next_tok, pos++, true);
                    if (dflash2_active) rt.dflash2_commit_batch_aux(1, pos - 1, &sum_df_ms);
                    step_ms_per_tok.push_back(st.total_ms);
                    total_dec_wall_ms += st.total_ms;
                    sum_dense += st.dense_ms; sum_hc += st.hc_ms; sum_ple += st.ple_ms;
                    sum_moe += st.moe_cpu_ms; sum_io += st.io_wait_ms; sum_lm += st.lm_head_ms;
                    tot_hits += st.hot_expert_hits; tot_cold += st.cold_expert_reads;
                    tot_active_exp += st.active_experts; tot_trunk_toks += 1;
                    if (forced_close_active) {
                        if (forced_close_idx < forced_think_close_seq.size()) {
                            next_tok = forced_think_close_seq[forced_close_idx++];
                        } else {
                            forced_close_active = false;
                            next_tok = sample_token(rt.logits.data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
                        }
                    } else {
                        next_tok = sample_token(rt.logits.data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
                    }
                    continue;
                }

                double this_mtp_ms = 0.0;
                int32_t vtoks[Qwen4MoeRuntime::MAX_VB]{};
                vtoks[0] = next_tok;
                std::vector<std::pair<int32_t, float>> q_dists[Qwen4MoeRuntime::MAX_SNAPS];
                int cand_src[Qwen4MoeRuntime::MAX_SNAPS]{}; // 1=mtp_d1, 2=mtp_d2, 3=suffix
                int B_verify = 1;
                const int max_b_allowed = std::min({Qwen4MoeRuntime::MAX_VB, max_seq - 1 - pos, max_gen - gen + 1});

                // 0) Wave 9A / Exp #6 Cross-Session & Engram-Seeded SAM-First Bypass:
                //    Searches active history -> active UE-ctx (min_match=3) -> .engram_delta -> cross-session -> static seed!
                bool sam_bypass = false;
                if (use_suffix_spec && max_b_allowed >= 2 &&
                    pos >= 3 && static_cast<int>(rt.token_history.size()) >= pos) {
                    int32_t q_tail[16];
                    int qlen = 0;
                    const int take_hist = std::min(11, pos);
                    for (int i = pos - take_hist; i < pos; ++i) q_tail[qlen++] = rt.token_history[static_cast<std::size_t>(i)];
                    q_tail[qlen++] = next_tok;
                    const int max_ext = std::min(max_b_allowed - 1, 5); // K_SAM <= 5 -> B <= 6
                    int32_t suf_out[Qwen4MoeRuntime::MAX_SNAPS];
                    int match_len = 0;
                    static const std::vector<int32_t> EMPTY_SAM;
                    const auto &ue_pool = rt.user_engram_enabled ? rt.user_engram_io.sam_tokens : EMPTY_SAM;
                    int n_suf = qwen4_multi_source_sam_lookup(
                        rt.token_history.data(), pos, active_ue_sam_tokens, ue_pool,
                        cross_sam.tokens, sam_seed_tokens, q_tail, qlen, max_ext, suf_out, &match_len);
                    // Exp #6 EVICT: scale suffix draft length by match confidence (3->2, 4->3, 5->4, >=6->5 -> B=6!)
                    // In SAM-only mode, require >=2 draft tokens (B>=3) to amortize batch verify overhead.
                    n_suf = qwen4_sam_only_batch_count(n_suf, match_len, sam_only_active);
                    if (n_suf > 0) {
                        sam_bypass = true;
                        // Queue (last_trunk_h, next_tok) at pos-1 for blk.40 catch-up on next non-SAM step!
                        if (mtp_active) push_catchup(pos - 1, rt.last_trunk_h.data(), next_tok);
                        for (int s = 0; s < n_suf; ++s) {
                            const int32_t st_tok = suf_out[s];
                            vtoks[B_verify] = st_tok;
                            q_dists[B_verify - 1] = {{st_tok, 1.0f}};
                            cand_src[B_verify - 1] = 3;
                            B_verify++;
                            if (st_tok == im_end_id || st_tok == gguf.eos_id) break;
                        }
                    }
                }

                // 1) Standard path: DFlash2 Q4_0 parallel block-diffusion (B<=dflash_verify_b) OR blk.40 MTP (B=2..6)
                if (!sam_bypass && dflash2_active) {
                    int32_t df_out[Qwen4MoeRuntime::MAX_SNAPS]{};
                    double this_df_ms = 0.0;
                    const int df_slots = std::min(max_b_allowed - 1, dflash_verify_b - 1);
                    const int n_df = rt.dflash2_draft_block(next_tok, pos, df_slots, df_out, temp, &rng, &this_df_ms);
                    this_mtp_ms += this_df_ms;
                    sum_df_ms += this_df_ms;
                    if (n_df > 0) {
                        df_blocks++;
                        for (int s = 0; s < n_df; ++s) {
                            const int32_t dt = df_out[s];
                            vtoks[B_verify] = dt;
                            q_dists[B_verify - 1] = {{dt, 1.0f}};
                            cand_src[B_verify - 1] = 4;
                            B_verify++;
                            if (dt == im_end_id || dt == gguf.eos_id) break;
                        }
                    }
                } else if (!sam_bypass && mtp_active) {
                    push_catchup(pos - 1, rt.last_trunk_h.data(), next_tok);
                    const int n_tot = static_cast<int>(tok_catchup_vec.size());
                    assert(pos_catchup_start + n_tot == pos);
                    std::vector<const float *> mhs(static_cast<std::size_t>(n_tot));
                    for (int i = 0; i < n_tot; ++i) mhs[static_cast<std::size_t>(i)] = h_catchup_vec[static_cast<std::size_t>(i)].data();
                    rt.mtp_catchup_and_draft_n(mhs.data(), tok_catchup_vec.data(), n_tot, pos_catchup_start,
                                               rt.batch_logits[Qwen4MoeRuntime::MAX_VB].data(), &this_mtp_ms);
                    h_catchup_vec.clear();
                    tok_catchup_vec.clear();

                    float p1_conf = 1.0f, p2_conf = 0.0f;
                    std::vector<std::pair<int32_t, float>> q_dist1;
                    const int32_t draft_tok1 = draft_sample_and_conf(rt.batch_logits[Qwen4MoeRuntime::MAX_VB].data(), assistant_history, q_dist1, p1_conf);

                    // Gate 1: Confidence-Gated MTP d_1
                    if (mtp_conf_thresh <= 0.0f || p1_conf >= mtp_conf_thresh) {
                        vtoks[1] = draft_tok1;
                        q_dists[0] = std::move(q_dist1);
                        cand_src[0] = 1;
                        B_verify = 2;

                        // Gate 2: Chain K=2 (d_2 from blk.40's own residual last_h_out) when p1 >= mtp_k2_conf!
                        if (use_mtp_k2 && p1_conf >= mtp_k2_conf &&
                            draft_tok1 != im_end_id && draft_tok1 != gguf.eos_id && max_b_allowed >= 3) {
                            const float *h_chain[1] = {rt.mtp.last_h_out.data()};
                            rt.mtp_catchup_and_draft_n(h_chain, &draft_tok1, 1, pos, rt.batch_logits[Qwen4MoeRuntime::MAX_VB + 1].data(), &this_mtp_ms);
                            std::vector<int32_t> rec_d1 = assistant_history;
                            rec_d1.push_back(draft_tok1);
                            if (rec_d1.size() > PENALTY_WINDOW) rec_d1.erase(rec_d1.begin());
                            std::vector<std::pair<int32_t, float>> q_dist2;
                            const int32_t draft_tok2 = draft_sample_and_conf(rt.batch_logits[Qwen4MoeRuntime::MAX_VB + 1].data(), rec_d1, q_dist2, p2_conf);
                            if (p2_conf >= mtp_conf_thresh) {
                                vtoks[2] = draft_tok2;
                                q_dists[1] = std::move(q_dist2);
                                cand_src[1] = 2;
                                B_verify = 3;
                            }
                        }
                    }

                    // Extend MTP proposal with suffix lookup (min_match=3) up to B_verify <= 6
                    if (use_suffix_spec && B_verify >= 2 && B_verify < max_b_allowed &&
                        vtoks[B_verify - 1] != im_end_id && vtoks[B_verify - 1] != gguf.eos_id &&
                        pos >= 8 && static_cast<int>(rt.token_history.size()) >= pos) {
                        int32_t q_tail[16];
                        int qlen = 0;
                        const int take_hist = std::min(10, pos);
                        for (int i = pos - take_hist; i < pos; ++i) q_tail[qlen++] = rt.token_history[static_cast<std::size_t>(i)];
                        for (int i = 0; i < B_verify; ++i) q_tail[qlen++] = vtoks[i];
                        const int max_ext = std::min(max_b_allowed - B_verify, 3);
                        int32_t suf_out[Qwen4MoeRuntime::MAX_SNAPS];
                        int n_suf = qwen4_suffix_lookup(rt.token_history.data(), pos, q_tail, qlen, max_ext, suf_out, 3, 12);
                        if (n_suf == 0 && rt.user_engram_enabled && !rt.user_engram_io.sam_tokens.empty()) {
                            n_suf = qwen4_suffix_lookup(rt.user_engram_io.sam_tokens.data(), static_cast<int>(rt.user_engram_io.sam_tokens.size()),
                                                        q_tail, qlen, max_ext, suf_out, 3, 12);
                        }
                        if (n_suf == 0 && !sam_seed_tokens.empty()) {
                            n_suf = qwen4_suffix_lookup(sam_seed_tokens.data(), static_cast<int>(sam_seed_tokens.size()),
                                                        q_tail, qlen, max_ext, suf_out, 3, 12);
                        }
                        for (int s = 0; s < n_suf; ++s) {
                            const int32_t st_tok = suf_out[s];
                            vtoks[B_verify] = st_tok;
                            q_dists[B_verify - 1] = {{st_tok, 1.0f}};
                            cand_src[B_verify - 1] = 3;
                            B_verify++;
                            if (st_tok == im_end_id || st_tok == gguf.eos_id) break;
                        }
                    }
                }

                sum_mtp += this_mtp_ms;

                // If both MTP and Suffix declined to speculate -> fast B=1 step
                if (B_verify == 1) {
                    if (mtp_active) mtp_skipped++;
                    auto st = rt.forward_token(next_tok, pos++, true);
                    double c_ms = 0.0;
                    if (dflash2_active) { rt.dflash2_commit_batch_aux(1, pos - 1, &c_ms); sum_df_ms += c_ms; }
                    const double step_wall = this_mtp_ms + c_ms + st.total_ms;
                    step_ms_per_tok.push_back(step_wall);
                    total_dec_wall_ms += step_wall;
                    sum_dense += st.dense_ms; sum_hc += st.hc_ms; sum_ple += st.ple_ms;
                    sum_moe += st.moe_cpu_ms; sum_io += st.io_wait_ms; sum_lm += st.lm_head_ms;
                    tot_hits += st.hot_expert_hits; tot_cold += st.cold_expert_reads;
                    tot_active_exp += st.active_experts; tot_trunk_toks += 1;
                    next_tok = sample_token(rt.logits.data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
                    continue;
                }

                // 2) Batched B=2..6 Trunk Verification (1 DDR4 weight read + Wave 9B MoE-Spec for B>=4!)
                auto st = rt.forward_tokens_batch(vtoks, B_verify, pos, true, true, B_verify - 1);
                const double step_wall = this_mtp_ms + st.total_ms;
                total_dec_wall_ms += step_wall;
                sum_dense += st.dense_ms; sum_hc += st.hc_ms; sum_ple += st.ple_ms;
                sum_d_prep += st.dense_prep_ms; sum_d_gemm += st.dense_gemm_ms;
                sum_d_conv += st.dense_dn_conv_ms; sum_d_rec += st.dense_dn_rec_ms; sum_d_qsa += st.dense_qsa_ms;
                sum_moe += st.moe_cpu_ms; sum_io += st.io_wait_ms; sum_lm += st.lm_head_ms;
                tot_hits += st.hot_expert_hits; tot_cold += st.cold_expert_reads;
                tot_active_exp += st.active_experts; tot_trunk_toks += B_verify;
                tot_ue_hits += st.user_engram_hits; tot_ue_tries += st.user_engram_tries; sum_ue_io_ms += st.user_engram_io_ms;
                sum_ep_alpha += st.sum_engram_alpha; tot_ep_alpha_cnt += st.engram_alpha_cnt;
                tot_ep_cold += st.engram_pruned_cold; tot_ep_hot += st.engram_pruned_hot;

                // 3) Strict Lossless Sequential Verification of vtoks[1 .. B_verify-1]
                int n_acc = 0;
                int32_t next_after = 0;
                bool hit_eos = false;
                bool hit_budget = false;
                for (int k = 0; k < B_verify - 1; ++k) {
                    if      (cand_src[k] == 1) mtp_tries++;
                    else if (cand_src[k] == 2) mtp_k2_tries++;
                    else if (cand_src[k] == 3) suf_tries++;
                    else if (cand_src[k] == 4) df_tries++;

                    int32_t true_tok = 0;
                    const bool ok = verify_draft_tok(rt.batch_logits[k].data(), vtoks[k + 1], q_dists[k], assistant_history, true_tok);
                    if (!ok) {
                        rt.rollback_to_snap(k, pos + k + 1);
                        std::memcpy(rt.last_trunk_h.data(), rt.batch_h_nextn[k].data(), Qwen4MoeRuntime::HC_DIM * sizeof(float));
                        next_after = true_tok;
                        break;
                    }
                    if      (cand_src[k] == 1) mtp_accepts++;
                    else if (cand_src[k] == 2) mtp_k2_accepts++;
                    else if (cand_src[k] == 3) suf_accepts++;
                    else if (cand_src[k] == 4) df_accepts++;

                    if (vtoks[k + 1] == im_end_id || vtoks[k + 1] == gguf.eos_id) {
                        rt.rollback_to_snap(k, pos + k + 1);
                        std::memcpy(rt.last_trunk_h.data(), rt.batch_h_nextn[k].data(), Qwen4MoeRuntime::HC_DIM * sizeof(float));
                        next_after = vtoks[k + 1];
                        hit_eos = true;
                        break;
                    }
                    emit_piece(vtoks[k + 1]);
                    ++gen;
                    ++n_acc;
                    if (eff_think_budget > 0 && in_think && think_tok_cnt >= eff_think_budget && !forced_think_close_seq.empty()) {
                        // Thinking budget reached inside speculative batch: rollback tail and inject bridge + </think>\n!
                        if (k + 1 < B_verify - 1) {
                            rt.rollback_to_snap(k + 1, pos + k + 2);
                            std::memcpy(rt.last_trunk_h.data(), rt.batch_h_nextn[k + 1].data(), Qwen4MoeRuntime::HC_DIM * sizeof(float));
                        }
                        forced_close_active = true;
                        forced_close_idx = 1;
                        next_after = forced_think_close_seq[0];
                        hit_budget = true;
                        break;
                    }
                }

                // Append accepted tokens to blk.40 catch-up OR commit ONLY accepted (1 + n_acc) tokens into DFlash2 KV!
                double df_commit_ms = 0.0;
                if (dflash2_active) {
                    rt.dflash2_commit_batch_aux(1 + n_acc, pos, &df_commit_ms);
                    sum_df_ms += df_commit_ms;
                    total_dec_wall_ms += df_commit_ms;
                } else if (mtp_active) {
                    for (int i = 0; i < n_acc; ++i) {
                        push_catchup(pos + i, rt.batch_h_nextn[i].data(), vtoks[i + 1]);
                    }
                }

                if (hit_eos) {
                    pos += (n_acc + 1);
                    step_ms_per_tok.push_back((step_wall + df_commit_ms) / static_cast<double>(n_acc + 1));
                    next_tok = next_after;
                    break;
                }

                if (n_acc == B_verify - 1 && !hit_budget) {
                    // JACKPOT: ALL B_verify-1 candidates accepted -> sample bonus token from last trunk logits!
                    next_after = sample_token(rt.batch_logits[B_verify - 1].data(), rt.vocab_size, temp, 20, 0.95f, repeat_penalty, presence_penalty, assistant_history, rng);
                }

                pos += (n_acc + 1);
                step_ms_per_tok.push_back((step_wall + df_commit_ms) / static_cast<double>(n_acc + 1));
                next_tok = next_after;
            }

            // Drain any remaining blk.40 catch-up pairs before next chat turn so blk.40 KV stays 100% in sync!
            if (chat_mode && mtp_active && !tok_catchup_vec.empty()) {
                const int n_tot = static_cast<int>(tok_catchup_vec.size());
                std::vector<const float *> mhs(static_cast<std::size_t>(n_tot));
                for (int i = 0; i < n_tot; ++i) mhs[static_cast<std::size_t>(i)] = h_catchup_vec[static_cast<std::size_t>(i)].data();
                rt.mtp_catchup_and_draft_n(mhs.data(), tok_catchup_vec.data(), n_tot, pos_catchup_start,
                                           rt.batch_logits[Qwen4MoeRuntime::MAX_VB].data(), nullptr);
                h_catchup_vec.clear();
                tok_catchup_vec.clear();
            }
        }

        if (use_suffix_spec && !turn_gen_tokens.empty()) {
            cross_sam.append_turn(turn_gen_tokens, last_answer_text, im_end_id);
        }
        g_in_gen = 0;
        if (chat_mode && !json_chat) {
            if (in_think) think_printer.finish(think_view);
            else          md_printer.finish();
            if (g_stop_gen) std::printf("\n%s  ■ Generation interrupted%s", pal.warn, pal.rst);
        }

        const int dec_tokens = std::max(1, gen - 1);
        const double mean_ms = total_dec_wall_ms / static_cast<double>(dec_tokens);
        const double best_ms = step_ms_per_tok.empty() ? 0.0 : *std::min_element(step_ms_per_tok.begin(), step_ms_per_tok.end());
        const double hit_pct = (tot_hits + tot_cold > 0) ? (100.0 * tot_hits / (tot_hits + tot_cold)) : 100.0;
        const double k_eff = (tot_trunk_toks > 0) ? (static_cast<double>(tot_active_exp) / (40.0 * static_cast<double>(tot_trunk_toks))) : 8.0;
        const double inv_t = 1.0 / static_cast<double>(dec_tokens);
        const double tok_s = (mean_ms > 0.0 ? 1000.0 / mean_ms : 0.0);
        const double best_s = (best_ms > 0.0 ? 1000.0 / best_ms : 0.0);
        const double rss_mib = read_vmrss_mib();
        if (json_chat) {
            std::printf("{\"type\":\"done\",\"stopped\":%s,\"tok_s\":%.2f,\"best_tok_s\":%.2f,\"gen\":%d,\"prefill_ms\":%.0f,\"prefill_tok_s\":%.1f,"
                        "\"d1_acc\":%d,\"d1_try\":%d,\"d2_acc\":%d,\"d2_try\":%d,\"skip\":%d,\"mtp_ms\":%.1f,"
                        "\"dense_ms\":%.1f,\"hc_ms\":%.1f,\"moe_ms\":%.1f,\"io_ms\":%.1f,\"lm_ms\":%.1f,"
                        "\"hot_hit\":%.1f,\"k_eff\":%.2f,\"ctx\":%d,\"max_seq\":%d,\"rss_mib\":%.0f}\n",
                        g_stop_gen ? "true" : "false",
                        tok_s, best_s,
                        gen, pref_ms, (pref_ms > 0.0 ? 1000.0 * n_in / pref_ms : 0.0),
                        mtp_accepts, mtp_tries, mtp_k2_accepts, mtp_k2_tries, mtp_skipped, sum_mtp * inv_t,
                        sum_dense * inv_t, sum_hc * inv_t, sum_moe * inv_t, sum_io * inv_t, sum_lm * inv_t,
                        hit_pct, k_eff, pos, max_seq, rss_mib);
            std::fflush(stdout);
        } else if (chat_mode) {
            if (stats_mode == StatsMode::OFF) {
                std::printf("\n");
            } else {
                const double tc = read_cpu_temp_c();
                const int proc_swp = read_process_swap_mib();
                const double ctx_pct = 100.0 * static_cast<double>(pos) / static_cast<double>(std::max(1, max_seq));
                const double acc_pct = (mtp_tries > 0) ? (100.0 * mtp_accepts / mtp_tries) : 0.0;

                if (stats_mode == StatsMode::COMPACT) {
                    std::printf("\n%s%.2f tok/s (max %.1f) · %d tok · ctx %.0f%%",
                                pal.think, tok_s, best_s, gen, ctx_pct);
                    if (dflash2_active && df_blocks > 0) {
                        const double avg_acc = 1.0 + static_cast<double>(df_accepts) / static_cast<double>(df_blocks);
                        std::printf(" · DFlash2 %.2fx", avg_acc);
                    } else if (mtp_active && mtp_tries > 0) {
                        std::printf(" · MTP %.0f%%", acc_pct);
                    }
                    if (suf_tries > 0) std::printf(" · suf %d/%d", suf_accepts, suf_tries);
                    if (rt.user_engram_enabled) {
                        std::printf(" · UE[%s] %d/%d (%.2f ms/t)",
                                    ue_lib.active_name().c_str(), tot_ue_hits, tot_ue_tries, sum_ue_io_ms * inv_t);
                        if (last_ue_inj.num_chunks > 0) {
                            std::printf(" · UE-ctx %dx%dt (%dt)",
                                        last_ue_inj.num_chunks, last_ue_inj.window_tokens, last_ue_inj.total_tokens);
                        }
                        if (last_qsa_splice_hits > 0) {
                            std::printf(" · QSA-splice %d/%d (%.1f ms)",
                                        last_qsa_splice_hits, last_qsa_splice_total, last_qsa_splice_ms);
                        } else if (last_qsa_lazy_saved > 0) {
                            std::printf(" · QSA-cached +%d", last_qsa_lazy_saved);
                        }
                        if (last_moe_sem_score > 0.0f) {
                            std::printf(" · MoE-sem (%.2f)", last_moe_sem_score);
                        }
                    }
                    if (rt.engram_prune) {
                        const double mean_a = (tot_ep_alpha_cnt > 0) ? (sum_ep_alpha / tot_ep_alpha_cnt) : 0.0;
                        std::printf(" · EGP k=%.2f/8 α=%.2f (c-%d/h-%d)", k_eff, mean_a, tot_ep_cold, tot_ep_hot);
                    }
                    if (tc >= 88.0) std::printf(" · %sCPU %.0f°C%s%s", pal.warn, tc, pal.rst, pal.think);
                    if (proc_swp > 0) std::printf(" · %sSWAP %d MiB%s%s", pal.err, proc_swp, pal.rst, pal.think);
                    std::printf("%s\n", pal.rst);
                } else {
                    const char *tc_col = (tc >= 88.0) ? pal.err : (tc >= 76.0 ? pal.warn : pal.ok);
                    const char *spd_col = (tok_s >= 8.0) ? pal.ok : (tok_s >= 5.5 ? pal.accent_b : pal.warn);
                    const std::string ctx_bar = n100_tui::make_bar(ctx_pct, 8);
                    std::printf("\n%s────────────────────────────────────────────────────────────────────────────────%s\n", pal.border, pal.rst);
                    std::printf("%s⚡ %s%.2f tok/s%s %s(max %.1f) · %d tok · ctx [%s] %.0f%% (%d/%dK) · RAM %.2f GiB",
                                pal.accent, spd_col, tok_s, pal.rst, pal.think, best_s, gen,
                                ctx_bar.c_str(), ctx_pct, pos, max_seq / 1024, rss_mib / 1024.0);
                    if (tc > 0.0) std::printf(" · %sCPU %.0f°C%s%s", tc_col, tc, pal.rst, pal.think);
                    if (proc_swp > 0) std::printf(" · %sSWAP %d MiB%s%s", pal.err, proc_swp, pal.rst, pal.think);
                    if (dflash2_active && (df_blocks > 0 || suf_tries > 0)) {
                        const double avg_acc = (df_blocks > 0) ? (1.0 + static_cast<double>(df_accepts) / static_cast<double>(df_blocks)) : 1.0;
                        const double ms_blk  = (df_blocks > 0) ? (sum_df_ms / static_cast<double>(df_blocks)) : 0.0;
                        std::printf(" · DFlash2 %.2fx (%.0f ms)", avg_acc, ms_blk);
                        if (suf_tries > 0) std::printf(" · suf %d/%d", suf_accepts, suf_tries);
                    } else if (mtp_active && (mtp_tries > 0 || suf_tries > 0)) {
                        std::printf(" · MTP %.0f%%", acc_pct);
                        if (suf_tries > 0) std::printf(" · suf %d/%d", suf_accepts, suf_tries);
                    } else if (sam_only_active) {
                        std::printf(" · SAM-Only · suf %d/%d", suf_accepts, suf_tries);
                    }
                    if (rt.user_engram_enabled) {
                        std::printf(" · UE[%s] %d/%d (%.2f ms/t)",
                                    ue_lib.active_name().c_str(), tot_ue_hits, tot_ue_tries, sum_ue_io_ms * inv_t);
                        if (last_ue_inj.num_chunks > 0) {
                            std::printf(" · UE-ctx %dx%dt (%dt)",
                                        last_ue_inj.num_chunks, last_ue_inj.window_tokens, last_ue_inj.total_tokens);
                        }
                        if (last_qsa_splice_hits > 0) {
                            std::printf(" · QSA-splice %d/%d (%.1f ms)",
                                        last_qsa_splice_hits, last_qsa_splice_total, last_qsa_splice_ms);
                        } else if (last_qsa_lazy_saved > 0) {
                            std::printf(" · QSA-cached +%d", last_qsa_lazy_saved);
                        }
                        if (last_moe_sem_score > 0.0f) {
                            std::printf(" · MoE-sem (%.2f)", last_moe_sem_score);
                        }
                    }
                    std::printf("%s\n", pal.rst);
                    std::printf("%s  prefill %.0f ms (%.1f tok/s) | d1 %d/%d (%.1f%%) d2 %d/%d suf %d/%d skip %d (%.1f ms/t) | dense %.1f + hc %.1f + ple %.1f + moe %.1f + io %.1f + lm %.1f ms/t | hit %.1f%% | k_eff %.2f/8%s\n",
                                C_DIM, pref_ms, (pref_ms > 0.0 ? 1000.0 * n_in / pref_ms : 0.0),
                                mtp_accepts, mtp_tries, acc_pct, mtp_k2_accepts, mtp_k2_tries, suf_accepts, suf_tries, mtp_skipped, sum_mtp * inv_t,
                                sum_dense * inv_t, sum_hc * inv_t, sum_ple * inv_t, sum_moe * inv_t, sum_io * inv_t, sum_lm * inv_t,
                                hit_pct, k_eff, C_RST);
                }
            }
            std::fflush(stdout);
        } else if (dflash2_active && (df_blocks > 0 || suf_tries > 0)) {
            const double avg_acc = (df_blocks > 0) ? (1.0 + static_cast<double>(df_accepts) / static_cast<double>(df_blocks)) : 1.0;
            const double ms_blk  = (df_blocks > 0) ? (sum_df_ms / static_cast<double>(df_blocks)) : 0.0;
            std::printf("\n[%.2f tok/s | BEST %.2f | %d tok | prefill %.0f ms (%.1f tok/s) | dflash2 avg_acc=%.2f (%d/%d, %.1f ms/blk) suf %d/%d | dense %.1f + hc %.1f + ple %.1f + moe %.1f + io %.1f + lm %.1f ms/t | k_eff %.2f/8 | hot-hit %.1f%% | ctx %d/%d | VmRSS %.0f MiB]\n",
                        tok_s, best_s,
                        gen, pref_ms, (pref_ms > 0.0 ? 1000.0 * n_in / pref_ms : 0.0),
                        avg_acc, df_accepts, df_tries, ms_blk, suf_accepts, suf_tries,
                        sum_dense * inv_t, sum_hc * inv_t, sum_ple * inv_t, sum_moe * inv_t, sum_io * inv_t, sum_lm * inv_t,
                        k_eff, hit_pct, pos, max_seq, rss_mib);
        } else if (sam_only_active) {
            std::printf("\n[%.2f tok/s | BEST %.2f | %d tok | prefill %.0f ms (%.1f tok/s) | sam-only suf %d/%d (0.0 ms/t) | dense %.1f + hc %.1f + ple %.1f + moe %.1f + io %.1f + lm %.1f ms/t | k_eff %.2f/8 | hot-hit %.1f%% | ctx %d/%d | VmRSS %.0f MiB]\n",
                        tok_s, best_s,
                        gen, pref_ms, (pref_ms > 0.0 ? 1000.0 * n_in / pref_ms : 0.0),
                        suf_accepts, suf_tries,
                        sum_dense * inv_t, sum_hc * inv_t, sum_ple * inv_t, sum_moe * inv_t, sum_io * inv_t, sum_lm * inv_t,
                        k_eff, hit_pct, pos, max_seq, rss_mib);
        } else if (mtp_active && (mtp_tries > 0 || mtp_skipped > 0 || suf_tries > 0)) {
            const double acc_pct = (mtp_tries > 0) ? (100.0 * mtp_accepts / mtp_tries) : 0.0;
            std::printf("\n[%.2f tok/s | BEST %.2f | %d tok | prefill %.0f ms (%.1f tok/s) | mtp d1 %d/%d (%.1f%%) d2 %d/%d suf %d/%d skip %d (%.1f ms/t) | dense %.1f + hc %.1f + ple %.1f + moe %.1f + io %.1f + lm %.1f ms/t | k_eff %.2f/8 | hot-hit %.1f%% | ctx %d/%d | VmRSS %.0f MiB]\n",
                        tok_s, best_s,
                        gen, pref_ms, (pref_ms > 0.0 ? 1000.0 * n_in / pref_ms : 0.0),
                        mtp_accepts, mtp_tries, acc_pct, mtp_k2_accepts, mtp_k2_tries, suf_accepts, suf_tries, mtp_skipped, sum_mtp * inv_t,
                        sum_dense * inv_t, sum_hc * inv_t, sum_ple * inv_t, sum_moe * inv_t, sum_io * inv_t, sum_lm * inv_t,
                        k_eff, hit_pct, pos, max_seq, rss_mib);
        } else {
            std::printf("\n[%.2f tok/s | BEST %.2f | %d tok | prefill %.0f ms (%.1f tok/s) | dense %.1f + hc %.1f + ple %.1f + moe %.1f + io %.1f + lm %.1f ms | k_eff %.2f/8 | hot-hit %.1f%% | ctx %d/%d | VmRSS %.0f MiB]\n",
                        tok_s, best_s,
                        gen, pref_ms, (pref_ms > 0.0 ? 1000.0 * n_in / pref_ms : 0.0),
                        sum_dense * inv_t, sum_hc * inv_t, sum_ple * inv_t, sum_moe * inv_t, sum_io * inv_t, sum_lm * inv_t,
                        k_eff, hit_pct, pos, max_seq, rss_mib);
        }
        if (rt.user_engram_enabled && !json_chat && !chat_mode) {
            std::printf("[USER-ENGRAM] hits=%d/%d | ue_io=%.2f ms/t | delta=%.2f MiB (%u/%u entries, %zu SAM tok)",
                        tot_ue_hits, tot_ue_tries, sum_ue_io_ms * inv_t,
                        static_cast<double>(rt.user_engram_io.file_bytes) / (1024.0 * 1024.0),
                        rt.user_engram_io.hdr.n_entries, rt.user_engram_io.hdr.n_buckets,
                        rt.user_engram_io.sam_tokens.size());
            if (last_ue_inj.num_chunks > 0) {
                std::printf(" | UE-ctx %dx%dt (%dt)",
                            last_ue_inj.num_chunks, last_ue_inj.window_tokens, last_ue_inj.total_tokens);
            }
            if (last_qsa_splice_hits > 0) {
                std::printf(" | QSA-splice %d/%d (%.1f ms)",
                            last_qsa_splice_hits, last_qsa_splice_total, last_qsa_splice_ms);
            } else if (last_qsa_lazy_saved > 0) {
                std::printf(" | QSA-cached +%d", last_qsa_lazy_saved);
            }
            if (last_moe_sem_score > 0.0f) {
                std::printf(" | MoE-sem (%.2f)", last_moe_sem_score);
            }
            std::printf("\n");
        }
        if (rt.engram_prune && !json_chat && !chat_mode) {
            const double mean_a = (tot_ep_alpha_cnt > 0) ? (sum_ep_alpha / tot_ep_alpha_cnt) : 0.0;
            auto pct = [](std::vector<float> v, double q) -> float {
                if (v.empty()) return 0.0f;
                std::sort(v.begin(), v.end());
                const std::size_t idx = std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size() - 1)));
                return v[idx];
            };
            const float a_p50 = pct(rt.ep_alpha_samples, 0.50), a_p90 = pct(rt.ep_alpha_samples, 0.90);
            const float r_p50 = pct(rt.ep_w7_ratio_samples, 0.50), r_p90 = pct(rt.ep_w7_ratio_samples, 0.90);
            std::printf("[ENGRAM-PRUNE] k_eff=%.2f/8 | alpha mean=%.3f p50=%.3f p90=%.3f (thr=%.3f) | w7/w0 p50=%.2f p90=%.2f | pruned cold=%d hot=%d\n",
                        k_eff, mean_a, a_p50, a_p90, rt.engram_prune_alpha, r_p50, r_p90, tot_ep_cold, tot_ep_hot);
        }
        if (profile_dense && !json_chat) {
            std::printf("[DENSE-PROFILE] prep %.1f + gemm %.1f + dn_conv %.1f + dn_rec %.1f + qsa %.1f = %.1f ms/t (B>=2 batched)\n",
                        sum_d_prep * inv_t, sum_d_gemm * inv_t, sum_d_conv * inv_t, sum_d_rec * inv_t, sum_d_qsa * inv_t,
                        (sum_d_prep + sum_d_gemm + sum_d_conv + sum_d_rec + sum_d_qsa) * inv_t);
        }
    };

    // Shared helpers for /remember, /notes ([manual] + [auto]), and passive Surprise-Delta consolidation
    SurpriseGateSession surprise_gate;
    auto resolve_notes_dir = [&]() -> std::filesystem::path {
        if (!ue_lib.source_dir.empty()) return std::filesystem::path(ue_lib.source_dir);
        const char *home = std::getenv("HOME");
        return home ? (std::filesystem::path(home) / "engrams") : std::filesystem::path("/tmp/n100-engrams");
    };
    auto embed_note_tokens = [&](const std::vector<int32_t> &ntoks, float *out_vec) {
        std::memset(out_vec, 0, Qwen4MoeRuntime::D_MODEL * sizeof(float));
        const std::size_t te_rb = ggml_row_bytes(rt.tok_embd_type, Qwen4MoeRuntime::D_MODEL);
        const float inv_n = 1.0f / static_cast<float>(std::max<std::size_t>(1, ntoks.size()));
        for (int32_t tid : ntoks) {
            if (tid < 0 || tid >= rt.vocab_size) continue;
            alignas(32) float emb[Qwen4MoeRuntime::D_MODEL];
            dequant_row_ggml(rt.tok_embd_ptr + static_cast<std::size_t>(tid) * te_rb,
                             rt.tok_embd_type, emb, Qwen4MoeRuntime::D_MODEL);
            for (int d = 0; d < Qwen4MoeRuntime::D_MODEL; ++d) out_vec[d] += emb[d] * inv_n;
        }
    };
    auto try_auto_learn_fact = [&](const std::string &raw_user_text, const PrefillSurpriseSlice &sl) {
        if (sl.count <= 0 || surprise_gate.cap_reached()) return;
        const std::filesystem::path ndir = resolve_notes_dir();
        const std::string manual_path = (ndir / "session_notes.engram_delta").string();
        const std::string auto_path   = (ndir / "auto_learned.engram_delta").string();
        std::vector<std::string> existing = load_session_notes_from_delta(manual_path, decode_tok_fn);
        auto existing_auto = load_session_notes_from_delta(auto_path, decode_tok_fn);
        existing.insert(existing.end(), existing_auto.begin(), existing_auto.end());

        const auto dec = surprise_gate.evaluate_and_commit_slot(
            raw_user_text, sl.mean_nll(), sl.peak_nll, sl.count, existing);
        if (!dec.should_save) return;

        const std::vector<int32_t> note_toks = gguf.encode("[NOTATKA] " + dec.cleaned_fact + "\n");
        alignas(32) float ctx_vec[Qwen4MoeRuntime::D_MODEL]{};
        embed_note_tokens(note_toks, ctx_vec);
        std::string aerr;
        if (!append_live_note_to_engram_delta(auto_path, note_toks, ctx_vec, rt.ple_cfg.eos_token_id, 1024, &aerr)) {
            return;
        }
        const int idx = ue_lib.add_file(auto_path, decode_tok_fn, &aerr);
        if (idx >= 0) {
            if (ue_lib.mode == UserEngramLibMode::OFF) ue_lib.set_auto();
            if (ue_lib.active_io_idx == idx || ue_lib.active_io_idx < 0) {
                ue_lib.active_io_idx = -1;
                sync_active_user_engram(idx);
            }
        }
        if (!json_chat) {
            std::printf("%s[AUTO-ENGRAM] Saved fact -> auto_learned.engram_delta (mean_nll=%.2f, peak=%.2f, %d/%d)%s\n",
                        pal.think, dec.mean_nll, dec.peak_nll,
                        surprise_gate.saves_this_session, surprise_gate.cfg.max_saves_per_session, pal.rst);
            std::fflush(stdout);
        }
    };

    // Zero-Prefill QSA KV-Splice + Lazy Cache + MoE-FP helper (v0.6 + v0.8)
    auto resolve_doc_delta_path = [&](const std::string &doc_name) -> std::string {
        for (const auto &e : ue_lib.entries()) {
            if (e.name == doc_name) return e.path;
        }
        return (resolve_notes_dir() / (doc_name + ".engram_delta")).string();
    };
    auto prepare_ue_qsa_turn = [&](const std::string &pre_before_ue, const std::string &user_text,
                                   const std::string &post_user, int &pos_ref,
                                   std::vector<int32_t> &out_toks, bool want_surprise,
                                   PrefillSurpriseSlice &surprise_slice,
                                   std::function<void()> &out_on_after_prefill) {
        last_qsa_splice_hits = 0;
        last_qsa_splice_total = 0;
        last_qsa_splice_ms = 0.0;
        last_qsa_lazy_saved = 0;
        out_on_after_prefill = nullptr;
        out_toks.clear();
        active_ue_sam_tokens.clear();

        auto encode_plain = [&](const std::string &pre_full) {
            if (want_surprise) {
                auto t_pre  = gguf.encode(pre_full);
                auto t_usr  = gguf.encode(user_text);
                auto t_post = gguf.encode(post_user);
                surprise_slice.rel_start = static_cast<int>(t_pre.size());
                surprise_slice.rel_end   = static_cast<int>(t_pre.size() + t_usr.size());
                out_toks.reserve(t_pre.size() + t_usr.size() + t_post.size());
                out_toks.insert(out_toks.end(), t_pre.begin(), t_pre.end());
                out_toks.insert(out_toks.end(), t_usr.begin(), t_usr.end());
                out_toks.insert(out_toks.end(), t_post.begin(), t_post.end());
            } else {
                out_toks = gguf.encode(pre_full + user_text + post_user);
            }
        };

        if (last_ue_inj.chunks.empty() || native_mode || !use_batch_prefill) {
            std::string pre_full = pre_before_ue;
            if (last_ue_inj.num_chunks > 0) pre_full += last_ue_inj.formatted_block + "\n\n";
            encode_plain(pre_full);
            return;
        }

        struct ChunkPrep {
            std::string doc_path;
            std::string qpath;
            uint64_t key = 0;
            int start_tok = 0;
            int end_tok = 0;
            std::vector<int32_t> toks;
            QsaKvBlock blk;
            bool hit = false;
        };
        std::vector<ChunkPrep> preps;
        preps.reserve(last_ue_inj.chunks.size());
        int total_chunk_toks = 0;
        int n_hits = 0;
        const uint32_t v_sz = static_cast<uint32_t>(rt.vocab_size);
        const uint32_t n_gqa = static_cast<uint32_t>(rt.k_cache.size());

        for (const auto &c : last_ue_inj.chunks) {
            ChunkPrep cp;
            // Exp #11D clean boundaries: single outer USER-ENGRAM header + crisp per-chunk `---/[DOKUMENT:]` boundary
            const std::string wrapped = "\n---\n[DOCUMENT: " + c.doc_name + "]\n" + c.text + "\n";
            cp.doc_path  = resolve_doc_delta_path(c.doc_name);
            cp.qpath     = qsa_kv_companion_path(cp.doc_path);
            cp.key       = qsa_kv_hash_key(wrapped);
            cp.start_tok = c.start_tok;
            cp.end_tok   = c.end_tok;
            cp.toks      = gguf.encode(wrapped);
            active_ue_sam_tokens.insert(active_ue_sam_tokens.end(), cp.toks.begin(), cp.toks.end());
            total_chunk_toks += static_cast<int>(cp.toks.size());
            if (!cp.toks.empty() && qsa_kv_load_chunk(cp.qpath, cp.key, static_cast<int>(cp.toks.size()), v_sz, n_gqa, cp.blk)) {
                cp.hit = true;
                ++n_hits;
            }
            preps.push_back(std::move(cp));
        }

        const int n_all = static_cast<int>(preps.size());
        last_qsa_splice_total = n_all;

        // Fast Path: ALL chunks hit in `<name>.qsa_kv` and fit inside exact QSA full-attention window (<= 2048).
        // Exp #11D: stitch in REVERSED order ([#2][#1][Q]) so the top-ranked chunk (#1) sits closest to Q (eliminates recency bias).
        // Populate rt.token_history with the spliced tokens so Engram N-gram hashes and SAM stay exact (no zero-hole).
        if (n_hits == n_all && pos_ref + total_chunk_toks + 128 <= Qwen4MoeRuntime::QSA_TOP_K) {
            // F-13: emit matching opening [USER-ENGRAM MEMORY] tag before splicing chunks (exact parity with Lazy Path & Exp #11D)
            const auto open_toks = gguf.encode("[USER-ENGRAM MEMORY]\n");
            if (!open_toks.empty() && pos_ref + static_cast<int>(open_toks.size()) + total_chunk_toks + 128 <= Qwen4MoeRuntime::QSA_TOP_K) {
                rt.prefill_tokens(open_toks.data(), static_cast<int>(open_toks.size()), pos_ref, false, nullptr);
                pos_ref += static_cast<int>(open_toks.size());
            }
            const double ts0 = Qwen4MoeRuntime::now_ms();
            if (static_cast<int>(rt.token_history.size()) < pos_ref + total_chunk_toks) {
                rt.token_history.resize(static_cast<std::size_t>(pos_ref + total_chunk_toks), 0);
            }
            for (int idx = n_all - 1; idx >= 0; --idx) {
                const auto &cp = preps[static_cast<std::size_t>(idx)];
                qsa_kv_splice_with_rope(rt, cp.blk, pos_ref);
                if (!cp.toks.empty()) {
                    const int copy_n = std::min<int>(cp.blk.n_toks, static_cast<int>(cp.toks.size()));
                    std::memcpy(rt.token_history.data() + pos_ref, cp.toks.data(),
                                static_cast<std::size_t>(copy_n) * sizeof(int32_t));
                }
                pos_ref += cp.blk.n_toks;
            }
            last_qsa_splice_ms   = Qwen4MoeRuntime::now_ms() - ts0;
            last_qsa_splice_hits = n_all;
            // F-01: keep MTP blk.40 valid window >= pos_ref so it never attends to zeroed KV for spliced chunks
            if (rt.mtp.loaded) {
                rt.mtp.kv_valid_start = std::max(rt.mtp.kv_valid_start, pos_ref);
            }
            // Zero-Prefill for DOC chunks: close the memory block and prefill ONLY the user's question (matches Exp #11D)!
            encode_plain("\n[/USER-ENGRAM MEMORY]\n" + pre_before_ue);
            return;
        }

        // Lazy Cache Path: normal prefill of chunks (reversed [#2][#1][Q] + single outer USER-ENGRAM header) + question,
        // then extract & append missing chunks to `.qsa_kv` + `.moe_fp`
        struct PendingSave {
            std::string doc_path;
            std::string qpath;
            uint64_t key = 0;
            int abs_start = 0;
            int len = 0;
            int start_tok = 0;
            int end_tok = 0;
        };
        auto pending = std::make_shared<std::vector<PendingSave>>();

        auto t_pre  = gguf.encode(pre_before_ue + "[USER-ENGRAM MEMORY]\n");
        out_toks.insert(out_toks.end(), t_pre.begin(), t_pre.end());
        const bool clean_delta_for_lazy_cache = (pos_ref <= 96); // Only lazy-cache .qsa_kv on Turn 1 (clean DeltaNet state!)
        for (int idx = n_all - 1; idx >= 0; --idx) {
            const auto &cp = preps[static_cast<std::size_t>(idx)];
            const int abs_start = pos_ref + static_cast<int>(out_toks.size());
            const int len = static_cast<int>(cp.toks.size());
            out_toks.insert(out_toks.end(), cp.toks.begin(), cp.toks.end());
            if (clean_delta_for_lazy_cache && !cp.hit && len > 0 && abs_start + len <= max_seq) {
                pending->push_back(PendingSave{cp.doc_path, cp.qpath, cp.key, abs_start, len, cp.start_tok, cp.end_tok});
            }
        }
        auto t_nl   = gguf.encode("\n[/USER-ENGRAM MEMORY]\n");
        auto t_usr  = gguf.encode(user_text);
        auto t_post = gguf.encode(post_user);
        out_toks.insert(out_toks.end(), t_nl.begin(), t_nl.end());
        if (want_surprise) {
            surprise_slice.rel_start = static_cast<int>(out_toks.size());
            surprise_slice.rel_end   = static_cast<int>(out_toks.size() + t_usr.size());
        }
        out_toks.insert(out_toks.end(), t_usr.begin(), t_usr.end());
        out_toks.insert(out_toks.end(), t_post.begin(), t_post.end());

        if (!pending->empty()) {
            const bool clean_single_fp = (n_all == 1 && pending->size() == 1 &&
                                          (*pending)[0].len >= 4 * static_cast<int>(t_usr.size()));
            if (clean_single_fp) {
                for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) rt.layers[static_cast<std::size_t>(l)].exp_profile_hits.fill(0);
            }
            const int tot_pref_n = static_cast<int>(out_toks.size());
            out_on_after_prefill = [&, pending, v_sz, tot_pref_n, clean_single_fp]() {
                MoeFpSig lazy_sig{};
                if (clean_single_fp) {
                    std::array<std::array<uint32_t, 256>, 40> lhits{};
                    for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) lhits[static_cast<std::size_t>(l)] = rt.layers[static_cast<std::size_t>(l)].exp_profile_hits;
                    lazy_sig = moe_fp_build_signature(lhits, tot_pref_n);
                }
                for (const auto &ps : *pending) {
                    const auto blk = qsa_kv_extract_pre_rope(rt, ps.abs_start, ps.len, ps.key);
                    if (qsa_kv_append_chunk(ps.qpath, blk, v_sz)) {
                        ++last_qsa_lazy_saved;
                    }
                    // Only save `.moe_fp` when this turn contains a single clean chunk (prevents cross-chunk signature poisoning)
                    if (clean_single_fp && ps.end_tok > ps.start_tok) {
                        if (moe_fp_append_record(moe_fp_companion_path(ps.doc_path), ps.start_tok, ps.end_tok, lazy_sig)) {
                            ue_lib.reload_moe_fp_for_path(ps.doc_path);
                        }
                    }
                }
            };
        }
    };

    // 2-Phase Semantic MoE Router Fallback (Exp #8 + #8b):
    // Runs ONLY when fast IDF returned 0 hits AND `.moe_fp` signatures exist.
    // On miss -> 0 ms wasted (prefill already done). On hit -> 1 ms rollback + splice DOC BEFORE Q_full (3/3 guaranteed!).
    auto run_turn_with_moe_fallback = [&](const std::string &pre_before_ue, const std::string &user_text,
                                          const std::string &post_user, int &pos_ref,
                                          bool want_surprise, PrefillSurpriseSlice &surprise_slice) {
        last_moe_sem_score = 0.0f;
        std::vector<int32_t> turn_toks;
        std::function<void()> on_after_prefill;
        prepare_ue_qsa_turn(pre_before_ue, user_text, post_user, pos_ref, turn_toks, want_surprise, surprise_slice, on_after_prefill);

        const bool try_moe_fb = (last_ue_inj.num_chunks == 0 &&
                                 ue_lib.mode != UserEngramLibMode::OFF &&
                                 ue_lib.has_any_moe_fp() &&
                                 moe_sem_thresh > 0.0f &&
                                 !native_mode && use_batch_prefill);
        if (!try_moe_fb) {
            run_turn(turn_toks, pos_ref, true, want_surprise ? &surprise_slice : nullptr, on_after_prefill);
            return;
        }

        // Save lightweight rollback state before prefilling Q (reuses existing dn_state_snap[0] -> 0 extra RAM!)
        const int pos_before = pos_ref;
        const int mtp_valid_before = rt.mtp.kv_valid_start;
        const bool had_trunk_h = rt.has_last_trunk_h;
        if (rt.dn_state_snap[0].size() != rt.dn_state.size()) {
            rt.dn_state_snap[0] = AlignedBuffer<uint16_t>(rt.dn_state.size(), false);
            rt.dn_conv_state_snap[0] = AlignedBuffer<float>(rt.dn_conv_state.size(), false);
        }
        std::memcpy(rt.dn_state_snap[0].data(), rt.dn_state.data(), rt.dn_state.byte_size());
        std::memcpy(rt.dn_conv_state_snap[0].data(), rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());
        std::vector<float> saved_ple_conv(rt.ple_conv_state.data(), rt.ple_conv_state.data() + rt.ple_conv_state.size());
        std::vector<float> saved_trunk_h(rt.last_trunk_h.data(), rt.last_trunk_h.data() + rt.last_trunk_h.size());
        std::vector<std::vector<float>> saved_idx_k_raw(rt.idx_k_raw.size());
        for (std::size_t g = 0; g < rt.idx_k_raw.size(); ++g) {
            saved_idx_k_raw[g].assign(rt.idx_k_raw[g].data(), rt.idx_k_raw[g].data() + rt.idx_k_raw[g].size());
        }

        for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) rt.layers[static_cast<std::size_t>(l)].exp_profile_hits.fill(0);
        const double tp0 = Qwen4MoeRuntime::now_ms();
        const int n_in = std::min<int>(static_cast<int>(turn_toks.size()), std::max(0, max_seq - 1 - pos_ref));
        rt.prefill_tokens(turn_toks.data(), n_in, pos_ref, true, nullptr, want_surprise ? &surprise_slice : nullptr);
        const double pref_ms = Qwen4MoeRuntime::now_ms() - tp0;
        pos_ref += n_in;

        std::array<std::array<uint32_t, 256>, 40> qhits{};
        for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) qhits[static_cast<std::size_t>(l)] = rt.layers[static_cast<std::size_t>(l)].exp_profile_hits;
        const MoeFpSig q_sig = moe_fp_build_signature(qhits, n_in);
        float sem_sc = 0.0f;
        const auto routed = ue_lib.route_semantic_moe(q_sig, decode_tok_fn, moe_sem_thresh, &sem_sc);

        if (routed.doc_idx < 0 || routed.inj.num_chunks <= 0) {
            // Miss -> 0 ms wasted! Continue directly to decode from already-computed logits
            run_turn(turn_toks, pos_ref, true, nullptr, nullptr, true, pref_ms);
            return;
        }

        // Semantic Hit! Rollback to pos_before (~1 ms), splice DOC BEFORE Q_full (3/3 guaranteed per Exp #8b!)
        std::memcpy(rt.dn_state.data(), rt.dn_state_snap[0].data(), rt.dn_state.byte_size());
        std::memcpy(rt.dn_conv_state.data(), rt.dn_conv_state_snap[0].data(), rt.dn_conv_state.byte_size());
        std::memcpy(rt.ple_conv_state.data(), saved_ple_conv.data(), saved_ple_conv.size() * sizeof(float));
        std::memcpy(rt.last_trunk_h.data(), saved_trunk_h.data(), saved_trunk_h.size() * sizeof(float));
        for (std::size_t g = 0; g < rt.idx_k_raw.size(); ++g) {
            if (!saved_idx_k_raw[g].empty()) {
                std::memcpy(rt.idx_k_raw[g].data(), saved_idx_k_raw[g].data(), saved_idx_k_raw[g].size() * sizeof(float));
            }
        }
        rt.has_last_trunk_h = had_trunk_h;
        rt.mtp.kv_valid_start = mtp_valid_before;
        if (static_cast<int>(rt.token_history.size()) > pos_before) {
            rt.token_history.resize(static_cast<std::size_t>(pos_before));
        }
        pos_ref = pos_before;

        sync_active_user_engram(routed.doc_idx);
        last_ue_inj = routed.inj;
        last_moe_sem_score = sem_sc;
        surprise_slice = PrefillSurpriseSlice{};
        std::vector<int32_t> turn_toks2;
        std::function<void()> on_after2;
        prepare_ue_qsa_turn(pre_before_ue, user_text, post_user, pos_ref, turn_toks2, want_surprise, surprise_slice, on_after2);
        run_turn(turn_toks2, pos_ref, true, want_surprise ? &surprise_slice : nullptr, on_after2);
    };

    // Persistent NVMe cache for system_prompt prefix (~20 ms load instead of ~7-9 s prefill on every start / /reset)
    auto load_or_build_sysprompt_cache = [&](int &pos_ref, bool &sys_primed_ref, bool quiet) -> bool {
        sys_primed_ref = false;
        if (system_prompt.empty() || native_mode) return false;
        const std::string sys_prefix = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        const std::vector<int32_t> sys_toks = gguf.encode(sys_prefix);
        if (sys_toks.empty() || static_cast<int>(sys_toks.size()) >= max_seq - 64) return false;

        const std::string key = sys_prefix + "|seq=" + std::to_string(max_seq) +
                                "|q4hc=" + (use_q4_hc ? "1" : "0") +
                                "|mtp=" + (rt.mtp.loaded ? "1" : "0") +
                                "|df2=" + (rt.dflash2.loaded ? "1" : "0");
        const std::string spath = resolve_session_state_path("sysprompt_" + fnv1a_64_hex(key));
        std::error_code ec;
        if (std::filesystem::exists(spath, ec)) {
            int loaded_pos = 0;
            std::size_t nbytes = 0;
            std::string lerr;
            const double tl0 = Qwen4MoeRuntime::now_ms();
            if (load_qwen4_session_state(rt, spath, loaded_pos, &nbytes, &lerr) &&
                loaded_pos == static_cast<int>(sys_toks.size())) {
                pos_ref = loaded_pos;
                sys_primed_ref = true;
                if (!quiet) {
                    std::fprintf(stderr, "[SYSPROMPT-CACHE] Loaded %d tok from NVMe in %.1f ms (%.1f MiB)\n",
                                 loaded_pos, Qwen4MoeRuntime::now_ms() - tl0,
                                 static_cast<double>(nbytes) / (1024.0 * 1024.0));
                }
                return true;
            }
        }
        // Build once and save atomically to NVMe (~5-7 s first time, ~20 ms every time after)
        const bool saved_prof = rt.prefill_prof.enabled;
        rt.prefill_prof.enabled = false;
        const double tb0 = Qwen4MoeRuntime::now_ms();
        rt.prefill_tokens(sys_toks.data(), static_cast<int>(sys_toks.size()), 0, false, nullptr);
        rt.prefill_prof.enabled = saved_prof;
        pos_ref = static_cast<int>(sys_toks.size());
        sys_primed_ref = true;
        std::size_t nbytes = 0;
        std::string serr;
        if (save_qwen4_session_state(rt, pos_ref, spath, &nbytes, &serr) && !quiet) {
            std::fprintf(stderr, "[SYSPROMPT-CACHE] Built & saved %d tok (%.1f MiB in %.2f s) -> %s\n",
                         pos_ref, static_cast<double>(nbytes) / (1024.0 * 1024.0),
                         (Qwen4MoeRuntime::now_ms() - tb0) / 1e3,
                         std::filesystem::path(spath).filename().c_str());
        }
        return true;
    };

    if (json_chat) {
        int pos = 0;
        bool first_turn = true;
        bool sys_primed = false;
        if (!load_state_arg.empty()) {
            const std::string spath = resolve_session_state_path(load_state_arg);
            std::size_t nbytes = 0;
            std::string err;
            const double ts0 = Qwen4MoeRuntime::now_ms();
            if (load_qwen4_session_state(rt, spath, pos, &nbytes, &err)) {
                first_turn = (pos == 0);
                sys_primed = (pos > 0);
                if (!json_chat) {
                    std::printf("%s[Loaded session %s: ctx %d/%d, %.1f MiB in %.0f ms]%s\n",
                                C_GRN, spath.c_str(), pos, max_seq,
                                static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                Qwen4MoeRuntime::now_ms() - ts0, C_RST);
                }
            } else if (!json_chat) {
                std::printf("%s[Error --load-state: %s]%s\n", C_RED, err.c_str(), C_RST);
            }
        } else {
            load_or_build_sysprompt_cache(pos, sys_primed, false);
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "QUIT" || line == "/quit") break;
            if (line == "RESET" || line == "/reset") {
                rt.reset_state();
                pos = 0;
                first_turn = true;
                std::printf("{\"type\":\"reset_ok\"}\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("SAVE_STATE ", 0) == 0) {
                const std::string spath = resolve_session_state_path(line.substr(11), true);
                std::size_t nbytes = 0;
                std::string err;
                const double ts0 = Qwen4MoeRuntime::now_ms();
                if (save_qwen4_session_state(rt, pos, spath, &nbytes, &err)) {
                    std::printf("{\"type\":\"state_saved\",\"path\":\"%s\",\"pos\":%d,\"mib\":%.1f,\"ms\":%.0f}\n",
                                json_escape(spath).c_str(), pos, static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                Qwen4MoeRuntime::now_ms() - ts0);
                } else {
                    std::printf("{\"type\":\"state_err\",\"error\":\"%s\"}\n", json_escape(err).c_str());
                }
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("LOAD_STATE ", 0) == 0) {
                const std::string spath = resolve_session_state_path(line.substr(11), true);
                std::size_t nbytes = 0;
                std::string err;
                const double ts0 = Qwen4MoeRuntime::now_ms();
                if (load_qwen4_session_state(rt, spath, pos, &nbytes, &err)) {
                    first_turn = (pos == 0);
                    std::printf("{\"type\":\"state_loaded\",\"path\":\"%s\",\"pos\":%d,\"max_seq\":%d,\"mib\":%.1f,\"ms\":%.0f}\n",
                                json_escape(spath).c_str(), pos, max_seq, static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                Qwen4MoeRuntime::now_ms() - ts0);
                } else {
                    std::printf("{\"type\":\"state_err\",\"error\":\"%s\"}\n", json_escape(err).c_str());
                }
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("SET ", 0) == 0) {
                std::string args_s = line.substr(4);
                std::size_t p0 = 0;
                while (p0 < args_s.size()) {
                    std::size_t p1 = args_s.find(' ', p0);
                    if (p1 == std::string::npos) p1 = args_s.size();
                    std::string kv = args_s.substr(p0, p1 - p0);
                    p0 = p1 + 1;
                    const std::size_t eq = kv.find('=');
                    if (eq == std::string::npos) continue;
                    const std::string k = kv.substr(0, eq);
                    const std::string v = kv.substr(eq + 1);
                    if      (k == "no_think") no_think = (v == "1" || v == "true");
                    else if (k == "temp")     temp = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "rp")       repeat_penalty = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "gen")      max_gen = std::clamp(std::atoi(v.c_str()), 32, 2048);
                    else if (k == "mtp")      mtp_active = (v == "1" || v == "true") && rt.mtp.loaded;
                    else if (k == "k2")       use_mtp_k2 = (v == "1" || v == "true");
                    else if (k == "conf")     mtp_conf_thresh = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "k2_conf")  mtp_k2_conf = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "moe_top_p") rt.moe_top_p = std::clamp(static_cast<float>(std::atof(v.c_str())), 0.50f, 1.0f);
                    else if (k == "think_budget") think_budget = std::clamp(std::atoi(v.c_str()), 0, 8192);
                }
                std::printf("{\"type\":\"set_ok\",\"no_think\":%s,\"temp\":%.2f,\"mtp\":%s,\"mtp_k2\":%s}\n",
                            no_think ? "true" : "false", temp, mtp_active ? "true" : "false", use_mtp_k2 ? "true" : "false");
                std::fflush(stdout);
                continue;
            }
            std::string user_msg = (line.rfind("MSG ", 0) == 0) ? unescape_msg_line(line.substr(4)) : line;
            if (user_msg.empty()) continue;

            std::string turn;
            if (first_turn) {
                if (!sys_primed && !system_prompt.empty()) turn += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
                first_turn = false;
            } else {
                turn += "<|im_end|>\n";
            }
            turn += "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
            turn += no_think ? "<think>\n\n</think>\n\n" : "<think>";
            run_turn(gguf.encode(turn), pos, true);
        }
    } else if (chat_mode) {
        auto print_help = [&]() {
            std::printf(
                "\n%s╭─ %sQwen4-57B CLI Commands%s %s────────────────────────────────────────────────────────╮%s\n"
                "%s│%s  %s/think [dim|hide|off]%s  thinking mode (dim=box, hide=spinner, off=no think)\n"
                "%s│%s  %s/budget <N>%s            <think> token limit (default 512, 0=unlimited)\n"
                "%s│%s  %s/code%s / %s/chat%s          quick preset: Code (T=0.0) / Chat (T=0.70)\n"
                "%s│%s  %s/temp <F>%s / %s/gen <N>%s   temperature (0.0–2.0) / max response tokens\n"
                "%s│%s  %s/copy%s                  copy last reply to system clipboard\n"
                "%s│%s  %s/file <path>%s           load a code/document file into a question\n"
                "%s│%s  %s/paste%s                 multiline mode (end with /end)\n"
                "%s│%s  %s/save <path.md>%s        export full conversation to Markdown\n"
                "%s│%s  %s/save-state <name>%s     save KV/DeltaNet state to NVMe (~20 ms)\n"
                "%s│%s  %s/load-state <name>%s     resume session from NVMe without re-prefill\n"
                "%s│%s  %s/states%s                list saved sessions (~/.cache/n100-sessions/)\n"
                "%s│%s  %s/engrams%s / %s/engram <x>%s list and switch .engram_delta (name|auto|off|rescan)\n"
                "%s│%s  %s/ingest <file> [name]%s  compile PDF/DOCX/ODT/EPUB/CSV/TXT/MD to .engram_delta\n"
                "%s│%s  %s/remember <text>%s       persist a fact/rule to .engram_delta (NVMe)\n"
                "%s│%s  %s/notes [rm <N>|clear]%s  list or remove saved notes from /remember\n"
                "%s│%s  %s/status%s / %s/stats%s       hardware & context status / detailed layer timings\n"
                "%s│%s  %s/reset%s / %s/clear%s / %s/quit%s clear conversation memory / screen / exit\n"
                "%s│%s  %sCtrl+C%s interrupts generation • %sCtrl+Shift+V%s pastes a block\n"
                "%s╰───────────────────────────────────────────────────────────────────────────────╯%s\n",
                pal.border, pal.hdr, pal.rst, pal.border, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.user, pal.rst, pal.user, pal.rst, pal.user, pal.rst,
                pal.border, pal.rst, pal.warn, pal.rst, pal.hdr, pal.rst,
                pal.border, pal.rst);
        };
        if (use_ansi) {
            std::printf("%s  Ask a question, paste a block (%sCtrl+Shift+V%s) or type %s/help%s • %s/ingest%s • %s/notes%s • %s/engrams%s • %sCtrl+C%s interrupts\n",
                        pal.think, pal.hdr, pal.think, pal.user, pal.think, pal.user, pal.think,
                        pal.user, pal.think, pal.user, pal.think, pal.warn, pal.rst);
        } else {
            std::printf("\nQwen4-35B-A3B (57B w/ Engram) ready! Type a question or /help.\n");
        }

        // Enable terminal bracketed paste (\033[?2004h) on interactive TTYs with RAII cleanup!
        const bool enable_bpaste = use_ansi && (::isatty(STDIN_FILENO) != 0);
        struct BracketedPasteGuard {
            bool active = false;
            explicit BracketedPasteGuard(bool on) : active(on) {
                if (active) { g_bpaste_on = 1; std::printf("\033[?2004h"); std::fflush(stdout); }
            }
            ~BracketedPasteGuard() {
                if (active) { g_bpaste_on = 0; std::printf("\033[?2004l"); std::fflush(stdout); }
            }
        } bp_guard(enable_bpaste);

        n100_tui::LineEditor line_editor;

        int pos = 0;
        bool first_turn = true;
        bool sys_primed = false;
        if (!load_state_arg.empty()) {
            const std::string spath = resolve_session_state_path(load_state_arg);
            std::size_t nbytes = 0;
            std::string err;
            const double ts0 = Qwen4MoeRuntime::now_ms();
            if (load_qwen4_session_state(rt, spath, pos, &nbytes, &err)) {
                first_turn = (pos == 0);
                sys_primed = (pos > 0);
                if (!json_chat) {
                    std::printf("%s[Loaded session %s: ctx %d/%d, %.1f MiB in %.0f ms]%s\n",
                                C_GRN, spath.c_str(), pos, max_seq,
                                static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                Qwen4MoeRuntime::now_ms() - ts0, C_RST);
                }
            } else if (!json_chat) {
                std::printf("%s[Error --load-state: %s]%s\n", C_RED, err.c_str(), C_RST);
            }
        } else {
            load_or_build_sysprompt_cache(pos, sys_primed, false);
        }
        std::string line;
        std::vector<std::pair<std::string, std::string>> transcript;
        while (true) {
            std::string input_prompt;
            if (use_ansi) {
                std::printf("\n");
                std::fflush(stdout);
                input_prompt = std::string(pal.user) + ">" + pal.rst + " ";
            } else {
                input_prompt = "\n> ";
            }
            if (!line_editor.readline(input_prompt, 2, line, use_ansi, pal.think, pal.rst)) break;
            if (line.empty()) continue;
            line_editor.add_history(line);
            if (line == "/quit" || line == "/exit") break;
            if (line == "/help" || line == "/?") { print_help(); continue; }
            if (line == "/clear") { std::printf("\033[2J\033[H"); std::fflush(stdout); continue; }
            if (line == "/copy") {
                if (last_answer_text.empty()) {
                    std::printf("%s  [No reply to copy]%s\n", pal.warn, pal.rst);
                } else if (n100_tui::copy_text_to_clipboard(last_answer_text)) {
                    std::printf("%s  ✓ Copied last reply to clipboard (%zu B)%s\n",
                                pal.ok, last_answer_text.size(), pal.rst);
                } else {
#if DEE_OS_DARWIN
                    std::printf("%s  [pbcopy failed]%s\n", pal.warn, pal.rst);
#else
                    std::printf("%s  [Missing xclip/xsel — install: sudo apt install xclip]%s\n", pal.warn, pal.rst);
#endif
                }
                continue;
            }
            if (line == "/code") {
                temp = 0.0f; repeat_penalty = 1.0f; presence_penalty = 0.0f;
                std::printf("%s  ✓ Preset Code / Math (T=0.00, rp=1.00, presence=0.00)%s\n", pal.ok, pal.rst);
                continue;
            }
            if (line == "/chat" || line == "/pl") {
                temp = 0.70f; repeat_penalty = 1.10f; presence_penalty = 0.50f;
                std::printf("%s  ✓ Preset Chat (T=0.70, rp=1.10, presence=0.50)%s\n", pal.ok, pal.rst);
                continue;
            }
            if (line == "/engrams") {
                if (ue_lib.empty()) {
                    std::printf("%s  [No .engram_delta files loaded — use --user-engram or --user-engram-dir]%s\n",
                                pal.think, pal.rst);
                } else {
                    const char *mstr = (ue_lib.mode == UserEngramLibMode::AUTO) ? "AUTO"
                                     : (ue_lib.mode == UserEngramLibMode::PINNED ? "PINNED" : "OFF");
                    std::printf("%s  User-Engram library (%s, %zu file(s)):%s\n",
                                pal.hdr, mstr, ue_lib.entries().size(), pal.rst);
                    for (std::size_t i = 0; i < ue_lib.entries().size(); ++i) {
                        const auto &e = ue_lib.entries()[i];
                        const bool is_act = (static_cast<int>(i) == ue_lib.active_io_idx && rt.user_engram_enabled);
                        const bool is_pin = (ue_lib.mode == UserEngramLibMode::PINNED && static_cast<int>(i) == ue_lib.pinned_idx);
                        std::printf("    %s%-24s%s  %5.1f MiB · %u/%u entries · %u SAM tok%s%s\n",
                                    is_act ? pal.ok : pal.user, e.name.c_str(), pal.rst,
                                    static_cast<double>(e.file_bytes) / (1024.0 * 1024.0),
                                    e.hdr.n_entries, e.hdr.n_buckets, e.hdr.n_sam_tokens,
                                    is_pin ? "  [PINNED]" : "", is_act ? "  [ACTIVE]" : "");
                    }
                }
                continue;
            }
            if (line == "/engram" || line.rfind("/engram ", 0) == 0) {
                std::string arg = (line.size() > 8) ? line.substr(8) : "";
                if (arg.empty()) {
                    const char *mstr = (ue_lib.mode == UserEngramLibMode::AUTO) ? "auto"
                                     : (ue_lib.mode == UserEngramLibMode::PINNED ? "pinned" : "off");
                    std::printf("%s  [User-Engram: mode=%s, active=%s | Usage: /engram <name|auto|off|rescan>]%s\n",
                                pal.think, mstr, ue_lib.active_name().c_str(), pal.rst);
                } else if (arg == "off") {
                    ue_lib.set_off();
                    sync_active_user_engram(-1);
                    std::printf("%s  ✓ User-Engram disabled (0 I/O & prefill overhead)%s\n", pal.ok, pal.rst);
                } else if (arg == "auto") {
                    if (ue_lib.empty()) {
                        std::printf("%s  [No .engram_delta files in library]%s\n", pal.warn, pal.rst);
                    } else {
                        ue_lib.set_auto();
                        std::printf("%s  ✓ User-Engram: AUTO mode (%zu doc(s))%s\n",
                                    pal.ok, ue_lib.entries().size(), pal.rst);
                    }
                } else if (arg == "rescan") {
                    if (ue_lib.source_dir.empty()) {
                        std::printf("%s  [Missing --user-engram-dir]%s\n", pal.warn, pal.rst);
                    } else {
                        const int n = ue_lib.scan_directory(ue_lib.source_dir, decode_tok_fn);
                        std::printf("%s  ✓ Rescanned directory %s (%d .engram_delta file(s))%s\n",
                                    pal.ok, ue_lib.source_dir.c_str(), n, pal.rst);
                    }
                } else if (ue_lib.pin_by_name(arg)) {
                    sync_active_user_engram(ue_lib.pinned_idx);
                    std::printf("%s  ✓ Switched User-Engram to: %s (no restart)%s\n",
                                pal.ok, ue_lib.active_name().c_str(), pal.rst);
                } else {
                    std::printf("%s  [Document '%s' not found — type /engrams to list]%s\n",
                                pal.warn, arg.c_str(), pal.rst);
                }
                continue;
            }
            if (line == "/remember" || line.rfind("/remember ", 0) == 0) {
                std::string note = (line.size() > 10) ? line.substr(10) : "";
                while (!note.empty() && (note.front() == ' ' || note.front() == '\t')) note.erase(note.begin());
                if (note.empty()) {
                    std::printf("%s  [Usage: /remember <fact or rule to persist on NVMe>]%s\n", pal.think, pal.rst);
                    continue;
                }
                // Choose target .engram_delta: pinned file, or <dir>/session_notes.engram_delta, or ~/.cache/n100-engrams/session_notes.engram_delta
                std::string target_path;
                if (ue_lib.mode == UserEngramLibMode::PINNED && ue_lib.pinned_idx >= 0 &&
                    static_cast<std::size_t>(ue_lib.pinned_idx) < ue_lib.entries().size()) {
                    target_path = ue_lib.entries()[static_cast<std::size_t>(ue_lib.pinned_idx)].path;
                } else if (!ue_lib.source_dir.empty()) {
                    target_path = (std::filesystem::path(ue_lib.source_dir) / "session_notes.engram_delta").string();
                } else {
                    const char *home = std::getenv("HOME");
                    std::filesystem::path dir = home ? (std::filesystem::path(home) / ".cache" / "n100-engrams")
                                                     : std::filesystem::path("/tmp/n100-engrams");
                    target_path = (dir / "session_notes.engram_delta").string();
                }

                const double tr0 = Qwen4MoeRuntime::now_ms();
                const std::vector<int32_t> note_toks = gguf.encode("[NOTATKA] " + note + "\n");
                alignas(32) float ctx_vec[Qwen4MoeRuntime::D_MODEL]{};
                const std::size_t te_rb = ggml_row_bytes(rt.tok_embd_type, Qwen4MoeRuntime::D_MODEL);
                const float inv_n = 1.0f / static_cast<float>(std::max<std::size_t>(1, note_toks.size()));
                for (int32_t tid : note_toks) {
                    if (tid < 0 || tid >= rt.vocab_size) continue;
                    alignas(32) float emb[Qwen4MoeRuntime::D_MODEL];
                    dequant_row_ggml(rt.tok_embd_ptr + static_cast<std::size_t>(tid) * te_rb,
                                     rt.tok_embd_type, emb, Qwen4MoeRuntime::D_MODEL);
                    for (int d = 0; d < Qwen4MoeRuntime::D_MODEL; ++d) ctx_vec[d] += emb[d] * inv_n;
                }

                std::string aerr;
                if (!append_live_note_to_engram_delta(target_path, note_toks, ctx_vec, rt.ple_cfg.eos_token_id, 1024, &aerr)) {
                    std::printf("%s  [Error /remember: %s]%s\n", pal.err, aerr.c_str(), pal.rst);
                    continue;
                }
                const int idx = ue_lib.add_file(target_path, decode_tok_fn, &aerr);
                if (idx >= 0) {
                    if (ue_lib.mode == UserEngramLibMode::OFF) ue_lib.set_auto();
                    if (ue_lib.active_io_idx == idx || ue_lib.active_io_idx < 0) {
                        ue_lib.active_io_idx = -1; // Force reload of updated O_DIRECT fd + SAM tokens
                        sync_active_user_engram(idx);
                    }
                }
                const double tr_ms = Qwen4MoeRuntime::now_ms() - tr0;
                std::printf("%s  ✓ Remembered in %s (%zu tok, %.1f ms, VmRSS %.2f GiB) — active immediately!%s\n",
                            pal.ok, std::filesystem::path(target_path).filename().c_str(),
                            note_toks.size(), tr_ms, read_vmrss_mib() / 1024.0, pal.rst);
                continue;
            }
            if (line == "/ingest" || line.rfind("/ingest ", 0) == 0) {
                const std::string raw_args = (line.size() > 8) ? line.substr(8) : "";
                std::string src_file, alias;
                if (!parse_ingest_command_args(raw_args, src_file, alias)) {
                    std::printf("%s  [Usage: /ingest <path.pdf|.txt|.md> [optional_name]]%s\n", pal.think, pal.rst);
                    continue;
                }
                std::string out_dir = ue_lib.source_dir;
                if (out_dir.empty()) {
                    const char *home = std::getenv("HOME");
                    out_dir = home ? (std::filesystem::path(home) / "engrams").string() : "/tmp/n100-engrams";
                    ue_lib.source_dir = out_dir;
                }
                const std::string stem = alias.empty()
                    ? sanitize_engram_stem(std::filesystem::path(src_file).stem().string())
                    : alias;
                const std::string dst_file = (std::filesystem::path(out_dir) / (stem + ".engram_delta")).string();

                IngestSummary isum{};
                std::string ierr;
                if (!run_ingest_document(src_file, dst_file, &isum, &ierr)) {
                    std::printf("%s  [Error /ingest: %s]%s\n", pal.err, ierr.c_str(), pal.rst);
                    continue;
                }
                // Live ingest reuses iGPU/DeltaNet buffers -> reset chat KV/DeltaNet cleanly and re-prime system prompt
                rt.reset_state();
                pos = 0;
                first_turn = true;
                sys_primed = false;
                transcript.clear();
                assistant_history.clear();
                load_or_build_sysprompt_cache(pos, sys_primed, true);

                std::string lerr;
                const int idx = ue_lib.add_file(dst_file, decode_tok_fn, &lerr);
                if (idx < 0) {
                    std::printf("%s  [Saved, but load error: %s]%s\n", pal.err, lerr.c_str(), pal.rst);
                    continue;
                }
                if (ue_lib.mode == UserEngramLibMode::OFF) ue_lib.set_auto();
                ue_lib.active_io_idx = -1;
                sync_active_user_engram(idx);
                std::printf("%s  ✓ Added %s.engram_delta (%.2f MiB · %u/%u entries · %zu SAM tok · %.1f s · VmRSS %.2f GiB) — active in AUTO (chat context reset)%s\n",
                            pal.ok, stem.c_str(),
                            static_cast<double>(isum.out_bytes) / (1024.0 * 1024.0),
                            isum.n_entries, isum.n_buckets, isum.sam_tokens,
                            isum.elapsed_ms / 1e3, read_vmrss_mib() / 1024.0, pal.rst);
                continue;
            }
            if (line == "/notes" || line.rfind("/notes ", 0) == 0) {
                std::string arg = (line.size() > 7) ? line.substr(7) : "";
                while (!arg.empty() && (arg.front() == ' ' || arg.front() == '\t')) arg.erase(arg.begin());
                const std::filesystem::path ndir = resolve_notes_dir();
                const std::string manual_path = (ndir / "session_notes.engram_delta").string();
                const std::string auto_path   = (ndir / "auto_learned.engram_delta").string();

                auto manual_notes = load_session_notes_from_delta(manual_path, decode_tok_fn);
                auto auto_notes   = load_session_notes_from_delta(auto_path, decode_tok_fn);
                auto encode_note_fn = [&](const std::string &s) { return gguf.encode(s); };
                auto reload_or_drop = [&](const std::string &p, bool now_empty) {
                    if (now_empty) {
                        ue_lib.remove_by_path(p);
                        if (ue_lib.active_io_idx < 0) rt.disable_user_engram();
                    } else {
                        std::string aerr;
                        const int idx = ue_lib.add_file(p, decode_tok_fn, &aerr);
                        if (idx >= 0 && (ue_lib.active_io_idx == idx || ue_lib.active_io_idx < 0)) {
                            ue_lib.active_io_idx = -1;
                            sync_active_user_engram(idx);
                        }
                    }
                };

                const std::size_t total_notes = manual_notes.size() + auto_notes.size();
                if (arg.empty()) {
                    if (total_notes == 0) {
                        std::printf("%s  [No saved notes — use /remember <text> or state a fact in chat]%s\n",
                                    pal.think, pal.rst);
                    } else {
                        std::printf("%s  Saved notes (%zu: %zu [manual], %zu [auto]):%s\n",
                                    pal.hdr, total_notes, manual_notes.size(), auto_notes.size(), pal.rst);
                        std::size_t num = 1;
                        for (const auto &n : manual_notes) {
                            std::printf("    %s%zu.%s %s[manual]%s %s\n", pal.user, num++, pal.rst, pal.ok, pal.rst, n.c_str());
                        }
                        for (const auto &n : auto_notes) {
                            std::printf("    %s%zu.%s %s[auto]%s   %s\n", pal.user, num++, pal.rst, pal.warn, pal.rst, n.c_str());
                        }
                        std::printf("%s  (Use /notes rm <n>, /notes clear [auto|manual])%s\n", pal.think, pal.rst);
                    }
                    continue;
                }
                if (arg == "clear" || arg == "clear auto" || arg == "clear manual") {
                    const bool clr_manual = (arg == "clear" || arg == "clear manual");
                    const bool clr_auto   = (arg == "clear" || arg == "clear auto");
                    std::string rerr;
                    bool ok = true;
                    if (clr_manual) {
                        ok = rewrite_session_notes_delta(manual_path, {}, encode_note_fn, embed_note_tokens,
                                                         rt.ple_cfg.eos_token_id, 1024, &rerr) && ok;
                        reload_or_drop(manual_path, true);
                    }
                    if (clr_auto) {
                        ok = rewrite_session_notes_delta(auto_path, {}, encode_note_fn, embed_note_tokens,
                                                         rt.ple_cfg.eos_token_id, 1024, &rerr) && ok;
                        reload_or_drop(auto_path, true);
                    }
                    if (!ok) {
                        std::printf("%s  [Error /notes clear: %s]%s\n", pal.err, rerr.c_str(), pal.rst);
                    } else {
                        std::printf("%s  ✓ Cleared notes (%s).%s\n", pal.ok,
                                    (arg == "clear") ? "manual + auto" : arg.c_str(), pal.rst);
                    }
                    continue;
                }
                if (arg.rfind("rm ", 0) == 0) {
                    const int num = std::atoi(arg.substr(3).c_str());
                    if (num < 1 || static_cast<std::size_t>(num) > total_notes) {
                        std::printf("%s  [Invalid note number: %d (available 1..%zu)]%s\n",
                                    pal.err, num, total_notes, pal.rst);
                        continue;
                    }
                    const std::size_t idx0 = static_cast<std::size_t>(num - 1);
                    const bool is_auto = (idx0 >= manual_notes.size());
                    std::string removed;
                    std::string rerr;
                    if (!is_auto) {
                        removed = manual_notes[idx0];
                        manual_notes.erase(manual_notes.begin() + static_cast<std::ptrdiff_t>(idx0));
                        if (!rewrite_session_notes_delta(manual_path, manual_notes, encode_note_fn, embed_note_tokens,
                                                         rt.ple_cfg.eos_token_id, 1024, &rerr)) {
                            std::printf("%s  [Error /notes rm: %s]%s\n", pal.err, rerr.c_str(), pal.rst);
                            continue;
                        }
                        reload_or_drop(manual_path, manual_notes.empty());
                    } else {
                        const std::size_t aidx = idx0 - manual_notes.size();
                        removed = auto_notes[aidx];
                        auto_notes.erase(auto_notes.begin() + static_cast<std::ptrdiff_t>(aidx));
                        if (!rewrite_session_notes_delta(auto_path, auto_notes, encode_note_fn, embed_note_tokens,
                                                         rt.ple_cfg.eos_token_id, 1024, &rerr)) {
                            std::printf("%s  [Error /notes rm: %s]%s\n", pal.err, rerr.c_str(), pal.rst);
                            continue;
                        }
                        reload_or_drop(auto_path, auto_notes.empty());
                    }
                    std::printf("%s  ✓ Removed note #%d [%s] (%zu remaining): %s%s\n",
                                pal.ok, num, is_auto ? "auto" : "manual",
                                manual_notes.size() + auto_notes.size(), removed.c_str(), pal.rst);
                    continue;
                }
                std::printf("%s  [Usage: /notes | /notes rm <n> | /notes clear [auto|manual]]%s\n", pal.think, pal.rst);
                continue;
            }
            if (line == "/reset") {
                rt.reset_state(); pos = 0; first_turn = true; sys_primed = false; transcript.clear(); assistant_history.clear();
                load_or_build_sysprompt_cache(pos, sys_primed, true);
                std::printf("%s[Context and DeltaNet/KV state cleared]%s\n", C_YLW, C_RST);
                continue;
            }
            if (line.rfind("/save-state ", 0) == 0) {
                const std::string spath = resolve_session_state_path(line.substr(12));
                std::size_t nbytes = 0;
                std::string err;
                const double ts0 = Qwen4MoeRuntime::now_ms();
                if (save_qwen4_session_state(rt, pos, spath, &nbytes, &err)) {
                    std::printf("%s[Saved session state -> %s (ctx %d, %.1f MiB in %.0f ms)]%s\n",
                                C_GRN, spath.c_str(), pos,
                                static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                Qwen4MoeRuntime::now_ms() - ts0, C_RST);
                } else {
                    std::printf("%s[Error /save-state: %s]%s\n", C_RED, err.c_str(), C_RST);
                }
                continue;
            }
            if (line.rfind("/load-state ", 0) == 0) {
                const std::string spath = resolve_session_state_path(line.substr(12));
                std::size_t nbytes = 0;
                std::string err;
                const double ts0 = Qwen4MoeRuntime::now_ms();
                if (load_qwen4_session_state(rt, spath, pos, &nbytes, &err)) {
                    first_turn = (pos == 0);
                    transcript.clear();
                    assistant_history.clear();
                    std::printf("%s[Loaded session state <- %s (ctx %d/%d, %.1f MiB in %.0f ms)]%s\n",
                                C_GRN, spath.c_str(), pos, max_seq,
                                static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                Qwen4MoeRuntime::now_ms() - ts0, C_RST);
                } else {
                    std::printf("%s[Error /load-state: %s]%s\n", C_RED, err.c_str(), C_RST);
                }
                continue;
            }
            if (line == "/states") {
                const char *home = std::getenv("HOME");
                std::filesystem::path dir = home ? (std::filesystem::path(home) / ".cache" / "n100-sessions")
                                                 : std::filesystem::path("/tmp/n100-sessions");
                std::error_code ec;
                int cnt = 0;
                if (std::filesystem::exists(dir, ec)) {
                    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
                        if (entry.is_regular_file() && entry.path().extension() == ".n100state") {
                            const double mib = static_cast<double>(entry.file_size(ec)) / (1024.0 * 1024.0);
                            std::printf("  %s%-28s%s  %6.1f MiB\n", C_CYAN, entry.path().stem().c_str(), C_RST, mib);
                            ++cnt;
                        }
                    }
                }
                if (cnt == 0) std::printf("%s[No saved sessions in %s]%s\n", C_DIM, dir.c_str(), C_RST);
                continue;
            }
            if (line == "/stats" || line.rfind("/stats ", 0) == 0) {
                std::string arg = (line.size() > 7) ? line.substr(7) : "";
                if (arg == "full")         stats_mode = StatsMode::FULL;
                else if (arg == "off")     stats_mode = StatsMode::OFF;
                else if (arg == "compact") stats_mode = StatsMode::COMPACT;
                else {
                    stats_mode = (stats_mode == StatsMode::COMPACT) ? StatsMode::FULL
                               : (stats_mode == StatsMode::FULL)    ? StatsMode::OFF
                                                                    : StatsMode::COMPACT;
                }
                std::printf("%s[Stats mode: %s]%s\n", C_DIM,
                            stats_mode == StatsMode::COMPACT ? "compact" :
                            stats_mode == StatsMode::FULL    ? "full" : "off", C_RST);
                continue;
            }
            if (line == "/status") {
                const double tc = read_cpu_temp_c();
                const int sw = read_process_swap_mib();
                const char *tv = (think_view == 0) ? "off" : (think_view == 1 ? "dim" : "hide");
                std::printf("%s[Status] ctx %d/%d (%.1f%%) | VmRSS %.2f GiB | Avail %.2f GiB | VmSwap %d MiB | CPU %.0f°C | T=%.2f | rp=%.2f | pres=%.2f | gen=%d | think=%s (budget=%d) | MoE-Spec=%d%s\n",
                            C_DIM, pos, max_seq, 100.0 * pos / std::max(1, max_seq),
                            read_vmrss_mib() / 1024.0, read_mem_available_mib() / 1024.0, sw, tc,
                            temp, repeat_penalty, presence_penalty, max_gen, tv, think_budget, rt.moe_spec_budget, C_RST);
                continue;
            }
            if (line.rfind("/budget ", 0) == 0) {
                think_budget = std::clamp(std::atoi(line.c_str() + 8), 0, 8192);
                std::printf("%s[Think budget <think>: %d tok%s]%s\n", C_DIM, think_budget, think_budget == 0 ? " (unlimited)" : "", C_RST);
                continue;
            }
            if (line == "/think" || line.rfind("/think ", 0) == 0) {
                std::string arg = (line.size() > 7) ? line.substr(7) : "";
                if (arg.empty()) {
                    think_view = (think_view + 1) % 3;
                } else if (arg == "off")  think_view = 0;
                else if (arg == "dim")    think_view = 1;
                else if (arg == "hide")   think_view = 2;
                no_think = (think_view == 0);
                const char *tv = (think_view == 0) ? "off (no <think>)" : (think_view == 1 ? "dim (gray text)" : "hide (counter only)");
                std::printf("%s[Thinking mode: %s]%s\n", C_DIM, tv, C_RST);
                continue;
            }
            if (line == "/temp" || line.rfind("/temp ", 0) == 0) {
                if (line.size() <= 6) {
                    std::printf("%s[Usage: /temp 0.70 (current: T=%.2f, rp=%.2f, presence=%.2f)]%s\n",
                                C_DIM, temp, repeat_penalty, presence_penalty, C_RST);
                    continue;
                }
                temp = std::clamp(static_cast<float>(std::atof(line.c_str() + 6)), 0.0f, 2.0f);
                if (!no_think) presence_penalty = (temp <= 1e-4f) ? 0.0f : (temp < 0.4f ? 0.15f : 0.50f);
                std::printf("%s[T=%.2f, rp=%.2f, presence=%.2f]%s\n", C_DIM, temp, repeat_penalty, presence_penalty, C_RST);
                continue;
            }
            if (line.rfind("/gen ", 0) == 0) {
                max_gen = std::clamp(std::atoi(line.c_str() + 5), 32, 8192);
                std::printf("%s[Response limit set to %d tokens]%s\n", C_DIM, max_gen, C_RST);
                continue;
            }
            if (line.rfind("/save ", 0) == 0) {
                const std::string spath = line.substr(6);
                std::ofstream out(spath);
                if (!out) { std::printf("%s[Cannot write to: %s]%s\n", C_RED, spath.c_str(), C_RST); continue; }
                for (const auto &kv : transcript) {
                    out << "### User\n\n" << kv.first << "\n\n### Qwen4-57B\n\n" << kv.second << "\n\n---\n\n";
                }
                std::printf("%s[Saved %zu turn(s) to %s]%s\n", C_GRN, transcript.size(), spath.c_str(), C_RST);
                continue;
            }
            if (line == "/paste") {
                std::printf("%s[Multiline mode — paste text, finish with /end]%s\n", C_DIM, C_RST);
                std::string multi, ml;
                while (std::getline(std::cin, ml)) {
                    if (!ml.empty() && ml.back() == '\r') ml.pop_back();
                    if (ml == "/end") break;
                    if (!multi.empty()) multi.push_back('\n');
                    multi += ml;
                }
                if (multi.empty()) continue;
                line = std::move(multi);
            } else if (line.rfind("/file ", 0) == 0) {
                std::string fpath = line.substr(6);
                if (!fpath.empty() && fpath[0] == '~') {
                    if (const char *home = std::getenv("HOME")) fpath = std::string(home) + fpath.substr(1);
                }
                std::ifstream pf(fpath, std::ios::binary);
                if (!pf) { std::printf("%s[Cannot open file: %s]%s\n", C_RED, fpath.c_str(), C_RST); continue; }
                std::string content((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
                std::printf("%s[Loaded %zu B from %s — enter question (Enter = summarize)]%s\n%sQuestion ›%s ",
                            C_DIM, content.size(), fpath.c_str(), C_RST, C_CYAN, C_RST);
                std::fflush(stdout);
                std::string q;
                if (!std::getline(std::cin, q)) break;
                if (q.empty()) q = "Analyze and concisely summarize the file above.";
                line = "File (" + fpath + "):\n```\n" + content + "\n```\n\n" + q;
            }

            last_ue_inj = UserEngramInjectResult{};
            if (ue_lib.mode != UserEngramLibMode::OFF && !ue_lib.empty()) {
                std::vector<std::string> prev_qs;
                const std::size_t n_prev = std::min<std::size_t>(transcript.size(), 2);
                for (std::size_t i = transcript.size() - n_prev; i < transcript.size(); ++i) {
                    prev_qs.push_back(transcript[i].first);
                }
                const auto routed = ue_lib.route_query(line, prev_qs, decode_tok_fn,
                                                       ue_inject_chunks, ue_chunk_toks, ue_max_ctx, ue_min_score, ue_min_gap);
                if (routed.doc_idx >= 0) {
                    sync_active_user_engram(routed.doc_idx);
                    last_ue_inj = routed.inj;
                }
            }

            std::string pre_before_ue;
            if (first_turn) {
                if (!sys_primed && !system_prompt.empty()) pre_before_ue += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
                first_turn = false;
            } else {
                pre_before_ue += "<|im_end|>\n";
            }
            pre_before_ue += "<|im_start|>user\n";
            const std::string post_user = std::string("<|im_end|>\n<|im_start|>assistant\n") +
                                          (no_think ? "<think>\n\n</think>\n\n" : "<think>");

            PrefillSurpriseSlice surprise_slice{};
            const bool want_surprise = (!surprise_gate.cap_reached() &&
                                        passes_declarative_prefilter(line, surprise_gate.cfg));
            if (no_think) { std::printf("\n%s● Qwen4-57B%s\n", pal.asst, pal.rst); std::fflush(stdout); }
            else          { std::printf("\n"); std::fflush(stdout); }
            run_turn_with_moe_fallback(pre_before_ue, line, post_user, pos, want_surprise, surprise_slice);
            if (want_surprise) try_auto_learn_fact(line, surprise_slice);
            transcript.push_back({line, last_answer_text});
        }
        save_hot_expert_profile(rt, hot_profile_path);
        if (use_suffix_spec) cross_sam.save_if_dirty(cross_sam_path, static_cast<uint32_t>(rt.vocab_size));
    } else {
        if (prompt.empty()) prompt = "What is the capital of France and Germany? Answer concisely.";
        int pos = 0;
        bool sys_primed = false;
        load_or_build_sysprompt_cache(pos, sys_primed, false);

        last_ue_inj = UserEngramInjectResult{};
        if (ue_lib.mode != UserEngramLibMode::OFF && !ue_lib.empty()) {
            const auto routed = ue_lib.route_query(prompt, {}, decode_tok_fn,
                                                   ue_inject_chunks, ue_chunk_toks, ue_max_ctx, ue_min_score, ue_min_gap);
            if (routed.doc_idx >= 0) {
                sync_active_user_engram(routed.doc_idx);
                last_ue_inj = routed.inj;
            }
        }
        std::string pre_before_ue;
        if (!sys_primed && !system_prompt.empty()) pre_before_ue += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        pre_before_ue += "<|im_start|>user\n";
        const std::string post_user = std::string("<|im_end|>\n<|im_start|>assistant\n") +
                                      (no_think ? "<think>\n\n</think>\n\n" : "<think>");

        PrefillSurpriseSlice surprise_slice{};
        const bool want_surprise = (!user_engram_dir.empty() && !surprise_gate.cap_reached() &&
                                    passes_declarative_prefilter(prompt, surprise_gate.cfg));
        std::printf("\n[GENERATION] (+%d cached sys) | Generating up to %d tokens...\n--- OUTPUT START ---\n",
                    pos, max_gen);
        run_turn_with_moe_fallback(pre_before_ue, prompt, post_user, pos, want_surprise, surprise_slice);
        if (want_surprise) try_auto_learn_fact(prompt, surprise_slice);
        std::printf("--- OUTPUT END ---\n");
    }
    if (rt.probe_teal && rt.teal_rows > 0) {
        const double inv = 100.0 / static_cast<double>(rt.teal_rows);
        std::printf("[TEAL-PROBE] rows=%llu | <|0.01*max|: %.1f%% | <|0.05*max|: %.1f%% | <|0.10*max|: %.1f%% | bottom-40%% ch L2 energy: %.2f%%\n",
                    static_cast<unsigned long long>(rt.teal_rows),
                    rt.teal_sum_lt1 * inv, rt.teal_sum_lt5 * inv, rt.teal_sum_lt10 * inv,
                    rt.teal_sum_bot40_l2 * inv);
    }
    return 0;
}
