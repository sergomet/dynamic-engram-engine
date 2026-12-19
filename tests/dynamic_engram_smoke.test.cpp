#include "platform/os.hpp"
#include "qwen4_cross_session_sam.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_suffix_spec.hpp"
#include "user_engram_context.hpp"
#include "user_engram_delta.hpp"
#include "user_engram_doc_extract.hpp"
#include "user_engram_ingest_v2.hpp"
#include "user_engram_kb_ops.hpp"
#include "user_engram_library.hpp"
#include "user_engram_qsa_kv.hpp"
#include "user_engram_surprise.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace n100;

static double read_self_vmrss_mib() { return n100::platform::process_rss_mib(); }

// Reversible whitespace-preserving tokenizer for self-contained unit testing (no 24 GB GGUF needed)
struct ReversibleTestTokenizer {
    std::unordered_map<std::string, int32_t> str2id;
    std::vector<std::string> id2str;

    int32_t intern(const std::string &piece) {
        auto it = str2id.find(piece);
        if (it != str2id.end()) return it->second;
        const int32_t id = static_cast<int32_t>(id2str.size());
        id2str.push_back(piece);
        str2id.emplace(piece, id);
        return id;
    }

    std::vector<int32_t> encode(const std::string &text) {
        std::vector<int32_t> toks;
        std::size_t i = 0;
        while (i < text.size()) {
            std::size_t j = i;
            if (text[i] == ' ' || text[i] == '\n') {
                ++j;
            } else {
                while (j < text.size() && text[j] != ' ' && text[j] != '\n') ++j;
                if (j < text.size() && text[j] == ' ') ++j;
            }
            toks.push_back(intern(text.substr(i, j - i)));
            i = j;
        }
        return toks;
    }

    std::string decode(int32_t id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= id2str.size()) return "";
        return id2str[static_cast<std::size_t>(id)];
    }
};

int main() {
    std::printf("=== Dynamic User-Engram (.engram_delta + SAM-Context Injection) Smoke Test ===\n");

    // 1) Generate ~55 KB Polish technical manual with a multi-column service table (STIGA ST 3256 P style)
    std::string doc;
    doc.reserve(64000);
    const char *sections[4] = {
        "Protokol KRYPTON-742 definiuje sterownik pompy kriogenicznej KRIOPUMP-X9 z maksymalnym cisnieniem roboczym 18.4 MPa oraz progiem alarmowym 19.2 MPa. ",
        "Procedura awaryjna ZAWOR-OMEGA-11 wymaga odciecia zasilania szyny 48V w czasie ponizej 120 ms i zapisu telemetrii do rejestru NVME-LOG-04. ",
        "Modul diagnostyczny SPEKTRUM-PL8 analizuje drgania lozysk ceramicznych przy czestotliwosci probkowania 64 kHz oraz temperaturze pracy -196 C. ",
        "Kalibracja czujnika HALOGEN-903 odbywa sie co 720 godzin roboczych z tolerancja bledu ponizej 0.015 procent na kanale referencyjnym REF-DELTA. "
    };
    for (int r = 0; r < 270; ++r) {
        doc += sections[r % 4];
        if (r == 40) {
            // Polish legend far away from the value table (multilingual manual layout)
            doc += "\nLEGENDA POLSKA | [1] Typ silnika | [2] Pojemnosc skokowa | [6] Paliwo | [8] Olej silnikowy | [10] Swieca zaplonowa.\n";
        }
        if (r == 180) {
            // Multilingual value table under model header: ~100 tokens of [1]..[6] BEFORE [8] and [10]!
            // A symmetric 50/50 160-token window around "ST 3256 P" (80 tok post) would cut off before [8]/[10],
            // while an asymmetric 20/80 window (128 tok post) + cross-table [8]/[10] linking captures them cleanly!
            doc += "\nTABELLA DATI TECNICI | Model ST 3256 P | "
                   "[1] Motore Loncin LC170FS quattro tempi benzina raffreddato ad aria forzata avviamento manuale | "
                   "[2] Cilindrata nominale 212 cm3 monocilindrico valvole in testa OHV | "
                   "[3] Potenza massima 4.4 kW a 3600 giri al minuto secondo norma SAE J1940 | "
                   "[4] Larghezza lavoro fresa neve 56 cm doppio stadio con coclea dentata in acciaio | "
                   "[5] Altezza bocca aspirazione neve 50 cm con slitte regolabili reversibili | "
                   "[6] Carburante benzina verde senza piombo minimo 95 ottani serbatoio 3.0 L | "
                   "[7] Trasmissione meccanica cinque marce avanti due retromarce ruote Snow Hog | "
                   "[8] Olio motore SAE 5W-30 capacita 0.6 L | "
                   "[10] Candela Torch F7RTC distanza elettrodi 0.7-0.8 mm.\n";
        }
        doc += "Sekcja numer " + std::to_string(r + 1) + " zatwierdzona przez inzyniera dyzurnego. "
               "Przed uzycia maszyny pierwsza liczba kontroli w czasie pracy musi byc sprawdzona.\n";
    }
    assert(doc.size() >= 50000);

    ReversibleTestTokenizer tok;
    const std::vector<int32_t> doc_toks = tok.encode(doc);
    std::printf("[1/6] Generated synthetic document: %zu B (%zu tokens)\n", doc.size(), doc_toks.size());

    // 2) Simulate sliding-window B=256 ingest with overlap=48 and verify O(1) RAM + zero overlap duplication
    const int chunk_size = 256;
    const int overlap = 48;
    const int stride = chunk_size - overlap;
    const double rss_before = read_self_vmrss_mib();

    UserEngramBuilder builder(4096);
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> ctx_vec(USER_ENGRAM_D_MODEL);
    for (float &v : ctx_vec) v = nd(rng);

    int off = 0;
    while (off < static_cast<int>(doc_toks.size())) {
        const int ch = std::min(chunk_size, static_cast<int>(doc_toks.size()) - off);
        const int skip = (off == 0) ? 0 : overlap;
        for (int b = skip; b < ch; ++b) {
            const int gpos = off + b;
            ctx_vec[static_cast<std::size_t>(doc_toks[static_cast<std::size_t>(gpos)] % USER_ENGRAM_D_MODEL)] += 0.25f;
            const uint64_t h = user_engram_ngram_hash(doc_toks.data(), gpos, -1);
            builder.observe_token(doc_toks[static_cast<std::size_t>(gpos)], h, ctx_vec.data(), 0.80f);
        }
        if (off + ch >= static_cast<int>(doc_toks.size())) break;
        off += stride;
    }
    const double rss_after = read_self_vmrss_mib();
    assert(builder.tokens_ingested() == doc_toks.size());
    assert(builder.n_entries() > 200);
    assert(rss_after - rss_before < 64.0);

    const std::string delta_path = "/tmp/smoke_test_50kb.engram_delta";
    std::size_t written_bytes = 0;
    std::string err;
    const bool saved = builder.save_atomic(delta_path, overlap, &written_bytes, &err);
    assert(saved && err.empty());
    assert((written_bytes % USER_ENGRAM_SECTOR) == 0);
    std::printf("[2/6] Ingest & atomic save OK: %s (%.2f MiB, %u/%u entries, %zu SAM tok, VmRSS %.1f -> %.1f MiB)\n",
                delta_path.c_str(), static_cast<double>(written_bytes) / (1024.0 * 1024.0),
                builder.n_entries(), builder.n_buckets(), builder.sam_size(), rss_before, rss_after);

    // 3) Reopen via UserEngramIoReader (O_DIRECT + io_uring/pread) & verify L2-norm-matched blend + gate <= 0.30
    UserEngramIoReader reader;
    reader.max_gate = 0.30f;
    const bool opened = reader.open_delta(delta_path, &err);
    assert(opened && err.empty());
    assert(reader.hdr.n_entries == builder.n_entries());
    assert(reader.sam_tokens.size() == doc_toks.size());

    uint64_t q_hashes[8]{};
    for (int b = 0; b < 8; ++b) {
        q_hashes[b] = user_engram_ngram_hash(doc_toks.data(), 10 + b * 7, -1);
    }
    std::vector<float> ple_batch(8 * USER_ENGRAM_D_MODEL);
    for (float &v : ple_batch) v = 0.5f * nd(rng);
    std::vector<float> orig_norms(8, 0.0f);
    for (int b = 0; b < 8; ++b) {
        double n2 = 0.0;
        for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) {
            const double x = ple_batch[static_cast<std::size_t>(b) * USER_ENGRAM_D_MODEL + static_cast<std::size_t>(d)];
            n2 += x * x;
        }
        orig_norms[static_cast<std::size_t>(b)] = static_cast<float>(std::sqrt(n2));
    }

    reader.submit_async_batch(q_hashes, 8);
    int tries = 0;
    const int hits = reader.wait_and_blend_batch(ple_batch.data(), 8, &tries);
    assert(tries == 8);
    assert(hits >= 6);
    for (int b = 0; b < 8; ++b) {
        double n2 = 0.0;
        for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) {
            const double x = ple_batch[static_cast<std::size_t>(b) * USER_ENGRAM_D_MODEL + static_cast<std::size_t>(d)];
            n2 += x * x;
        }
        const float ratio = static_cast<float>(std::sqrt(n2)) / orig_norms[static_cast<std::size_t>(b)];
        assert(ratio >= 0.65f && ratio <= 1.05f);
    }
    std::printf("[3/6] Parallel io_uring/O_DIRECT lookup OK: hits=%d/%d (backend=%s, L2 norm ratio strictly bounded)\n",
                hits, tries, (reader.io && reader.io->using_io_uring) ? "io_uring" : "pread");

    // 4) Verify SAM suffix boost on document vocabulary
    const std::string query_phrase = "Protokol KRYPTON-742 definiuje sterownik pompy kriogenicznej KRIOPUMP-X9 z maksymalnym cisnieniem roboczym 18.4 MPa";
    const std::vector<int32_t> q_toks = tok.encode(query_phrase);
    int base_hits = 0, ue_hits = 0, total_q = 0;
    for (std::size_t i = 4; i + 2 < q_toks.size(); ++i) {
        ++total_q;
        int32_t out_toks[5]{};
        const int n0 = qwen4_suffix_lookup(nullptr, 0, q_toks.data() + i - 4, 4, 3, out_toks, 4, 12);
        if (n0 > 0 && out_toks[0] == q_toks[i]) ++base_hits;
        const int n1 = qwen4_suffix_lookup(reader.sam_tokens.data(), static_cast<int>(reader.sam_tokens.size()),
                                           q_toks.data() + i - 4, 4, 3, out_toks, 4, 12);
        if (n1 > 0 && out_toks[0] == q_toks[i]) ++ue_hits;
    }
    assert(base_hits == 0);
    assert(ue_hits * 100 >= total_q * 85);
    std::printf("[4/6] SAM domain vocabulary boost OK: baseline=%d/%d (0%%) -> with .engram_delta=%d/%d (%.0f%%)\n",
                base_hits, total_q, ue_hits, total_q, 100.0 * ue_hits / std::max(1, total_q));

    // 5) SAM-Context Injection Scenario A: asymmetric 20/80 window + cross-table [8]/[10] linking + 1024t budget!
    UserEngramContextIndex ctx_idx;
    auto dec = [&](int32_t id) { return tok.decode(id); };
    ctx_idx.build(reader.sam_tokens, dec);
    assert(ctx_idx.ready());

    // Multilingual cross-table query: Polish labels ("Olej silnikowy", "Swieca zaplonowa") + model ("ST 3256 P")
    // must bridge via [8]/[10] to the Italian value table containing "SAE 5W-30" & "F7RTC"!
    const std::string q1 = "Jaki olej silnikowy i swieca zaplonowa do modelu ST 3256 P?";
    const auto inj1 = ctx_idx.retrieve(q1, {}, dec, 3, 280, 1024);
    assert(inj1.num_chunks >= 1 && inj1.num_chunks <= 3);
    assert(inj1.total_tokens <= 1024);
    assert(inj1.window_tokens == 280); // Not silently truncated to 256 by old 512t ceiling!
    assert(inj1.formatted_block.find("[USER-ENGRAM MEMORY]") != std::string::npos);
    assert(inj1.formatted_block.find("F7RTC") != std::string::npos);
    assert(inj1.formatted_block.find("SAE 5W-30") != std::string::npos);

    // Asymmetric 20/80 test with tighter 180-token window anchored at header "ST 3256 P":
    // ~144 tokens AFTER the header reaches [8] SAE 5W-30 & [10] F7RTC (symmetric 50/50 = 90 tok would miss!)
    const std::string q2 = "podaj parametry ST 3256 P";
    const auto inj2 = ctx_idx.retrieve(q2, {q1}, dec, 3, 180, 1024);
    assert(inj2.num_chunks >= 1 && inj2.total_tokens <= 1024);
    assert(inj2.formatted_block.find("3256") != std::string::npos);
    assert(inj2.formatted_block.find("SAE 5W-30") != std::string::npos);
    assert(inj2.formatted_block.find("F7RTC") != std::string::npos);
    // Technical PL->IT/EN synonym + chunk diversification test (WITHOUT mentioning model number 3256!):
    // Polish query "Jaki olej silnikowy i swieca zaplonowa?" must bridge via technical synonyms (olej->olio, swieca->candela)
    // and diversify chunks across BOTH the Polish legend (r=40) AND the distant Italian spec table (r=180)!
    const std::string q_syn = "Jaki olej silnikowy i swieca zaplonowa?";
    const auto inj_syn = ctx_idx.retrieve(q_syn, {}, dec, 3, 280, 1024, 4.5, 280);
    assert(inj_syn.num_chunks >= 2 && inj_syn.total_tokens <= 1024);
    assert(inj_syn.formatted_block.find("LEGENDA POLSKA") != std::string::npos);
    assert(inj_syn.formatted_block.find("SAE 5W-30") != std::string::npos);
    assert(inj_syn.formatted_block.find("F7RTC") != std::string::npos);
    std::printf("[5/6] SAM-Context Injection (20/80 + cross-table + PL->IT/EN synonyms + min_gap) OK: T1=%dx%dt T2=%dx%dt Syn=%dx%dt -> found F7RTC & SAE 5W-30\n",
                inj1.num_chunks, inj1.window_tokens,
                inj2.num_chunks, inj2.window_tokens,
                inj_syn.num_chunks, inj_syn.window_tokens);

    // 6) SAM-Context Injection Scenario B: unrelated C++ query sharing common Polish words ("liczba", "pierwsza", "uzycia", "czasie")
    //    + unrelated literary query -> BOTH must inject 0 chunks (0 prefill overhead!)
    const std::string q_cpp = "Napisz w C++ funkcje sprawdzajaca czy liczba jest pierwsza do uzycia w krotkim czasie";
    const auto inj_cpp = ctx_idx.retrieve(q_cpp, {}, dec, 3, 280, 1024, 4.5);
    assert(inj_cpp.num_chunks == 0);
    assert(inj_cpp.total_tokens == 0);
    assert(inj_cpp.formatted_block.empty());

    const std::string q_unrelated = "Napisz krotki wiersz o jesieni w gorach i kolorowych lisciach";
    const auto inj_none = ctx_idx.retrieve(q_unrelated, {}, dec, 3, 280, 1024, 4.5);
    assert(inj_none.num_chunks == 0);
    assert(inj_none.total_tokens == 0);
    assert(inj_none.formatted_block.empty());
    std::printf("[6/7] SAM-Context Injection (C++ w/ common words & unrelated query) OK: 0 chunks injected (0 prefill overhead)\n");

    // 7) Multi-document UserEngramLibrary (--user-engram-dir): AUTO routing + live PINNED/OFF switching
    const std::string lib_dir = "/tmp/ue_lib_smoke";
    std::error_code ec;
    std::filesystem::remove_all(lib_dir, ec);
    std::filesystem::create_directories(lib_dir, ec);
    const std::string doc1_path = lib_dir + "/stiga_3256p.engram_delta";
    const std::string doc2_path = lib_dir + "/serwer_n100.engram_delta";
    std::filesystem::copy_file(delta_path, doc1_path, std::filesystem::copy_options::overwrite_existing, ec);

    std::string net_doc;
    for (int r = 0; r < 60; ++r) {
        net_doc += "Dokumentacja klastra domowego N100 rozdzial " + std::to_string(r + 1) + ". ";
        if (r == 25) {
            net_doc += "Konfiguracja tunelu WireGuard na interfejsie VLAN-404: port UDP 51820, MTU 1420, podsiec 10.77.0.0/24.\n";
        }
    }
    const std::vector<int32_t> net_toks = tok.encode(net_doc);
    UserEngramBuilder net_builder(512);
    for (std::size_t i = 0; i < net_toks.size(); ++i) {
        const uint64_t h = user_engram_ngram_hash(net_toks.data(), static_cast<int>(i), -1);
        net_builder.observe_token(net_toks[i], h, ctx_vec.data(), 0.80f);
    }
    assert(net_builder.save_atomic(doc2_path, 48, nullptr, &err));

    UserEngramLibrary lib;
    const int n_scanned = lib.scan_directory(lib_dir, dec);
    assert(n_scanned == 2);
    assert(lib.mode == UserEngramLibMode::AUTO);

    const auto r_stiga = lib.route_query("Jaki olej silnikowy i swieca do ST 3256 P?", {}, dec, 3, 280, 1024, 4.5, 280);
    assert(r_stiga.doc_idx >= 0 && lib.entries()[static_cast<std::size_t>(r_stiga.doc_idx)].name == "stiga_3256p");
    assert(r_stiga.inj.formatted_block.find("F7RTC") != std::string::npos);

    const auto r_net = lib.route_query("Jaki port i MTU ma WireGuard w VLAN-404?", {}, dec, 3, 280, 1024, 4.5, 280);
    assert(r_net.doc_idx >= 0 && lib.entries()[static_cast<std::size_t>(r_net.doc_idx)].name == "serwer_n100");
    assert(r_net.inj.formatted_block.find("51820") != std::string::npos);
    assert(r_net.inj.formatted_block.find("1420") != std::string::npos);

    const auto r_none = lib.route_query(q_cpp, {}, dec, 3, 280, 1024, 4.5, 280);
    assert(r_none.doc_idx == -1 && r_none.inj.num_chunks == 0);

    // Live manual switching: pin -> off -> auto
    assert(lib.pin_by_name("serwer"));
    assert(lib.mode == UserEngramLibMode::PINNED);
    lib.set_off();
    assert(lib.mode == UserEngramLibMode::OFF);
    assert(lib.route_query("WireGuard VLAN-404", {}, dec).doc_idx == -1);
    lib.set_auto();
    assert(lib.mode == UserEngramLibMode::AUTO);
    std::printf("[7/9] Multi-doc UserEngramLibrary (AUTO routing + live pin/off/auto) OK: stiga_3256p <-> serwer_n100\n");

    // 8) Stage 3: --ingest v2 structure-aware PDF preprocessor (page tags [Str. N] + intact table rows)
    std::string raw_pdf =
        "INSTRUKCJA SERWISOWA POMPY\nWstep ogolny i zasady bezpieczenstwa.\n\f"
        "ROZDZIAL 2 KONSERWACJA\nPrzeglad okresowy co 6 miesiecy.\n\f"
        "TABELA PARAMETROW\n"
        "Parametr          Wartosc          Jednostka\n"
        "Pompa-X500        Cisnienie-24.5   MPa\n"
        "Uszczelka-V88     Moment-62        Nm\n";
    const std::string pre_v2 = structure_aware_preprocess_document(raw_pdf, true);
    assert(pre_v2.find("[Page 1]") != std::string::npos);
    assert(pre_v2.find("[Page 3]") != std::string::npos);
    assert(pre_v2.find("Pompa-X500 | Cisnienie-24.5 | MPa") != std::string::npos);

    const std::vector<int32_t> v2_toks = tok.encode(pre_v2);
    UserEngramBuilder v2_builder(512);
    for (std::size_t i = 0; i < v2_toks.size(); ++i) {
        v2_builder.observe_token(v2_toks[i], user_engram_ngram_hash(v2_toks.data(), static_cast<int>(i), -1), ctx_vec.data(), 0.85f);
    }
    const std::string v2_path = lib_dir + "/pdf_v2.engram_delta";
    assert(v2_builder.save_atomic(v2_path, 48, nullptr, &err));
    assert(lib.add_file(v2_path, dec, &err) >= 0);

    const auto r_v2 = lib.route_query("Jakie cisnienie ma Pompa-X500 i uszczelka V88?", {}, dec, 3, 160, 1024, 4.5, 160);
    assert(r_v2.doc_idx >= 0 && lib.entries()[static_cast<std::size_t>(r_v2.doc_idx)].name == "pdf_v2");
    assert(r_v2.inj.formatted_block.find("[Source: pdf_v2 | Page 3]") != std::string::npos);
    assert(r_v2.inj.formatted_block.find("Pompa-X500 | Cisnienie-24.5 | MPa") != std::string::npos);
    std::printf("[8/9] Stage 3 (--ingest v2: [Page N] + intact table rows) OK: found [Source: pdf_v2 | Page 3]\n");

    // 9) Stage 4: Live Session Append (/remember) -> immediate availability + persistence after restart + flat RAM
    const std::string notes_path = lib_dir + "/session_notes.engram_delta";
    const double rss_rem0 = read_self_vmrss_mib();
    const std::vector<int32_t> note_toks = tok.encode("[NOTATKA] Falownik NORD-9900 ma kod serwisowy KOD-7741 oraz limit pradu 12.5 A.\n");
    assert(append_live_note_to_engram_delta(notes_path, note_toks, ctx_vec.data(), -1, 512, &err));
    assert(lib.add_file(notes_path, dec, &err) >= 0);
    const double rss_rem1 = read_self_vmrss_mib();
    assert(rss_rem1 - rss_rem0 < 16.0);

    // Immediate recall in active library (no restart!)
    const auto r_live = lib.route_query("Jaki jest kod serwisowy falownika NORD-9900?", {}, dec, 3, 160, 1024, 4.5, 160);
    assert(r_live.doc_idx >= 0 && r_live.inj.formatted_block.find("KOD-7741") != std::string::npos);
    assert(r_live.inj.formatted_block.find("12.5") != std::string::npos);

    // Persistence check: fresh UserEngramLibrary simulating full engine restart
    UserEngramLibrary lib_restarted;
    assert(lib_restarted.scan_directory(lib_dir, dec) == 4);
    const auto r_pers = lib_restarted.route_query("Jaki jest kod serwisowy falownika NORD-9900?", {}, dec, 3, 160, 1024, 4.5, 160);
    assert(r_pers.doc_idx >= 0 && r_pers.inj.formatted_block.find("KOD-7741") != std::string::npos);
    std::printf("[9/10] Stage 4 (Live Session Append /remember + restart persistence) OK: found KOD-7741 & 12.5 A (VmRSS %.1f -> %.1f MiB)\n",
                rss_rem0, rss_rem1);

    // 10) AUTO hybrid fusion: large STIGA manual (10K+ tok) + tiny /remember note ("20 Nm", "luz zaworowy 0.15 mm")
    const std::vector<int32_t> note2_toks = tok.encode(
        "[NOTATKA] Dla modelu ST 3256 P moment dokrecania swiecy to 20 Nm, a luz zaworowy wynosi 0.15 mm.\n");
    assert(append_live_note_to_engram_delta(notes_path, note2_toks, ctx_vec.data(), -1, 512, &err));
    assert(lib_restarted.add_file(notes_path, dec, &err) >= 0);

    const auto r_fuse = lib_restarted.route_query(
        "Jaki jest moment dokrecania swiecy i luz zaworowy w ST 3256 P?", {}, dec, 3, 280, 1024, 4.5, 280);
    assert(r_fuse.doc_idx >= 0);
    assert(r_fuse.inj.num_chunks >= 2 && r_fuse.inj.num_chunks <= 3);
    assert(r_fuse.inj.formatted_block.find("[Source: session_notes]") != std::string::npos);
    assert(r_fuse.inj.formatted_block.find("20 Nm") != std::string::npos);
    assert(r_fuse.inj.formatted_block.find("0.15 mm") != std::string::npos);
    assert(r_fuse.inj.formatted_block.find("[Source: stiga_3256p]") != std::string::npos);
    assert(r_fuse.inj.formatted_block.find("F7RTC") != std::string::npos);
    // Unrelated C++ query still injects 0 chunks even with session_notes active
    const auto r_cpp_after = lib_restarted.route_query(q_cpp, {}, dec, 3, 280, 1024, 4.5, 280);
    assert(r_cpp_after.doc_idx == -1 && r_cpp_after.inj.num_chunks == 0);
    std::printf("[10/11] AUTO hybrid fusion (session_notes + stiga_3256p, global IDF) OK: found 20 Nm, 0.15 mm & F7RTC (%d chunks)\n",
                r_fuse.inj.num_chunks);

    // 11) Hybrid #2 (NAEE + CASE): Engram-Gated MoE Expert Pruning unit verification (0 B RAM)
    {
        std::array<int16_t, 256> e2s{};
        e2s.fill(-1);
        std::array<uint8_t, 256> pinned{};
        // Experts 0..4 are hot in RAM (slot 0..4), with expert 4 pinned in Hot-32 core; experts 5,6 are cold NVMe; expert 7 hot unpinned
        e2s[0] = 0; e2s[1] = 1; e2s[2] = 2; e2s[3] = 3; e2s[4] = 4; e2s[7] = 7;
        pinned[4] = 1; // Hot-32 pinned core -> must NEVER be pruned even if weight ratio < hot_thresh!

        // Case A: High Engram confidence alpha_t = 0.80 >= 0.55
        int te_hi[8]   = {0, 1, 2, 3, 4, 5, 6, 7};
        float tw_hi[8] = {0.30f, 0.22f, 0.16f, 0.10f, 0.05f, 0.09f, 0.04f, 0.04f};
        float orig_sum = 0.0f;
        for (float w : tw_hi) orig_sum += w;
        int pc = 0, ph = 0;
        const int k_hi = apply_engram_gated_pruning(te_hi, tw_hi, 8, e2s.data(), pinned.data(),
                                                    0.80f, 0.55f, 0.45f, 0.25f, 4, &pc, &ph);
        // Expected: e=0..3 kept (min_k=4), e=4 kept (Hot-32 pinned!), e=5 cold (0.09/0.30=0.30 < 0.45 -> pruned),
        // e=6 cold (0.04/0.30=0.13 < 0.45 -> pruned), e=7 hot unpinned (0.04/0.30=0.13 < 0.25 -> pruned) => k_hi=5!
        assert(k_hi == 5 && pc == 2 && ph == 1);
        float new_sum = 0.0f;
        bool has_pinned_4 = false;
        for (int k = 0; k < k_hi; ++k) {
            new_sum += tw_hi[k];
            if (te_hi[k] == 4) has_pinned_4 = true;
        }
        assert(has_pinned_4);
        assert(std::fabs(new_sum - orig_sum) < 1e-5f);

        // Case B: Low Engram confidence alpha_t = 0.30 < 0.55 -> 0 hot pruned, only very weak cold (<0.20*w0) pruned!
        int te_lo[8]   = {0, 1, 2, 3, 4, 5, 6, 7};
        float tw_lo[8] = {0.30f, 0.22f, 0.16f, 0.10f, 0.05f, 0.09f, 0.04f, 0.04f};
        int pc2 = 0, ph2 = 0;
        const int k_lo = apply_engram_gated_pruning(te_lo, tw_lo, 8, e2s.data(), pinned.data(),
                                                    0.30f, 0.55f, 0.45f, 0.25f, 4, &pc2, &ph2);
        // e=5 cold (0.30 >= 0.20 -> kept!), e=6 cold (0.13 < 0.20 -> pruned!), e=7 hot (kept!) => k_lo=7!
        assert(k_lo == 7 && pc2 == 1 && ph2 == 0);
        std::printf("[11/12] Hybrid #2 Engram-Gated Pruning OK: high-alpha k=%d/8 (c-%d/h-%d, Hot32 kept) | low-alpha k=%d/8 (c-%d/h-%d)\n",
                    k_hi, pc, ph, k_lo, pc2, ph2);
    }

    // 12. Regression: Plain 1-3 digit numbers in riddles/C++ must NOT trigger false-positive UE-ctx injection,
    //     and changing topic to C++ after a ST 3256 P query must NOT inherit ST 3256 P via prev_qs!
    {
        auto r_riddle = lib_restarted.route_query(
            "Trzej przyjaciele placa za pokoj w hotelu 30 zl po 10 zl kazdy. Pokoj kosztowal 25 zl, boy zatrzymuje 2 zl, 27 plus 2 daje 29 zl.",
            {}, dec, 3, 280, 1024, 4.5, 280);
        assert(r_riddle.inj.num_chunks == 0);

        auto r_cpp = lib_restarted.route_query(
            "Write a C++20 function merge_intervals merging [1,3] and [3,5] -> [1,5] with O(n log n) complexity.",
            {"Jaki jest moment dokrecania swiecy i luz zaworowy w ST 3256 P?"},
            dec, 3, 280, 1024, 4.5, 280);
        assert(r_cpp.inj.num_chunks == 0);

        auto r_code_cmd = lib_restarted.route_query("ok write a code", {}, dec, 3, 280, 1024, 4.5, 280);
        assert(r_code_cmd.inj.num_chunks == 0);

        auto r_single_oil = lib_restarted.route_query("oil", {}, dec, 3, 280, 1024, 4.5, 280);
        assert(r_single_oil.inj.num_chunks == 0);

        auto r_single_start = lib_restarted.route_query("start", {}, dec, 3, 280, 1024, 4.5, 280);
        assert(r_single_start.inj.num_chunks == 0);

        std::printf("[12/13] Plain-number, topic-switch & single-word AUTO guards OK (riddle=0, cpp=0, write-code=0, oil=0, start=0)\n");
    }

    // 13. Zero-Friction KB Ops (v0.4): /ingest arg parser, stem sanitizer, inbox scan/archive, /notes list/rm/clear
    {
        std::string sp, al;
        assert(parse_ingest_command_args("'/tmp/Moja Instrukcja 2026.pdf' Moja_Kosiarka", sp, al));
        assert(sp == "/tmp/Moja Instrukcja 2026.pdf");
        assert(al == "moja_kosiarka");
        assert(sanitize_engram_stem("Instrukcja STIGA ST 3256 P!") == "instrukcja_stiga_st_3256_p");

        const std::filesystem::path inbox_root = std::filesystem::path(lib_dir) / "inbox";
        std::filesystem::create_directories(inbox_root, ec);
        {
            std::ofstream f1(inbox_root / "guide.txt"); f1 << "Sample guide text\n";
            std::ofstream f2(inbox_root / "spec.md");  f2 << "# Spec\n";
            std::ofstream f3(inbox_root / ".hidden.txt"); f3 << "ignore\n";
            std::ofstream f4(inbox_root / "image.png"); f4 << "ignore\n";
        }
        auto found = scan_inbox_documents(lib_dir);
        assert(found.size() == 2);
        std::string arch_path, aerr;
        assert(archive_inbox_document(found[0], inbox_root.string(), &arch_path, &aerr));
        assert(std::filesystem::exists(arch_path));
        assert(scan_inbox_documents(lib_dir).size() == 1);

        // Session notes inspection, single-entry deletion, and clean clear
        const std::string notes_delta = lib_dir + "/kb_notes_test.engram_delta";
        auto enc_fn = [&](const std::string &s) { return tok.encode(s); };
        auto emb_fn = [&](const std::vector<int32_t> &, float *out_v) {
            for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) out_v[d] = 0.01f;
        };
        std::string rerr;
        assert(rewrite_session_notes_delta(notes_delta,
                                           {"Pierwsza regula: moment 20 Nm", "Druga regula: luz 0.15 mm"},
                                           enc_fn, emb_fn, 1, 128, &rerr));
        auto nlist = load_session_notes_from_delta(notes_delta, dec);
        assert(nlist.size() == 2);
        assert(nlist[0].find("20 Nm") != std::string::npos);
        assert(nlist[1].find("0.15 mm") != std::string::npos);

        // Remove note #1 -> only #2 remains
        nlist.erase(nlist.begin());
        assert(rewrite_session_notes_delta(notes_delta, nlist, enc_fn, emb_fn, 1, 128, &rerr));
        auto nlist2 = load_session_notes_from_delta(notes_delta, dec);
        assert(nlist2.size() == 1 && nlist2[0].find("0.15 mm") != std::string::npos);

        // Clear all notes -> file removed & library updated cleanly
        assert(lib_restarted.add_file(notes_delta, dec) >= 0);
        assert(rewrite_session_notes_delta(notes_delta, {}, enc_fn, emb_fn, 1, 128, &rerr));
        assert(!std::filesystem::exists(notes_delta));
        assert(lib_restarted.remove_by_path(notes_delta));
        std::printf("[13/14] Zero-Friction KB Ops OK (parse/sanitize, inbox scan+archive, /notes list+rm+clear)\n");
    }

    // 14. Multi-format offline extractors (.csv, .docx, .odt, .epub + inbox extensions)
    {
        assert(is_supported_inbox_ext("a.docx"));
        assert(is_supported_inbox_ext("b.odt"));
        assert(is_supported_inbox_ext("c.epub"));
        assert(is_supported_inbox_ext("d.csv"));

        // CSV with semicolon delimiter + quoted cell
        const std::string csv_path = lib_dir + "/spec.csv";
        {
            std::ofstream fc(csv_path);
            fc << "Model;Olej;Uwagi\n"
               << "ST 3256 P;SAE 5W-30;\"Zimowy, pelny syntetyk\"\n";
        }
        std::string csv_out, dex_err;
        assert(extract_document_text(csv_path, csv_out, true, &dex_err));
        assert(csv_out.find("ST 3256 P | SAE 5W-30 | Zimowy, pelny syntetyk") != std::string::npos);

        // XML-to-text unit check (table cells + numeric Polish UTF-8 entity &#x142; -> 'ł' + <style> skip)
        const std::string xml_sample =
            "<style>body{color:red}</style><w:tbl><w:tr><w:tc><w:p>Olej &amp; filtr</w:p></w:tc>"
            "<w:tc><w:p>SAE 5W-30 (g&#x142;owny)</w:p></w:tc></w:tr></w:tbl>";
        const std::string xml_txt = strip_xml_tags_to_text(xml_sample, true);
        assert(xml_txt.find("color:red") == std::string::npos);
        assert(xml_txt.find("Olej & filtr | SAE 5W-30 (g\xC5\x82owny)") != std::string::npos);

        // End-to-end ZIP extraction for real .docx, .odt, .epub via unzip
        const std::string docx_path = lib_dir + "/test_doc.docx";
        const std::string odt_path  = lib_dir + "/test_doc.odt";
        const std::string epub_path = lib_dir + "/test_book.epub";
        const std::string mk_zips =
            "python3 -c \"import zipfile; "
            "z=zipfile.ZipFile('" + docx_path + "','w'); z.writestr('word/document.xml','<w:document><w:body><w:p>Swieca F7RTC</w:p></w:body></w:document>'); z.close(); "
            "z=zipfile.ZipFile('" + odt_path  + "','w'); z.writestr('content.xml','<office:text><text:p>Moment 20 Nm</text:p></office:text>'); z.close(); "
            "z=zipfile.ZipFile('" + epub_path + "','w'); z.writestr('OEBPS/ch1.xhtml','<html><head><style>p{}</style></head><body><h1>Rozdzial 1</h1><p>Luz zaworowy 0.15 mm</p></body></html>'); z.close()\"";
        assert(std::system(mk_zips.c_str()) == 0);

        std::string docx_out, odt_out, epub_out;
        assert(extract_document_text(docx_path, docx_out, true, &dex_err));
        assert(docx_out.find("Swieca F7RTC") != std::string::npos);
        assert(extract_document_text(odt_path, odt_out, true, &dex_err));
        assert(odt_out.find("Moment 20 Nm") != std::string::npos);
        assert(extract_document_text(epub_path, epub_out, true, &dex_err));
        assert(epub_out.find("Luz zaworowy 0.15 mm") != std::string::npos);
        assert(epub_out.find("p{}") == std::string::npos);

        std::printf("[14/15] Offline multi-format extractors OK (.csv, .docx, .odt, .epub + XML/UTF-8 entities)\n");
    }

    // 15. Experiment #4: Surprise-Delta Engram (NLL threshold, prefilter/secret guard, dedup, session cap, /notes [auto] rm)
    {
        SurpriseGateSession sg;
        std::vector<std::string> existing;

        // Questions, commands, and secrets/PII must be blocked before NLL
        assert(!passes_declarative_prefilter("Jaki olej silnikowy do ST 3256 P?", sg.cfg));
        assert(!passes_declarative_prefilter("/notes", sg.cfg));
        assert(!passes_declarative_prefilter("Moje haslo do routera 192.168.1.1 to Tajne9999.", sg.cfg));
        assert(!passes_declarative_prefilter("Describe how virtual memory, page tables, and the TLB work together in a modern x86-64 operating system.", sg.cfg));

        const std::string f1 = "Kociol Viessmann Vitodens 200-W ma cisnienie robocze 1.8 bar i zawor bezpieczenstwa 3.0 bar.";
        // Below NLL surprise threshold -> rejected
        auto d_low = sg.evaluate_and_commit_slot(f1, 1.10, 2.00, 18, existing);
        assert(!d_low.should_save && d_low.reject_reason == "below_surprise_threshold");
        assert(sg.saves_this_session == 0);

        // Above NLL surprise threshold -> saved
        auto d_ok = sg.evaluate_and_commit_slot(f1, 3.40, 6.20, 18, existing);
        assert(d_ok.should_save && sg.saves_this_session == 1);
        existing.push_back(d_ok.cleaned_fact);

        // Duplicate fact -> rejected
        auto d_dup = sg.evaluate_and_commit_slot(f1, 3.80, 6.50, 18, existing);
        assert(!d_dup.should_save && d_dup.reject_reason == "duplicate_fact");
        assert(sg.saves_this_session == 1);

        // Fill remaining 4 session slots (total 5) with distinct facts -> 6th must hit session_cap_reached
        const std::vector<std::string> distinct_facts = {
            "Falownik serwerowni Delta-200 pracuje na napieciu 230 V i czestotliwosci 50 Hz.",
            "Router Mikrotik RB5009 ma adres bramy 192.168.88.1 oraz port WireGuard 51820.",
            "Klimatyzator Daikin FTXM35R wymaga czynnika R32 w ilosci 0.76 kg.",
            "Akumulator AGM Banner-95Ah ladujemy pradem 9.5 A do napiecia 14.4 V."
        };
        for (const std::string &fk : distinct_facts) {
            auto dk = sg.evaluate_and_commit_slot(fk, 3.10, 5.40, 15, existing);
            assert(dk.should_save);
            existing.push_back(dk.cleaned_fact);
        }
        assert(sg.cap_reached());
        auto d_cap = sg.evaluate_and_commit_slot("Pompa Grundfos Alpha2-25 ma moc 18 W i przeplyw 2.4 m3.", 4.0, 7.0, 12, existing);
        assert(!d_cap.should_save && d_cap.reject_reason == "session_cap_reached");

        // Persist [auto] fact to auto_learned.engram_delta, recall in AUTO mode, then delete via /notes rm flow
        const std::string auto_path = lib_dir + "/auto_learned.engram_delta";
        auto enc_fn = [&](const std::string &s) { return tok.encode(s); };
        auto emb_fn = [&](const std::vector<int32_t> &, float *out_v) {
            for (int d = 0; d < USER_ENGRAM_D_MODEL; ++d) out_v[d] = 0.01f;
        };
        std::string rerr;
        assert(rewrite_session_notes_delta(auto_path, {d_ok.cleaned_fact}, enc_fn, emb_fn, 1, 128, &rerr));
        assert(lib_restarted.add_file(auto_path, dec) >= 0);
        const auto r_auto = lib_restarted.route_query("Jakie cisnienie robocze ma Vitodens 200-W?", {}, dec, 2, 180, 420, 4.5, 180);
        assert(r_auto.doc_idx >= 0 && r_auto.inj.num_chunks >= 1);
        assert(r_auto.inj.formatted_block.find("1.8 bar") != std::string::npos);

        // Delete [auto] entry cleanly
        auto auto_list = load_session_notes_from_delta(auto_path, dec);
        assert(auto_list.size() == 1);
        auto_list.clear();
        assert(rewrite_session_notes_delta(auto_path, auto_list, enc_fn, emb_fn, 1, 128, &rerr));
        assert(!std::filesystem::exists(auto_path));
        assert(lib_restarted.remove_by_path(auto_path));

        std::printf("[15/16] Experiment #4 Surprise-Delta Engram OK (NLL gate, secret guard, dedup, cap=5, AUTO recall & [auto] rm)\n");
    }

    // 16. v0.6 Zero-Prefill QSA KV-Splice: companion .qsa_kv append/load, model-version guard & chunk metadata
    {
        assert(qsa_kv_companion_path("/tmp/engrams/stiga_3256p.engram_delta") ==
               "/tmp/engrams/stiga_3256p.qsa_kv");
        const std::string qsa_test_path = lib_dir + "/test_splice.qsa_kv";
        constexpr uint32_t TEST_VOCAB = 248320U;
        constexpr uint32_t TEST_GQA   = 10U;
        constexpr int KVH  = Qwen4MoeRuntime::GQA_KV_HEADS;
        constexpr int HDIM = Qwen4MoeRuntime::GQA_HDIM;

        auto make_dummy_blk = [&](uint64_t key, int ntoks, int8_t seed) {
            QsaKvBlock b;
            b.chunk_key = key;
            b.n_gqa = static_cast<int>(TEST_GQA);
            b.n_toks = ntoks;
            b.k_pre_rope.resize(TEST_GQA);
            b.k_scale.resize(TEST_GQA);
            b.v_data.resize(TEST_GQA);
            b.v_scale.resize(TEST_GQA);
            for (uint32_t g = 0; g < TEST_GQA; ++g) {
                b.k_pre_rope[g].assign(static_cast<std::size_t>(ntoks) * KVH * HDIM, static_cast<int8_t>(seed + static_cast<int8_t>(g)));
                b.k_scale[g].assign(static_cast<std::size_t>(ntoks) * KVH, gguf_f32_to_f16(0.025f));
                b.v_data[g].assign(static_cast<std::size_t>(ntoks) * KVH * HDIM, static_cast<int8_t>(seed - static_cast<int8_t>(g)));
                b.v_scale[g].assign(static_cast<std::size_t>(ntoks) * KVH, gguf_f32_to_f16(0.050f));
            }
            return b;
        };

        const uint64_t k1 = qsa_kv_hash_key("chunk_alpha");
        const uint64_t k2 = qsa_kv_hash_key("chunk_beta");
        const QsaKvBlock b1 = make_dummy_blk(k1, 16, 17);
        const QsaKvBlock b2 = make_dummy_blk(k2, 24, 42);
        assert(qsa_kv_append_chunk(qsa_test_path, b1, TEST_VOCAB));
        assert(qsa_kv_append_chunk(qsa_test_path, b2, TEST_VOCAB));

        // On-demand load of chunk #2 (skips chunk #1 via seekg) -> bit-exact match
        QsaKvBlock loaded{};
        assert(qsa_kv_load_chunk(qsa_test_path, k2, 24, TEST_VOCAB, TEST_GQA, loaded));
        assert(loaded.n_toks == 24 && loaded.k_pre_rope[9][0] == static_cast<int8_t>(42 + 9));
        assert(loaded.v_data[3][10] == static_cast<int8_t>(42 - 3));
        // Wrong vocab_size (different model) -> safely rejected
        assert(!qsa_kv_load_chunk(qsa_test_path, k2, 24, TEST_VOCAB + 1U, TEST_GQA, loaded));
        // Wrong token count -> safely rejected
        assert(!qsa_kv_load_chunk(qsa_test_path, k2, 25, TEST_VOCAB, TEST_GQA, loaded));
        // Verify UserEngramInjectResult exposes per-chunk doc_name metadata
        assert(!r_fuse.inj.chunks.empty());
        assert(r_fuse.inj.chunks.size() == static_cast<std::size_t>(r_fuse.inj.num_chunks));
        std::printf("[16/17] Zero-Prefill QSA KV-Splice (.qsa_kv append/seek-load, version guard, chunk meta) OK\n");
    }

    // 17. Experiment #6: Cross-Session & Engram-Seeded SAM (persistence, secret guard, active UE min_match=3)
    {
        const std::string csam_path = lib_dir + "/cross_sam_test.bin";
        CrossSessionSamCorpus csam;
        // Secret turn must be blocked
        csam.append_turn({10, 11, 12, 13, 14, 15, 16, 17, 18}, "Moje haslo to Tajne1234", 2);
        assert(csam.tokens.empty() && !csam.dirty);

        // Normal accepted turn -> stored & persisted atomically on exit
        const std::vector<int32_t> turn1 = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109};
        csam.append_turn(turn1, "Zalecany olej SAE 5W-30 do modelu ST 3256 P.", 2);
        assert(csam.dirty && csam.tokens.size() == turn1.size());
        assert(csam.save_if_dirty(csam_path, 248320U));
        assert(!csam.dirty);

        CrossSessionSamCorpus csam_reloaded;
        assert(!csam_reloaded.load(csam_path, 248321U)); // wrong vocab rejected
        assert(csam_reloaded.load(csam_path, 248320U));
        assert(csam_reloaded.tokens == turn1);

        // Multi-source lookup: active UE-ctx hits at min_match=3 even with empty token_history (QSA-splice!)
        const std::vector<int32_t> active_ue = {500, 501, 502, 503, 504, 505, 506};
        const std::vector<int32_t> empty_v;
        const int32_t q_ue[3] = {500, 501, 502};
        int32_t out_s[5]{};
        int mlen = 0, src_id = 0;
        const int n1 = qwen4_multi_source_sam_lookup(nullptr, 0, active_ue, empty_v, csam_reloaded.tokens, empty_v,
                                                     q_ue, 3, 5, out_s, &mlen, &src_id);
        assert(n1 == 4 && mlen == 3 && src_id == 2 && out_s[0] == 503 && out_s[3] == 506);

        // Multi-source lookup: cross-session corpus hits at min_match=4 (src_id == 4)
        const int32_t q_cs[4] = {101, 102, 103, 104};
        const int n2 = qwen4_multi_source_sam_lookup(nullptr, 0, empty_v, empty_v, csam_reloaded.tokens, empty_v,
                                                     q_cs, 4, 5, out_s, &mlen, &src_id);
        assert(n2 == 5 && mlen == 4 && src_id == 4 && out_s[0] == 105 && out_s[4] == 109);
        std::printf("[17/18] Experiment #6 Cross-Session & Engram-Seeded SAM OK (persist, secret guard, UE m=3, cross m=4)\n");
    }

    // 18. v0.8 MoE Router Fingerprinting (.moe_fp 160B signatures + semantic fallback routing)
    {
        assert(moe_fp_companion_path("/tmp/engrams/stiga_3256p.engram_delta") ==
               "/tmp/engrams/stiga_3256p.moe_fp");
        std::array<std::array<uint32_t, 256>, 40> hits_mech{}, hits_query_mech{}, hits_query_other{};
        for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) {
            for (int e = 10; e < 18; ++e) hits_mech[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 20;
            for (int e = 10; e < 16; ++e) hits_query_mech[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 15;
            for (int e = 200; e < 208; ++e) hits_query_other[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 20;
        }
        const MoeFpSig sig_mech  = moe_fp_build_signature(hits_mech, 32);
        const MoeFpSig sig_q_ok  = moe_fp_build_signature(hits_query_mech, 20);
        const MoeFpSig sig_q_bad = moe_fp_build_signature(hits_query_other, 20);
        assert(moe_fp_overlap_score(sig_mech.data(), sig_q_ok.data()) >= 0.70f);
        assert(moe_fp_overlap_score(sig_mech.data(), sig_q_bad.data()) < 0.05f);

        // Attach .moe_fp to stiga entry in lib_restarted and verify semantic fallback routing
        const std::string stiga_p = lib_dir + "/stiga_3256p.engram_delta";
        assert(moe_fp_append_record(moe_fp_companion_path(stiga_p), 0, 120, sig_mech));
        lib_restarted.reload_moe_fp_for_path(stiga_p);
        assert(lib_restarted.has_any_moe_fp());

        float matched_sc = 0.0f;
        const auto r_sem_ok = lib_restarted.route_semantic_moe(sig_q_ok, dec, 0.34f, &matched_sc);
        assert(r_sem_ok.doc_idx >= 0 && r_sem_ok.inj.num_chunks == 1 && matched_sc >= 0.70f);
        assert(r_sem_ok.inj.chunks.size() == 1 && r_sem_ok.inj.chunks[0].doc_name == "stiga_3256p");

        const auto r_sem_bad = lib_restarted.route_semantic_moe(sig_q_bad, dec, 0.34f, &matched_sc);
        assert(r_sem_bad.doc_idx < 0 && r_sem_bad.inj.num_chunks == 0);
        std::printf("[18/19] v0.8 MoE Router Fingerprinting (.moe_fp 160B save/load + semantic fallback) OK\n");

        // 19. v0.9 Multi-Chunk Stitching (Top-2 non-overlapping semantic MoE routing + clean boundaries)
        std::array<std::array<uint32_t, 256>, 40> hits_mech2{};
        for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) {
            for (int e = 10; e < 14; ++e) hits_mech2[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 18;
            for (int e = 50; e < 54; ++e) hits_mech2[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = 10;
        }
        const MoeFpSig sig_mech2 = moe_fp_build_signature(hits_mech2, 32);
        // Append overlapping duplicate (10..110) and distinct second chunk (120..240)
        assert(moe_fp_append_record(moe_fp_companion_path(stiga_p), 10, 110, sig_mech));
        assert(moe_fp_append_record(moe_fp_companion_path(stiga_p), 120, 240, sig_mech2));
        lib_restarted.reload_moe_fp_for_path(stiga_p);

        const auto r_top2 = lib_restarted.route_semantic_moe(sig_q_ok, dec, 0.34f, &matched_sc);
        assert(r_top2.doc_idx >= 0 && r_top2.inj.num_chunks == 2 && r_top2.inj.chunks.size() == 2);
        assert(r_top2.inj.chunks[0].start_tok == 0 && r_top2.inj.chunks[1].start_tok == 120);
        assert(r_top2.inj.top_score >= 0.70);
        assert(r_top2.inj.formatted_block.find("[USER-ENGRAM MEMORY]") == 0);
        assert(r_top2.inj.formatted_block.find("\n---\n[DOCUMENT: stiga_3256p]\n") != std::string::npos);
        // Ensure outer USER-ENGRAM header appears only once (no per-chunk repetition)
        assert(r_top2.inj.formatted_block.find("[USER-ENGRAM MEMORY]", 5) == std::string::npos);
        std::printf("[19/19] v0.9 Multi-Chunk Stitching (Top-2 non-overlapping MoE routing + clean boundaries) OK\n");

        // Compact alphanumeric model code without space ("3256p" -> "3256") must match spaced "ST 3256 P"
        const auto r_compact = lib.route_query("co wiesz o stiga 3256p?", {}, dec, 2, 180, 420, 4.5);
        assert(r_compact.doc_idx >= 0 && r_compact.inj.num_chunks >= 1 && r_compact.inj.chunks[0].doc_name == "stiga_3256p");
        std::printf("[20/20] Compact model code query matching (\"stiga 3256p\" -> \"ST 3256 P\") OK\n");
    }

    // 21. SAM-only batch count gating (EVICT cap + min_suf=2 in SAM-only mode without MTP blk.40)
    {
        assert(qwen4_sam_only_batch_count(0, 5, true) == 0);
        assert(qwen4_sam_only_batch_count(1, 3, true) == 0);   // 1-token guess skipped in SAM-only
        assert(qwen4_sam_only_batch_count(1, 3, false) == 1);  // allowed in MTP hybrid mode
        assert(qwen4_sam_only_batch_count(5, 3, true) == 2);   // match_len 3 -> EVICT cap 2
        assert(qwen4_sam_only_batch_count(5, 4, true) == 3);   // match_len 4 -> EVICT cap 3
        assert(qwen4_sam_only_batch_count(5, 5, true) == 4);   // match_len 5 -> EVICT cap 4
        assert(qwen4_sam_only_batch_count(5, 7, true) == 5);   // match_len >=6 -> EVICT cap 5 (B=6)
        assert(qwen4_sam_only_batch_count(2, 8, true) == 2);   // bounded by available n_suf

        const std::vector<int32_t> ue_toks = {10, 20, 30, 40, 50, 60, 70};
        const std::vector<int32_t> empty;
        const int32_t q_tail[3] = {10, 20, 30};
        int32_t suf_out[5]{};
        int mlen = 0, src = 0;
        const int raw_n = qwen4_multi_source_sam_lookup(nullptr, 0, ue_toks, empty, empty, empty, q_tail, 3, 5, suf_out, &mlen, &src);
        assert(raw_n == 4 && mlen == 3 && src == 2 && suf_out[0] == 40 && suf_out[1] == 50);
        assert(qwen4_sam_only_batch_count(raw_n, mlen, true) == 2);
        std::printf("[21/21] SAM-only EVICT gating & multi-source lookup OK\n");
    }

    std::filesystem::remove(delta_path, ec);
    std::filesystem::remove_all(lib_dir, ec);
    std::printf("ALL SMOKE TESTS PASSED!\n");
    return 0;
}
