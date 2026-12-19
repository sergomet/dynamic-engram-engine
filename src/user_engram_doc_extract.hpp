#pragma once
// Lightweight, 100% offline document text extractors for Dynamic User-Engram (v0.4.1):
//   - .pdf  : pdftotext -layout + automatic OCR fallback (pdftoppm + tesseract, if installed)
//   - .docx : unzip -p word/document.xml -> lightweight C++ XML-to-text (table-aware)
//   - .odt  : unzip -p content.xml -> lightweight C++ XML-to-text (table-aware)
//   - .epub : unzip XHTML/HTML chapters -> lightweight C++ HTML-to-text
//   - .csv  : native C++ RFC-4180 parser (auto-detects ',' or ';' delimiter -> pipe tables)
//   - .txt/.md/other plain text : direct read + structure-aware preprocessing

#include "user_engram_ingest_v2.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace n100 {

inline std::string shell_single_quote(const std::string &s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

inline std::string lower_extension(const std::string &path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (char &c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

inline bool run_pipe_capture(const std::string &cmd, std::string &out, int *exit_code_out = nullptr) {
    out.clear();
    FILE *fp = ::popen(cmd.c_str(), "r");
    if (!fp) return false;
    char buf[8192];
    while (std::size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        out.append(buf, n);
    }
    const int rc = ::pclose(fp);
    if (exit_code_out) *exit_code_out = rc;
    return (rc == 0);
}

inline bool has_non_whitespace(const std::string &s) noexcept {
    for (unsigned char c : s) {
        if (c > 0x20) return true;
    }
    return false;
}

inline void append_utf8_codepoint(std::string &out, uint32_t cp) {
    if (cp == 0 || cp > 0x10FFFFU) return;
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

// Lightweight XML/XHTML text extractor for .docx, .odt, and .epub (preserves paragraphs & table cells)
inline std::string strip_xml_tags_to_text(const std::string &xml, bool preserve_table_cells) {
    std::string out;
    out.reserve(xml.size() / 2);

    bool in_skip_block = false;
    bool in_table_cell = false;
    std::string skip_end_tag;
    std::size_t i = 0;
    const std::size_t n = xml.size();

    auto to_low = [](std::string s) {
        for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };

    while (i < n) {
        if (xml[i] == '<') {
            std::size_t gt = xml.find('>', i + 1);
            if (gt == std::string::npos) break;
            std::string raw_tag = xml.substr(i + 1, gt - i - 1);
            i = gt + 1;

            // Extract normalized tag name (including leading '/')
            std::size_t p = 0;
            while (p < raw_tag.size() && std::isspace(static_cast<unsigned char>(raw_tag[p]))) ++p;
            std::size_t q = p;
            while (q < raw_tag.size() && !std::isspace(static_cast<unsigned char>(raw_tag[q])) && raw_tag[q] != '/') {
                ++q;
            }
            if (p < raw_tag.size() && raw_tag[p] == '/') {
                q = p + 1;
                while (q < raw_tag.size() && !std::isspace(static_cast<unsigned char>(raw_tag[q]))) ++q;
            }
            const std::string tag = to_low(raw_tag.substr(p, q - p));

            if (in_skip_block) {
                if (tag == skip_end_tag) in_skip_block = false;
                continue;
            }
            if (tag == "script" || tag == "style" || tag == "w:instrtext") {
                in_skip_block = true;
                skip_end_tag = "/" + tag;
                continue;
            }

            if (preserve_table_cells && (tag == "w:tc" || tag == "table:table-cell" || tag == "td" || tag == "th")) {
                in_table_cell = true;
                continue;
            }
            if (preserve_table_cells &&
                (tag == "/w:tc" || tag == "/table:table-cell" || tag == "/td" || tag == "/th" ||
                 tag == "w:tab" || tag == "text:tab")) {
                if (tag[0] == '/') in_table_cell = false;
                while (!out.empty() && out.back() == ' ') out.pop_back();
                if (!out.empty() && out.back() != '\n' && out.back() != '|') {
                    out += " | ";
                }
            } else if (tag == "/w:tr" || tag == "/table:table-row" || tag == "/tr") {
                in_table_cell = false;
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
            } else if (tag == "/w:p" || tag == "w:br" || tag == "w:cr" ||
                       tag == "/text:p" || tag == "/text:h" || tag == "text:line-break" ||
                       tag == "/p" || tag == "/div" || tag == "/li" ||
                       tag == "br" || tag == "/h1" || tag == "/h2" || tag == "/h3" ||
                       tag == "/h4" || tag == "/h5" || tag == "/h6") {
                if (preserve_table_cells && in_table_cell) {
                    if (!out.empty() && out.back() != ' ' && out.back() != '\n') out.push_back(' ');
                } else {
                    if (!out.empty() && out.back() != '\n') out.push_back('\n');
                }
            }
            continue;
        }

        if (in_skip_block) {
            ++i;
            continue;
        }

        if (xml[i] == '&') {
            std::size_t semi = xml.find(';', i + 1);
            if (semi != std::string::npos && semi - i <= 10) {
                const std::string ent = xml.substr(i + 1, semi - i - 1);
                if      (ent == "amp")  { out.push_back('&'); i = semi + 1; continue; }
                else if (ent == "lt")   { out.push_back('<'); i = semi + 1; continue; }
                else if (ent == "gt")   { out.push_back('>'); i = semi + 1; continue; }
                else if (ent == "quot") { out.push_back('"'); i = semi + 1; continue; }
                else if (ent == "apos") { out.push_back('\''); i = semi + 1; continue; }
                else if (ent == "nbsp") { out.push_back(' '); i = semi + 1; continue; }
                else if (ent.size() >= 2 && ent[0] == '#') {
                    uint32_t cp = 0;
                    char *endp = nullptr;
                    if (ent[1] == 'x' || ent[1] == 'X') cp = static_cast<uint32_t>(std::strtoul(ent.c_str() + 2, &endp, 16));
                    else                                cp = static_cast<uint32_t>(std::strtoul(ent.c_str() + 1, &endp, 10));
                    if (endp && *endp == '\0' && cp > 0) {
                        append_utf8_codepoint(out, cp);
                        i = semi + 1;
                        continue;
                    }
                }
            }
        }

        const char c = xml[i++];
        if (c == '\r') continue;
        if (c == '\n' || c == '\t') {
            if (!out.empty() && out.back() != ' ' && out.back() != '\n') out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }

    // Clean trailing " | " at line ends and collapse excess blank lines
    std::istringstream iss(out);
    std::string line, cleaned;
    cleaned.reserve(out.size());
    while (std::getline(iss, line)) {
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.erase(line.begin());
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.size() >= 2 && line.substr(line.size() - 2) == " |") line.resize(line.size() - 2);
        while (!line.empty() && line.back() == ' ') line.pop_back();
        if (line.empty()) continue;
        cleaned += line;
        cleaned.push_back('\n');
    }
    return cleaned;
}

// Native CSV parser (handles ',' and ';' delimiters + RFC-4180 quotes) -> pipe-delimited table
inline std::string parse_csv_to_pipe_table(const std::string &raw) {
    // Strip UTF-8 BOM if present
    std::size_t start = (raw.size() >= 3 && static_cast<unsigned char>(raw[0]) == 0xEF &&
                         static_cast<unsigned char>(raw[1]) == 0xBB && static_cast<unsigned char>(raw[2]) == 0xBF) ? 3 : 0;

    // Auto-detect delimiter (';' vs ',') from first non-empty line
    std::size_t nl0 = raw.find('\n', start);
    const std::string first_line = raw.substr(start, (nl0 == std::string::npos) ? std::string::npos : (nl0 - start));
    int cnt_comma = 0, cnt_semi = 0;
    bool in_q = false;
    for (char c : first_line) {
        if (c == '"') in_q = !in_q;
        else if (!in_q && c == ',') ++cnt_comma;
        else if (!in_q && c == ';') ++cnt_semi;
    }
    const char delim = (cnt_semi > cnt_comma) ? ';' : ',';

    std::string out;
    out.reserve(raw.size() + 128);
    std::vector<std::string> row;
    std::string cell;
    in_q = false;

    auto flush_row = [&]() {
        bool any_non_empty = false;
        for (std::string &c : row) {
            while (!c.empty() && (c.front() == ' ' || c.front() == '\t')) c.erase(c.begin());
            while (!c.empty() && (c.back() == ' ' || c.back() == '\t')) c.pop_back();
            if (!c.empty()) any_non_empty = true;
        }
        if (any_non_empty) {
            for (std::size_t k = 0; k < row.size(); ++k) {
                if (k > 0) out += " | ";
                out += row[k];
            }
            out.push_back('\n');
        }
        row.clear();
    };

    for (std::size_t i = start; i < raw.size(); ++i) {
        const char c = raw[i];
        if (in_q) {
            if (c == '"') {
                if (i + 1 < raw.size() && raw[i + 1] == '"') { cell.push_back('"'); ++i; }
                else in_q = false;
            } else if (c == '\r') {
                continue;
            } else if (c == '\n') {
                cell.push_back(' ');
            } else {
                cell.push_back(c);
            }
        } else {
            if (c == '"') {
                in_q = true;
            } else if (c == delim) {
                row.push_back(std::move(cell));
                cell.clear();
            } else if (c == '\r') {
                continue;
            } else if (c == '\n') {
                row.push_back(std::move(cell));
                cell.clear();
                flush_row();
            } else {
                cell.push_back(c);
            }
        }
    }
    if (!cell.empty() || !row.empty()) {
        row.push_back(std::move(cell));
        flush_row();
    }
    return out;
}

// Optional offline OCR fallback for scanned PDFs (requires pdftoppm + tesseract in PATH)
inline bool extract_pdf_via_ocr(const std::string &path, std::string &raw_out, std::string *err_out) {
    raw_out.clear();
    if (std::system("command -v pdftoppm >/dev/null 2>&1 && command -v tesseract >/dev/null 2>&1") != 0) {
        if (err_out) {
            *err_out = "PDF has no text layer and OCR fallback requires tesseract "
#if defined(__APPLE__)
                       "(install: brew install poppler tesseract tesseract-lang): " + path;
#else
                       "(install: sudo apt install tesseract-ocr tesseract-ocr-pol): " + path;
#endif
        }
        return false;
    }
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("n100_ocr_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    if (ec) {
        if (err_out) *err_out = "Cannot create temp OCR directory: " + ec.message();
        return false;
    }

    const std::string prefix = (tmp_dir / "page").string();
    const std::string render_cmd = "pdftoppm -png -r 200 " + shell_single_quote(path) + " " +
                                   shell_single_quote(prefix) + " 2>/dev/null";
    std::string dummy;
    if (!run_pipe_capture(render_cmd, dummy)) {
        std::filesystem::remove_all(tmp_dir, ec);
        if (err_out) *err_out = "pdftoppm failed while rendering scanned PDF: " + path;
        return false;
    }

    std::vector<std::string> pages;
    for (const auto &de : std::filesystem::directory_iterator(tmp_dir, ec)) {
        if (de.is_regular_file(ec) && lower_extension(de.path().string()) == ".png") {
            pages.push_back(de.path().string());
        }
    }
    std::sort(pages.begin(), pages.end());
    if (pages.empty()) {
        std::filesystem::remove_all(tmp_dir, ec);
        if (err_out) *err_out = "pdftoppm produced no pages for PDF: " + path;
        return false;
    }

    std::fprintf(stderr, "[PDF-OCR] Scanned PDF detected -> running local tesseract on %zu page(s)...\n", pages.size());
    for (std::size_t p = 0; p < pages.size(); ++p) {
        std::string page_txt;
        const std::string qp = shell_single_quote(pages[p]);
        if (!run_pipe_capture("tesseract " + qp + " stdout -l pol+eng 2>/dev/null", page_txt) ||
            !has_non_whitespace(page_txt)) {
            run_pipe_capture("tesseract " + qp + " stdout 2>/dev/null", page_txt);
        }
        if (p > 0) raw_out.push_back('\f');
        raw_out += page_txt;
    }
    std::filesystem::remove_all(tmp_dir, ec);
    if (!has_non_whitespace(raw_out)) {
        if (err_out) *err_out = "OCR produced empty text for PDF: " + path;
        return false;
    }
    return true;
}

inline bool extract_document_text(const std::string &path, std::string &out,
                                  bool pdf_layout = true, std::string *err_out = nullptr) {
    out.clear();
    const std::string ext = lower_extension(path);
    const std::string qpath = shell_single_quote(path);

    if (ext == ".pdf") {
        std::string raw;
        const std::string cmd = pdf_layout ? ("pdftotext -layout " + qpath + " - 2>/dev/null")
                                           : ("pdftotext " + qpath + " - 2>/dev/null");
        const bool ok = run_pipe_capture(cmd, raw);
        if (!ok || !has_non_whitespace(raw)) {
            if (!extract_pdf_via_ocr(path, raw, err_out)) return false;
        }
        out = pdf_layout ? structure_aware_preprocess_document(raw, true) : std::move(raw);
        return has_non_whitespace(out);
    }

    if (ext == ".docx") {
        std::string xml;
        if (!run_pipe_capture("unzip -p " + qpath + " word/document.xml 2>/dev/null", xml) || xml.empty()) {
            if (err_out) *err_out = "Cannot extract word/document.xml from DOCX (requires unzip): " + path;
            return false;
        }
        out = structure_aware_preprocess_document(strip_xml_tags_to_text(xml, true), false);
        return has_non_whitespace(out);
    }

    if (ext == ".odt") {
        std::string xml;
        if (!run_pipe_capture("unzip -p " + qpath + " content.xml 2>/dev/null", xml) || xml.empty()) {
            if (err_out) *err_out = "Cannot extract content.xml from ODT (requires unzip): " + path;
            return false;
        }
        out = structure_aware_preprocess_document(strip_xml_tags_to_text(xml, true), false);
        return has_non_whitespace(out);
    }

    if (ext == ".epub") {
        std::string list_out;
        if (!run_pipe_capture("unzip -Z1 " + qpath + " 2>/dev/null", list_out) || list_out.empty()) {
            if (err_out) *err_out = "Cannot list EPUB archive entries (requires unzip): " + path;
            return false;
        }
        std::vector<std::string> entries;
        std::istringstream iss(list_out);
        std::string entry;
        while (std::getline(iss, entry)) {
            if (!entry.empty() && entry.back() == '\r') entry.pop_back();
            const std::string eext = lower_extension(entry);
            if (eext == ".xhtml" || eext == ".html" || eext == ".htm") {
                entries.push_back(entry);
            }
        }
        std::sort(entries.begin(), entries.end());
        if (entries.empty()) {
            if (err_out) *err_out = "EPUB contains no XHTML/HTML chapters: " + path;
            return false;
        }
        std::string combined;
        for (const std::string &e : entries) {
            std::string html;
            if (run_pipe_capture("unzip -p " + qpath + " " + shell_single_quote(e) + " 2>/dev/null", html) && !html.empty()) {
                const std::string txt = strip_xml_tags_to_text(html, false);
                if (has_non_whitespace(txt)) {
                    if (!combined.empty()) combined += "\n\n";
                    combined += txt;
                }
            }
        }
        if (!has_non_whitespace(combined)) {
            if (err_out) *err_out = "EPUB chapters produced empty text: " + path;
            return false;
        }
        out = structure_aware_preprocess_document(combined, false);
        return has_non_whitespace(out);
    }

    std::ifstream pf(path, std::ios::binary);
    if (!pf) {
        if (err_out) *err_out = "Cannot open ingest file: " + path;
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    if (!has_non_whitespace(raw)) {
        if (err_out) *err_out = "Ingest file is empty: " + path;
        return false;
    }
    if (ext == ".csv") {
        out = structure_aware_preprocess_document(parse_csv_to_pipe_table(raw), false);
    } else {
        const bool has_ff = (raw.find('\f') != std::string::npos);
        out = structure_aware_preprocess_document(raw, has_ff);
    }
    return has_non_whitespace(out);
}

} // namespace n100
