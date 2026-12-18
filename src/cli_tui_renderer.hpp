#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace n100_tui {

struct Palette {
    bool ansi = false;
    const char *rst      = "";
    const char *bold     = "";
    const char *dim      = "";
    const char *italic   = "";
    const char *accent   = "";
    const char *accent_b = "";
    const char *user     = "";
    const char *asst     = "";
    const char *think    = "";
    const char *border   = "";
    const char *hdr      = "";
    const char *code_inl = "";
    const char *code_blk = "";
    const char *ok       = "";
    const char *warn     = "";
    const char *err      = "";

    static Palette create(bool enable_ansi) {
        Palette p;
        p.ansi = enable_ansi;
        if (!enable_ansi) return p;
        p.rst      = "\033[0m";
        p.bold     = "\033[1m";
        p.dim      = "\033[2m";
        p.italic   = "\033[3m";
        p.accent   = "\033[38;2;96;165;250m";
        p.accent_b = "\033[1;38;2;96;165;250m";
        p.user     = "\033[1;38;2;56;189;248m";
        p.asst     = "\033[1;38;2;52;211;153m";
        p.think    = "\033[38;2;125;133;144m";
        p.border   = "\033[38;2;72;79;88m";
        p.hdr      = "\033[1;38;2;240;246;252m";
        p.code_inl = "\033[38;2;147;197;253m";
        p.code_blk = "\033[38;2;226;232;240m";
        p.ok       = "\033[1;38;2;52;211;153m";
        p.warn     = "\033[1;38;2;251;191;36m";
        p.err      = "\033[1;38;2;248;113;113m";
        return p;
    }
};

inline std::string make_bar(double pct, int width = 10) {
    pct = std::clamp(pct, 0.0, 100.0);
    const int filled = static_cast<int>((pct / 100.0) * width + 0.5);
    std::string out;
    out.reserve(static_cast<std::size_t>(width) * 3);
    for (int i = 0; i < width; ++i) {
        out += (i < filled) ? "▓" : "░";
    }
    return out;
}

class ThinkBlockPrinter {
public:
    explicit ThinkBlockPrinter(const Palette &pal) : p_(pal) {}

    void reset() {
        started_ = false;
        at_bol_ = true;
        tok_cnt_ = 0;
    }

    void push(const std::string &piece, int think_view) {
        ++tok_cnt_;
        if (think_view == 2) {
            static const char *SPIN[10] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
            if (tok_cnt_ == 1 || (tok_cnt_ % 3) == 0) {
                const char *sp = SPIN[(tok_cnt_ / 3) % 10];
                std::printf("\r%s  %s %sThinking...%s %s(%d tok • Ctrl+C interrupts)%s",
                            p_.accent, sp, p_.think, p_.rst, p_.border, tok_cnt_, p_.rst);
                std::fflush(stdout);
            }
            return;
        }
        if (think_view != 1) return;

        if (!started_) {
            std::printf("%s  ╭─ %s💭 Thinking%s\n", p_.border, p_.think, p_.rst);
            started_ = true;
            at_bol_ = true;
        }
        for (char c : piece) {
            if (at_bol_) {
                std::printf("%s  │ %s%s", p_.border, p_.think, p_.italic);
                at_bol_ = false;
            }
            if (c == '\n') {
                std::printf("%s\n", p_.rst);
                at_bol_ = true;
            } else {
                std::putchar(static_cast<unsigned char>(c));
            }
        }
        std::fflush(stdout);
    }

    void finish(int think_view) {
        if (think_view == 2) {
            if (p_.ansi) std::printf("\r\033[K");
            else std::printf("\n");
            if (tok_cnt_ > 0) {
                std::printf("%s  ╰─ 💭 Thought for %d tok%s\n\n", p_.border, tok_cnt_, p_.rst);
            }
            std::fflush(stdout);
            return;
        }
        if (think_view == 1 && started_) {
            if (!at_bol_) std::printf("%s\n", p_.rst);
            std::printf("%s  ╰─ (%d tok)%s\n\n", p_.border, tok_cnt_, p_.rst);
            std::fflush(stdout);
        }
    }

    int count() const { return tok_cnt_; }

private:
    Palette p_;
    bool started_ = false;
    bool at_bol_ = true;
    int tok_cnt_ = 0;
};

// Lightweight zero-allocation-per-token streaming Markdown ANSI renderer for terminal chat.
class StreamingMarkdownPrinter {
public:
    explicit StreamingMarkdownPrinter(const Palette &pal) : p_(pal) {}

    void reset() {
        in_code_block_ = false;
        in_inline_code_ = false;
        in_bold_ = false;
        in_heading_ = false;
        at_bol_ = true;
        reading_fence_lang_ = false;
        fence_lang_.clear();
        line_prefix_.clear();
        pending_star_ = false;
        pending_ticks_ = 0;
    }

    void push(const std::string &piece) {
        if (!p_.ansi) {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return;
        }
        for (char c : piece) {
            feed_char(c);
        }
        std::fflush(stdout);
    }

    void finish() {
        if (!p_.ansi) return;
        flush_line_prefix();
        if (pending_star_) {
            std::putchar('*');
            pending_star_ = false;
        }
        while (pending_ticks_ > 0) {
            std::putchar('`');
            --pending_ticks_;
        }
        if (in_code_block_) {
            std::printf("%s\n%s  ╰────────────────────────────────────────────────────────%s",
                        p_.rst, p_.border, p_.rst);
            in_code_block_ = false;
        }
        if (in_bold_ || in_inline_code_ || in_heading_) {
            std::printf("%s", p_.rst);
            in_bold_ = in_inline_code_ = in_heading_ = false;
        }
        std::fflush(stdout);
    }

private:
    void flush_line_prefix() {
        if (line_prefix_.empty()) return;
        std::string tmp = line_prefix_;
        line_prefix_.clear();
        at_bol_ = false;
        for (char ch : tmp) emit_inline(ch);
    }

    void open_or_close_fence(const std::string &lang) {
        if (!in_code_block_) {
            in_code_block_ = true;
            in_bold_ = false;
            in_inline_code_ = false;
            in_heading_ = false;
            if (!lang.empty()) {
                std::printf("%s  ╭─ %s%s %s──────────────────────────────────────────%s\n",
                            p_.border, p_.accent_b, lang.c_str(), p_.border, p_.rst);
            } else {
                std::printf("%s  ╭─ kod ─────────────────────────────────────────────%s\n",
                            p_.border, p_.rst);
            }
        } else {
            in_code_block_ = false;
            std::printf("%s  ╰───────────────────────────────────────────────────%s\n",
                        p_.border, p_.rst);
        }
        at_bol_ = true;
    }

    void emit_inline(char c) {
        if (in_inline_code_) {
            if (c == '`') {
                in_inline_code_ = false;
                std::printf("%s", in_bold_ ? p_.hdr : (in_heading_ ? p_.hdr : p_.rst));
            } else {
                std::putchar(static_cast<unsigned char>(c));
            }
            return;
        }

        if (pending_star_) {
            pending_star_ = false;
            if (c == '*') {
                in_bold_ = !in_bold_;
                std::printf("%s", in_bold_ ? p_.hdr : (in_heading_ ? p_.hdr : p_.rst));
                return;
            }
            std::putchar('*');
        }

        if (c == '*') {
            pending_star_ = true;
            return;
        }
        if (c == '`') {
            in_inline_code_ = true;
            std::printf("%s", p_.code_inl);
            return;
        }
        std::putchar(static_cast<unsigned char>(c));
    }

    void feed_char(char c) {
        if (reading_fence_lang_) {
            if (c == '\n') {
                reading_fence_lang_ = false;
                // Trim whitespace from fence language tag
                while (!fence_lang_.empty() && (fence_lang_.back() == ' ' || fence_lang_.back() == '\r')) {
                    fence_lang_.pop_back();
                }
                open_or_close_fence(fence_lang_);
                fence_lang_.clear();
            } else if (fence_lang_.size() < 24) {
                fence_lang_.push_back(c);
            }
            return;
        }

        if (in_code_block_) {
            if (at_bol_) {
                if (c == '`') {
                    ++pending_ticks_;
                    if (pending_ticks_ == 3) {
                        pending_ticks_ = 0;
                        reading_fence_lang_ = true;
                        fence_lang_.clear();
                    }
                    return;
                }
                std::printf("%s  │ %s", p_.border, p_.code_blk);
                while (pending_ticks_ > 0) {
                    std::putchar('`');
                    --pending_ticks_;
                }
                at_bol_ = false;
            }
            if (c == '\n') {
                std::printf("%s\n", p_.rst);
                at_bol_ = true;
            } else {
                std::putchar(static_cast<unsigned char>(c));
            }
            return;
        }

        if (at_bol_) {
            if (c == '`' && line_prefix_.empty()) {
                ++pending_ticks_;
                if (pending_ticks_ == 3) {
                    pending_ticks_ = 0;
                    reading_fence_lang_ = true;
                    fence_lang_.clear();
                }
                return;
            }
            if (pending_ticks_ > 0) {
                at_bol_ = false;
                while (pending_ticks_ > 0) {
                    emit_inline('`');
                    --pending_ticks_;
                }
                feed_char(c);
                return;
            }

            if ((c == '#' || c == '-' || c == '*' || c == ' ') && line_prefix_.size() < 5) {
                line_prefix_.push_back(c);
                // Detect headings "# ", "## ", "### ", "#### "
                if (c == ' ' && line_prefix_.size() >= 2 && line_prefix_[0] == '#') {
                    bool all_hash = true;
                    for (std::size_t i = 0; i + 1 < line_prefix_.size(); ++i) {
                        if (line_prefix_[i] != '#') all_hash = false;
                    }
                    if (all_hash) {
                        line_prefix_.clear();
                        at_bol_ = false;
                        in_heading_ = true;
                        std::printf("%s", p_.hdr);
                        return;
                    }
                }
                // Detect unordered list "- " or "* " (only at col 0)
                if (line_prefix_ == "- " || line_prefix_ == "* ") {
                    line_prefix_.clear();
                    at_bol_ = false;
                    std::printf("%s  • %s", p_.accent, p_.rst);
                    return;
                }
                // Flush if not a heading or bullet prefix
                if (line_prefix_[0] == ' ' || (line_prefix_.size() >= 2 && line_prefix_[0] != '#')) {
                    flush_line_prefix();
                }
                return;
            }
            flush_line_prefix();
        }

        if (c == '\n') {
            if (pending_star_) {
                std::putchar('*');
                pending_star_ = false;
            }
            if (in_heading_) {
                std::printf("%s", p_.rst);
                in_heading_ = false;
            } else if (in_inline_code_) {
                std::printf("%s", p_.rst);
                in_inline_code_ = false;
            }
            std::putchar('\n');
            at_bol_ = true;
            return;
        }
        emit_inline(c);
    }

    Palette p_;
    bool in_code_block_ = false;
    bool in_inline_code_ = false;
    bool in_bold_ = false;
    bool in_heading_ = false;
    bool at_bol_ = true;
    bool reading_fence_lang_ = false;
    std::string fence_lang_;
    std::string line_prefix_;
    bool pending_star_ = false;
    int pending_ticks_ = 0;
};

inline bool copy_text_to_clipboard(const std::string &text) {
#if defined(__APPLE__)
    const char *cmds[1] = {"pbcopy >/dev/null 2>&1"}; // built into macOS
#else
    const char *cmds[2] = {
        "xclip -selection clipboard >/dev/null 2>&1",
        "xsel --clipboard --input >/dev/null 2>&1"
    };
#endif
    for (const char *cmd : cmds) {
        FILE *fp = ::popen(cmd, "w");
        if (!fp) continue;
        const std::size_t wr = std::fwrite(text.data(), 1, text.size(), fp);
        const int rc = ::pclose(fp);
        if (rc == 0 && wr == text.size()) return true;
    }
    return false;
}

} // namespace n100_tui
