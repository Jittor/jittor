// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cctype>
#include <cstddef>
#include <string>

namespace jittor {
namespace code_source_split_detail {

inline bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline bool is_ident_start(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return std::isalpha(u) || u == '_';
}

inline bool is_ident_char(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || u == '_';
}

inline bool skip_line_comment(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i + 1 >= n || src[i] != '/' || src[i + 1] != '/') return false;
    i += 2;
    while (i < n) {
        if (src[i] == '\\') {
            if (i + 1 < n && src[i + 1] == '\n') {
                i += 2;
                continue;
            }
            if (i + 2 < n && src[i + 1] == '\r' && src[i + 2] == '\n') {
                i += 3;
                continue;
            }
        }
        if (src[i] == '\n') break;
        ++i;
    }
    return true;
}

inline bool skip_block_comment(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i + 1 >= n || src[i] != '/' || src[i + 1] != '*') return false;
    i += 2;
    while (i < n) {
        if (src[i] == '*' && i + 1 < n && src[i + 1] == '/') {
            i += 2;
            return true;
        }
        ++i;
    }
    return true;
}

inline void skip_ws_and_comments(const std::string& src, size_t& i) {
    const size_t n = src.size();
    while (i < n) {
        if (is_ws(src[i])) {
            ++i;
        } else if (skip_line_comment(src, i) || skip_block_comment(src, i)) {
            continue;
        } else {
            break;
        }
    }
}

// Match C++11 raw string literals: R"delim(...)delim", u8R"...", uR"...", UR"...", LR"...".
inline bool skip_raw_string(const std::string& src, size_t& i) {
    const size_t n = src.size();
    size_t quote_pos = std::string::npos;
    if (i + 1 < n && src[i] == 'R' && src[i + 1] == '"') {
        quote_pos = i + 1;
    } else if (i + 2 < n && (src[i] == 'u' || src[i] == 'U' || src[i] == 'L')
               && src[i + 1] == 'R' && src[i + 2] == '"') {
        quote_pos = i + 2;
    } else if (i + 3 < n && src[i] == 'u' && src[i + 1] == '8'
               && src[i + 2] == 'R' && src[i + 3] == '"') {
        quote_pos = i + 3;
    } else {
        return false;
    }
    const size_t d_start = quote_pos + 1;
    size_t d_end = d_start;
    while (d_end < n && src[d_end] != '(') {
        char c = src[d_end];
        if (c == ')' || c == '\\' || is_ws(c)) return false;
        ++d_end;
    }
    if (d_end >= n) return false;
    const size_t delim_len = d_end - d_start;
    size_t p = d_end + 1;
    while (p < n) {
        if (src[p] == ')' && p + 1 + delim_len < n
                && src.compare(p + 1, delim_len, src, d_start, delim_len) == 0
                && src[p + 1 + delim_len] == '"') {
            i = p + 1 + delim_len + 1;
            return true;
        }
        ++p;
    }
    i = n;
    return true;
}

inline void skip_quoted_literal(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i >= n) return;
    const char quote = src[i++];
    while (i < n) {
        if (src[i] == '\\') {
            i = (i + 1 < n) ? (i + 2) : n;
            continue;
        }
        if (src[i] == quote) {
            ++i;
            return;
        }
        if (quote == '\'' && src[i] == '\n') {
            return;
        }
        ++i;
    }
}

// Skip numeric literals so C++14 digit separators (e.g. 1'000'000) never
// get misparsed as character literals.
inline void skip_number_literal(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i >= n) return;
    ++i;
    while (i < n) {
        char c = src[i];
        if (c == '\'' && i + 1 < n && std::isalnum(static_cast<unsigned char>(src[i + 1]))) {
            i += 2;
            continue;
        }
        if ((c == 'e' || c == 'E' || c == 'p' || c == 'P')
                && i + 1 < n && (src[i + 1] == '+' || src[i + 1] == '-')) {
            i += 2;
            continue;
        }
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_') {
            ++i;
            continue;
        }
        break;
    }
}

inline std::string read_ident(const std::string& src, size_t& i) {
    const size_t n = src.size();
    const size_t start = i;
    while (i < n && is_ident_char(src[i])) ++i;
    return src.substr(start, i - start);
}

// Advance past one lexical atom (comment, raw/quoted string, number, identifier)
// when present; returns true if advanced.
inline bool skip_non_punct_atom(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i >= n) return false;
    char c = src[i];
    if (is_ws(c)) {
        ++i;
        return true;
    }
    if (skip_line_comment(src, i) || skip_block_comment(src, i)) return true;
    if (skip_raw_string(src, i)) return true;
    if (c == '"' || c == '\'') {
        skip_quoted_literal(src, i);
        return true;
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
        skip_number_literal(src, i);
        return true;
    }
    if (is_ident_start(c)) {
        while (i < n && is_ident_char(src[i])) ++i;
        return true;
    }
    return false;
}

inline void skip_balanced_braces(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i >= n || src[i] != '{') return;
    int depth = 1;
    ++i;
    while (i < n && depth > 0) {
        if (skip_non_punct_atom(src, i)) continue;
        if (src[i] == '{') {
            ++depth;
        } else if (src[i] == '}') {
            --depth;
        }
        ++i;
    }
}

inline void skip_template_head(const std::string& src, size_t& i) {
    const size_t n = src.size();
    if (i >= n || src[i] != '<') return;
    int angle = 1;
    int paren = 0;
    int bracket = 0;
    int brace = 0;
    ++i;
    while (i < n && angle > 0) {
        if (skip_non_punct_atom(src, i)) continue;
        char c = src[i];
        if (c == '(') {
            ++paren;
            ++i;
        } else if (c == ')') {
            if (paren > 0) --paren;
            ++i;
        } else if (c == '[') {
            ++bracket;
            ++i;
        } else if (c == ']') {
            if (bracket > 0) --bracket;
            ++i;
        } else if (c == '{') {
            ++brace;
            ++i;
        } else if (c == '}') {
            if (brace > 0) --brace;
            ++i;
        } else if (paren == 0 && bracket == 0 && brace == 0 && c == '<') {
            if (i + 1 < n && (src[i + 1] == '<' || src[i + 1] == '=')) {
                i += 2;
            } else {
                ++angle;
                ++i;
            }
        } else if (paren == 0 && bracket == 0 && brace == 0 && c == '>') {
            --angle;
            ++i;
        } else {
            ++i;
        }
    }
}

inline bool skip_to_semicolon_balanced(const std::string& src, size_t& i) {
    const size_t n = src.size();
    int paren = 0;
    int bracket = 0;
    int brace = 0;
    while (i < n) {
        if (skip_non_punct_atom(src, i)) continue;
        char c = src[i];
        if (c == '(') {
            ++paren;
        } else if (c == ')') {
            if (paren > 0) --paren;
        } else if (c == '[') {
            ++bracket;
        } else if (c == ']') {
            if (bracket > 0) --bracket;
        } else if (c == '{') {
            ++brace;
        } else if (c == '}') {
            if (brace > 0) --brace;
        } else if (c == ';' && paren == 0 && bracket == 0 && brace == 0) {
            ++i;
            return true;
        }
        ++i;
    }
    return false;
}

inline void skip_cxx_attributes(const std::string& src, size_t& i) {
    const size_t n = src.size();
    while (true) {
        skip_ws_and_comments(src, i);
        if (i + 1 >= n || src[i] != '[' || src[i + 1] != '[') break;
        int depth = 2;
        i += 2;
        while (i < n && depth > 0) {
            if (skip_non_punct_atom(src, i)) continue;
            if (src[i] == '[') ++depth;
            else if (src[i] == ']') --depth;
            ++i;
        }
    }
}

inline bool is_lifted_qualifier(const std::string& tok) {
    return tok == "__global__"
        || tok == "__device__"
        || tok == "__host__"
        || tok == "__constant__"
        || tok == "__managed__"
        || tok == "__launch_bounds__"
        || tok == "__forceinline__"
        || tok == "__noinline__"
        || tok == "__inline_static__"
        || tok == "__aicore__";
}

inline bool is_helper_decl_starter(const std::string& tok) {
    return tok == "struct"
        || tok == "class"
        || tok == "union"
        || tok == "enum"
        || tok == "using"
        || tok == "typedef"
        || tok == "constexpr"
        || tok == "static"
        || tok == "inline";
}

inline bool is_tag_keyword(const std::string& tok) {
    return tok == "struct" || tok == "class" || tok == "union" || tok == "enum";
}

inline bool is_control_flow_keyword(const std::string& tok) {
    return tok == "if" || tok == "else" || tok == "for" || tok == "while"
        || tok == "do" || tok == "switch" || tok == "case" || tok == "default"
        || tok == "return" || tok == "break" || tok == "continue" || tok == "goto"
        || tok == "try" || tok == "catch" || tok == "throw";
}

enum class DeclKind {
    None,
    LiftIfFollowed,
    MustLift,
};

inline DeclKind parse_one_decl(const std::string& src, size_t start, size_t& end_out) {
    const size_t n = src.size();
    size_t i = start;
    skip_cxx_attributes(src, i);
    skip_ws_and_comments(src, i);
    if (i >= n) return DeclKind::None;
    {
        size_t raw_probe = i;
        if (skip_raw_string(src, raw_probe)) return DeclKind::None;
    }
    if (!is_ident_start(src[i])) return DeclKind::None;

    const std::string first_tok = read_ident(src, i);
    if (is_control_flow_keyword(first_tok)) return DeclKind::None;

    bool must_lift = false;
    bool helper_starter = false;
    bool is_tag_or_typedef = is_tag_keyword(first_tok) || first_tok == "typedef";

    if (first_tok == "template") {
        skip_ws_and_comments(src, i);
        if (i >= n || src[i] != '<') return DeclKind::None;
        must_lift = true;
        skip_template_head(src, i);
    } else if (is_lifted_qualifier(first_tok)) {
        must_lift = true;
    } else if (is_helper_decl_starter(first_tok)) {
        helper_starter = true;
    } else if (first_tok == "extern") {
        skip_ws_and_comments(src, i);
        if (i < n && src[i] == '"') {
            skip_quoted_literal(src, i);
            must_lift = true;
        }
    }

    int paren = 0;
    int bracket = 0;
    bool saw_assign = false;
    bool saw_paren_before_brace = false;

    while (i < n) {
        skip_ws_and_comments(src, i);
        if (i >= n) return DeclKind::None;
        char c = src[i];
        if (c == '(') {
            if (paren == 0 && bracket == 0 && !saw_assign) {
                saw_paren_before_brace = true;
            }
            ++paren;
            ++i;
        } else if (c == ')') {
            if (paren > 0) --paren;
            ++i;
        } else if (c == '[') {
            ++bracket;
            ++i;
        } else if (c == ']') {
            if (bracket > 0) --bracket;
            ++i;
        } else if (c == '{') {
            if (paren == 0 && bracket == 0) {
                if (!must_lift && !helper_starter) return DeclKind::None;
                skip_balanced_braces(src, i);
                size_t probe = i;
                skip_ws_and_comments(src, probe);
                if (probe < n && src[probe] == ';') {
                    i = probe + 1;
                } else if (saw_assign || (!saw_paren_before_brace && is_tag_or_typedef)) {
                    if (skip_to_semicolon_balanced(src, probe)) {
                        i = probe;
                    }
                }
                end_out = i;
                return must_lift ? DeclKind::MustLift : DeclKind::LiftIfFollowed;
            }
            skip_balanced_braces(src, i);
        } else if (c == ';') {
            if (paren == 0 && bracket == 0) {
                if (!must_lift && !helper_starter) return DeclKind::None;
                end_out = i + 1;
                return must_lift ? DeclKind::MustLift : DeclKind::LiftIfFollowed;
            }
            ++i;
        } else if (c == '=') {
            if (paren == 0 && bracket == 0) {
                if (i + 1 < n && src[i + 1] == '=') {
                    i += 2;
                } else {
                    saw_assign = true;
                    ++i;
                }
            } else {
                ++i;
            }
        } else if (skip_raw_string(src, i)) {
            continue;
        } else if (c == '"' || c == '\'') {
            skip_quoted_literal(src, i);
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            skip_number_literal(src, i);
        } else if (is_ident_start(c)) {
            std::string tok = read_ident(src, i);
            if (paren == 0 && bracket == 0 && !saw_assign) {
                if (is_lifted_qualifier(tok)) {
                    must_lift = true;
                } else if (is_tag_keyword(tok)) {
                    is_tag_or_typedef = true;
                } else if (tok == "template") {
                    size_t p2 = i;
                    skip_ws_and_comments(src, p2);
                    if (p2 < n && src[p2] == '<') {
                        must_lift = true;
                        i = p2;
                        skip_template_head(src, i);
                    }
                }
            }
        } else {
            ++i;
        }
    }
    return DeclKind::None;
}

} // namespace code_source_split_detail

// Split a jt.code source string into leading namespace-scope definitions
// (`src.substr(0, offset)`) and the host body executed inside
// `CodeOp::jit_run()` (`src.substr(offset)`).
//
// Lifts leading CUDA/device/template definitions (including forward
// declarations and helper types/constants/aliases preceding them) while
// keeping comments directly before the host body and all host statements
// (including underscore-prefixed identifiers and standalone `static`/`using`/
// `struct` statements with no following kernel) inside `CodeOp::jit_run()`.
inline size_t find_code_host_body_offset(const std::string& src) {
    using namespace code_source_split_detail;
    const size_t n = src.size();
    size_t last_lifted_end = 0;
    size_t scan = 0;
    while (scan < n) {
        skip_ws_and_comments(src, scan);
        if (scan >= n) break;
        size_t decl_end = scan;
        DeclKind kind = parse_one_decl(src, scan, decl_end);
        if (kind == DeclKind::None || decl_end <= scan) {
            break;
        }
        if (kind == DeclKind::MustLift) {
            last_lifted_end = decl_end;
        }
        scan = decl_end;
    }
    size_t host_start = last_lifted_end;
    while (host_start < n && is_ws(src[host_start])) {
        ++host_start;
    }
    return host_start;
}

} // namespace jittor
