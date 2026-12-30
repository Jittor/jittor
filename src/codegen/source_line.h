#pragma once
#include "core/common.h"

namespace jittor {

// One-based source line before pos, including an error cursor past the end.
static inline uint source_line_at(const string& src, uint pos) {
    uint line = 1;
    for (uint i=0; i<pos && i<src.size(); i++)
        if (src[i] == '\n') line++;
    return line;
}

// Both parsers skip escaped characters. Leave the diagnostic and error
// category to the caller, with pos at the point where scanning ended.
static inline bool consume_quoted_literal(const string& src, uint& pos, uint end) {
    char quote = src[pos++];
    while (pos < end) {
        if (src[pos] == '\\') {
            pos += 2;
            continue;
        }
        if (src[pos++] == quote) return true;
    }
    return false;
}

} // namespace jittor
