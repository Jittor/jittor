// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <array>
#include "core/var.h"

namespace jittor {
namespace conv2d {

// Formats name the physical axes. Activations use abcd (NCHW) and
// filters use oihw. Keep the literal lookup usable by cuDNN's JIT.
inline int axis(const char* format, char c) {
    // Layout checks the length before lookup. The JIT passes a four-axis
    // literal. Keep a comparison error with both operands for a missing axis.
    for (int i = 0; i < 3; ++i)
        if (format[i] == c) return i;
    USER_CHECKop(c,==,format[3]) << "Not a valid format" << format << c;
    return 3;
}

struct Layout {
    int index[4];

    Layout(const char (&logical)[5], const string& format) {
        USER_CHECK(format.size() == 4) << "Not a valid format" << format;
        for (int i = 0; i < 4; ++i)
            index[i] = axis(format.c_str(), logical[i]);
    }

    std::array<int64, 4> read(const Var* value) const {
        const auto& shape = value->shape;
        // The backend boundary checked each operand's rank before inference.
        return {shape[index[0]], shape[index[1]], shape[index[2]], shape[index[3]]};
    }

    void write(Var* value, const std::array<int64, 4>& logical) const {
        int64 shape[4];
        for (int i = 0; i < 4; ++i) shape[index[i]] = logical[i];
        value->set_shape(NanoVector(shape[0], shape[1], shape[2], shape[3]));
    }
};

// The cuDNN JIT needs dimensions and dense strides in logical NCHW
// order. Compute the strides in storage order before permuting both.
inline void dense_activation(const Var* value, const char* format,
                             int (&dims)[4], int (&strides)[4]) {
    const auto& shape = value->shape;
    const int order[] = {axis(format, 'a'), axis(format, 'b'),
                         axis(format, 'c'), axis(format, 'd')};
    int physical[] = {0, 0, 0, 1};
    for (int i = 2; i >= 0; --i)
        physical[i] = physical[i + 1] * shape[i + 1];
    for (int i = 0; i < 4; ++i) {
        dims[i] = static_cast<int>(shape[order[i]]);
        strides[i] = physical[order[i]];
    }
}

inline int64 output_size(int64 input, int64 kernel, int stride, int padding, int dilation) {
    return (input + 2LL * padding - (kernel - 1) * dilation - 1) / stride + 1;
}

inline Layout activation(const string& format) { return Layout("abcd", format); }
inline Layout filter(const string& format) { return Layout("oihw", format); }

} // namespace conv2d
} // namespace jittor
