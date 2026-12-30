// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <array>
#include <climits>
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

inline int64 checked_mul64(int64 a, int64 b, const char* what);
inline int64 checked_add64(int64 a, int64 b, const char* what);
inline int64 checked_sub64(int64 a, int64 b, const char* what);
inline int checked_int32(int64 v, const char* what);

struct Layout {
    int index[4];

    Layout(const char (&logical)[5], const string& format) {
        USER_CHECK(format.size() == 4) << "Not a valid format" << format;
        for (int i = 0; i < 4; ++i)
            index[i] = axis(format.c_str(), logical[i]);
    }

    std::array<int64, 4> read(const Var* value) const {
        const auto& shape = value->shape;
        USER_CHECKop(shape.size(),==,4);
        return {shape[index[0]], shape[index[1]], shape[index[2]], shape[index[3]]};
    }

    void write(Var* value, const std::array<int64, 4>& logical) const {
        int64 shape[4];
        int64 numel = 1;
        for (int i = 0; i < 4; ++i) {
            USER_CHECK(logical[i] >= 0) << "conv2d output dimension must be nonnegative" << logical[i];
            shape[index[i]] = logical[i];
            numel = checked_mul64(numel, logical[i], "output numel");
        }
        const int64 itemsize = static_cast<int64>(value->dsize());
        if (itemsize > 0)
            (void)checked_mul64(numel, itemsize, "output nbytes");
        value->set_shape(NanoVector(shape[0], shape[1], shape[2], shape[3]));
    }
};

inline int64 checked_mul64(int64 a, int64 b, const char* what) {
    int64 out = 0;
    USER_CHECK(!__builtin_mul_overflow(a, b, &out))
        << "conv2d integer overflow in" << what << a << b;
    return out;
}

inline int64 checked_add64(int64 a, int64 b, const char* what) {
    int64 out = 0;
    USER_CHECK(!__builtin_add_overflow(a, b, &out))
        << "conv2d integer overflow in" << what << a << b;
    return out;
}

inline int64 checked_sub64(int64 a, int64 b, const char* what) {
    int64 out = 0;
    USER_CHECK(!__builtin_sub_overflow(a, b, &out))
        << "conv2d integer overflow in" << what << a << b;
    return out;
}

inline int checked_int32(int64 v, const char* what) {
    USER_CHECK(v >= 0 && v <= static_cast<int64>(INT_MAX))
        << "conv2d descriptor exceeds 32-bit int limit for" << what << v;
    return static_cast<int>(v);
}

// The cuDNN JIT needs dimensions and dense strides in logical NCHW
// order. Compute the strides in checked 64-bit storage order and verify
// 32-bit cuDNN descriptor representability before narrowing.
inline void dense_activation(const Var* value, const char* format,
                             int (&dims)[4], int (&strides)[4]) {
    const auto& shape = value->shape;
    USER_CHECKop(shape.size(),==,4);
    const int order[] = {axis(format, 'a'), axis(format, 'b'),
                         axis(format, 'c'), axis(format, 'd')};
    int64 physical[4] = {0, 0, 0, 1};
    for (int i = 0; i < 4; ++i)
        USER_CHECK(shape[i] >= 0) << "conv2d activation dimension must be nonnegative" << shape[i];
    for (int i = 2; i >= 0; --i)
        physical[i] = checked_mul64(physical[i + 1], shape[i + 1], "activation stride");
    (void)checked_mul64(physical[0], shape[0], "activation numel");
    for (int i = 0; i < 4; ++i) {
        dims[i] = checked_int32(shape[order[i]], "activation dim");
        strides[i] = checked_int32(physical[order[i]], "activation stride");
    }
}

inline void filter_dims(const Var* value, const char* format, int (&dims)[4]) {
    const auto& shape = value->shape;
    USER_CHECKop(shape.size(),==,4);
    const int order[] = {axis(format, 'o'), axis(format, 'i'),
                         axis(format, 'h'), axis(format, 'w')};
    int64 numel = 1;
    for (int i = 0; i < 4; ++i) {
        USER_CHECK(shape[i] >= 0) << "conv2d filter dimension must be nonnegative" << shape[i];
        numel = checked_mul64(numel, shape[i], "filter numel");
    }
    for (int i = 0; i < 4; ++i)
        dims[i] = checked_int32(shape[order[i]], "filter dim");
}

inline int64 output_size(int64 input, int64 kernel, int64 stride, int64 padding, int64 dilation) {
    USER_CHECK(input >= 0) << "conv2d input size must be nonnegative" << input;
    USER_CHECK(kernel > 0) << "conv2d kernel size must be positive" << kernel;
    USER_CHECK(stride > 0) << "conv2d stride must be positive" << stride;
    USER_CHECK(padding >= 0) << "conv2d padding must be nonnegative" << padding;
    USER_CHECK(dilation > 0) << "conv2d dilation must be positive" << dilation;
    const int64 padded = checked_add64(input, checked_mul64(2LL, padding, "padding"), "padded input");
    const int64 effective_kernel = checked_add64(
        checked_mul64(kernel - 1LL, dilation, "effective kernel"), 1LL, "effective kernel");
    USER_CHECK(padded >= effective_kernel)
        << "conv2d calculated output size is non-positive: padded input" << padded
        << "is smaller than effective kernel" << effective_kernel;
    return checked_add64(checked_sub64(padded, effective_kernel, "output span") / stride, 1LL, "output size");
}

inline Layout activation(const string& format) { return Layout("abcd", format); }
inline Layout filter(const string& format) { return Layout("oihw", format); }

} // namespace conv2d
} // namespace jittor
