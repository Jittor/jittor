// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <cstdint>

namespace jittor {
namespace fast_ops_detail {

struct StridedCopyArgs {
    int64_t base_offset;
    int64_t strides[8];
    int64_t lens[8];
    int64_t total;
    int rank;
};

static inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

} // namespace fast_ops_detail
} // namespace jittor
