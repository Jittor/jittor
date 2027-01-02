// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/rope_code_token.h"
#include "ops/composite/code_source.h"

namespace jittor {

const string& rotate_half_code_token() {
    static const string header;
    static const string src = R"(
    __global__ __launch_bounds__(256) static void rotate_halves(const in0_type* input, out0_type* out,
            long long count, int h, int s, int width, longlong3 strides) {
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
                i += (long long)gridDim.x * blockDim.x) {
            const int d = i % width;
            const long long row = i / width;
            const long long hs = static_cast<long long>(h) * s;
            const long long start = row / hs * strides.x
                + row / s % h * strides.y + row % s * strides.z;
            const int half = width / 2;
            out[i] = d < half ? out0_type(-float(input[start + d + half]))
                               : input[start + d - half];
        }
        return;
    }
    const int blocks = std::min<int64_t>((out0->num + 255) / 256, 65535);
    rotate_halves<<<blocks, 256>>>(in0_p, out0_p, out0->num, in0_shape1, in0_shape2,
        in0_shape3, make_longlong3(in0->storage_stride(0), in0->storage_stride(1),
                                   in0->storage_stride(2)));
    #ifdef IS_ROCM
    CHECK(hipGetLastError() == hipSuccess);
    #else
    CHECK(cudaGetLastError() == cudaSuccess);
    #endif
    )";
    static const string* const code = &code_source_token(header, src);
    return *code;
}

} // namespace jittor
