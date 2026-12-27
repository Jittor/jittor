// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// A separate module keeps first-use PTX compilation of a strided read
// independent of concatenation, normalization and indexing kernels.
#include "common.cuh"
#include "strided_copy.cuh"
#include "ops/composite/contiguous_transpose_cuda.h"

namespace jittor {
using namespace fast_ops_detail;

namespace {

template <typename T>
__global__ void k_strided_to_dense_2d_contig_inner(
    T* __restrict__ dst, const T* __restrict__ src,
    int64_t row_stride, int64_t cols, int64_t total
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < total; i += step) {
        int64_t r = i / cols;
        int64_t c = i - r * cols;
        dst[i] = src[r * row_stride + c];
    }
}

template <typename T>
__global__ void k_strided_to_dense_nd(
    T* __restrict__ dst, const T* __restrict__ src, StridedCopyArgs args
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < args.total; i += step) {
        int64_t rem = i;
        int64_t off = 0;
        #pragma unroll
        for (int d = 7; d >= 0; --d) {
            if (d < args.rank) {
                int64_t l = args.lens[d];
                int64_t q = rem / l;
                int64_t idx = rem - q * l;
                off += idx * args.strides[d];
                rem = q;
            }
        }
        dst[i] = src[off];
    }
}

template <typename T>
static void launch_strided_to_dense_t(void* dst_v, const void* src_v, const StridedCopyArgs& args, cudaStream_t stream) {
    auto* dst = static_cast<T*>(dst_v);
    const auto* src = static_cast<const T*>(src_v);
    int64_t raw_blocks = (args.total + 255) / 256;
    int blocks = raw_blocks > 65535 ? 65535 : (raw_blocks < 1 ? 1 : static_cast<int>(raw_blocks));
    if (args.rank == 2 && args.strides[1] == 1) {
        k_strided_to_dense_2d_contig_inner<T><<<blocks, 256, 0, stream>>>(
            dst, src, args.strides[0], args.lens[1], args.total);
    } else {
        k_strided_to_dense_nd<T><<<blocks, 256, 0, stream>>>(dst, src, args);
    }
}

} // namespace

void cuda_fast_strided_to_dense(
    void* dst, const void* src,
    const int64_t* shape, const int64_t* src_strides,
    int rank, int elem_bytes
) {
    if (rank < 1 || rank > 8) return;
    if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return;
    StridedCopyArgs args{};
    args.base_offset = 0;
    args.total = 1;
    args.rank = 0;
    for (int d = 0; d < rank; ++d) {
        if (shape[d] <= 0) return;
        if (shape[d] > 1) {
            int64_t st = src_strides[d];
            int64_t expected_outer = 0;
            if (args.rank > 0 && st > 0 && checked_mul_i64(st, shape[d], expected_outer)
                    && args.strides[args.rank - 1] == expected_outer) {
                CHECK(checked_mul_i64(args.lens[args.rank - 1], shape[d], args.lens[args.rank - 1]))
                    << "cuda_fast_strided_to_dense length overflow";
                args.strides[args.rank - 1] = st;
            } else {
                args.strides[args.rank] = st;
                args.lens[args.rank] = shape[d];
                args.rank++;
            }
            CHECK(checked_mul_i64(args.total, shape[d], args.total))
                << "cuda_fast_strided_to_dense total elements overflow";
        }
    }
    cudaStream_t stream = fast_ops_stream();
    if (args.rank == 0 || (args.rank == 1 && args.strides[0] == 1)) {
        checkCudaErrors(cudaMemcpyAsync(
            dst, src, static_cast<size_t>(args.total) * static_cast<size_t>(elem_bytes),
            cudaMemcpyDeviceToDevice, stream));
        return;
    }
    // Coalescing above leaves at most one dense batch dimension.
    if (args.rank == 2 || args.rank == 3) {
        const int last = args.rank - 1;
        const auto rows = args.lens[last], cols = args.lens[last-1];
        if (args.strides[last-1] == 1 && args.strides[last] == cols &&
                (last == 1 || args.strides[0] == rows * cols)) {
            using cuda_transpose::launch;
            if ((elem_bytes == 2 && launch<uint16_t>(src, dst, rows, cols, args.total, stream)) ||
                (elem_bytes == 4 && launch<uint32_t>(src, dst, rows, cols, args.total, stream)) ||
                (elem_bytes == 8 && launch<uint64_t>(src, dst, rows, cols, args.total, stream))) {
                checkCudaErrors(cudaGetLastError());
                return;
            }
        }
    }
    if (args.rank >= 2 && args.strides[args.rank - 1] == 1) {
        int64_t inner_bytes = 0;
        const bool inner_ok = checked_mul_i64(
            args.lens[args.rank - 1], static_cast<int64_t>(elem_bytes), inner_bytes);
        bool vec16 = inner_ok && (inner_bytes % 16 == 0)
            && (reinterpret_cast<uintptr_t>(dst) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(src) % 16 == 0);
        if (vec16) {
            for (int d = 0; d < args.rank - 1; ++d) {
                int64_t stride_bytes = 0;
                if (!checked_mul_i64(args.strides[d], static_cast<int64_t>(elem_bytes), stride_bytes)
                        || (stride_bytes % 16 != 0)) {
                    vec16 = false;
                    break;
                }
            }
        }
        if (vec16) {
            StridedCopyArgs vargs = args;
            int scale = 16 / elem_bytes;
            vargs.lens[vargs.rank - 1] /= scale;
            for (int d = 0; d < vargs.rank - 1; ++d) vargs.strides[d] /= scale;
            vargs.total /= scale;
            launch_strided_to_dense_t<uint4>(dst, src, vargs, stream);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    switch (elem_bytes) {
        case 1: launch_strided_to_dense_t<uint8_t>(dst, src, args, stream); break;
        case 2: launch_strided_to_dense_t<uint16_t>(dst, src, args, stream); break;
        case 4: launch_strided_to_dense_t<uint32_t>(dst, src, args, stream); break;
        case 8: launch_strided_to_dense_t<uint64_t>(dst, src, args, stream); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
