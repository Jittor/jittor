// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <climits>
#include "core/var.h"
#include "cub_arg_reduce_op.h"
#include <vector>
#include "core/executor.h"
#include "ops/composite/arg_reduce_op.h"
#ifdef JIT_cuda
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/cub.cuh>
#endif

namespace jittor {

#ifndef JIT
CubArgReduceOp::CubArgReduceOp(Var* x, Var* offsets, NanoString op, bool keepdims)
    : x(x), offsets(offsets), op(op), keepdims(keepdims) {
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    USER_CHECK(offsets->dtype()==ns_int32);
    y = create_output(nullptr, ns_int32);
    y_key = create_output(nullptr, x->dtype());
    set_flag(OpFlags::_manual_set_vnbb);
    y->set_flag(VarFlags::_needed_by_backward);
}

VarPtr CubArgReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return ArgReduceOp::get_grad(out, dout, v, v_index, v->shape.size()-1, y);
}

void CubArgReduceOp::infer_shape() {
    int64 n = 1;
    for (int i = 0; i < x->shape.size(); ++i) {
        if (i < x->shape.size() - 1) {
            n *= x->shape[i];
        }
    }
    USER_CHECK(x->num <= INT_MAX)
        << "cub_arg_reduce requires x->num <= INT_MAX for int32 segment offsets, got "
        << x->num;
    USER_CHECKop(offsets->shape.size(),==,1);
    USER_CHECKop(offsets->shape[0],==,n + 1);
    NanoVector shape;
    for (int i = 0; i < x->shape.size() - 1; ++i) {
        shape.push_back(x->shape[i]);
    }
    if (keepdims) {
        shape.push_back(1);
    }
    y->set_shape(shape);
    y_key->set_shape(shape);
    // A rank-0 result -- arg_reduce over a 1-D input without keepdims -- is a
    // scalar, which is what ArgReduceOp's own kernel produces and what numpy
    // and torch return. Padding it to shape (1,) here made the same call
    // answer with a different rank depending on whether a CUDA device was
    // present.
    if (shape.size() == 0) {
        y->set_flag(VarFlags::_is_scalar);
        y_key->set_flag(VarFlags::_is_scalar);
    }
}

void CubArgReduceOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Toffsets:" << offsets->dtype();
    jk << "«IS_MIN=" << JK::hex(op == ns_minimum ? 1 : 0);
    jk << "«WARP_ARG=" << JK::hex(
        x->dtype() == ns_float32 || x->dtype() == ns_float64 ||
        x->dtype() == ns_int32 || x->dtype() == ns_int64 ||
        x->dtype() == ns_uint32 || x->dtype() == ns_uint64);
    jk << "«FUNC:";
    if (op==ns_minimum)
        jk << "ArgMin";
    else 
        jk << "ArgMax";
}

#else // JIT
#ifdef JIT_cuda

static __global__ void split(cub::KeyValuePair<int, Tx>* a, Tx* key, int* val, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int tnum = blockDim.x * gridDim.x;
    for (int i=tid; i<n; i+=tnum) {
        val[i] = a[i].key;
        key[i] = a[i].value;
    }
}

// Strict total order on (value, index): NaN propagates (earliest NaN wins),
// and finite/infinite ties break in favor of the smaller index. This matches
// NumPy/PyTorch argmax/argmin and makes lane, warp, and block reductions
// associative and commutative.
__device__ __forceinline__ bool arg_is_better(Tx cand_v, int cand_i, Tx best_v, int best_i) {
    const bool cand_nan = !(cand_v == cand_v);
    const bool best_nan = !(best_v == best_v);
    if (cand_nan || best_nan) {
        if (cand_nan && best_nan) return cand_i < best_i;
        return cand_nan;
    }
    #if IS_MIN
    return (cand_v < best_v) || (cand_v == best_v && cand_i < best_i);
    #else
    return (cand_v > best_v) || (cand_v == best_v && cand_i < best_i);
    #endif
}

template <int TPB>
static __global__ void block_seg_arg_reduce_shared(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp,
    int64 num_segments,
    int64 x_num
) {
    __shared__ Tx s_val[TPB];
    __shared__ int s_idx[TPB];
    __shared__ int s_has[TPB];
    const int tid = threadIdx.x;

    for (int64 seg = blockIdx.x; seg < num_segments; seg += gridDim.x) {
        const int64 seg_start = (int64)offsets[seg];
        const int64 seg_end = (int64)offsets[seg + 1];
        if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
            if (tid == 0) {
                yp[seg] = 0;
                y_keyp[seg] = Tx(0);
            }
            continue;
        }
        const int64 seg_len = seg_end - seg_start;

        bool has_val = false;
        Tx best_v = Tx(0);
        int best_i = 0;
        for (int64 i = tid; i < seg_len; i += TPB) {
            Tx v = xp[seg_start + i];
            if (!has_val || arg_is_better(v, (int)i, best_v, best_i)) {
                best_v = v;
                best_i = (int)i;
                has_val = true;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        s_has[tid] = (int)has_val;
        __syncthreads();
        for (int stride = TPB >> 1; stride > 0; stride >>= 1) {
            if (tid < stride && s_has[tid + stride]) {
                if (!s_has[tid] || arg_is_better(s_val[tid + stride], s_idx[tid + stride], s_val[tid], s_idx[tid])) {
                    s_val[tid] = s_val[tid + stride];
                    s_idx[tid] = s_idx[tid + stride];
                    s_has[tid] = 1;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && s_has[0]) {
            yp[seg] = s_idx[0];
            y_keyp[seg] = s_val[0];
        }
        __syncthreads();
    }
}

#if WARP_ARG
// Direct 1-pass warp-per-segment argmax/argmin: writes indices and values
// directly without allocating temporary KeyValuePair buffers or a split kernel.
static __global__ void warp_seg_arg_reduce(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp,
    int64 num_segments,
    int64 x_num
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64 warps_per_block = blockDim.x >> 5;
    const int64 total_warps = static_cast<int64>(gridDim.x) * warps_per_block;

    for (int64 seg = static_cast<int64>(blockIdx.x) * warps_per_block + warp_in_block;
         seg < num_segments;
         seg += total_warps) {
        const int64 seg_start = (int64)offsets[seg];
        const int64 seg_end = (int64)offsets[seg + 1];
        if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
            if (lane == 0) {
                yp[seg] = 0;
                y_keyp[seg] = Tx(0);
            }
            continue;
        }
        const int64 seg_len = seg_end - seg_start;

        bool has_val = false;
        Tx best_v = Tx(0);
        int best_i = 0;
        for (int64 i = lane; i < seg_len; i += 32) {
            Tx v = xp[seg_start + i];
            if (!has_val || arg_is_better(v, (int)i, best_v, best_i)) {
                best_v = v;
                best_i = (int)i;
                has_val = true;
            }
        }
        // Warp shuffle reduction using the same NaN-aware, first-occurrence order
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
            if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
                best_v = ov;
                best_i = oi;
                has_val = true;
            }
        }
        if (lane == 0 && has_val) {
            yp[seg] = best_i;
            y_keyp[seg] = best_v;
        }
    }
}

template <int TPB>
static __global__ void block_seg_arg_reduce(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp,
    int64 num_segments,
    int64 x_num
) {
    constexpr int WARPS = TPB / 32;
    __shared__ Tx s_val[WARPS];
    __shared__ int s_idx[WARPS];
    __shared__ int s_has[WARPS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int64 seg = blockIdx.x; seg < num_segments; seg += gridDim.x) {
        const int64 seg_start = (int64)offsets[seg];
        const int64 seg_end = (int64)offsets[seg + 1];
        if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
            if (threadIdx.x == 0) {
                yp[seg] = 0;
                y_keyp[seg] = Tx(0);
            }
            continue;
        }
        const int64 seg_len = seg_end - seg_start;

        bool has_val = false;
        Tx best_v = Tx(0);
        int best_i = 0;
        for (int64 i = threadIdx.x; i < seg_len; i += TPB) {
            Tx v = xp[seg_start + i];
            if (!has_val || arg_is_better(v, (int)i, best_v, best_i)) {
                best_v = v;
                best_i = (int)i;
                has_val = true;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
            if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
                best_v = ov;
                best_i = oi;
                has_val = true;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_i;
            s_has[warp] = (int)has_val;
        }
        __syncthreads();
        if (warp == 0) {
            has_val = (lane < WARPS) ? (s_has[lane] != 0) : false;
            best_v = (lane < WARPS) ? s_val[lane] : Tx(0);
            best_i = (lane < WARPS) ? s_idx[lane] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
                int oi = __shfl_down_sync(0xffffffffu, best_i, d);
                int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
                if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
                    best_v = ov;
                    best_i = oi;
                    has_val = true;
                }
            }
            if (lane == 0 && has_val) {
                yp[seg] = best_i;
                y_keyp[seg] = best_v;
            }
        }
        __syncthreads();
    }
}

template <int TPB>
static __global__ void single_seg_arg_reduce_1block(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp,
    int64 x_num
) {
    const int64 seg_start = (int64)offsets[0];
    const int64 seg_end = (int64)offsets[1];
    if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
        if (threadIdx.x == 0) {
            yp[0] = 0;
            y_keyp[0] = Tx(0);
        }
        return;
    }
    const int64 seg_len = seg_end - seg_start;

    bool has_val = false;
    Tx best_v = Tx(0);
    int best_i = 0;
    for (int64 i = threadIdx.x; i < seg_len; i += TPB) {
        Tx v = xp[seg_start + i];
        if (!has_val || arg_is_better(v, (int)i, best_v, best_i)) {
            best_v = v;
            best_i = (int)i;
            has_val = true;
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
        int oi = __shfl_down_sync(0xffffffffu, best_i, d);
        int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
        if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
            has_val = true;
        }
    }
    constexpr int WARPS = TPB / 32;
    __shared__ Tx s_val[WARPS];
    __shared__ int s_idx[WARPS];
    __shared__ int s_has[WARPS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_has[warp] = (int)has_val;
    }
    __syncthreads();
    if (warp == 0) {
        has_val = (lane < WARPS) ? (s_has[lane] != 0) : false;
        best_v = (lane < WARPS) ? s_val[lane] : Tx(0);
        best_i = (lane < WARPS) ? s_idx[lane] : 0;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
            if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
                best_v = ov;
                best_i = oi;
                has_val = true;
            }
        }
        if (lane == 0 && has_val) {
            yp[0] = best_i;
            y_keyp[0] = best_v;
        }
    }
}

template <int TPB>
static __global__ void single_seg_arg_reduce_stage1(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    Tx* __restrict__ part_val,
    int* __restrict__ part_idx,
    int64 x_num
) {
    const int64 seg_start = (int64)offsets[0];
    const int64 seg_end = (int64)offsets[1];
    if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
        if (threadIdx.x == 0) part_idx[blockIdx.x] = -1;
        return;
    }
    const int64 seg_len = seg_end - seg_start;

    bool has_val = false;
    Tx best_v = Tx(0);
    int best_i = -1;
    const int64 stride = (int64)gridDim.x * TPB;
    for (int64 i = (int64)blockIdx.x * TPB + threadIdx.x; i < seg_len; i += stride) {
        Tx v = xp[seg_start + i];
        if (!has_val || arg_is_better(v, (int)i, best_v, best_i)) {
            best_v = v;
            best_i = (int)i;
            has_val = true;
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
        int oi = __shfl_down_sync(0xffffffffu, best_i, d);
        int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
        if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
            has_val = true;
        }
    }
    constexpr int WARPS = TPB / 32;
    __shared__ Tx s_val[WARPS];
    __shared__ int s_idx[WARPS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = has_val ? best_i : -1;
    }
    __syncthreads();
    if (warp == 0) {
        best_i = (lane < WARPS) ? s_idx[lane] : -1;
        best_v = (lane < WARPS) ? s_val[lane] : Tx(0);
        has_val = (best_i >= 0);
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
            if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
                best_v = ov;
                best_i = oi;
                has_val = true;
            }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = best_v;
            part_idx[blockIdx.x] = has_val ? best_i : -1;
        }
    }
}

static __global__ void single_seg_arg_reduce_stage2(
    const Tx* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int num_blocks,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp
) {
    bool has_val = false;
    Tx best_v = Tx(0);
    int best_i = -1;
    for (int i = threadIdx.x; i < num_blocks; i += 128) {
        int idx = part_idx[i];
        if (idx >= 0) {
            Tx v = part_val[i];
            if (!has_val || arg_is_better(v, idx, best_v, best_i)) {
                best_v = v;
                best_i = idx;
                has_val = true;
            }
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
        int oi = __shfl_down_sync(0xffffffffu, best_i, d);
        int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
        if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
            has_val = true;
        }
    }
    __shared__ Tx s_val[4];
    __shared__ int s_idx[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = has_val ? best_i : -1;
    }
    __syncthreads();
    if (warp == 0) {
        best_i = (lane < 4) ? s_idx[lane] : -1;
        best_v = (lane < 4) ? s_val[lane] : Tx(0);
        has_val = (best_i >= 0);
        #pragma unroll
        for (int d = 2; d > 0; d >>= 1) {
            Tx ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int ohas = __shfl_down_sync(0xffffffffu, (int)has_val, d);
            if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
                best_v = ov;
                best_i = oi;
                has_val = true;
            }
        }
        if (lane == 0) {
            yp[0] = has_val ? best_i : 0;
            y_keyp[0] = has_val ? best_v : Tx(0);
        }
    }
}
#endif

void CubArgReduceOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    auto* __restrict__ offsetsp = offsets->ptr<Toffsets>();

    int64 num_segments_64 = 1;
    for (int i = 0; i < x->shape.size() - 1; ++i) {
        num_segments_64 *= x->shape[i];
    }
    if (num_segments_64 <= 0) return;
    CHECK(num_segments_64 <= INT_MAX && x->num <= INT_MAX)
        << "cub_arg_reduce exceeds int32 segment offset range: num_segments="
        << num_segments_64 << ", x->num=" << x->num;
    const int num_segments = static_cast<int>(num_segments_64);
    const int64 x_num = x->num;
    auto* __restrict__ yp = y->ptr<int>();
    auto* __restrict__ y_keyp = y_key->ptr<Tx>();
    if (x_num <= 0) {
        CHECK(cudaMemsetAsync(yp, 0, y->size, 0) == cudaSuccess);
        CHECK(cudaMemsetAsync(y_keyp, 0, y_key->size, 0) == cudaSuccess);
        return;
    }

    const int64 last_dim = x->shape.size() ? x->shape[x->shape.size() - 1] : 0;
    #if WARP_ARG
    if (num_segments == 1 && last_dim > 0) {
        if (last_dim <= 8192) {
            single_seg_arg_reduce_1block<256><<<1, 256>>>(xp, offsetsp, yp, y_keyp, x_num);
            return;
        }
        const int num_blocks = static_cast<int>(std::min<int64>(128, (last_dim + 1023) / 1024));
        const size_t val_bytes = ((size_t)num_blocks * sizeof(Tx) + 15) & ~size_t(15);
        const size_t total_bytes = val_bytes + (size_t)num_blocks * sizeof(int);
        size_t part_alloc;
        char* part_buf = (char*)runtime_executor().temp_allocator->alloc(total_bytes, part_alloc);
        Tx* part_val = reinterpret_cast<Tx*>(part_buf);
        int* part_idx = reinterpret_cast<int*>(part_buf + val_bytes);
        single_seg_arg_reduce_stage1<256><<<num_blocks, 256>>>(xp, offsetsp, part_val, part_idx, x_num);
        single_seg_arg_reduce_stage2<<<1, 128>>>(part_val, part_idx, num_blocks, yp, y_keyp);
        runtime_executor().temp_allocator->free(part_buf, total_bytes, part_alloc);
        return;
    }
    if (num_segments >= 2 && last_dim > 0) {
        if (last_dim <= 2048) {
            const int blocks = static_cast<int>(std::min<int64>((num_segments_64 + 7) / 8, 65535));
            warp_seg_arg_reduce<<<blocks, 256>>>(xp, offsetsp, yp, y_keyp, num_segments_64, x_num);
            return;
        }
        const int blocks = static_cast<int>(std::min<int64>(num_segments_64, 65535));
        block_seg_arg_reduce<256><<<blocks, 256>>>(xp, offsetsp, yp, y_keyp, num_segments_64, x_num);
        return;
    }
    #endif
    if (last_dim > 0) {
        const int blocks = static_cast<int>(std::min<int64>(num_segments_64, 65535));
        block_seg_arg_reduce_shared<256><<<blocks, 256>>>(xp, offsetsp, yp, y_keyp, num_segments_64, x_num);
        return;
    }

    size_t allocation_dout;
    cub::KeyValuePair<int, Tx> *d_out = (cub::KeyValuePair<int, Tx> *)runtime_executor().temp_allocator->alloc(sizeof(cub::KeyValuePair<int, Tx>) * num_segments, allocation_dout);

    // Determine temporary device storage requirements
    void     *d_temp_storage = NULL;
    size_t   temp_storage_bytes = 0;
    cub::DeviceSegmentedReduce::@FUNC@@(d_temp_storage, temp_storage_bytes,
        xp, d_out, num_segments, offsetsp, offsetsp + 1);
    // Allocate temporary storage
    size_t allocation;
    d_temp_storage = runtime_executor().temp_allocator->alloc(temp_storage_bytes, allocation);
    // Run reduction operation
    cub::DeviceSegmentedReduce::@FUNC@@(d_temp_storage, temp_storage_bytes,
        xp, d_out, num_segments, offsetsp, offsetsp + 1);

    split<<<std::max(1,num_segments/1024),1024>>>(d_out, y_keyp, yp, num_segments);

    runtime_executor().temp_allocator->free(d_temp_storage, temp_storage_bytes, allocation);
    runtime_executor().temp_allocator->free(d_out, sizeof(cub::KeyValuePair<int, Tx>) * num_segments, allocation_dout);
}
#endif // JIT_cuda
#endif // JIT

} // jittor
