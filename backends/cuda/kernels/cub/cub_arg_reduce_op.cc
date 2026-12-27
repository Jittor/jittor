// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers:
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>.
//
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>
#include "core/var.h"
#include "cub_arg_reduce_op.h"
#include "core/executor.h"
#include "runtime/device.h"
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
    const auto dt = x->dtype();
    const int is_fp16 = (dt == ns_float16) ? 1 : 0;
    const int is_bf16 = (dt == ns_bfloat16) ? 1 : 0;
    const int is_float = dt.is_float() ? 1 : 0;
    const int is_small_int = (
        dt == ns_int8 || dt == ns_uint8 || dt == ns_bool ||
        dt == ns_int16 || dt == ns_uint16) ? 1 : 0;
    const int warp_arg = (
        is_fp16 || is_bf16 || is_small_int ||
        dt == ns_float32 || dt == ns_float64 ||
        dt == ns_int32 || dt == ns_int64 ||
        dt == ns_uint32 || dt == ns_uint64) ? 1 : 0;
    jk << "«Tx:" << dt;
    jk << "«Toffsets:" << offsets->dtype();
    jk << "«IS_MIN=" << JK::hex(op == ns_minimum ? 1 : 0);
    jk << "«IS_FP16=" << JK::hex(is_fp16);
    jk << "«IS_BF16=" << JK::hex(is_bf16);
    jk << "«IS_FLOAT=" << JK::hex(is_float);
    jk << "«IS_SMALL_INT=" << JK::hex(is_small_int);
    jk << "«WARP_ARG=" << JK::hex(warp_arg);
    jk << "«FUNC:";
    if (op==ns_minimum)
        jk << "ArgMin";
    else
        jk << "ArgMax";
}

#else // JIT
#ifdef JIT_cuda

#if WARP_ARG
#if IS_FP16 || IS_BF16
using AccT = float;
#elif IS_SMALL_INT
using AccT = int;
#else
using AccT = Tx;
#endif

__device__ __forceinline__ AccT tx_to_acc(Tx v) {
#if IS_FP16
    return __half2float(v);
#elif IS_BF16
    return __bfloat162float(v);
#else
    return static_cast<AccT>(v);
#endif
}

__device__ __forceinline__ Tx acc_to_tx(AccT v) {
#if IS_FP16
    return __float2half_rn(v);
#elif IS_BF16
    return __float2bfloat16(v);
#else
    return static_cast<Tx>(v);
#endif
}

// Strict total order on (value, index): NaN propagates (earliest NaN wins),
// and finite/infinite ties break in favor of the smaller index. This matches
// NumPy/PyTorch argmax/argmin and makes lane, warp, and block reductions
// associative and commutative.
__device__ __forceinline__ bool arg_is_better(AccT cand_v, int cand_i, AccT best_v, int best_i) {
#if IS_FLOAT
    const bool cand_nan = !(cand_v == cand_v);
    const bool best_nan = !(best_v == best_v);
    if (cand_nan || best_nan) {
        if (cand_nan && best_nan) return cand_i < best_i;
        return cand_nan;
    }
#endif
#if IS_MIN
    return (cand_v < best_v) || (cand_v == best_v && cand_i < best_i);
#else
    return (cand_v > best_v) || (cand_v == best_v && cand_i < best_i);
#endif
}

// Fast comparator when `has_val == true` AND `cand_i > best_i` is guaranteed
// (strictly increasing scan order within a single thread).
// Because cand_i > best_i:
//   - Ties (cand_v == best_v, including -0.0 == +0.0) never replace best_i.
//   - Once best_v is NaN (best_v != best_v), no later element can beat it.
//   - For floats, !(cand_v <= best_v) is a single unordered compare (FSETP.GTU)
//     that is false for all non-NaN cand_v <= best_v and true for cand_v > best_v
//     or NaN cand_v.
__device__ __forceinline__ bool arg_is_better_inc(AccT cand_v, AccT best_v) {
#if IS_FLOAT
#if IS_MIN
    return !(cand_v >= best_v) && (best_v == best_v);
#else
    return !(cand_v <= best_v) && (best_v == best_v);
#endif
#else
#if IS_MIN
    return cand_v < best_v;
#else
    return cand_v > best_v;
#endif
#endif
}

__device__ __forceinline__ void warp_reduce_arg(AccT& best_v, int& best_i, bool& has_val, int start_d = 16) {
    #pragma unroll
    for (int d = start_d; d > 0; d >>= 1) {
        AccT ov = __shfl_down_sync(0xffffffffu, best_v, d);
        int oi = __shfl_down_sync(0xffffffffu, best_i, d);
        int ohas = __shfl_down_sync(0xffffffffu, has_val ? 1 : 0, d);
        if (ohas && (!has_val || arg_is_better(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
            has_val = true;
        }
    }
}

__device__ __forceinline__ void scan_uint4_init(
    uint4 raw, int base_i, AccT& best_v, int& best_i, bool& has_val
) {
#if IS_BF16
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = words[k];
        const float f0 = __uint_as_float(w << 16);
        const float f1 = __uint_as_float(w & 0xffff0000u);
        if (k == 0) {
            if (!has_val || arg_is_better_inc(f0, best_v)) {
                best_v = f0; best_i = base_i; has_val = true;
            }
        } else if (arg_is_better_inc(f0, best_v)) {
            best_v = f0; best_i = base_i + (k << 1);
        }
        if (arg_is_better_inc(f1, best_v)) {
            best_v = f1; best_i = base_i + (k << 1) + 1;
        }
    }
#elif IS_FP16
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        __half2 h2;
        std::memcpy(&h2, &words[k], sizeof(h2));
        const float2 f2 = __half22float2(h2);
        if (k == 0) {
            if (!has_val || arg_is_better_inc(f2.x, best_v)) {
                best_v = f2.x; best_i = base_i; has_val = true;
            }
        } else if (arg_is_better_inc(f2.x, best_v)) {
            best_v = f2.x; best_i = base_i + (k << 1);
        }
        if (arg_is_better_inc(f2.y, best_v)) {
            best_v = f2.y; best_i = base_i + (k << 1) + 1;
        }
    }
#else
    constexpr int V = static_cast<int>(16 / sizeof(Tx));
    Tx vals[V];
    std::memcpy(vals, &raw, 16);
    {
        const AccT v0 = tx_to_acc(vals[0]);
        if (!has_val || arg_is_better_inc(v0, best_v)) {
            best_v = v0; best_i = base_i; has_val = true;
        }
    }
    #pragma unroll
    for (int k = 1; k < V; ++k) {
        const AccT vk = tx_to_acc(vals[k]);
        if (arg_is_better_inc(vk, best_v)) {
            best_v = vk; best_i = base_i + k;
        }
    }
#endif
}

__device__ __forceinline__ void scan_uint4_fast(
    uint4 raw, int base_i, AccT& best_v, int& best_i
) {
#if IS_BF16
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = words[k];
        const float f0 = __uint_as_float(w << 16);
        const float f1 = __uint_as_float(w & 0xffff0000u);
        if (arg_is_better_inc(f0, best_v)) { best_v = f0; best_i = base_i + (k << 1); }
        if (arg_is_better_inc(f1, best_v)) { best_v = f1; best_i = base_i + (k << 1) + 1; }
    }
#elif IS_FP16
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        __half2 h2;
        std::memcpy(&h2, &words[k], sizeof(h2));
        const float2 f2 = __half22float2(h2);
        if (arg_is_better_inc(f2.x, best_v)) { best_v = f2.x; best_i = base_i + (k << 1); }
        if (arg_is_better_inc(f2.y, best_v)) { best_v = f2.y; best_i = base_i + (k << 1) + 1; }
    }
#else
    constexpr int V = static_cast<int>(16 / sizeof(Tx));
    Tx vals[V];
    std::memcpy(vals, &raw, 16);
    #pragma unroll
    for (int k = 0; k < V; ++k) {
        const AccT vk = tx_to_acc(vals[k]);
        if (arg_is_better_inc(vk, best_v)) { best_v = vk; best_i = base_i + k; }
    }
#endif
}

// Unified 128-bit vectorized strided scan across [0, seg_len).
// Visits every assigned element in strictly increasing index order (prolog ->
// 16B-aligned uint4 body -> epilog), handling arbitrary pointer alignment and
// odd segment lengths cleanly.
__device__ __forceinline__ void scan_segment_vec(
    const Tx* __restrict__ row_ptr,
    int64 seg_len,
    int64 start_tid,
    int64 stride,
    AccT& best_v,
    int& best_i,
    bool& has_val
) {
    constexpr int64 V = static_cast<int64>(16 / sizeof(Tx));
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    const unsigned mis_bytes = static_cast<unsigned>(addr & 15u);
    const bool elem_aligned = (addr & (sizeof(Tx) - 1u)) == 0u;
    const int64 lead = (mis_bytes == 0u) ? 0 : static_cast<int64>((16u - mis_bytes) / sizeof(Tx));

    if (elem_aligned && seg_len >= lead + V) {
        const int64 n_vec = (seg_len - lead) / V;
        const int64 tail = lead + n_vec * V;

        // 1. Unaligned prolog [0, lead)
        for (int64 i = start_tid; i < lead; i += stride) {
            const AccT v = tx_to_acc(row_ptr[i]);
            if (!has_val || arg_is_better_inc(v, best_v)) {
                best_v = v; best_i = static_cast<int>(i); has_val = true;
            }
        }

        // 2. 16B-aligned vectorized body [lead, tail)
        const uint4* __restrict__ vec_ptr = reinterpret_cast<const uint4*>(row_ptr + lead);
        if (start_tid < n_vec) {
            scan_uint4_init(vec_ptr[start_tid], static_cast<int>(lead + start_tid * V),
                            best_v, best_i, has_val);
            for (int64 c = start_tid + stride; c < n_vec; c += stride) {
                scan_uint4_fast(vec_ptr[c], static_cast<int>(lead + c * V), best_v, best_i);
            }
        }

        // 3. Trailing epilog [tail, seg_len)
        for (int64 i = tail + start_tid; i < seg_len; i += stride) {
            const AccT v = tx_to_acc(row_ptr[i]);
            if (!has_val || arg_is_better_inc(v, best_v)) {
                best_v = v; best_i = static_cast<int>(i); has_val = true;
            }
        }
        return;
    }

    // Scalar fallback for tiny or non-element-aligned segments
    for (int64 i = start_tid; i < seg_len; i += stride) {
        const AccT v = tx_to_acc(row_ptr[i]);
        if (!has_val || arg_is_better_inc(v, best_v)) {
            best_v = v; best_i = static_cast<int>(i); has_val = true;
        }
    }
}

// Direct 1-pass warp-per-segment argmax/argmin for narrow rows.
static __global__ __launch_bounds__(256) void warp_seg_arg_reduce(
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
        const int64 seg_start = static_cast<int64>(offsets[seg]);
        const int64 seg_end = static_cast<int64>(offsets[seg + 1]);
        if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
            if (lane == 0) {
                yp[seg] = 0;
                y_keyp[seg] = Tx(0);
            }
            continue;
        }
        const int64 seg_len = seg_end - seg_start;
        bool has_val = false;
        AccT best_v = AccT(0);
        int best_i = 0;
        scan_segment_vec(xp + seg_start, seg_len, lane, 32, best_v, best_i, has_val);
        warp_reduce_arg(best_v, best_i, has_val);
        if (lane == 0 && has_val) {
            yp[seg] = best_i;
            y_keyp[seg] = acc_to_tx(best_v);
        }
    }
}

// Direct 1-pass vectorized block-per-segment argmax/argmin.
template <int TPB>
static __global__ __launch_bounds__(TPB) void block_seg_arg_reduce(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp,
    int64 num_segments,
    int64 x_num
) {
    constexpr int WARPS = TPB / 32;
    __shared__ AccT s_val[WARPS];
    __shared__ int s_idx[WARPS];
    __shared__ int s_has[WARPS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int64 seg = blockIdx.x; seg < num_segments; seg += gridDim.x) {
        const int64 seg_start = static_cast<int64>(offsets[seg]);
        const int64 seg_end = static_cast<int64>(offsets[seg + 1]);
        if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
            if (threadIdx.x == 0) {
                yp[seg] = 0;
                y_keyp[seg] = Tx(0);
            }
            continue;
        }
        const int64 seg_len = seg_end - seg_start;
        bool has_val = false;
        AccT best_v = AccT(0);
        int best_i = 0;
        scan_segment_vec(xp + seg_start, seg_len, threadIdx.x, TPB, best_v, best_i, has_val);
        warp_reduce_arg(best_v, best_i, has_val);
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_i;
            s_has[warp] = has_val ? 1 : 0;
        }
        __syncthreads();
        if (warp == 0) {
            has_val = (lane < WARPS) ? (s_has[lane] != 0) : false;
            best_v = (lane < WARPS) ? s_val[lane] : AccT(0);
            best_i = (lane < WARPS) ? s_idx[lane] : 0;
            warp_reduce_arg(best_v, best_i, has_val, WARPS / 2);
            if (lane == 0 && has_val) {
                yp[seg] = best_i;
                y_keyp[seg] = acc_to_tx(best_v);
            }
        }
        if (seg + gridDim.x < num_segments) {
            __syncthreads();
        }
    }
}

// Multi-block split-reduce Stage 1: grid=(splits, num_segments), block=TPB.
// Works uniformly for B=1 and B>1 wide rows so all SMs are saturated even for
// small batches (B=1,4,8,16,32,64) and handles arbitrary/empty offsets cleanly.
template <int TPB>
static __global__ __launch_bounds__(TPB) void multi_seg_arg_reduce_stage1(
    const Tx* __restrict__ xp,
    const Toffsets* __restrict__ offsets,
    AccT* __restrict__ part_val,
    int* __restrict__ part_idx,
    int64 x_num
) {
    const int64 seg = static_cast<int64>(blockIdx.y);
    const int64 split_id = static_cast<int64>(blockIdx.x);
    const int64 splits = static_cast<int64>(gridDim.x);
    const int64 out_pos = seg * splits + split_id;

    const int64 seg_start = static_cast<int64>(offsets[seg]);
    const int64 seg_end = static_cast<int64>(offsets[seg + 1]);
    if (seg_start < 0 || seg_end > x_num || seg_start >= seg_end) {
        if (threadIdx.x == 0) part_idx[out_pos] = -1;
        return;
    }
    const int64 seg_len = seg_end - seg_start;

    bool has_val = false;
    AccT best_v = AccT(0);
    int best_i = -1;
    const int64 start_tid = split_id * TPB + threadIdx.x;
    const int64 total_threads = splits * TPB;
    scan_segment_vec(xp + seg_start, seg_len, start_tid, total_threads, best_v, best_i, has_val);
    warp_reduce_arg(best_v, best_i, has_val);

    constexpr int WARPS = TPB / 32;
    __shared__ AccT s_val[WARPS];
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
        best_v = (lane < WARPS) ? s_val[lane] : AccT(0);
        has_val = (best_i >= 0);
        warp_reduce_arg(best_v, best_i, has_val, WARPS / 2);
        if (lane == 0) {
            part_val[out_pos] = best_v;
            part_idx[out_pos] = has_val ? best_i : -1;
        }
    }
}

// Stage 2 (fast warp-per-segment path when splits <= 32): zero shared memory,
// zero __syncthreads() barriers.
static __global__ __launch_bounds__(256) void multi_seg_arg_reduce_stage2_warp(
    const AccT* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int64 num_segments,
    int splits,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64 seg = static_cast<int64>(blockIdx.x) * 8 + warp_in_block;
    if (seg >= num_segments) return;

    const int64 base = seg * splits;
    int best_i = (lane < splits) ? part_idx[base + lane] : -1;
    AccT best_v = (best_i >= 0) ? part_val[base + lane] : AccT(0);
    bool has_val = (best_i >= 0);
    warp_reduce_arg(best_v, best_i, has_val);
    if (lane == 0) {
        yp[seg] = has_val ? best_i : 0;
        y_keyp[seg] = has_val ? acc_to_tx(best_v) : Tx(0);
    }
}

// Stage 2 (block-per-segment path when 32 < splits <= 128).
static __global__ __launch_bounds__(128) void multi_seg_arg_reduce_stage2_block(
    const AccT* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int splits,
    int* __restrict__ yp,
    Tx* __restrict__ y_keyp
) {
    const int64 seg = static_cast<int64>(blockIdx.x);
    const int64 base = seg * splits;
    bool has_val = false;
    AccT best_v = AccT(0);
    int best_i = -1;
    for (int i = threadIdx.x; i < splits; i += 128) {
        const int idx = part_idx[base + i];
        if (idx >= 0) {
            const AccT v = part_val[base + i];
            if (!has_val || arg_is_better(v, idx, best_v, best_i)) {
                best_v = v;
                best_i = idx;
                has_val = true;
            }
        }
    }
    warp_reduce_arg(best_v, best_i, has_val);
    __shared__ AccT s_val[4];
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
        best_v = (lane < 4) ? s_val[lane] : AccT(0);
        has_val = (best_i >= 0);
        warp_reduce_arg(best_v, best_i, has_val, 2);
        if (lane == 0) {
            yp[seg] = has_val ? best_i : 0;
            y_keyp[seg] = has_val ? acc_to_tx(best_v) : Tx(0);
        }
    }
}

#else // !WARP_ARG

static __global__ void split(cub::KeyValuePair<int, Tx>* a, Tx* key, int* val, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int tnum = blockDim.x * gridDim.x;
    for (int i=tid; i<n; i+=tnum) {
        val[i] = a[i].key;
        key[i] = a[i].value;
    }
}

__device__ __forceinline__ bool arg_is_better_generic(Tx cand_v, int cand_i, Tx best_v, int best_i) {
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
            if (!has_val || arg_is_better_generic(v, (int)i, best_v, best_i)) {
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
                if (!s_has[tid] || arg_is_better_generic(s_val[tid + stride], s_idx[tid + stride], s_val[tid], s_idx[tid])) {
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
        if (seg + gridDim.x < num_segments) {
            __syncthreads();
        }
    }
}
#endif // WARP_ARG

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
    const auto stream = reinterpret_cast<cudaStream_t>(
        backend_stream({BackendId::Cuda, current_device()}, BackendStreamKind::Compute).handle);
    if (x_num <= 0) {
        CHECK(cudaMemsetAsync(yp, 0, y->size, stream) == cudaSuccess);
        CHECK(cudaMemsetAsync(y_keyp, 0, y_key->size, stream) == cudaSuccess);
        return;
    }

    const int64 last_dim = x->shape.size() ? x->shape[x->shape.size() - 1] : (x_num == 1 ? 1 : 0);
#if WARP_ARG
    if (last_dim > 0) {
        const int64 row_bytes = last_dim * static_cast<int64>(sizeof(Tx));
        // 1. Multi-block split-reduce for wide rows with small/medium batch
        //    so all SMs are saturated (e.g. [B, 151936] for B=1..64).
        if (num_segments_64 <= 64 && row_bytes >= 32768) {
            constexpr int64 kTargetBlocks = 128;
            int64 want = (kTargetBlocks + num_segments_64 - 1) / num_segments_64;
            const int64 max_by_work = row_bytes / 4096;
            const int64 max_by_parts = 512 / num_segments_64;
            int64 cap = std::min<int64>(128, std::min<int64>(max_by_work, max_by_parts));
            if (want > cap) want = cap;
            if (want >= 2) {
                const int splits = static_cast<int>(want);
                const size_t total_parts = static_cast<size_t>(num_segments) * static_cast<size_t>(splits);
                const size_t val_bytes = (total_parts * sizeof(AccT) + 15u) & ~size_t(15u);
                const size_t total_bytes = val_bytes + total_parts * sizeof(int);
                size_t part_alloc = 0;
                char* part_buf = static_cast<char*>(
                    runtime_executor().temp_allocator->alloc(total_bytes, part_alloc));
                AccT* part_val = reinterpret_cast<AccT*>(part_buf);
                int* part_idx = reinterpret_cast<int*>(part_buf + val_bytes);
                multi_seg_arg_reduce_stage1<256><<<dim3(splits, num_segments), 256, 0, stream>>>(
                    xp, offsetsp, part_val, part_idx, x_num);
                if (splits <= 32) {
                    const int s2_blocks = static_cast<int>((num_segments_64 + 7) / 8);
                    multi_seg_arg_reduce_stage2_warp<<<s2_blocks, 256, 0, stream>>>(
                        part_val, part_idx, num_segments_64, splits, yp, y_keyp);
                } else {
                    multi_seg_arg_reduce_stage2_block<<<num_segments, 128, 0, stream>>>(
                        part_val, part_idx, splits, yp, y_keyp);
                }
                const cudaError_t err = cudaGetLastError();
                runtime_executor().temp_allocator->free(part_buf, total_bytes, part_alloc);
                CHECK(err == cudaSuccess) << "CUDA arg_reduce launch failed: " << cudaGetErrorString(err);
                return;
            }
        }
        // 2. Single-pass warp-per-segment for narrow multi-segment rows.
        if (num_segments_64 >= 2 && last_dim <= 2048 && row_bytes <= 8192) {
            const int blocks = static_cast<int>(std::min<int64>((num_segments_64 + 7) / 8, 65535));
            warp_seg_arg_reduce<<<blocks, 256, 0, stream>>>(
                xp, offsetsp, yp, y_keyp, num_segments_64, x_num);
            return;
        }
        // 3. Single-pass vectorized block-per-segment.
        const int blocks = static_cast<int>(std::min<int64>(num_segments_64, 65535));
        block_seg_arg_reduce<256><<<blocks, 256, 0, stream>>>(
            xp, offsetsp, yp, y_keyp, num_segments_64, x_num);
        return;
    }
#else
    if (last_dim > 0) {
        const int blocks = static_cast<int>(std::min<int64>(num_segments_64, 65535));
        block_seg_arg_reduce_shared<256><<<blocks, 256, 0, stream>>>(
            xp, offsetsp, yp, y_keyp, num_segments_64, x_num);
        return;
    }

    size_t allocation_dout;
    cub::KeyValuePair<int, Tx> *d_out = (cub::KeyValuePair<int, Tx> *)runtime_executor().temp_allocator->alloc(sizeof(cub::KeyValuePair<int, Tx>) * num_segments, allocation_dout);

    // Determine temporary device storage requirements
    void     *d_temp_storage = NULL;
    size_t   temp_storage_bytes = 0;
    cub::DeviceSegmentedReduce::@FUNC@@(d_temp_storage, temp_storage_bytes,
        xp, d_out, num_segments, offsetsp, offsetsp + 1, stream);
    // Allocate temporary storage
    size_t allocation;
    d_temp_storage = runtime_executor().temp_allocator->alloc(temp_storage_bytes, allocation);
    // Run reduction operation
    cub::DeviceSegmentedReduce::@FUNC@@(d_temp_storage, temp_storage_bytes,
        xp, d_out, num_segments, offsetsp, offsetsp + 1, stream);

    split<<<std::max(1,num_segments/1024),1024,0,stream>>>(d_out, y_keyp, yp, num_segments);

    runtime_executor().temp_allocator->free(d_temp_storage, temp_storage_bytes, allocation);
    runtime_executor().temp_allocator->free(d_out, sizeof(cub::KeyValuePair<int, Tx>) * num_segments, allocation_dout);
#endif
}
#endif // JIT_cuda
#endif // JIT

} // jittor
