// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <Python.h>
#include <algorithm>
#include <atomic>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <cuda_fp16.h>
#ifndef IS_ROCM
#include <cuda_bf16.h>
#endif
#include "utils/log.h"
#include "helper_cuda.h"
#include "fp16_emu.h"
#include "core/common.h"
#include "type/nano_string.h"
#include "runtime/backend.h"
#include "runtime/float32_precision.h"
#include "cudnn_conv_algo_key.h"

namespace jittor {

// Legacy RNN and backend convolution helpers read this after binding.
EXTERN_LIB thread_local cudnnHandle_t cudnn_handle;
cudnnHandle_t cudnn_bind_stream();
// @pyjt(cudnn_stream_bind_count)
uint64 cudnn_stream_bind_count(int device);

// Destroys cudnn_handle, reporting a failure instead of raising. Idempotent.
void cudnn_shutdown();
EXTERN_LIB int max_cache_size;
EXTERN_LIB std::atomic<float> max_workspace_ratio;
EXTERN_LIB int cudnn_benchmark;

// @pyjt(set_algorithm_cache_size)
void set_algorithm_cache_size(int size);

// @pyjt(set_max_workspace_ratio)
void set_max_workspace_ratio(float64 ratio);

// @pyjt(set_benchmark)
void set_benchmark(int enabled);

// @pyjt(get_benchmark)
int get_benchmark();

// Whether inference CUDA-graph capture allows deterministic plan benchmarking.
bool cudnn_capture_benchmark_enabled();

// Maximum workspace in bytes allowed for the current device given max_workspace_ratio.
int64 cudnn_workspace_limit(float ratio);

// Speculative scratch counts towards peak memory even when the plan loses.
inline int64 cudnn_search_budget(int nd, int64 operand_bytes) {
    return nd == 3
        ? std::min<int64>(256 << 20, std::max<int64>(16 << 20, operand_bytes + (operand_bytes >> 2)))
        : std::min<int64>(1024 << 20, std::max<int64>(16 << 20, 8 * operand_bytes));
}

inline bool cudnn_can_time(cudaStream_t stream) {
    cudaStreamCaptureStatus capture;
    return cudaStreamIsCapturing(stream, &capture) == cudaSuccess
        && capture == cudaStreamCaptureStatusNone;
}

// Preserve cuDNN's preference order within the limit. Some configurations
// have no workspace-free algorithm, so keep the smallest legal fallback.
template<class Perf>
inline int cudnn_select_algo(const Perf* results, int count, bool deterministic, size_t limit) {
    int smallest = -1;
    for (int i = 0; i < count; ++i) {
        if (results[i].status != CUDNN_STATUS_SUCCESS) continue;
#ifndef IS_ROCM
        if (deterministic && results[i].determinism != CUDNN_DETERMINISTIC) continue;
#endif
        if (results[i].memory <= limit) return i;
        if (smallest < 0 || results[i].memory < results[smallest].memory) smallest = i;
    }
    return smallest;
}

// Shared by 2-D/3-D kernels, but owned separately for each device.
ConvAlgoCache<cudnnConvolutionFwdAlgo_t>& cudnn_fwd_algo_cache();
ConvAlgoCache<cudnnConvolutionBwdDataAlgo_t>& cudnn_bwdx_algo_cache();
ConvAlgoCache<cudnnConvolutionBwdFilterAlgo_t>& cudnn_bwdw_algo_cache();
// @pyjt(cudnn_algorithm_cache_size)
int cudnn_algorithm_cache_size(int device=-1);
// @pyjt(cudnn_clear_algorithm_cache)
void cudnn_clear_algorithm_cache(int device=-1);
// @pyjt(cudnn_plan_cache_size)
int cudnn_plan_cache_size(int device=-1);
// @pyjt(cudnn_plan_destroy_count)
uint64 cudnn_plan_destroy_count(int device=-1);
// @pyjt(cudnn_clear_plan_cache)
void cudnn_clear_plan_cache(int device=-1);

// Direct eager CUDA ConvTranspose2d (bwd_data) for finished contiguous 4D
// tensors under no_grad / stop_grad when no bias and groups == 1.
// Returns None on decline so the caller falls back to the lazy path.
// @pyjt(cudnn_eager_conv_transpose2d)
PyObject* cudnn_eager_conv_transpose2d(PyObject* x, PyObject* weight, PyObject* bias, int stride_h, int stride_w, int pad_h, int pad_w, int out_pad_h, int out_pad_w, int dilation_h, int dilation_w, int groups);


template <typename T_ELEM> __inline__  cudnnDataType_t getDataType();
template <> __inline__ cudnnDataType_t getDataType<half1>() { return CUDNN_DATA_HALF;   }
template <> __inline__ cudnnDataType_t getDataType<float>() { return CUDNN_DATA_FLOAT;  }
template <> __inline__ cudnnDataType_t getDataType<double>() { return CUDNN_DATA_DOUBLE; }
// cuDNN's host alpha/beta pointers use double for double tensors and float
// for every reduced/single-precision tensor. The pointer has no runtime tag.
template<class T> struct CudnnScaling { using type = float; };
template<> struct CudnnScaling<double> { using type = double; };
template<class T> using CudnnScalingType = typename CudnnScaling<T>::type;
#ifndef IS_ROCM
template <> __inline__ cudnnDataType_t getDataType<__nv_bfloat16>() { return CUDNN_DATA_BFLOAT16;  }
#endif

// The same mapping for code that only has the dtype at runtime (shape
// inference, the descriptor helpers). getDataType is a compile-time template
// keyed by the JIT's Tx/Ty/Tw, so it is unavailable outside a jit_run.
static inline cudnnDataType_t cudnn_dtype(NanoString dtype) {
    if (dtype == ns_float32) return CUDNN_DATA_FLOAT;
    if (dtype == ns_float16) return CUDNN_DATA_HALF;
    if (dtype == ns_float64) return CUDNN_DATA_DOUBLE;
    #ifndef IS_ROCM
    if (dtype == ns_bfloat16) return CUDNN_DATA_BFLOAT16;
    #endif
    USER_ERROR << "cudnn does not support dtype" << dtype;
    return CUDNN_DATA_FLOAT;
}


// ---- accumulate precision, in one place -----------------------------------
//
// Forward and backward disagreed on both halves of it. cudnn_conv and the
// three cudnn_conv3d ops accumulated float16 in float32 and asked for
// tensor-op math; cudnn_conv_backward_x and cudnn_conv_backward_w accumulated
// float16 *in float16* (the conv descriptor got getDataType<Ty>()) and left
// the math type at CUDNN_DEFAULT_MATH. So one float16 convolution had one
// accumulate precision going forward and another coming back, and neither was
// written down anywhere.

template<class Tensor>
static inline bool cudnn_conv_has_fp16_or_bf16(Tensor* x, Tensor* y, Tensor* w) {
    return x->dtype() == ns_float16
        || y->dtype() == ns_float16 || w->dtype() == ns_float16
        || x->dtype() == ns_bfloat16
        || y->dtype() == ns_bfloat16 || w->dtype() == ns_bfloat16;
}

/** Accumulate type for the convolution descriptor.

    Reduced-precision operands accumulate in float32 -- the same rule the
    cuBLAS ops now follow, and what torch does.
 */
static inline cudnnDataType_t cudnn_conv_compute_type(
        bool has_fp16_or_bf16, cudnnDataType_t operand_type) {
    return has_fp16_or_bf16 ? CUDNN_DATA_FLOAT : operand_type;
}

#ifndef IS_ROCM
template<class Tensor>
static inline bool cudnn_conv_all_fp32(Tensor* x, Tensor* y, Tensor* w) {
    return x->dtype() == ns_float32
        && y->dtype() == ns_float32 && w->dtype() == ns_float32;
}

/** Math mode for the convolution descriptor.

    float32 operands follow `float32_cudnn_precision` (see
    runtime/float32_precision.h): `highest` keeps true float32 FMA, `high` and
    `medium` allow the tensor-op path. Reduced-precision operands always take
    the tensor-op path -- for float16/bfloat16 data ALLOW_CONVERSION has
    nothing left to convert, so it costs no accuracy and is the only way the
    kernel reaches a tensor core.
 */
static inline cudnnMathType_t cudnn_conv_math_type(
        bool has_fp16_or_bf16, bool fp32_conv) {
    if (has_fp16_or_bf16)
        return CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
    if (!fp32_conv)
        return CUDNN_DEFAULT_MATH;
    if (float32_cudnn_tier() != F32_HIGHEST)
        return CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
#if CUDNN_VERSION >= 8000
    return CUDNN_FMA_MATH;
#else
    return CUDNN_DEFAULT_MATH;
#endif
}
#endif


// Names for the two conv-descriptor knobs, so a test (and a -v run) can read
// the precision choice back instead of decoding raw enum values -- the same
// service cublas_compute_type_name does on the matmul side.
static inline const char* cudnn_data_type_name(cudnnDataType_t t) {
    switch (t) {
        case CUDNN_DATA_FLOAT:  return "CUDNN_DATA_FLOAT";
        case CUDNN_DATA_DOUBLE: return "CUDNN_DATA_DOUBLE";
        case CUDNN_DATA_HALF:   return "CUDNN_DATA_HALF";
        #ifndef IS_ROCM
        case CUDNN_DATA_BFLOAT16: return "CUDNN_DATA_BFLOAT16";
        #endif
        default: return "CUDNN_DATA_OTHER";
    }
}

// Takes the int the ops keep (conv_math_key) so the call reads the same on
// ROCm, where there is no math type and the key stays 0.
static inline const char* cudnn_math_type_name(int key) {
#ifndef IS_ROCM
    switch ((cudnnMathType_t)key) {
        case CUDNN_DEFAULT_MATH:   return "CUDNN_DEFAULT_MATH";
        case CUDNN_TENSOR_OP_MATH: return "CUDNN_TENSOR_OP_MATH";
        case CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION:
            return "CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION";
        #if CUDNN_VERSION >= 8000
        case CUDNN_FMA_MATH: return "CUDNN_FMA_MATH";
        #endif
        default: return "CUDNN_MATH_OTHER";
    }
#else
    return "CUDNN_MATH_NA";
#endif
}

} // jittor
