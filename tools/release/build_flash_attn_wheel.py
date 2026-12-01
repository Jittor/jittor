#!/usr/bin/env python3
# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Build a precompiled, pure C-ABI ``jittor-flash-attn-cu<MAJOR>`` wheel.

Compiles upstream FlashAttention 2 (``Dao-AILab/flash-attention``) CUDA/CUTLASS
kernels into a standalone multi-architecture fatbin shared library
(``libjittor_flash_attn2.so``) with **zero** PyTorch, libtorch, ``Python.h``,
or ``jittor_core`` ABI dependencies, and packages it together with the pure
Python ``flash_attn_jittor`` runtime bridge into a single
``py3-none-manylinux_2_17_<arch>.whl``.

Because ``compat/shim/backends/flash_attention`` automatically discovers an
installed ``flash_attn_jittor`` package, installing the resulting wheel enables
zero-compilation FlashAttention 2 for both ``import flash_attn`` and native
``jt.nn.scaled_dot_product_attention`` across all Python 3.9+ and Jittor 2.x
versions.

Example::

    python tools/release/build_flash_attn_wheel.py \\
        --fa-root /path/to/flash-attention \\
        --output-dir dist/flash-attn-wheels \\
        --nvcc-path /path/to/nvcc \\
        --cuda-include /path/to/cuda_runtime/include \\
        --archs 80,86,89,90 \\
        --jobs 64
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile


ALL_HEAD_DIMS = (32, 64, 96, 128, 192, 256)
ALL_DTYPES = ("fp16", "bf16")


# ---------------------------------------------------------------------------
# Minimal pure-CUDA ATen / c10 shim headers (zero PyTorch / libtorch needed)
# ---------------------------------------------------------------------------

SHIM_CUDA_GENERATOR_H = r"""#pragma once
#include <cstdint>

namespace at {
struct PhiloxCudaState {
    PhiloxCudaState() = default;
    PhiloxCudaState(uint64_t seed, uint64_t offset)
        : captured_(false) {
        seed_.val = seed;
        offset_.val = offset;
    }
    union Payload {
        uint64_t val;
        int64_t* ptr;
    };
    Payload seed_{0};
    Payload offset_{0};
    uint32_t offset_intragraph_ = 0;
    bool captured_ = false;
};
}  // namespace at
"""

SHIM_UNPACK_RAW_CUH = r"""#pragma once
#include <cstdint>
#include <tuple>
#include <ATen/cuda/CUDAGeneratorImpl.h>

namespace at {
namespace cuda {
namespace philox {

__host__ __device__ __forceinline__ std::tuple<uint64_t, uint64_t> unpack(
    at::PhiloxCudaState arg) {
    if (arg.captured_) {
        return std::make_tuple(
            static_cast<uint64_t>(*arg.seed_.ptr),
            static_cast<uint64_t>(*arg.offset_.ptr + arg.offset_intragraph_));
    }
    return std::make_tuple(arg.seed_.val, arg.offset_.val);
}

}  // namespace philox
}  // namespace cuda
}  // namespace at
"""

SHIM_CUDA_EXCEPTION_H = r"""#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

#define C10_CUDA_CHECK(EXPR)                                                   \
    do {                                                                       \
        const cudaError_t __err = (EXPR);                                      \
        if (__err != cudaSuccess) {                                            \
            throw std::runtime_error(                                          \
                std::string("CUDA error: ") + cudaGetErrorString(__err));      \
        }                                                                      \
    } while (0)

#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
"""


# ---------------------------------------------------------------------------
# Pure C-ABI entry points wrapping upstream FLASH_NAMESPACE kernels
# ---------------------------------------------------------------------------

def _make_stubs_source(compiled_dims: tuple[int, ...]) -> str | None:
    compiled_set = set(compiled_dims)
    stub_lines: list[str] = []
    for _dtype, ctype in (("fp16", "cutlass::half_t"), ("bf16", "cutlass::bfloat16_t")):
        for dim in ALL_HEAD_DIMS:
            if dim in compiled_set:
                continue
            for causal in ("false", "true"):
                stub_lines.append(
                    f"template void run_mha_fwd_<{ctype}, {dim}, {causal}>(Flash_fwd_params&, cudaStream_t);"
                )
                stub_lines.append(
                    f"template void run_mha_fwd_splitkv_dispatch<{ctype}, {dim}, {causal}>(Flash_fwd_params&, cudaStream_t);"
                )
                stub_lines.append(
                    f"template void run_mha_bwd_<{ctype}, {dim}, {causal}>(Flash_bwd_params&, cudaStream_t);"
                )
    if not stub_lines:
        return None
    return (
        "#include <stdexcept>\n"
        "#include <cuda_runtime.h>\n"
        "#include <cutlass/numeric_types.h>\n"
        '#include "namespace_config.h"\n'
        '#include "flash.h"\n'
        "namespace FLASH_NAMESPACE {\n"
        "template<typename T, int Headdim, bool Is_causal>\n"
        "void run_mha_fwd_(Flash_fwd_params&, cudaStream_t) {\n"
        '    throw std::runtime_error("jittor-flash-attn wheel was built without this head_dim");\n'
        "}\n"
        "template<typename T, int Headdim, bool Is_causal>\n"
        "void run_mha_fwd_splitkv_dispatch(Flash_fwd_params&, cudaStream_t) {\n"
        '    throw std::runtime_error("jittor-flash-attn wheel was built without this head_dim");\n'
        "}\n"
        "template<typename T, int Headdim, bool Is_causal>\n"
        "void run_mha_bwd_(Flash_bwd_params&, cudaStream_t) {\n"
        '    throw std::runtime_error("jittor-flash-attn wheel was built without this head_dim");\n'
        "}\n"
        + "\n".join(stub_lines)
        + "\n}  // namespace FLASH_NAMESPACE\n"
    )


def _make_c_api_source(
    fa_version: str,
    cuda_major: int,
    compiled_dims: tuple[int, ...],
) -> str:
    dims_csv = ",".join(str(d) for d in compiled_dims)
    return f"""#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>

#include "namespace_config.h"
#include "hardware_info.h"
#include "flash.h"
#include "static_switch.h"

namespace {{

thread_local std::string g_last_error;

static void set_last_error(const char* msg) {{
    g_last_error = msg ? msg : "";
}}

static inline int round_multiple(int x, int m) {{
    return (x + m - 1) / m * m;
}}

static void fill_common_fwd_params(
    FLASH_NAMESPACE::Flash_fwd_params& params,
    void* q_ptr,
    void* k_ptr,
    void* v_ptr,
    void* out_ptr,
    void* softmax_lse_ptr,
    void* p_ptr,
    void* alibi_slopes_ptr,
    uint64_t* rng_state_ptr,
    int* cu_seqlens_q,
    int* cu_seqlens_k,
    int b,
    int seqlen_q,
    int seqlen_k,
    int total_q,
    int h,
    int h_k,
    int d,
    float p_dropout,
    float softmax_scale,
    int is_causal,
    int window_left,
    int window_right,
    float softcap,
    int is_bf16,
    int alibi_batch_stride,
    uint64_t philox_seed,
    uint64_t philox_offset,
    bool unpadded_lse) {{

    params = {{}};
    params.is_bf16 = (is_bf16 != 0);

    params.q_ptr = q_ptr;
    params.k_ptr = k_ptr;
    params.v_ptr = v_ptr;
    params.o_ptr = out_ptr;
    params.p_ptr = p_ptr;
    params.softmax_lse_ptr = softmax_lse_ptr;

    const int64_t q_head_stride = d;
    const int64_t k_head_stride = d;
    const int64_t v_head_stride = d;
    const int64_t o_head_stride = d;
    const int64_t q_row_stride = static_cast<int64_t>(h) * d;
    const int64_t k_row_stride = static_cast<int64_t>(h_k) * d;
    const int64_t v_row_stride = static_cast<int64_t>(h_k) * d;
    const int64_t o_row_stride = static_cast<int64_t>(h) * d;

    params.q_head_stride = q_head_stride;
    params.k_head_stride = k_head_stride;
    params.v_head_stride = v_head_stride;
    params.o_head_stride = o_head_stride;
    params.q_row_stride = q_row_stride;
    params.k_row_stride = k_row_stride;
    params.v_row_stride = v_row_stride;
    params.o_row_stride = o_row_stride;

    if (cu_seqlens_q == nullptr) {{
        params.q_batch_stride = static_cast<int64_t>(seqlen_q) * q_row_stride;
        params.k_batch_stride = static_cast<int64_t>(seqlen_k) * k_row_stride;
        params.v_batch_stride = static_cast<int64_t>(seqlen_k) * v_row_stride;
        params.o_batch_stride = static_cast<int64_t>(seqlen_q) * o_row_stride;
    }}

    params.cu_seqlens_q = cu_seqlens_q;
    params.cu_seqlens_k = cu_seqlens_k;
    params.seqused_k = nullptr;
    params.leftpad_k = nullptr;

    params.b = b;
    params.h = h;
    params.h_k = h_k;
    params.h_h_k_ratio = h / h_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = round_multiple(seqlen_q, 128);
    params.seqlen_k_rounded = round_multiple(seqlen_k, 128);
    params.d = d;
    params.d_rounded = round_multiple(d, d <= 128 ? 32 : 64);
    params.total_q = total_q;

    if (softcap > 0.0f) {{
        params.softcap = softmax_scale / softcap;
        params.scale_softmax = softcap;
        params.scale_softmax_log2 = softcap * static_cast<float>(M_LOG2E);
    }} else {{
        params.softcap = 0.0f;
        params.scale_softmax = softmax_scale;
        params.scale_softmax_log2 = softmax_scale * static_cast<float>(M_LOG2E);
    }}

    params.p_dropout = 1.0f - p_dropout;
    params.p_dropout_in_uint8_t = static_cast<uint8_t>(std::floor(params.p_dropout * 255.0));
    params.rp_dropout = 1.0f / params.p_dropout;
    params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;

    if (window_left >= seqlen_k) {{ window_left = -1; }}
    if (window_right >= seqlen_k) {{ window_right = -1; }}
    if (is_causal != 0) {{ window_right = 0; }}
    params.is_causal = (window_left < 0 && window_right == 0);
    if (window_left < 0 && window_right >= 0) {{ window_left = seqlen_k; }}
    if (window_left >= 0 && window_right < 0) {{ window_right = seqlen_k; }}
    params.window_size_left = window_left;
    params.window_size_right = window_right;

    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = unpadded_lse;
    params.seqlenq_ngroups_swapped = false;
    params.num_splits = 1;

    params.rng_state = rng_state_ptr;
    params.philox_args = at::PhiloxCudaState(philox_seed, philox_offset);

    params.alibi_slopes_ptr = alibi_slopes_ptr;
    params.alibi_slopes_batch_stride = alibi_batch_stride;
}}

static void dispatch_fwd(FLASH_NAMESPACE::Flash_fwd_params& params, cudaStream_t stream) {{
    FP16_SWITCH(!params.is_bf16, [&] {{
        HEADDIM_SWITCH(params.d, [&] {{
            BOOL_SWITCH(params.is_causal, Is_causal, [&] {{
                FLASH_NAMESPACE::run_mha_fwd_<elem_type, kHeadDim, Is_causal>(params, stream);
            }});
        }});
    }});
}}

static void dispatch_bwd(FLASH_NAMESPACE::Flash_bwd_params& params, cudaStream_t stream) {{
    FP16_SWITCH(!params.is_bf16, [&] {{
        HEADDIM_SWITCH(params.d, [&] {{
            BOOL_SWITCH(params.is_causal, Is_causal, [&] {{
                FLASH_NAMESPACE::run_mha_bwd_<elem_type, kHeadDim, Is_causal>(params, stream);
            }});
        }});
    }});
}}

}}  // namespace

extern "C" {{

const char* jfa2_version(void) {{
    return "{fa_version}";
}}

const char* jfa2_head_dims(void) {{
    return "{dims_csv}";
}}

int jfa2_cuda_major(void) {{
    return {cuda_major};
}}

const char* jfa2_last_error(void) {{
    return g_last_error.c_str();
}}

int jfa2_get_num_sm(void) {{
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 108;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 108;
    return sms > 0 ? sms : 108;
}}

int jfa2_dense_fwd(
    void* q_ptr,
    void* k_ptr,
    void* v_ptr,
    void* out_ptr,
    void* softmax_lse_ptr,
    void* p_ptr,
    void* alibi_slopes_ptr,
    uint64_t* rng_state_ptr,
    int b,
    int seqlen_q,
    int seqlen_k,
    int h,
    int h_k,
    int d,
    float p_dropout,
    float softmax_scale,
    int is_causal,
    int window_left,
    int window_right,
    float softcap,
    int is_bf16,
    int alibi_batch_stride,
    uint64_t philox_seed,
    uint64_t philox_offset,
    cudaStream_t stream) {{
    try {{
        set_last_error("");
        if (seqlen_k <= 0) {{
            const size_t out_bytes = static_cast<size_t>(b) * seqlen_q * h * d * 2;
            cudaMemsetAsync(out_ptr, 0, out_bytes, stream);
            return 0;
        }}
        FLASH_NAMESPACE::Flash_fwd_params params;
        fill_common_fwd_params(
            params, q_ptr, k_ptr, v_ptr, out_ptr, softmax_lse_ptr, p_ptr,
            alibi_slopes_ptr, rng_state_ptr, nullptr, nullptr,
            b, seqlen_q, seqlen_k, 0, h, h_k, d,
            p_dropout, softmax_scale, is_causal, window_left, window_right,
            softcap, is_bf16, alibi_batch_stride, philox_seed, philox_offset,
            /*unpadded_lse=*/false);
        dispatch_fwd(params, stream);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {{
            set_last_error(cudaGetErrorString(err));
            return static_cast<int>(err);
        }}
        return 0;
    }} catch (const std::exception& e) {{
        set_last_error(e.what());
        return -1;
    }}
}}

int jfa2_dense_bwd(
    void* dout_ptr,
    void* q_ptr,
    void* k_ptr,
    void* v_ptr,
    void* out_ptr,
    void* softmax_lse_ptr,
    void* dq_ptr,
    void* dk_exp_ptr,
    void* dv_exp_ptr,
    void* dq_accum_ptr,
    void* dsoftmax_sum_ptr,
    void* alibi_slopes_ptr,
    uint64_t* rng_state_ptr,
    int b,
    int seqlen_q,
    int seqlen_k,
    int h,
    int h_k,
    int d,
    float p_dropout,
    float softmax_scale,
    int is_causal,
    int window_left,
    int window_right,
    float softcap,
    int deterministic,
    int is_bf16,
    int alibi_batch_stride,
    int64_t dq_accum_split_stride,
    int64_t dq_accum_elems,
    cudaStream_t stream) {{
    try {{
        set_last_error("");
        if (seqlen_q <= 0) {{
            const size_t kv_bytes = static_cast<size_t>(b) * seqlen_k * h * d * 2;
            cudaMemsetAsync(dk_exp_ptr, 0, kv_bytes, stream);
            cudaMemsetAsync(dv_exp_ptr, 0, kv_bytes, stream);
            return 0;
        }}
        if (deterministic != 0 && dq_accum_elems > 0) {{
            cudaMemsetAsync(dq_accum_ptr, 0, static_cast<size_t>(dq_accum_elems) * sizeof(float), stream);
        }}
        FLASH_NAMESPACE::Flash_bwd_params params;
        fill_common_fwd_params(
            params, q_ptr, k_ptr, v_ptr, out_ptr, softmax_lse_ptr, nullptr,
            alibi_slopes_ptr, rng_state_ptr, nullptr, nullptr,
            b, seqlen_q, seqlen_k, 0, h, h_k, d,
            p_dropout, softmax_scale, is_causal, window_left, window_right,
            softcap, is_bf16, alibi_batch_stride, 0ULL, 0ULL,
            /*unpadded_lse=*/false);

        const int64_t head_stride = d;
        const int64_t row_stride = static_cast<int64_t>(h) * d;
        params.do_ptr = dout_ptr;
        params.dq_ptr = dq_ptr;
        params.dk_ptr = dk_exp_ptr;
        params.dv_ptr = dv_exp_ptr;

        params.do_head_stride = head_stride;
        params.dq_head_stride = head_stride;
        params.dk_head_stride = head_stride;
        params.dv_head_stride = head_stride;

        params.do_row_stride = row_stride;
        params.dq_row_stride = row_stride;
        params.dk_row_stride = row_stride;
        params.dv_row_stride = row_stride;

        params.do_batch_stride = static_cast<int64_t>(seqlen_q) * row_stride;
        params.dq_batch_stride = static_cast<int64_t>(seqlen_q) * row_stride;
        params.dk_batch_stride = static_cast<int64_t>(seqlen_k) * row_stride;
        params.dv_batch_stride = static_cast<int64_t>(seqlen_k) * row_stride;

        params.dq_accum_ptr = dq_accum_ptr;
        params.dk_accum_ptr = nullptr;
        params.dv_accum_ptr = nullptr;
        params.dsoftmax_sum = dsoftmax_sum_ptr;
        params.deterministic = (deterministic != 0);
        params.dq_accum_split_stride = (deterministic != 0) ? dq_accum_split_stride : 0;

        dispatch_bwd(params, stream);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {{
            set_last_error(cudaGetErrorString(err));
            return static_cast<int>(err);
        }}
        return 0;
    }} catch (const std::exception& e) {{
        set_last_error(e.what());
        return -1;
    }}
}}

int jfa2_varlen_fwd(
    void* q_ptr,
    void* k_ptr,
    void* v_ptr,
    void* out_ptr,
    void* softmax_lse_ptr,
    void* p_ptr,
    int* cu_seqlens_q,
    int* cu_seqlens_k,
    void* alibi_slopes_ptr,
    uint64_t* rng_state_ptr,
    int b,
    int total_q,
    int max_seqlen_q,
    int max_seqlen_k,
    int h,
    int h_k,
    int d,
    float p_dropout,
    float softmax_scale,
    int is_causal,
    int window_left,
    int window_right,
    float softcap,
    int is_bf16,
    int alibi_batch_stride,
    uint64_t philox_seed,
    uint64_t philox_offset,
    cudaStream_t stream) {{
    try {{
        set_last_error("");
        if (max_seqlen_k <= 0) {{
            const size_t out_bytes = static_cast<size_t>(total_q) * h * d * 2;
            cudaMemsetAsync(out_ptr, 0, out_bytes, stream);
            return 0;
        }}
        FLASH_NAMESPACE::Flash_fwd_params params;
        fill_common_fwd_params(
            params, q_ptr, k_ptr, v_ptr, out_ptr, softmax_lse_ptr, p_ptr,
            alibi_slopes_ptr, rng_state_ptr, cu_seqlens_q, cu_seqlens_k,
            b, max_seqlen_q, max_seqlen_k, total_q, h, h_k, d,
            p_dropout, softmax_scale, is_causal, window_left, window_right,
            softcap, is_bf16, alibi_batch_stride, philox_seed, philox_offset,
            /*unpadded_lse=*/true);
        dispatch_fwd(params, stream);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {{
            set_last_error(cudaGetErrorString(err));
            return static_cast<int>(err);
        }}
        return 0;
    }} catch (const std::exception& e) {{
        set_last_error(e.what());
        return -1;
    }}
}}

int jfa2_varlen_bwd(
    void* dout_ptr,
    void* q_ptr,
    void* k_ptr,
    void* v_ptr,
    void* out_ptr,
    void* softmax_lse_ptr,
    void* dq_ptr,
    void* dk_exp_ptr,
    void* dv_exp_ptr,
    void* dq_accum_ptr,
    void* dsoftmax_sum_ptr,
    int* cu_seqlens_q,
    int* cu_seqlens_k,
    void* alibi_slopes_ptr,
    uint64_t* rng_state_ptr,
    int b,
    int total_q,
    int total_k,
    int max_seqlen_q,
    int max_seqlen_k,
    int h,
    int h_k,
    int d,
    float p_dropout,
    float softmax_scale,
    int is_causal,
    int window_left,
    int window_right,
    float softcap,
    int deterministic,
    int is_bf16,
    int alibi_batch_stride,
    int64_t dq_accum_split_stride,
    int64_t dq_accum_elems,
    cudaStream_t stream) {{
    try {{
        set_last_error("");
        if (max_seqlen_q <= 0) {{
            const size_t kv_bytes = static_cast<size_t>(total_k) * h * d * 2;
            cudaMemsetAsync(dk_exp_ptr, 0, kv_bytes, stream);
            cudaMemsetAsync(dv_exp_ptr, 0, kv_bytes, stream);
            return 0;
        }}
        if (deterministic != 0 && dq_accum_elems > 0) {{
            cudaMemsetAsync(dq_accum_ptr, 0, static_cast<size_t>(dq_accum_elems) * sizeof(float), stream);
        }}
        FLASH_NAMESPACE::Flash_bwd_params params;
        fill_common_fwd_params(
            params, q_ptr, k_ptr, v_ptr, out_ptr, softmax_lse_ptr, nullptr,
            alibi_slopes_ptr, rng_state_ptr, cu_seqlens_q, cu_seqlens_k,
            b, max_seqlen_q, max_seqlen_k, total_q, h, h_k, d,
            p_dropout, softmax_scale, is_causal, window_left, window_right,
            softcap, is_bf16, alibi_batch_stride, 0ULL, 0ULL,
            /*unpadded_lse=*/true);

        const int64_t head_stride = d;
        const int64_t row_stride = static_cast<int64_t>(h) * d;
        params.do_ptr = dout_ptr;
        params.dq_ptr = dq_ptr;
        params.dk_ptr = dk_exp_ptr;
        params.dv_ptr = dv_exp_ptr;

        params.do_head_stride = head_stride;
        params.dq_head_stride = head_stride;
        params.dk_head_stride = head_stride;
        params.dv_head_stride = head_stride;

        params.do_row_stride = row_stride;
        params.dq_row_stride = row_stride;
        params.dk_row_stride = row_stride;
        params.dv_row_stride = row_stride;

        params.dq_accum_ptr = dq_accum_ptr;
        params.dk_accum_ptr = nullptr;
        params.dv_accum_ptr = nullptr;
        params.dsoftmax_sum = dsoftmax_sum_ptr;
        params.deterministic = (deterministic != 0);
        params.dq_accum_split_stride = (deterministic != 0) ? dq_accum_split_stride : 0;

        dispatch_bwd(params, stream);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {{
            set_last_error(cudaGetErrorString(err));
            return static_cast<int>(err);
        }}
        return 0;
    }} catch (const std::exception& e) {{
        set_last_error(e.what());
        return -1;
    }}
}}

}}  // extern "C"
"""


# ---------------------------------------------------------------------------
# Pure Python runtime package (`flash_attn_jittor`) bundled inside the wheel
# ---------------------------------------------------------------------------

def _make_python_files(fa_version: str, cuda_major: int, compiled_dims: tuple[int, ...]) -> dict[str, bytes]:
    advertised = set(compiled_dims)
    if 192 in advertised:
        advertised.add(160)
    if 256 in advertised:
        advertised.add(224)
    dims_repr = repr(tuple(str(d) for d in sorted(advertised)))

    lib_py = f'''"""Loader for the precompiled libjittor_flash_attn2.so C-ABI library."""
from __future__ import annotations

import ctypes
import os

_LIB = None


def load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    # Ensure CUDA runtime wheel (libcudart.so.{cuda_major}) is preloaded before
    # dlopen when Jittor is using the pip CUDA stack in a bare container.
    try:
        from jittor.build import compiler as _compiler
        if getattr(_compiler, "cuda_wheel_stack", None):
            _compiler.preload_cuda_library("cudart", required=False)
    except Exception:
        pass
    lib_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "lib",
        "libjittor_flash_attn2.so",
    )
    if not os.path.isfile(lib_path):
        raise RuntimeError(f"Missing precompiled FlashAttention library: {{lib_path}}")
    _LIB = ctypes.CDLL(lib_path, os.RTLD_NOW | os.RTLD_GLOBAL)
    _LIB.jfa2_get_num_sm.argtypes = []
    _LIB.jfa2_get_num_sm.restype = ctypes.c_int
    _LIB.jfa2_version.argtypes = []
    _LIB.jfa2_version.restype = ctypes.c_char_p
    return _LIB


def get_num_sm() -> int:
    return int(load_library().jfa2_get_num_sm())
'''

    ops_py = r'''"""Zero-recompilation Jittor jt.code + jt.Function bindings for libjittor_flash_attn2.so."""
from __future__ import annotations

import random
import threading
from typing import Optional, Tuple

from ._lib import get_num_sm, load_library


def _jt():
    import jittor as jt
    return jt


def _dtype_name(x) -> str:
    from jittor._core.dtypes import dtype_name
    return dtype_name(getattr(x, "dtype", x))

_RNG_LOCK = threading.Lock()
_RNG_SEED = random.SystemRandom().randrange(1, 1 << 48)
_RNG_OFFSET = 0


def _next_philox_state(batch_size: int, num_heads: int) -> Tuple[int, int]:
    global _RNG_OFFSET
    step = max(32, int(batch_size) * int(num_heads) * 32)
    with _RNG_LOCK:
        seed = _RNG_SEED
        offset = _RNG_OFFSET
        _RNG_OFFSET += step
    return seed, offset


def _round_multiple(x: int, m: int) -> int:
    return ((int(x) + m - 1) // m) * m


def _window_pair(window_size) -> Tuple[int, int]:
    if window_size is None:
        return -1, -1
    return int(window_size[0]), int(window_size[1])


def _ensure_contig(x):
    if hasattr(x, "is_contiguous"):
        return x if x.is_contiguous() else x.contiguous()
    return x.contiguous()


def _pad_head_dim(x, pad: int):
    if pad <= 0:
        return x
    jt = _jt()
    pad_shape = list(x.shape)
    pad_shape[-1] = pad
    zeros = jt.zeros(tuple(pad_shape), dtype=x.dtype)
    return jt.concat([x, zeros], dim=-1)


def _split_u64(val: int) -> Tuple[float, float]:
    val = int(val) & 0xFFFFFFFFFFFFFFFF
    return float(val & 0xFFFFFFFF), float((val >> 32) & 0xFFFFFFFF)


_DENSE_FWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using Jfa2DenseFwdFn = int (*)(
    void*, void*, void*, void*, void*, void*, void*, uint64_t*,
    int, int, int, int, int, int,
    float, float, int, int, int, float, int, int,
    uint64_t, uint64_t, cudaStream_t);
using Jfa2LastErrFn = const char* (*)(void);
static Jfa2DenseFwdFn _jfa2_dense_fwd_fn() {
    static Jfa2DenseFwdFn fn = reinterpret_cast<Jfa2DenseFwdFn>(
        dlsym(RTLD_DEFAULT, "jfa2_dense_fwd"));
    CHECK(fn != nullptr) << "jfa2_dense_fwd symbol not loaded";
    return fn;
}
static const char* _jfa2_last_err() {
    static Jfa2LastErrFn fn = reinterpret_cast<Jfa2LastErrFn>(
        dlsym(RTLD_DEFAULT, "jfa2_last_error"));
    return fn ? fn() : "unknown";
}
"""

_DENSE_FWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
uint64_t seed = (static_cast<uint64_t>(data["seed_hi"]) << 32) | static_cast<uint64_t>(data["seed_lo"]);
uint64_t offset = (static_cast<uint64_t>(data["off_hi"]) << 32) | static_cast<uint64_t>(data["off_lo"]);
void* alibi_p = (data["has_alibi"] != 0.0) ? static_cast<void*>(in3_p) : nullptr;
int rc = _jfa2_dense_fwd_fn()(
    in0_p, in1_p, in2_p, out0_p, out1_p, nullptr, alibi_p,
    reinterpret_cast<uint64_t*>(out2_p),
    static_cast<int>(in0_shape0),
    static_cast<int>(in0_shape1),
    static_cast<int>(in1_shape1),
    static_cast<int>(in0_shape2),
    static_cast<int>(in1_shape2),
    static_cast<int>(in0_shape3),
    static_cast<float>(data["p_dropout"]),
    static_cast<float>(data["scale"]),
    static_cast<int>(data["causal"]),
    static_cast<int>(data["wl"]),
    static_cast<int>(data["wr"]),
    static_cast<float>(data["softcap"]),
    static_cast<int>(data["is_bf16"]),
    static_cast<int>(data["alibi_stride"]),
    seed, offset,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jfa2_dense_fwd failed (" << rc << "): " << _jfa2_last_err();
"""

_DENSE_BWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using Jfa2DenseBwdFn = int (*)(
    void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*, void*, uint64_t*,
    int, int, int, int, int, int,
    float, float, int, int, int, float, int, int, int,
    int64_t, int64_t, cudaStream_t);
using Jfa2LastErrFn = const char* (*)(void);
static Jfa2DenseBwdFn _jfa2_dense_bwd_fn() {
    static Jfa2DenseBwdFn fn = reinterpret_cast<Jfa2DenseBwdFn>(
        dlsym(RTLD_DEFAULT, "jfa2_dense_bwd"));
    CHECK(fn != nullptr) << "jfa2_dense_bwd symbol not loaded";
    return fn;
}
static const char* _jfa2_bwd_last_err() {
    static Jfa2LastErrFn fn = reinterpret_cast<Jfa2LastErrFn>(
        dlsym(RTLD_DEFAULT, "jfa2_last_error"));
    return fn ? fn() : "unknown";
}
"""

_DENSE_BWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
void* alibi_p = (data["has_alibi"] != 0.0) ? static_cast<void*>(in7_p) : nullptr;
int rc = _jfa2_dense_bwd_fn()(
    in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
    out0_p, out1_p, out2_p, out3_p, out4_p,
    alibi_p, reinterpret_cast<uint64_t*>(in6_p),
    static_cast<int>(in1_shape0),
    static_cast<int>(in1_shape1),
    static_cast<int>(in2_shape1),
    static_cast<int>(in1_shape2),
    static_cast<int>(in2_shape2),
    static_cast<int>(in1_shape3),
    static_cast<float>(data["p_dropout"]),
    static_cast<float>(data["scale"]),
    static_cast<int>(data["causal"]),
    static_cast<int>(data["wl"]),
    static_cast<int>(data["wr"]),
    static_cast<float>(data["softcap"]),
    static_cast<int>(data["deterministic"]),
    static_cast<int>(data["is_bf16"]),
    static_cast<int>(data["alibi_stride"]),
    static_cast<int64_t>(data["dq_split_stride"]),
    static_cast<int64_t>(out3_shape0),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jfa2_dense_bwd failed (" << rc << "): " << _jfa2_bwd_last_err();
"""

_VARLEN_FWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using Jfa2VarlenFwdFn = int (*)(
    void*, void*, void*, void*, void*, void*,
    int*, int*, void*, uint64_t*,
    int, int, int, int, int, int, int,
    float, float, int, int, int, float, int, int,
    uint64_t, uint64_t, cudaStream_t);
using Jfa2LastErrFn = const char* (*)(void);
static Jfa2VarlenFwdFn _jfa2_varlen_fwd_fn() {
    static Jfa2VarlenFwdFn fn = reinterpret_cast<Jfa2VarlenFwdFn>(
        dlsym(RTLD_DEFAULT, "jfa2_varlen_fwd"));
    CHECK(fn != nullptr) << "jfa2_varlen_fwd symbol not loaded";
    return fn;
}
static const char* _jfa2_vfwd_last_err() {
    static Jfa2LastErrFn fn = reinterpret_cast<Jfa2LastErrFn>(
        dlsym(RTLD_DEFAULT, "jfa2_last_error"));
    return fn ? fn() : "unknown";
}
"""

_VARLEN_FWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
uint64_t seed = (static_cast<uint64_t>(data["seed_hi"]) << 32) | static_cast<uint64_t>(data["seed_lo"]);
uint64_t offset = (static_cast<uint64_t>(data["off_hi"]) << 32) | static_cast<uint64_t>(data["off_lo"]);
void* alibi_p = (data["has_alibi"] != 0.0) ? static_cast<void*>(in5_p) : nullptr;
int rc = _jfa2_varlen_fwd_fn()(
    in0_p, in1_p, in2_p, out0_p, out1_p, nullptr,
    reinterpret_cast<int*>(in3_p), reinterpret_cast<int*>(in4_p),
    alibi_p, reinterpret_cast<uint64_t*>(out2_p),
    static_cast<int>(in3_shape0 - 1),
    static_cast<int>(in0_shape0),
    static_cast<int>(data["max_q"]),
    static_cast<int>(data["max_k"]),
    static_cast<int>(in0_shape1),
    static_cast<int>(in1_shape1),
    static_cast<int>(in0_shape2),
    static_cast<float>(data["p_dropout"]),
    static_cast<float>(data["scale"]),
    static_cast<int>(data["causal"]),
    static_cast<int>(data["wl"]),
    static_cast<int>(data["wr"]),
    static_cast<float>(data["softcap"]),
    static_cast<int>(data["is_bf16"]),
    static_cast<int>(data["alibi_stride"]),
    seed, offset,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jfa2_varlen_fwd failed (" << rc << "): " << _jfa2_vfwd_last_err();
"""

_VARLEN_BWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using Jfa2VarlenBwdFn = int (*)(
    void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*,
    int*, int*, void*, uint64_t*,
    int, int, int, int, int, int, int, int,
    float, float, int, int, int, float, int, int, int,
    int64_t, int64_t, cudaStream_t);
using Jfa2LastErrFn = const char* (*)(void);
static Jfa2VarlenBwdFn _jfa2_varlen_bwd_fn() {
    static Jfa2VarlenBwdFn fn = reinterpret_cast<Jfa2VarlenBwdFn>(
        dlsym(RTLD_DEFAULT, "jfa2_varlen_bwd"));
    CHECK(fn != nullptr) << "jfa2_varlen_bwd symbol not loaded";
    return fn;
}
static const char* _jfa2_vbwd_last_err() {
    static Jfa2LastErrFn fn = reinterpret_cast<Jfa2LastErrFn>(
        dlsym(RTLD_DEFAULT, "jfa2_last_error"));
    return fn ? fn() : "unknown";
}
"""

_VARLEN_BWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
void* alibi_p = (data["has_alibi"] != 0.0) ? static_cast<void*>(in9_p) : nullptr;
int rc = _jfa2_varlen_bwd_fn()(
    in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
    out0_p, out1_p, out2_p, out3_p, out4_p,
    reinterpret_cast<int*>(in7_p), reinterpret_cast<int*>(in8_p),
    alibi_p, reinterpret_cast<uint64_t*>(in6_p),
    static_cast<int>(in7_shape0 - 1),
    static_cast<int>(in1_shape0),
    static_cast<int>(in2_shape0),
    static_cast<int>(data["max_q"]),
    static_cast<int>(data["max_k"]),
    static_cast<int>(in1_shape1),
    static_cast<int>(in2_shape1),
    static_cast<int>(in1_shape2),
    static_cast<float>(data["p_dropout"]),
    static_cast<float>(data["scale"]),
    static_cast<int>(data["causal"]),
    static_cast<int>(data["wl"]),
    static_cast<int>(data["wr"]),
    static_cast<float>(data["softcap"]),
    static_cast<int>(data["deterministic"]),
    static_cast<int>(data["is_bf16"]),
    static_cast<int>(data["alibi_stride"]),
    static_cast<int64_t>(data["dq_split_stride"]),
    static_cast<int64_t>(out3_shape0),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jfa2_varlen_bwd failed (" << rc << "): " << _jfa2_vbwd_last_err();
"""


def _prepare_alibi(alibi_slopes, batch_size: int, num_heads: int):
    jt = _jt()
    if alibi_slopes is None:
        return jt.zeros((1,), dtype="float32"), 0, 0
    a = _ensure_contig(alibi_slopes.float32())
    if a.ndim == 2:
        stride = int(a.shape[1])
        a = a.reshape((-1,))
    else:
        stride = 0
    return a, 1, stride


def _dense_fwd_raw(
    q,
    k,
    v,
    dropout_p: float,
    scale: float,
    causal: bool,
    wl: int,
    wr: int,
    softcap: float,
    alibi_slopes,
):
    jt = _jt()
    load_library()
    b, sq, h, d = (int(x) for x in q.shape)
    is_bf16 = 1 if _dtype_name(q) == "bfloat16" else 0
    seed, offset = _next_philox_state(b, h) if dropout_p > 0.0 else (0, 0)
    seed_lo, seed_hi = _split_u64(seed)
    off_lo, off_hi = _split_u64(offset)
    alibi_flat, has_alibi, alibi_stride = _prepare_alibi(alibi_slopes, b, h)
    data = {
        "p_dropout": float(dropout_p),
        "scale": float(scale),
        "causal": 1.0 if causal else 0.0,
        "wl": float(wl),
        "wr": float(wr),
        "softcap": float(softcap),
        "is_bf16": float(is_bf16),
        "has_alibi": float(has_alibi),
        "alibi_stride": float(alibi_stride),
        "seed_lo": seed_lo,
        "seed_hi": seed_hi,
        "off_lo": off_lo,
        "off_hi": off_hi,
    }
    out, lse, rng_state = jt.code(
        [(b, sq, h, d), (b, h, sq), (2,)],
        [q.dtype, "float32", "int64"],
        [q, k, v, alibi_flat],
        cuda_header=_DENSE_FWD_HEADER,
        cuda_src=_DENSE_FWD_SRC,
        data=data,
    )
    return out, lse, rng_state


def _dense_bwd_raw(
    dout,
    q,
    k,
    v,
    out,
    lse,
    rng_state,
    dropout_p: float,
    scale: float,
    causal: bool,
    wl: int,
    wr: int,
    softcap: float,
    deterministic: bool,
    alibi_slopes,
):
    jt = _jt()
    load_library()
    b, sq, h, d = (int(x) for x in q.shape)
    sk, hk = int(k.shape[1]), int(k.shape[2])
    is_bf16 = 1 if _dtype_name(q) == "bfloat16" else 0
    sq_r = _round_multiple(sq, 128)
    d_r = _round_multiple(d, 32 if d <= 128 else 64)
    base_accum = b * sq_r * h * d_r
    if deterministic:
        nsplits = (get_num_sm() + b * h - 1) // (b * h)
        dq_accum_elems = nsplits * base_accum
        dq_split_stride = base_accum
    else:
        dq_accum_elems = base_accum
        dq_split_stride = 0
    alibi_flat, has_alibi, alibi_stride = _prepare_alibi(alibi_slopes, b, h)
    data = {
        "p_dropout": float(dropout_p),
        "scale": float(scale),
        "causal": 1.0 if causal else 0.0,
        "wl": float(wl),
        "wr": float(wr),
        "softcap": float(softcap),
        "deterministic": 1.0 if deterministic else 0.0,
        "is_bf16": float(is_bf16),
        "has_alibi": float(has_alibi),
        "alibi_stride": float(alibi_stride),
        "dq_split_stride": float(dq_split_stride),
    }
    dq, dk_exp, dv_exp, _dq_accum, _dsoftmax = jt.code(
        [(b, sq, h, d), (b, sk, h, d), (b, sk, h, d), (dq_accum_elems,), (b, h, sq_r)],
        [q.dtype, k.dtype, v.dtype, "float32", "float32"],
        [dout, q, k, v, out, lse, rng_state, alibi_flat],
        cuda_header=_DENSE_BWD_HEADER,
        cuda_src=_DENSE_BWD_SRC,
        data=data,
    )
    if hk != h:
        group = h // hk
        dk = dk_exp.reshape((b, sk, hk, group, d)).sum(dim=3)
        dv = dv_exp.reshape((b, sk, hk, group, d)).sum(dim=3)
    else:
        dk, dv = dk_exp, dv_exp
    return dq, dk, dv


def _varlen_fwd_raw(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    scale: float,
    causal: bool,
    wl: int,
    wr: int,
    softcap: float,
    alibi_slopes,
):
    jt = _jt()
    load_library()
    total_q, h, d = (int(x) for x in q.shape)
    b = int(cu_seqlens_q.shape[0]) - 1
    is_bf16 = 1 if _dtype_name(q) == "bfloat16" else 0
    seed, offset = _next_philox_state(b, h) if dropout_p > 0.0 else (0, 0)
    seed_lo, seed_hi = _split_u64(seed)
    off_lo, off_hi = _split_u64(offset)
    alibi_flat, has_alibi, alibi_stride = _prepare_alibi(alibi_slopes, b, h)
    data = {
        "max_q": float(max_seqlen_q),
        "max_k": float(max_seqlen_k),
        "p_dropout": float(dropout_p),
        "scale": float(scale),
        "causal": 1.0 if causal else 0.0,
        "wl": float(wl),
        "wr": float(wr),
        "softcap": float(softcap),
        "is_bf16": float(is_bf16),
        "has_alibi": float(has_alibi),
        "alibi_stride": float(alibi_stride),
        "seed_lo": seed_lo,
        "seed_hi": seed_hi,
        "off_lo": off_lo,
        "off_hi": off_hi,
    }
    out, lse, rng_state = jt.code(
        [(total_q, h, d), (h, total_q), (2,)],
        [q.dtype, "float32", "int64"],
        [q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_flat],
        cuda_header=_VARLEN_FWD_HEADER,
        cuda_src=_VARLEN_FWD_SRC,
        data=data,
    )
    return out, lse, rng_state


def _varlen_bwd_raw(
    dout,
    q,
    k,
    v,
    out,
    lse,
    rng_state,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    scale: float,
    causal: bool,
    wl: int,
    wr: int,
    softcap: float,
    deterministic: bool,
    alibi_slopes,
):
    jt = _jt()
    load_library()
    total_q, h, d = (int(x) for x in q.shape)
    total_k, hk = int(k.shape[0]), int(k.shape[1])
    b = int(cu_seqlens_q.shape[0]) - 1
    is_bf16 = 1 if _dtype_name(q) == "bfloat16" else 0
    d_r = _round_multiple(d, 32 if d <= 128 else 64)
    padded_q = total_q + 128 * b
    base_accum = padded_q * h * d_r
    if deterministic:
        nsplits = (get_num_sm() + b * h - 1) // (b * h)
        dq_accum_elems = nsplits * base_accum
        dq_split_stride = base_accum
    else:
        dq_accum_elems = base_accum
        dq_split_stride = 0
    alibi_flat, has_alibi, alibi_stride = _prepare_alibi(alibi_slopes, b, h)
    data = {
        "max_q": float(max_seqlen_q),
        "max_k": float(max_seqlen_k),
        "p_dropout": float(dropout_p),
        "scale": float(scale),
        "causal": 1.0 if causal else 0.0,
        "wl": float(wl),
        "wr": float(wr),
        "softcap": float(softcap),
        "deterministic": 1.0 if deterministic else 0.0,
        "is_bf16": float(is_bf16),
        "has_alibi": float(has_alibi),
        "alibi_stride": float(alibi_stride),
        "dq_split_stride": float(dq_split_stride),
    }
    dq, dk_exp, dv_exp, _dq_accum, _dsoftmax = jt.code(
        [(total_q, h, d), (total_k, h, d), (total_k, h, d), (dq_accum_elems,), (h, padded_q)],
        [q.dtype, k.dtype, v.dtype, "float32", "float32"],
        [dout, q, k, v, out, lse, rng_state, cu_seqlens_q, cu_seqlens_k, alibi_flat],
        cuda_header=_VARLEN_BWD_HEADER,
        cuda_src=_VARLEN_BWD_SRC,
        data=data,
    )
    if hk != h:
        group = h // hk
        dk = dk_exp.reshape((total_k, hk, group, d)).sum(dim=2)
        dv = dv_exp.reshape((total_k, hk, group, d)).sum(dim=2)
    else:
        dk, dv = dk_exp, dv_exp
    return dq, dk, dv


_DENSE_FN_CLS = None
_VARLEN_FN_CLS = None


def _get_dense_fn_cls():
    global _DENSE_FN_CLS
    if _DENSE_FN_CLS is not None:
        return _DENSE_FN_CLS
    jt = _jt()

    class _DenseFlashAttnFn(jt.Function):
        def __init__(self, dropout_p, scale, causal, wl, wr, softcap, deterministic, alibi_slopes, return_attn_probs):
            self.cfg = (
                float(dropout_p), float(scale), bool(causal), int(wl), int(wr),
                float(softcap), bool(deterministic), alibi_slopes, bool(return_attn_probs),
            )

        def execute(self, q, k, v):
            dropout_p, scale, causal, wl, wr, softcap, _, alibi, ret_probs = self.cfg
            out, lse, rng_state = _dense_fwd_raw(
                q, k, v, dropout_p, scale, causal, wl, wr, softcap, alibi
            )
            out.start_grad()
            self.saved = (q, k, v, out, lse, rng_state)
            if ret_probs:
                return out, lse, None
            return out

        def grad(self, grad_out, *unused):
            q, k, v, out, lse, rng_state = self.saved
            dropout_p, scale, causal, wl, wr, softcap, deterministic, alibi, _ = self.cfg
            grad_out = _ensure_contig(grad_out)
            dq, dk, dv = _dense_bwd_raw(
                grad_out, q, k, v, out, lse, rng_state,
                dropout_p, scale, causal, wl, wr, softcap, deterministic, alibi
            )
            return dq, dk, dv

    _DENSE_FN_CLS = _DenseFlashAttnFn
    return _DENSE_FN_CLS


def _get_varlen_fn_cls():
    global _VARLEN_FN_CLS
    if _VARLEN_FN_CLS is not None:
        return _VARLEN_FN_CLS
    jt = _jt()

    class _VarlenFlashAttnFn(jt.Function):
        def __init__(
            self, cu_q, cu_k, max_q, max_k, dropout_p, scale, causal, wl, wr,
            softcap, deterministic, alibi_slopes, return_attn_probs,
        ):
            self.cu = (cu_q, cu_k)
            self.cfg = (
                int(max_q), int(max_k), float(dropout_p), float(scale), bool(causal),
                int(wl), int(wr), float(softcap), bool(deterministic), alibi_slopes,
                bool(return_attn_probs),
            )

        def execute(self, q, k, v):
            cu_q, cu_k = self.cu
            max_q, max_k, dropout_p, scale, causal, wl, wr, softcap, _, alibi, ret_probs = self.cfg
            out, lse, rng_state = _varlen_fwd_raw(
                q, k, v, cu_q, cu_k, max_q, max_k,
                dropout_p, scale, causal, wl, wr, softcap, alibi
            )
            out.start_grad()
            self.saved = (q, k, v, out, lse, rng_state)
            if ret_probs:
                return out, lse, None
            return out

        def grad(self, grad_out, *unused):
            q, k, v, out, lse, rng_state = self.saved
            cu_q, cu_k = self.cu
            max_q, max_k, dropout_p, scale, causal, wl, wr, softcap, deterministic, alibi, _ = self.cfg
            grad_out = _ensure_contig(grad_out)
            dq, dk, dv = _varlen_bwd_raw(
                grad_out, q, k, v, out, lse, rng_state, cu_q, cu_k, max_q, max_k,
                dropout_p, scale, causal, wl, wr, softcap, deterministic, alibi
            )
            return dq, dk, dv

    _VARLEN_FN_CLS = _VarlenFlashAttnFn
    return _VARLEN_FN_CLS


def _grad_enabled(*tensors) -> bool:
    jt = _jt()
    return not getattr(jt.flags, "no_grad", 0) and any(
        bool(getattr(t, "requires_grad", False)) for t in tensors
    )


def _check_supported(q, k, v) -> bool:
    dt_q = _dtype_name(q)
    if dt_q not in ("float16", "bfloat16"):
        return False
    if _dtype_name(k) != dt_q or _dtype_name(v) != dt_q:
        return False
    d = int(q.shape[-1])
    if d <= 0 or d > 256:
        return False
    return True


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *args,
    **kwargs,
):
    if not _check_supported(q, k, v):
        return None
    head_dim = int(q.shape[-1])
    scale = (head_dim ** -0.5) if softmax_scale is None else float(softmax_scale)
    wl, wr = _window_pair(kwargs.get("window_size", window_size))
    pad = (-head_dim) % 8
    q_in = _ensure_contig(_pad_head_dim(q, pad))
    k_in = _ensure_contig(_pad_head_dim(k, pad))
    v_in = _ensure_contig(_pad_head_dim(v, pad))
    dropout = float(dropout_p or 0.0)
    sc = float(softcap or 0.0)
    if _grad_enabled(q, k, v):
        res = _get_dense_fn_cls()(
            dropout, scale, bool(causal), wl, wr, sc, bool(deterministic),
            alibi_slopes, bool(return_attn_probs)
        )(q_in, k_in, v_in)
    else:
        out, lse, _rng = _dense_fwd_raw(
            q_in, k_in, v_in, dropout, scale, bool(causal), wl, wr, sc, alibi_slopes
        )
        res = (out, lse, None) if return_attn_probs else out
    if pad:
        if return_attn_probs:
            return res[0][..., :head_dim], res[1], res[2]
        return res[..., :head_dim]
    return res


def flash_attn_qkvpacked_func(
    qkv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *args,
    **kwargs,
):
    return flash_attn_func(
        qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2],
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
        window_size=window_size, softcap=softcap, alibi_slopes=alibi_slopes,
        deterministic=deterministic, return_attn_probs=return_attn_probs,
        *args, **kwargs,
    )


def flash_attn_kvpacked_func(
    q,
    kv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *args,
    **kwargs,
):
    return flash_attn_func(
        q, kv[:, :, 0], kv[:, :, 1],
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
        window_size=window_size, softcap=softcap, alibi_slopes=alibi_slopes,
        deterministic=deterministic, return_attn_probs=return_attn_probs,
        *args, **kwargs,
    )


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    *args,
    **kwargs,
):
    if block_table is not None or kwargs.get("seqused_k") is not None or kwargs.get("leftpad_k") is not None:
        return None
    if not _check_supported(q, k, v):
        return None
    head_dim = int(q.shape[-1])
    scale = (head_dim ** -0.5) if softmax_scale is None else float(softmax_scale)
    wl, wr = _window_pair(kwargs.get("window_size", window_size))
    pad = (-head_dim) % 8
    q_in = _ensure_contig(_pad_head_dim(q, pad))
    k_in = _ensure_contig(_pad_head_dim(k, pad))
    v_in = _ensure_contig(_pad_head_dim(v, pad))
    cu_q = _ensure_contig(cu_seqlens_q.int32())
    cu_k = _ensure_contig(cu_seqlens_k.int32())
    dropout = float(dropout_p or 0.0)
    sc = float(softcap or 0.0)
    if _grad_enabled(q, k, v):
        res = _get_varlen_fn_cls()(
            cu_q, cu_k, int(max_seqlen_q), int(max_seqlen_k),
            dropout, scale, bool(causal), wl, wr, sc, bool(deterministic),
            alibi_slopes, bool(return_attn_probs)
        )(q_in, k_in, v_in)
    else:
        out, lse, _rng = _varlen_fwd_raw(
            q_in, k_in, v_in, cu_q, cu_k, int(max_seqlen_q), int(max_seqlen_k),
            dropout, scale, bool(causal), wl, wr, sc, alibi_slopes
        )
        res = (out, lse, None) if return_attn_probs else out
    if pad:
        if return_attn_probs:
            return res[0][..., :head_dim], res[1], res[2]
        return res[..., :head_dim]
    return res


def flash_attn_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *args,
    **kwargs,
):
    return flash_attn_varlen_func(
        qkv[:, 0], qkv[:, 1], qkv[:, 2],
        cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
        window_size=window_size, softcap=softcap, alibi_slopes=alibi_slopes,
        deterministic=deterministic, return_attn_probs=return_attn_probs,
        *args, **kwargs,
    )


def flash_attn_varlen_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *args,
    **kwargs,
):
    return flash_attn_varlen_func(
        q, kv[:, 0], kv[:, 1],
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
        window_size=window_size, softcap=softcap, alibi_slopes=alibi_slopes,
        deterministic=deterministic, return_attn_probs=return_attn_probs,
        *args, **kwargs,
    )
'''

    init_py = f'''"""Precompiled FlashAttention {fa_version} backend for Jittor (CUDA {cuda_major})."""
from __future__ import annotations

from ._lib import load_library
from ._ops import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
)

__version__ = "{fa_version}"
_flashattn_jittor_official = True
_flashattn_jittor_prebuilt = True
_flashattn_jittor_cuda_major = {cuda_major}
_flashattn_jittor_head_dims = {dims_repr}
_flashattn_jittor_dtypes = ("bf16", "fp16")
_flashattn_jittor_training = True

__all__ = [
    "__version__",
    "load_library",
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
]
'''
    return {
        "flash_attn_jittor/__init__.py": init_py.encode("utf-8"),
        "flash_attn_jittor/_lib.py": lib_py.encode("utf-8"),
        "flash_attn_jittor/_ops.py": ops_py.encode("utf-8"),
    }


# ---------------------------------------------------------------------------
# Compilation & Wheel packaging
# ---------------------------------------------------------------------------

def detect_fa_version(fa_root: Path) -> str:
    init_file = fa_root / "flash_attn" / "__init__.py"
    if init_file.is_file():
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', init_file.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    try:
        tag = subprocess.check_output(
            ["git", "-C", str(fa_root), "describe", "--tags", "--exact-match"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return tag.lstrip("v")
    except Exception:
        return "2.8.3.post2"


def parse_head_dims(raw: str) -> tuple[int, ...]:
    if raw.strip().lower() in ("all", "full", "*"):
        return ALL_HEAD_DIMS
    dims = sorted({int(x.strip()) for x in raw.replace(";", ",").split(",") if x.strip()})
    for d in dims:
        if d not in ALL_HEAD_DIMS:
            raise ValueError(f"Unsupported head_dim {d}; choices: {ALL_HEAD_DIMS}")
    return tuple(dims)


def parse_archs(raw: str) -> list[int]:
    archs = sorted({int(x.strip().replace("sm_", "")) for x in raw.split(",") if x.strip()})
    if not archs:
        raise ValueError("At least one CUDA SM architecture is required (e.g. 80,86,89,90)")
    return archs


def _gencode_flags(archs: list[int], include_ptx: bool = True) -> list[str]:
    flags: list[str] = []
    for sm in archs:
        flags.append(f"-gencode=arch=compute_{sm},code=sm_{sm}")
    if include_ptx:
        top = max(archs)
        flags.append(f"-gencode=arch=compute_{top},code=compute_{top}")
    return flags


def write_shim_headers(shim_root: Path) -> None:
    files = {
        "ATen/cuda/CUDAGeneratorImpl.h": SHIM_CUDA_GENERATOR_H,
        "ATen/cuda/detail/UnpackRaw.cuh": SHIM_UNPACK_RAW_CUH,
        "c10/cuda/CUDAException.h": SHIM_CUDA_EXCEPTION_H,
    }
    for rel, content in files.items():
        p = shim_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def collect_fa_cu_sources(fa_root: Path, head_dims: tuple[int, ...]) -> list[Path]:
    src_dir = fa_root / "csrc" / "flash_attn" / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing FlashAttention source dir: {src_dir}")
    sources: list[Path] = []
    for prefix in ("flash_fwd", "flash_fwd_split", "flash_bwd"):
        for dim in head_dims:
            for dtype in ALL_DTYPES:
                for causal in ("", "_causal"):
                    p = src_dir / f"{prefix}_hdim{dim}_{dtype}{causal}_sm80.cu"
                    if not p.is_file():
                        raise FileNotFoundError(f"Missing FlashAttention kernel file: {p}")
                    sources.append(p)
    return sources


def compile_flash_attn_so(
    fa_root: Path,
    build_dir: Path,
    nvcc_path: Path,
    cuda_includes: list[Path],
    cuda_libs: list[Path],
    ccbin: Path | None,
    archs: list[int],
    head_dims: tuple[int, ...],
    fa_version: str,
    cuda_major: int,
    jobs: int,
    threads_per_nvcc: int = 1,
) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    shim_dir = build_dir / "shims"
    obj_dir = build_dir / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    write_shim_headers(shim_dir)

    c_api_cu = build_dir / "jfa2_c_api.cu"
    c_api_cu.write_text(
        _make_c_api_source(fa_version, cuda_major, head_dims),
        encoding="utf-8",
    )

    cu_sources = collect_fa_cu_sources(fa_root, head_dims) + [c_api_cu]
    stubs_src = _make_stubs_source(head_dims)
    if stubs_src is not None:
        stubs_cu = build_dir / "jfa2_stubs.cu"
        stubs_cu.write_text(stubs_src, encoding="utf-8")
        cu_sources.append(stubs_cu)
    inc_flags = [
        f"-I{shim_dir}",
        f"-I{fa_root / 'csrc' / 'flash_attn'}",
        f"-I{fa_root / 'csrc' / 'flash_attn' / 'src'}",
        f"-I{fa_root / 'csrc' / 'cutlass' / 'include'}",
    ] + [f"-I{inc}" for inc in cuda_includes]

    base_flags = [
        str(nvcc_path),
        "-O3",
        "-std=c++17",
        "--compiler-options=-fPIC",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
        f"--threads={threads_per_nvcc}",
    ]
    if ccbin is not None:
        base_flags.append(f"-ccbin={ccbin}")
    base_flags.extend(_gencode_flags(archs, include_ptx=True))
    base_flags.extend(inc_flags)

    # Include build-flag digest in obj filename so arch/nvcc changes don't clash.
    cfg_sig = hashlib.sha256(
        ("|".join(base_flags) + f"|ver={fa_version}").encode("utf-8")
    ).hexdigest()[:10]

    def compile_one(src: Path) -> Path:
        obj = obj_dir / f"{src.stem}_{cfg_sig}.o"
        if obj.is_file() and obj.stat().st_mtime >= src.stat().st_mtime:
            return obj
        cmd = base_flags + ["-c", str(src), "-o", str(obj)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc failed on {src.name} (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        return obj

    t0 = time.monotonic()
    total = len(cu_sources)
    print(f"[build-fa2] Compiling {total} CUDA files for sm={archs} (+PTX) with jobs={jobs} ...", flush=True)
    objs: list[Path] = []
    done = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(compile_one, src): src for src in cu_sources}
        for fut in as_completed(futs):
            objs.append(fut.result())
            done += 1
            if done % 8 == 0 or done == total:
                elapsed = time.monotonic() - t0
                print(f"[build-fa2]   compiled {done}/{total} ({elapsed:.1f}s)", flush=True)

    so_path = build_dir / "libjittor_flash_attn2.so"
    link_cmd = [
        str(nvcc_path),
        "-shared",
        "--compiler-options=-fPIC",
        "-Xlinker", "-soname,libjittor_flash_attn2.so",
        "-o", str(so_path),
    ]
    if cuda_libs:
        link_cmd.extend(["--cudart", "none"])
    else:
        link_cmd.extend(["--cudart", "shared"])
    if ccbin is not None:
        link_cmd.append(f"-ccbin={ccbin}")
    link_cmd.extend(str(o) for o in sorted(objs))
    if cuda_libs:
        for lib_dir in cuda_libs:
            link_cmd.append(f"-L{lib_dir}")
        link_cmd.append("-Xlinker")
        link_cmd.append(f"-l:libcudart.so.{cuda_major}")

    print(f"[build-fa2] Linking {so_path.name} ...", flush=True)
    proc = subprocess.run(link_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc link failed:\n{proc.stdout}\n{proc.stderr}")
    elapsed = time.monotonic() - t0
    print(
        f"[build-fa2] Built {so_path} ({so_path.stat().st_size / (1024 * 1024):.1f} MiB) in {elapsed:.1f}s",
        flush=True,
    )
    return so_path


def _wheel_platform_tag(arch: str) -> str:
    if arch in ("aarch64", "arm64"):
        return "manylinux_2_17_aarch64"
    return "manylinux_2_17_x86_64"


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _zip_info(arcname: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
    return info


def package_flash_attn_wheel(
    so_path: Path,
    output_dir: Path,
    fa_version: str,
    cuda_major: int = 12,
    head_dims: tuple[int, ...] = ALL_HEAD_DIMS,
    arch: str = "x86_64",
) -> Path:
    dist_name = f"jittor-flash-attn-cu{cuda_major}"
    dist_norm = f"jittor_flash_attn_cu{cuda_major}"
    plat_tag = _wheel_platform_tag(arch)
    wheel_path = output_dir / f"{dist_norm}-{fa_version}-py3-none-{plat_tag}.whl"
    dist_info = f"{dist_norm}-{fa_version}.dist-info"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = "\n".join(
        [
            "Metadata-Version: 2.1",
            f"Name: {dist_name}",
            f"Version: {fa_version}",
            f"Summary: Precompiled pure C-ABI FlashAttention {fa_version} (CUDA {cuda_major}) wheel for Jittor",
            "Requires-Python: >=3.9",
            "License: BSD-3-Clause",
            "",
        ]
    ).encode("utf-8")

    wheel_meta = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: jittor-build-flash-attn-wheel",
            "Root-Is-Purelib: false",
            f"Tag: py3-none-{plat_tag}",
            "",
        ]
    ).encode("utf-8")

    py_files = _make_python_files(fa_version, cuda_major, head_dims)
    so_bytes = so_path.read_bytes()

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, data in sorted(py_files.items()):
            zf.writestr(_zip_info(arcname, 0o644), data)
            records.append(_record_entry(arcname, data))

        so_arc = "flash_attn_jittor/lib/libjittor_flash_attn2.so"
        zf.writestr(_zip_info(so_arc, 0o755), so_bytes)
        records.append(_record_entry(so_arc, so_bytes))

        for name, data in (
            (f"{dist_info}/METADATA", metadata),
            (f"{dist_info}/WHEEL", wheel_meta),
        ):
            zf.writestr(_zip_info(name, 0o644), data)
            records.append(_record_entry(name, data))

        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        zf.writestr(_zip_info(record_name, 0o644), ("\n".join(records) + "\n").encode("utf-8"))

    return wheel_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fa-root", required=True, type=Path,
                        help="Path to Dao-AILab/flash-attention checkout (with csrc/cutlass).")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Directory where the wheel is written.")
    parser.add_argument("--build-dir", type=Path, default=None,
                        help="Optional persistent build/object cache directory.")
    parser.add_argument("--nvcc-path", type=Path, default=None,
                        help="Path to nvcc (defaults to PATH nvcc).")
    parser.add_argument("--cuda-include", action="append", type=Path, default=[],
                        help="Extra CUDA include directory (repeatable, e.g. nvidia/cuda_runtime/include).")
    parser.add_argument("--cuda-lib", action="append", type=Path, default=[],
                        help="Extra CUDA library directory containing libcudart.so.<MAJOR>.")
    parser.add_argument("--ccbin", type=Path, default=None,
                        help="Host C++ compiler passed to nvcc -ccbin.")
    parser.add_argument("--cuda-major", type=int, default=12)
    parser.add_argument("--archs", default="80,90",
                        help="Comma-separated CUDA SM architectures (default: 80,90; sm_80 covers 80/86/89, +PTX covers 100/120).")
    parser.add_argument("--head-dims", default="all",
                        help="Comma-separated head dims or 'all' (32,64,96,128,160,192,256).")
    parser.add_argument("--version", default=None)
    parser.add_argument("--arch", default=platform.machine(), choices=("x86_64", "aarch64"))
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 8, 64))
    parser.add_argument("--threads-per-nvcc", type=int, default=1)
    args = parser.parse_args(argv)

    nvcc = args.nvcc_path or Path(shutil.which("nvcc") or "")
    if not nvcc or not nvcc.is_file():
        print("Error: nvcc not found; pass --nvcc-path", file=sys.stderr)
        return 2

    fa_version = args.version or detect_fa_version(args.fa_root)
    head_dims = parse_head_dims(args.head_dims)
    archs = parse_archs(args.archs)

    if args.build_dir is not None:
        so_path = compile_flash_attn_so(
            args.fa_root, args.build_dir, nvcc, args.cuda_include, args.cuda_lib, args.ccbin,
            archs, head_dims, fa_version, args.cuda_major, args.jobs, args.threads_per_nvcc,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            so_path = compile_flash_attn_so(
                args.fa_root, Path(tmp), nvcc, args.cuda_include, args.cuda_lib, args.ccbin,
                archs, head_dims, fa_version, args.cuda_major, args.jobs, args.threads_per_nvcc,
            )
            whl = package_flash_attn_wheel(
                so_path, args.output_dir, fa_version, args.cuda_major, head_dims, args.arch
            )
            print(f"Built wheel: {whl} ({whl.stat().st_size / (1024 * 1024):.1f} MiB)")
            print(f"  sha256: {_sha256_file(whl)}")
            return 0

    whl = package_flash_attn_wheel(
        so_path, args.output_dir, fa_version, args.cuda_major, head_dims, args.arch
    )
    print(f"Built wheel: {whl} ({whl.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"  sha256: {_sha256_file(whl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
