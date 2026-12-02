#!/usr/bin/env python3
# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Build a precompiled, pure C-ABI ``jittor-tcnn-cu<MAJOR>`` wheel.

Compiles upstream ``NVlabs/tiny-cuda-nn`` CUDA/CUTLASS kernels into a
standalone multi-architecture fatbin shared library (``libjittor_tcnn.so``)
with **zero** PyTorch, libtorch, ``Python.h``, ``libnvrtc``, or
``jittor_core`` ABI dependencies, and packages it together with the pure
Python ``tcnn_jittor`` runtime bridge into a single
``py3-none-manylinux_2_17_<arch>.whl``.

Example::

    python tools/release/build_tcnn_wheel.py \\
        --tcnn-root /path/to/tiny-cuda-nn \\
        --output-dir dist/tcnn-wheels \\
        --nvcc-path /path/to/nvcc \\
        --cuda-include /path/to/cuda_runtime/include \\
        --cuda-include /path/to/cuda_cccl/include \\
        --cuda-lib /path/to/cuda_runtime/lib \\
        --archs 80,86,89,90 \\
        --jobs 16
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


TCNN_CUDA_SOURCES = (
    "src/common_host.cu",
    "src/cpp_api.cu",
    "src/cutlass_mlp.cu",
    "src/encoding.cu",
    "src/fully_fused_mlp.cu",
    "src/loss.cu",
    "src/network.cu",
    "src/object.cu",
    "src/optimizer.cu",
    "src/reduce_sum.cu",
    "src/rtc_kernel.cu",
)

FMT_CXX_SOURCES = (
    "dependencies/fmt/src/format.cc",
    "dependencies/fmt/src/os.cc",
)


# ---------------------------------------------------------------------------
# Pure C-ABI wrapper around tcnn::cpp::Module (zero PyTorch / Python.h)
# ---------------------------------------------------------------------------

JTCNN_C_API_CPP = r"""// Pure C-ABI wrapper around NVlabs/tiny-cuda-nn tcnn::cpp API for Jittor.
#include <tiny-cuda-nn/cpp_api.h>
#include <tiny-cuda-nn/rtc_kernel.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifndef TCNN_RTC
namespace tcnn {
void CudaRtcKernel::set(CUfunction_attribute, int) {
    throw std::runtime_error{
        "tiny-cuda-nn was not compiled with runtime compilation (RTC) support."
    };
}
}  // namespace tcnn
#endif

namespace {

thread_local std::string g_last_error;

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

void clear_last_error() {
    g_last_error.clear();
}

std::mutex g_ctx_mutex;
std::unordered_map<uint64_t, std::shared_ptr<tcnn::cpp::Context>> g_contexts;

int precision_to_int(tcnn::cpp::Precision p) {
    return p == tcnn::cpp::Precision::Fp16 ? 1 : 0;
}

tcnn::cpp::Precision int_to_precision(int p) {
    if (p < 0) {
        return tcnn::cpp::preferred_precision();
    }
    return p == 1 ? tcnn::cpp::Precision::Fp16 : tcnn::cpp::Precision::Fp32;
}

}  // namespace

extern "C" {

const char* jtcnn_last_error(void) {
    return g_last_error.c_str();
}

const char* jtcnn_version(void) {
    return JTCNN_VERSION_STR;
}

uint32_t jtcnn_batch_size_granularity(void) {
    return tcnn::cpp::batch_size_granularity();
}

int jtcnn_preferred_precision(void) {
    return precision_to_int(tcnn::cpp::preferred_precision());
}

float jtcnn_default_loss_scale(int precision) {
    return tcnn::cpp::default_loss_scale(int_to_precision(precision));
}

int jtcnn_free_temporary_memory(void) {
    try {
        clear_last_error();
        {
            std::lock_guard<std::mutex> lock(g_ctx_mutex);
            g_contexts.clear();
        }
        tcnn::cpp::free_temporary_memory();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown error in jtcnn_free_temporary_memory");
        return -1;
    }
}

void* jtcnn_create_encoding(uint32_t n_input_dims, const char* encoding_json, int precision) {
    try {
        clear_last_error();
        auto cfg = tcnn::cpp::json::parse(encoding_json ? encoding_json : "{}");
        return tcnn::cpp::create_encoding(n_input_dims, cfg, int_to_precision(precision));
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown error in jtcnn_create_encoding");
        return nullptr;
    }
}

void* jtcnn_create_network(uint32_t n_input_dims, uint32_t n_output_dims, const char* network_json) {
    try {
        clear_last_error();
        auto cfg = tcnn::cpp::json::parse(network_json ? network_json : "{}");
        return tcnn::cpp::create_network(n_input_dims, n_output_dims, cfg);
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown error in jtcnn_create_network");
        return nullptr;
    }
}

void* jtcnn_create_network_with_input_encoding(
    uint32_t n_input_dims,
    uint32_t n_output_dims,
    const char* encoding_json,
    const char* network_json
) {
    try {
        clear_last_error();
        auto enc_cfg = tcnn::cpp::json::parse(encoding_json ? encoding_json : "{}");
        auto net_cfg = tcnn::cpp::json::parse(network_json ? network_json : "{}");
        return tcnn::cpp::create_network_with_input_encoding(
            n_input_dims, n_output_dims, enc_cfg, net_cfg
        );
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown error in jtcnn_create_network_with_input_encoding");
        return nullptr;
    }
}

void jtcnn_destroy_module(void* mod_ptr) {
    if (mod_ptr != nullptr) {
        delete static_cast<tcnn::cpp::Module*>(mod_ptr);
    }
}

uint32_t jtcnn_n_input_dims(void* mod_ptr) {
    return mod_ptr ? static_cast<tcnn::cpp::Module*>(mod_ptr)->n_input_dims() : 0;
}

uint32_t jtcnn_n_output_dims(void* mod_ptr) {
    return mod_ptr ? static_cast<tcnn::cpp::Module*>(mod_ptr)->n_output_dims() : 0;
}

uint64_t jtcnn_n_params(void* mod_ptr) {
    return mod_ptr ? static_cast<uint64_t>(static_cast<tcnn::cpp::Module*>(mod_ptr)->n_params()) : 0;
}

int jtcnn_param_precision(void* mod_ptr) {
    return mod_ptr ? precision_to_int(static_cast<tcnn::cpp::Module*>(mod_ptr)->param_precision()) : 0;
}

int jtcnn_output_precision(void* mod_ptr) {
    return mod_ptr ? precision_to_int(static_cast<tcnn::cpp::Module*>(mod_ptr)->output_precision()) : 0;
}

int jtcnn_initialize_params(void* mod_ptr, uint64_t seed, float* params_fp32, float scale) {
    try {
        clear_last_error();
        if (mod_ptr == nullptr) {
            set_last_error("null module pointer");
            return -1;
        }
        auto* mod = static_cast<tcnn::cpp::Module*>(mod_ptr);
        if (mod->n_params() == 0) {
            return 0;
        }
        mod->initialize_params(static_cast<size_t>(seed), params_fp32, scale);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            set_last_error(std::string("CUDA error after initialize_params: ") + cudaGetErrorString(err));
            return -2;
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown error in jtcnn_initialize_params");
        return -1;
    }
}

int jtcnn_inference(
    void* mod_ptr,
    uint32_t n_elements,
    const float* input,
    void* output,
    void* params,
    cudaStream_t stream
) {
    try {
        clear_last_error();
        if (mod_ptr == nullptr) {
            set_last_error("null module pointer");
            return -1;
        }
        auto* mod = static_cast<tcnn::cpp::Module*>(mod_ptr);
        mod->inference(stream, n_elements, input, output, params);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            set_last_error(std::string("CUDA error after inference: ") + cudaGetErrorString(err));
            return -2;
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown error in jtcnn_inference");
        return -1;
    }
}

int jtcnn_forward(
    void* mod_ptr,
    uint32_t n_elements,
    const float* input,
    void* output,
    void* params,
    int prepare_input_gradients,
    uint64_t ctx_id,
    cudaStream_t stream
) {
    try {
        clear_last_error();
        if (mod_ptr == nullptr) {
            set_last_error("null module pointer");
            return -1;
        }
        auto* mod = static_cast<tcnn::cpp::Module*>(mod_ptr);
        auto ctx = std::make_shared<tcnn::cpp::Context>(mod->forward(
            stream, n_elements, input, output, params, prepare_input_gradients != 0
        ));
        {
            std::lock_guard<std::mutex> lock(g_ctx_mutex);
            g_contexts[ctx_id] = std::move(ctx);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            set_last_error(std::string("CUDA error after forward: ") + cudaGetErrorString(err));
            return -2;
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown error in jtcnn_forward");
        return -1;
    }
}

int jtcnn_backward(
    void* mod_ptr,
    uint64_t ctx_id,
    uint32_t n_elements,
    float* dL_dinput,
    const void* dL_doutput,
    void* dL_dparams,
    const float* input,
    const void* output,
    const void* params,
    int free_ctx,
    cudaStream_t stream
) {
    try {
        clear_last_error();
        if (mod_ptr == nullptr) {
            set_last_error("null module pointer");
            return -1;
        }
        std::shared_ptr<tcnn::cpp::Context> local_ctx;
        {
            std::lock_guard<std::mutex> lock(g_ctx_mutex);
            auto it = g_contexts.find(ctx_id);
            if (it == g_contexts.end()) {
                set_last_error("invalid or already freed TCNN forward context id");
                return -3;
            }
            local_ctx = it->second;
            if (free_ctx != 0) {
                g_contexts.erase(it);
            }
        }
        auto* mod = static_cast<tcnn::cpp::Module*>(mod_ptr);
        mod->backward(
            stream,
            *local_ctx,
            n_elements,
            dL_dinput,
            dL_doutput,
            dL_dparams,
            input,
            output,
            params
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            set_last_error(std::string("CUDA error after backward: ") + cudaGetErrorString(err));
            return -2;
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown error in jtcnn_backward");
        return -1;
    }
}

void jtcnn_destroy_context(uint64_t ctx_id) {
    std::lock_guard<std::mutex> lock(g_ctx_mutex);
    g_contexts.erase(ctx_id);
}

}  // extern "C"
"""


# ---------------------------------------------------------------------------
# Pure Python runtime package: tcnn_jittor
# ---------------------------------------------------------------------------

PY_LIB_TEMPLATE = '''"""Dynamic loader for the bundled pure C-ABI libjittor_tcnn.so library."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

__version__ = "{tcnn_version}"
CUDA_MAJOR = {cuda_major}
BUILT_ARCHS = {built_archs!r}

_LIB_HANDLE: Optional[ctypes.CDLL] = None
_LIB_LOAD_ERROR: Optional[str] = None


def library_path() -> Path:
    return Path(__file__).resolve().parent / "lib" / "libjittor_tcnn.so"


def _preload_cuda_runtime() -> None:
    """Ensure libcudart.so.<major> from nvidia-cuda-runtime-cu12 is loaded."""
    try:
        from jittor import compiler

        if hasattr(compiler, "preload_cuda_library"):
            compiler.preload_cuda_library("cudart", required=False)
            return
    except Exception:
        pass

    try:
        import nvidia.cuda_runtime as _cr

        for base in getattr(_cr, "__path__", []):
            cand = Path(base) / "lib" / f"libcudart.so.{{CUDA_MAJOR}}"
            if cand.is_file():
                ctypes.CDLL(
                    str(cand),
                    mode=getattr(os, "RTLD_NOW", 0) | ctypes.RTLD_GLOBAL,
                )
                return
    except Exception:
        pass


def _configure_symbols(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_float = ctypes.c_float

    lib.jtcnn_last_error.argtypes = []
    lib.jtcnn_last_error.restype = c_char_p

    lib.jtcnn_version.argtypes = []
    lib.jtcnn_version.restype = c_char_p

    lib.jtcnn_batch_size_granularity.argtypes = []
    lib.jtcnn_batch_size_granularity.restype = c_uint32

    lib.jtcnn_preferred_precision.argtypes = []
    lib.jtcnn_preferred_precision.restype = c_int

    lib.jtcnn_default_loss_scale.argtypes = [c_int]
    lib.jtcnn_default_loss_scale.restype = c_float

    lib.jtcnn_free_temporary_memory.argtypes = []
    lib.jtcnn_free_temporary_memory.restype = c_int

    lib.jtcnn_create_encoding.argtypes = [c_uint32, c_char_p, c_int]
    lib.jtcnn_create_encoding.restype = c_void_p

    lib.jtcnn_create_network.argtypes = [c_uint32, c_uint32, c_char_p]
    lib.jtcnn_create_network.restype = c_void_p

    lib.jtcnn_create_network_with_input_encoding.argtypes = [
        c_uint32,
        c_uint32,
        c_char_p,
        c_char_p,
    ]
    lib.jtcnn_create_network_with_input_encoding.restype = c_void_p

    lib.jtcnn_destroy_module.argtypes = [c_void_p]
    lib.jtcnn_destroy_module.restype = None

    lib.jtcnn_n_input_dims.argtypes = [c_void_p]
    lib.jtcnn_n_input_dims.restype = c_uint32

    lib.jtcnn_n_output_dims.argtypes = [c_void_p]
    lib.jtcnn_n_output_dims.restype = c_uint32

    lib.jtcnn_n_params.argtypes = [c_void_p]
    lib.jtcnn_n_params.restype = c_uint64

    lib.jtcnn_param_precision.argtypes = [c_void_p]
    lib.jtcnn_param_precision.restype = c_int

    lib.jtcnn_output_precision.argtypes = [c_void_p]
    lib.jtcnn_output_precision.restype = c_int

    lib.jtcnn_destroy_context.argtypes = [c_uint64]
    lib.jtcnn_destroy_context.restype = None


def load_library() -> ctypes.CDLL:
    global _LIB_HANDLE, _LIB_LOAD_ERROR
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE
    path = library_path()
    if not path.is_file():
        _LIB_LOAD_ERROR = f"libjittor_tcnn.so not found at {{path}}"
        raise RuntimeError(_LIB_LOAD_ERROR)
    _preload_cuda_runtime()
    try:
        lib = ctypes.CDLL(
            str(path),
            mode=getattr(os, "RTLD_NOW", 0) | ctypes.RTLD_GLOBAL,
        )
        _configure_symbols(lib)
    except Exception as exc:
        _LIB_LOAD_ERROR = str(exc)
        raise RuntimeError(f"Failed to load {{path}}: {{exc}}") from exc
    _LIB_HANDLE = lib
    return lib


def last_error() -> str:
    lib = load_library()
    raw = lib.jtcnn_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def is_available() -> bool:
    if os.environ.get("JITTOR_DISABLE_TCNN", "").strip() in ("1", "true", "yes"):
        return False
    try:
        load_library()
        return True
    except Exception:
        return False


def info() -> dict:
    return {{
        "version": __version__,
        "cuda_major": CUDA_MAJOR,
        "archs": list(BUILT_ARCHS),
        "library_path": str(library_path()),
        "available": is_available(),
        "load_error": _LIB_LOAD_ERROR,
    }}
'''


PY_OPS_SRC = r'''"""Zero-recompilation jt.code wrappers and autograd bridge for tiny-cuda-nn."""

from __future__ import annotations

import itertools
import weakref

from ._lib import load_library

_CTX_COUNTER = itertools.count(1)


def _split_u64(val: int) -> tuple[float, float]:
    return float((val >> 32) & 0xFFFFFFFF), float(val & 0xFFFFFFFF)


def _destroy_ctx_safe(ctx_id: int) -> None:
    try:
        load_library().jtcnn_destroy_context(int(ctx_id))
    except Exception:
        pass


_INIT_PARAMS_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
using JtcnnInitParamsFn = int (*)(void*, uint64_t, float*, float);
using JtcnnLastErrFn = const char* (*)(void);
static JtcnnInitParamsFn _jtcnn_init_params_fn() {
    static JtcnnInitParamsFn fn = reinterpret_cast<JtcnnInitParamsFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_initialize_params"));
    CHECK(fn != nullptr) << "jtcnn_initialize_params symbol not loaded";
    return fn;
}
static const char* _jtcnn_init_last_err() {
    static JtcnnLastErrFn fn = reinterpret_cast<JtcnnLastErrFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_last_error"));
    return fn ? fn() : "unknown";
}
"""

_INIT_PARAMS_SRC = r"""
uint64_t ptr_val = (static_cast<uint64_t>(data["mod_hi"]) << 32)
                 | static_cast<uint64_t>(data["mod_lo"]);
uint64_t seed_val = (static_cast<uint64_t>(data["seed_hi"]) << 32)
                  | static_cast<uint64_t>(data["seed_lo"]);
int rc = _jtcnn_init_params_fn()(
    reinterpret_cast<void*>(ptr_val),
    seed_val,
    reinterpret_cast<float*>(out0_p),
    static_cast<float>(data["scale"]));
CHECK(rc == 0) << "jtcnn_initialize_params failed (" << rc << "): " << _jtcnn_init_last_err();
"""

_INFERENCE_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JtcnnInferFn = int (*)(void*, uint32_t, const float*, void*, void*, cudaStream_t);
using JtcnnLastErrFn = const char* (*)(void);
static JtcnnInferFn _jtcnn_infer_fn() {
    static JtcnnInferFn fn = reinterpret_cast<JtcnnInferFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_inference"));
    CHECK(fn != nullptr) << "jtcnn_inference symbol not loaded";
    return fn;
}
static const char* _jtcnn_infer_last_err() {
    static JtcnnLastErrFn fn = reinterpret_cast<JtcnnLastErrFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_last_error"));
    return fn ? fn() : "unknown";
}
"""

_INFERENCE_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
uint64_t ptr_val = (static_cast<uint64_t>(data["mod_hi"]) << 32)
                 | static_cast<uint64_t>(data["mod_lo"]);
void* params_p = (data["has_params"] != 0.0) ? static_cast<void*>(in1_p) : nullptr;
int rc = _jtcnn_infer_fn()(
    reinterpret_cast<void*>(ptr_val),
    static_cast<uint32_t>(in0_shape0),
    reinterpret_cast<const float*>(in0_p),
    static_cast<void*>(out0_p),
    params_p,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jtcnn_inference failed (" << rc << "): " << _jtcnn_infer_last_err();
"""

_FORWARD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JtcnnFwdFn = int (*)(void*, uint32_t, const float*, void*, void*, int, uint64_t, cudaStream_t);
using JtcnnLastErrFn = const char* (*)(void);
static JtcnnFwdFn _jtcnn_fwd_fn() {
    static JtcnnFwdFn fn = reinterpret_cast<JtcnnFwdFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_forward"));
    CHECK(fn != nullptr) << "jtcnn_forward symbol not loaded";
    return fn;
}
static const char* _jtcnn_fwd_last_err() {
    static JtcnnLastErrFn fn = reinterpret_cast<JtcnnLastErrFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_last_error"));
    return fn ? fn() : "unknown";
}
"""

_FORWARD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
uint64_t ptr_val = (static_cast<uint64_t>(data["mod_hi"]) << 32)
                 | static_cast<uint64_t>(data["mod_lo"]);
uint64_t ctx_id = (static_cast<uint64_t>(data["ctx_hi"]) << 32)
                | static_cast<uint64_t>(data["ctx_lo"]);
void* params_p = (data["has_params"] != 0.0) ? static_cast<void*>(in1_p) : nullptr;
int rc = _jtcnn_fwd_fn()(
    reinterpret_cast<void*>(ptr_val),
    static_cast<uint32_t>(in0_shape0),
    reinterpret_cast<const float*>(in0_p),
    static_cast<void*>(out0_p),
    params_p,
    static_cast<int>(data["prep_in_grad"]),
    ctx_id,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jtcnn_forward failed (" << rc << "): " << _jtcnn_fwd_last_err();
"""

_BACKWARD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JtcnnBwdFn = int (*)(
    void*, uint64_t, uint32_t,
    float*, const void*, void*,
    const float*, const void*, const void*,
    int, cudaStream_t);
using JtcnnLastErrFn = const char* (*)(void);
static JtcnnBwdFn _jtcnn_bwd_fn() {
    static JtcnnBwdFn fn = reinterpret_cast<JtcnnBwdFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_backward"));
    CHECK(fn != nullptr) << "jtcnn_backward symbol not loaded";
    return fn;
}
static const char* _jtcnn_bwd_last_err() {
    static JtcnnLastErrFn fn = reinterpret_cast<JtcnnLastErrFn>(
        dlsym(RTLD_DEFAULT, "jtcnn_last_error"));
    return fn ? fn() : "unknown";
}
"""

_BACKWARD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
uint64_t ptr_val = (static_cast<uint64_t>(data["mod_hi"]) << 32)
                 | static_cast<uint64_t>(data["mod_lo"]);
uint64_t ctx_id = (static_cast<uint64_t>(data["ctx_hi"]) << 32)
                | static_cast<uint64_t>(data["ctx_lo"]);
float* d_in_p = (data["need_in_grad"] != 0.0) ? reinterpret_cast<float*>(out0_p) : nullptr;
void* d_params_p = (data["need_param_grad"] != 0.0) ? static_cast<void*>(out1_p) : nullptr;
const void* params_p = (data["has_params"] != 0.0) ? static_cast<const void*>(in3_p) : nullptr;
int rc = _jtcnn_bwd_fn()(
    reinterpret_cast<void*>(ptr_val),
    ctx_id,
    static_cast<uint32_t>(in1_shape0),
    d_in_p,
    static_cast<const void*>(in0_p),
    d_params_p,
    reinterpret_cast<const float*>(in1_p),
    static_cast<const void*>(in2_p),
    params_p,
    1,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jtcnn_backward failed (" << rc << "): " << _jtcnn_bwd_last_err();
"""


def _ensure_cuda_enabled() -> None:
    import jittor as jt

    if not jt.flags.use_cuda:
        raise RuntimeError(
            "tcnn_jittor requires CUDA (set jittor.flags.use_cuda = 1)."
        )


def initialize_params_gpu(mod_handle: int, n_params: int, seed: int, scale: float = 1.0):
    import jittor as jt

    _ensure_cuda_enabled()
    load_library()
    if n_params == 0:
        return jt.zeros((0,), dtype="float32")
    mod_hi, mod_lo = _split_u64(mod_handle)
    seed_hi, seed_lo = _split_u64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    out = jt.code(
        shape=(int(n_params),),
        dtype="float32",
        inputs=[],
        cuda_header=_INIT_PARAMS_HEADER,
        cuda_src=_INIT_PARAMS_SRC,
        data={
            "mod_hi": mod_hi,
            "mod_lo": mod_lo,
            "seed_hi": seed_hi,
            "seed_lo": seed_lo,
            "scale": float(scale),
        },
    )
    out.sync()
    return out


def run_inference(mod_handle: int, x_pad, params_cast, padded_out_dims: int, out_dtype: str, has_params: bool):
    import jittor as jt

    _ensure_cuda_enabled()
    load_library()
    mod_hi, mod_lo = _split_u64(mod_handle)
    p_in = params_cast if has_params else jt.zeros((1,), dtype=out_dtype)
    return jt.code(
        shape=(int(x_pad.shape[0]), int(padded_out_dims)),
        dtype=out_dtype,
        inputs=[x_pad, p_in],
        cuda_header=_INFERENCE_HEADER,
        cuda_src=_INFERENCE_SRC,
        data={
            "mod_hi": mod_hi,
            "mod_lo": mod_lo,
            "has_params": 1.0 if has_params else 0.0,
        },
    )


class _TcnnFunction:
    """Lazy builder for the jt.Function subclass (avoids importing jittor at import time)."""

    _cls = None

    @classmethod
    def get_cls(cls):
        if cls._cls is not None:
            return cls._cls
        import jittor as jt

        class TcnnAutogradFn(jt.Function):
            def __init__(
                self,
                mod_handle: int,
                padded_out_dims: int,
                out_dtype: str,
                param_dtype: str,
                loss_scale: float,
                has_params: bool,
                need_input_grad: bool,
                need_param_grad: bool,
            ):
                self._mod_handle = int(mod_handle)
                self._padded_out_dims = int(padded_out_dims)
                self._out_dtype = str(out_dtype)
                self._param_dtype = str(param_dtype)
                self._loss_scale = float(loss_scale)
                self._has_params = bool(has_params)
                self._need_input_grad = bool(need_input_grad)
                self._need_param_grad = bool(need_param_grad)
                self._ctx_id = 0
                self._finalizer = None

            def execute(self, x_pad, params_cast):
                load_library()
                ctx_id = next(_CTX_COUNTER)
                self._ctx_id = ctx_id
                self._finalizer = weakref.finalize(self, _destroy_ctx_safe, ctx_id)
                mod_hi, mod_lo = _split_u64(self._mod_handle)
                ctx_hi, ctx_lo = _split_u64(ctx_id)
                y_pad = jt.code(
                    shape=(int(x_pad.shape[0]), self._padded_out_dims),
                    dtype=self._out_dtype,
                    inputs=[x_pad, params_cast],
                    cuda_header=_FORWARD_HEADER,
                    cuda_src=_FORWARD_SRC,
                    data={
                        "mod_hi": mod_hi,
                        "mod_lo": mod_lo,
                        "ctx_hi": ctx_hi,
                        "ctx_lo": ctx_lo,
                        "has_params": 1.0 if self._has_params else 0.0,
                        "prep_in_grad": 1.0 if self._need_input_grad else 0.0,
                    },
                )
                self._saved = (x_pad, params_cast, y_pad)
                return y_pad

            def grad(self, grad_y_pad):
                if grad_y_pad is None:
                    return None, None
                x_pad, params_cast, y_pad = self._saved
                if self._finalizer is not None:
                    self._finalizer.detach()
                ctx_id = self._ctx_id
                self._ctx_id = 0
                mod_hi, mod_lo = _split_u64(self._mod_handle)
                ctx_hi, ctx_lo = _split_u64(ctx_id)

                dy = grad_y_pad.cast(self._out_dtype)
                if self._loss_scale != 1.0:
                    dy = dy * self._loss_scale

                n_elem = int(x_pad.shape[0])
                in_dim = int(x_pad.shape[1])
                d_in_shape = (n_elem, in_dim) if self._need_input_grad else (1,)
                d_p_shape = (
                    tuple(params_cast.shape)
                    if (self._has_params and self._need_param_grad)
                    else (1,)
                )
                d_in, d_params = jt.code(
                    shapes=[d_in_shape, d_p_shape],
                    dtypes=["float32", self._param_dtype],
                    inputs=[dy, x_pad, y_pad, params_cast],
                    cuda_header=_BACKWARD_HEADER,
                    cuda_src=_BACKWARD_SRC,
                    data={
                        "mod_hi": mod_hi,
                        "mod_lo": mod_lo,
                        "ctx_hi": ctx_hi,
                        "ctx_lo": ctx_lo,
                        "has_params": 1.0 if self._has_params else 0.0,
                        "need_in_grad": 1.0 if self._need_input_grad else 0.0,
                        "need_param_grad": (
                            1.0 if (self._has_params and self._need_param_grad) else 0.0
                        ),
                    },
                )
                inv_scale = 1.0 / self._loss_scale
                out_dx = (d_in * inv_scale) if self._need_input_grad else None
                out_dp = (
                    (d_params * inv_scale)
                    if (self._has_params and self._need_param_grad)
                    else None
                )
                return out_dx, out_dp

        cls._cls = TcnnAutogradFn
        return cls._cls


def run_forward_with_grad(
    mod_handle: int,
    x_pad,
    params_cast,
    padded_out_dims: int,
    out_dtype: str,
    param_dtype: str,
    loss_scale: float,
    has_params: bool,
    need_input_grad: bool,
    need_param_grad: bool,
):
    _ensure_cuda_enabled()
    fn_cls = _TcnnFunction.get_cls()
    fn = fn_cls(
        mod_handle=mod_handle,
        padded_out_dims=padded_out_dims,
        out_dtype=out_dtype,
        param_dtype=param_dtype,
        loss_scale=loss_scale,
        has_params=has_params,
        need_input_grad=need_input_grad,
        need_param_grad=need_param_grad,
    )
    return fn(x_pad, params_cast)
'''


PY_MODULES_SRC = r'''"""High-level Jittor nn.Module wrappers matching NVIDIA tinycudann API."""

from __future__ import annotations

import gc
import json
import weakref

from ._lib import last_error, load_library
from ._ops import initialize_params_gpu, run_forward_with_grad, run_inference


def _precision_to_dtype(prec_int: int) -> str:
    return "float16" if prec_int == 1 else "float32"


def _dtype_to_precision(dtype) -> int:
    if dtype is None:
        return -1
    s = str(dtype).lower()
    if "16" in s or "half" in s:
        return 1
    if "32" in s or "float" in s:
        return 0
    raise ValueError(f"Unsupported tiny-cuda-nn dtype: {dtype!r} (expected float16 or float32)")


def _destroy_module_safe(handle: int) -> None:
    if handle:
        try:
            load_library().jtcnn_destroy_module(int(handle))
        except Exception:
            pass


def batch_size_granularity() -> int:
    return int(load_library().jtcnn_batch_size_granularity())


def preferred_precision() -> str:
    return _precision_to_dtype(int(load_library().jtcnn_preferred_precision()))


def free_temporary_memory() -> None:
    gc.collect()
    rc = int(load_library().jtcnn_free_temporary_memory())
    if rc != 0:
        raise RuntimeError(f"jtcnn_free_temporary_memory failed: {last_error()}")


def _make_base_module():
    import jittor as jt

    class _BaseTcnnModule(jt.nn.Module):
        def __init__(
            self,
            handle: int,
            n_input_dims: int,
            n_output_dims: int,
            seed: int = 1337,
            dtype=None,
            loss_scale: float | None = None,
        ):
            super().__init__()
            if not handle:
                raise RuntimeError(f"Failed to create tiny-cuda-nn module: {last_error()}")
            lib = load_library()
            self._handle = int(handle)
            self._finalizer = weakref.finalize(self, _destroy_module_safe, self._handle)

            self.n_input_dims = int(n_input_dims)
            self.n_output_dims = int(n_output_dims)
            self.padded_output_dims = int(lib.jtcnn_n_output_dims(self._handle))
            self.n_params = int(lib.jtcnn_n_params(self._handle))
            self._param_prec = int(lib.jtcnn_param_precision(self._handle))
            self._out_prec = int(lib.jtcnn_output_precision(self._handle))
            self.param_dtype = _precision_to_dtype(self._param_prec)
            self.output_dtype = _precision_to_dtype(self._out_prec)
            self.loss_scale = (
                float(loss_scale)
                if loss_scale is not None
                else float(lib.jtcnn_default_loss_scale(self._out_prec))
            )
            self._granularity = int(lib.jtcnn_batch_size_granularity())

            if self.n_params > 0:
                init_fp32 = initialize_params_gpu(self._handle, self.n_params, seed, 1.0)
                if dtype is not None and _dtype_to_precision(dtype) == 1:
                    self.params = jt.nn.Parameter(init_fp32.cast("float16"))
                else:
                    # Keep fp32 master parameters by default so Adam/SGD updates
                    # never underflow even when forward/backward compute in fp16.
                    self.params = jt.nn.Parameter(init_fp32)
            else:
                self.params = None

        def execute(self, x):
            import jittor as jt

            if x.ndim < 2 or int(x.shape[-1]) != self.n_input_dims:
                raise ValueError(
                    f"Expected input with trailing dim {self.n_input_dims}, got shape {tuple(x.shape)}"
                )
            lead_shape = tuple(int(d) for d in x.shape[:-1])
            batch_size = 1
            for d in lead_shape:
                batch_size *= d
            if batch_size == 0:
                return jt.zeros(lead_shape + (self.n_output_dims,), dtype=self.output_dtype)

            x_2d = x.reshape(batch_size, self.n_input_dims)
            if str(x_2d.dtype) != "float32":
                x_2d = x_2d.cast("float32")

            gran = self._granularity
            pad_b = (gran - (batch_size % gran)) % gran
            if pad_b > 0:
                pad_zeros = jt.zeros((pad_b, self.n_input_dims), dtype="float32")
                x_pad = jt.concat([x_2d, pad_zeros], dim=0)
            else:
                x_pad = x_2d

            has_params = self.n_params > 0 and self.params is not None
            if has_params:
                params_cast = (
                    self.params
                    if str(self.params.dtype) == self.param_dtype
                    else self.params.cast(self.param_dtype)
                )
            else:
                params_cast = jt.zeros((1,), dtype=self.param_dtype)

            need_x_grad = not x.is_stop_grad()
            need_p_grad = has_params and (not self.params.is_stop_grad())
            use_autograd = (not jt.flags.no_grad) and (need_x_grad or need_p_grad)

            if use_autograd:
                y_pad = run_forward_with_grad(
                    mod_handle=self._handle,
                    x_pad=x_pad,
                    params_cast=params_cast,
                    padded_out_dims=self.padded_output_dims,
                    out_dtype=self.output_dtype,
                    param_dtype=self.param_dtype,
                    loss_scale=self.loss_scale,
                    has_params=has_params,
                    need_input_grad=need_x_grad,
                    need_param_grad=need_p_grad,
                )
            else:
                y_pad = run_inference(
                    mod_handle=self._handle,
                    x_pad=x_pad,
                    params_cast=params_cast,
                    padded_out_dims=self.padded_output_dims,
                    out_dtype=self.output_dtype,
                    has_params=has_params,
                )

            y = y_pad[:batch_size, : self.n_output_dims]
            return y.reshape(lead_shape + (self.n_output_dims,))

    return _BaseTcnnModule


_BASE_CLS = None


def _get_base_cls():
    global _BASE_CLS
    if _BASE_CLS is None:
        _BASE_CLS = _make_base_module()
    return _BASE_CLS


def Encoding(
    n_input_dims: int,
    encoding_config: dict,
    seed: int = 1337,
    dtype=None,
    loss_scale: float | None = None,
):
    """Create a tiny-cuda-nn Encoding Jittor Module (HashGrid, Frequency, SH, ...)."""
    lib = load_library()
    enc_json = json.dumps(encoding_config).encode("utf-8")
    prec = _dtype_to_precision(dtype)
    handle = lib.jtcnn_create_encoding(int(n_input_dims), enc_json, int(prec))
    if not handle:
        raise RuntimeError(f"jtcnn_create_encoding failed: {last_error()}")
    n_out = int(lib.jtcnn_n_output_dims(handle))
    base = _get_base_cls()
    mod = base(
        handle=handle,
        n_input_dims=n_input_dims,
        n_output_dims=n_out,
        seed=seed,
        dtype=dtype,
        loss_scale=loss_scale,
    )
    mod.encoding_config = dict(encoding_config)
    return mod


def Network(
    n_input_dims: int,
    n_output_dims: int,
    network_config: dict,
    seed: int = 1337,
    dtype=None,
    loss_scale: float | None = None,
):
    """Create a tiny-cuda-nn Network Jittor Module (FullyFusedMLP, CutlassMLP)."""
    lib = load_library()
    net_json = json.dumps(network_config).encode("utf-8")
    handle = lib.jtcnn_create_network(int(n_input_dims), int(n_output_dims), net_json)
    if not handle:
        raise RuntimeError(f"jtcnn_create_network failed: {last_error()}")
    base = _get_base_cls()
    mod = base(
        handle=handle,
        n_input_dims=n_input_dims,
        n_output_dims=n_output_dims,
        seed=seed,
        dtype=dtype,
        loss_scale=loss_scale,
    )
    mod.network_config = dict(network_config)
    return mod


def NetworkWithInputEncoding(
    n_input_dims: int,
    n_output_dims: int,
    encoding_config: dict,
    network_config: dict,
    seed: int = 1337,
    dtype=None,
    loss_scale: float | None = None,
):
    """Create a fused tiny-cuda-nn Encoding + Network Jittor Module (e.g. Instant-NGP)."""
    lib = load_library()
    enc_json = json.dumps(encoding_config).encode("utf-8")
    net_json = json.dumps(network_config).encode("utf-8")
    handle = lib.jtcnn_create_network_with_input_encoding(
        int(n_input_dims), int(n_output_dims), enc_json, net_json
    )
    if not handle:
        raise RuntimeError(
            f"jtcnn_create_network_with_input_encoding failed: {last_error()}"
        )
    base = _get_base_cls()
    mod = base(
        handle=handle,
        n_input_dims=n_input_dims,
        n_output_dims=n_output_dims,
        seed=seed,
        dtype=dtype,
        loss_scale=loss_scale,
    )
    mod.encoding_config = dict(encoding_config)
    mod.network_config = dict(network_config)
    return mod
'''


PY_INIT_SRC = '''"""Precompiled pure C-ABI tiny-cuda-nn package for Jittor."""

from ._lib import (
    BUILT_ARCHS,
    CUDA_MAJOR,
    __version__,
    info,
    is_available,
    library_path,
    load_library,
)
from .modules import (
    Encoding,
    Network,
    NetworkWithInputEncoding,
    batch_size_granularity,
    free_temporary_memory,
    preferred_precision,
)

__all__ = [
    "BUILT_ARCHS",
    "CUDA_MAJOR",
    "Encoding",
    "Network",
    "NetworkWithInputEncoding",
    "__version__",
    "batch_size_granularity",
    "free_temporary_memory",
    "info",
    "is_available",
    "library_path",
    "load_library",
    "preferred_precision",
]
'''


# ---------------------------------------------------------------------------
# Build / packaging helpers
# ---------------------------------------------------------------------------

def detect_tcnn_version(tcnn_root: Path) -> str:
    cmake = tcnn_root / "CMakeLists.txt"
    if cmake.is_file():
        text = cmake.read_text(encoding="utf-8", errors="ignore")
        m = re.search(
            r"project\s*\([^)]*\bVERSION\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if m:
            ver = m.group(1)
            return ver if ver.count(".") >= 2 else f"{ver}.0"
    return "2.0.0"


def parse_archs(spec: str) -> tuple[int, ...]:
    vals: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v < 75:
            raise ValueError(f"tiny-cuda-nn precompiled wheel requires SM >= 75, got {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("Empty --archs list")
    return tuple(sorted(vals))


def _gencode_flags(archs: tuple[int, ...]) -> list[str]:
    flags: list[str] = []
    for sm in archs:
        flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
    top = max(archs)
    flags.extend(["-gencode", f"arch=compute_{top},code=compute_{top}"])
    return flags


def _find_cuda_driver_lib(extra_dirs: list[Path]) -> Path | None:
    candidates: list[Path] = []
    for d in extra_dirs:
        candidates.append(d / "libcuda.so.1")
        candidates.append(d / "stubs" / "libcuda.so")
    for sys_dir in (
        Path("/usr/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/local/cuda/lib64/stubs"),
    ):
        candidates.append(sys_dir / "libcuda.so.1")
        candidates.append(sys_dir / "libcuda.so")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _compile_one(cmd: list[str], label: str) -> tuple[str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Compilation failed for {label}:\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return label, time.monotonic() - t0


def compile_tcnn_so(
    tcnn_root: Path,
    build_dir: Path,
    nvcc_path: Path,
    cuda_includes: list[Path],
    cuda_libs: list[Path],
    ccbin: Path | None,
    archs: tuple[int, ...],
    tcnn_version: str,
    cuda_major: int,
    jobs: int,
    threads_per_nvcc: int,
) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = build_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    c_api_cpp = build_dir / "jtcnn_c_api.cpp"
    c_api_cpp.write_text(JTCNN_C_API_CPP, encoding="utf-8")

    min_arch = min(archs)
    include_dirs = [
        tcnn_root / "include",
        tcnn_root / "dependencies",
        tcnn_root / "dependencies" / "cutlass" / "include",
        tcnn_root / "dependencies" / "cutlass" / "tools" / "util" / "include",
        tcnn_root / "dependencies" / "fmt" / "include",
        *cuda_includes,
    ]
    inc_flags = [f"-I{d}" for d in include_dirs if d.is_dir()]

    host_cxx = str(ccbin) if ccbin is not None else (shutil.which("g++") or "g++")
    gencodes = _gencode_flags(archs)

    tasks: list[tuple[list[str], str, Path]] = []

    for rel in TCNN_CUDA_SOURCES:
        src = tcnn_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Expected tiny-cuda-nn source not found: {src}")
        obj = obj_dir / (src.stem + ".cu.o")
        cmd = [
            str(nvcc_path),
            "-c",
            str(src),
            "-o",
            str(obj),
            "-std=c++17",
            "--use_fast_math",
            "--extended-lambda",
            "--expt-relaxed-constexpr",
            f"-DTCNN_MIN_GPU_ARCH={min_arch}",
            "-Xcompiler=-fPIC,-O3,-Wno-float-conversion,-fno-strict-aliasing",
            "-Xcudafe=--diag_suppress=unrecognized_gcc_pragma",
            *gencodes,
            *inc_flags,
        ]
        if threads_per_nvcc > 1:
            cmd.append(f"--threads={threads_per_nvcc}")
        if ccbin is not None:
            cmd.append(f"-ccbin={ccbin}")
        tasks.append((cmd, rel, obj))

    for rel in FMT_CXX_SOURCES:
        src = tcnn_root / rel
        if not src.is_file():
            continue
        obj = obj_dir / ("fmt_" + src.stem + ".o")
        cmd = [
            host_cxx,
            "-c",
            str(src),
            "-o",
            str(obj),
            "-std=c++17",
            "-O3",
            "-fPIC",
            *inc_flags,
        ]
        tasks.append((cmd, rel, obj))

    c_api_obj = obj_dir / "jtcnn_c_api.o"
    c_api_cmd = [
        str(nvcc_path),
        "-c",
        str(c_api_cpp),
        "-o",
        str(c_api_obj),
        "-std=c++17",
        "-Xcompiler=-fPIC,-O3",
        f'-DJTCNN_VERSION_STR="{tcnn_version}"',
        f"-DTCNN_MIN_GPU_ARCH={min_arch}",
        *inc_flags,
    ]
    if ccbin is not None:
        c_api_cmd.append(f"-ccbin={ccbin}")
    tasks.append((c_api_cmd, "jtcnn_c_api.cpp", c_api_obj))

    t0 = time.monotonic()
    pending_tasks = [
        (cmd, label, obj)
        for cmd, label, obj in tasks
        if not (obj.is_file() and obj.stat().st_size > 0 and label != "jtcnn_c_api.cpp")
    ]
    objs: list[Path] = [
        obj
        for _, label, obj in tasks
        if obj.is_file() and obj.stat().st_size > 0 and label != "jtcnn_c_api.cpp"
    ]
    print(
        f"[build-tcnn] Compiling {len(pending_tasks)}/{len(tasks)} translation units "
        f"for SM {archs} (jobs={jobs}, min_arch={min_arch}) ...",
        flush=True,
    )
    if pending_tasks:
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            futs = {
                pool.submit(_compile_one, cmd, label): (label, obj)
                for cmd, label, obj in pending_tasks
            }
            done = 0
            for fut in as_completed(futs):
                label, obj = futs[fut]
                _, dt = fut.result()
                done += 1
                objs.append(obj)
                print(
                    f"[build-tcnn] [{done}/{len(pending_tasks)}] {label} ({dt:.1f}s)",
                    flush=True,
                )

    so_path = build_dir / "libjittor_tcnn.so"
    link_cmd = [
        str(nvcc_path),
        "-shared",
        "--compiler-options=-fPIC",
        "-Xlinker",
        "-soname,libjittor_tcnn.so",
        "-o",
        str(so_path),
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
        link_cmd.extend(["-Xlinker", f"-l:libcudart.so.{cuda_major}"])

    driver_lib = _find_cuda_driver_lib(cuda_libs)
    if driver_lib is not None:
        link_cmd.append(f"-L{driver_lib.parent}")
        link_cmd.extend(["-Xlinker", f"-l:{driver_lib.name}"])
    else:
        link_cmd.extend(["-Xlinker", "-lcuda"])

    print(f"[build-tcnn] Linking {so_path.name} ...", flush=True)
    proc = subprocess.run(link_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc link failed:\n{proc.stdout}\n{proc.stderr}")
    elapsed = time.monotonic() - t0
    print(
        f"[build-tcnn] Built {so_path} ({so_path.stat().st_size / (1024 * 1024):.1f} MiB) "
        f"in {elapsed:.1f}s",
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


def _make_python_files(
    tcnn_version: str,
    cuda_major: int,
    archs: tuple[int, ...],
) -> dict[str, bytes]:
    return {
        "tcnn_jittor/__init__.py": PY_INIT_SRC.encode("utf-8"),
        "tcnn_jittor/_lib.py": PY_LIB_TEMPLATE.format(
            tcnn_version=tcnn_version,
            cuda_major=cuda_major,
            built_archs=archs,
        ).encode("utf-8"),
        "tcnn_jittor/_ops.py": PY_OPS_SRC.encode("utf-8"),
        "tcnn_jittor/modules.py": PY_MODULES_SRC.encode("utf-8"),
    }


def package_tcnn_wheel(
    so_path: Path,
    output_dir: Path,
    tcnn_version: str,
    cuda_major: int = 12,
    archs: tuple[int, ...] = (80, 86, 89, 90),
    arch: str = "x86_64",
) -> Path:
    dist_name = f"jittor-tcnn-cu{cuda_major}"
    dist_norm = f"jittor_tcnn_cu{cuda_major}"
    plat_tag = _wheel_platform_tag(arch)
    wheel_path = output_dir / f"{dist_norm}-{tcnn_version}-py3-none-{plat_tag}.whl"
    dist_info = f"{dist_norm}-{tcnn_version}.dist-info"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = "\n".join(
        [
            "Metadata-Version: 2.1",
            f"Name: {dist_name}",
            f"Version: {tcnn_version}",
            f"Summary: Precompiled pure C-ABI tiny-cuda-nn {tcnn_version} (CUDA {cuda_major}) wheel for Jittor",
            "Requires-Python: >=3.9",
            "License: BSD-3-Clause",
            "",
        ]
    ).encode("utf-8")

    wheel_meta = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: jittor-build-tcnn-wheel",
            "Root-Is-Purelib: false",
            f"Tag: py3-none-{plat_tag}",
            "",
        ]
    ).encode("utf-8")

    py_files = _make_python_files(tcnn_version, cuda_major, archs)
    so_bytes = so_path.read_bytes()

    records: list[str] = []
    with zipfile.ZipFile(
        wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for arcname, data in sorted(py_files.items()):
            zf.writestr(_zip_info(arcname, 0o644), data)
            records.append(_record_entry(arcname, data))

        so_arc = "tcnn_jittor/lib/libjittor_tcnn.so"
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
        zf.writestr(
            _zip_info(record_name, 0o644), ("\n".join(records) + "\n").encode("utf-8")
        )

    return wheel_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tcnn-root",
        required=True,
        type=Path,
        help="Path to NVlabs/tiny-cuda-nn checkout (with dependencies/cutlass & fmt).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where the wheel is written.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional persistent build/object cache directory.",
    )
    parser.add_argument(
        "--nvcc-path",
        type=Path,
        default=None,
        help="Path to nvcc (defaults to PATH nvcc).",
    )
    parser.add_argument(
        "--cuda-include",
        action="append",
        type=Path,
        default=[],
        help="Extra CUDA include directory (repeatable).",
    )
    parser.add_argument(
        "--cuda-lib",
        action="append",
        type=Path,
        default=[],
        help="Extra CUDA library directory containing libcudart.so.<MAJOR>.",
    )
    parser.add_argument(
        "--ccbin",
        type=Path,
        default=None,
        help="Host C++ compiler passed to nvcc -ccbin.",
    )
    parser.add_argument("--cuda-major", type=int, default=12)
    parser.add_argument(
        "--archs",
        default="80,86,89,90",
        help="Comma-separated CUDA SM architectures (default: 80,86,89,90 + compute_90 PTX).",
    )
    parser.add_argument("--version", default=None)
    parser.add_argument(
        "--arch", default=platform.machine(), choices=("x86_64", "aarch64")
    )
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 8, 16))
    parser.add_argument("--threads-per-nvcc", type=int, default=1)
    args = parser.parse_args(argv)

    nvcc = args.nvcc_path or Path(shutil.which("nvcc") or "")
    if not nvcc or not nvcc.is_file():
        print("Error: nvcc not found; pass --nvcc-path", file=sys.stderr)
        return 2

    tcnn_version = args.version or detect_tcnn_version(args.tcnn_root)
    archs = parse_archs(args.archs)

    if args.build_dir is not None:
        so_path = compile_tcnn_so(
            args.tcnn_root,
            args.build_dir,
            nvcc,
            args.cuda_include,
            args.cuda_lib,
            args.ccbin,
            archs,
            tcnn_version,
            args.cuda_major,
            args.jobs,
            args.threads_per_nvcc,
        )
        whl = package_tcnn_wheel(
            so_path, args.output_dir, tcnn_version, args.cuda_major, archs, args.arch
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            so_path = compile_tcnn_so(
                args.tcnn_root,
                Path(tmp),
                nvcc,
                args.cuda_include,
                args.cuda_lib,
                args.ccbin,
                archs,
                tcnn_version,
                args.cuda_major,
                args.jobs,
                args.threads_per_nvcc,
            )
            whl = package_tcnn_wheel(
                so_path, args.output_dir, tcnn_version, args.cuda_major, archs, args.arch
            )

    print(f"Built wheel: {whl} ({whl.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"  sha256: {_sha256_file(whl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
