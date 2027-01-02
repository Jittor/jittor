// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <Python.h>
#include <cstdint>
#include "core/common.h"

namespace jittor {

// Zero-SIOF backend hook table for CUDA module fast-dispatch paths.
// The global instance in py_module_call_hooks.cc is aggregate zero-initialized
// into .bss and populated by backends/cuda/ops/ via .init_array when CUDA ops
// are linked. Non-CUDA builds (CPU-only, ROCm, ACL, CoreX) leave all slots
// null and fall through cleanly.
struct CudaModuleCallHooks {
    // Lifecycle and configuration bindings.
    void (*on_bind)(PyObject* dispatch_parts);
    void (*configure_conv_fast)(PyObject* conv2d_allowed, PyObject* conv1d_width_impl);
    void (*configure_conv_transpose2d_fast)(PyObject* state);

    // Linear / cuBLASLt / epilogue dispatch.
    PyObject* (*linear_module_product)(PyObject* module, PyObject* x);
    PyObject* (*build_lt_linear_inference_shared)(PyObject* x, PyObject* weight, PyObject* bias,
                                                  PyObject* header, PyObject* source_fn);
    PyObject* (*try_build_lt_linear_epilogue_consumer)(PyObject* x, const char* act,
                                                       int unary_op_id, PyObject* frontend_type);
    PyObject* (*lt_linear_act_build)(PyObject* x, PyObject* weight, PyObject* bias,
                                     int64 rows, int64 cin, int64 cout,
                                     bool half, bool capture, const string& act);

    // Conv1d / Conv2d / ConvTranspose2d dispatch.
    PyObject* (*conv2d_inference)(PyObject* module, PyObject* dict, PyObject* x);
    PyObject* (*conv2d_training)(PyObject* module, PyObject* dict, PyObject* x);
    PyObject* (*conv1d_dispatch)(PyObject* module, PyObject* dict, PyObject* x);
    PyObject* (*conv_transpose2d_inference)(PyObject* module, PyObject* dict, PyObject* x);

    // RMSNorm / post-norm residual / sandwich fusion dispatch.
    void (*maybe_fuse_post_norm_residual)(PyObject* x);
    PyObject* (*rms_norm_inference)(PyObject* dict, PyObject* x);

    // LayerNorm / Residual+LayerNorm / GroupNorm NHWC dispatch.
    PyObject* (*layer_norm_inference)(PyObject* dict, PyObject* x);
    PyObject* (*group_norm_inference)(PyObject* dict, PyObject* x);
    PyObject* (*group_norm_nhwc_build)(PyObject* source, PyObject* weight, PyObject* bias,
                                       int64 groups, double eps, const string& act);

    // Activation / GatedMLP / Fused GELU / GRN dispatch.
    PyObject* (*build_gelu_activation)(PyObject* name, PyObject* kw, PyObject* x);
    PyObject* (*try_fast_silu)(PyObject* x);
    PyObject* (*try_fast_hard_act)(PyObject* x, bool swish);
    PyObject* (*fused_gelu_module_inference)(PyObject* module, PyObject* dict, PyObject* x,
                                             uint8_t* kind_cache);
    PyObject* (*grn_module_inference)(PyObject* module, PyObject* dict, PyObject* x,
                                      uint8_t* kind_cache);
    PyObject* (*gated_mlp_inference)(PyObject* module, PyObject* dict, PyObject* x,
                                     uint8_t* kind_cache);
    void (*maybe_record_gated_mlp_discovery)(PyObject* module, PyObject* x,
                                             uint8_t* kind_cache);
};

EXTERN_LIB void register_cuda_module_call_hooks(const CudaModuleCallHooks& hooks);
EXTERN_LIB const CudaModuleCallHooks& cuda_module_call_hooks();

// Backend-agnostic module metadata helpers exposed by py_module_call.cc for
// backend dispatchers without leaking TypeInfo internals.
bool module_call_is_plain_linear_type(PyObject* mod);
bool module_call_dict_has_hooks_or_fsdp(PyObject* dict);
bool module_call_rms_selector_ok();

} // namespace jittor
