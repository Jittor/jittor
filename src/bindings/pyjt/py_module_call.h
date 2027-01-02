#pragma once

#include <Python.h>
#include "core/common.h"
#include "type/nano_string.h"

namespace jittor {

// A torch-frontend module call, native (`jittor/compat/torch/nn_frontend.py`).
//
// Every `module(...)` of a model running on the torch frontend entered a
// Python `tensor_frontend` scope -- frontend type, precision tiers, placement
// from the first tensor argument, autograd policy -- and then went through
// `Module.__call__`, the frontend's `_dispatch_call` and its bookkeeping
// before reaching `forward`: five frames and a dozen attribute reads, about a
// fifth of the host time of an eager Qwen3 decode token, 426 module calls of
// it. This enters the same scope natively and, when nothing on the way would
// act -- no hooks, not the outermost call, parameters already published, no
// FSDP state, no pipelining -- calls the frontend's `_dispatch_module_call`
// directly. Anything else takes the native module's own `__call__`, as before.

// The Python pieces the fast path stands in for, once per install:
// `module_cls` (the native Module, whose `_call_depth` says whether a call is
// outermost), `dispatch_call` (the frontend's `_dispatch_call`, which a type
// must still have for the shortcut to be the same call), `dispatch_module_call`,
// `published` (ids of modules whose parameters are already registered),
// `pipeline` (its "threshold" > 0 turns the shortcut off), `device_context`
// (the active `with torch.device(...)`, or None) and `slow` (the Python
// `module_call`, for a call whose placement this does not resolve).
//
// `dispatch_parts` lets the shortcut run `_dispatch_module_call` itself:
// "prefer_forward" (`_prefer_forward`), "standard_rms_norm", and, for the
// bias-free `nn.Linear` it computes directly, "linear_execute" (the native
// `Linear.execute`) and "matmul_kernel" (the cuBLAS relay the dispatcher must
// pick for it). Without the first two the shortcut calls
// `dispatch_module_call` as before.
// "rms_selector_state" optionally identifies the live Python dispatch owners
// for registered FP16/FP32 inference providers. Overrides, BF16 operand order,
// module hooks and gradient-enabled calls keep their Python-owned behavior.
// @pyjt(_module_call_bind)
void module_call_bind(PyObject* module_cls, PyObject* dispatch_call,
                      PyObject* dispatch_module_call, PyObject* published,
                      PyObject* pipeline, PyObject* device_context, PyObject* slow,
                      PyObject* dispatch_parts);

// Use functional Linear while discovering or applying a StepCapture layout.
// @pyjt(_set_parallel_linear_scope)
bool set_parallel_linear_scope(bool enabled);

// ROCm Linear through the same registry and guards as native module calls.
// @pyjt(_rocm_linear_inference)
PyObject* rocm_linear_inference_forward(PyObject* x, PyObject* weight, PyObject* bias);

// Dense signed INT8 GEMM with the registered ROCm provider.
// @pyjt(_rocm_int_mm)
PyObject* rocm_int8_matmul_forward(PyObject* x, PyObject* weight);

// @pyjt(_module_call)
PyObject* module_call_native(PyObject* module, PyObject* args, PyObject* kwargs);

// Direct METH_FASTCALL | METH_KEYWORDS descriptor for `Module.__call__`
// avoiding Python `*args, **kwargs` tuple/dict allocation on every call.
// @pyjt(_make_fast_module_call)
PyObject* make_fast_module_call(PyObject* module_cls, PyObject* fallback);

// Toggle fast-call bypass when global hooks or module replay regions are active.
// @pyjt(_set_module_call_bypass)
void set_module_call_bypass(bool bypass);

// @pyjt(_try_inplace_activation)
PyObject* try_inplace_activation(PyObject* x, bool relu);

// @pyjt(_try_inplace_hard_activation)
PyObject* try_inplace_hard_activation(PyObject* x, bool swish);

// Shared internal helpers for fast functional linear dispatch.
bool is_parallel_linear_scope_active();

// The bias-taking cuBLAS constructor only accepts FP32 products.
inline bool use_cublas_training_bias(NanoString dtype, int64 rows, int64 cin, int64 cout) {
    return dtype == ns_float32 && rows >= 64 && rows <= 512 && cin >= 512 && cout >= 512;
}

// The inference group norm of a dense [N, H, W, C] `source` with activation
// `act` ("" for none) applied in its last pass, as the NCHW view of its
// storage -- what `group_norm_cuda._group_norm_nhwc`'s `build(act)` makes. None
// for an activation it has no pass for. The offer an inference `nn.GroupNorm`
// leaves for the activation after it (see py_module_call.cc).
// @pyjt(_group_norm_nhwc_build)
PyObject* group_norm_nhwc_build(PyObject* source, PyObject* weight, PyObject* bias,
                                int64 groups, double eps, const string& act);

// Inference cuBLASLt linear + bias + fused epilogue activation ("relu" or
// "gelu_tanh"), matching `lt_linear_cuda._build_act`. Used as the offer left
// by `linear_with_bias_inference` for a following `nn.ReLU` / `F.relu` /
// `F.gelu(..., approximate='tanh')`.
// @pyjt(_lt_linear_act_build)
PyObject* lt_linear_act_build(PyObject* x, PyObject* weight, PyObject* bias,
                              int64 rows, int64 cin, int64 cout,
                              bool half, bool capture, const string& act);

// Planning-time FusionRole::kEpilogueFusible consumer for CUDA cuBLASLt linear +
// activation ("relu" or "gelu_tanh"). Returns None on decline (never raises).
// @pyjt(_try_cuda_linear_epilogue_consumer)
PyObject* try_cuda_linear_epilogue_consumer_py(PyObject* x, const string& act);

// The ROCm provider's inference source, with its optional SiLU, using the
// same source builder and dense-input adaptation as its Python CodeOp.
// @pyjt(_group_norm_rocm_build)
PyObject* group_norm_rocm_build(PyObject* source, PyObject* weight, PyObject* bias, int64 groups, double eps, const string& act);

// Native C++ ACL fast paths shared between torch-frontend `Module.__call__`
// and native `jittor.nn` functionals. Each returns `None` on decline (never
// raises) and enforces live registry-epoch, monkeypatch, placement, dtype,
// Ascend310*, AMP, and autograd/hook invariants.
// @pyjt(_acl_fast_linear)
PyObject* acl_fast_linear(PyObject* x, PyObject* weight, PyObject* bias);

// @pyjt(_acl_eager_linear)
PyObject* acl_eager_linear_py(PyObject* x, PyObject* weight, PyObject* bias, bool allow_hf32);

// @pyjt(_acl_fast_conv2d)
PyObject* acl_fast_conv2d(PyObject* x, PyObject* weight, PyObject* bias,
                          PyObject* stride, PyObject* padding,
                          PyObject* dilation, int64 groups);

// @pyjt(_acl_fast_layer_norm)
PyObject* acl_fast_layer_norm(PyObject* x, PyObject* normalized_shape,
                              PyObject* weight, PyObject* bias, double eps);

// @pyjt(_acl_copy_h2d_async)
PyObject* acl_copy_h2d_async_py(PyObject* dst, PyObject* src, int64 dst_byte_offset);

// @pyjt(_acl_copy_d2h_async)
PyObject* acl_copy_d2h_async_py(PyObject* src);

// Internal hooks invoked by py_module_call.cc and functional C++ dispatchers on ACL backend.
PyObject* acl_linear_module_fast(PyObject* dict, PyObject* x);
PyObject* acl_conv2d_module_fast(PyObject* dict, PyObject* x);
PyObject* acl_layer_norm_module_fast(PyObject* dict, PyObject* x);
PyObject* acl_functional_conv2d_fast(PyObject* x, PyObject* weight, PyObject* bias,
                                     PyObject* stride, PyObject* padding,
                                     PyObject* dilation, int64 groups);
PyObject* acl_functional_layer_norm_fast(PyObject* x, int64 hidden,
                                         PyObject* weight, PyObject* bias, double eps);
bool module_call_in_parallel_linear_scope();

// Configures built-in Conv1d/Conv2d C++ dispatch metadata from compat install.
// @pyjt(_configure_compat_conv_fast)
void configure_compat_conv_fast(PyObject* conv1d_exec, PyObject* conv2d_allowed,
                                PyObject* conv1d_width_impl);

// Configures ConvTranspose2d C++ inference fast-path metadata from compat install.
// @pyjt(_configure_compat_conv_transpose2d_fast)
void configure_compat_conv_transpose2d_fast(PyObject* state);

} // namespace jittor
