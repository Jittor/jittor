// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Shared helpers and internal TU declarations for CUDA module fast-dispatch
// units under backends/cuda/ops/cuda_module_*_dispatch.cc.
#pragma once

#if defined(IS_CUDA) && !defined(IS_COREX)

#include <Python.h>
#include <algorithm>
#include <cstdint>
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_module_call_hooks.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/var_holder.h"
#include "ops/binary_op.h"
#include "ops/layout_propagation.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/device_state.h"

namespace jittor {
namespace cuda_module_dispatch {

inline void assign_ref(PyObject*& slot, PyObject* value) {
    Py_XINCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

inline PyObject* interned(PyObject*& slot, const char* text) {
    if (!slot) slot = PyUnicode_InternFromString(text);
    return slot;
}

inline PyObject* name_weight() {
    static PyObject* key = nullptr;
    return interned(key, "weight");
}

inline PyObject* name_bias() {
    static PyObject* key = nullptr;
    return interned(key, "bias");
}

inline PyObject* name_forward() {
    static PyObject* key = nullptr;
    return interned(key, "forward");
}

inline PyObject* name_execute() {
    static PyObject* key = nullptr;
    return interned(key, "execute");
}

inline PyObject* bind_part(PyObject* dispatch_parts, PyObject*& slot, const char* key) {
    PyObject* value = dispatch_parts && PyDict_Check(dispatch_parts)
        ? PyDict_GetItemString(dispatch_parts, key) : nullptr;
    assign_ref(slot, value == Py_None ? nullptr : value);
    return slot;
}

inline bool is_var(PyObject* value) {
    return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

inline bool var_on_cuda_or_ambient(const Var* v) {
    if (!v || accelerator_backend_id() != BackendId::Cuda) return false;
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Cuda;
    auto ambient = current_tensor_placement();
    if (ambient.explicit_backend)
        return ambient.device.backend == BackendId::Cuda;
    return runtime_flag_use_cuda() != 0;
}

inline bool is_fast_norm_dtype(NanoString dt) {
    return dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16;
}

inline bool has_any_dict_attr(PyObject* obj, PyObject*& key_cache, const char* name) {
    PyObject** dp = _PyObject_GetDictPtr(obj);
    if (!dp || !*dp || PyDict_GET_SIZE(*dp) == 0) return false;
    if (!key_cache) key_cache = PyUnicode_InternFromString(name);
    PyObject* v = PyDict_GetItem(*dp, key_cache);
    return v != nullptr && v != Py_None;
}

inline bool has_op_dispatch_attr(PyObject* obj) {
    if (!obj || obj == Py_None) return false;
    static PyObject* k_op_dispatch = nullptr;
    return has_any_dict_attr(obj, k_op_dispatch, "_jt_op_dispatch");
}

inline VarPtr channels_last_source(Var* v) {
    if (v->shape.size() != 4 || v->is_contiguous() || v->storage_offset_bytes) return nullptr;
    int64 c = v->shape[1], h = v->shape[2], w = v->shape[3];
    if (std::min(c, std::min(h, w)) <= 1) return nullptr;
    const auto& st = v->storage_strides;
    if (st.size() != 4 || st[0] != h * w * c || st[1] != 1 || st[2] != w * c || st[3] != c)
        return nullptr;
    return storage_view_transpose(v, {0, 2, 3, 1});
}

inline PyObject* wrap_like_input(PyObject* x, VarPtr&& value) {
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    return to_py_object<VarHolder*>(new VarHolder(move(value)));
}

inline PyObject* lookup_module_attr_wrapped(const char* mod_name, const char* attr_name) {
    PyObject* modules = PyImport_GetModuleDict();
    if (!modules) return nullptr;
    PyObject* mod = PyDict_GetItemString(modules, mod_name);
    if (!mod) return nullptr;
    PyObject* raw_fn = PyObject_GetAttrString(mod, attr_name);
    if (!raw_fn) { PyErr_Clear(); return nullptr; }
    PyObjHolder fn(raw_fn);
    PyObject* raw_wrapped = PyObject_GetAttrString(fn.obj, "__wrapped__");
    if (!raw_wrapped) { PyErr_Clear(); return nullptr; }
    return raw_wrapped;
}

inline Op* pending_binary(Var* value, NanoString operation) {
    auto* op = value->is_finished() ? nullptr : value->input();
    return op && op->is_op(op_ids::binary()) && op->ns == operation
        && op->_inputs.size() == 2 ? op : nullptr;
}

inline Var* scalar_bound(Var* bound) {
    while (auto* op = bound->is_finished() ? nullptr : bound->input()) {
        if (!op->is_op(op_ids::broadcast_to()) || op->_inputs.size() != 1) break;
        bound = op->input(0);
    }
    return bound->num == 1 ? bound : nullptr;
}

struct CudaSoleCache {
    uint64_t epoch = 0;
    PyObject* impl = nullptr;
    bool ok = false;
    bool check(const char* op, PyObject* expected) {
        uint64_t cur = kernel_registry_epoch();
        if (epoch != cur || impl != expected) {
            epoch = cur;
            impl = expected;
            ok = kernel_cuda_sole_candidate(op, expected);
        }
        return ok;
    }
};

// Cross-TU declarations among cuda_module_*_dispatch.cc:
// Linear & cuBLASLt
bool linear_dispatch_active(PyObject* x, PyObject* weight, PyObject* bias);
bool linear_operands_current(PyObject* module, PyObject* weight, PyObject* bias);
bool standard_linear_bindings(PyObject* module, PyObject* x, PyObject* weight, PyObject* bias);
void bind_lt_linear_dispatch(PyObject* dispatch_parts);
bool lt_linear_ready();
PyObject* biased_linear_inference(PyObject* module, PyObject* x, PyObject* weight, PyObject* bias);
PyObject* build_lt_linear_inference_shared(PyObject* x, PyObject* weight, PyObject* bias,
                                           PyObject* header, PyObject* source_fn);
PyObject* try_build_lt_linear_epilogue_consumer(PyObject* x, const char* act,
                                                int unary_op_id, PyObject* frontend_type);
PyObject* lt_linear_act_build(PyObject* x, PyObject* weight, PyObject* bias,
                              int64 rows, int64 cin, int64 cout,
                              bool half, bool capture, const string& act);

// Conv & ConvTranspose2d
bool conv_attrs_canonical(PyObject* module, bool is_conv1d);
void bind_conv_dispatch(PyObject* dispatch_parts);
void configure_conv_fast(PyObject* conv2d_allowed, PyObject* conv1d_width_impl);
PyObject* conv2d_inference(PyObject* module, PyObject* dict, PyObject* x);
PyObject* conv2d_training(PyObject* module, PyObject* dict, PyObject* x);
PyObject* conv1d_dispatch(PyObject* module, PyObject* dict, PyObject* x);
void configure_conv_transpose2d_fast(PyObject* state);
PyObject* conv_transpose2d_inference(PyObject* module, PyObject* dict, PyObject* x);

// RMSNorm
void bind_rms_norm_dispatch(PyObject* dispatch_parts);
void maybe_fuse_post_norm_residual(PyObject* x);
PyObject* rms_norm_inference(PyObject* dict, PyObject* x);

// LayerNorm & GroupNorm
void bind_norm_dispatch(PyObject* dispatch_parts);
PyObject* layer_norm_inference(PyObject* dict, PyObject* x);
PyObject* group_norm_inference(PyObject* dict, PyObject* x);
PyObject* group_norm_nhwc_build(PyObject* source, PyObject* weight, PyObject* bias,
                                int64 groups, double eps, const string& act);

// Activation / GatedMLP / Fused GELU / GRN
void bind_mlp_act_dispatch(PyObject* dispatch_parts);
bool gelu_cuda_epilogue_override_ok();
PyObject* build_gelu_activation(PyObject* name, PyObject* kw, PyObject* x);
PyObject* try_fast_silu(PyObject* x);
PyObject* try_fast_hard_act(PyObject* x, bool swish);
PyObject* fused_gelu_module_inference(PyObject* module, PyObject* dict, PyObject* x,
                                      uint8_t* kind_cache);
PyObject* grn_module_inference(PyObject* module, PyObject* dict, PyObject* x,
                               uint8_t* kind_cache);
PyObject* gated_mlp_inference(PyObject* module, PyObject* dict, PyObject* x,
                              uint8_t* kind_cache);
void maybe_record_gated_mlp_discovery(PyObject* module, PyObject* x,
                                      uint8_t* kind_cache);

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
