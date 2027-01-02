// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_rocm_fast_hooks.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "bindings/pyjt/py_serving_ops.h"

namespace jittor {
namespace {

RocmFastHooks g_rocm_fast_hooks = {};

} // namespace

void register_rocm_fast_hooks(const RocmFastHooks& hooks) {
    g_rocm_fast_hooks = hooks;
}

const RocmFastHooks& rocm_fast_hooks() {
    return g_rocm_fast_hooks;
}

std::atomic<RocmDevicePropertiesFn> g_rocm_device_properties_hook{nullptr};

void register_rocm_device_properties_hook(RocmDevicePropertiesFn fn) {
    g_rocm_device_properties_hook.store(fn, std::memory_order_release);
}

PyObject* rocm_eager_factory(PyObject* reference_or_shape, PyObject* tensor_type,
                             const char* dtype_name, int device, int fill) {
    if (g_rocm_fast_hooks.eager_factory)
        return g_rocm_fast_hooks.eager_factory(reference_or_shape, tensor_type, dtype_name, device, fill);
    Py_RETURN_NONE;
}

void bind_rocm_eager_launchers(PyObject* capsule) {
    if (g_rocm_fast_hooks.bind_eager_launchers)
        g_rocm_fast_hooks.bind_eager_launchers(capsule);
}

PyObject* rocm_eager_gelu(PyObject* input, bool tanh) {
    if (g_rocm_fast_hooks.eager_gelu)
        return g_rocm_fast_hooks.eager_gelu(input, tanh);
    Py_RETURN_NONE;
}

PyObject* rocm_eager_softmax(PyObject* input, int64 dim, bool zero_neg_inf) {
    if (g_rocm_fast_hooks.eager_softmax)
        return g_rocm_fast_hooks.eager_softmax(input, dim, zero_neg_inf);
    Py_RETURN_NONE;
}

PyObject* rocm_eager_layer_norm(PyObject* input, NanoVector normalized, PyObject* weight,
                                PyObject* bias, double eps) {
    if (g_rocm_fast_hooks.eager_layer_norm)
        return g_rocm_fast_hooks.eager_layer_norm(input, normalized, weight, bias, eps);
    Py_RETURN_NONE;
}

PyObject* rocm_eager_gather(PyObject* x, int64 dim, PyObject* index) {
    if (g_rocm_fast_hooks.eager_gather)
        return g_rocm_fast_hooks.eager_gather(x, dim, index);
    Py_RETURN_NONE;
}

PyObject* rocm_eager_scatter_inplace(PyObject* x, int64 dim, PyObject* index,
                                     PyObject* src, bool add) {
    if (g_rocm_fast_hooks.eager_scatter_inplace)
        return g_rocm_fast_hooks.eager_scatter_inplace(x, dim, index, src, add);
    Py_RETURN_NONE;
}

PyObject* try_eager_rocm_clone_tensor(PyObject* source) {
    if (g_rocm_fast_hooks.try_eager_clone_tensor)
        return g_rocm_fast_hooks.try_eager_clone_tensor(source);
    Py_RETURN_NONE;
}

PyObject* bind_rocm_clone(PyObject* tensor_type, PyObject* fallback) {
    if (g_rocm_fast_hooks.bind_clone)
        return g_rocm_fast_hooks.bind_clone(tensor_type, fallback);
    Py_RETURN_NONE;
}

PyObject* bind_rocm_silu_provider(PyObject* fallback, PyObject* checks, PyObject* types,
                                  PyObject* tracing, PyObject* header, PyObject* source) {
    if (g_rocm_fast_hooks.bind_silu_provider)
        return g_rocm_fast_hooks.bind_silu_provider(fallback, checks, types, tracing, header, source);
    Py_RETURN_NONE;
}

void rocm_join_bind(PyObject* state) {
    if (g_rocm_fast_hooks.join_bind)
        g_rocm_fast_hooks.join_bind(state);
}

void scatter_add_bind(PyObject* bindings, PyObject* types, PyObject* setitem_owner) {
    if (g_rocm_fast_hooks.scatter_add_bind)
        g_rocm_fast_hooks.scatter_add_bind(bindings, types, setitem_owner);
}

PyObject* jt_scatter_add_update(PyObject* self, PyObject* dim, PyObject* index, PyObject* src) {
    if (g_rocm_fast_hooks.scatter_add_update)
        return g_rocm_fast_hooks.scatter_add_update(self, dim, index, src);
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

void clamp_tensor_bind(PyObject* bindings, PyObject* types) {
    if (g_rocm_fast_hooks.clamp_tensor_bind)
        g_rocm_fast_hooks.clamp_tensor_bind(bindings, types);
}

void backend_eager_gather_bind(PyObject* bindings, PyObject* owner) {
    if (g_rocm_fast_hooks.gather_registry_bind)
        g_rocm_fast_hooks.gather_registry_bind(bindings, owner);
}

PyObject* try_backend_eager_gather(PyObject* self, PyObject* dim,
                                   PyObject* index, PyObject* frontend) {
    if (g_rocm_fast_hooks.try_gather_dispatch)
        return g_rocm_fast_hooks.try_gather_dispatch(self, dim, index, frontend);
    return nullptr;
}

namespace compat_fast_detail {

PyObject* try_rocm_join(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                        int64 dim, NanoString dtype, bool& direct) {
    if (g_rocm_fast_hooks.try_join)
        return g_rocm_fast_hooks.try_join(items, count, vars, dim, dtype, direct);
    return nullptr;
}

int rocm_clamp_tensor_admitted(PyObject* self, Var* x) {
    if (g_rocm_fast_hooks.clamp_tensor_admitted)
        return g_rocm_fast_hooks.clamp_tensor_admitted(self, x);
    return 0;
}

PyObject* try_rocm_fast_gelu(PyObject* x, Var* var, NanoString own, bool low) {
    if (g_rocm_fast_hooks.try_fast_gelu)
        return g_rocm_fast_hooks.try_fast_gelu(x, var, own, low);
    return nullptr;
}

bool try_defer_rocm_basic_setitem(PyObject* self, PyObject* value) {
    if (g_rocm_fast_hooks.try_defer_basic_setitem)
        return g_rocm_fast_hooks.try_defer_basic_setitem(self, value);
    return false;
}

} // namespace compat_fast_detail
} // namespace jittor
