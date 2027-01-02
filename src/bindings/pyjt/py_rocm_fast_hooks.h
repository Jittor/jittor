// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <Python.h>
#include <atomic>
#include "core/common.h"
#include "core/var_holder.h"

namespace jittor {

struct RocmFastHooks {
    PyObject* (*eager_factory)(PyObject* reference_or_shape, PyObject* tensor_type,
                               const char* dtype_name, int device, int fill);
    void (*bind_eager_launchers)(PyObject* capsule);
    PyObject* (*eager_gelu)(PyObject* input, bool tanh);
    PyObject* (*eager_softmax)(PyObject* input, int64 dim, bool zero_neg_inf);
    PyObject* (*eager_layer_norm)(PyObject* input, NanoVector normalized, PyObject* weight,
                                  PyObject* bias, double eps);
    PyObject* (*eager_gather)(PyObject* x, int64 dim, PyObject* index);
    PyObject* (*eager_scatter_inplace)(PyObject* x, int64 dim, PyObject* index,
                                       PyObject* src, bool add);
    PyObject* (*try_eager_clone_tensor)(PyObject* source);
    PyObject* (*bind_clone)(PyObject* tensor_type, PyObject* fallback);
    PyObject* (*bind_silu_provider)(PyObject* fallback, PyObject* checks, PyObject* types,
                                    PyObject* tracing, PyObject* header, PyObject* source);
    void (*join_bind)(PyObject* state);
    PyObject* (*try_join)(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                          int64 dim, NanoString dtype, bool& direct);
    void (*scatter_add_bind)(PyObject* bindings, PyObject* types, PyObject* setitem_owner);
    PyObject* (*scatter_add_update)(PyObject* self, PyObject* dim, PyObject* index, PyObject* src);
    void (*clamp_tensor_bind)(PyObject* bindings, PyObject* types);
    int (*clamp_tensor_admitted)(PyObject* self, Var* x);
    PyObject* (*try_fast_gelu)(PyObject* x, Var* var, NanoString own, bool low);
    bool (*try_defer_basic_setitem)(PyObject* self, PyObject* value);
    void (*gather_registry_bind)(PyObject* bindings, PyObject* owner);
    PyObject* (*try_gather_dispatch)(PyObject* self, PyObject* dim,
                                     PyObject* index, PyObject* frontend);
};

EXTERN_LIB void register_rocm_fast_hooks(const RocmFastHooks& hooks);
EXTERN_LIB const RocmFastHooks& rocm_fast_hooks();

using RocmDevicePropertiesFn = PyObject* (*)(int device);
EXTERN_LIB std::atomic<RocmDevicePropertiesFn> g_rocm_device_properties_hook;
EXTERN_LIB void register_rocm_device_properties_hook(RocmDevicePropertiesFn fn);
inline RocmDevicePropertiesFn lookup_rocm_device_properties_hook() noexcept {
    return g_rocm_device_properties_hook.load(std::memory_order_acquire);
}

void backend_eager_gather_bind(PyObject* bindings, PyObject* owner);
PyObject* try_backend_eager_gather(PyObject* self, PyObject* dim,
                                   PyObject* index, PyObject* frontend);

// @pyjt(_bind_rocm_silu_provider)
PyObject* bind_rocm_silu_provider(PyObject* fallback, PyObject* checks, PyObject* types,
                                  PyObject* tracing, PyObject* header, PyObject* source);

namespace compat_fast_detail {

PyObject* try_rocm_join(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                        int64 dim, NanoString dtype, bool& direct);
int rocm_clamp_tensor_admitted(PyObject* self, Var* x);
PyObject* try_rocm_fast_gelu(PyObject* x, Var* var, NanoString own, bool low);
bool try_defer_rocm_basic_setitem(PyObject* self, PyObject* value);

} // namespace compat_fast_detail

} // namespace jittor
