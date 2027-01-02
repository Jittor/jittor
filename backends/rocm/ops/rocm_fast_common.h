// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#ifdef IS_ROCM
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_rocm_fast_hooks.h"
#include <initializer_list>

namespace jittor {
namespace rocm_fast_ops {

inline bool bound_tensor_type_unchanged(PyObject* value, PyObject* types) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        if (PyTuple_GET_ITEM(row, 0) != reinterpret_cast<PyObject*>(Py_TYPE(value))) continue;
        auto* checks = PyTuple_GET_ITEM(row, 1);
        PyObject** instance_dict = _PyObject_GetDictPtr(value);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(checks); ++j) {
            auto* check = PyTuple_GET_ITEM(checks, j);
            if (instance_dict && *instance_dict && PyDict_GetItem(*instance_dict, PyTuple_GET_ITEM(check, 0)))
                return false;
            auto* actual = _PyType_Lookup(Py_TYPE(value), PyTuple_GET_ITEM(check, 0));
            auto* expected = PyTuple_GET_ITEM(check, 1);
            if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
        }
        return true;
    }
    return false;
}

inline int logical_scalar_marker(PyObject* obj) {
    PyObjHolder marker;
    marker.obj = PyObject_GetAttrString(obj, "_torch_0d");
    if (!marker.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
        PyErr_Clear();
        return 0;
    }
    return PyObject_IsTrue(marker.obj);
}

inline int check_inactive_object_state(PyObject* owner, PyObject* raw_state,
                                       std::initializer_list<PyObject*> dict_flags) {
    // Returns 1 if inactive (admissible), 0 if active/custom (decline), -1 if Python error set.
    if (!raw_state || raw_state == Py_None) return 1;
    if (!is_canonical_object_state_type(raw_state)) return 0;
    Py_INCREF(owner);
    PyObjHolder owner_ref(owner);
    Py_INCREF(raw_state);
    PyObjHolder state_ref(raw_state);
    for (const char* field : {"scalar_marker", "data_owner", "force_cpu"}) {
        PyObject* attr = PyObject_GetAttrString(state_ref.obj, field);
        if (!attr) {
            if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                PyErr_Clear();
                return 0;
            }
            return -1;
        }
        bool active = (attr != Py_None && attr != Py_False);
        Py_DECREF(attr);
        if (active) return 0;
    }
    if (!GET_INITED_FLAG(VarHolder, 1, owner)) return 0;
    auto** attrs = _PyObject_GetDictPtr(owner);
    if (attrs && *attrs) {
        for (PyObject* flag_key : dict_flags) {
            auto* flag = PyDict_GetItem(*attrs, flag_key);
            if (flag && flag != Py_None && flag != Py_False) return 0;
        }
    }
    return 1;
}

bool ordinary_gather(PyObject* x, PyObject* index);
bool ordinary_scatter(PyObject* x);
void gather_registry_bind_impl(PyObject* bindings, PyObject* owner);
PyObject* try_gather_dispatch_impl(PyObject* self, PyObject* dim,
                                   PyObject* index, PyObject* frontend);

PyObject* eager_factory_impl(PyObject* reference_or_shape, PyObject* tensor_type,
                             const char* dtype_name, int device, int fill);
void bind_eager_launchers_impl(PyObject* capsule);
PyObject* eager_gelu_impl(PyObject* input, bool tanh);
PyObject* eager_softmax_impl(PyObject* input, int64 dim, bool zero_neg_inf);
PyObject* eager_layer_norm_impl(PyObject* input, NanoVector normalized, PyObject* weight,
                                PyObject* bias, double eps);
PyObject* eager_gather_impl(PyObject* x, int64 dim, PyObject* index);
PyObject* eager_scatter_inplace_impl(PyObject* x, int64 dim, PyObject* index,
                                     PyObject* src, bool add);

void join_bind_impl(PyObject* state);
PyObject* try_join_impl(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                        int64 dim, NanoString dtype, bool& direct);
void scatter_add_bind_impl(PyObject* bindings, PyObject* types, PyObject* setitem_owner);
PyObject* scatter_add_update_impl(PyObject* self, PyObject* dim, PyObject* index, PyObject* src);
bool try_defer_basic_setitem_impl(PyObject* self, PyObject* value);

} // namespace rocm_fast_ops
} // namespace jittor
#endif
