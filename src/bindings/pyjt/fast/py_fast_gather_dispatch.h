// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
namespace compat_fast_detail {

inline bool is_plain_compat_var(PyObject* obj, PyObject* ttype, PyObject* ptype) {
    PyTypeObject* tp = Py_TYPE(obj);
    return (ttype && tp == reinterpret_cast<PyTypeObject*>(ttype))
        || (ptype && ptype != Py_None && tp == reinterpret_cast<PyTypeObject*>(ptype));
}

inline PyObject* resolve_gather_canon_type(PyObject* self, PyObject* index) {
    if (Py_TYPE(self) == Py_TYPE(index)
            && (!eager_param_type || Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_param_type)))
        return reinterpret_cast<PyObject*>(Py_TYPE(self));
    if (eager_tensor_type
            && is_plain_compat_var(self, eager_tensor_type, eager_param_type)
            && is_plain_compat_var(index, eager_tensor_type, eager_param_type))
        return eager_tensor_type;
    return nullptr;
}

inline bool has_custom_op_dispatch_obj(PyObject* obj) {
    static PyObject* k_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_batched_slice = PyUnicode_InternFromString("_jt_batched_slice");
    PyObject** dp = _PyObject_GetDictPtr(obj);
    if (!dp || !*dp || PyDict_GET_SIZE(*dp) == 0) return false;
    return PyDict_GetItem(*dp, k_dispatch) != nullptr
        || PyDict_GetItem(*dp, k_batched_slice) != nullptr;
}

inline bool native_op_delegate_matches(PyObject* native_ops_state,
                                       PyObject* key, PyObject* expected) {
    if (!expected || !native_ops_state) return false;
    PyObject* table = native_ops_state;
    if (PyDict_CheckExact(table)) {
        static PyObject* k_nto = PyUnicode_InternFromString("native_torch_operations");
        PyObject* sub = PyDict_GetItem(table, k_nto);
        if (sub) table = sub;
    }
    if (PyDict_CheckExact(table))
        return PyDict_GetItem(table, key) == expected;
    if (Py_TYPE(table) == &PyDictProxy_Type) {
        PyObject* v = PyObject_GetItem(table, key);
        if (!v) {
            if (PyErr_ExceptionMatches(PyExc_KeyError)) PyErr_Clear();
            return false;
        }
        const bool ok = (v == expected);
        Py_DECREF(v);
        return ok;
    }
    return false;
}

bool cuda_gather_fast_env_ready(bool check_compat_context,
                                PyObject* native_ops_state,
                                PyObject* gather_bindings,
                                bool& did_ensure);

PyObject* try_jt_gather_cuda(PyObject* self, PyObject* dim, PyObject* index,
                             PyObject* frontend, PyObject* canon_type,
                             PyObject* native_type, PyObject* gather_bindings,
                             int ndim, int64 axis);

} // namespace compat_fast_detail
} // namespace jittor
