// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/fast/py_fast_gather_dispatch.h"

namespace jittor {
namespace compat_fast_detail {

inline bool exact_int_arg(PyObject* obj, int64& out) {
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow) return false;
    out = static_cast<int64>(v);
    return true;
}

inline bool exact_double_arg(PyObject* obj, double& out) {
    if (PyFloat_CheckExact(obj)) {
        out = PyFloat_AS_DOUBLE(obj);
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        out = PyLong_AsDouble(obj);
        if (out == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return false; }
        return true;
    }
    return false;
}

enum FuncOpKind {
    FOP_DROPOUT = 0,
    FOP_RELU = 1,
    FOP_SILU = 2,
    FOP_GELU = 3,
    FOP_SOFTMAX = 4,
    FOP_LOG_SOFTMAX = 5,
    FOP_RMS_NORM = 6,
    FOP_LAYER_NORM = 7,
    FOP_CONV2D = 8,
    FOP_CONV1D = 9,
    FOP_EMBEDDING = 10,
};

struct FuncKernelEpochCache {
    uint64_t epoch = 0;
    PyObject* extra = nullptr;
    bool ok = false;
    bool extra_flag = false;
};

template <int Kind>
PyObject* fast_functional_nn_call(PyObject* self_obj, PyObject* const* args,
                                  size_t nargsf, PyObject* kwnames);

extern template PyObject* fast_functional_nn_call<FOP_RMS_NORM>(
    PyObject*, PyObject* const*, size_t, PyObject*);
extern template PyObject* fast_functional_nn_call<FOP_LAYER_NORM>(
    PyObject*, PyObject* const*, size_t, PyObject*);
extern template PyObject* fast_functional_nn_call<FOP_CONV2D>(
    PyObject*, PyObject* const*, size_t, PyObject*);
extern template PyObject* fast_functional_nn_call<FOP_CONV1D>(
    PyObject*, PyObject* const*, size_t, PyObject*);
extern template PyObject* fast_functional_nn_call<FOP_EMBEDDING>(
    PyObject*, PyObject* const*, size_t, PyObject*);

} // namespace compat_fast_detail
} // namespace jittor
