// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/rope_provenance.h"

namespace jittor {

inline PyObject* arithmetic_offer(PyObject* tensor, PyObject* key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    return dict && *dict ? PyDict_GetItem(*dict, key) : nullptr;
}

inline bool owners_match(PyObject* checks) {
    if (!checks) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
        auto* row = PyTuple_GET_ITEM(checks, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(row, 0), PyTuple_GET_ITEM(row, 1))
                != PyTuple_GET_ITEM(row, 2))
            return false;
    }
    return true;
}

PyObject* k_rotate_half_src();
PyObject* k_rotate_half_stamp();
PyObject* k_rotate_half_no_grad();
PyObject* k_rope_sin();
PyObject* k_rope_sin_stamp();

void set_rocm_rope_checks(PyObject* checks);
bool rocm_rope_owners_match();

bool set_rotate_half_tags(PyObject* rotated_obj, PyObject* source_obj, bool mark_no_grad);
bool set_rope_sin_tags(PyObject* result_obj, PyObject* src_obj,
                       PyObject* sin_obj, PyObject* rot_obj);
bool validate_rotate_half_producer(Var* rot_v, Var* src_v, PyObject* rot_obj,
                                   PyObject* src_obj, bool require_stamp_for_opaque,
                                   bool allow_python_opaque_producers = false,
                                   PyObject* concat_ok_cb = nullptr);
bool validate_rope_sin_term(PyObject* sin_term_obj, PyObject* src_obj, PyObject* sin_obj,
                            bool require_stamp, bool allow_python_opaque_producers = false,
                            PyObject* concat_ok_cb = nullptr);

} // namespace jittor
