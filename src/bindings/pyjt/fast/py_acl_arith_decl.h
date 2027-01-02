// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
namespace acl_arith {

#ifdef IS_ACL

#if PY_VERSION_HEX >= 0x03090000
PyObject* try_eager_binary(PyObject* self, PyObject* other, int code,
                           PyObject* autocast_order, uint64 binding_thread,
                           PyObject* ext_mutable_key, PyObject* rotate_half_key,
                           PyObject* rope_sin_key,
                           PyObject* const* add_offers, PyObject* const* mul_offers);

PyObject* try_direct_reduce_method(PyObject* self, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords, bool is_mean,
                                   PyObject* autocast_order, uint64 binding_thread);

PyObject* try_eager_cat(PyObject* state, PyObject* const* args, Py_ssize_t n,
                        PyObject* keywords, PyObject* dim, PyObject* rotate_half_key);
#endif

PyObject* try_fast_contiguous(PyObject* self, Var* v, PyObject* tensor_type);

#endif // IS_ACL

} // namespace acl_arith
} // namespace jittor
