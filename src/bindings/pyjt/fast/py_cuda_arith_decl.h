// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
namespace cuda_arith {

#if defined(IS_CUDA) && !defined(IS_COREX)

PyObject* half_scalar_product(PyObject* self, PyObject* scalar, binaryfunc mul_slot);

#if PY_VERSION_HEX >= 0x03090000
void maybe_flush_pending_scalar_reduction(PyObject* self, PyObject* other);

// Returns a new reference if handled, or nullptr (check PyErr_Occurred() vs decline).
PyObject* try_eager_plain_binary(PyObject* self, PyObject* other, Var* a, Var* b,
                                 int code, bool no_outer_placement, PyObject* rotate_half_key);

PyObject* try_eager_scalar_binary(PyObject* self, PyObject* other, int code,
                                  PyObject* const* add_offers, PyObject* const* mul_offers,
                                  PyObject* ext_mutable_key);

PyObject* try_grad_eager_binary(PyObject* self, PyObject* other, Var* a, Var* b, int code);

VarPtr try_training_swiglu_mul(Var* av, Var* bv, PyObject* self, PyObject* other, bool reflected);

PyObject* try_eager_truediv(PyObject* self, PyObject* other, bool reflected,
                            PyObject* autocast_order, uint64 binding_thread);

PyObject* try_direct_reduce_method(PyObject* self, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords, bool is_mean,
                                   PyObject* autocast_order, uint64 binding_thread);

PyObject* try_pending_affine_mean(PyObject* self, PyObject* autocast_order, uint64 binding_thread);

// Returns 1 if admitted, 0 if declined, -1 if Python error set.
int check_rope_provider_ready(PyObject* product, PyObject* sin_term_obj,
                              PyObject* source, PyObject* sine, PyObject* tag,
                              const Var* like, PyObject* rope_provider,
                              PyObject* rope_supports, PyObject* rope_sin_key);
#endif

PyObject* try_fast_gelu_producer(PyObject* x, Var* var, NanoString own);
PyObject* try_fast_half_silu(PyObject* x);

PyObject* try_strided_materialize(PyObject* self, VarHolder* holder, const NanoVector& out_shape);
PyObject* try_fast_stack_cuda(PyObject* seq_obj, PyObject** items, Py_ssize_t count,
                              int d, int nd, PyObject* ttype);

#endif // defined(IS_CUDA) && !defined(IS_COREX)

} // namespace cuda_arith
} // namespace jittor
