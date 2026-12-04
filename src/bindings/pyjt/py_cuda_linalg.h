// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "bindings/pyjt/py_converter.h"

namespace jittor {

// @pyjt(_cuda_eager_set_lib_path)
void cuda_eager_set_lib_path(int kind, const string& path);

// Native CUDA batched FP32 linalg entrypoints (shared-memory fast path +
// lazy dlopen cuSOLVER fallback, zero CuPy dependency). Used by both
// inference fast paths and autograd Function.execute() forward passes.

// @pyjt(_cuda_eager_solve_f32)
PyObject* cuda_eager_solve_f32(PyObject* A, PyObject* B, bool enable_grad_out = false);

// @pyjt(_cuda_eager_inv_f32)
PyObject* cuda_eager_inv_f32(PyObject* A, bool enable_grad_out = false);

// @pyjt(_cuda_eager_det_f32)
PyObject* cuda_eager_det_f32(PyObject* A, bool keep_2d_unit = true, bool enable_grad_out = false);

// @pyjt(_cuda_eager_slogdet_f32)
PyObject* cuda_eager_slogdet_f32(PyObject* A, bool keep_2d_unit = true, bool enable_grad_out = false);

// @pyjt(_cuda_eager_cholesky_f32)
PyObject* cuda_eager_cholesky_f32(PyObject* A, bool enable_grad_out = false);

// @pyjt(_cuda_eager_qr_f32)
PyObject* cuda_eager_qr_f32(PyObject* A, int mode_id = 0, bool enable_grad_out = false);

// @pyjt(_cuda_eager_svd_f32)
PyObject* cuda_eager_svd_f32(PyObject* A, bool enable_grad_out = false);

} // namespace jittor
