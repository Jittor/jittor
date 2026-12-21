// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <Python.h>
#include "core/common.h"

namespace jittor {

void rocm_module_call_bind(PyObject* dispatch_parts);
// @pyjt(_bind_rocm_decode_rms)
void bind_rocm_decode_rms(PyObject* launcher);
// @pyjt(_bind_rocm_decode_linear)
void bind_rocm_decode_linear(PyObject* functional, PyObject* linear, PyObject* wrapped, PyObject* module_type);
// @pyjt(_bind_rocm_torch_conv2d_state)
void bind_rocm_torch_conv2d_state(PyObject* state);
bool rocm_rms_contract_match_vec(PyObject* module, PyObject* dict, Py_ssize_t nargs,
                                 bool rms_named);
bool rocm_rms_contract_match(PyObject* module, PyObject* dict, PyObject* args,
                             PyObject* kwargs, bool rms_named);
PyObject* rocm_bfloat16_rms_inference(PyObject* module, PyObject* dict, PyObject* x,
                                      PyObject* rms_selector_state, bool acl_possible);
PyObject* rocm_torch_conv2d_inference(PyObject* module, PyObject* dict, PyObject* x);
PyObject* rocm_linear_module_inference(PyObject* module, PyObject* dict, PyObject* x);
PyObject* rocm_conv_module_inference(PyObject* module, PyObject* dict, PyObject* x);
PyObject* rocm_norm_module_inference(PyObject* module, PyObject* dict, PyObject* x, bool group);

} // namespace jittor
