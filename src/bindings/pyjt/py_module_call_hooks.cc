// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_module_call_hooks.h"
#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "runtime/cuda_fast_ops.h"
#include <stdexcept>

namespace jittor {
namespace {

CudaModuleCallHooks g_cuda_module_call_hooks = {};

} // namespace

void register_cuda_module_call_hooks(const CudaModuleCallHooks& hooks) {
    g_cuda_module_call_hooks = hooks;
}

const CudaModuleCallHooks& cuda_module_call_hooks() {
    return g_cuda_module_call_hooks;
}

namespace compat_fast_detail {

PyObject* build_lt_linear_inference_shared(PyObject* x, PyObject* weight, PyObject* bias,
                                           PyObject* header, PyObject* source_fn) {
    if (g_cuda_module_call_hooks.build_lt_linear_inference_shared)
        return g_cuda_module_call_hooks.build_lt_linear_inference_shared(
            x, weight, bias, header, source_fn);
    return nullptr;
}

PyObject* try_build_lt_linear_epilogue_consumer(PyObject* x, const char* act,
                                                int unary_op_id, PyObject* frontend_type) {
    if (g_cuda_module_call_hooks.try_build_lt_linear_epilogue_consumer)
        return g_cuda_module_call_hooks.try_build_lt_linear_epilogue_consumer(
            x, act, unary_op_id, frontend_type);
    return nullptr;
}

} // namespace compat_fast_detail

PyObject* group_norm_nhwc_build(PyObject* source, PyObject* weight, PyObject* bias,
                                int64 groups, double eps, const string& act) {
    if (g_cuda_module_call_hooks.group_norm_nhwc_build)
        return g_cuda_module_call_hooks.group_norm_nhwc_build(
            source, weight, bias, groups, eps, act);
    if (!PyObject_TypeCheck(source, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(bias, &PyjtVarHolder.ht_type))
        throw std::runtime_error("_group_norm_nhwc_build needs three tensors and a bound module call");
    Py_INCREF(Py_None);
    return Py_None;
}

PyObject* lt_linear_act_build(PyObject* x, PyObject* weight, PyObject* bias,
                              int64 rows, int64 cin, int64 cout,
                              bool half, bool capture, const string& act) {
    if (g_cuda_module_call_hooks.lt_linear_act_build)
        return g_cuda_module_call_hooks.lt_linear_act_build(
            x, weight, bias, rows, cin, cout, half, capture, act);
    if (act != "relu" && act != "gelu_tanh") {
        Py_INCREF(Py_None);
        return Py_None;
    }
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(bias, &PyjtVarHolder.ht_type))
        throw std::runtime_error("_lt_linear_act_build needs three tensors");
    Py_INCREF(Py_None);
    return Py_None;
}

PyObject* try_cuda_linear_epilogue_consumer_py(PyObject* x, const string& act) {
    int op_id = -1;
    if (act == "relu") op_id = static_cast<int>(FastUnaryOp::Relu);
    else if (act == "gelu_tanh") op_id = static_cast<int>(FastUnaryOp::GeluTanh);
    else {
        Py_INCREF(Py_None);
        return Py_None;
    }
    PyObject* out = compat_fast_detail::try_build_lt_linear_epilogue_consumer(
        x, act.c_str(), op_id, nullptr);
    if (out) return out;
    if (PyErr_Occurred()) PyErr_Clear();
    Py_INCREF(Py_None);
    return Py_None;
}

} // namespace jittor
