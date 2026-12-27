// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the reduce_scan domain.

#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

PyObject* cuda_dispatch_reduce_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1 || x->var->shape[x->var->shape.size() - 1] <= 0)
        return nullptr;
    int kind = 0;
    double param = 0.0;
    bool keepdims = false;
    if (!parse_int(args[1], kind)) return nullptr;
    if (nargs >= 3 && !parse_double(args[2], param)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], keepdims)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int, float64, bool>("fast_reduce_ext");
    return wrap_one(ctor(x->grad_input(), kind, param, keepdims));
}

PyObject* cuda_dispatch_arg_reduce(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3 | kDtypeInt32_64);
    if (!x) return nullptr;
    bool is_min = false, keepdims = false;
    if (nargs >= 2 && !parse_bool(args[1], is_min)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], keepdims)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, bool, bool>("fast_arg_reduce");
    return wrap_many(ctor(x->grad_input(), is_min, keepdims));
}

PyObject* cuda_dispatch_scan(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_prod = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_prod)) return nullptr;
    // A warp carries its rounded prefix from tile to tile. Let the
    // device-wide CUB scan handle long single-row sums in both directions.
    const auto& shape = x->var->shape;
    int axis = dim < 0 ? dim + shape.size() : dim;
    if (!is_prod && x->var->dtype() == ns_float32 && axis >= 0 && axis < shape.size()
            && shape[axis] >= 32768 && x->var->num == shape[axis])
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int, bool>("fast_scan");
    return wrap_one(ctor(x->grad_input(), dim, is_prod));
}

PyObject* cuda_dispatch_cumminmax(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_min = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_min)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, int, bool>("fast_cumminmax");
    return wrap_many(ctor(x->grad_input(), dim, is_min));
}

PyObject* cuda_dispatch_count_nonzero(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    if (!x) return nullptr;
    int dim = -1000;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int>("fast_count_nonzero");
    return wrap_one(ctor(x->grad_input(), dim));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_reduce_ext   (BackendId::Cuda, BackendOpSlot::ReduceExt,    cuda_dispatch_reduce_ext,    "fast_reduce_ext",    kDtypeFloat3);
RegisterBackendOp reg_cuda_arg_reduce   (BackendId::Cuda, BackendOpSlot::ArgReduce,    cuda_dispatch_arg_reduce,    "fast_arg_reduce",    kDtypeFloat3 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_scan         (BackendId::Cuda, BackendOpSlot::Scan,         cuda_dispatch_scan,          "fast_scan",          kDtypeFloat3);
RegisterBackendOp reg_cuda_cumminmax    (BackendId::Cuda, BackendOpSlot::Cumminmax,    cuda_dispatch_cumminmax,     "fast_cumminmax",     kDtypeFloat3);
RegisterBackendOp reg_cuda_count_nonzero(BackendId::Cuda, BackendOpSlot::CountNonzero, cuda_dispatch_count_nonzero, "fast_count_nonzero", kDtypeBasic6, /*allow_amp=*/true);
} // namespace

namespace cuda_dispatch {
void register_reduce_scan_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
