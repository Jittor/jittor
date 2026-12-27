// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the elementwise domain.

#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

PyObject* cuda_dispatch_unary_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int op_code = 0, flags_arg = 0;
    double p0 = 0.0, p1 = 0.0;
    if (!parse_int(args[1], op_code)) return nullptr;
    if (nargs >= 3 && !parse_double(args[2], p0)) return nullptr;
    if (nargs >= 4 && !parse_double(args[3], p1)) return nullptr;
    if (nargs >= 5 && !parse_int(args[4], flags_arg)) return nullptr;
    const int budget = nvrtc_fusible_unary_ext_budget(op_code, x->var->dtype(), flags_arg);
    if (budget > 0 && can_fuse_lazy_unary_input(x->var, budget)) {
        return nullptr;
    }
    static auto ctor = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
    return wrap_one(ctor(x->grad_input(), op_code, p0, p1, flags_arg));
}

PyObject* cuda_dispatch_binary_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* y = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !y || x->var->dtype() != y->var->dtype()
            || x->var->shape != y->var->shape || !same_cuda_device(x->var, y->var))
        return nullptr;
    int op_code = 0;
    if (!parse_int(args[2], op_code)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");
    return wrap_one(ctor(x->grad_input(), y->grad_input(), op_code));
}

PyObject* cuda_dispatch_silu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs == 1) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
        if (!x) return nullptr;
        if (can_fuse_lazy_unary_input(x->var, silu_decomposed_ops(x->var->dtype())))
            return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*>("fast_silu");
        return wrap_one(ctor(x->grad_input()));
    }
    if (nargs == 2) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
        VarHolder* y = check_cuda_vh(args[1], kDtypeFloat3);
        if (!x || !y || x->var->dtype() != y->var->dtype() || !same_cuda_device(x->var, y->var))
            return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_silu");
        return wrap_one(ctor(x->grad_input(), y->grad_input()));
    }
    return nullptr;
}

PyObject* cuda_dispatch_glu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    int ndim = static_cast<int>(x->var->shape.size());
    if (ndim < 1) return nullptr;
    int d = dim < 0 ? dim + ndim : dim;
    if (d < 0 || d >= ndim || (x->var->shape[d] % 2) != 0) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int>("fast_glu");
    return wrap_one(ctor(x->grad_input(), d));
}

PyObject* cuda_dispatch_prelu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* w = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !w || x->var->dtype() != w->var->dtype() || !same_cuda_device(x->var, w->var))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_prelu");
    return wrap_one(ctor(x->grad_input(), w->grad_input()));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_unary_ext    (BackendId::Cuda, BackendOpSlot::UnaryExt,     cuda_dispatch_unary_ext,     "fast_unary_ext",     kDtypeFloat3);
RegisterBackendOp reg_cuda_binary_ext   (BackendId::Cuda, BackendOpSlot::BinaryExt,    cuda_dispatch_binary_ext,    "fast_binary_ext",    kDtypeFloat3);
RegisterBackendOp reg_cuda_silu         (BackendId::Cuda, BackendOpSlot::Silu,         cuda_dispatch_silu,          "fast_silu",          kDtypeFloat3);
RegisterBackendOp reg_cuda_glu          (BackendId::Cuda, BackendOpSlot::Glu,          cuda_dispatch_glu,           "fast_glu",           kDtypeFloat3);
RegisterBackendOp reg_cuda_prelu        (BackendId::Cuda, BackendOpSlot::Prelu,        cuda_dispatch_prelu,         "fast_prelu",         kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_elementwise_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
