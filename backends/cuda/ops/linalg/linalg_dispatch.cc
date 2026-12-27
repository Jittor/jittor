// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the linalg domain.

#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

PyObject* cuda_dispatch_dot(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* a = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* b = check_cuda_vh(args[1], kDtypeFloat3);
    if (!a || !b || a->var->dtype() != b->var->dtype() || !same_cuda_device(a->var, b->var))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_dot");
    return wrap_one(ctor(a->grad_input(), b->grad_input()));
}

PyObject* cuda_dispatch_linalg_pair(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    VarHolder* a = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* b = check_cuda_vh(args[1], kDtypeFloat3);
    if (!a || !b || a->var->dtype() != b->var->dtype() || !same_cuda_device(a->var, b->var))
        return nullptr;
    int dim = 0, mode = 0;
    if (!parse_int(args[2], dim) || !parse_int(args[3], mode)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_linalg_pair");
    return wrap_one(ctor(a->grad_input(), b->grad_input(), dim, mode));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_dot          (BackendId::Cuda, BackendOpSlot::Dot,          cuda_dispatch_dot,           "fast_dot",           kDtypeFloat3);
RegisterBackendOp reg_cuda_linalg_pair  (BackendId::Cuda, BackendOpSlot::LinalgPair,   cuda_dispatch_linalg_pair,   "fast_linalg_pair",   kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_linalg_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
