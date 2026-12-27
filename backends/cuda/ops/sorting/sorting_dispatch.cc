// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the sorting domain.

#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

PyObject* cuda_dispatch_order(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 4 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1) return nullptr;
    int64 width = x->var->shape[x->var->shape.size() - 1];
    if (width <= 0 || width > 2048) return nullptr;
    int64 k = 0;
    bool largest = true, keepdim = false;
    int mode = 0;
    if (!parse_int64(args[1], k)) return nullptr;
    if (!parse_bool(args[2], largest)) return nullptr;
    if (!parse_int(args[3], mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], keepdim)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, int64, bool, int, bool>("fast_order");
    return wrap_many(ctor(x->grad_input(), k, largest, mode, keepdim));
}

PyObject* cuda_dispatch_unique(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat32 | kDtypeInt32_64, /*allow_dynamic_shape=*/true);
    if (!x) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*>("fast_unique");
    return wrap_one(ctor(x->grad_input()));
}

PyObject* cuda_dispatch_nonzero(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6, /*allow_dynamic_shape=*/true);
    if (!x) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*>("fast_nonzero");
    return wrap_one(ctor(x->grad_input()));
}

PyObject* cuda_dispatch_masked_select(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    VarHolder* m = check_cuda_vh(args[1], kDtypeBool);
    if (!x || !m || !dsize_1_2_4_8(x->var)
            || x->var->has_dynamic_shape() || m->var->has_dynamic_shape()
            || x->var->shape != m->var->shape
            || !same_cuda_device(x->var, m->var))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_masked_select");
    return wrap_one(ctor(x->grad_input(), m->grad_input()));
}

PyObject* cuda_dispatch_searchsorted(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    constexpr uint32_t kMask = kDtypeFloat3 | kDtypeInt32_64;
    VarHolder* s = check_cuda_vh(args[0], kMask);
    VarHolder* v = check_cuda_vh(args[1], kMask);
    if (!s || !v || s->var->dtype() != v->var->dtype() || !same_cuda_device(s->var, v->var))
        return nullptr;
    bool right = false, out_i32 = false;
    if (nargs >= 3 && !parse_bool(args[2], right)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], out_i32)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, bool, bool>("fast_searchsorted");
    return wrap_one(ctor(s->grad_input(), v->grad_input(), right, out_i32));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_order        (BackendId::Cuda, BackendOpSlot::Order,        cuda_dispatch_order,         "fast_order",         kDtypeFloat3);
RegisterBackendOp reg_cuda_unique       (BackendId::Cuda, BackendOpSlot::Unique,       cuda_dispatch_unique,        "fast_unique",        kDtypeFloat32 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_nonzero      (BackendId::Cuda, BackendOpSlot::Nonzero,      cuda_dispatch_nonzero,       "fast_nonzero",       kDtypeBasic6);
RegisterBackendOp reg_cuda_masked_select(BackendId::Cuda, BackendOpSlot::MaskedSelect, cuda_dispatch_masked_select, "fast_masked_select", kDtypeAll);
RegisterBackendOp reg_cuda_searchsorted (BackendId::Cuda, BackendOpSlot::Searchsorted, cuda_dispatch_searchsorted,  "fast_searchsorted",  kDtypeFloat3 | kDtypeInt32_64);
} // namespace

namespace cuda_dispatch {
void register_sorting_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
