// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the optim domain.

#include <unordered_set>
#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

PyObject* cuda_dispatch_multi_tensor_l2_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 4) return nullptr;
    PyObject* seq = args[0];
    bool is_list = PyList_Check(seq);
    bool is_tuple = PyTuple_Check(seq);
    if (!is_list && !is_tuple) return nullptr;
    Py_ssize_t len = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (len <= 0) return nullptr;
    bool out_is_f64 = false;
    bool take_sqrt = true;
    if (nargs >= 2 && !parse_bool(args[1], out_is_f64)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], take_sqrt)) return nullptr;
    double order = 2;
    if (nargs >= 4 && !parse_double(args[3], order)) return nullptr;
    const bool no_grad_now = runtime_flag_no_grad();
    vector<Var*> vars;
    vars.reserve(static_cast<size_t>(len));
    Var* first = nullptr;
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = is_list ? PyList_GET_ITEM(seq, i) : PyTuple_GET_ITEM(seq, i);
        VarHolder* vh = check_cuda_vh(item, kDtypeFloat4);
        if (!vh || !vh->var->is_contiguous()) return nullptr;
        if (!no_grad_now && vh->get_requires_grad()) return nullptr;
        if (!first) first = vh->var;
        else if (!same_cuda_device(first, vh->var)) return nullptr;
        vars.push_back(vh->var);
    }
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, bool, bool, float64>("fast_multi_tensor_l2_norm");
    return wrap_one(ctor(move(vars), out_is_f64, take_sqrt, order));
}

PyObject* cuda_dispatch_multi_tensor_clip_scale(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 4) return nullptr;
    PyObject* seq = args[0];
    bool is_list = PyList_Check(seq);
    bool is_tuple = PyTuple_Check(seq);
    if (!is_list && !is_tuple) return nullptr;
    Py_ssize_t len = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (len <= 0) return nullptr;
    VarHolder* tn = check_cuda_vh(args[1], kDtypeFloat4);
    if (!tn || tn->var->num != 1) return nullptr;
    double max_norm = 0.0;
    double eps = 1e-6;
    if (!parse_double(args[2], max_norm)) return nullptr;
    if (nargs >= 4 && !parse_double(args[3], eps)) return nullptr;
    const bool no_grad_now = runtime_flag_no_grad();
    if (!no_grad_now && tn->get_requires_grad()) return nullptr;

    vector<Var*> vars;
    vars.reserve(static_cast<size_t>(len));
    std::unordered_set<Var*> seen;
    seen.reserve(static_cast<size_t>(len) * 2);
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = is_list ? PyList_GET_ITEM(seq, i) : PyTuple_GET_ITEM(seq, i);
        VarHolder* vh = check_cuda_vh(item, kDtypeFloat4);
        if (!vh || vh->view || vh->views || !vh->var->is_contiguous()
                || vh->var->flag(VarFlags::_kept)
                || !same_cuda_device(tn->var, vh->var))
            return nullptr;
        if (!no_grad_now && vh->get_requires_grad()) return nullptr;
        if (!seen.insert(vh->var).second) return nullptr;
        vars.push_back(vh->var);
    }
    // Clip-scale orders overlapping byte ranges at launch, once all
    // destination addresses (including lazy allocations) are known.
    static auto ctor = op_constructor<vector<VarPtr>, vector<Var*>&&, Var*, float64, float64>("fast_multi_tensor_clip_scale");
    return wrap_many(ctor(move(vars), tn->var, max_norm, eps));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_mt_l2_norm   (BackendId::Cuda, BackendOpSlot::MultiTensorL2Norm,    cuda_dispatch_multi_tensor_l2_norm,    "fast_multi_tensor_l2_norm",    kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_mt_clip_scale(BackendId::Cuda, BackendOpSlot::MultiTensorClipScale, cuda_dispatch_multi_tensor_clip_scale, "fast_multi_tensor_clip_scale", kDtypeFloat4, /*allow_amp=*/true);
} // namespace

namespace cuda_dispatch {
void register_optim_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
