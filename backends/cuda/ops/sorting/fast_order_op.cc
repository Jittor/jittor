// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/sorting/fast_order_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_order_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastOrderOp::FastOrderOp(Var* x, int64 k, bool largest, int mode, bool keepdim)
    : x(x), vals(nullptr), idxs(nullptr), k(k), largest(largest), mode(mode), keepdim(keepdim) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_order requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 4) << "fast_order invalid mode " << mode;
    USER_CHECK(x->shape.size() >= 1) << "fast_order requires rank >= 1";
    int64 width = x->shape[x->shape.size() - 1];
    if (mode == 0) {
        USER_CHECK(k >= 0 && k <= width) << "fast_order topk k out of range: k=" << k << " width=" << width;
        USER_CHECK(width <= 2048) << "fast_order requires width <= 2048";
    } else if (mode == 3 || mode == 4) {
        USER_CHECK(width >= 0 && width <= 2048) << "fast_order requires 0 <= width <= 2048";
    } else {
        USER_CHECK(width > 0 && width <= 2048) << "fast_order requires 0 < width <= 2048";
        if (mode == 1) {
            USER_CHECK(k >= 1 && k <= width) << "fast_order kthvalue k out of range: k=" << k << " width=" << width;
        }
    }
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<vector<VarPtr>, Var*, int64, bool, int, bool>("fast_order");
        auto res = ctor(xc.ptr, k, largest, mode, keepdim);
        forward(res[0]);
        forward(res[1]);
        return;
    }
    int dt = fast_order_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_order requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    vals = create_output(nullptr, x->dtype());
    idxs = create_output(nullptr, ns_int64);
    idxs->set_stop_grad();
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off && mode != 4) {
        idxs->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastOrderOp::infer_shape() {
    int ndim = static_cast<int>(x->shape.size());
    NanoVector oshape;
    for (int i = 0; i < ndim - 1; ++i) oshape.push_back(x->shape[i]);
    if (mode == 0) {
        oshape.push_back(k);
        vals->set_shape(oshape);
        idxs->set_shape(oshape);
    } else if (mode == 1 || mode == 2) {
        if (keepdim) oshape.push_back(1);
        if (oshape.size() == 0) oshape.push_back(1);
        vals->set_shape(oshape);
        idxs->set_shape(oshape);
    } else if (mode == 3) {
        vals->set_shape(x->shape);
        idxs->set_shape(x->shape);
    } else {
        vals->set_shape({0});
        idxs->set_shape(x->shape);
    }
}

void FastOrderOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!idxs->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t width = x->shape[ndim - 1];
    int64_t rows = x->num / width;
    if (rows <= 0) return;
    void* val_ptr = (mode == 4) ? nullptr : vals->mem_ptr;
    cuda_fast_topk_select_lastdim(
        x->mem_ptr, val_ptr, static_cast<int64_t*>(idxs->mem_ptr),
        rows, width, k, largest ? 1 : 0, mode, fast_order_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_order requires CUDA";
#endif
}

VarPtr FastOrderOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    if (out_v != vals || mode == 4) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    int ndim = static_cast<int>(x->shape.size());
    NanoVector work_shape;
    for (int i = 0; i < ndim - 1; ++i) work_shape.push_back(x->shape[i]);
    if (mode == 0) work_shape.push_back(k);
    else if (mode == 1 || mode == 2) work_shape.push_back(1);
    else work_shape.push_back(x->shape[ndim - 1]);

    VarPtr df_w = (df->shape == work_shape) ? VarPtr(df) : make_reshape(df, work_shape);
    VarPtr idx_w = (idxs->shape == work_shape) ? VarPtr(idxs) : make_reshape(idxs, work_shape);
    string args = "(";
    for (int i = 0; i < ndim; ++i) {
        if (i) args += ",";
        args += "i" + S(i);
    }
    args += ")";
    vector<string> coords;
    coords.reserve(ndim);
    for (int i = 0; i < ndim - 1; ++i) coords.push_back("i" + S(i));
    coords.push_back("@e0" + args);
    return make_reindex_reduce(df_w.ptr, ns_add, x->shape, std::move(coords), {}, vector<Var*>{idx_w.ptr});
}

} // namespace jittor
