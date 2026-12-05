// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/reduce_scan/fast_arg_reduce_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_ar_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

FastArgReduceOp::FastArgReduceOp(Var* x, bool is_min, bool keepdims)
    : x(x), vals(nullptr), idxs(nullptr), is_min(is_min), keepdims(keepdims) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_arg_reduce requires CUDA";
    USER_CHECK(x->shape.size() >= 1) << "fast_arg_reduce requires rank >= 1";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<vector<VarPtr>, Var*, bool, bool>("fast_arg_reduce");
        auto res = ctor(xc.ptr, is_min, keepdims);
        forward(res[0]);
        forward(res[1]);
        return;
    }
    int dt = fast_ar_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_arg_reduce requires float32/float16/bfloat16/int32/int64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    vals = create_output(nullptr, x->dtype());
    idxs = create_output(nullptr, ns_int64);
    idxs->set_stop_grad();
    if (dt >= 3) {
        vals->set_stop_grad();
    } else {
        bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
        if (!grad_off) {
            idxs->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

void FastArgReduceOp::infer_shape() {
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(x->shape[ndim - 1] > 0) << "fast_arg_reduce requires non-empty reduction dim";
    NanoVector oshape;
    for (int i = 0; i < ndim - 1; ++i) oshape.push_back(x->shape[i]);
    if (keepdims) oshape.push_back(1);
    vals->set_shape(oshape);
    idxs->set_shape(oshape);
    if (oshape.size() == 0) {
        vals->set_flag(VarFlags::_is_scalar);
        idxs->set_flag(VarFlags::_is_scalar);
    }
}

void FastArgReduceOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!x->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t width = x->shape[ndim - 1];
    int64_t rows = x->num / width;
    int dt = fast_ar_dtype_id(x->dtype());
    if (dt == 0) {
        cuda_fast_arg_reduce_lastdim_f32(
            static_cast<const float*>(x->mem_ptr),
            static_cast<float*>(vals->mem_ptr),
            static_cast<int64_t*>(idxs->mem_ptr),
            rows, width, is_min ? 1 : 0);
    } else if (dt <= 2) {
        cuda_fast_arg_reduce_lastdim_16f(
            x->mem_ptr, vals->mem_ptr,
            static_cast<int64_t*>(idxs->mem_ptr),
            rows, width, is_min ? 1 : 0, dt == 2 ? 1 : 0);
    } else {
        cuda_fast_arg_reduce_lastdim_int(
            x->mem_ptr, vals->mem_ptr,
            static_cast<int64_t*>(idxs->mem_ptr),
            rows, width, is_min ? 1 : 0, dt == 4 ? 1 : 0);
    }
#else
    USER_ERROR << "fast_arg_reduce requires CUDA";
#endif
}

VarPtr FastArgReduceOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    if (out_v != vals) return nullptr;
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
    NanoVector keep_shape;
    for (int i = 0; i < ndim; ++i) keep_shape.push_back(i == ndim - 1 ? 1 : x->shape[i]);
    VarPtr df_k = (df->shape == keep_shape) ? VarPtr(df) : make_reshape(df, keep_shape);
    VarPtr idx_k = (idxs->shape == keep_shape) ? VarPtr(idxs) : make_reshape(idxs, keep_shape);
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
    return make_reindex_reduce(df_k.ptr, ns_add, x->shape, std::move(coords), {}, vector<Var*>{idx_k.ptr});
}

} // namespace jittor
