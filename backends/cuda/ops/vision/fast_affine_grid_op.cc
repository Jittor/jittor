// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_affine_grid_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_ag_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastAffineGridOp::FastAffineGridOp(Var* theta, int64 H, int64 W, bool align_corners)
    : theta(theta), out(nullptr), H(H), W(W), align_corners(align_corners) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_affine_grid requires CUDA";
    USER_CHECK(theta->shape.size() == 3 && theta->shape[1] == 2 && theta->shape[2] == 3)
        << "fast_affine_grid requires (N, 2, 3) theta";
    USER_CHECK(H >= 0 && W >= 0) << "fast_affine_grid negative H/W";
    USER_CHECK(fast_ag_dtype_id(theta->dtype()) >= 0) << "fast_affine_grid requires float32/float16/bfloat16/float64";
    if (!theta->is_contiguous()) {
        VarPtr tc = contiguous_storage(theta);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, bool>("fast_affine_grid");
        forward(ctor(tc.ptr, H, W, align_corners));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, theta->dtype());
}

void FastAffineGridOp::infer_shape() {
    out->set_shape({theta->shape[0], H, W, 2});
}

void FastAffineGridOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_affine_grid_4d_t(
        theta->mem_ptr, out->mem_ptr,
        theta->shape[0], H, W, align_corners ? 1 : 0, fast_ag_dtype_id(theta->dtype()));
#else
    USER_ERROR << "fast_affine_grid requires CUDA";
#endif
}

VarPtr FastAffineGridOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_index = op_constructor<VarPtr, NanoVector, int64, NanoString>("index");
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_cat = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");

    const bool is_f64 = (theta->dtype() == ns_float64);
    const NanoString work_dt = is_f64 ? ns_float64 : ns_float32;
    const bool widen = (theta->dtype() == ns_float16 || theta->dtype() == ns_bfloat16);
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != work_dt) {
        df_h = make_unary(dout, work_dt);
        df = df_h.ptr;
    }
    int64 N = theta->shape[0];
    NanoVector gshape{N, H, W, 2};

    auto make_scalar = [&](double val) -> VarPtr {
        if (is_f64) return make_array(&val, NanoVector(1), ns_float64);
        float fv = static_cast<float>(val);
        return make_array(&fv, NanoVector(1), ns_float32);
    };

    auto make_lin = [&](int64 L) -> VarPtr {
        VarPtr idx = make_index(NanoVector(L), 0, work_dt);
        if (L <= 1) {
            return make_broadcast(make_scalar(0.0).ptr, NanoVector(L), NanoVector());
        }
        double step = 2.0 / static_cast<double>(L - 1);
        double scale = align_corners ? 1.0 : (static_cast<double>(L - 1) / static_cast<double>(L));
        VarPtr a = make_binary(idx.ptr, make_broadcast(make_scalar(step).ptr, NanoVector(L), NanoVector()).ptr, ns_multiply);
        VarPtr b = make_binary(a.ptr, make_broadcast(make_scalar(1.0).ptr, NanoVector(L), NanoVector()).ptr, ns_subtract);
        if (!align_corners) {
            b = make_binary(b.ptr, make_broadcast(make_scalar(scale).ptr, NanoVector(L), NanoVector()).ptr, ns_multiply);
        }
        return b;
    };

    VarPtr xw = make_broadcast(make_reshape(make_lin(W).ptr, NanoVector(1, 1, W, 1)).ptr, gshape, NanoVector());
    VarPtr yh = make_broadcast(make_reshape(make_lin(H).ptr, NanoVector(1, H, 1, 1)).ptr, gshape, NanoVector());
    NanoVector hw_dims{1, 2};
    VarPtr c0 = make_reshape(make_reduce(make_binary(df, xw.ptr, ns_multiply).ptr, ns_add, hw_dims, false).ptr, NanoVector(N, 2, 1));
    VarPtr c1 = make_reshape(make_reduce(make_binary(df, yh.ptr, ns_multiply).ptr, ns_add, hw_dims, false).ptr, NanoVector(N, 2, 1));
    VarPtr c2 = make_reshape(make_reduce(df, ns_add, hw_dims, false).ptr, NanoVector(N, 2, 1));
    VarPtr dt = make_cat(vector<Var*>{c0.ptr, c1.ptr, c2.ptr}, 2);
    return widen ? make_unary(dt.ptr, theta->dtype()) : dt;
}

} // namespace jittor
