// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_affine_grid_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_ag_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastAffineGridOp::FastAffineGridOp(Var* theta, int64 H, int64 W, bool align_corners)
    : theta(theta), out(nullptr), H(H), W(W), align_corners(align_corners) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_affine_grid requires CUDA";
    USER_CHECK(theta->shape.size() == 3 && theta->shape[1] == 2 && theta->shape[2] == 3)
        << "fast_affine_grid requires (N, 2, 3) theta";
    USER_CHECK(H >= 0 && W >= 0) << "fast_affine_grid negative H/W";
    USER_CHECK(fast_ag_dtype_id(theta->dtype()) >= 0) << "fast_affine_grid requires float32/float16/bfloat16";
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
    int dt = fast_ag_dtype_id(theta->dtype());
    if (dt == 0) {
        cuda_fast_affine_grid_4d_f32(
            static_cast<const float*>(theta->mem_ptr), static_cast<float*>(out->mem_ptr),
            theta->shape[0], H, W, align_corners ? 1 : 0);
    } else {
        cuda_fast_affine_grid_4d_16f(
            theta->mem_ptr, out->mem_ptr,
            theta->shape[0], H, W, align_corners ? 1 : 0, dt == 2 ? 1 : 0);
    }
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
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_cat = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");

    const bool widen = (theta->dtype() == ns_float16 || theta->dtype() == ns_bfloat16);
    VarPtr df_h;
    Var* df = dout;
    if (widen || dout->dtype() != ns_float32) {
        df_h = make_unary(dout, ns_float32);
        df = df_h.ptr;
    }
    int64 N = theta->shape[0];
    NanoVector gshape{N, H, W, 2};

    auto make_lin = [&](int64 L) -> VarPtr {
        VarPtr idx = make_index(NanoVector(L), 0, ns_float32);
        if (L <= 1) {
            return make_number(0.0f, idx.ptr);
        }
        float step = 2.0f / static_cast<float>(L - 1);
        float scale = align_corners ? 1.0f : (static_cast<float>(L - 1) / static_cast<float>(L));
        VarPtr a = make_binary(idx.ptr, make_number(step, idx.ptr).ptr, ns_multiply);
        VarPtr b = make_binary(a.ptr, make_number(1.0f, idx.ptr).ptr, ns_subtract);
        if (!align_corners) {
            b = make_binary(b.ptr, make_number(scale, idx.ptr).ptr, ns_multiply);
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
