// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/linalg/fast_linalg_pair_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_lp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastLinalgPairOp::FastLinalgPairOp(Var* a, Var* b, int d, int mode)
    : a(a), b(b), out(nullptr), dim(d), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_linalg_pair requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 4) << "fast_linalg_pair invalid mode";
    USER_CHECK(a->dtype() == b->dtype()) << "fast_linalg_pair dtype mismatch";
    int dt = fast_lp_dtype_id(a->dtype());
    USER_CHECK(dt >= 0) << "fast_linalg_pair requires float32/float16/bfloat16";
    if (mode == 0) {
        USER_CHECK(a->shape.size() == 1 && b->shape.size() == 1) << "outer requires 1D inputs";
    } else if (mode == 1) {
        USER_CHECK(a->shape.size() == 2 && b->shape.size() == 2) << "kron_2d requires 2D inputs";
    } else if (mode == 2) {
        USER_CHECK(a->shape.size() == 2 && b->shape.size() == 1 && a->shape[1] == b->shape[0])
            << "mv shape mismatch";
    } else if (mode == 4) {
        USER_CHECK(a->shape.size() == 2 && b->shape.size() == 2 && a->shape[1] == b->shape[1])
            << "inner_2d shape mismatch";
    } else {
        USER_CHECK(a->shape == b->shape && a->shape.size() >= 1) << "cross shape mismatch";
        int nd = static_cast<int>(a->shape.size());
        if (dim < 0) dim += nd;
        USER_CHECK(dim >= 0 && dim < nd && a->shape[dim] == 3) << "cross dim size must be 3";
    }
    if (!a->is_contiguous() || !b->is_contiguous()) {
        VarPtr ac = a->is_contiguous() ? VarPtr(a) : contiguous_storage(a);
        VarPtr bc = b->is_contiguous() ? VarPtr(b) : contiguous_storage(b);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_linalg_pair");
        forward(ctor(ac.ptr, bc.ptr, dim, mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, a->dtype());
    bool grad_off = runtime_flag_no_grad()
        || ((a->is_stop_grad() || a->flag(VarFlags::_requires_grad_disabled))
            && (b->is_stop_grad() || b->flag(VarFlags::_requires_grad_disabled)));
    if (!grad_off) {
        a->set_flag(VarFlags::_needed_by_backward);
        b->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastLinalgPairOp::infer_shape() {
    if (mode == 0) {
        out->set_shape({a->shape[0], b->shape[0]});
    } else if (mode == 1) {
        out->set_shape({a->shape[0] * b->shape[0], a->shape[1] * b->shape[1]});
    } else if (mode == 2) {
        out->set_shape({a->shape[0]});
    } else if (mode == 4) {
        out->set_shape({a->shape[0], b->shape[0]});
    } else {
        out->set_shape(a->shape);
    }
}

void FastLinalgPairOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_lp_dtype_id(a->dtype());
    if (mode == 0) {
        cuda_fast_outer(a->mem_ptr, b->mem_ptr, out->mem_ptr, a->shape[0], b->shape[0], dt);
    } else if (mode == 1) {
        cuda_fast_kron_2d(
            a->mem_ptr, b->mem_ptr, out->mem_ptr,
            a->shape[0], a->shape[1], b->shape[0], b->shape[1], dt);
    } else if (mode == 2) {
        if (a->shape[1] == 0) {
            cuda_fast_inner_2d(a->mem_ptr, b->mem_ptr, out->mem_ptr, a->shape[0], 1, 0, dt);
        } else {
            cuda_fast_mv(a->mem_ptr, b->mem_ptr, out->mem_ptr, a->shape[0], a->shape[1], dt);
        }
    } else if (mode == 4) {
        cuda_fast_inner_2d(
            a->mem_ptr, b->mem_ptr, out->mem_ptr,
            a->shape[0], b->shape[0], a->shape[1], dt);
    } else {
        int nd = static_cast<int>(a->shape.size());
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < dim; ++i) outer *= a->shape[i];
        for (int i = dim + 1; i < nd; ++i) inner *= a->shape[i];
        if (dt == 0) {
            cuda_fast_cross_f32(
                static_cast<const float*>(a->mem_ptr), static_cast<const float*>(b->mem_ptr),
                static_cast<float*>(out->mem_ptr), outer, inner);
        } else {
            cuda_fast_cross_16f(a->mem_ptr, b->mem_ptr, out->mem_ptr, outer, inner, dt == 2 ? 1 : 0);
        }
    }
#else
    USER_ERROR << "fast_linalg_pair requires CUDA";
#endif
}

VarPtr FastLinalgPairOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_lp = op_constructor<VarPtr, Var*, Var*, int, int>("fast_linalg_pair");

    if (mode == 4) {
        // inner_2d(a[M,K], b[N,K]): dL/da = dout @ b, dL/db = dout^T @ a
        static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");
        VarPtr df_h;
        Var* df = dout;
        if (dout->dtype() != a->dtype()) {
            df_h = make_unary(dout, a->dtype());
            df = df_h.ptr;
        }
        if (v_index == 0) {
            VarPtr bt = make_transpose(b, NanoVector(1, 0));
            return make_lp(df, bt.ptr, 0, 4);
        }
        VarPtr dft = make_transpose(df, NanoVector(1, 0));
        VarPtr at = make_transpose(a, NanoVector(1, 0));
        return make_lp(dft.ptr, at.ptr, 0, 4);
    }
    if (mode == 3) {
        // cross(a, b): dL/da = cross(b, dout), dL/db = cross(dout, a)
        VarPtr df_h;
        Var* df = dout;
        if (dout->dtype() != a->dtype()) {
            df_h = make_unary(dout, a->dtype());
            df = df_h.ptr;
        }
        return (v_index == 0) ? make_lp(b, df, dim, 3) : make_lp(df, a, dim, 3);
    }
    if (mode == 0 && v_index == 0) {
        // outer(a, b): dL/da = mv(dout, b)
        VarPtr df_h;
        Var* df = dout;
        if (dout->dtype() != a->dtype()) {
            df_h = make_unary(dout, a->dtype());
            df = df_h.ptr;
        }
        return make_lp(df, b, 0, 2);
    }
    if (mode == 2 && v_index == 0) {
        // mv(mat, vec): dL/dmat = outer(dout, vec)
        VarPtr df_h;
        Var* df = dout;
        if (dout->dtype() != a->dtype()) {
            df_h = make_unary(dout, a->dtype());
            df = df_h.ptr;
        }
        return make_lp(df, b, 0, 0);
    }

    const bool widen = (a->dtype() == ns_float16 || a->dtype() == ns_bfloat16);
    VarPtr af_h, bf_h, df_h;
    Var* af = a;
    Var* bf = b;
    Var* df = dout;
    if (widen) {
        af_h = make_unary(a, ns_float32);
        bf_h = make_unary(b, ns_float32);
        af = af_h.ptr;
        bf = bf_h.ptr;
        if (dout->dtype() != ns_float32) {
            df_h = make_unary(dout, ns_float32);
            df = df_h.ptr;
        }
    } else if (dout->dtype() != a->dtype()) {
        df_h = make_unary(dout, a->dtype());
        df = df_h.ptr;
    }

    if (mode == 0) {
        // outer(a, b): dL/db = sum_i a[i] * dout[i, j]
        int64 M = a->shape[0], N = b->shape[0];
        VarPtr ab = make_broadcast(make_reshape(af, NanoVector(M, 1)).ptr, NanoVector(M, N), NanoVector());
        VarPtr db = make_reduce(make_binary(ab.ptr, df, ns_multiply).ptr, ns_add, NanoVector(0), false);
        return widen ? make_unary(db.ptr, a->dtype()) : db;
    }
    if (mode == 2) {
        // mv(mat, vec): dL/dvec = sum_i dout[i] * mat[i, k]
        int64 M = a->shape[0], K = a->shape[1];
        VarPtr gb = make_broadcast(make_reshape(df, NanoVector(M, 1)).ptr, NanoVector(M, K), NanoVector());
        VarPtr dv = make_reduce(make_binary(gb.ptr, af, ns_multiply).ptr, ns_add, NanoVector(0), false);
        return widen ? make_unary(dv.ptr, a->dtype()) : dv;
    }
    // mode == 1: kron_2d(a, b)
    int64 ah = a->shape[0], aw = a->shape[1], bh = b->shape[0], bw = b->shape[1];
    NanoVector g4s{ah, bh, aw, bw};
    VarPtr g4 = make_reshape(df, g4s);
    if (v_index == 0) {
        VarPtr b4 = make_broadcast(make_reshape(bf, NanoVector(1, bh, 1, bw)).ptr, g4s, NanoVector());
        VarPtr da = make_reduce(make_binary(g4.ptr, b4.ptr, ns_multiply).ptr, ns_add, NanoVector(1, 3), false);
        return widen ? make_unary(da.ptr, a->dtype()) : da;
    }
    VarPtr a4 = make_broadcast(make_reshape(af, NanoVector(ah, 1, aw, 1)).ptr, g4s, NanoVector());
    VarPtr db = make_reduce(make_binary(g4.ptr, a4.ptr, ns_multiply).ptr, ns_add, NanoVector(0, 2), false);
    return widen ? make_unary(db.ptr, a->dtype()) : db;
}

} // namespace jittor
