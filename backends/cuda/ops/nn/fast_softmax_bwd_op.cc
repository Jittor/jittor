// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_softmax_bwd_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_smb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastSoftmaxBwdOp::FastSoftmaxBwdOp(Var* y, Var* dy, int d, bool is_log)
    : y(y), dy(dy), out(nullptr), dim(d), is_log(is_log) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_softmax_bwd requires CUDA";
    int ndim = static_cast<int>(y->shape.size());
    USER_CHECK(ndim > 0) << "fast_softmax_bwd requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_softmax_bwd dim out of range";
    for (int i = dim + 1; i < ndim; ++i) {
        USER_CHECK(y->shape[i] == 1) << "fast_softmax_bwd requires trailing contiguous dim";
    }
    USER_CHECK(y->dtype() == dy->dtype()) << "fast_softmax_bwd dtype mismatch";
    if (!y->is_contiguous() || !dy->is_contiguous()) {
        VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
        VarPtr dyc = dy->is_contiguous() ? VarPtr() : contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_softmax_bwd");
        forward(ctor(yc ? yc.ptr : y, dyc ? dyc.ptr : dy, dim, is_log));
        return;
    }
    int dt = fast_smb_dtype_id(y->dtype());
    USER_CHECK(dt >= 0) << "fast_softmax_bwd requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, y->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!runtime_flag_no_grad() && !(grad_off(y) && grad_off(dy))) {
        y->set_flag(VarFlags::_needed_by_backward);
        dy->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastSoftmaxBwdOp::infer_shape() {
    USER_CHECK(y->shape == dy->shape) << "fast_softmax_bwd shape mismatch";
    out->set_shape(y->shape);
}

void FastSoftmaxBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t width = y->shape[dim];
    if (width <= 0) return;
    int64_t rows = y->num / width;
    cuda_fast_softmax_bwd(
        y->mem_ptr, dy->mem_ptr, out->mem_ptr,
        rows, width, is_log ? 1 : 0, fast_smb_dtype_id(y->dtype()));
#else
    USER_ERROR << "fast_softmax_bwd requires CUDA";
#endif
}

VarPtr FastSoftmaxBwdOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    // 2nd-order derivatives of:
    //   softmax bwd:     f(y, dy) = y * (dy - sum(y * dy))
    //   log_softmax bwd: f(y, dy) = dy - exp(y) * sum(dy)
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");

    const bool widen = (y->dtype() == ns_float16 || y->dtype() == ns_bfloat16);
    VarPtr yf_h, dyf_h, gf_h;
    Var* yf = y;
    Var* dyf = dy;
    Var* gf = dout;
    if (widen) {
        yf_h = make_unary(y, ns_float32);
        dyf_h = make_unary(dy, ns_float32);
        yf = yf_h.ptr;
        dyf = dyf_h.ptr;
        if (dout->dtype() != ns_float32) {
            gf_h = make_unary(dout, ns_float32);
            gf = gf_h.ptr;
        }
    } else if (dout->dtype() != y->dtype()) {
        gf_h = make_unary(dout, y->dtype());
        gf = gf_h.ptr;
    }

    auto sum_keep = [&](Var* t) -> VarPtr {
        VarPtr r = make_reduce(t, ns_add, NanoVector(dim), true);
        return make_broadcast(r.ptr, y->shape, NanoVector());
    };
    auto finish = [&](VarPtr res) -> VarPtr {
        return widen ? make_unary(res.ptr, y->dtype()) : res;
    };

    if (is_log) {
        VarPtr ey = make_unary(yf, ns_exp);
        if (v_index == 0) {
            // dL/dy = -gf * exp(y) * sum(dy)
            VarPtr sdy = sum_keep(dyf);
            VarPtr prod = make_binary(make_binary(gf, ey.ptr, ns_multiply).ptr, sdy.ptr, ns_multiply);
            return finish(make_unary(prod.ptr, ns_negative));
        }
        // dL/d(dy) = gf - sum(gf * exp(y))
        VarPtr sgey = sum_keep(make_binary(gf, ey.ptr, ns_multiply).ptr);
        return finish(make_binary(gf, sgey.ptr, ns_subtract));
    }

    VarPtr sgy = sum_keep(make_binary(gf, yf, ns_multiply).ptr);
    if (v_index == 0) {
        // dL/dy = gf * (dy - sum(y * dy)) - dy * sum(gf * y)
        VarPtr sdyy = sum_keep(make_binary(dyf, yf, ns_multiply).ptr);
        VarPtr term1 = make_binary(gf, make_binary(dyf, sdyy.ptr, ns_subtract).ptr, ns_multiply);
        VarPtr term2 = make_binary(dyf, sgy.ptr, ns_multiply);
        return finish(make_binary(term1.ptr, term2.ptr, ns_subtract));
    }
    // dL/d(dy) = y * (gf - sum(gf * y))
    return finish(make_binary(yf, make_binary(gf, sgy.ptr, ns_subtract).ptr, ns_multiply));
}

} // namespace jittor
