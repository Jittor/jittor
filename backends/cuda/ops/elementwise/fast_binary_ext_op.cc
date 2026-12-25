// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/elementwise/fast_binary_ext_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastBinaryExtOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_bext_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastBinaryExtOp::FastBinaryExtOp(Var* x, Var* y, int op_code)
    : x(x), y(y), out(nullptr), op_code(op_code) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_binary_ext requires CUDA";
    USER_CHECK(x->dtype() == y->dtype()) << "fast_binary_ext dtype mismatch";
    int dt = fast_bext_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_binary_ext requires float32/float16/bfloat16";

    if (x->shape != y->shape) {
        size_t xd = x->shape.size();
        size_t yd = y->shape.size();
        size_t nd = std::max(xd, yd);
        NanoVector target;
        for (size_t i = 0; i < nd; ++i) {
            int64 xs = (i < nd - xd) ? 1 : x->shape[i - (nd - xd)];
            int64 ys = (i < nd - yd) ? 1 : y->shape[i - (nd - yd)];
            USER_CHECK(xs == ys || xs == 1 || ys == 1)
                << "fast_binary_ext shapes not broadcastable:" << x->shape << "vs" << y->shape;
            target.push_back(xs == 1 ? ys : xs);
        }
        static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");
        VarPtr bx = (x->shape == target) ? VarPtr() : make_broadcast(x, target, NanoVector());
        VarPtr by = (y->shape == target) ? VarPtr() : make_broadcast(y, target, NanoVector());
        forward(ctor(bx ? bx.ptr : x, by ? by.ptr : y, op_code));
        return;
    }

    if (!x->is_contiguous() || !y->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");
        forward(ctor(xc ? xc.ptr : x, yc ? yc.ptr : y, op_code));
        return;
    }

    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(y))) {
        x->set_flag(VarFlags::_needed_by_backward);
        y->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastBinaryExtOp::infer_shape() {
    USER_CHECK(x->shape == y->shape) << "fast_binary_ext shape mismatch";
    out->set_shape(x->shape);
}

void FastBinaryExtOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_bext_dtype_id(x->dtype());
    if (dt == 0) {
        cuda_fast_binary_f32(
            static_cast<FastBinaryOp>(op_code),
            static_cast<const float*>(x->mem_ptr),
            static_cast<const float*>(y->mem_ptr),
            static_cast<float*>(out->mem_ptr), out->num);
    } else {
        cuda_fast_binary_16f(
            static_cast<FastBinaryOp>(op_code),
            x->mem_ptr, y->mem_ptr, out->mem_ptr, out->num, dt == 2 ? 1 : 0);
    }
#else
    USER_ERROR << "fast_binary_ext requires CUDA";
#endif
}

VarPtr FastBinaryExtOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_bext = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");

    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr xf_hold, yf_hold, df_hold;
    Var* xf = x;
    Var* yf = y;
    Var* df = dout;
    if (widen) {
        xf_hold = make_unary(x, ns_float32);
        yf_hold = make_unary(y, ns_float32);
        xf = xf_hold.ptr;
        yf = yf_hold.ptr;
        if (dout->dtype() != ns_float32) {
            df_hold = make_unary(dout, ns_float32);
            df = df_hold.ptr;
        }
    } else if (dout->dtype() != x->dtype()) {
        df_hold = make_unary(dout, x->dtype());
        df = df_hold.ptr;
    }

    auto finish = [&](VarPtr d) -> VarPtr {
        return widen ? make_unary(d.ptr, x->dtype()) : d;
    };

    switch (static_cast<FastBinaryOp>(op_code)) {
        case FastBinaryOp::Atan2: {
            // atan2(y=xf, x=yf): dy = df * x / (x^2 + y^2), dx = -df * y / (x^2 + y^2)
            VarPtr denom = make_binary(
                make_binary(xf, xf, ns_multiply).ptr,
                make_binary(yf, yf, ns_multiply).ptr, ns_add);
            if (v_index == 0) {
                return finish(make_binary(make_binary(df, yf, ns_multiply).ptr, denom.ptr, ns_divide));
            }
            VarPtr neg_df = make_unary(df, ns_negative);
            return finish(make_binary(make_binary(neg_df.ptr, xf, ns_multiply).ptr, denom.ptr, ns_divide));
        }
        case FastBinaryOp::Hypot: {
            VarPtr h = make_bext(xf, yf, (int)FastBinaryOp::Hypot);
            VarPtr z = make_number(0.0f, xf);
            Var* self_in = (v_index == 0) ? xf : yf;
            VarPtr ratio = make_binary(make_binary(df, self_in, ns_multiply).ptr, h.ptr, ns_divide);
            VarPtr is_zero = make_binary(h.ptr, z.ptr, ns_equal);
            return finish(make_ternary(is_zero.ptr, z.ptr, ratio.ptr));
        }
        case FastBinaryOp::LogAddExp: {
            VarPtr diff = (v_index == 0)
                ? make_binary(xf, yf, ns_subtract)
                : make_binary(yf, xf, ns_subtract);
            VarPtr sig = make_unary(diff.ptr, ns_sigmoid);
            return finish(make_binary(df, sig.ptr, ns_multiply));
        }
        default:
            USER_ERROR << "fast_binary_ext: unsupported grad for op_code=" << op_code;
            return nullptr;
    }
}

} // namespace jittor
