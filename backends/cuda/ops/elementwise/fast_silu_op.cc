// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/elementwise/fast_silu_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastSiluOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static int fast_silu_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastSiluOp::FastSiluOp(Var* x) : x(x), y(nullptr), out(nullptr) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*>("fast_silu");
        forward(ctor(xc.ptr));
        return;
    }
    int dt = fast_silu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    // Match the ready-input path for frozen tensors. A temporarily disabled
    // leaf still follows the edge snapshot rules in Op::init.
    if (x->is_stop_grad()) {
        out->set_stop_grad();
    } else if (!runtime_flag_no_grad() && !x->flag(VarFlags::_requires_grad_disabled)) {
        x->set_flag(VarFlags::_needed_by_backward);
    }
}

FastSiluOp::FastSiluOp(Var* x, Var* y) : x(x), y(y), out(nullptr) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    USER_CHECK(x->dtype() == y->dtype()) << "fast_silu fused mul dtype mismatch";
    if (!x->is_contiguous() || !y->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_silu");
        forward(ctor(xc ? xc.ptr : x, yc ? yc.ptr : y));
        return;
    }
    int dt = fast_silu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (x->is_stop_grad() && y->is_stop_grad()) {
        out->set_stop_grad();
    } else if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(y))) {
        x->set_flag(VarFlags::_needed_by_backward);
        if (!grad_off(x)) {
            y->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

VarPtr FastSiluOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    (void)out;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr xf_hold, df_hold;
    Var* xf = x;
    Var* df = dout;
    if (widen) {
        xf_hold = make_unary(x, ns_float32);
        xf = xf_hold.ptr;
        if (dout->dtype() != ns_float32) {
            df_hold = make_unary(dout, ns_float32);
            df = df_hold.ptr;
        }
    } else if (dout->dtype() != x->dtype()) {
        df_hold = make_unary(dout, x->dtype());
        df = df_hold.ptr;
    }
    VarPtr sig = make_unary(xf, ns_sigmoid);
    if (y && v_index == 1) {
        VarPtr s = make_binary(xf, sig.ptr, ns_multiply);
        VarPtr dy = make_binary(df, s.ptr, ns_multiply);
        return widen ? make_unary(dy.ptr, y->dtype()) : dy;
    }
    VarPtr one = make_number(1.0f, xf);
    VarPtr zero = make_number(0.0f, xf);
    VarPtr neg88 = make_number(-88.0f, xf);
    VarPtr one_minus_sig = make_binary(one.ptr, sig.ptr, ns_subtract);
    VarPtr x_oms = make_binary(xf, one_minus_sig.ptr, ns_multiply);
    VarPtr inner = make_binary(one.ptr, x_oms.ptr, ns_add);
    VarPtr dsilu_raw = make_binary(sig.ptr, inner.ptr, ns_multiply);
    VarPtr under = make_binary(xf, neg88.ptr, ns_less);
    VarPtr dsilu = make_ternary(under.ptr, zero.ptr, dsilu_raw.ptr);
    Var* scale = df;
    VarPtr scale_hold;
    if (y) {
        VarPtr yf_hold;
        Var* yf = y;
        if (widen) {
            yf_hold = make_unary(y, ns_float32);
            yf = yf_hold.ptr;
        }
        scale_hold = make_binary(df, yf, ns_multiply);
        scale = scale_hold.ptr;
    }
    VarPtr dx = make_binary(scale, dsilu.ptr, ns_multiply);
    return widen ? make_unary(dx.ptr, x->dtype()) : dx;
}

void FastSiluOp::infer_shape() {
    if (y) USER_CHECK(x->shape == y->shape) << "fast_silu fused mul shape mismatch";
    out->set_shape(x->shape);
}

void FastSiluOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_silu_dtype_id(x->dtype());
    if (y) {
        cuda_fast_silu_mul(x->mem_ptr, y->mem_ptr, out->mem_ptr, out->num, dt);
    } else {
        cuda_fast_silu(x->mem_ptr, out->mem_ptr, out->num, dt);
    }
#else
    USER_ERROR << "fast_silu requires CUDA";
#endif
}

} // namespace jittor
