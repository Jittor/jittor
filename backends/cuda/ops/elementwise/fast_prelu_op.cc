// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/elementwise/fast_prelu_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_prelu_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastPreluOp::FastPreluOp(Var* x, Var* weight) : x(x), weight(weight), out(nullptr) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_prelu requires CUDA";
    USER_CHECK(x->dtype() == weight->dtype()) << "fast_prelu dtype mismatch";
    int dt = fast_prelu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_prelu requires float32/float16/bfloat16";
    if (!x->is_contiguous() || !weight->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr wc = weight->is_contiguous() ? VarPtr() : contiguous_storage(weight);
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_prelu");
        forward(ctor(xc ? xc.ptr : x, wc ? wc.ptr : weight));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(weight))) {
        x->set_flag(VarFlags::_needed_by_backward);
        if (!grad_off(x)) {
            weight->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

void FastPreluOp::infer_shape() {
    USER_CHECK(weight->shape.size() <= 1) << "fast_prelu weight must be 0D or 1D";
    int64 wnum = weight->num;
    if (wnum != 1) {
        int ndim = static_cast<int>(x->shape.size());
        USER_CHECK(ndim >= 2 && x->shape[1] == wnum)
            << "fast_prelu weight size mismatch";
    }
    out->set_shape(x->shape);
}

void FastPreluOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int per_channel = (weight->num > 1) ? 1 : 0;
    int64_t C = per_channel ? x->shape[1] : 1;
    int64_t inner = 1;
    if (per_channel) {
        for (int i = 2; i < (int)x->shape.size(); ++i) inner *= x->shape[i];
    }
    cuda_fast_prelu(
        x->mem_ptr, weight->mem_ptr, out->mem_ptr,
        out->num, C, inner, per_channel, fast_prelu_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_prelu requires CUDA";
#endif
}

VarPtr FastPreluOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");

    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr xf_h, wf_h, df_h;
    Var* xf = x;
    Var* wf = weight;
    Var* df = dout;
    if (widen) {
        xf_h = make_unary(x, ns_float32);
        wf_h = make_unary(weight, ns_float32);
        xf = xf_h.ptr;
        wf = wf_h.ptr;
        if (dout->dtype() != ns_float32) {
            df_h = make_unary(dout, ns_float32);
            df = df_h.ptr;
        }
    } else if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }

    VarPtr zero = make_number(0.0f, xf);
    VarPtr pos = make_binary(xf, zero.ptr, ns_greater);
    const bool per_channel = (weight->num > 1);
    const int ndim = static_cast<int>(x->shape.size());

    if (v_index == 0) {
        NanoVector wshape;
        for (int i = 0; i < ndim; ++i)
            wshape.push_back((per_channel && i == 1) ? x->shape[1] : 1);
        VarPtr wr = make_reshape(wf, wshape);
        VarPtr wb = make_broadcast(wr.ptr, x->shape, NanoVector());
        VarPtr dx = make_ternary(pos.ptr, df, make_binary(df, wb.ptr, ns_multiply).ptr);
        return widen ? make_unary(dx.ptr, x->dtype()) : dx;
    }

    // v_index == 1: grad w.r.t. weight
    VarPtr elem = make_ternary(pos.ptr, zero.ptr, make_binary(df, xf, ns_multiply).ptr);
    NanoVector reduce_dims;
    for (int i = 0; i < ndim; ++i) {
        if (!per_channel || i != 1) reduce_dims.push_back(i);
    }
    VarPtr dw = reduce_dims.size()
        ? make_reduce(elem.ptr, ns_add, reduce_dims, false)
        : elem;
    if (dw->shape != weight->shape) {
        dw = make_reshape(dw.ptr, weight->shape);
    }
    return widen ? make_unary(dw.ptr, weight->dtype()) : dw;
}

} // namespace jittor
