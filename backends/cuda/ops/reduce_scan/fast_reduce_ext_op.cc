// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <limits>
#include "ops/reduce_scan/fast_reduce_ext_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastReduceExtOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_rext_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastReduceExtOp::FastReduceExtOp(Var* x, int kind, float64 param, bool keepdims)
    : x(x), out(nullptr), kind(kind), param(static_cast<float>(param)), keepdims(keepdims) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_reduce_ext requires CUDA";
    USER_CHECK(x->shape.size() >= 1) << "fast_reduce_ext requires rank >= 1";
    USER_CHECK(kind >= 0 && kind <= 4) << "fast_reduce_ext invalid kind";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int, float64, bool>("fast_reduce_ext");
        forward(ctor(xc.ptr, kind, param, keepdims));
        return;
    }
    int dt = fast_rext_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_reduce_ext requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        x->set_flag(VarFlags::_needed_by_backward);
        if (kind == 1 || kind == 2 || kind == 3 || kind == 4) {
            out->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

void FastReduceExtOp::infer_shape() {
    if (kind == 4) {
        out->set_shape(x->shape);
        return;
    }
    NanoVector oshape;
    int ndim = static_cast<int>(x->shape.size());
    for (int i = 0; i < ndim - 1; ++i) oshape.push_back(x->shape[i]);
    if (keepdims) oshape.push_back(1);
    out->set_shape(oshape);
    if (oshape.size() == 0) out->set_flag(VarFlags::_is_scalar);
    USER_CHECK(x->shape[ndim - 1] > 0 || out->num == 0)
        << "fast_reduce_ext does not support nonempty output over empty reduction axis";
}

void FastReduceExtOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!x->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t width = x->shape[ndim - 1];
    if (width <= 0) return;
    int64_t rows = x->num / width;
    int dt = fast_rext_dtype_id(x->dtype());
    switch (kind) {
        case 0: // var
        case 1: // std
            if (dt == 0) {
                cuda_fast_var_std_lastdim_f32(
                    static_cast<const float*>(x->mem_ptr),
                    static_cast<float*>(out->mem_ptr),
                    rows, width, param, kind == 1 ? 1 : 0);
            } else {
                cuda_fast_var_std_lastdim_16f(
                    x->mem_ptr, out->mem_ptr,
                    rows, width, param, kind == 1 ? 1 : 0, dt == 2 ? 1 : 0);
            }
            return;
        case 2: // norm_p2
            cuda_fast_norm_p2_lastdim(x->mem_ptr, out->mem_ptr, rows, width, dt);
            return;
        case 3: // logsumexp
            cuda_fast_reduce_lastdim(x->mem_ptr, out->mem_ptr, rows, width, 4, dt, 0);
            return;
        case 4: // normalize_p2
            cuda_fast_normalize_p2_lastdim(x->mem_ptr, out->mem_ptr, rows, width, param, dt);
            return;
        default:
            return;
    }
#else
    USER_ERROR << "fast_reduce_ext requires CUDA";
#endif
}

VarPtr FastReduceExtOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");

    const int ndim = static_cast<int>(x->shape.size());
    const int last = ndim - 1;
    const int64 width = x->shape[last];
    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);

    VarPtr xf_h, df_h, of_h;
    Var* xf = x;
    Var* df = dout;
    Var* of = out_v;
    if (widen) {
        xf_h = make_unary(x, ns_float32);
        xf = xf_h.ptr;
        if (kind == 1 || kind == 2 || kind == 4) {
            of_h = make_unary(out_v, ns_float32);
            of = of_h.ptr;
        }
        if (dout->dtype() != ns_float32) {
            df_h = make_unary(dout, ns_float32);
            df = df_h.ptr;
        }
    } else if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }

    NanoVector keep_shape;
    for (int i = 0; i < (int)x->shape.size(); ++i) keep_shape.push_back(i == last ? 1 : x->shape[i]);
    auto expand_last = [&](Var* t) -> VarPtr {
        VarPtr r = (t->shape == keep_shape) ? VarPtr(t) : make_reshape(t, keep_shape);
        return make_broadcast(r.ptr, x->shape, NanoVector());
    };
    auto finish = [&](VarPtr res) -> VarPtr {
        return widen ? make_unary(res.ptr, x->dtype()) : res;
    };
    auto num = [&](float val) -> VarPtr { return make_number(val, xf); };

    if (kind == 0 || kind == 1) {
        // var / std along last dim
        double denom = static_cast<double>(width) - static_cast<double>(param);
        if (denom <= 0.0) {
            return finish(num(std::numeric_limits<float>::quiet_NaN()));
        }
        float coeff = static_cast<float>(2.0 / denom);
        VarPtr mean = make_reduce(xf, ns_mean, NanoVector(last), true);
        VarPtr mean_b = make_broadcast(mean.ptr, x->shape, NanoVector());
        VarPtr diff = make_binary(xf, mean_b.ptr, ns_subtract);
        VarPtr g_b = expand_last(df);
        if (kind == 1) {
            VarPtr out_b = expand_last(of);
            VarPtr z = num(0.0f);
            VarPtr two_out = make_binary(num(2.0f).ptr, out_b.ptr, ns_multiply);
            VarPtr safe = make_ternary(
                make_binary(out_b.ptr, z.ptr, ns_equal).ptr,
                z.ptr,
                make_binary(g_b.ptr, two_out.ptr, ns_divide).ptr);
            g_b = std::move(safe);
        }
        VarPtr dx = make_binary(
            make_binary(g_b.ptr, num(coeff).ptr, ns_multiply).ptr,
            diff.ptr, ns_multiply);
        return finish(dx);
    }

    if (kind == 2) {
        // norm_p2: dx = dout * x / out (0 where out == 0)
        VarPtr g_b = expand_last(df);
        VarPtr out_b = expand_last(of);
        VarPtr z = num(0.0f);
        VarPtr ratio = make_binary(make_binary(g_b.ptr, xf, ns_multiply).ptr, out_b.ptr, ns_divide);
        return finish(make_ternary(make_binary(out_b.ptr, z.ptr, ns_equal).ptr, z.ptr, ratio.ptr));
    }

    if (kind == 3) {
        // logsumexp: dx = dout * softmax(x). For fp16/bf16, recompute softmax
        // in fp32 rather than using the rounded 16-bit forward output.
        VarPtr g_b = expand_last(df);
        VarPtr p;
        if (widen) {
            VarPtr row_max = make_reduce(xf, ns_maximum, NanoVector(last), true);
            VarPtr row_max_b = make_broadcast(row_max.ptr, x->shape, NanoVector());
            VarPtr shifted = make_binary(xf, row_max_b.ptr, ns_subtract);
            VarPtr ex = make_unary(shifted.ptr, ns_exp);
            VarPtr sum_ex = make_reduce(ex.ptr, ns_add, NanoVector(last), true);
            VarPtr sum_ex_b = make_broadcast(sum_ex.ptr, x->shape, NanoVector());
            p = make_binary(ex.ptr, sum_ex_b.ptr, ns_divide);
        } else {
            VarPtr out_b = expand_last(of);
            p = make_unary(make_binary(xf, out_b.ptr, ns_subtract).ptr, ns_exp);
        }
        return finish(make_binary(g_b.ptr, p.ptr, ns_multiply));
    }

    // kind == 4: normalize_p2: y = x / max(||x||_2, eps)
    VarPtr x2_sum = make_reduce(make_binary(xf, xf, ns_multiply).ptr, ns_add, NanoVector(last), true);
    VarPtr raw_norm = make_unary(x2_sum.ptr, ns_sqrt);
    VarPtr raw_b = make_broadcast(raw_norm.ptr, x->shape, NanoVector());
    VarPtr eps_v = num(param);
    VarPtr clamped_b = make_binary(raw_b.ptr, eps_v.ptr, ns_maximum);
    VarPtr dot = make_reduce(make_binary(df, of, ns_multiply).ptr, ns_add, NanoVector(last), true);
    VarPtr dot_b = make_broadcast(dot.ptr, x->shape, NanoVector());
    VarPtr proj = make_binary(
        make_binary(df, make_binary(of, dot_b.ptr, ns_multiply).ptr, ns_subtract).ptr,
        clamped_b.ptr, ns_divide);
    VarPtr lin = make_binary(df, eps_v.ptr, ns_divide);
    return finish(make_ternary(make_binary(raw_b.ptr, eps_v.ptr, ns_less_equal).ptr, lin.ptr, proj.ptr));
}

} // namespace jittor
