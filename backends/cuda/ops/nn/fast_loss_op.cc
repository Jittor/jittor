// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_loss_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastLossOp)

DECLARE_FLAG(bool, no_grad);

static inline int fast_loss_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastLossOp::FastLossOp(
    Var* x, Var* target, int loss_kind, float64 param, int red_mode
) : x(x), target(target), out(nullptr), loss_kind(loss_kind),
    param(static_cast<float>(param)), red_mode(red_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_loss requires CUDA";
    USER_CHECK(x->dtype() == target->dtype()) << "fast_loss dtype mismatch";
    int dt = fast_loss_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_loss requires float32/float16/bfloat16";
    USER_CHECK(loss_kind >= 0 && loss_kind <= 7) << "fast_loss invalid loss_kind";
    USER_CHECK(red_mode >= 0 && red_mode <= 3) << "fast_loss invalid red_mode";
    if (!x->is_contiguous() || !target->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr tc = target->is_contiguous() ? VarPtr() : contiguous_storage(target);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int, float64, int>("fast_loss");
        forward(ctor(xc ? xc.ptr : x, tc ? tc.ptr : target, loss_kind, param, red_mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!no_grad && !(grad_off(x) && grad_off(target))) {
        x->set_flag(VarFlags::_needed_by_backward);
        target->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastLossOp::infer_shape() {
    USER_CHECK(x->shape == target->shape) << "fast_loss shape mismatch";
    if (red_mode == 0) {
        out->set_shape(x->shape);
    } else {
        out->set_shape(NanoVector());
        out->set_flag(VarFlags::_is_scalar);
    }
}

void FastLossOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int64_t n = x->num;
    if (n <= 0) return;
    int dt = fast_loss_dtype_id(x->dtype());
    int64_t batch_div = (red_mode == 3 && x->shape.size() > 0 && x->shape[0] > 0) ? x->shape[0] : 1;
    if (red_mode == 0) {
        cuda_fast_pointwise_loss(
            x->mem_ptr, target->mem_ptr, out->mem_ptr, nullptr,
            n, 0, loss_kind, param, 0, dt, batch_div);
    } else {
        int n_blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 256));
        if (n_blocks < 1) n_blocks = 1;
        auto tmp = runtime_executor().alloc_temp(static_cast<size_t>(n_blocks) * sizeof(float));
        cuda_fast_pointwise_loss(
            x->mem_ptr, target->mem_ptr, out->mem_ptr, static_cast<float*>(tmp.ptr),
            n, n_blocks, loss_kind, param, red_mode, dt, batch_div);
    }
#else
    USER_ERROR << "fast_loss requires CUDA";
#endif
}

VarPtr FastLossOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_uext = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");

    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr xf_h, tf_h, df_h;
    Var* xf = x;
    Var* tf = target;
    Var* df = dout;
    if (widen) {
        xf_h = make_unary(x, ns_float32);
        tf_h = make_unary(target, ns_float32);
        xf = xf_h.ptr;
        tf = tf_h.ptr;
        if (dout->dtype() != ns_float32) {
            df_h = make_unary(dout, ns_float32);
            df = df_h.ptr;
        }
    } else if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }

    auto num = [&](float val) -> VarPtr { return make_number(val, xf); };
    VarPtr g_hold;
    Var* g = df;
    if (red_mode != 0) {
        g_hold = make_broadcast(df, x->shape, NanoVector());
        if (red_mode == 2) {
            float inv = (x->num > 0) ? (1.0f / static_cast<float>(x->num)) : 0.0f;
            g_hold = make_binary(g_hold.ptr, num(inv).ptr, ns_multiply);
        } else if (red_mode == 3) {
            float inv = (x->shape.size() > 0 && x->shape[0] > 0)
                ? (1.0f / static_cast<float>(x->shape[0])) : 0.0f;
            g_hold = make_binary(g_hold.ptr, num(inv).ptr, ns_multiply);
        }
        g = g_hold.ptr;
    }

    auto finish = [&](VarPtr res) -> VarPtr {
        return widen ? make_unary(res.ptr, x->dtype()) : res;
    };

    switch (loss_kind) {
        case 0: { // smooth_l1 (beta = param)
            VarPtr diff = make_binary(xf, tf, ns_subtract);
            VarPtr ad = make_unary(diff.ptr, ns_abs);
            VarPtr sgn = make_uext(diff.ptr, (int)FastUnaryOp::Sign, 0.0, 0.0, 0);
            VarPtr quad = make_binary(diff.ptr, num(1.0f / param).ptr, ns_multiply);
            VarPtr local = make_ternary(make_binary(ad.ptr, num(param).ptr, ns_less).ptr, quad.ptr, sgn.ptr);
            VarPtr gx = make_binary(g, local.ptr, ns_multiply);
            return finish(v_index == 0 ? gx : make_unary(gx.ptr, ns_negative));
        }
        case 1: { // huber (delta = param)
            VarPtr diff = make_binary(xf, tf, ns_subtract);
            VarPtr ad = make_unary(diff.ptr, ns_abs);
            VarPtr sgn = make_uext(diff.ptr, (int)FastUnaryOp::Sign, 0.0, 0.0, 0);
            VarPtr lin = make_binary(num(param).ptr, sgn.ptr, ns_multiply);
            VarPtr local = make_ternary(make_binary(ad.ptr, num(param).ptr, ns_less).ptr, diff.ptr, lin.ptr);
            VarPtr gx = make_binary(g, local.ptr, ns_multiply);
            return finish(v_index == 0 ? gx : make_unary(gx.ptr, ns_negative));
        }
        case 2: { // binary_cross_entropy
            VarPtr one = num(1.0f);
            VarPtr omx = make_binary(one.ptr, xf, ns_subtract);
            if (v_index == 0) {
                VarPtr eps = num(1e-12f);
                VarPtr denom = make_binary(make_binary(xf, omx.ptr, ns_multiply).ptr, eps.ptr, ns_maximum);
                VarPtr numer = make_binary(xf, tf, ns_subtract);
                return finish(make_binary(make_binary(g, numer.ptr, ns_multiply).ptr, denom.ptr, ns_divide));
            }
            VarPtr eps44 = num(1e-44f);
            VarPtr m100 = num(-100.0f);
            VarPtr li = make_binary(make_unary(make_binary(xf, eps44.ptr, ns_maximum).ptr, ns_log).ptr, m100.ptr, ns_maximum);
            VarPtr l1 = make_binary(make_unary(make_binary(omx.ptr, eps44.ptr, ns_maximum).ptr, ns_log).ptr, m100.ptr, ns_maximum);
            return finish(make_binary(g, make_binary(l1.ptr, li.ptr, ns_subtract).ptr, ns_multiply));
        }
        case 3: { // mse
            VarPtr diff = make_binary(xf, tf, ns_subtract);
            VarPtr gx = make_binary(g, make_binary(num(2.0f).ptr, diff.ptr, ns_multiply).ptr, ns_multiply);
            return finish(v_index == 0 ? gx : make_unary(gx.ptr, ns_negative));
        }
        case 4: { // l1
            VarPtr diff = make_binary(xf, tf, ns_subtract);
            VarPtr sgn = make_uext(diff.ptr, (int)FastUnaryOp::Sign, 0.0, 0.0, 0);
            VarPtr gx = make_binary(g, sgn.ptr, ns_multiply);
            return finish(v_index == 0 ? gx : make_unary(gx.ptr, ns_negative));
        }
        case 5: { // kl_div (log_target = False)
            if (v_index == 0) {
                return finish(make_unary(make_binary(g, tf, ns_multiply).ptr, ns_negative));
            }
            VarPtr st = make_binary(tf, num(1e-12f).ptr, ns_maximum);
            VarPtr lt = make_unary(st.ptr, ns_log);
            VarPtr d = make_binary(make_binary(lt.ptr, num(1.0f).ptr, ns_add).ptr, xf, ns_subtract);
            return finish(make_binary(g, d.ptr, ns_multiply));
        }
        case 6: { // kl_div (log_target = True)
            VarPtr et = make_unary(tf, ns_exp);
            if (v_index == 0) {
                return finish(make_unary(make_binary(g, et.ptr, ns_multiply).ptr, ns_negative));
            }
            VarPtr d = make_binary(make_binary(tf, num(1.0f).ptr, ns_add).ptr, xf, ns_subtract);
            return finish(make_binary(make_binary(g, et.ptr, ns_multiply).ptr, d.ptr, ns_multiply));
        }
        case 7: { // bce_with_logits
            VarPtr cx = make_uext(xf, (int)FastUnaryOp::Clamp, -50.0, 50.0, 3);
            if (v_index == 0) {
                VarPtr sig = make_unary(cx.ptr, ns_sigmoid);
                VarPtr raw = make_binary(g, make_binary(sig.ptr, tf, ns_subtract).ptr, ns_multiply);
                VarPtr in_b = make_binary(
                    make_binary(xf, num(-50.0f).ptr, ns_greater_equal).ptr,
                    make_binary(xf, num(50.0f).ptr, ns_less_equal).ptr,
                    ns_logical_and);
                return finish(make_ternary(in_b.ptr, raw.ptr, num(0.0f).ptr));
            }
            return finish(make_unary(make_binary(g, cx.ptr, ns_multiply).ptr, ns_negative));
        }
        default:
            USER_ERROR << "fast_loss: invalid loss_kind=" << loss_kind;
            return nullptr;
    }
}

} // namespace jittor
