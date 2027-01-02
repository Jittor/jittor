// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include "ops/elementwise/fast_unary_ext_op.h"
#include "core/var.h"
#include "core/grad.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastUnaryExtOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

bool current_grad_create_graph();
static inline bool grad_seed_requires_grad(Var* v) {
    if (!v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled)) return false;
    if (!v->input() && !v->flag(VarFlags::_explicit_requires_grad)) return false;
    if (v->autograd_alias && v->autograd_alias->requires_grad()) return true;
    if (!v->input()) return false;
    for (auto& edge : v->input()->_inputs) {
        if (edge.reverse().index >= 0 && grad_seed_requires_grad(edge.node->var())) return true;
    }
    return false;
}

// Bit 2 of flags_arg (bits 0..1 are Clamp has_min/has_max) opts into
// PyTorch's in-place output-based backward (`is_result=true`) for
// LeakyRelu / Elu / Celu / Selu. Out-of-place callers pass 0 so grad()
// preserves exact FP32-opmath input-based derivatives and allows later
// in-place mutation of the output tensor.
static constexpr int kFastUnaryKernelFlagsMask = 0x3;
static constexpr int kFastUnaryUseOutputGrad = 1 << 2;

static inline int fast_uext_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

enum class FastUextGradDep {
    None,
    Input,
    Output,
};

// Classify which tensor (if any) each op reads in grad(), matching PyTorch
// derivatives.yaml:
// - Trunc/Sign/Deg2Rad/Rad2Deg need neither x nor out.
// - Exp2/Expm1/Rsqrt/Reciprocal always differentiate from out (both OOP & IP).
// - LeakyRelu/Elu/Celu/Selu differentiate from out ONLY when explicitly
//   requested for in-place execution (kFastUnaryUseOutputGrad); OOP stays
//   input-based for full FP32-opmath precision and output-mutation safety.
// - All other ops (Hardtanh, Hardsigmoid, Clamp, Hardswish, Mish, Gelu, ...)
//   stay input-based.
static inline FastUextGradDep fast_uext_grad_dep(FastUnaryOp op, int flags_arg) {
    const bool use_output_grad = (flags_arg & kFastUnaryUseOutputGrad) != 0;
    switch (op) {
        case FastUnaryOp::Trunc:
        case FastUnaryOp::Sign:
        case FastUnaryOp::Deg2Rad:
        case FastUnaryOp::Rad2Deg:
            return FastUextGradDep::None;
        case FastUnaryOp::Exp2:
        case FastUnaryOp::Expm1:
        case FastUnaryOp::Rsqrt:
        case FastUnaryOp::Reciprocal:
            return FastUextGradDep::Output;
        case FastUnaryOp::LeakyRelu:
        case FastUnaryOp::Elu:
        case FastUnaryOp::Celu:
        case FastUnaryOp::Selu:
            return use_output_grad ? FastUextGradDep::Output : FastUextGradDep::Input;
        default:
            return FastUextGradDep::Input;
    }
}

FastUnaryExtOp::FastUnaryExtOp(
    Var* x, int op_code, float64 p0, float64 p1, int flags_arg
) : x(x), out(nullptr), op_code(op_code),
    p0(static_cast<float>(p0)), p1(static_cast<float>(p1)), flags_arg(flags_arg) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_unary_ext requires CUDA";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
        if (!grad_off && autograd_policy.preserve_requires_grad_on_assignment
                && fast_uext_grad_dep(static_cast<FastUnaryOp>(op_code), flags_arg) == FastUextGradDep::Input) {
            xc->set_storage_version(x->storage_version_token());
        }
        static auto ctor = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
        forward(ctor(xc.ptr, op_code, p0, p1, flags_arg));
        return;
    }
    int dt = fast_uext_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_unary_ext requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        const auto dep = fast_uext_grad_dep(static_cast<FastUnaryOp>(op_code), flags_arg);
        if (dep == FastUextGradDep::Input) {
            x->set_flag(VarFlags::_needed_by_backward);
        } else if (dep == FastUextGradDep::Output) {
            out->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

void FastUnaryExtOp::infer_shape() {
    out->set_shape(x->shape);
}

string FastUnaryExtOp::grad_fn_name() const {
    switch (static_cast<FastUnaryOp>(op_code)) {
        case FastUnaryOp::Sign:
            return "unary.sign";
        case FastUnaryOp::Trunc:
            return "unary.trunc";
        default:
            return "";
    }
}

void FastUnaryExtOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_uext_dtype_id(x->dtype());
    const int kflags = flags_arg & kFastUnaryKernelFlagsMask;
    if (dt == 0) {
        cuda_fast_unary_f32(
            static_cast<FastUnaryOp>(op_code),
            static_cast<const float*>(x->mem_ptr),
            static_cast<float*>(out->mem_ptr),
            out->num, p0, p1, kflags);
    } else {
        cuda_fast_unary_16f(
            static_cast<FastUnaryOp>(op_code),
            x->mem_ptr, out->mem_ptr,
            out->num, p0, p1, kflags, dt == 2 ? 1 : 0);
    }
#else
    USER_ERROR << "fast_unary_ext requires CUDA";
#endif
}

VarPtr FastUnaryExtOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
    static auto make_broadcast_to = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
    static auto make_uext = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");

    const NanoString dt = out_v->dtype();
    const bool widen = (dt == ns_float16 || dt == ns_bfloat16);
    const auto op = static_cast<FastUnaryOp>(op_code);
    const auto dep = fast_uext_grad_dep(op, flags_arg);

    // Keep the fused rounding points for the first-order CUDA VJP. A
    // differentiable backward still needs the primitive graph below.
    if (op == FastUnaryOp::GeluTanh && !current_grad_create_graph()
            && x->dtype() == dout->dtype() && x->shape == dout->shape) {
        static auto make_bext = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");
        return make_bext(x, dout, static_cast<int>(FastBinaryOp::GeluTanhBackward));
    }

    VarPtr srcf_hold, df_hold;
    Var* df = dout;
    if (widen) {
        if (dout->dtype() != ns_float32) {
            df_hold = make_unary(dout, ns_float32);
            df = df_hold.ptr;
        }
    } else if (dout->dtype() != dt) {
        df_hold = make_unary(dout, dt);
        df = df_hold.ptr;
    }

    Var* xf = nullptr;
    Var* yf = nullptr;
    if (dep == FastUextGradDep::Input) {
        if (widen) {
            srcf_hold = make_unary(x, ns_float32);
            xf = srcf_hold.ptr;
        } else {
            xf = x;
        }
    } else if (dep == FastUextGradDep::Output) {
        if (widen) {
            srcf_hold = make_unary(out_v, ns_float32);
            yf = srcf_hold.ptr;
        } else {
            yf = out_v;
        }
    }

    auto finish = [&](VarPtr dx) -> VarPtr {
        return widen ? make_unary(dx.ptr, dt) : dx;
    };
    auto num = [&](float val) -> VarPtr { return make_number(val, df); };

    // Attach a differentiable zero-slope edge to `ref` without arithmetic on
    // `ref` (so +-inf and NaN never poison `dx`), matching PyTorch's default
    // double backward (`create_graph=True`) without `materialize_grads`.
    auto attach_zero_grad_edge = [&](VarPtr dx, Var* ref) -> VarPtr {
        if (runtime_flag_no_grad() || !ref || ref->is_stop_grad()) return dx;
        bool false_val = false;
        VarPtr f = make_array(&false_val, {}, ns_bool);
        f->device_id = ref->device_id;
        if (ref->placement.explicit_backend) f->placement = ref->placement;
        VarPtr f_bcast = make_broadcast_to(f.ptr, ref, {});
        return make_ternary(f_bcast.ptr, ref, dx.ptr);
    };

    switch (op) {
        case FastUnaryOp::Log2: {
            VarPtr c = num(1.4426950408889634f); // 1 / ln(2)
            return finish(make_binary(make_binary(df, c.ptr, ns_multiply).ptr, xf, ns_divide));
        }
        case FastUnaryOp::Exp2: {
            VarPtr c = num(0.6931471805599453f);
            return finish(make_binary(df, make_binary(yf, c.ptr, ns_multiply).ptr, ns_multiply));
        }
        case FastUnaryOp::Expm1: {
            VarPtr ex = make_binary(yf, num(1.0f).ptr, ns_add);
            return finish(make_binary(df, ex.ptr, ns_multiply));
        }
        case FastUnaryOp::Rsqrt: {
            VarPtr y3 = make_binary(make_binary(yf, yf, ns_multiply).ptr, yf, ns_multiply);
            VarPtr c = num(-0.5f);
            return finish(make_binary(make_binary(df, c.ptr, ns_multiply).ptr, y3.ptr, ns_multiply));
        }
        case FastUnaryOp::Reciprocal: {
            VarPtr y2 = make_binary(yf, yf, ns_multiply);
            VarPtr neg_df = make_unary(df, ns_negative);
            return finish(make_binary(neg_df.ptr, y2.ptr, ns_multiply));
        }
        case FastUnaryOp::Trunc:
        case FastUnaryOp::Sign: {
            auto z = finish(num(0.0f));
            z->set_stop_grad();
            return z;
        }
        case FastUnaryOp::Deg2Rad:
            return finish(make_binary(df, num(0.017453292519943295f).ptr, ns_multiply));
        case FastUnaryOp::Rad2Deg:
            return finish(make_binary(df, num(57.29577951308232f).ptr, ns_multiply));
        case FastUnaryOp::Lgamma: {
            VarPtr psi = make_uext(xf, (int)FastUnaryOp::Digamma, 0.0, 0.0, 0);
            return finish(make_binary(df, psi.ptr, ns_multiply));
        }
        case FastUnaryOp::Digamma: {
            VarPtr tri = make_uext(xf, (int)FastUnaryOp::Trigamma, 0.0, 0.0, 0);
            return finish(make_binary(df, tri.ptr, ns_multiply));
        }
        case FastUnaryOp::Clamp: {
            VarPtr z = num(0.0f);
            VarPtr cur = df;
            if (flags_arg & 1) {
                VarPtr in_lo = make_binary(xf, num(p0).ptr, ns_greater_equal);
                cur = make_ternary(in_lo.ptr, cur.ptr, z.ptr);
            }
            if (flags_arg & 2) {
                VarPtr in_hi = make_binary(xf, num(p1).ptr, ns_less_equal);
                cur = make_ternary(in_hi.ptr, cur.ptr, z.ptr);
            }
            // A first-order seed that does not require grad must keep the
            // piecewise-constant clamp VJP non-differentiable even when the
            // forward used the CUDA fast-unary path. The ordinary maximum /
            // minimum path gets this from BinaryOp::grad. FastUnaryExtOp
            // builds the equivalent ternaries here, so apply the same
            // contract at this dispatch boundary.
            if (current_grad_create_graph() && !grad_seed_requires_grad(dout))
                cur->set_stop_grad();
            return finish(cur);
        }
        case FastUnaryOp::Hardswish: {
            VarPtr z = num(0.0f);
            VarPtr mid = make_binary(
                df,
                make_binary(
                    make_binary(make_binary(xf, num(2.0f).ptr, ns_multiply).ptr, num(3.0f).ptr, ns_add).ptr,
                    num(1.0f / 6.0f).ptr, ns_multiply).ptr,
                ns_multiply);
            VarPtr hi = make_ternary(make_binary(xf, num(3.0f).ptr, ns_greater_equal).ptr, df, mid.ptr);
            VarPtr res = make_ternary(make_binary(xf, num(-3.0f).ptr, ns_less_equal).ptr, z.ptr, hi.ptr);
            return finish(res);
        }
        case FastUnaryOp::Hardsigmoid: {
            VarPtr z = num(0.0f);
            VarPtr in_range = make_binary(
                make_binary(xf, num(-3.0f).ptr, ns_greater).ptr,
                make_binary(xf, num(3.0f).ptr, ns_less).ptr,
                ns_logical_and);
            VarPtr scaled = make_binary(df, num(1.0f / 6.0f).ptr, ns_multiply);
            return finish(make_ternary(in_range.ptr, scaled.ptr, z.ptr));
        }
        case FastUnaryOp::Hardtanh: {
            VarPtr z = num(0.0f);
            VarPtr out_lo = make_binary(xf, num(p0).ptr, ns_less_equal);
            VarPtr out_hi = make_binary(xf, num(p1).ptr, ns_greater_equal);
            VarPtr clamped = make_binary(out_lo.ptr, out_hi.ptr, ns_logical_or);
            return finish(attach_zero_grad_edge(make_ternary(clamped.ptr, z.ptr, df), xf));
        }
        case FastUnaryOp::Elu: {
            VarPtr z = num(0.0f);
            if (dep == FastUextGradDep::Output) {
                USER_CHECK(!std::isnan(p0) && p0 >= 0.0f)
                    << "In-place elu backward calculation is triggered with a negative slope which is not supported.";
                VarPtr le_zero = make_binary(yf, z.ptr, ns_less_equal);
                VarPtr lt_zero = make_binary(yf, z.ptr, ns_less);
                VarPtr safe_y = make_ternary(lt_zero.ptr, yf, z.ptr);
                VarPtr neg_branch = make_binary(
                    df, make_binary(safe_y.ptr, num(p0).ptr, ns_add).ptr, ns_multiply);
                return finish(make_ternary(le_zero.ptr, neg_branch.ptr, df));
            }
            VarPtr le_zero = make_binary(xf, z.ptr, ns_less_equal);
            VarPtr lt_zero = make_binary(xf, z.ptr, ns_less);
            VarPtr safe_x = make_ternary(lt_zero.ptr, xf, z.ptr);
            VarPtr neg_branch = make_binary(
                df, make_binary(num(p0).ptr, make_unary(safe_x.ptr, ns_exp).ptr, ns_multiply).ptr, ns_multiply);
            return finish(make_ternary(le_zero.ptr, neg_branch.ptr, df));
        }
        case FastUnaryOp::Celu: {
            VarPtr z = num(0.0f);
            if (dep == FastUextGradDep::Output) {
                USER_CHECK(!std::isnan(p0) && p0 > 0.0f)
                    << "In-place elu backward calculation is triggered with a negative slope which is not supported.";
                VarPtr le_zero = make_binary(yf, z.ptr, ns_less_equal);
                VarPtr lt_zero = make_binary(yf, z.ptr, ns_less);
                VarPtr safe_y = make_ternary(lt_zero.ptr, yf, z.ptr);
                VarPtr neg_scale = make_binary(
                    make_binary(safe_y.ptr, num(p0).ptr, ns_divide).ptr, num(1.0f).ptr, ns_add);
                VarPtr neg_branch = make_binary(df, neg_scale.ptr, ns_multiply);
                return finish(make_ternary(le_zero.ptr, neg_branch.ptr, df));
            }
            VarPtr le_zero = make_binary(xf, z.ptr, ns_less_equal);
            VarPtr lt_zero = make_binary(xf, z.ptr, ns_less);
            VarPtr safe_x = make_ternary(lt_zero.ptr, xf, z.ptr);
            VarPtr scaled_x = make_binary(safe_x.ptr, num(1.0f / p0).ptr, ns_multiply);
            VarPtr neg_branch = make_binary(df, make_unary(scaled_x.ptr, ns_exp).ptr, ns_multiply);
            return finish(make_ternary(le_zero.ptr, neg_branch.ptr, df));
        }
        case FastUnaryOp::Selu: {
            constexpr float s = 1.0507009873554804934193349852946f;
            constexpr float sa = s * 1.6732632423543772848170429916717f;
            VarPtr z = num(0.0f);
            VarPtr pos_b = make_binary(df, num(s).ptr, ns_multiply);
            if (dep == FastUextGradDep::Output) {
                VarPtr le_zero = make_binary(yf, z.ptr, ns_less_equal);
                VarPtr lt_zero = make_binary(yf, z.ptr, ns_less);
                VarPtr safe_y = make_ternary(lt_zero.ptr, yf, z.ptr);
                VarPtr neg_b = make_binary(
                    df, make_binary(safe_y.ptr, num(sa).ptr, ns_add).ptr, ns_multiply);
                return finish(make_ternary(le_zero.ptr, neg_b.ptr, pos_b.ptr));
            }
            VarPtr le_zero = make_binary(xf, z.ptr, ns_less_equal);
            VarPtr lt_zero = make_binary(xf, z.ptr, ns_less);
            VarPtr safe_x = make_ternary(lt_zero.ptr, xf, z.ptr);
            VarPtr neg_b = make_binary(
                df, make_binary(num(sa).ptr, make_unary(safe_x.ptr, ns_exp).ptr, ns_multiply).ptr, ns_multiply);
            return finish(make_ternary(le_zero.ptr, neg_b.ptr, pos_b.ptr));
        }
        case FastUnaryOp::Softplus: {
            VarPtr bx = make_binary(xf, num(p0).ptr, ns_multiply);
            VarPtr above = make_binary(bx.ptr, num(p1).ptr, ns_greater);
            VarPtr sig = make_unary(bx.ptr, ns_sigmoid);
            return finish(make_ternary(above.ptr, df, make_binary(df, sig.ptr, ns_multiply).ptr));
        }
        case FastUnaryOp::Mish: {
            VarPtr above = make_binary(xf, num(20.0f).ptr, ns_greater);
            VarPtr sp = make_uext(xf, (int)FastUnaryOp::Softplus, 1.0, 20.0, 0);
            VarPtr tsp = make_unary(sp.ptr, ns_tanh);
            VarPtr sig = make_unary(xf, ns_sigmoid);
            VarPtr one = num(1.0f);
            VarPtr sech2 = make_binary(one.ptr, make_binary(tsp.ptr, tsp.ptr, ns_multiply).ptr, ns_subtract);
            VarPtr term = make_binary(
                tsp.ptr,
                make_binary(make_binary(xf, sig.ptr, ns_multiply).ptr, sech2.ptr, ns_multiply).ptr,
                ns_add);
            VarPtr dmish = make_ternary(above.ptr, one.ptr, term.ptr);
            return finish(make_binary(df, dmish.ptr, ns_multiply));
        }
        case FastUnaryOp::Logsigmoid: {
            VarPtr sig_neg = make_unary(make_unary(xf, ns_negative).ptr, ns_sigmoid);
            return finish(make_binary(df, sig_neg.ptr, ns_multiply));
        }
        case FastUnaryOp::Gelu: {
            VarPtr half = num(0.5f);
            VarPtr one = num(1.0f);
            VarPtr inv_sqrt2 = num(0.7071067811865476f);
            VarPtr inv_sqrt2pi = num(0.3989422804014327f);
            VarPtr cdf = make_binary(
                half.ptr,
                make_binary(one.ptr, make_unary(make_binary(xf, inv_sqrt2.ptr, ns_multiply).ptr, ns_erf).ptr, ns_add).ptr,
                ns_multiply);
            VarPtr x2 = make_binary(xf, xf, ns_multiply);
            VarPtr pdf = make_binary(
                inv_sqrt2pi.ptr,
                make_unary(make_binary(num(-0.5f).ptr, x2.ptr, ns_multiply).ptr, ns_exp).ptr,
                ns_multiply);
            VarPtr dgelu = make_binary(cdf.ptr, make_binary(xf, pdf.ptr, ns_multiply).ptr, ns_add);
            return finish(make_binary(df, dgelu.ptr, ns_multiply));
        }
        case FastUnaryOp::GeluTanh: {
            constexpr float c = 0.7978845608028654f;
            constexpr float k = 0.044715f;
            VarPtr x2 = make_binary(xf, xf, ns_multiply);
            VarPtr x3 = make_binary(x2.ptr, xf, ns_multiply);
            VarPtr inner = make_binary(
                num(c).ptr,
                make_binary(xf, make_binary(num(k).ptr, x3.ptr, ns_multiply).ptr, ns_add).ptr,
                ns_multiply);
            VarPtr t = make_unary(inner.ptr, ns_tanh);
            VarPtr one = num(1.0f);
            VarPtr sech2 = make_binary(one.ptr, make_binary(t.ptr, t.ptr, ns_multiply).ptr, ns_subtract);
            VarPtr d_inner = make_binary(
                num(c).ptr,
                make_binary(one.ptr, make_binary(num(3.0f * k).ptr, x2.ptr, ns_multiply).ptr, ns_add).ptr,
                ns_multiply);
            VarPtr dgelu = make_binary(
                num(0.5f).ptr,
                make_binary(
                    make_binary(one.ptr, t.ptr, ns_add).ptr,
                    make_binary(make_binary(xf, sech2.ptr, ns_multiply).ptr, d_inner.ptr, ns_multiply).ptr,
                    ns_add).ptr,
                ns_multiply);
            return finish(make_binary(df, dgelu.ptr, ns_multiply));
        }
        case FastUnaryOp::LeakyRelu: {
            if (dep == FastUextGradDep::Output) {
                USER_CHECK(!std::isnan(p0) && p0 >= 0.0f)
                    << "In-place leakyReLu backward calculation is triggered with a negative slope which is not supported.";
            }
            Var* ref = (dep == FastUextGradDep::Output) ? yf : xf;
            VarPtr pos = make_binary(ref, num(0.0f).ptr, ns_greater);
            VarPtr neg_b = make_binary(df, num(p0).ptr, ns_multiply);
            return finish(attach_zero_grad_edge(make_ternary(pos.ptr, df, neg_b.ptr), ref));
        }
        case FastUnaryOp::Tanhshrink: {
            VarPtr t = make_unary(xf, ns_tanh);
            VarPtr t2 = make_binary(t.ptr, t.ptr, ns_multiply);
            return finish(make_binary(df, t2.ptr, ns_multiply));
        }
        case FastUnaryOp::Square:
            return finish(make_binary(df, make_binary(num(2.0f).ptr, xf, ns_multiply).ptr, ns_multiply));
        case FastUnaryOp::Softsign: {
            VarPtr d = make_binary(num(1.0f).ptr, make_unary(xf, ns_abs).ptr, ns_add);
            VarPtr d2 = make_binary(d.ptr, d.ptr, ns_multiply);
            return finish(make_binary(df, d2.ptr, ns_divide));
        }
        default:
            USER_ERROR << "fast_unary_ext: unsupported grad for op_code=" << op_code;
            return nullptr;
    }
}

} // namespace jittor
