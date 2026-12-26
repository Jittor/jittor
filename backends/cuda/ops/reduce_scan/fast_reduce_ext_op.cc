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
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

static inline bool fast_rext_supports_dtype(int kind, int dt) {
    if (dt < 0) return false;
    if (kind <= 4 || kind == 7) return dt <= 2;       // fp32/fp16/bf16
    if (kind == 5 || kind == 6 || kind == 8 || kind == 9) return dt <= 4; // fp + i32/i64
    if (kind == 10 || kind == 11) return dt <= 5;     // fp + i32/i64 + bool
    return false;
}

FastReduceExtOp::FastReduceExtOp(Var* x, int kind, float64 param, bool keepdims)
    : x(x), out(nullptr), kind(kind), param(static_cast<float>(param)), keepdims(keepdims) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_reduce_ext requires CUDA";
    USER_CHECK(x->shape.size() >= 1) << "fast_reduce_ext requires rank >= 1";
    USER_CHECK(kind >= 0 && kind <= 11) << "fast_reduce_ext invalid kind";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int, float64, bool>("fast_reduce_ext");
        forward(ctor(xc.ptr, kind, param, keepdims));
        return;
    }
    int dt = fast_rext_dtype_id(x->dtype());
    USER_CHECK(fast_rext_supports_dtype(kind, dt))
        << "fast_reduce_ext unsupported dtype for kind " << kind;
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    NanoString out_dt = (kind == 10 || kind == 11)
        ? ns_bool
        : (((kind == 5 || kind == 6) && dt == 3 && this->param > 0.5f) ? ns_int64 : x->dtype());
    out = create_output(nullptr, out_dt);
    const bool non_diff = (kind == 10 || kind == 11 || dt >= 3);
    if (non_diff) {
        out->set_stop_grad();
        return;
    }
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        if (kind != 6 && kind != 7) {
            x->set_flag(VarFlags::_needed_by_backward);
        }
        if (kind == 1 || kind == 2 || kind == 3 || kind == 4 || kind == 8 || kind == 9) {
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
        case 5: // prod
            if (dt == 0) {
                cuda_fast_prod_lastdim_f32(
                    static_cast<const float*>(x->mem_ptr),
                    static_cast<float*>(out->mem_ptr), rows, width);
            } else if (dt <= 2) {
                cuda_fast_prod_lastdim_16f(
                    x->mem_ptr, out->mem_ptr, rows, width, dt == 2 ? 1 : 0);
            } else {
                int mode = (dt == 4) ? 1 : (param > 0.5f ? 2 : 0);
                cuda_fast_prod_lastdim_int(x->mem_ptr, out->mem_ptr, rows, width, mode);
            }
            return;
        case 6: // sum
            cuda_fast_reduce_lastdim(
                x->mem_ptr, out->mem_ptr, rows, width, 0, dt,
                (dt == 3 && param > 0.5f) ? 1 : 0);
            return;
        case 7: // mean
            cuda_fast_reduce_lastdim(x->mem_ptr, out->mem_ptr, rows, width, 1, dt, 0);
            return;
        case 8: // amax
            cuda_fast_reduce_lastdim(x->mem_ptr, out->mem_ptr, rows, width, 2, dt, 0);
            return;
        case 9: // amin
            cuda_fast_reduce_lastdim(x->mem_ptr, out->mem_ptr, rows, width, 3, dt, 0);
            return;
        case 10: // any
            cuda_fast_reduce_lastdim(x->mem_ptr, out->mem_ptr, rows, width, 5, dt, 0);
            return;
        case 11: // all
            cuda_fast_reduce_lastdim(x->mem_ptr, out->mem_ptr, rows, width, 6, dt, 0);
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
    int dt = fast_rext_dtype_id(x->dtype());
    if (kind == 10 || kind == 11 || dt < 0 || dt > 2) return nullptr;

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
        if (kind != 6 && kind != 7) {
            xf_h = make_unary(x, ns_float32);
            xf = xf_h.ptr;
        }
        if (kind == 1 || kind == 2 || kind == 4 || kind == 8 || kind == 9) {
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
    auto num = [&](float val) -> VarPtr { return make_number(val, (kind == 6 || kind == 7) ? df : xf); };

    if (kind == 6) {
        // sum along last dim
        return finish(expand_last(df));
    }

    if (kind == 7) {
        // mean along last dim
        VarPtr g_b = expand_last(df);
        return finish(make_binary(
            g_b.ptr,
            make_number(1.0f / static_cast<float>(width), g_b.ptr).ptr,
            ns_multiply));
    }

    if (kind == 5) {
        // Overflow/underflow/zero-safe & 2nd-order-differentiable leave-one-out product backward:
        // - Accumulates log|x| and sign in FP64 across finite non-zeros, folding log|dout|
        //   before exp() when dout is finite non-zero, and short-circuiting dout == 0 on finite rows.
        // - Preserves differentiable zero factors for 1-zero and 2-zero rows (matching reduce_op.cc)
        //   so mixed Hessian-vector products survive 2nd differentiation.
        // - Handles non-finite rows (+/-Inf, NaN) via division-free exclusive prefix*suffix scans.
        VarPtr g_b = expand_last(df);
        if (width == 1) {
            return finish(g_b);
        }
        static auto make_scan = op_constructor<VarPtr, Var*, int, bool>("fast_scan");
        static auto make_reindex = op_constructor<
            VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");

        VarPtr z0_f = num(0.0f);
        VarPtr one_f = num(1.0f);
        VarPtr inf_f = num(std::numeric_limits<float>::infinity());
        VarPtr abs_xf = make_unary(xf, ns_abs);
        VarPtr is_fin_f = make_binary(abs_xf.ptr, inf_f.ptr, ns_less);
        VarPtr is_nz_f = make_binary(xf, z0_f.ptr, ns_not_equal);
        VarPtr is_fnz_f = make_binary(is_fin_f.ptr, is_nz_f.ptr, ns_logical_and);

        // Special-value ({0, +/-Inf, NaN}) exclusive prefix*suffix scan for non-finite rows
        VarPtr spec_x = make_ternary(is_fnz_f.ptr, one_f.ptr, xf);
        VarPtr spec_pf = make_scan(spec_x.ptr, last, true);
        vector<string> left_idx;
        vector<string> rev_idx;
        vector<string> right_idx;
        left_idx.reserve(ndim);
        rev_idx.reserve(ndim);
        right_idx.reserve(ndim);
        for (int i = 0; i < ndim; ++i) {
            if (i == last) {
                left_idx.push_back("i" + S(i) + "-1");
                rev_idx.push_back(S(width - 1) + "-i" + S(i));
                right_idx.push_back(S(width - 2) + "-i" + S(i));
            } else {
                string dim_sym = "i" + S(i);
                left_idx.push_back(dim_sym);
                rev_idx.push_back(dim_sym);
                right_idx.push_back(dim_sym);
            }
        }
        VarPtr spec_l = make_reindex(spec_pf.ptr, x->shape, std::move(left_idx), 1.0, {}, {});
        VarPtr spec_rev = make_reindex(spec_x.ptr, x->shape, std::move(rev_idx), 0.0, {}, {});
        VarPtr spec_rpf = make_scan(spec_rev.ptr, last, true);
        VarPtr spec_r = make_reindex(spec_rpf.ptr, x->shape, std::move(right_idx), 1.0, {}, {});
        VarPtr spec_loo_f = make_binary(spec_l.ptr, spec_r.ptr, ns_multiply);

        // FP64 log-magnitude & sign across finite non-zeros
        VarPtr xd = make_unary(xf, ns_float64);
        VarPtr dd = make_unary(g_b.ptr, ns_float64);
        VarPtr spec_loo = make_unary(spec_loo_f.ptr, ns_float64);
        VarPtr z0_d = make_number(0.0f, xd.ptr);
        VarPtr one_d = make_number(1.0f, xd.ptr);
        VarPtr two_d = make_number(2.0f, xd.ptr);
        VarPtr neg1_d = make_number(-1.0f, xd.ptr);
        VarPtr half_d = make_number(0.5f, xd.ptr);
        VarPtr inf_d = make_number(std::numeric_limits<float>::infinity(), xd.ptr);

        VarPtr safe_abs_d = make_ternary(is_fnz_f.ptr, make_unary(xd.ptr, ns_abs).ptr, one_d.ptr);
        VarPtr log_abs = make_unary(safe_abs_d.ptr, ns_log);
        VarPtr total_log = make_broadcast(
            make_reduce(log_abs.ptr, ns_add, NanoVector(last), true).ptr,
            x->shape, NanoVector());
        VarPtr loo_log = make_binary(total_log.ptr, log_abs.ptr, ns_subtract);

        VarPtr is_neg_fnz = make_binary(
            is_fnz_f.ptr, make_binary(xd.ptr, z0_d.ptr, ns_less).ptr, ns_logical_and);
        VarPtr neg_d = make_unary(is_neg_fnz.ptr, ns_float64);
        VarPtr total_neg = make_broadcast(
            make_reduce(neg_d.ptr, ns_add, NanoVector(last), true).ptr,
            x->shape, NanoVector());
        VarPtr loo_neg = make_binary(total_neg.ptr, neg_d.ptr, ns_subtract);
        VarPtr half_neg = make_binary(loo_neg.ptr, half_d.ptr, ns_multiply);
        VarPtr rem_neg = make_binary(
            loo_neg.ptr,
            make_binary(two_d.ptr, make_unary(half_neg.ptr, ns_floor).ptr, ns_multiply).ptr,
            ns_subtract);
        VarPtr sgn_fin = make_ternary(
            make_binary(rem_neg.ptr, half_d.ptr, ns_greater).ptr, neg1_d.ptr, one_d.ptr);

        // Upstream gradient classification (finite non-zero vs exact zero vs non-finite)
        VarPtr abs_dd = make_unary(dd.ptr, ns_abs);
        VarPtr dd_is_fin = make_binary(abs_dd.ptr, inf_d.ptr, ns_less);
        VarPtr dd_is_zero = make_binary(dd.ptr, z0_d.ptr, ns_equal);
        VarPtr dd_is_fnz = make_binary(
            dd_is_fin.ptr, make_binary(dd.ptr, z0_d.ptr, ns_not_equal).ptr, ns_logical_and);
        VarPtr safe_abs_dd = make_ternary(dd_is_fnz.ptr, abs_dd.ptr, one_d.ptr);
        VarPtr sgn_dd = make_ternary(
            make_binary(dd.ptr, z0_d.ptr, ns_less).ptr, neg1_d.ptr, one_d.ptr);
        VarPtr scaled_mag = make_unary(
            make_binary(loo_log.ptr, make_unary(safe_abs_dd.ptr, ns_log).ptr, ns_add).ptr,
            ns_exp);
        VarPtr val_fnz = make_binary(
            make_binary(sgn_fin.ptr, sgn_dd.ptr, ns_multiply).ptr,
            scaled_mag.ptr, ns_multiply);
        VarPtr raw_loo_mag = make_unary(loo_log.ptr, ns_exp);
        VarPtr loo_mag_is_fin = make_binary(raw_loo_mag.ptr, inf_d.ptr, ns_less);
        VarPtr safe_loo_mag = make_ternary(loo_mag_is_fin.ptr, raw_loo_mag.ptr, z0_d.ptr);
        // P1-3 + P1-4: preserve differentiable dd * safe_loo_mag at stationary points (dd == 0)
        // while masking non-finite exp(loo_log) to 0 so 0 * Inf never yields NaN.
        VarPtr val_zero_d = make_binary(
            dd.ptr,
            make_binary(sgn_fin.ptr, safe_loo_mag.ptr, ns_multiply).ptr,
            ns_multiply);
        VarPtr val_nonfin_d = make_binary(
            dd.ptr,
            make_binary(sgn_fin.ptr, raw_loo_mag.ptr, ns_multiply).ptr,
            ns_multiply);
        VarPtr scaled_fin = make_ternary(
            dd_is_fnz.ptr, val_fnz.ptr,
            make_ternary(dd_is_zero.ptr, val_zero_d.ptr, val_nonfin_d.ptr).ptr);

        // Finite-row branch with exact 2nd-order differentiable 1-zero and 2-zero factors
        VarPtr is_zero_d = make_binary(xd.ptr, z0_d.ptr, ns_equal);
        VarPtr zero_cnt = make_broadcast(
            make_reduce(make_unary(is_zero_d.ptr, ns_float64).ptr, ns_add, NanoVector(last), true).ptr,
            x->shape, NanoVector());
        VarPtr is_nonfin_d = make_binary(is_fin_f.ptr, make_number(0.0f, is_fin_f.ptr).ptr, ns_equal);
        VarPtr nonfin_cnt = make_broadcast(
            make_reduce(make_unary(is_nonfin_d.ptr, ns_float64).ptr, ns_add, NanoVector(last), true).ptr,
            x->shape, NanoVector());
        VarPtr has_nonfin = make_binary(nonfin_cnt.ptr, z0_d.ptr, ns_greater);

        // zero_sum preserves exact d/dx_z = 1 for mixed 2nd derivatives at 1-zero & 2-zero rows
        VarPtr zero_sum = make_broadcast(
            make_reduce(make_ternary(is_zero_d.ptr, xd.ptr, z0_d.ptr).ptr, ns_add, NanoVector(last), true).ptr,
            x->shape, NanoVector());
        VarPtr sf_is_fin = make_binary(make_unary(scaled_fin.ptr, ns_abs).ptr, inf_d.ptr, ns_less);
        VarPtr safe_sf = make_ternary(sf_is_fin.ptr, scaled_fin.ptr, z0_d.ptr);
        VarPtr zero_safe_dx = make_ternary(
            dd_is_fin.ptr, z0_d.ptr, make_binary(dd.ptr, z0_d.ptr, ns_multiply).ptr);
        VarPtr one_zero_nz = make_ternary(
            dd_is_fin.ptr,
            make_binary(zero_sum.ptr, safe_sf.ptr, ns_multiply).ptr,
            zero_safe_dx.ptr);
        VarPtr two_zero_z = make_ternary(
            dd_is_fin.ptr,
            make_binary(make_binary(zero_sum.ptr, xd.ptr, ns_subtract).ptr, safe_sf.ptr, ns_multiply).ptr,
            zero_safe_dx.ptr);

        VarPtr zc_eq_0 = make_binary(zero_cnt.ptr, z0_d.ptr, ns_equal);
        VarPtr zc_eq_1 = make_binary(zero_cnt.ptr, one_d.ptr, ns_equal);
        VarPtr zc_eq_2 = make_binary(zero_cnt.ptr, two_d.ptr, ns_equal);
        VarPtr fin_1z = make_ternary(is_zero_d.ptr, scaled_fin.ptr, one_zero_nz.ptr);
        VarPtr fin_2z = make_ternary(is_zero_d.ptr, two_zero_z.ptr, zero_safe_dx.ptr);
        VarPtr dx_finite_row = make_ternary(
            zc_eq_0.ptr, scaled_fin.ptr,
            make_ternary(zc_eq_1.ptr, fin_1z.ptr,
                make_ternary(zc_eq_2.ptr, fin_2z.ptr, zero_safe_dx.ptr).ptr).ptr);

        // Non-finite row branch (contains +/-Inf or NaN)
        VarPtr spec_is_zero = make_binary(spec_loo.ptr, z0_d.ptr, ns_equal);
        VarPtr spec_is_fin = make_binary(make_unary(spec_loo.ptr, ns_abs).ptr, inf_d.ptr, ns_less);
        VarPtr dx_nf_fnz = make_binary(val_fnz.ptr, spec_loo.ptr, ns_multiply);
        VarPtr dx_nf_zero_d = make_ternary(
            spec_is_fin.ptr, z0_d.ptr, make_binary(dd.ptr, spec_loo.ptr, ns_multiply).ptr);
        VarPtr dx_nf_other = make_binary(val_nonfin_d.ptr, spec_loo.ptr, ns_multiply);
        VarPtr dx_nf_nz = make_ternary(
            dd_is_fnz.ptr, dx_nf_fnz.ptr,
            make_ternary(dd_is_zero.ptr, dx_nf_zero_d.ptr, dx_nf_other.ptr).ptr);
        VarPtr dx_nonfin_row = make_ternary(spec_is_zero.ptr, zero_safe_dx.ptr, dx_nf_nz.ptr);

        VarPtr dx_d = make_ternary(has_nonfin.ptr, dx_nonfin_row.ptr, dx_finite_row.ptr);
        VarPtr dx_f = make_unary(dx_d.ptr, ns_float32);
        return finish(dx_f);
    }
    if (kind == 8 || kind == 9) {
        // amax / amin along last dim: split gradient evenly across ties (including NaN)
        VarPtr out_b = expand_last(of);
        VarPtr eq = make_binary(xf, out_b.ptr, ns_equal);
        VarPtr xf_nan = make_binary(xf, xf, ns_not_equal);
        VarPtr of_nan = make_binary(out_b.ptr, out_b.ptr, ns_not_equal);
        VarPtr both_nan = make_binary(xf_nan.ptr, of_nan.ptr, ns_logical_and);
        VarPtr mask = make_binary(eq.ptr, both_nan.ptr, ns_logical_or);
        VarPtr mask_f = make_unary(mask.ptr, ns_float32);
        VarPtr cnt = make_reduce(mask_f.ptr, ns_add, NanoVector(last), true);
        VarPtr cnt_b = make_broadcast(cnt.ptr, x->shape, NanoVector());
        VarPtr g_b = expand_last(df);
        VarPtr num_v = make_binary(g_b.ptr, mask_f.ptr, ns_multiply);
        return finish(make_binary(num_v.ptr, cnt_b.ptr, ns_divide));
    }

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
