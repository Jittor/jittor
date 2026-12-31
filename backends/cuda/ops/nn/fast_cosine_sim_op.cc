// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_cosine_sim_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_cs_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastCosineSimOp::FastCosineSimOp(Var* x1, Var* x2, int d, float64 eps)
    : x1(x1), x2(x2), out(nullptr), dim(d), eps(static_cast<float>(eps)) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cosine_sim requires CUDA";
    USER_CHECK(x1->dtype() == x2->dtype()) << "fast_cosine_sim dtype mismatch";
    int dt = fast_cs_dtype_id(x1->dtype());
    USER_CHECK(dt >= 0) << "fast_cosine_sim requires float32/float16/bfloat16";
    USER_CHECK(x1->shape == x2->shape) << "fast_cosine_sim requires matching shapes";
    int ndim = static_cast<int>(x1->shape.size());
    USER_CHECK(ndim >= 1) << "fast_cosine_sim requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_cosine_sim dim out of range";
    if (!x1->is_contiguous() || !x2->is_contiguous()) {
        VarPtr c1 = x1->is_contiguous() ? VarPtr() : contiguous_storage(x1);
        VarPtr c2 = x2->is_contiguous() ? VarPtr() : contiguous_storage(x2);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int, float64>("fast_cosine_sim");
        forward(ctor(c1 ? c1.ptr : x1, c2 ? c2.ptr : x2, dim, eps));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x1->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!runtime_flag_no_grad() && !(grad_off(x1) && grad_off(x2))) {
        x1->set_flag(VarFlags::_needed_by_backward);
        x2->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastCosineSimOp::infer_shape() {
    USER_CHECK(x1->shape == x2->shape) << "fast_cosine_sim shape mismatch";
    NanoVector oshape;
    int ndim = static_cast<int>(x1->shape.size());
    for (int i = 0; i < ndim; ++i)
        if (i != dim) oshape.push_back(x1->shape[i]);
    out->set_shape(oshape);
    if (oshape.size() == 0) out->set_flag(VarFlags::_is_scalar);
}

void FastCosineSimOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!x1->num) return;
    int ndim = static_cast<int>(x1->shape.size());
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x1->shape[i];
    int64_t dim_sz = x1->shape[dim];
    int64_t inner = 1;
    for (int i = dim + 1; i < ndim; ++i) inner *= x1->shape[i];
    cuda_fast_cosine_similarity(
        x1->mem_ptr, x2->mem_ptr, out->mem_ptr,
        outer, dim_sz, inner, eps, fast_cs_dtype_id(x1->dtype()));
#else
    USER_ERROR << "fast_cosine_sim requires CUDA";
#endif
}

VarPtr FastCosineSimOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    // Matches native cosine_similarity:
    // w12 = sum(x1*x2, dim), wa = sum(a^2, dim), wb = sum(b^2, dim),
    // na = sqrt(max(wa, eps^2)), nb = sqrt(max(wb, eps^2)), sim = w12 / (na * nb).
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");

    const bool widen = (x1->dtype() == ns_float16 || x1->dtype() == ns_bfloat16);
    VarPtr a_h, b_h, df_h;
    Var* a = (v_index == 0) ? x1 : x2;
    Var* b = (v_index == 0) ? x2 : x1;
    Var* df = dout;
    if (widen) {
        a_h = make_unary(a, ns_float32);
        b_h = make_unary(b, ns_float32);
        a = a_h.ptr;
        b = b_h.ptr;
        if (dout->dtype() != ns_float32) {
            df_h = make_unary(dout, ns_float32);
            df = df_h.ptr;
        }
    } else if (dout->dtype() != x1->dtype()) {
        df_h = make_unary(dout, x1->dtype());
        df = df_h.ptr;
    }

    NanoVector keep_shape;
    for (int i = 0; i < (int)x1->shape.size(); ++i) keep_shape.push_back(i == dim ? 1 : x1->shape[i]);
    VarPtr df_k = (df->shape == keep_shape) ? VarPtr(df) : make_reshape(df, keep_shape);
    VarPtr g_b = make_broadcast(df_k.ptr, x1->shape, NanoVector());

    VarPtr w12 = make_reduce(make_binary(a, b, ns_multiply).ptr, ns_add, NanoVector(dim), true);
    VarPtr wa = make_reduce(make_binary(a, a, ns_multiply).ptr, ns_add, NanoVector(dim), true);
    VarPtr wb = make_reduce(make_binary(b, b, ns_multiply).ptr, ns_add, NanoVector(dim), true);
    VarPtr eps2 = make_number(eps * eps, wa.ptr);
    VarPtr wa_c = make_binary(wa.ptr, eps2.ptr, ns_maximum);
    VarPtr wb_c = make_binary(wb.ptr, eps2.ptr, ns_maximum);
    VarPtr na = make_unary(wa_c.ptr, ns_sqrt);
    VarPtr nb = make_unary(wb_c.ptr, ns_sqrt);
    VarPtr denom = make_binary(na.ptr, nb.ptr, ns_multiply);

    // d/da (w12 / (na * nb)) = (b - (wa > eps^2 ? (w12 / wa_c) * a : 0)) / (na * nb)
    // Split denom across pre/post factors: for denom >= 1, compute the
    // orthogonal projection before dividing by na * nb (preventing FP32
    // overflow in wa_c * na * nb ~ |a|^3 * |b|, premature dout / na overflow,
    // and intermediate sim underflow); for denom < 1, pre-scale b by denom and
    // route pre into either a (wa_c < 1, avoiding proj * a underflow) or
    // wa_c * pre (wa_c >= 1, avoiding w12 / wa_c underflow without risking
    // overflow since pre < 1). Exact a == b cancellation holds in all branches.
    VarPtr z = make_number(0.0f, wa.ptr);
    VarPtr one = make_number(1.0f, denom.ptr);
    VarPtr small_denom = make_binary(denom.ptr, one.ptr, ns_less);
    VarPtr pre = make_ternary(small_denom.ptr, denom.ptr, one.ptr);
    VarPtr post = make_ternary(small_denom.ptr, one.ptr, denom.ptr);
    VarPtr large_wa = make_binary(wa_c.ptr, one.ptr, ns_greater_equal);
    VarPtr a_pre = make_ternary(large_wa.ptr, one.ptr, pre.ptr);
    VarPtr proj_pre = make_ternary(large_wa.ptr, pre.ptr, one.ptr);
    VarPtr pre_b = make_broadcast(pre.ptr, x1->shape, NanoVector());
    VarPtr a_pre_b = make_broadcast(a_pre.ptr, x1->shape, NanoVector());
    VarPtr post_b = make_broadcast(post.ptr, x1->shape, NanoVector());
    VarPtr a_scaled = make_binary(a, a_pre_b.ptr, ns_divide);
    VarPtr b_scaled = make_binary(b, pre_b.ptr, ns_divide);
    // An overflowing norm makes the corresponding normalized finite row
    // zero. Drop its dot before projection to avoid inf / inf in either grad.
    VarPtr dot = make_ternary(make_unary(denom.ptr, ns_isfinite).ptr, w12.ptr, z.ptr);
    VarPtr proj_raw = make_binary(
        dot.ptr, make_binary(wa_c.ptr, proj_pre.ptr, ns_multiply).ptr, ns_divide);
    VarPtr proj = make_ternary(
        make_binary(wa.ptr, eps2.ptr, ns_greater).ptr, proj_raw.ptr, z.ptr);
    VarPtr proj_b = make_broadcast(proj.ptr, x1->shape, NanoVector());
    VarPtr dir = make_binary(
        b_scaled.ptr,
        make_binary(proj_b.ptr, a_scaled.ptr, ns_multiply).ptr,
        ns_subtract);
    VarPtr da = make_binary(
        g_b.ptr, make_binary(dir.ptr, post_b.ptr, ns_divide).ptr, ns_multiply);
    return widen ? make_unary(da.ptr, x1->dtype()) : da;
}

} // namespace jittor
