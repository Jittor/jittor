// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_softmax_bwd_op.h"
#include "core/matmul_layout.h"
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

static bool build_softmax_bwd_outer(
    const Var* y, const Var* dy, int dim,
    int& outer_ndim, int64_t outer_shape[kFastOpMaxDims],
    int64_t y_outer_strides[kFastOpMaxDims], int64_t& y_inner_stride,
    int64_t dy_outer_strides[kFastOpMaxDims], int64_t& dy_inner_stride
) {
    outer_ndim = 0;
    if (y->shape != dy->shape) return false;
    int ndim = static_cast<int>(y->shape.size());
    if (dim < 0 || dim >= ndim) return false;
    bool any_zero = false;
    for (int i = 0; i < ndim; ++i) {
        if (y->shape[i] < 0) return false;
        if (y->shape[i] == 0) any_zero = true;
    }
    if (any_zero) {
        y_inner_stride = 1;
        dy_inner_stride = 1;
        return true;
    }
    int64_t width = y->shape[dim];
    int64_t y_is = (width <= 1) ? 1 : y->storage_stride(dim);
    int64_t dy_is = (width <= 1) ? 1 : dy->storage_stride(dim);
    if (y_is < 0 || dy_is < 0) return false;
    y_inner_stride = y_is;
    dy_inner_stride = dy_is;

    // Collect non-singleton outer axes, coalescing jointly contiguous dims.
    // Preserve the innermost non-singleton outer dim when either input has
    // non-unit inner stride and unit row stride so the 32x32 transpose-tiled
    // backward kernel can read both inputs coalesced.
    int last_non1 = -1;
    for (int i = dim - 1; i >= 0; --i) {
        if (y->shape[i] > 1) { last_non1 = i; break; }
    }
    const bool keep_last_sep = (last_non1 >= 0) && (y_is != 1 || dy_is != 1)
        && (y->storage_stride(last_non1) == 1 || dy->storage_stride(last_non1) == 1);

    for (int i = 0; i < dim; ++i) {
        int64_t sz = y->shape[i];
        if (sz <= 1) continue;
        int64_t ys = y->storage_stride(i);
        int64_t dys = dy->storage_stride(i);
        if (ys < 0 || dys < 0) return false;
        if (outer_ndim > 0 && !(keep_last_sep && i == last_non1)) {
            int prev = outer_ndim - 1;
            int64 exp_y = 0, exp_dy = 0, merged_shape = 0;
            if (matmul_layout_detail::checked_mul_i64(ys, sz, exp_y)
                    && matmul_layout_detail::checked_mul_i64(dys, sz, exp_dy)
                    && y_outer_strides[prev] == exp_y
                    && dy_outer_strides[prev] == exp_dy
                    && matmul_layout_detail::checked_mul_i64(outer_shape[prev], sz, merged_shape)) {
                outer_shape[prev] = merged_shape;
                y_outer_strides[prev] = ys;
                dy_outer_strides[prev] = dys;
                continue;
            }
        }
        if (outer_ndim >= kFastOpMaxDims) return false;
        outer_shape[outer_ndim] = sz;
        y_outer_strides[outer_ndim] = ys;
        dy_outer_strides[outer_ndim] = dys;
        outer_ndim++;
    }
    return true;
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
        int outer_ndim = 0;
        int64_t outer_shape[kFastOpMaxDims];
        int64_t y_os[kFastOpMaxDims], dy_os[kFastOpMaxDims];
        int64_t y_is = 1, dy_is = 1;
        if (y->shape == dy->shape && !build_softmax_bwd_outer(
                y, dy, dim, outer_ndim, outer_shape, y_os, y_is, dy_os, dy_is)) {
            VarPtr yc = y->is_contiguous() ? VarPtr() : contiguous_storage(y);
            VarPtr dyc = dy->is_contiguous() ? VarPtr() : contiguous_storage(dy);
            static auto ctor = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_softmax_bwd");
            forward(ctor(yc ? yc.ptr : y, dyc ? dyc.ptr : dy, dim, is_log));
            return;
        }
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
    int dt = fast_smb_dtype_id(y->dtype());
    if (y->is_contiguous() && dy->is_contiguous()) {
        cuda_fast_softmax_bwd(
            y->mem_ptr, dy->mem_ptr, out->mem_ptr,
            rows, width, is_log ? 1 : 0, dt);
    } else {
        int outer_ndim = 0;
        int64_t outer_shape[kFastOpMaxDims];
        int64_t y_os[kFastOpMaxDims], dy_os[kFastOpMaxDims];
        int64_t y_is = 1, dy_is = 1;
        bool ok = build_softmax_bwd_outer(
            y, dy, dim, outer_ndim, outer_shape, y_os, y_is, dy_os, dy_is);
        CHECK(ok) << "fast_softmax_bwd strided layout unexpectedly ineligible at run()";
        cuda_fast_softmax_bwd_strided(
            y->mem_ptr, dy->mem_ptr, out->mem_ptr,
            outer_ndim, outer_shape, y_os, y_is, dy_os, dy_is,
            rows, width, is_log ? 1 : 0, dt);
    }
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
