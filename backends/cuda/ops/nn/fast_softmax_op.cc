// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_softmax_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastSoftmaxOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_sm_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static bool build_softmax_outer_layout(
    const Var* v, int dim, FastStridedLayout& out_layout, int64_t& inner_stride
) {
    out_layout.ndim = 0;
    int64_t width = v->shape[dim];
    int64_t is = (width <= 1) ? 1 : v->storage_stride(dim);
    if (is < 0) return false;
    inner_stride = is;
    for (int i = 0; i < dim; ++i) {
        int64_t sz = v->shape[i];
        if (sz <= 1) continue;
        int64_t st = v->storage_stride(i);
        if (st < 0) return false;
        if (out_layout.ndim > 0) {
            int prev = out_layout.ndim - 1;
            if (out_layout.stride[prev] == st * sz) {
                out_layout.shape[prev] *= sz;
                out_layout.stride[prev] = st;
                continue;
            }
        }
        if (out_layout.ndim >= kFastOpMaxDims) return false;
        out_layout.shape[out_layout.ndim] = sz;
        out_layout.stride[out_layout.ndim] = st;
        out_layout.ndim++;
    }
    return true;
}

FastSoftmaxOp::FastSoftmaxOp(Var* x, int d, bool is_log)
    : x(x), out(nullptr), dim(d), is_log(is_log) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_softmax requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim > 0) << "fast_softmax requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_softmax dim out of range";
    for (int i = dim + 1; i < ndim; ++i) {
        USER_CHECK(x->shape[i] == 1) << "fast_softmax requires trailing contiguous dim";
    }
    if (!x->is_contiguous()) {
        FastStridedLayout outer_layout{};
        int64_t inner_stride = 1;
        if (!build_softmax_outer_layout(x, dim, outer_layout, inner_stride)) {
            VarPtr xc = contiguous_storage(x);
            static auto ctor = op_constructor<VarPtr, Var*, int, bool>("fast_softmax");
            forward(ctor(xc.ptr, dim, is_log));
            return;
        }
    }
    int dt = fast_sm_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_softmax requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        // Softmax backward only needs `out`, not `x`.
        out->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastSoftmaxOp::infer_shape() {
    out->set_shape(x->shape);
}

void FastSoftmaxOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t width = x->shape[dim];
    if (width <= 0) return;
    int64_t rows = x->num / width;
    int dt = fast_sm_dtype_id(x->dtype());
    if (x->is_contiguous()) {
        cuda_fast_softmax(x->mem_ptr, out->mem_ptr, rows, width, is_log ? 1 : 0, dt);
    } else {
        FastStridedLayout outer_layout{};
        int64_t inner_stride = 1;
        bool ok = build_softmax_outer_layout(x, dim, outer_layout, inner_stride);
        CHECK(ok) << "fast_softmax strided layout unexpectedly ineligible at run()";
        cuda_fast_softmax_strided(
            x->mem_ptr, out->mem_ptr, outer_layout, rows, width, inner_stride,
            is_log ? 1 : 0, dt);
    }
#else
    USER_ERROR << "fast_softmax requires CUDA";
#endif
}

VarPtr FastSoftmaxOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_softmax_bwd");
    VarPtr dy_cast;
    Var* dy = dout;
    if (dout->dtype() != out_v->dtype()) {
        dy_cast = make_unary(dout, out_v->dtype());
        dy = dy_cast.ptr;
    }
    return make_bwd(out_v, dy, dim, is_log);
}

} // namespace jittor
