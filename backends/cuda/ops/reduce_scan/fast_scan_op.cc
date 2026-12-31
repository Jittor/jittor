// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <climits>
#include <cstring>
#include "ops/reduce_scan/fast_scan_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_scan_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastScanOp::FastScanOp(Var* x, int d, bool is_prod)
    : x(x), out(nullptr), dim(d), is_prod(is_prod) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_scan requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim > 0) << "fast_scan requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_scan dim out of range";
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int, bool>("fast_scan");
        VarPtr res = ctor(xc.ptr, dim, is_prod);
        if (!grad_off && is_prod && res && res->input()
                && std::strcmp(res->input()->name(), "fast_scan") == 0) {
            auto* inner_op = static_cast<FastScanOp*>(res->input());
            collect_fast_scan_saved_watches(x, "input", inner_op->input_watches);
        }
        forward(move(res));
        return;
    }
    int dt = fast_scan_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_scan requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    if (!grad_off && is_prod) {
        x->set_flag(VarFlags::_needed_by_backward);
        collect_fast_scan_saved_watches(x, "input", input_watches);
        collect_fast_scan_saved_watches(out, "forward output", output_watches);
    }
}

void FastScanOp::infer_shape() {
    out->set_shape(x->shape);
}

void FastScanOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x->shape[i];
    int64_t dim_size = x->shape[dim];
    int64_t inner = 1;
    for (int i = dim + 1; i < ndim; ++i) inner *= x->shape[i];
    int dt = fast_scan_dtype_id(x->dtype());
    if (dt == 0) {
        cuda_fast_scan_f32(
            static_cast<const float*>(x->mem_ptr),
            static_cast<float*>(out->mem_ptr),
            outer, dim_size, inner, is_prod ? 1 : 0);
    } else {
        cuda_fast_scan_16f(
            x->mem_ptr, out->mem_ptr,
            outer, dim_size, inner, is_prod ? 1 : 0, dt == 2 ? 1 : 0);
    }
#else
    USER_ERROR << "fast_scan requires CUDA";
#endif
}

VarPtr FastScanOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr dy_cast;
    Var* dy = dout;
    if (dout->dtype() != x->dtype()) {
        dy_cast = make_unary(dout, x->dtype());
        dy = dy_cast.ptr;
    }
    if (is_prod) {
        check_fast_scan_saved_watches(output_watches);
        check_fast_scan_saved_watches(input_watches);
        static auto make_cp_bwd = op_constructor<VarPtr, Var*, Var*, int>("fast_cumprod_bwd");
        VarPtr bwd = make_cp_bwd(x, dy, dim);
        const bool track_bwd = !runtime_flag_no_grad()
            && ((!x->is_stop_grad() && !x->flag(VarFlags::_requires_grad_disabled))
                || (!dy->is_stop_grad() && !dy->flag(VarFlags::_requires_grad_disabled)));
        if (track_bwd && bwd && !bwd->is_stop_grad() && bwd->input()
                && std::strcmp(bwd->input()->name(), "fast_cumprod_bwd") == 0) {
            auto* bwd_op = static_cast<FastCumprodBwdOp*>(bwd->input());
            append_fast_scan_saved_watches(input_watches, bwd_op->saved_watches);
            if (dout != dy) {
                collect_fast_scan_saved_watches(dout, "grad_output", bwd_op->saved_watches);
            }
        }
        return bwd;
    }
    const int ndim = static_cast<int>(x->shape.size());
    const int64 L = x->shape[dim];
    // Match scan.py and restrict CUB to WarpScanKernel. It preserves
    // fast_scan's FP32 addition order and needs no global scratch.
    // Its int launch count rounds the number of rows up by seven.
    if (x->dtype() == ns_float32 && dim == ndim - 1 && x->num > 0 && L > 0 && L <= 128) {
        const int64 rows = x->num / L;
        static auto make_cub_cumsum = op_constructor<VarPtr, Var*, bool>("cub_cumsum");
        if (rows >= 8 && rows <= INT_MAX - 7 && make_cub_cumsum) {
            VarPtr dy_contig;
            if (!dy->is_contiguous()) {
                dy_contig = contiguous_storage(dy);
                dy = dy_contig.ptr;
            }
            if (ndim == 2) return make_cub_cumsum(dy, true);
            static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
            auto matrix = make_reshape(dy, {rows, L});
            auto result = make_cub_cumsum(matrix.ptr, true);
            return make_reshape(result.ptr, x->shape);
        }
    }

    // cumsum backward: reverse(cumsum(reverse(dy, dim), dim), dim)
    static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");
    static auto make_scan = op_constructor<VarPtr, Var*, int, bool>("fast_scan");
    vector<string> rev_idx;
    rev_idx.reserve(ndim);
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) rev_idx.push_back(S(L - 1) + "-i" + S(i));
        else rev_idx.push_back("i" + S(i));
    }
    vector<string> rev_idx2 = rev_idx;
    VarPtr rev_dy = make_reindex(dy, x->shape, std::move(rev_idx), 0.0, {}, {});
    VarPtr cs = make_scan(rev_dy.ptr, dim, false);
    return make_reindex(cs.ptr, x->shape, std::move(rev_idx2), 0.0, {}, {});
}

} // namespace jittor
