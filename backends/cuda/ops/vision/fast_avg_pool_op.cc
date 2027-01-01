// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_avg_pool_op.h"
#include <limits>
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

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

static inline int fast_ap_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

static inline void check_i32_dims(const NanoVector& v, int64 lo, const char* what) {
    constexpr int64 kMax = std::numeric_limits<int>::max();
    for (int i = 0; i < (int)v.size(); ++i) {
        USER_CHECK(v[i] >= lo && v[i] <= kMax) << "fast_avg_pool " << what << " out of valid int32 range";
    }
}

FastAvgPoolOp::FastAvgPoolOp(
    Var* x, NanoVector kernel, NanoVector stride, NanoVector padding,
    NanoVector out_spatial, bool count_include_pad, int mode
) : x(x), out(nullptr), kernel(kernel), stride(stride), padding(padding),
    out_spatial(out_spatial), count_include_pad(count_include_pad), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_avg_pool requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 3) << "fast_avg_pool invalid mode";
    if (mode == 1) {
        USER_CHECK(x->shape.size() == 5 && kernel.size() == 3 && stride.size() == 3 && padding.size() == 3 && out_spatial.size() == 3)
            << "fast_avg_pool3d expects 5D input and 3-element params";
    } else if (mode == 0) {
        bool ok_1d = (x->shape.size() == 3 && kernel.size() == 1 && stride.size() == 1 && padding.size() == 1 && out_spatial.size() == 1);
        bool ok_2d = (x->shape.size() == 4 && kernel.size() == 2 && stride.size() == 2 && padding.size() == 2 && out_spatial.size() == 2);
        USER_CHECK(ok_1d || ok_2d)
            << "fast_avg_pool expects 3D/4D input and matching 1/2-element params";
    } else if (mode == 2) {
        bool ok_1d = (x->shape.size() == 3 && out_spatial.size() == 1);
        bool ok_2d = (x->shape.size() == 4 && out_spatial.size() == 2);
        USER_CHECK(ok_1d || ok_2d)
            << "fast_adaptive_avg_pool expects 3D/4D input and matching 1/2-element out_spatial";
    } else {
        USER_CHECK(x->shape.size() == 4 && out_spatial.size() == 2)
            << "fast_adaptive_avg_pool2d_nhwc expects 4D NHWC input and 2-element out_spatial";
    }
    {
        constexpr int64 kMax = std::numeric_limits<int>::max();
        int sp_start = (mode == 3) ? 1 : 2;
        int sp_end = (mode == 3) ? 4 : (int)x->shape.size();
        for (int i = sp_start; i < sp_end; ++i) {
            USER_CHECK(x->shape[i] <= kMax) << "fast_avg_pool input dim exceeds int32 range";
        }
    }
    if (mode == 0 || mode == 1) {
        check_i32_dims(kernel, 1, "kernel");
        check_i32_dims(stride, 1, "stride");
        check_i32_dims(padding, 0, "padding");
    }
    check_i32_dims(out_spatial, 0, "out_spatial");
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool");
        forward(ctor(xc.ptr, kernel, stride, padding, out_spatial, count_include_pad, mode));
        return;
    }
    USER_CHECK(fast_ap_dtype_id(x->dtype()) >= 0) << "fast_avg_pool requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastAvgPoolOp::infer_shape() {
    NanoVector oshape;
    if (mode == 3) {
        oshape.push_back(x->shape[0]);
        oshape.push_back(out_spatial[0]);
        oshape.push_back(out_spatial[1]);
        oshape.push_back(x->shape[3]);
    } else {
        oshape.push_back(x->shape[0]);
        oshape.push_back(x->shape[1]);
        for (int i = 0; i < (int)out_spatial.size(); ++i) oshape.push_back(out_spatial[i]);
    }
    out->set_shape(oshape);
}

void FastAvgPoolOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_ap_dtype_id(x->dtype());
    int cp = count_include_pad ? 1 : 0;
    if (mode == 3) {
        int64_t N = x->shape[0], H = x->shape[1], W = x->shape[2], C = x->shape[3];
        cuda_fast_adaptive_avg_pool2d_nhwc_t(
            x->mem_ptr, out->mem_ptr, N, H, W, C, out_spatial[0], out_spatial[1], dt);
        return;
    }
    int64_t N = x->shape[0], C = x->shape[1];
    if (mode == 2) {
        if (x->shape.size() == 3) {
            cuda_fast_adaptive_avg_pool2d_t(
                x->mem_ptr, out->mem_ptr, N, C, 1, x->shape[2], 1, out_spatial[0], dt);
        } else {
            cuda_fast_adaptive_avg_pool2d_t(
                x->mem_ptr, out->mem_ptr, N, C, x->shape[2], x->shape[3], out_spatial[0], out_spatial[1], dt);
        }
    } else if (mode == 0) {
        if (x->shape.size() == 3) {
            cuda_fast_avg_pool2d_t(
                x->mem_ptr, out->mem_ptr, N, C, 1, x->shape[2], 1, out_spatial[0],
                1, kernel[0], 1, stride[0], 0, padding[0], cp, dt);
        } else {
            cuda_fast_avg_pool2d_t(
                x->mem_ptr, out->mem_ptr, N, C, x->shape[2], x->shape[3], out_spatial[0], out_spatial[1],
                kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], cp, dt);
        }
    } else {
        cuda_fast_avg_pool3d_t(
            x->mem_ptr, out->mem_ptr, N, C, x->shape[2], x->shape[3], x->shape[4],
            out_spatial[0], out_spatial[1], out_spatial[2],
            kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], cp, dt);
    }
#else
    USER_ERROR << "fast_avg_pool requires CUDA";
#endif
}

VarPtr FastAvgPoolOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool_bwd");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    if (mode == 3) {
        static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");
        VarPtr df_nchw = make_transpose(df, NanoVector(0, 3, 1, 2));
        NanoVector in_spatial;
        in_spatial.push_back(x->shape[1]);
        in_spatial.push_back(x->shape[2]);
        VarPtr dx_nchw = make_bwd(df_nchw.ptr, kernel, stride, padding, in_spatial, count_include_pad, 2);
        VarPtr result = make_transpose(dx_nchw.ptr, NanoVector(0, 2, 3, 1));
        if (current_grad_create_graph()) {
            auto never = make_binary(x, x, ns_less);
            result = make_ternary(never, x, result);
            if (mode == 2 && in_spatial.size() == 2
                    && out_spatial[0] == 1 && out_spatial[1] == 1
                    && !grad_seed_requires_grad(dout))
                result->set_stop_grad();
        }
        return result;
    }
    NanoVector in_spatial;
    for (int i = 2; i < (int)x->shape.size(); ++i) in_spatial.push_back(x->shape[i]);
    VarPtr result = make_bwd(df, kernel, stride, padding, in_spatial, count_include_pad, mode);
    if (current_grad_create_graph()) {
        auto never = make_binary(x, x, ns_less);
        result = make_ternary(never, x, result);
        if (mode == 2 && in_spatial.size() == 2
                && out_spatial[0] == 1 && out_spatial[1] == 1
                && !grad_seed_requires_grad(dout))
            result->set_stop_grad();
    }
    return result;
}

} // namespace jittor
