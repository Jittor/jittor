// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_max_pool_op.h"
#include <limits>
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

bool current_grad_create_graph();

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_mp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

static inline void check_mp_i32_dims(const NanoVector& v, int64 lo, const char* what) {
    constexpr int64 kMax = std::numeric_limits<int>::max();
    for (int i = 0; i < (int)v.size(); ++i) {
        USER_CHECK(v[i] >= lo && v[i] <= kMax) << "fast_max_pool " << what << " out of valid int32 range";
    }
}

FastMaxPoolOp::FastMaxPoolOp(
    Var* x, NanoVector kernel, NanoVector stride, NanoVector padding,
    NanoVector out_spatial, bool need_indices, bool is_3d
) : x(x), out(nullptr), idxs(nullptr), kernel(kernel), stride(stride),
    padding(padding), out_spatial(out_spatial), need_indices(need_indices),
    is_3d(is_3d), compute_indices(false) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_max_pool requires CUDA";
    if (is_3d) {
        USER_CHECK(x->shape.size() == 5 && kernel.size() == 3 && stride.size() == 3 && padding.size() == 3 && out_spatial.size() == 3)
            << "fast_max_pool3d expects 5D input and 3-element params";
    } else {
        bool ok_1d = (x->shape.size() == 3 && kernel.size() == 1 && stride.size() == 1 && padding.size() == 1 && out_spatial.size() == 1);
        bool ok_2d = (x->shape.size() == 4 && kernel.size() == 2 && stride.size() == 2 && padding.size() == 2 && out_spatial.size() == 2);
        USER_CHECK(ok_1d || ok_2d)
            << "fast_max_pool expects 3D/4D input and matching 1/2-element params";
    }
    {
        constexpr int64 kMax = std::numeric_limits<int>::max();
        for (int i = 2; i < (int)x->shape.size(); ++i) {
            USER_CHECK(x->shape[i] <= kMax) << "fast_max_pool input dim exceeds int32 range";
        }
    }
    check_mp_i32_dims(kernel, 1, "kernel");
    check_mp_i32_dims(stride, 1, "stride");
    check_mp_i32_dims(padding, 0, "padding");
    check_mp_i32_dims(out_spatial, 0, "out_spatial");
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<vector<VarPtr>, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, bool>("fast_max_pool");
        auto res = ctor(xc.ptr, kernel, stride, padding, out_spatial, need_indices, is_3d);
        forward(res[0]);
        forward(res[1]);
        return;
    }
    USER_CHECK(fast_mp_dtype_id(x->dtype()) >= 0) << "fast_max_pool requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    idxs = create_output(nullptr, ns_int64);
    idxs->set_stop_grad();
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    compute_indices = need_indices || !grad_off;
    if (!grad_off) {
        idxs->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastMaxPoolOp::infer_shape() {
    NanoVector oshape;
    oshape.push_back(x->shape[0]);
    oshape.push_back(x->shape[1]);
    for (int i = 0; i < (int)out_spatial.size(); ++i) oshape.push_back(out_spatial[i]);
    out->set_shape(oshape);
    idxs->set_shape(compute_indices ? oshape : NanoVector(0));
}

void FastMaxPoolOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_mp_dtype_id(x->dtype());
    int64_t* idx_ptr = compute_indices ? static_cast<int64_t*>(idxs->mem_ptr) : nullptr;
    int64_t N = x->shape[0], C = x->shape[1];
    if (!is_3d) {
        if (x->shape.size() == 3) {
            cuda_fast_max_pool2d_t(
                x->mem_ptr, out->mem_ptr, idx_ptr,
                N, C, 1, x->shape[2], 1, out_spatial[0],
                1, kernel[0], 1, stride[0], 0, padding[0], dt);
        } else {
            cuda_fast_max_pool2d_t(
                x->mem_ptr, out->mem_ptr, idx_ptr,
                N, C, x->shape[2], x->shape[3], out_spatial[0], out_spatial[1],
                kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], dt);
        }
    } else {
        cuda_fast_max_pool3d_t(
            x->mem_ptr, out->mem_ptr, idx_ptr,
            N, C, x->shape[2], x->shape[3], x->shape[4],
            out_spatial[0], out_spatial[1], out_spatial[2],
            kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], dt);
    }
#else
    USER_ERROR << "fast_max_pool requires CUDA";
#endif
}

VarPtr FastMaxPoolOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    if (out_v != out) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, Var*, NanoVector>("fast_max_pool_bwd");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    VarPtr result = make_bwd(df, idxs, x->shape);
    if (current_grad_create_graph()) {
        auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
        auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
        auto never = make_binary(x, x, ns_less);
        result = make_ternary(never.ptr, x, result.ptr);
    }
    return result;
}

} // namespace jittor
