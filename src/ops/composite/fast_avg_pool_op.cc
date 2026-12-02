// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_avg_pool_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_ap_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastAvgPoolOp::FastAvgPoolOp(
    Var* x, NanoVector kernel, NanoVector stride, NanoVector padding,
    NanoVector out_spatial, bool count_include_pad, int mode
) : x(x), out(nullptr), kernel(kernel), stride(stride), padding(padding),
    out_spatial(out_spatial), count_include_pad(count_include_pad), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_avg_pool requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_avg_pool invalid mode";
    if (mode == 1) {
        USER_CHECK(x->shape.size() == 5 && kernel.size() == 3 && stride.size() == 3 && padding.size() == 3 && out_spatial.size() == 3)
            << "fast_avg_pool3d expects 5D input and 3-element params";
    } else if (mode == 0) {
        USER_CHECK(x->shape.size() == 4 && kernel.size() == 2 && stride.size() == 2 && padding.size() == 2 && out_spatial.size() == 2)
            << "fast_avg_pool2d expects 4D input and 2-element params";
    } else {
        USER_CHECK(x->shape.size() == 4 && out_spatial.size() == 2)
            << "fast_adaptive_avg_pool2d expects 4D input and 2-element out_spatial";
    }
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool");
        forward(ctor(xc.ptr, kernel, stride, padding, out_spatial, count_include_pad, mode));
        return;
    }
    USER_CHECK(fast_ap_dtype_id(x->dtype()) >= 0) << "fast_avg_pool requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastAvgPoolOp::infer_shape() {
    NanoVector oshape;
    oshape.push_back(x->shape[0]);
    oshape.push_back(x->shape[1]);
    for (int i = 0; i < (int)out_spatial.size(); ++i) oshape.push_back(out_spatial[i]);
    out->set_shape(oshape);
}

void FastAvgPoolOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_ap_dtype_id(x->dtype());
    int cp = count_include_pad ? 1 : 0;
    int64_t N = x->shape[0], C = x->shape[1];
    if (mode == 2) {
        int64_t H = x->shape[2], W = x->shape[3], oH = out_spatial[0], oW = out_spatial[1];
        if (dt == 0) {
            cuda_fast_adaptive_avg_pool2d_f32(
                static_cast<const float*>(x->mem_ptr), static_cast<float*>(out->mem_ptr), N, C, H, W, oH, oW);
        } else {
            cuda_fast_adaptive_avg_pool2d_16f(x->mem_ptr, out->mem_ptr, N, C, H, W, oH, oW, dt == 2 ? 1 : 0);
        }
    } else if (mode == 0) {
        int64_t H = x->shape[2], W = x->shape[3], oH = out_spatial[0], oW = out_spatial[1];
        if (dt == 0) {
            cuda_fast_avg_pool2d_f32(
                static_cast<const float*>(x->mem_ptr), static_cast<float*>(out->mem_ptr),
                N, C, H, W, oH, oW, kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], cp);
        } else {
            cuda_fast_avg_pool2d_16f(
                x->mem_ptr, out->mem_ptr,
                N, C, H, W, oH, oW, kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], cp, dt == 2 ? 1 : 0);
        }
    } else {
        int64_t D = x->shape[2], H = x->shape[3], W = x->shape[4];
        int64_t oD = out_spatial[0], oH = out_spatial[1], oW = out_spatial[2];
        if (dt == 0) {
            cuda_fast_avg_pool3d_f32(
                static_cast<const float*>(x->mem_ptr), static_cast<float*>(out->mem_ptr),
                N, C, D, H, W, oD, oH, oW,
                kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], cp);
        } else {
            cuda_fast_avg_pool3d_16f(
                x->mem_ptr, out->mem_ptr,
                N, C, D, H, W, oD, oH, oW,
                kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], cp, dt == 2 ? 1 : 0);
        }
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
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    NanoVector in_spatial;
    for (int i = 2; i < (int)x->shape.size(); ++i) in_spatial.push_back(x->shape[i]);
    return make_bwd(df, kernel, stride, padding, in_spatial, count_include_pad, mode);
}

} // namespace jittor
