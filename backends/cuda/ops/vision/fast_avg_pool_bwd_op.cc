// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_avg_pool_bwd_op.h"
#include <limits>
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_apb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastAvgPoolBwdOp::FastAvgPoolBwdOp(
    Var* dy, NanoVector kernel, NanoVector stride, NanoVector padding,
    NanoVector in_spatial, bool count_include_pad, int mode
) : dy(dy), dx(nullptr), kernel(kernel), stride(stride), padding(padding),
    in_spatial(in_spatial), count_include_pad(count_include_pad), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_avg_pool_bwd requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_avg_pool_bwd invalid mode";
    if (mode == 1) {
        USER_CHECK(dy->shape.size() == 5 && kernel.size() == 3 && stride.size() == 3
                   && padding.size() == 3 && in_spatial.size() == 3)
            << "fast_avg_pool_bwd 3d expects 5D dy and 3-element params";
    } else if (mode == 0) {
        bool ok_1d = (dy->shape.size() == 3 && kernel.size() == 1 && stride.size() == 1
                      && padding.size() == 1 && in_spatial.size() == 1);
        bool ok_2d = (dy->shape.size() == 4 && kernel.size() == 2 && stride.size() == 2
                      && padding.size() == 2 && in_spatial.size() == 2);
        USER_CHECK(ok_1d || ok_2d) << "fast_avg_pool_bwd expects 3D/4D dy and matching 1/2-element params";
    } else {
        bool ok_1d = (dy->shape.size() == 3 && in_spatial.size() == 1);
        bool ok_2d = (dy->shape.size() == 4 && in_spatial.size() == 2);
        USER_CHECK(ok_1d || ok_2d) << "fast_avg_pool_bwd adaptive expects 3D/4D dy and matching 1/2-element in_spatial";
    }
    {
        constexpr int64 kMax = std::numeric_limits<int>::max();
        for (int i = 2; i < (int)dy->shape.size(); ++i) {
            USER_CHECK(dy->shape[i] >= 0 && dy->shape[i] <= kMax) << "fast_avg_pool_bwd dy spatial dim out of range";
        }
        if (mode == 0 || mode == 1) {
            for (int i = 0; i < (int)kernel.size(); ++i) USER_CHECK(kernel[i] >= 1 && kernel[i] <= kMax) << "fast_avg_pool_bwd kernel out of range";
            for (int i = 0; i < (int)stride.size(); ++i) USER_CHECK(stride[i] >= 1 && stride[i] <= kMax) << "fast_avg_pool_bwd stride out of range";
            for (int i = 0; i < (int)padding.size(); ++i) USER_CHECK(padding[i] >= 0 && padding[i] <= kMax) << "fast_avg_pool_bwd padding out of range";
        }
        for (int i = 0; i < (int)in_spatial.size(); ++i) USER_CHECK(in_spatial[i] >= 0 && in_spatial[i] <= kMax) << "fast_avg_pool_bwd in_spatial out of range";
    }
    if (!dy->is_contiguous()) {
        VarPtr dc = contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool_bwd");
        forward(ctor(dc.ptr, kernel, stride, padding, in_spatial, count_include_pad, mode));
        return;
    }
    USER_CHECK(fast_apb_dtype_id(dy->dtype()) >= 0) << "fast_avg_pool_bwd requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dy->dtype());
}

void FastAvgPoolBwdOp::infer_shape() {
    NanoVector oshape;
    oshape.push_back(dy->shape[0]);
    oshape.push_back(dy->shape[1]);
    for (int i = 0; i < (int)in_spatial.size(); ++i) oshape.push_back(in_spatial[i]);
    dx->set_shape(oshape);
}

void FastAvgPoolBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!dx->num) return;
    int dt = fast_apb_dtype_id(dy->dtype());
    int cp = count_include_pad ? 1 : 0;
    int64_t N = dy->shape[0], C = dy->shape[1];
    if (mode == 2) {
        if (dy->shape.size() == 3) {
            cuda_fast_adaptive_avg_pool2d_bwd(
                dy->mem_ptr, dx->mem_ptr, N, C, 1, in_spatial[0], 1, dy->shape[2], dt);
        } else {
            cuda_fast_adaptive_avg_pool2d_bwd(
                dy->mem_ptr, dx->mem_ptr, N, C, in_spatial[0], in_spatial[1], dy->shape[2], dy->shape[3], dt);
        }
    } else if (mode == 0) {
        if (dy->shape.size() == 3) {
            cuda_fast_avg_pool2d_bwd(
                dy->mem_ptr, dx->mem_ptr, N, C, 1, in_spatial[0], 1, dy->shape[2],
                1, kernel[0], 1, stride[0], 0, padding[0], cp, dt);
        } else {
            cuda_fast_avg_pool2d_bwd(
                dy->mem_ptr, dx->mem_ptr, N, C, in_spatial[0], in_spatial[1], dy->shape[2], dy->shape[3],
                kernel[0], kernel[1], stride[0], stride[1], padding[0], padding[1], cp, dt);
        }
    } else {
        cuda_fast_avg_pool3d_bwd(
            dy->mem_ptr, dx->mem_ptr, N, C, in_spatial[0], in_spatial[1], in_spatial[2],
            dy->shape[2], dy->shape[3], dy->shape[4],
            kernel[0], kernel[1], kernel[2], stride[0], stride[1], stride[2], padding[0], padding[1], padding[2], cp, dt);
    }
#else
    USER_ERROR << "fast_avg_pool_bwd requires CUDA";
#endif
}

VarPtr FastAvgPoolBwdOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_fwd = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool");
    NanoVector out_spatial;
    for (int i = 2; i < (int)dy->shape.size(); ++i) out_spatial.push_back(dy->shape[i]);
    return make_fwd(dout, kernel, stride, padding, out_spatial, count_include_pad, mode);
}

} // namespace jittor
