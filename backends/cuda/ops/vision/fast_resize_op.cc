// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_resize_op.h"
#include <limits>
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_rs_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

// mode: 0=bilinear NCHW, 1=nearest NCHW, 2=nearest-exact NCHW,
//       3=bilinear NHWC, 4=nearest-2x NHWC, 5=bicubic NCHW (f32 inference)
FastResizeOp::FastResizeOp(Var* x, int64 oH, int64 oW, int mode, bool align_corners, bool tf_mode)
    : x(x), out(nullptr), oH(oH), oW(oW), mode(mode), align_corners(align_corners), tf_mode(tf_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_resize requires CUDA";
    USER_CHECK(x->shape.size() == 4 && oH >= 0 && oW >= 0) << "fast_resize requires 4D input";
    USER_CHECK(mode >= 0 && mode <= 5) << "fast_resize invalid mode";
    if (mode == 3 || mode == 4 || mode == 5) {
        constexpr int64 kMax = std::numeric_limits<int>::max();
        USER_CHECK(oH <= kMax && oW <= kMax && x->shape[1] <= kMax && x->shape[2] <= kMax && x->shape[3] <= kMax)
            << "fast_resize dims exceed int32 range";
    }
    if (mode == 4) {
        USER_CHECK(oH == x->shape[1] * 2 && oW == x->shape[2] * 2)
            << "fast_resize NHWC nearest-2x expects oH == 2*H and oW == 2*W";
    }
    if (mode == 5) {
        USER_CHECK(x->dtype() == ns_float32) << "fast_resize bicubic requires float32";
    }
    USER_CHECK(fast_rs_dtype_id(x->dtype()) >= 0) << "fast_resize requires float32/float16/bfloat16/float64";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize");
        forward(ctor(xc.ptr, oH, oW, mode, align_corners, tf_mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastResizeOp::infer_shape() {
    if (mode == 3 || mode == 4) {
        out->set_shape({x->shape[0], oH, oW, x->shape[3]});
    } else {
        out->set_shape({x->shape[0], x->shape[1], oH, oW});
    }
}

void FastResizeOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int dt = fast_rs_dtype_id(x->dtype());
    if (mode == 3) {
        cuda_fast_resize_bilinear_nhwc_t(
            x->mem_ptr, out->mem_ptr,
            x->shape[0], x->shape[1], x->shape[2], x->shape[3], oH, oW,
            align_corners ? 1 : 0, tf_mode ? 1 : 0, dt);
    } else if (mode == 4) {
        cuda_fast_resize_nearest2x_nhwc_t(
            x->mem_ptr, out->mem_ptr,
            x->shape[0], x->shape[1], x->shape[2], x->shape[3], dt);
    } else if (mode == 5) {
        cuda_fast_resize_bicubic_2d_f32(
            static_cast<const float*>(x->mem_ptr), static_cast<float*>(out->mem_ptr),
            x->shape[0], x->shape[1], x->shape[2], x->shape[3], oH, oW,
            align_corners ? 1 : 0);
    } else {
        cuda_fast_resize_2d_t(
            x->mem_ptr, out->mem_ptr,
            x->shape[0], x->shape[1], x->shape[2], x->shape[3], oH, oW,
            mode, align_corners ? 1 : 0, tf_mode ? 1 : 0, dt);
    }
#else
    USER_ERROR << "fast_resize requires CUDA";
#endif
}

VarPtr FastResizeOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    USER_CHECK(mode != 5) << "fast_resize bicubic mode is inference-only";
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize_bwd");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    if (mode == 3 || mode == 4) {
        static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");
        VarPtr df_nchw = make_transpose(df, NanoVector(0, 3, 1, 2));
        VarPtr dx_nchw = make_bwd(df_nchw.ptr, x->shape[1], x->shape[2], (mode == 3) ? 0 : 1, align_corners, tf_mode);
        return make_transpose(dx_nchw.ptr, NanoVector(0, 2, 3, 1));
    }
    return make_bwd(df, x->shape[2], x->shape[3], mode, align_corners, tf_mode);
}

} // namespace jittor
