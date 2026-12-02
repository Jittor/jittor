// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_resize_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_rs_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastResizeOp::FastResizeOp(Var* x, int64 oH, int64 oW, int mode, bool align_corners, bool tf_mode)
    : x(x), out(nullptr), oH(oH), oW(oW), mode(mode), align_corners(align_corners), tf_mode(tf_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_resize requires CUDA";
    USER_CHECK(x->shape.size() == 4 && oH >= 0 && oW >= 0) << "fast_resize requires 4D NCHW";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_resize invalid mode";
    USER_CHECK(fast_rs_dtype_id(x->dtype()) >= 0) << "fast_resize requires float32/float16/bfloat16";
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
    out->set_shape({x->shape[0], x->shape[1], oH, oW});
}

void FastResizeOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_resize_2d_t(
        x->mem_ptr, out->mem_ptr,
        x->shape[0], x->shape[1], x->shape[2], x->shape[3], oH, oW,
        mode, align_corners ? 1 : 0, tf_mode ? 1 : 0, fast_rs_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_resize requires CUDA";
#endif
}

VarPtr FastResizeOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize_bwd");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    return make_bwd(df, x->shape[2], x->shape[3], mode, align_corners, tf_mode);
}

} // namespace jittor
