// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_resize_bwd_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_rsb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastResizeBwdOp::FastResizeBwdOp(Var* dy, int64 H, int64 W, int mode, bool align_corners, bool tf_mode)
    : dy(dy), dx(nullptr), H(H), W(W), mode(mode), align_corners(align_corners), tf_mode(tf_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_resize_bwd requires CUDA";
    if (!dy->is_contiguous()) {
        VarPtr dc = contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize_bwd");
        forward(ctor(dc.ptr, H, W, mode, align_corners, tf_mode));
        return;
    }
    USER_CHECK(fast_rsb_dtype_id(dy->dtype()) >= 0) << "fast_resize_bwd requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dy->dtype());
}

void FastResizeBwdOp::infer_shape() {
    dx->set_shape({dy->shape[0], dy->shape[1], H, W});
}

void FastResizeBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!dx->num) return;
    cuda_fast_resize_2d_bwd(
        dy->mem_ptr, dx->mem_ptr,
        dy->shape[0], dy->shape[1], H, W, dy->shape[2], dy->shape[3],
        mode, align_corners ? 1 : 0, tf_mode ? 1 : 0, fast_rsb_dtype_id(dy->dtype()));
#else
    USER_ERROR << "fast_resize_bwd requires CUDA";
#endif
}

VarPtr FastResizeBwdOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_fwd = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize");
    return make_fwd(dout, dy->shape[2], dy->shape[3], mode, align_corners, tf_mode);
}

} // namespace jittor
