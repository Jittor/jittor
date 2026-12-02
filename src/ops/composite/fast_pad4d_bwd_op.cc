// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_pad4d_bwd_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_padb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastPad4dBwdOp::FastPad4dBwdOp(Var* dy, int64 H, int64 W, int64 pl, int64 pr, int64 pt, int64 pb, int mode)
    : dy(dy), dx(nullptr), H(H), W(W), pl(pl), pr(pr), pt(pt), pb(pb), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_pad4d_bwd requires CUDA";
    if (!dy->is_contiguous()) {
        VarPtr dc = contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int64, int64, int>("fast_pad4d_bwd");
        forward(ctor(dc.ptr, H, W, pl, pr, pt, pb, mode));
        return;
    }
    USER_CHECK(fast_padb_dtype_id(dy->dtype()) >= 0) << "fast_pad4d_bwd requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dy->dtype());
}

void FastPad4dBwdOp::infer_shape() {
    dx->set_shape({dy->shape[0], dy->shape[1], H, W});
}

void FastPad4dBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!dx->num) return;
    cuda_fast_pad_4d_bwd(
        dy->mem_ptr, dx->mem_ptr,
        dy->shape[0], dy->shape[1], H, W,
        pl, pr, pt, pb, mode, fast_padb_dtype_id(dy->dtype()));
#else
    USER_ERROR << "fast_pad4d_bwd requires CUDA";
#endif
}

VarPtr FastPad4dBwdOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_fwd = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int, double>("fast_pad4d");
    return make_fwd(dout, pl, pr, pt, pb, mode, 0.0);
}

} // namespace jittor
