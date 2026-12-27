// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_max_pool_bwd_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_mpb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastMaxPoolBwdOp::FastMaxPoolBwdOp(Var* dy, Var* idxs, NanoVector in_shape)
    : dy(dy), idxs(idxs), dx(nullptr), in_shape(in_shape) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_max_pool_bwd requires CUDA";
    USER_CHECK(idxs->dtype() == ns_int64 && idxs->shape == dy->shape) << "fast_max_pool_bwd idx mismatch";
    USER_CHECK(in_shape.size() == dy->shape.size() && in_shape.size() >= 3
               && in_shape[0] == dy->shape[0] && in_shape[1] == dy->shape[1])
        << "fast_max_pool_bwd in_shape batch/channel mismatch";
    if (!dy->is_contiguous() || !idxs->is_contiguous()) {
        VarPtr dc = dy->is_contiguous() ? VarPtr(dy) : contiguous_storage(dy);
        VarPtr ic = idxs->is_contiguous() ? VarPtr(idxs) : contiguous_storage(idxs);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, NanoVector>("fast_max_pool_bwd");
        forward(ctor(dc.ptr, ic.ptr, in_shape));
        return;
    }
    USER_CHECK(fast_mpb_dtype_id(dy->dtype()) >= 0) << "fast_max_pool_bwd requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dy->dtype());
}

void FastMaxPoolBwdOp::infer_shape() {
    dx->set_shape(in_shape);
}

void FastMaxPoolBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!dx->num) return;
    int64_t NC = in_shape[0] * in_shape[1];
    int64_t in_spatial = 1;
    for (int i = 2; i < (int)in_shape.size(); ++i) in_spatial *= in_shape[i];
    int64_t out_spatial = 1;
    for (int i = 2; i < (int)dy->shape.size(); ++i) out_spatial *= dy->shape[i];
    cuda_fast_max_pool_bwd(
        dy->mem_ptr, static_cast<const int64_t*>(idxs->mem_ptr), dx->mem_ptr,
        NC, in_spatial, out_spatial, fast_mpb_dtype_id(dy->dtype()));
#else
    USER_ERROR << "fast_max_pool_bwd requires CUDA";
#endif
}

VarPtr FastMaxPoolBwdOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0) return nullptr;
    // 2nd-order: gather dout along flattened spatial dim using idxs
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_gather = op_constructor<VarPtr, Var*, Var*, int, int>("fast_gather");
    int64 NC = in_shape[0] * in_shape[1];
    if (NC == 0 || dx->num == 0 || dy->num == 0) {
        static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
        static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
        static auto make_bcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
        float z = 0.0f;
        VarPtr zv = make_array(&z, NanoVector(1), ns_float32);
        if (dy->dtype() != ns_float32) zv = make_unary(zv.ptr, dy->dtype());
        return make_bcast(zv.ptr, dy->shape, NanoVector());
    }
    int64 in_sp = dx->num / NC;
    int64 out_sp = dy->num / NC;
    VarPtr g2 = make_reshape(dout, NanoVector(NC, in_sp));
    VarPtr i2 = make_reshape(idxs, NanoVector(NC, out_sp));
    VarPtr res = make_gather(g2.ptr, i2.ptr, 1, 0);
    return make_reshape(res.ptr, dy->shape);
}

} // namespace jittor
