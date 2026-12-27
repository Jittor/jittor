// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_grid_sample_bwd_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_gsb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastGridSampleBwdOp::FastGridSampleBwdOp(
    Var* x, Var* grid, Var* dy, int mode, int padding_mode, bool align_corners, bool for_grid
) : x(x), grid(grid), dy(dy), out(nullptr),
    mode(mode), padding_mode(padding_mode), align_corners(align_corners), for_grid(for_grid) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_grid_sample_bwd requires CUDA";
    USER_CHECK(mode == 0 || mode == 1) << "fast_grid_sample_bwd invalid mode";
    USER_CHECK(padding_mode >= 0 && padding_mode <= 2) << "fast_grid_sample_bwd invalid padding_mode";
    if (!x->is_contiguous() || !grid->is_contiguous() || !dy->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr gc = grid->is_contiguous() ? VarPtr(grid) : contiguous_storage(grid);
        VarPtr dc = dy->is_contiguous() ? VarPtr(dy) : contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int, int, bool, bool>("fast_grid_sample_bwd");
        forward(ctor(xc.ptr, gc.ptr, dc.ptr, mode, padding_mode, align_corners, for_grid));
        return;
    }
    USER_CHECK(fast_gsb_dtype_id(x->dtype()) >= 0) << "fast_grid_sample_bwd requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastGridSampleBwdOp::infer_shape() {
    out->set_shape(for_grid ? grid->shape : x->shape);
}

void FastGridSampleBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_grid_sample_2d_bwd(
        x->mem_ptr, grid->mem_ptr, dy->mem_ptr,
        for_grid ? nullptr : out->mem_ptr,
        for_grid ? out->mem_ptr : nullptr,
        x->shape[0], x->shape[1], x->shape[2], x->shape[3],
        grid->shape[1], grid->shape[2],
        mode, padding_mode, align_corners ? 1 : 0, fast_gsb_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_grid_sample_bwd requires CUDA";
#endif
}

} // namespace jittor
