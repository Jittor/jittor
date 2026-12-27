// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_grid_sample_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_gs_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastGridSampleOp::FastGridSampleOp(Var* x, Var* grid, int mode, int padding_mode, bool align_corners)
    : x(x), grid(grid), out(nullptr), mode(mode), padding_mode(padding_mode), align_corners(align_corners) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_grid_sample requires CUDA";
    USER_CHECK(x->shape.size() == 4 && grid->shape.size() == 4 && grid->shape[3] == 2 && x->shape[0] == grid->shape[0])
        << "fast_grid_sample requires 4D NCHW x and NHW2 grid";
    USER_CHECK(x->dtype() == grid->dtype()) << "fast_grid_sample dtype mismatch";
    USER_CHECK(mode == 0 || mode == 1) << "fast_grid_sample invalid mode";
    USER_CHECK(padding_mode >= 0 && padding_mode <= 2) << "fast_grid_sample invalid padding_mode";
    USER_CHECK(fast_gs_dtype_id(x->dtype()) >= 0) << "fast_grid_sample requires float32/float16/bfloat16/float64";
    if (!x->is_contiguous() || !grid->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr gc = grid->is_contiguous() ? VarPtr(grid) : contiguous_storage(grid);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int, bool>("fast_grid_sample");
        forward(ctor(xc.ptr, gc.ptr, mode, padding_mode, align_corners));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad()
        || ((x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled))
            && (grid->is_stop_grad() || grid->flag(VarFlags::_requires_grad_disabled)));
    if (!grad_off) {
        x->set_flag(VarFlags::_needed_by_backward);
        grid->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastGridSampleOp::infer_shape() {
    out->set_shape({x->shape[0], x->shape[1], grid->shape[1], grid->shape[2]});
}

void FastGridSampleOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_grid_sample_2d_t(
        x->mem_ptr, grid->mem_ptr, out->mem_ptr,
        x->shape[0], x->shape[1], x->shape[2], x->shape[3], grid->shape[1], grid->shape[2],
        mode, padding_mode, align_corners ? 1 : 0, fast_gs_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_grid_sample requires CUDA";
#endif
}

VarPtr FastGridSampleOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, Var*, Var*, int, int, bool, bool>("fast_grid_sample_bwd");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    return make_bwd(x, grid, df, mode, padding_mode, align_corners, v_index == 1);
}

} // namespace jittor
