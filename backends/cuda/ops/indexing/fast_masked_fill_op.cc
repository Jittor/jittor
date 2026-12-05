// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_masked_fill_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_mfill_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

FastMaskedFillOp::FastMaskedFillOp(Var* x, Var* mask, double fill_val)
    : x(x), mask(mask), out(nullptr), fill_val(fill_val) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_masked_fill requires CUDA";
    USER_CHECK(x->shape == mask->shape) << "fast_masked_fill shape mismatch";
    USER_CHECK(mask->dtype() == ns_bool) << "fast_masked_fill requires bool mask";
    int dt = fast_mfill_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_masked_fill unsupported dtype";
    if (!x->is_contiguous() || !mask->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr mc = mask->is_contiguous() ? VarPtr(mask) : contiguous_storage(mask);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, double>("fast_masked_fill");
        forward(ctor(xc.ptr, mc.ptr, fill_val));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        mask->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastMaskedFillOp::infer_shape() {
    out->set_shape(x->shape);
}

void FastMaskedFillOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_masked_fill(
        x->mem_ptr, static_cast<const uint8_t*>(mask->mem_ptr), out->mem_ptr,
        x->num, fill_val, fast_mfill_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_masked_fill requires CUDA";
#endif
}

VarPtr FastMaskedFillOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_mfill = op_constructor<VarPtr, Var*, Var*, double>("fast_masked_fill");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    return make_mfill(df, mask, 0.0);
}

} // namespace jittor
