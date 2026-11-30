// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_silu_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_FLAG(bool, no_grad);

static int fast_silu_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastSiluOp::FastSiluOp(Var* x) : x(x), out(nullptr) {
    USER_CHECK(no_grad || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled))
        << "fast_silu requires no_grad or non-differentiable input";
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_silu requires CUDA";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*>("fast_silu");
        forward(ctor(xc.ptr));
        return;
    }
    int dt = fast_silu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_silu requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    out->set_stop_grad();
}

VarPtr FastSiluOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_silu is inference-only and has no backward";
    return nullptr;
}

void FastSiluOp::infer_shape() {
    out->set_shape(x->shape);
}

void FastSiluOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_silu(x->mem_ptr, out->mem_ptr, out->num, fast_silu_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_silu requires CUDA";
#endif
}

} // namespace jittor
