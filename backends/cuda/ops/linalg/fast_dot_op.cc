// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/linalg/fast_dot_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_dot_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastDotOp::FastDotOp(Var* a, Var* b) : a(a), b(b), out(nullptr) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_dot requires CUDA";
    USER_CHECK(a->dtype() == b->dtype()) << "fast_dot dtype mismatch";
    int dt = fast_dot_dtype_id(a->dtype());
    USER_CHECK(dt >= 0) << "fast_dot requires float32/float16/bfloat16";
    if (!a->is_contiguous() || !b->is_contiguous()) {
        VarPtr ac = a->is_contiguous() ? VarPtr() : contiguous_storage(a);
        VarPtr bc = b->is_contiguous() ? VarPtr() : contiguous_storage(b);
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_dot");
        forward(ctor(ac ? ac.ptr : a, bc ? bc.ptr : b));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, a->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!runtime_flag_no_grad() && !(grad_off(a) && grad_off(b))) {
        if (!grad_off(a)) b->set_flag(VarFlags::_needed_by_backward);
        if (!grad_off(b)) a->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastDotOp::infer_shape() {
    USER_CHECK(a->shape.size() == 1 && b->shape.size() == 1 && a->shape[0] == b->shape[0])
        << "fast_dot expects 1D tensors of matching length";
    out->set_shape(NanoVector());
    out->set_flag(VarFlags::_is_scalar);
}

void FastDotOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int64_t n = a->num;
    int dt = fast_dot_dtype_id(a->dtype());
    if (n <= 16384) {
        cuda_fast_dot_single_block(a->mem_ptr, b->mem_ptr, out->mem_ptr, n, dt);
        return;
    }
    int n_blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 256));
    if (n_blocks < 1) n_blocks = 1;
    auto tmp = runtime_executor().alloc_temp(static_cast<size_t>(n_blocks) * sizeof(float));
    if (dt == 0) {
        cuda_fast_dot_f32(
            static_cast<const float*>(a->mem_ptr),
            static_cast<const float*>(b->mem_ptr),
            static_cast<float*>(out->mem_ptr),
            static_cast<float*>(tmp.ptr), n, n_blocks);
    } else {
        cuda_fast_dot_16f(
            a->mem_ptr, b->mem_ptr, out->mem_ptr,
            static_cast<float*>(tmp.ptr), n, n_blocks, dt == 2 ? 1 : 0);
    }
#else
    USER_ERROR << "fast_dot requires CUDA";
#endif
}

VarPtr FastDotOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != a->dtype()) {
        df_h = make_unary(dout, a->dtype());
        df = df_h.ptr;
    }
    VarPtr db = make_broadcast(df, a->shape, NanoVector());
    Var* other = (v_index == 0) ? b : a;
    return make_binary(db.ptr, other, ns_multiply);
}

} // namespace jittor
