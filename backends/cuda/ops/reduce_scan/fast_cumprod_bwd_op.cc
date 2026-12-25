// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/reduce_scan/fast_cumprod_bwd_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_cpb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastCumprodBwdOp::FastCumprodBwdOp(Var* x, Var* dy, int d)
    : x(x), dy(dy), out(nullptr), dim(d) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cumprod_bwd requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim > 0) << "fast_cumprod_bwd requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_cumprod_bwd dim out of range";
    USER_CHECK(x->dtype() == dy->dtype()) << "fast_cumprod_bwd dtype mismatch";
    if (!x->is_contiguous() || !dy->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr dyc = dy->is_contiguous() ? VarPtr() : contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_cumprod_bwd");
        forward(ctor(xc ? xc.ptr : x, dyc ? dyc.ptr : dy, dim));
        return;
    }
    int dt = fast_cpb_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_cumprod_bwd requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastCumprodBwdOp::infer_shape() {
    USER_CHECK(x->shape == dy->shape) << "fast_cumprod_bwd shape mismatch";
    out->set_shape(x->shape);
}

void FastCumprodBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x->shape[i];
    int64_t dim_size = x->shape[dim];
    int64_t inner = 1;
    for (int i = dim + 1; i < ndim; ++i) inner *= x->shape[i];
    int dt = fast_cpb_dtype_id(x->dtype());
    if (dt == 0) {
        cuda_fast_cumprod_bwd(
            x->mem_ptr, dy->mem_ptr, out->mem_ptr, nullptr,
            outer, dim_size, inner, 0);
    } else {
        auto tmp = runtime_executor().alloc_temp(static_cast<size_t>(out->num) * sizeof(float));
        cuda_fast_cumprod_bwd(
            x->mem_ptr, dy->mem_ptr, out->mem_ptr, static_cast<float*>(tmp.ptr),
            outer, dim_size, inner, dt);
    }
#else
    USER_ERROR << "fast_cumprod_bwd requires CUDA";
#endif
}

} // namespace jittor
