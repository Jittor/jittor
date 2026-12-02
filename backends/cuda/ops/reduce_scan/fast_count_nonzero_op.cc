// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/reduce_scan/fast_count_nonzero_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_cnz_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

FastCountNonzeroOp::FastCountNonzeroOp(Var* x, int d) : x(x), out(nullptr), dim(d) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_count_nonzero requires CUDA";
    if (dim != -1000) {
        int ndim = static_cast<int>(x->shape.size());
        if (dim < 0) dim += ndim;
        USER_CHECK(dim >= 0 && dim < ndim) << "fast_count_nonzero dim out of range";
    }
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int>("fast_count_nonzero");
        forward(ctor(xc.ptr, dim));
        return;
    }
    int dt = fast_cnz_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_count_nonzero unsupported dtype";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, ns_int64);
    out->set_stop_grad();
}

void FastCountNonzeroOp::infer_shape() {
    if (dim == -1000) {
        out->set_shape(NanoVector());
        out->set_flag(VarFlags::_is_scalar);
        return;
    }
    NanoVector oshape;
    int ndim = static_cast<int>(x->shape.size());
    for (int i = 0; i < ndim; ++i)
        if (i != dim) oshape.push_back(x->shape[i]);
    out->set_shape(oshape);
    if (oshape.size() == 0) out->set_flag(VarFlags::_is_scalar);
}

void FastCountNonzeroOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    int dt = fast_cnz_dtype_id(x->dtype());
    if (dim == -1000) {
        cuda_fast_count_nonzero(x->mem_ptr, static_cast<int64_t*>(out->mem_ptr), x->num, dt);
        return;
    }
    int ndim = static_cast<int>(x->shape.size());
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x->shape[i];
    int64_t dim_sz = x->shape[dim];
    int64_t inner = 1;
    for (int i = dim + 1; i < ndim; ++i) inner *= x->shape[i];
    cuda_fast_count_nonzero_dim(
        x->mem_ptr, static_cast<int64_t*>(out->mem_ptr), outer, dim_sz, inner, dt);
#else
    USER_ERROR << "fast_count_nonzero requires CUDA";
#endif
}

} // namespace jittor
