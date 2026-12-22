// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/sorting/fast_nonzero_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_nonzero_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

FastNonzeroOp::FastNonzeroOp(Var* x) : x(x), out(nullptr) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_nonzero requires CUDA";
    USER_CHECK(x->shape.size() >= 1 && x->shape.size() <= 8) << "fast_nonzero requires 1 <= rank <= 8";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*>("fast_nonzero");
        forward(ctor(xc.ptr));
        return;
    }
    int dt = fast_nonzero_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_nonzero unsupported dtype";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, ns_int64);
    out->set_stop_grad();
}

void FastNonzeroOp::infer_shape() {
    int64 ndim = static_cast<int64>(x->shape.size());
    int64 n = std::abs(x->num);
    out->set_shape(n > 0 ? NanoVector(-n, ndim) : NanoVector(0, ndim));
}

void FastNonzeroOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    int ndim = static_cast<int>(x->shape.size());
    int64 n = x->num;
    if (n <= 0) {
        out->set_shape({0, ndim});
        return;
    }
    int64_t dims[8] = {};
    for (int i = 0; i < ndim; ++i) dims[i] = x->shape[i];
    int dev_id = current_device();
    int64_t nnz = cuda_fast_nonzero(
        dev_id, x->mem_ptr, static_cast<int64_t*>(out->mem_ptr),
        ndim, dims, n, fast_nonzero_dtype_id(x->dtype()));
    CHECK(nnz >= 0) << "cuda_fast_nonzero failed";
    out->set_shape({nnz, static_cast<int64>(ndim)});
#else
    USER_ERROR << "fast_nonzero requires CUDA";
#endif
}

} // namespace jittor
