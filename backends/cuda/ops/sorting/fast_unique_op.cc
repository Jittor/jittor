// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/sorting/fast_unique_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_unique_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

FastUniqueOp::FastUniqueOp(Var* x) : x(x), out(nullptr) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_unique requires CUDA";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*>("fast_unique");
        forward(ctor(xc.ptr));
        return;
    }
    int dt = fast_unique_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_unique requires float32/int32/int64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    out->set_stop_grad();
}

void FastUniqueOp::infer_shape() {
    int64 n = std::abs(x->num);
    out->set_shape(n > 0 ? NanoVector(-n) : NanoVector(0));
}

void FastUniqueOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    int64 n = x->num;
    if (n <= 0) {
        out->set_shape({0});
        return;
    }
    int dev_id = current_device();
    int64_t nnz = cuda_fast_unique_1d(dev_id, x->mem_ptr, out->mem_ptr, n, fast_unique_dtype_id(x->dtype()));
    CHECK(nnz >= 0) << "cuda_fast_unique_1d failed";
    out->set_shape({nnz});
#else
    USER_ERROR << "fast_unique requires CUDA";
#endif
}

} // namespace jittor
