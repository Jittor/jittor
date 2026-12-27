// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/sorting/fast_searchsorted_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_ss_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

FastSearchsortedOp::FastSearchsortedOp(Var* sorted, Var* values, bool right, bool out_i32)
    : sorted(sorted), values(values), out(nullptr), right(right), out_i32(out_i32) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_searchsorted requires CUDA";
    USER_CHECK(sorted->dtype() == values->dtype()) << "fast_searchsorted requires matching dtypes";
    USER_CHECK(sorted->shape.size() >= 1) << "fast_searchsorted sorted rank >= 1";
    if (sorted->shape.size() > 1) {
        USER_CHECK(values->shape.size() == sorted->shape.size())
            << "fast_searchsorted batched rank mismatch";
        for (size_t i = 0; i + 1 < sorted->shape.size(); ++i) {
            USER_CHECK(sorted->shape[i] == values->shape[i])
                << "fast_searchsorted batched prefix mismatch at dim " << i;
        }
    }
    if (out_i32) {
        USER_CHECK(sorted->shape[sorted->shape.size() - 1] <= 0x7fffffffLL)
            << "fast_searchsorted out_int32 requires sorted length <= INT32_MAX";
    }
    if (!sorted->is_contiguous() || !values->is_contiguous()) {
        VarPtr sc = sorted->is_contiguous() ? VarPtr(sorted) : contiguous_storage(sorted);
        VarPtr vc = values->is_contiguous() ? VarPtr(values) : contiguous_storage(values);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, bool, bool>("fast_searchsorted");
        forward(ctor(sc.ptr, vc.ptr, right, out_i32));
        return;
    }
    int dt = fast_ss_dtype_id(sorted->dtype());
    USER_CHECK(dt >= 0) << "fast_searchsorted unsupported dtype";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, out_i32 ? ns_int32 : ns_int64);
    out->set_stop_grad();
}

void FastSearchsortedOp::infer_shape() {
    out->set_shape(values->shape);
}

void FastSearchsortedOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t sorted_len = sorted->shape[sorted->shape.size() - 1];
    int64_t batches = 1;
    int64_t vals_per_batch = values->num;
    int64_t batch_stride = 0;
    if (sorted->shape.size() > 1) {
        int nd = static_cast<int>(sorted->shape.size());
        for (int i = 0; i < nd - 1; ++i) batches *= sorted->shape[i];
        vals_per_batch = values->num / batches;
        batch_stride = sorted_len;
    }
    cuda_fast_searchsorted(
        sorted->mem_ptr, values->mem_ptr, out->mem_ptr,
        batches, sorted_len, vals_per_batch, batch_stride,
        right ? 1 : 0, out_i32 ? 1 : 0, fast_ss_dtype_id(sorted->dtype()));
#else
    USER_ERROR << "fast_searchsorted requires CUDA";
#endif
}

} // namespace jittor
