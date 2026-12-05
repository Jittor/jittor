// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_slice_fill_op.h"
#include "core/var.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
inline int slice_fill_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}
} // namespace

FastSliceFillOp::FastSliceFillOp(
    Var* x, NanoVector starts, NanoVector lens, NanoVector steps, float64 fill_val
) : FastSliceFillOp(x, starts, lens, steps, fill_val, false) {}

FastSliceFillOp::FastSliceFillOp(
    Var* x, NanoVector starts, NanoVector lens, NanoVector steps, float64 fill_val,
    bool version_recorded
) : x(x), out(nullptr), starts(starts), lens(lens), steps(steps), fill_val(fill_val),
    version_recorded(version_recorded) {
    bool grad_free = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    USER_CHECK(grad_free) << "fast_slice_fill requires no_grad or non-differentiable target";
    USER_CHECK(construction_target_backend(x) == BackendId::Cuda)
        << "fast_slice_fill requires CUDA";
    USER_CHECK(slice_fill_dtype_id(x->dtype()) >= 0)
        << "fast_slice_fill unsupported dtype: " << x->dtype();
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    out->set_stop_grad();
}

VarPtr FastSliceFillOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_slice_fill is inference-only and has no backward";
    return nullptr;
}

void FastSliceFillOp::infer_shape() {
    int rank = (int)x->shape.size();
    USER_CHECK(rank >= 1 && rank <= 8) << "fast_slice_fill supports rank 1..8";
    USER_CHECK((int)starts.size() == rank && (int)lens.size() == rank && (int)steps.size() == rank)
        << "fast_slice_fill slice metadata mismatch";
    USER_CHECK(x->is_contiguous()) << "fast_slice_fill requires contiguous destination";
    for (int d = 0; d < rank; ++d) {
        USER_CHECK(steps[d] >= 1 && lens[d] >= 0) << "fast_slice_fill invalid step/len";
        if (lens[d] > 0) {
            int64 last = starts[d] + (lens[d] - 1) * steps[d];
            USER_CHECK(starts[d] >= 0 && last < x->shape[d])
                << "fast_slice_fill slice out of bounds at axis " << d;
        }
    }
    out->set_shape(x->shape);
    out->storage_strides = x->storage_strides;
    out->share_with(x);
    if (!ordered) {
        ordered = true;
        order_after_readers(this, {x});
    }
}

void FastSliceFillOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int rank = (int)x->shape.size();
    int64_t st[8], ln[8], sp[8], strides[8];
    int64_t total = 1;
    int64_t stride = 1;
    for (int d = rank - 1; d >= 0; --d) {
        strides[d] = stride;
        stride *= x->shape[d];
        st[d] = starts[d];
        ln[d] = lens[d];
        sp[d] = steps[d];
        total *= ln[d];
    }
    if (total <= 0) return;
    if (version_recorded) {
        version_recorded = false;
    } else {
        x->note_storage_mutation();
        if (x->autograd_alias) ++*x->autograd_alias->version;
    }
    int dt_id = slice_fill_dtype_id(x->dtype());
    cuda_fast_slice_fill(out->mem_ptr, strides, st, ln, sp, rank, fill_val, dt_id);
#else
    USER_ERROR << "fast_slice_fill requires CUDA";
#endif
}

} // namespace jittor
