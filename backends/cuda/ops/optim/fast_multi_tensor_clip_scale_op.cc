// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/optim/fast_multi_tensor_clip_scale_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int mt_scale_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastMultiTensorClipScaleOp::FastMultiTensorClipScaleOp(
    vector<Var*>&& grads, Var* total_norm, float64 max_norm, float64 eps
) : grads(grads), total_norm(total_norm), max_norm(max_norm), eps(eps) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda)
        << "fast_multi_tensor_clip_scale requires CUDA";
    USER_CHECK(!this->grads.empty())
        << "fast_multi_tensor_clip_scale requires at least one gradient";
    USER_CHECK(mt_scale_dtype_id(total_norm->dtype()) >= 0 && total_norm->num == 1)
        << "fast_multi_tensor_clip_scale total_norm must be a floating-point scalar";
    for (auto* v : this->grads) {
        USER_CHECK(mt_scale_dtype_id(v->dtype()) >= 0)
            << "fast_multi_tensor_clip_scale supports float32/float16/bfloat16/float64, got " << v->dtype();
        USER_CHECK(v->is_contiguous())
            << "fast_multi_tensor_clip_scale requires contiguous tensors";
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    outs.reserve(this->grads.size());
    for (auto* v : this->grads) {
        Var* o = create_output(nullptr, v->dtype());
        o->set_stop_grad();
        outs.push_back(o);
    }
}

void FastMultiTensorClipScaleOp::infer_shape() {
    for (size_t i = 0; i < grads.size(); ++i) {
        outs[i]->set_shape(grads[i]->shape);
        outs[i]->share_with(grads[i]);
    }
    if (!ordered) {
        ordered = true;
        order_after_readers(this, grads);
    }
}

void FastMultiTensorClipScaleOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int count = static_cast<int>(outs.size());
    vector<void*> ptrs(count);
    vector<int64_t> numels(count);
    vector<uint8_t> dtypes(count);
    for (int i = 0; i < count; ++i) {
        Var* v = outs[i];
        ptrs[i] = v->mem_ptr;
        numels[i] = v->num;
        dtypes[i] = static_cast<uint8_t>(mt_scale_dtype_id(v->dtype()));
    }
    cuda_fast_multi_tensor_clip_scale(
        ptrs.data(), numels.data(), dtypes.data(), count,
        total_norm->mem_ptr, mt_scale_dtype_id(total_norm->dtype()), max_norm, eps);
#else
    USER_ERROR << "fast_multi_tensor_clip_scale requires CUDA";
#endif
}

VarPtr FastMultiTensorClipScaleOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_multi_tensor_clip_scale is non-differentiable";
    return nullptr;
}

} // namespace jittor
