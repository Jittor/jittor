// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/optim/fast_multi_tensor_l2_norm_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int mt_l2_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastMultiTensorL2NormOp::FastMultiTensorL2NormOp(
    vector<Var*>&& tensors, bool out_is_f64, bool take_sqrt, float64 order
) : tensors(tensors), out(nullptr), out_is_f64(out_is_f64), take_sqrt(take_sqrt), order(order) {
    USER_CHECK(order == 1 || order == 2 || order == std::numeric_limits<double>::infinity())
        << "unsupported multi-tensor norm order" << order;
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda)
        << "fast_multi_tensor_l2_norm requires CUDA";
    USER_CHECK(!this->tensors.empty())
        << "fast_multi_tensor_l2_norm requires at least one tensor";
    for (auto* v : this->tensors) {
        USER_CHECK(mt_l2_dtype_id(v->dtype()) >= 0)
            << "fast_multi_tensor_l2_norm supports float32/float16/bfloat16/float64, got " << v->dtype();
        USER_CHECK(v->is_contiguous())
            << "fast_multi_tensor_l2_norm requires contiguous tensors";
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, out_is_f64 ? ns_float64 : ns_float32);
    out->set_stop_grad();
}

void FastMultiTensorL2NormOp::infer_shape() {
    out->set_shape(NanoVector());
    out->set_flag(VarFlags::_is_scalar);
}

void FastMultiTensorL2NormOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int count = static_cast<int>(tensors.size());
    vector<const void*> ptrs(count);
    vector<int64_t> numels(count);
    vector<uint8_t> dtypes(count);
    int active = 0;
    for (int i = 0; i < count; ++i) {
        Var* v = tensors[i];
        ptrs[i] = v->mem_ptr;
        numels[i] = v->num;
        dtypes[i] = static_cast<uint8_t>(mt_l2_dtype_id(v->dtype()));
        if (v->num > 0) ++active;
    }
    int chunks = std::max(1, (active + 63) / 64);
    size_t elem_sz = out_is_f64 ? sizeof(double) : sizeof(float);
    auto scratch = runtime_executor().alloc_temp(static_cast<size_t>(chunks) * 512 * elem_sz);
    cuda_fast_multi_tensor_norm(
        ptrs.data(), numels.data(), dtypes.data(), count,
        out->mem_ptr, scratch.ptr, out_is_f64 ? 1 : 0, take_sqrt ? 1 : 0, order);
#else
    USER_ERROR << "fast_multi_tensor_l2_norm requires CUDA";
#endif
}

VarPtr FastMultiTensorL2NormOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_multi_tensor_l2_norm is non-differentiable";
    return nullptr;
}

} // namespace jittor
