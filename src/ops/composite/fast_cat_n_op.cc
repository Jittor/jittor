// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_cat_n_op.h"
#include "core/var.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_FLAG(bool, no_grad);

FastCatNOp::FastCatNOp(vector<Var*>&& tensors, int dim)
    : tensors(tensors), out(nullptr), dim(dim) {
    bool grad_free = no_grad;
    if (!grad_free) {
        grad_free = true;
        for (auto* v : this->tensors) {
            if (!v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled)) {
                grad_free = false;
                break;
            }
        }
    }
    USER_CHECK(grad_free) << "fast_cat_n requires no_grad or non-differentiable inputs";
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cat_n requires CUDA";
    USER_CHECK(this->tensors.size() >= 2 && this->tensors.size() <= 8)
        << "fast_cat_n supports 2..8 inputs, got " << this->tensors.size();
    auto dtype = this->tensors[0]->dtype();
    for (auto* v : this->tensors) {
        USER_CHECK(v->dtype() == dtype) << "fast_cat_n requires matching dtypes";
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, dtype);
    out->set_stop_grad();
}

VarPtr FastCatNOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_cat_n is inference-only and has no backward";
    return nullptr;
}

void FastCatNOp::infer_shape() {
    const auto& first = tensors[0]->shape;
    int nd = (int)first.size();
    USER_CHECK(nd > 0) << "fast_cat_n requires non-zero rank";
    int d = dim < 0 ? dim + nd : dim;
    USER_CHECK(d >= 0 && d < nd) << "fast_cat_n dim out of range: " << dim;
    dim = d;
    int64 extent = 0;
    for (auto* v : tensors) {
        USER_CHECK((int)v->shape.size() == nd) << "fast_cat_n rank mismatch";
        for (int i = 0; i < nd; ++i) {
            USER_CHECK(i == d || v->shape[i] == first[i])
                << "fast_cat_n shape mismatch at axis " << i;
        }
        extent += v->shape[d];
    }
    NanoVector shape;
    for (int i = 0; i < nd; ++i)
        shape.push_back_check_overflow(i == d ? extent : first[i]);
    out->set_shape(shape);
}

void FastCatNOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int nd = (int)out->shape.size();
    int64_t outer = 1, inner = out->dtype().dsize();
    for (int i = 0; i < dim; ++i) outer *= out->shape[i];
    for (int i = dim + 1; i < nd; ++i) inner *= out->shape[i];
    const void* ptrs[8];
    int64_t dim_bytes[8];
    int n = (int)tensors.size();
    for (int i = 0; i < n; ++i) {
        ptrs[i] = tensors[i]->mem_ptr;
        dim_bytes[i] = tensors[i]->shape[dim] * inner;
    }
    cuda_fast_cat_n_contig(ptrs, dim_bytes, n, out->mem_ptr, outer);
#else
    USER_ERROR << "fast_cat_n requires CUDA";
#endif
}

} // namespace jittor
