// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_embedding_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/composite/index_bounds.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_emb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastEmbeddingOp::FastEmbeddingOp(
    Var* weight, Var* indices, int64 padding_idx,
    bool has_max_norm, float max_norm, float norm_type
) : weight(weight), indices(indices), out(nullptr),
    padding_idx(padding_idx), has_max_norm(has_max_norm),
    max_norm(max_norm), norm_type(norm_type) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_embedding requires CUDA";
    USER_CHECK(!has_max_norm)
        << "fast_embedding does not support untracked in-place max_norm renorm; use jittor.nn.embedding";
    USER_CHECK(weight->shape.size() == 2) << "fast_embedding requires 2D weight";
    USER_CHECK(indices->dtype() == ns_int32 || indices->dtype() == ns_int64)
        << "fast_embedding requires int32/int64 indices";
    if (!weight->is_contiguous() || !indices->is_contiguous()) {
        VarPtr wc = weight->is_contiguous() ? VarPtr(weight) : contiguous_storage(weight);
        VarPtr ic = indices->is_contiguous() ? VarPtr(indices) : contiguous_storage(indices);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int64, bool, float, float>("fast_embedding");
        forward(ctor(wc.ptr, ic.ptr, padding_idx, has_max_norm, max_norm, norm_type));
        return;
    }
    int dt = fast_emb_dtype_id(weight->dtype());
    USER_CHECK(dt >= 0) << "fast_embedding requires float32/float16/bfloat16 weight";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, weight->dtype());
    bool grad_off = runtime_flag_no_grad() || weight->is_stop_grad() || weight->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        indices->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastEmbeddingOp::infer_shape() {
    if (indices->num > 0) {
        USER_INDEX_CHECK(weight->shape[0] > 0)
            << "index is out of bounds for dimension 0 with size 0";
    }
    NanoVector oshape = indices->shape;
    oshape.push_back(weight->shape[1]);
    out->set_shape(oshape);
}

void FastEmbeddingOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t V = weight->shape[0];
    int64_t D = weight->shape[1];
    int64_t n_idx = indices->num;
    int idx_is_i64 = (indices->dtype() == ns_int64) ? 1 : 0;
    IndexFault* fault = device_index_fault();
    if (has_max_norm) {
        auto tmp = runtime_executor().alloc_temp(static_cast<size_t>(V));
        cuda_fast_embedding(
            weight->mem_ptr, indices->mem_ptr, out->mem_ptr, static_cast<uint8_t*>(tmp.ptr),
            V, D, n_idx, idx_is_i64, 1, max_norm, norm_type, fast_emb_dtype_id(weight->dtype()), fault);
    } else {
        cuda_fast_embedding(
            weight->mem_ptr, indices->mem_ptr, out->mem_ptr, nullptr,
            V, D, n_idx, idx_is_i64, 0, 0.0f, norm_type, fast_emb_dtype_id(weight->dtype()), fault);
    }
#else
    USER_ERROR << "fast_embedding requires CUDA";
#endif
}

VarPtr FastEmbeddingOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_scatter_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");

    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != weight->dtype()) {
        df_h = make_unary(dout, weight->dtype());
        df = df_h.ptr;
    }
    int64 V = weight->shape[0];
    int64 D = weight->shape[1];
    int64 n_idx = indices->num;
    VarPtr idx1d = make_reshape(indices, NanoVector(n_idx));
    VarPtr dy2d = make_reshape(df, NanoVector(n_idx, D));
    if (padding_idx >= 0 && padding_idx < V) {
        VarPtr idx64 = (idx1d->dtype() == ns_int64) ? idx1d : make_unary(idx1d.ptr, ns_int64);
        int64 zero_v = 0;
        int64 v_val = V;
        int64 pv = padding_idx;
        VarPtr zero_b = make_broadcast(make_array(&zero_v, NanoVector(1), ns_int64).ptr, NanoVector(n_idx), NanoVector());
        VarPtr v_b = make_broadcast(make_array(&v_val, NanoVector(1), ns_int64).ptr, NanoVector(n_idx), NanoVector());
        VarPtr is_neg = make_binary(idx64.ptr, zero_b.ptr, ns_less);
        VarPtr idx_norm = make_ternary(is_neg.ptr, make_binary(idx64.ptr, v_b.ptr, ns_add).ptr, idx64.ptr);
        VarPtr pad_b = make_broadcast(make_array(&pv, NanoVector(1), ns_int64).ptr, NanoVector(n_idx), NanoVector());
        VarPtr keep = make_binary(idx_norm.ptr, pad_b.ptr, ns_not_equal);
        VarPtr keep2d = make_broadcast(make_reshape(keep.ptr, NanoVector(n_idx, 1)).ptr, NanoVector(n_idx, D), NanoVector());
        VarPtr z = make_number(0.0f, dy2d.ptr);
        dy2d = make_ternary(keep2d.ptr, dy2d.ptr, z.ptr);
    }
    return make_scatter_zero(idx1d.ptr, dy2d.ptr, weight->shape, 0, 1.0, 2);
}

} // namespace jittor
