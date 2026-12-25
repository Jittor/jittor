// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#include "core/var.h"
#include "nccl_all_reduce_many_op.h"
#include "nccl_wrapper.h"
#include "ops/op_register.h"

namespace jittor {

#ifndef JIT
static auto make_all_reduce = op_constructor<VarPtr, Var*, int, string>("nccl_all_reduce");
static auto make_many = op_constructor<vector<VarPtr>, vector<Var*>&&, int, bool>("nccl_all_reduce_many");

static bool many_can_share_private(Var* x) {
    if (!x || x->is_finished() || !x->is_contiguous()) return false;
    if (x->storage_offset_bytes != 0 || x->share_next) return false;
    if (x->outputs().size() != 1) return false;
    Var* cur = x;
    while (cur) {
        if (cur->is_finished() || !cur->is_contiguous()
                || cur->storage_offset_bytes != 0 || cur->share_next)
            return false;
        Op* prod = cur->input();
        if (!prod || prod->is_op(op_ids::array())) return false;
        if (prod->is_storage_view() || cur->is_sharing()) {
            if (prod->inputs().size() != 1) return false;
            Var* src = prod->inputs().front();
            if (!src || src->size != cur->size || src->outputs().size() != 1)
                return false;
            cur = src;
            continue;
        }
        return true;
    }
    return false;
}

NcclAllReduceManyOp::NcclAllReduceManyOp(vector<Var*>&& inputs, int group_id, bool mean)
    : NcclAllReduceManyOp(move(inputs), group_id, mean, false, false) {}

NcclAllReduceManyOp::NcclAllReduceManyOp(vector<Var*>&& inputs, int group_id,
        bool mean, bool defer_join)
    : NcclAllReduceManyOp(move(inputs), group_id, mean, defer_join, false) {}

NcclAllReduceManyOp::NcclAllReduceManyOp(vector<Var*>&& inputs, int group_id,
        bool mean, bool defer_join, bool inplace)
    : tensor_count(inputs.size()), group_id(group_id), mean(mean),
      defer_join(defer_join), inplace(inplace) {
    USER_CHECK(tensor_count) << "nccl_all_reduce_many requires at least one tensor";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    if (defer_join) set_flag(OpFlags::_must_stay_pending);
    if (inplace) set_flag(OpFlags::_manual_set_vnbb);
    // The maker registers variadic edges after construction, so leave the
    // argument intact. Read Op edges during execution: cached Var* vectors
    // would also miss the input replacements performed by IR replay.
    for (auto* x : inputs) {
        USER_CHECK(!mean || x->dtype() == ns_float32 || x->dtype() == ns_bfloat16 || x->dtype() == ns_float16)
            << "grouped native mean requires float32, bfloat16, or float16";
        create_output(nullptr, x->dtype());
    }
}

void NcclAllReduceManyOp::infer_shape() {
    for (int i=0; i<tensor_count; ++i) {
        auto* x = input(i);
        auto* y = output(i);
        y->set_shape(x->shape);
        if (inplace && many_can_share_private(x))
            y->share_with(x);
    }
}

void NcclAllReduceManyOp::jit_prepare(JK& jk) {
    jk << "«N:" << tensor_count << "«MEAN:" << (int)mean;
}

VarPtr NcclAllReduceManyOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index < 0 || v_index >= tensor_count || out != output(v_index)) return nullptr;
    if (mean) {
        vector<Var*> inputs{dout};
        auto values = make_many(move(inputs), group_id, true);
        return move(values[0]);
    }
    return make_all_reduce(dout, group_id, "sum");
}

#else
#ifdef JIT_cuda
void NcclAllReduceManyOp::jit_run() {
    // Validate before opening a group; an unsupported dtype must not leave a
    // half-open group for the next unrelated collective.
    for (int i=0; i<tensor_count; ++i) nccl_dtype(input(i)->dtype());
    auto comm = nccl_process_group_comm(group_id);
    if (defer_join) nccl_bucket_begin_deferred(completion.get());
    else nccl_bucket_begin(false);
    bool wait_for_compute = true;
    try {
        for (int i=0; i<tensor_count; ++i) {
            Var* x = input(i);
            Var* y = output(i);
            if (!x->num) continue;
            // The executor has submitted every input before entering this op.
            // A single event orders all of those producers before the group.
            auto stream = nccl_stream_begin(wait_for_compute);
            wait_for_compute = false;
            checkNcclErrors(ncclAllReduce(
                x->mem_ptr, y->mem_ptr, x->num,
                nccl_dtype(x->dtype()), mean ? ncclAvg : ncclSum,
                comm, stream));
            const bool same_storage = (x->mem_ptr == y->mem_ptr
                && x->allocation == y->allocation && x->allocator == y->allocator);
            nccl_stream_end(x, same_storage ? nullptr : y);
        }
    } catch (...) {
        nccl_bucket_end();
        if (defer_join) nccl_comm_wait();
        throw;
    }
    nccl_bucket_end();
}
#endif
#endif

} // namespace jittor
