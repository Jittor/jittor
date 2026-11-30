// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#include "core/var.h"
#include "nccl_all_reduce_deferred_op.h"
#include "nccl_wrapper.h"
#include "mem/allocator.h"
#include "ops/op_register.h"

namespace jittor {
#ifndef JIT
static bool deferred_can_share_private(Var* x) {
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

NcclAllReduceDeferredOp::NcclAllReduceDeferredOp(Var* x, int group_id, bool mean, bool inplace, bool check_private)
    : group_id(group_id), mean(mean), inplace(inplace), check_private(check_private) {
    USER_CHECK(!mean || x->dtype() == ns_float32 || x->dtype() == ns_bfloat16 || x->dtype() == ns_float16)
        << "deferred native mean requires float32, bfloat16, or float16";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_must_stay_pending);
    if (inplace) set_flag(OpFlags::_manual_set_vnbb);
    create_output(nullptr, x->dtype());
}

void NcclAllReduceDeferredOp::infer_shape() {
    auto* x = input(0);
    auto* y = output(0);
    y->set_shape(x->shape);
    if (inplace && x->is_contiguous() && (!check_private || deferred_can_share_private(x)))
        y->share_with(x);
}

void NcclAllReduceDeferredOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << input(0)->dtype() << "«MEAN:" << (int)mean;
}

VarPtr NcclAllReduceDeferredOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (v_index != 0 || out != output(0)) return nullptr;
    static auto reduce = op_constructor<vector<VarPtr>, vector<Var*>&&, int, bool>("nccl_all_reduce_many");
    vector<Var*> inputs{dout};
    auto values = reduce(move(inputs), group_id, mean);
    return move(values[0]);
}
#else
#ifdef JIT_cuda
void NcclAllReduceDeferredOp::jit_run() {
    // Always use the current Op edges: IR replay can replace the inputs.
    nccl_deferred_all_reduce(input(0), output(0), group_id, mean, completion.get());
}
#endif
#endif
} // namespace jittor
