// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include "core/var.h"
#include "ops/composite/code_linear_epilogue.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
bool state_capture_active();

bool code_try_fuse_linear_epilogue(CodeOp* consumer_op, bool planning_held) {
    if (!code_has_active_linear_epilogue_consumer(consumer_op)) return false;
    const auto cons = consumer_op->linear_epilogue->consumer;
    if (!cons.fused_cuda_source || cons.capture || cons.rows < 16) return false;
    if (!runtime_flag_no_grad() || amp_reg || keep_graph != 0
            || graph_capture_active() || state_capture_active()
            || backend_deterministic_algorithms_enabled()
            || accelerator_backend_id() != BackendId::Cuda
            || consumer_op->requested_backend() != BackendId::Cuda
            || consumer_op->rematerialization_owner != 0)
        return false;
    if (consumer_op->Op::_inputs.size() != 1 || consumer_op->Op::_outputs.size() != 1
            || consumer_op->_inputs.size() != 1 || consumer_op->_outputs.size() != 1)
        return false;
    if (consumer_op->Op::_inputs[0].is_control() || consumer_op->Op::_outputs[0].index < 0)
        return false;
    Var* y = consumer_op->_inputs[0];
    Var* out = consumer_op->_outputs[0];
    if (!y || !out || consumer_op->Op::_inputs[0].node != y
            || consumer_op->Op::_outputs[0].node != out)
        return false;
    // Execution-planning exclusivity: do not retire `y` if any Python holder,
    // second graph consumer, storage alias, capture owner, or mutation observes it.
    if (y->is_finished() || y->holder || y->allocator || y->mem_ptr
            || y->is_sharing() || y->share_next || y->share_src
            || y->autograd_alias
            || y->flag(VarFlags::_kept)
            || y->flags.get(NodeFlags::_fetch)
            || y->flag(VarFlags::_needed_by_backward)
            || y->flag(VarFlags::_capture_dynamic_input)
            || y->flag(VarFlags::_execution_failed)
            || y->flag(VarFlags::_is_swapped)
            || y->flag(VarFlags::_host_resident)
            || y->capture_owners != 0 || y->grad_hook
            || !y->is_stop_grad() || !y->is_contiguous()
            || y->storage_offset_bytes != 0
            || y->has_dynamic_shape() || y->has_unresolved_storage_layout()
            || y->_outputs.size() != 1
            || y->_outputs.front().node != consumer_op
            || y->_outputs.front().index < 0
            || !y->input())
        return false;
    if (auto y_sv = y->peek_storage_version()) {
        if (y_sv->value.load(std::memory_order_relaxed) != 0
                || y_sv->externally_visible.load(std::memory_order_relaxed))
            return false;
    }
    auto* prod = dynamic_cast<CodeOp*>(y->input());
    const auto* offer_ptr = (prod && prod != consumer_op
            && prod->fusion_role() == FusionRole::kEpilogueFusible
            && prod->rematerialization_owner == 0
            && prod->requested_backend() == BackendId::Cuda)
        ? peek_code_linear_epilogue_offer(prod) : nullptr;
    if (!offer_ptr)
        return false;
    const int internal = (planning_held ? 1 : 0)
        + (!prod->is_stop_grad() && prod->liveness.forward.active());
    if (y->liveness.forward.count() != internal) return false;
    if (prod->Op::_inputs.size() != 3 || prod->Op::_outputs.size() != 1
            || prod->_inputs.size() != 3 || prod->_outputs.size() != 1)
        return false;
    if (prod->_outputs[0] != y || prod->Op::_outputs[0].node != y
            || prod->Op::_outputs[0].index < 0)
        return false;
    for (size_t i = 0; i < 3; ++i) {
        if (prod->Op::_inputs[i].is_control()
                || prod->Op::_inputs[i].node != prod->_inputs[i])
            return false;
    }
    const auto& offer = *offer_ptr;
    if (offer.rows != cons.rows || offer.cin != cons.cin
            || offer.cout != cons.cout || offer.dtype != cons.dtype
            || offer.capture != cons.capture)
        return false;
    Var* a = prod->_inputs[0];
    Var* w = prod->_inputs[1];
    Var* b = prod->_inputs[2];
    if (!planning_held && (!a || !w || !b
            || !a->is_finished() || !w->is_finished() || !b->is_finished()))
        return false;
    auto dense_cuda = [&](Var* v) {
        return v && !v->flags.get(NodeFlags::_queued_for_free)
            && v->dtype() == out->dtype()
            && v->device_id == out->device_id
            && v->placement == out->placement
            && (!v->placement.explicit_backend
                || v->placement.device.backend == BackendId::Cuda)
            && v->is_contiguous()
            && v->storage_offset_bytes == 0
            && !v->has_dynamic_shape()
            && !v->has_unresolved_storage_layout();
    };
    if (!dense_cuda(a) || !dense_cuda(w) || !dense_cuda(b)
            || out->dtype() != offer.dtype
            || !out->is_stop_grad() || !out->is_contiguous()
            || out->storage_offset_bytes != 0
            || out->has_dynamic_shape() || out->has_unresolved_storage_layout())
        return false;
    if (a->shape.size() < 2 || w->shape.size() != 2 || b->shape.size() != 1
            || out->shape.size() != a->shape.size()
            || w->shape[0] != offer.cout || w->shape[1] != offer.cin
            || a->shape[a->shape.size() - 1] != offer.cin
            || b->shape[0] != offer.cout
            || out->shape[out->shape.size() - 1] != offer.cout
            || a->num != offer.rows * offer.cin
            || out->num != offer.rows * offer.cout)
        return false;
    for (int i = 0; i + 1 < a->shape.size(); ++i) {
        if (out->shape[i] != a->shape[i]) return false;
    }
    auto version_unchanged = [](Var* v, const StorageVersionPtr& tok, uint64 ver) {
        auto cur = v->peek_storage_version();
        if (!tok) {
            return !cur || (!cur->externally_visible.load(std::memory_order_relaxed)
                            && cur->value.load(std::memory_order_relaxed) == 0);
        }
        return cur == tok
            && !cur->externally_visible.load(std::memory_order_relaxed)
            && cur->value.load(std::memory_order_relaxed) == ver;
    };
    if (!version_unchanged(a, offer.x_ver_token, offer.x_ver)
            || !version_unchanged(w, offer.w_ver_token, offer.w_ver)
            || !version_unchanged(b, offer.b_ver_token, offer.b_ver))
        return false;
    // Rewrite atomically into the single fused cuBLASLt linear+bias+activation kernel.
    consumer_op->linear_epilogue->consumer.active = false;
    consumer_op->float32_precision = prod->float32_precision;
    consumer_op->backend = prod->backend;
    consumer_op->native_cuda_code = {};
    consumer_op->prepared_cuda_source = cons.fused_cuda_source;
    consumer_op->cached_jit_entry = nullptr;
    consumer_op->nvrtc_code_kernel = nullptr;
    consumer_op->cached_entry_backend = -1;
    consumer_op->cached_entry_use_int64 = -1;
    consumer_op->cached_entry_math_tag = -1;
    consumer_op->entry_cache_slot.reset();
    consumer_op->_inputs = {a, w, b};
    consumer_op->set_inputs({a, w, b});
    prod->linear_epilogue->offer.active = false;
    prod->release_inputs();
    prod->_inputs.clear();
    return true;
}

} // namespace jittor
