// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/composite/array_op.h"
#include "ops/op_register.h"
#include "ops/composite/clone_op.h"

namespace jittor {

static auto make_clone = op_constructor<VarPtr, Var*>("clone");
static auto make_detached_clone = op_constructor<VarPtr, Var*, bool>("clone");

CloneOp::CloneOp(Var* x) : CloneOp(x, false) {}

CloneOp::CloneOp(Var* x, bool detached) : x(x) {
    // An alias has no device work. Publish it as soon as its source is ready:
    // leaf-gradient detaches are created after the whole backward graph, so
    // creation-order scheduling otherwise delays their consumers (including
    // communication buckets) until every unrelated gradient has run.
    if (construction_node_order() == 0) flags.set(NodeFlags::_node_order_low, 1);
    if (detached) set_stop_grad();
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, x->dtype());
    if (x->name.ptr)
        y->name = x->name;
}

// An unpack hook supplies the storage, but higher derivatives belong to
// the original saved tensor. A view keeps the value exact even for infinities.
CloneOp::CloneOp(Var* x, Var* history) : CloneOp(x, false) {
    separate_history = true;
    USER_CHECK(x->shape == history->shape && x->dtype() == history->dtype())
        << "unpacked tensor must match the saved shape and dtype";
}

VarPtr CloneOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (separate_history && v_index != 1) return nullptr;
    if (guard_output_version) check_backward_storage_read(out);
    return make_clone(dout);
}

void CloneOp::infer_shape() {
    y->set_shape(x->shape);
    input_layout_unresolved = x->has_unresolved_storage_layout();
    if (!input_layout_unresolved)
        y->storage_strides = x->storage_strides;
    auto old_token = y->peek_storage_version();
    y->share_with(x);
    if (preserve_storage_version && old_token) {
        y->set_storage_version(move(old_token));
        return;
    }
    if (!y->_outputs.empty() && y->peek_storage_version() != old_token)
        propagate_deferred_view_saved_versions(this, x, y, old_token);
}

VarPtr detach(Var* x) {
    // A stopped producer does not observe or reconnect its input's history.
    // Mark it before Op::init, while ordinary clone keeps its recorded path.
    auto y = make_detached_clone(x, true);
    if (!x->autograd_alias) {
        x->autograd_alias = std::make_shared<AutogradAliasState>();
        x->autograd_alias->own_requires_grad = !x->is_stop_grad()
            && !x->flag(VarFlags::_requires_grad_disabled);
    }
    // Detach shares physical storage and write versions, but neither the
    // source's public trainability nor its gradient edge.
    y->autograd_alias = std::make_shared<AutogradAliasState>();
    y->autograd_alias->version = x->autograd_alias->version;
    y->autograd_alias->own_requires_grad = !y->is_stop_grad()
        && !y->flag(VarFlags::_requires_grad_disabled);
    return y;
}

VarPtr clone(Var* x) {
    return make_clone(x);
}

} // jittor
