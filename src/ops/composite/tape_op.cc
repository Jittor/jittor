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
#include "ops/composite/tape_op.h"
#include "runtime/backend.h"
#include "mem/allocator.h"

namespace jittor {


TapeOp::TapeOp(Var* x) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    set_flag(OpFlags::_must_stay_pending);
    create_output(nullptr, x->dtype());
}

VarPtr TapeOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return dout;
}

// A tape is its input: the output shares the input's storage (infer_shape)
// and nothing runs. That share is made when the output is allocated, and a
// kept graph run again (`keep_graph`) can allocate the output after the input
// has already given its buffer back -- the output tape of a `jt.Function` has
// a second input, from `Tapes`, that schedules it late. The share then fails,
// the output gets a buffer of its own, and nothing ever writes it: two
// full-reduce sums added together replayed as 0. So when the two are not the
// same bytes, copy.
void TapeOp::run() {
    Var* x = inputs().front();
    Var* y = outputs().front();
    if (!y->size || y->mem_ptr == x->mem_ptr) return;
    ASSERT(x->mem_ptr && y->mem_ptr) << "tape run without storage" << x << y;
    size_t copy_bytes = y->size;
    if (!x->is_contiguous() || !y->is_contiguous()) {
        ASSERT(x->storage_strides == y->storage_strides
                && x->storage_span_bytes() == y->storage_span_bytes())
            << "a tape that could not alias its input must match its strided "
               "storage span" << x << y;
        copy_bytes = y->storage_span_bytes();
    }
    auto device_of = [](Var* v) {
        Device d{};
        if (v->allocator && v->allocator->is_cuda())
            d = Device{accelerator_backend_id(), v->device_id < 0 ? 0 : v->device_id};
        return d;
    };
    backend_copy(y->mem_ptr, device_of(y), x->mem_ptr, device_of(x), copy_bytes, true);
}

void TapeOp::infer_shape() {
    auto x = inputs().front();
    auto y = outputs().front();
    y->set_shape(x->shape);
    input_layout_unresolved = x->has_unresolved_storage_layout();
    if (!input_layout_unresolved)
        y->storage_strides = x->storage_strides;
    auto old_token = y->peek_storage_version();
    y->share_with(x);
    if (!y->_outputs.empty() && y->peek_storage_version() != old_token)
        propagate_deferred_view_saved_versions(this, x, y, old_token);
}

void Tapes::grads(Var** douts, VarPtr* dins) {
    CHECK(callback.deleter);
    // A backward that raises keeps its callback. It used to be released here
    // "to prevent a leak", but `~GradCallback` releases it with this op
    // anyway, and releasing it early broke the graph that was still alive: a
    // second `jt.grad` over the same loss failed an internal
    // `callback.deleter` check instead of raising the user's error again.
    callback.func(_outputs.size(), douts, _inputs.size(), dins);
}

Tapes::Tapes(
    const vector<VarHolder*>& taped_inputs,
    const vector<VarHolder*>& taped_outputs,
    GradCallback&& grad_callback
) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_grads);
    set_flag(OpFlags::_manual_set_vnbb);
    set_flag(OpFlags::_no_input_storage);
    // This node groups a custom backward; its forward already performed any
    // explicit device transfers. Grouping must not reject mixed-device inputs.
    set_flag(OpFlags::_manual_device);
    callback = move(grad_callback);

    vector<Var*> tin(taped_inputs.size());
    for (int i=0; i<taped_inputs.size(); i++) {
        tin[i] = taped_inputs[i]->var->input()->inputs().front();
    }
    

    /*
                    stop grad        stop grad
        i --> tape --> t_i ---> .... ---> o --> tape --> t_o
        |                                         ^
        +---> tapes ------------------------------+
    */
    // Validate output tapes before creating any graph edges.
    for (int i=0; i<taped_outputs.size(); i++) {
        auto v = taped_outputs[i]->var;
        auto op = v->input();
        // Wiring a new input into a tape that already ran corrupts its
        // liveness bookkeeping; fail loudly instead.
        ASSERT(op && !op->is_finished())
            << "tape output" << i << "must still be pending when taped together";
    }
    // set tape output (defer attaching to external output TapeOps until init() succeeds)
    vector<VarPtr> tape_outs;
    tape_outs.reserve(taped_outputs.size());
    for (int i=0; i<taped_outputs.size(); i++) {
        VarPtr out(0, taped_outputs[i]->var->dtype());
        out->add_inputs({this});
        tape_outs.push_back(move(out));
    }
    // set tapes input 
    add_inputs(tin);
    // Grouped custom backward uses the same construction-time eligibility
    // as ordinary Ops. In particular a publicly trainable, unrecorded view
    // must not acquire an input edge just because another taped input has one.
    try {
        init();
    } catch (...) {
        // Detach this partially constructed node cleanly without triggering
        // Node::free(this) (C++ exception unwind owns deleting `this`).
        flags.set(NodeFlags::_queued_for_free, 1);
        release_inputs();
        for (auto& out : tape_outs)
            out->release_inputs();
        throw;
    }
    // Mark the 0-element autograd bridge outputs and Tapes itself as meta only
    // when every forward output is meta. Whenever any forward output is real,
    // exec_runner executes Tapes and allocates every bridge output, so all
    // bridge outputs must remain non-meta (real 0-byte handles).
    bool any_real_output = false;
    bool any_meta_output = false;
    for (int i=0; i<taped_outputs.size(); i++) {
        if (taped_outputs[i]->var->is_meta) any_meta_output = true;
        else any_real_output = true;
    }
    const bool tapes_meta = (!any_real_output && any_meta_output);
    for (int i=0; i<taped_outputs.size(); i++)
        tape_outs[i]->is_meta = tapes_meta;
    cached_meta_state = tapes_meta ? 1 : 0;
    // Wire output bridge edges and clear _must_stay_pending only after Tapes is
    // fully initialized so an exception above leaves external TapeOps untouched.
    for (int i=0; i<taped_outputs.size(); i++) {
        if (auto* op = taped_outputs[i]->var->input()) {
            op->add_inputs(vector<Node*>{tape_outs[i].ptr});
            op->set_flag(OpFlags::_must_stay_pending, 0);
        }
    }
    // stop grad for input and output
    for (int i=0; i<taped_inputs.size(); i++) {
        taped_inputs[i]->var->set_stop_grad();
    }
    for (int i=0; i<taped_outputs.size(); i++) {
        taped_outputs[i]->var->input()->inputs().front()->set_stop_grad();
    }
}

Tapes::Tapes(
    vector<Var*>&& raw_inputs,
    VarHolder* taped_output,
    GradCallback&& grad_callback
) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_grads);
    set_flag(OpFlags::_manual_set_vnbb);
    set_flag(OpFlags::_no_input_storage);
    set_flag(OpFlags::_manual_device);
    callback = move(grad_callback);

    // Alias history and device/meta checks run inside rollback-protected init().
    auto v = taped_output->var;
    auto op = v->input();
    ASSERT(op && !op->is_finished())
        << "tape output must still be pending when taped together";
    VarPtr out(0, taped_output->var->dtype());
    out->add_inputs({this});

    add_inputs(raw_inputs);
    try {
        init();
    } catch (...) {
        flags.set(NodeFlags::_queued_for_free, 1);
        release_inputs();
        out->release_inputs();
        throw;
    }
    const bool out_meta = taped_output->var->is_meta;
    out->is_meta = out_meta;
    cached_meta_state = out_meta ? 1 : 0;
    op->add_inputs(vector<Node*>{out.ptr});
    op->set_flag(OpFlags::_must_stay_pending, 0);
    taped_output->var->input()->inputs().front()->set_stop_grad();
}

void tape_together(
    const vector<VarHolder*>& taped_inputs,
    const vector<VarHolder*>& taped_outputs,
    GradCallback&& grad_callback
) {
    new Tapes(taped_inputs, taped_outputs, move(grad_callback));
}

} // jittor
