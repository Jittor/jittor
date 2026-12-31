// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include "ops/composite/tape_op.h"
#include "core/common.h"
#include "core/var.h"

namespace jittor {

struct AutogradPolicyState {
    bool stop_outputs_when_inputs_stopped = false;
    bool preserve_requires_grad_on_assignment = false;
};

EXTERN_LIB AutogradPolicyState autograd_policy;

struct AutogradPolicyOverride {
    AutogradPolicyState backup;

    explicit AutogradPolicyOverride(AutogradPolicyState replacement)
        : backup(autograd_policy) {
        autograd_policy = replacement;
    }

    ~AutogradPolicyOverride() {
        autograd_policy = backup;
    }
};

// @pyjt(_set_autograd_policy)
void set_autograd_policy(
    bool stop_outputs_when_inputs_stopped,
    bool preserve_requires_grad_on_assignment
);

// @pyjt(_get_autograd_policy)
int get_autograd_policy();

// Private, scoped metadata used to admit complete Torch training steps for
// replay. No graph objects or tensor allocations are retained by a probe.
EXTERN_LIB std::atomic<int> step_backward_probe_active_count;
void note_step_backward_probe_no_grad_changed(bool enabled);
void note_step_backward_probe_grad_enabled_work();
void apply_tensor_hook(Var* var, VarPtr& gradient);
// @pyjt(_begin_step_backward_probe)
uint64 begin_step_backward_probe();
// @pyjt(_step_backward_probe_is_internal_no_grad)
bool step_backward_probe_is_internal_no_grad(uint64 token);
// @pyjt(_end_step_backward_probe)
vector<int64> end_step_backward_probe(uint64 token);

// Existing Python-owned holders of a retained graph's leaves for replay guards.
// @pyjt(_step_leaf_holders)
PyObject* step_leaf_holders(const vector<VarHolder*>& roots);

// Hold the exact Var that a public gradient holder currently names while a
// captured step may rebind that holder. This creates no producer or copy.
// @pyjt(_snapshot_step_gradient)
VarHolder* snapshot_step_gradient(VarHolder* gradient);
// @pyjt(_ready_step_gradient)
VarHolder* ready_step_gradient(VarHolder* source);

/** The recorded differentiable producer of `v`, or null for a backward leaf.
 *
 * This is the graph question `is_leaf` and `grad_fn` are asking, answered from
 * the graph rather than guessed: `v` is a **backward leaf** exactly when this
 * returns null. The two spellings are one query so they cannot disagree, which
 * is also torch's invariant (`t.is_leaf == (t.grad_fn is None)`).
 *
 * The answer is the conjunction of the two things a gradient needs:
 *
 *  - `v` takes part in autograd at all -- `requires_grad`, spelled here the way
 *    `VarHolder::get_requires_grad` spells it (not `_stop_grad`, not
 *    `_requires_grad_disabled`);
 *  - and at least one recorded edge into `v`'s producer carries a gradient. An edge
 *    cannot when it is a control dependency (`VarHolder::_add_dependency`
 *    marks those with index -1 and `make_grad` refuses them), when it is a
 *    requires-grad-disabled edge captured at construction, or when the input
 *    is permanently stopped. A later reversible input freeze does not erase
 *    an existing producer. A producer
 *    that is `stop_grad` -- what `detach()` marks, on the *op* -- carries
 *    nothing at all.
 *
 * Producer identity and current target eligibility are distinct: `grad()` may
 * skip a currently frozen input while `v` still has its recorded grad_fn.
 *
 * Cost is O(the producer's arity): a handful of flag reads, no traversal, no
 * side table, no epoch. That matters because this runs behind an attribute
 * read. It also means there is nothing to cache and so nothing to invalidate:
 * the query reads the live graph, and the graph it reads is exactly the graph
 * backward liveness keeps alive for as long as `v` can be differentiated.
 */
Op* backward_grad_fn(Var* v);

/** Whether `v` is a leaf of the backward graph. See backward_grad_fn. */
inline bool is_backward_leaf(Var* v) {
    if (backward_grad_fn(v)) return false;
    // The producer is gone but existed with a backward edge (see
    // VarFlags::_had_backward_producer); while the var still requires grad it
    // is an op output, not a leaf.
    return !(v->flag(VarFlags::_had_backward_producer) && !v->is_stop_grad()
             && !v->flag(VarFlags::_requires_grad_disabled));
}

bool current_grad_retain_graph();
// Torch builds derivatives with grad enabled even on first-order backward.
// Only the matching preparation may opt out of constructing higher VJPs.
struct GradPreparationScope {
    VarHolder* previous;
    explicit GradPreparationScope(VarHolder* loss, bool create_graph);
    GradPreparationScope(const GradPreparationScope&) = delete;
    GradPreparationScope& operator=(const GradPreparationScope&) = delete;
    ~GradPreparationScope();
};
EXTERN_LIB bool current_grad_create_graph();
// Whether the current reverse traversal reaches this input (including
// intermediate nodes between the loss and a requested leaf).
EXTERN_LIB bool grad_input_reachable(Var* input);
// Only unrestricted backward exposes a subsequently frozen edge to a node posthook.
EXTERN_LIB bool posthook_needs_forward_inputs(int64 op_id);
// A grouped VJP may already include a private input edge's derivative.
// Identity is scoped to this reverse traversal, even across nested hooks.
EXTERN_LIB void mark_precomputed_grad(Var* edge, Var* gradient);
EXTERN_LIB bool is_precomputed_grad(Var* edge, Var* gradient);
EXTERN_LIB std::atomic<int32> saved_tensors_hooks_active_count;
EXTERN_LIB std::atomic<int32> autograd_node_hooks_active_count;

bool maybe_pack_op_saved_tensors(Op* op);
void cleanup_op_autograd_hooks(int64 op_id) noexcept;

// @pyjt(_set_saved_tensors_hook_callbacks)
void set_saved_tensors_hook_callbacks(PyObject* pack_runner, PyObject* unpack_runner, PyObject* cleanup_runner);
// @pyjt(_set_saved_tensors_hooks_active)
void set_saved_tensors_hooks_active(int delta);
// @pyjt(_set_autograd_node_hook_callbacks)
void set_autograd_node_hook_callbacks(PyObject* prehook_runner, PyObject* posthook_runner, PyObject* has_hook_fn);
// @pyjt(_set_autograd_node_hooks_active)
void set_autograd_node_hooks_active(int delta);
// @pyjt(_grad_fn_info)
PyObject* grad_fn_info(VarHolder* vh);

EXTERN_LIB void erase_released_var_targets(int64 var_id);

vector<VarPtr> grad(
    Var* loss,
    vector<Var*> targets,
    bool retain_graph=true
);

vector<VarPtr> grad(
    Var* loss,
    vector<Var*> targets,
    bool retain_graph,
    bool materialize_grads
);

// Torch autograd.grad recovers Python hook objects by their native gradient ID.
vector<VarPtr> grad(
    Var* loss,
    vector<Var*> targets,
    bool retain_graph,
    bool materialize_grads,
    bool preserve_hook_results
);

// @pyjt(_any_active_grad_target)
bool any_active_grad_target(const vector<VarHolder*>& vars);

// @pyjt(_any_active_grad_target_ptrs)
bool any_active_grad_target_ptrs(const vector<int64>& ptrs);

// @pyjt(tape_together)
void tape_together(
    const vector<VarHolder*>& taped_inputs,
    const vector<VarHolder*>& taped_outputs,
    GradCallback&& grad_callback
);

} // jittor
