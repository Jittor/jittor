// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pybind/py_var_tracer.h"
#include "bindings/pyjt/py_converter.h"
#include "core/grad.h"
#include "core/executor.h"
#include "runtime/launch_diagnostics.h"
#include "core/var.h"
#include "core/op.h"
#include "core/graph.h"
#include "runtime/node_index.h"
#include "ops/op_register.h"
#include "ops/composite/getitem_op.h"
#include "ops/binary_op.h"
#include "ops/unary_op.h"
#include "ops/reduce_op.h"
#include "core/var_slices.h"
#include "core/var_holder.h"
#include "runtime/device.h"
#include "runtime/submission_pipeline.h"
#include <atomic>
#include <mutex>
#include <cstring>
#include <limits>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

#define PREVENT_LARGE_FUSED_OP 16

std::atomic<int> step_backward_probe_active_count{0};

namespace {
struct StepBackwardProbe {
    uint64 token;
    unordered_set<int64> variables;
    bool in_user_no_grad = false;
    bool entered_no_grad = false;
    bool saw_grad_enabled_work = false;
    explicit StepBackwardProbe(uint64 token, bool no_grad_now)
        : token(token), in_user_no_grad(no_grad_now), entered_no_grad(no_grad_now) {}
};
thread_local vector<StepBackwardProbe> step_backward_probes;
std::atomic<uint64> next_step_backward_probe{0};
}

void note_step_backward_probe_no_grad_changed(bool enabled) {
    for (auto& probe : step_backward_probes) {
        probe.in_user_no_grad = enabled;
        if (enabled) probe.entered_no_grad = true;
    }
}

void note_step_backward_probe_grad_enabled_work() {
    for (auto& probe : step_backward_probes) {
        if (!probe.in_user_no_grad)
            probe.saw_grad_enabled_work = true;
    }
}

uint64 begin_step_backward_probe() {
    uint64 token = next_step_backward_probe.fetch_add(1, std::memory_order_relaxed) + 1;
    step_backward_probes.emplace_back(token, runtime_flag_no_grad());
    step_backward_probe_active_count.fetch_add(1, std::memory_order_relaxed);
    return token;
}

bool step_backward_probe_is_internal_no_grad(uint64 token) {
    USER_CHECK(!step_backward_probes.empty() && step_backward_probes.back().token == token)
        << "step backward probes must be queried on their creating thread in LIFO order";
    const auto& probe = step_backward_probes.back();
    return probe.entered_no_grad && !probe.saw_grad_enabled_work;
}

vector<int64> end_step_backward_probe(uint64 token) {
    USER_CHECK(!step_backward_probes.empty() && step_backward_probes.back().token == token)
        << "step backward probes must end on their creating thread in LIFO order";
    auto variables = move(step_backward_probes.back().variables);
    step_backward_probes.pop_back();
    step_backward_probe_active_count.fetch_sub(1, std::memory_order_relaxed);
    vector<int64> result(variables.begin(), variables.end());
    std::sort(result.begin(), result.end());
    return result;
}

PyObject* step_leaf_holders(const vector<VarHolder*>& roots) {
    // Collect owning Python references BEFORE allocating the Python result list,
    // so GC triggered by `PyList_New()` cannot invoke finalizers that rebind a
    // root holder and invalidate raw `Var*` leaf pointers mid-walk. Returns
    // unordered leaf-holder membership (proportional to leaf ring sizes).
    struct OwnedPyRefs {
        vector<PyObject*> items;
        ~OwnedPyRefs() {
            for (PyObject* obj : items) Py_XDECREF(obj);
        }
    } owners;
    {
        vector<Var*> leaves;
        {
            TraversalEpoch epoch("step_leaf_holders");
            vector<Var*> stack;
            stack.reserve(roots.size());
            for (auto* holder : roots) {
                if (!epoch.marked(holder->var)) {
                    epoch.mark(holder->var);
                    stack.push_back(holder->var);
                }
            }
            while (!stack.empty()) {
                Var* var = stack.back();
                stack.pop_back();
                Op* op = var->input();
                if (var->is_finished() || !op) {
                    leaves.push_back(var);
                    continue;
                }
                for (Var* input : op->inputs()) {
                    if (!epoch.marked(input)) {
                        epoch.mark(input);
                        stack.push_back(input);
                    }
                }
            }
        }
        owners.items.reserve(leaves.size());
        for (Var* leaf : leaves) {
            VarHolder* head = leaf->holder;
            if (!head) continue;
            VarHolder* cur = head;
            do {
                if (cur->holder_link.linked() && cur->python_owner) {
                    owners.items.push_back(cur->python_owner);
                    Py_INCREF(cur->python_owner);
                }
                cur = cur->var_holder_next;
            } while (cur && cur != head);
        }
    }
    PyObjHolder holders(PyList_New(static_cast<Py_ssize_t>(owners.items.size())));
    if (!holders.obj) return nullptr;
    for (size_t i = 0; i < owners.items.size(); ++i) {
        PyList_SET_ITEM(holders.obj, static_cast<Py_ssize_t>(i), owners.items[i]);
        owners.items[i] = nullptr;
    }
    return holders.release();
}

VarHolder* snapshot_step_gradient(VarHolder* gradient) {
    USER_CHECK(gradient && gradient->var) << "cannot snapshot an absent step gradient";
    return new VarHolder(gradient->var);
}

VarHolder* ready_step_gradient(VarHolder* source) {
    return new VarHolder(ready_storage_alias(source));
}


std::atomic<int32> saved_tensors_hooks_active_count{0};
std::atomic<int32> autograd_node_hooks_active_count{0};

namespace {

struct ScopedPyObj {
    PyObject* obj = nullptr;
    ScopedPyObj() = default;
    explicit ScopedPyObj(PyObject* p) : obj(p) {}
    ScopedPyObj(const ScopedPyObj&) = delete;
    ScopedPyObj& operator=(const ScopedPyObj&) = delete;
    ScopedPyObj(ScopedPyObj&& other) noexcept : obj(other.obj) { other.obj = nullptr; }
    ScopedPyObj& operator=(ScopedPyObj&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(obj);
            obj = other.obj;
            other.obj = nullptr;
        }
        return *this;
    }
    ~ScopedPyObj() { Py_XDECREF(obj); }
    void reset(PyObject* p = nullptr) {
        PyObject* old = obj;
        obj = p;
        Py_XDECREF(old);
    }
    PyObject* release() {
        PyObject* p = obj;
        obj = nullptr;
        return p;
    }
};

PyObject* g_saved_pack_runner = nullptr;
PyObject* g_saved_unpack_runner = nullptr;
PyObject* g_saved_cleanup_runner = nullptr;
PyObject* g_node_prehook_runner = nullptr;
PyObject* g_node_posthook_runner = nullptr;
PyObject* g_node_has_hook_fn = nullptr;

inline void assign_py_callback(PyObject*& slot, PyObject* cb) {
    PyObject* next = (cb && cb != Py_None) ? cb : nullptr;
    Py_XINCREF(next);
    PyObject* prev = slot;
    slot = next;
    Py_XDECREF(prev);
}

inline bool var_needs_grad_edge(const Var* v) {
    return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
}

inline bool is_python_number_var(Var* v) {
    while (v) {
        if (v->flag(VarFlags::_python_number)) return true;
        Op* prod = v->input();
        if (!prod) return false;
        if ((prod->is_op(op_ids::broadcast_to())
                || (prod->is_op(op_ids::unary()) && static_cast<UnaryOp*>(prod)->ns == ns_cast))
                && !prod->_inputs.empty() && !prod->_inputs.front().is_control()) {
            v = prod->_inputs.front().node->var();
        } else {
            return false;
        }
    }
    return false;
}

inline void require_hook_contract(bool cond, const char* msg) {
    if (!cond) {
        PyErr_SetString(PyExc_RuntimeError, msg);
        throw std::runtime_error(msg);
    }
}

PyObject* find_or_wrap_python_tensor(Var* v) {
    if (!v) {
        Py_RETURN_NONE;
    }
    VarHolder* head = v->holder;
    if (head) {
        VarHolder* cur = head;
        PyObject* fallback = nullptr;
        do {
            if (cur->holder_link.linked() && cur->python_owner) {
                PyObject* cand = cur->python_owner;
                if (!fallback) fallback = cand;
                if (tensor_type_dispatch_info(Py_TYPE(cand)).has(TTF_HAS_FRONTEND_MARKER)) {
                    Py_INCREF(cand);
                    return cand;
                }
            }
            cur = cur->var_holder_next;
        } while (cur && cur != head);
        if (fallback) {
            Py_INCREF(fallback);
            return fallback;
        }
    }
    return to_py_object<VarHolder*>(new VarHolder(v));
}

bool call_pack_slot(int64 op_id, const char* kind, int slot, Var* v) {
    if (!g_saved_pack_runner || !v) return false;
    ScopedPyObj py_var(find_or_wrap_python_tensor(v));
    if (!py_var.obj) throw std::runtime_error("failed to wrap saved tensor");
    ScopedPyObj py_op_id(PyLong_FromLongLong(static_cast<long long>(op_id)));
    ScopedPyObj py_kind(PyUnicode_FromString(kind));
    ScopedPyObj py_slot(PyLong_FromLong(slot));
    ScopedPyObj res(PyObject_CallFunctionObjArgs(
        g_saved_pack_runner, py_op_id.obj, py_kind.obj, py_slot.obj, py_var.obj, nullptr));
    if (!res.obj) {
        throw std::runtime_error("saved_tensors_hooks pack_hook failed");
    }
    return res.obj == Py_True;
}

Var* call_unpack_slot(int64 op_id, const char* kind, int slot, vector<ScopedPyObj>& keep_py) {
    if (!g_saved_unpack_runner) return nullptr;
    ScopedPyObj py_op_id(PyLong_FromLongLong(static_cast<long long>(op_id)));
    ScopedPyObj py_kind(PyUnicode_FromString(kind));
    ScopedPyObj py_slot(PyLong_FromLong(slot));
    ScopedPyObj res(PyObject_CallFunctionObjArgs(
        g_saved_unpack_runner, py_op_id.obj, py_kind.obj, py_slot.obj, nullptr));
    if (!res.obj) {
        throw std::runtime_error("saved_tensors_hooks unpack_hook failed");
    }
    if (res.obj == Py_None) return nullptr;
    if (!PyObject_TypeCheck(res.obj, &PyjtVarHolder.ht_type)) {
        PyErr_Format(PyExc_TypeError,
                     "unpack_hook expected to return a Tensor, got %s",
                     Py_TYPE(res.obj)->tp_name);
        throw std::runtime_error("saved_tensors_hooks unpack_hook type error");
    }
    VarHolder* vh = GET_RAW_PTR(VarHolder, res.obj);
    Var* unpacked = vh->var;
    keep_py.push_back(move(res));
    return unpacked;
}

inline bool is_matmul_op(Op* op) {
    const string ex = op->name_ex();
    return ex == "blas_matmul" || ex == "cublas_matmul" || ex == "matmul"
        || ex == "bmm" || ex == "blas_batched_matmul" || ex == "cublas_batched_matmul";
}

struct UnpackSavedOpGuard {
    Op* op = nullptr;
    Var* orig_bx = nullptr;
    Var* orig_by = nullptr;
    Var* orig_ux = nullptr;
    Var* orig_uy = nullptr;
    Var* orig_rx = nullptr;
    Var* orig_ry = nullptr;
    vector<pair<size_t, Node*>> orig_input_nodes;
    vector<ScopedPyObj> keep_py;
    int kind = 0;

    void apply(Op* target_op, Var*& out_ref, int x_index) {
        if (!target_op || !g_saved_unpack_runner) return;
        op = target_op;
        if (op->is_op(op_ids::binary())) {
            auto* bop = static_cast<BinaryOp*>(op);
            orig_bx = bop->x;
            orig_by = bop->y;
            kind = 1;
            if (bop->ns == ns_multiply) {
                if (x_index == 0) {
                    if (Var* u1 = call_unpack_slot(op->id, "i", 1, keep_py)) bop->y = u1;
                } else if (x_index == 1) {
                    if (Var* u0 = call_unpack_slot(op->id, "i", 0, keep_py)) bop->x = u0;
                }
            } else if (bop->ns == ns_divide) {
                if (x_index == 0) {
                    if (Var* u1 = call_unpack_slot(op->id, "i", 1, keep_py)) bop->y = u1;
                } else if (x_index == 1) {
                    if (Var* u0 = call_unpack_slot(op->id, "i", 0, keep_py)) bop->x = u0;
                    if (Var* u1 = call_unpack_slot(op->id, "i", 1, keep_py)) bop->y = u1;
                }
            } else {
                if (Var* u0 = call_unpack_slot(op->id, "i", 0, keep_py)) bop->x = u0;
                if (Var* u1 = call_unpack_slot(op->id, "i", 1, keep_py)) bop->y = u1;
            }
            return;
        }
        if (op->is_op(op_ids::unary())) {
            auto* uop = static_cast<UnaryOp*>(op);
            orig_ux = uop->x;
            orig_uy = uop->y;
            kind = 2;
            if (Var* u0 = call_unpack_slot(op->id, "i", 0, keep_py)) uop->x = u0;
            if (Var* uo = call_unpack_slot(op->id, "o", 0, keep_py)) {
                uop->y = uo;
                out_ref = uo;
            }
            return;
        }
        if (op->is_op(op_ids::reduce())) {
            auto* rop = static_cast<ReduceOp*>(op);
            orig_rx = rop->x;
            orig_ry = rop->y;
            kind = 3;
            if (Var* u0 = call_unpack_slot(op->id, "i", 0, keep_py)) rop->x = u0;
            if (Var* uo = call_unpack_slot(op->id, "o", 0, keep_py)) {
                rop->y = uo;
                out_ref = uo;
            }
            return;
        }
        kind = 4;
        if (is_matmul_op(op) && op->_inputs.size() >= 2) {
            int other_slot = (x_index == 0) ? 1 : 0;
            if (Var* u = call_unpack_slot(op->id, "i", other_slot, keep_py)) {
                auto it = op->_inputs.begin();
                if (other_slot == 1) ++it;
                orig_input_nodes.push_back({static_cast<size_t>(other_slot), it->node});
                it->node = u;
            }
            return;
        }
        size_t idx = 0;
        for (auto it = op->_inputs.begin(); it != op->_inputs.end(); ++it, ++idx) {
            if (it->is_control()) continue;
            if (Var* u = call_unpack_slot(op->id, "i", static_cast<int>(idx), keep_py)) {
                orig_input_nodes.push_back({idx, it->node});
                it->node = u;
            }
        }
    }

    ~UnpackSavedOpGuard() {
        if (!op) return;
        if (kind == 1) {
            auto* bop = static_cast<BinaryOp*>(op);
            bop->x = orig_bx;
            bop->y = orig_by;
        } else if (kind == 2) {
            auto* uop = static_cast<UnaryOp*>(op);
            uop->x = orig_ux;
            uop->y = orig_uy;
        } else if (kind == 3) {
            auto* rop = static_cast<ReduceOp*>(op);
            rop->x = orig_rx;
            rop->y = orig_ry;
        } else if (kind == 4 && !orig_input_nodes.empty()) {
            for (const auto& entry : orig_input_nodes) {
                auto it = op->_inputs.begin();
                for (size_t s = 0; s < entry.first && it != op->_inputs.end(); ++s) ++it;
                if (it != op->_inputs.end()) it->node = entry.second;
            }
        }
    }
};

Op* resolve_effective_grad_op(Var* v, int* out_nr_ptr = nullptr) {
    if (out_nr_ptr) *out_nr_ptr = 0;
    Op* op = backward_grad_fn(v);
    if (!op) return nullptr;
    if (dynamic_cast<TapeOp*>(op) != nullptr) {
        for (const auto& e : op->_inputs) {
            if (e.is_control()) continue;
            Var* bridge = e.node->var();
            Op* bop = bridge ? bridge->input() : nullptr;
            if (bop && bop->flag(OpFlags::_grads) && dynamic_cast<Tapes*>(bop) != nullptr) {
                if (out_nr_ptr) {
                    int oi = 0;
                    for (Var* o : bop->outputs()) {
                        if (o == bridge) {
                            *out_nr_ptr = oi;
                            break;
                        }
                        ++oi;
                    }
                }
                return bop;
            }
        }
    }
    if (out_nr_ptr) {
        int oi = 0;
        for (Var* o : op->outputs()) {
            if (o == v) {
                *out_nr_ptr = oi;
                break;
            }
            ++oi;
        }
    }
    return op;
}

string effective_grad_op_raw_name(Op* op) {
    if (auto* tapes = dynamic_cast<Tapes*>(op)) {
        void* raw_cb = tapes->callback.python_callable;
        if (raw_cb) {
            PyObject* py_cb = reinterpret_cast<PyObject*>(raw_cb);
            if (PyMethod_Check(py_cb)) {
                PyObject* self_obj = PyMethod_GET_SELF(py_cb);
                if (self_obj) {
                    return string("fn:") + Py_TYPE(self_obj)->tp_name;
                }
            }
        }
        return string("tapes");
    }
    if (op->is_op(op_ids::binary())) {
        auto* bop = static_cast<BinaryOp*>(op);
        if (bop->ns == ns_pow && bop->x && bop->y
                && !is_python_number_var(bop->x)
                && !is_python_number_var(bop->y)) {
            return string("binary.pow_tensor");
        }
    }
    string custom_name = op->grad_fn_name();
    if (!custom_name.empty()) {
        return custom_name;
    }
    return op->name_ex();
}

bool op_has_registered_node_hook(int64 op_id, bool forward_inputs = false) {
    if (!g_node_has_hook_fn) return false;
    ScopedPyObj py_id(PyLong_FromLongLong(static_cast<long long>(op_id)));
    ScopedPyObj res(forward_inputs
        ? PyObject_CallFunctionObjArgs(g_node_has_hook_fn, py_id.obj, Py_True, nullptr)
        : PyObject_CallOneArg(g_node_has_hook_fn, py_id.obj));
    if (!res.obj) {
        throw std::runtime_error("node hook query failed");
    }
    return res.obj == Py_True;
}

PyObject* wrap_grad_var_tuple(Var* const* vars, int count) {
    ScopedPyObj tup(PyTuple_New(count));
    if (!tup.obj) throw std::runtime_error("PyTuple_New failed");
    for (int i = 0; i < count; ++i) {
        if (vars[i]) {
            PyObject* item = to_py_object<VarHolder*>(new VarHolder(vars[i]));
            if (!item) throw std::runtime_error("wrap VarHolder failed");
            PyTuple_SET_ITEM(tup.obj, i, item);
        } else {
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(tup.obj, i, Py_None);
        }
    }
    return tup.release();
}

} // namespace

bool maybe_pack_op_saved_tensors(Op* op) {
    if (!op || !g_saved_pack_runner) return false;
    bool any_packed = false;
    if (op->is_op(op_ids::binary())) {
        auto* bop = static_cast<BinaryOp*>(op);
        if (bop->saves_input_for_backward(0) && bop->x && !is_python_number_var(bop->x))
            any_packed |= call_pack_slot(op->id, "i", 0, bop->x);
        if (bop->saves_input_for_backward(1) && bop->y && !is_python_number_var(bop->y))
            any_packed |= call_pack_slot(op->id, "i", 1, bop->y);
        return any_packed;
    }
    if (op->is_op(op_ids::unary())) {
        auto* uop = static_cast<UnaryOp*>(op);
        if (!var_needs_grad_edge(uop->x) || is_python_number_var(uop->x))
            return false;
        const bool no_in = uop->ns.get(NanoString::_no_need_back_in);
        const bool no_out = uop->ns.get(NanoString::_no_need_back_out);
        if (uop->ns == ns_cast || uop->ns.is_float() || uop->ns == ns_negative || uop->ns == ns_conj
                || uop->ns == ns_imag || uop->ns == ns_as_imag)
            return false;
        if (!no_in && no_out) {
            any_packed |= call_pack_slot(op->id, "i", 0, uop->x);
        } else if (no_in && !no_out) {
            any_packed |= call_pack_slot(op->id, "o", 0, uop->y);
        } else if (!no_in && !no_out) {
            if (uop->ns == ns_exp || uop->ns == ns_sqrt
                    || uop->ns == ns_sigmoid || uop->ns == ns_tanh) {
                any_packed |= call_pack_slot(op->id, "o", 0, uop->y);
            } else {
                any_packed |= call_pack_slot(op->id, "i", 0, uop->x);
            }
        }
        return any_packed;
    }
    if (op->is_op(op_ids::reduce())) {
        auto* rop = static_cast<ReduceOp*>(op);
        if (!var_needs_grad_edge(rop->x)) return false;
        if (rop->ns == ns_maximum || rop->ns == ns_minimum || rop->ns == ns_multiply) {
            any_packed |= call_pack_slot(op->id, "i", 0, rop->x);
            any_packed |= call_pack_slot(op->id, "o", 0, rop->y);
        }
        return any_packed;
    }
    if (is_matmul_op(op) && op->_inputs.size() >= 2) {
        auto it = op->_inputs.begin();
        Var* in0 = it->node->var();
        ++it;
        Var* in1 = it->node->var();
        if (var_needs_grad_edge(in1) && in0 && !is_python_number_var(in0))
            any_packed |= call_pack_slot(op->id, "i", 0, in0);
        if (var_needs_grad_edge(in0) && in1 && !is_python_number_var(in1))
            any_packed |= call_pack_slot(op->id, "i", 1, in1);
        return any_packed;
    }
    int idx = 0;
    for (const auto& e : op->_inputs) {
        if (e.is_control()) {
            ++idx;
            continue;
        }
        Var* v = e.node->var();
        if (v && !is_python_number_var(v) && op->saves_input_for_backward(idx)) {
            any_packed |= call_pack_slot(op->id, "i", idx, v);
        }
        ++idx;
    }
    return any_packed;
}

void cleanup_op_autograd_hooks(int64 op_id) noexcept {
    if (!Py_IsInitialized() || !g_saved_cleanup_runner) return;
    PyGILState_STATE gstate = PyGILState_Ensure();
    PyObject *err_type = nullptr, *err_val = nullptr, *err_tb = nullptr;
    PyErr_Fetch(&err_type, &err_val, &err_tb);
    PyObject* py_id = PyLong_FromLongLong(static_cast<long long>(op_id));
    if (py_id) {
        PyObject* res = PyObject_CallOneArg(g_saved_cleanup_runner, py_id);
        Py_XDECREF(res);
        Py_DECREF(py_id);
    }
    PyErr_Clear();
    PyErr_Restore(err_type, err_val, err_tb);
    PyGILState_Release(gstate);
}

void set_saved_tensors_hook_callbacks(PyObject* pack_runner, PyObject* unpack_runner, PyObject* cleanup_runner) {
    assign_py_callback(g_saved_pack_runner, pack_runner);
    assign_py_callback(g_saved_unpack_runner, unpack_runner);
    assign_py_callback(g_saved_cleanup_runner, cleanup_runner);
}

void set_saved_tensors_hooks_active(int delta) {
    saved_tensors_hooks_active_count.fetch_add(delta, std::memory_order_relaxed);
}

void set_autograd_node_hook_callbacks(PyObject* prehook_runner, PyObject* posthook_runner, PyObject* has_hook_fn) {
    assign_py_callback(g_node_prehook_runner, prehook_runner);
    assign_py_callback(g_node_posthook_runner, posthook_runner);
    assign_py_callback(g_node_has_hook_fn, has_hook_fn);
}

void set_autograd_node_hooks_active(int delta) {
    autograd_node_hooks_active_count.fetch_add(delta, std::memory_order_relaxed);
}

AutogradPolicyState autograd_policy;

void set_autograd_policy(
    bool stop_outputs_when_inputs_stopped,
    bool preserve_requires_grad_on_assignment
) {
    autograd_policy.stop_outputs_when_inputs_stopped =
        stop_outputs_when_inputs_stopped;
    autograd_policy.preserve_requires_grad_on_assignment =
        preserve_requires_grad_on_assignment;
}

int get_autograd_policy() {
    return int(autograd_policy.stop_outputs_when_inputs_stopped)
        | (int(autograd_policy.preserve_requires_grad_on_assignment) << 1);
}

DECLARE_FLAG(int, auto_mixed_precision_level);

static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");
static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
static auto make_stack_scalars = op_constructor<VarPtr, vector<Var*>&&>("stack_scalars");
static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
static auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");

DEFINE_FLAG(int, batch_slice_grads, 4,
    "Stack the gradients of this many or more one-element integer slices of "
    "one var and add them with a single scatter. 0 disables it.");

struct SingleAxisSlice {
    int axis = -1;
    int64 begin = 0;
    int64 end = 0;
    bool is_int = false;
};

// Recognize a basic `getitem` that selects a single axis interval `[begin, end)`
// (step == 1, end > begin) while leaving every other axis untouched.
static bool extract_single_axis_slice(const GetitemOp* op, const Var* var, SingleAxisSlice& out) {
    const auto& shape = var->shape;
    int nd = (int)shape.size();
    if (nd <= 0 || var->num <= 0 || op->vs.n <= 0) return false;
    int n_ellipsis = 0;
    for (int i = 0; i < op->vs.n; ++i)
        if (op->vs.slices[i].is_ellipsis()) ++n_ellipsis;
    if (n_ellipsis > 1) return false;
    int non_ell = op->vs.n - n_ellipsis;
    if (non_ell > nd) return false;
    int found_axis = -1;
    int64 found_begin = 0, found_end = 0;
    bool found_is_int = false;
    int d = 0;
    for (int i = 0; i < op->vs.n; ++i) {
        const auto& s = op->vs.slices[i];
        if (s.is_ellipsis()) {
            d += nd - non_ell;
            continue;
        }
        if (d >= nd) return false;
        int64 dim_size = shape[d];
        if (dim_size <= 0) return false;
        if (s.is_int()) {
            int64 idx = s.i < 0 ? s.i + dim_size : s.i;
            if (idx < 0 || idx >= dim_size) return false;
            if (found_axis >= 0) return false;
            found_axis = d;
            found_begin = idx;
            found_end = idx + 1;
            found_is_int = true;
        } else if (s.is_slice()) {
            const auto& sl = s.slice;
            if (!(sl.mask & 4) && sl.step != 1) return false;
            int64 b = (sl.mask & 1) ? 0 : sl.start;
            int64 e = (sl.mask & 2) ? dim_size : sl.stop;
            if (b < 0) b += dim_size;
            if (e < 0) e += dim_size;
            b = std::max<int64>(0, std::min(b, dim_size));
            e = std::max<int64>(0, std::min(e, dim_size));
            if (e <= b) return false;
            if (b == 0 && e == dim_size) {
                ++d;
                continue;
            }
            if (found_axis >= 0) return false;
            found_axis = d;
            found_begin = b;
            found_end = e;
            found_is_int = false;
        } else {
            return false;
        }
        ++d;
    }
    if (found_axis < 0) return false;
    out = {found_axis, found_begin, found_end, found_is_int};
    return true;
}

static bool slice_grad_matches_shape(const Var* dout, const NanoVector& shape, const SingleAxisSlice& sl) {
    int nd = (int)shape.size();
    if (sl.is_int) {
        if ((int)dout->shape.size() != nd - 1) return false;
        for (int d = 0, j = 0; d < nd; ++d) {
            if (d == sl.axis) continue;
            if (dout->shape[j++] != shape[d]) return false;
        }
        return true;
    }
    if ((int)dout->shape.size() != nd) return false;
    for (int d = 0; d < nd; ++d) {
        int64 expected = (d == sl.axis) ? (sl.end - sl.begin) : shape[d];
        if (dout->shape[d] != expected) return false;
    }
    return true;
}

// The flat offset an all-integer `getitem` of `var` reads, or -1 when it is not
// one element of `var` named by integers alone.
static int64 constant_element_offset(GetitemOp* op, Var* var) {
    const auto& shape = var->shape;
    if (op->vs.n != (int)shape.size() || var->num <= 0) return -1;
    int64 offset = 0;
    for (int d = 0; d < op->vs.n; d++) {
        const auto& s = op->vs.slices[d];
        if (!s.is_int()) return -1;
        int64 i = s.i < 0 ? s.i + shape[d] : s.i;
        if (i < 0 || i >= shape[d]) return -1;
        offset = offset * shape[d] + i;
    }
    return offset;
}

static VarPtr normalize_recorded_gradient(Var* target, VarPtr value) {
    if (!value || !target->recorded_gradient_shape) return value;
    const auto& expected = *target->recorded_gradient_shape;
    const auto& actual = value->shape;
    USER_CHECK(actual.size() >= expected.size())
        << "invalid gradient shape" << actual << "; expected shape compatible with" << expected;
    uint reduce = 0, keep = 0;
    uint leading = actual.size() - expected.size();
    for (uint axis=0; axis<actual.size(); ++axis) {
        if (axis < leading) reduce |= 1u << axis;
        else {
            auto dimension = expected[axis-leading];
            USER_CHECK(actual[axis] == dimension || dimension == 1)
                << "invalid gradient shape" << actual << "; expected shape compatible with" << expected;
            if (actual[axis] != dimension) {
                reduce |= 1u << axis;
                keep |= 1u << axis;
            }
        }
    }
    return reduce ? make_reduce(value.ptr, ns_add, reduce, keep) : move(value);
}

#ifdef _WIN32
template<class T> struct StackIniter {
    T* a;
    int n;
    inline StackIniter(T* a, int n) :a(a), n(n) {
        for (int i=0; i<n; i++)
            new(a+i) T();
    }
    inline ~StackIniter() {
        for (int i=0; i<n; i++)
            a[i].~T();
    }
};

#define STACK_ALLOC2(T, a, n) T* a = (T*)_alloca(sizeof(T)*(n)); StackIniter<T> __init_##a(a, n);
#else
#define STACK_ALLOC2(T, a, n) T a[n]
#endif

struct TraceGradGuard {
    Op* previous;
    explicit TraceGradGuard(Op* current) : previous(trace_grad_op) {
        trace_grad_op = current;
    }
    ~TraceGradGuard() { trace_grad_op = previous; }
};

struct AmpGradGuard {
    int amp_reg_bk;
    AmpGradGuard(Op* op) {
        amp_reg_bk = amp_reg;
        // Mirror only the seven amp bits the constructor wrote (op.cc). Reading
        // the field by width rather than shifting the raw word is what keeps
        // _custom_flag and the requires_grad bookkeeping bits out of amp_reg;
        // the two sides now name the same field instead of the same number.
        // Restore the forward operation's precision, including an explicit
        // opt-out inside autocast. Inheriting the caller's half-precision
        // bits can overflow FP32 intermediates such as rsqrt(x) cubed.
        amp_reg = op->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits);
    }

    ~AmpGradGuard() {
        amp_reg = amp_reg_bk;
    }
};

VarPtr make_grad(Op* op, Var* out, Var* dout, Var* x, int x_index, bool* read_saved_var = nullptr) {
    if (dout == nullptr) return nullptr;
    if (x_index<0) return nullptr;
    LOGvvvv << "Make grad op:" >> op->name() << "inputs:" >> op->inputs()
        << "out:" >> out << "dout:" >> dout << "x:" >> x << "xid:" >> x_index;
    AmpGradGuard agg(op);
    Float32PrecisionScope precision_scope(op->float32_precision);
    LaunchOriginScope origin_scope(op->launch_origin);
    BackwardStorageReadScope storage_reads(op);
    UnpackSavedOpGuard unpack_guard;
    if (PREDICT_BRANCH_NOT_TAKEN(op->has_packed_saved_tensors())) {
        unpack_guard.apply(op, out, x_index);
    }
    auto dx = op->grad(out, dout, x, x_index);
    if (dx) check_backward_storage_read(dx.ptr);
    if (read_saved_var && storage_reads.read_saved_var)
        *read_saved_var = true;
    // A null dx is an ordinary path, not an error: floor/round/ceil, mod,
    // floor_divide, the bitwise ops and the default Op::grad all return one.
    // The guard used to test the input x and then dereference the result.
    if (dx && x->loop_options)
        dx->loop_options = x->loop_options;
    return dx;
}

// Whether autograd is willing to send a gradient into `v` at all. The two
// flags are the pair VarHolder::get_requires_grad reads and the pair
// grad()'s bfs_backward stops on, which is why they are one predicate here.
inline static bool requires_grad(Var* v) {
    return !v->is_stop_grad()
        && !v->flag(VarFlags::_requires_grad_disabled);
}

Op* backward_grad_fn(Var* v) {
    ASSERT(v != nullptr);
    if (!requires_grad(v)) return nullptr;
    Op* op = v->input();
    // No producer: a graph source, or a producer that has already been freed --
    // and it can only have been freed if nothing needed it for backward, which
    // is the same answer.
    if (!op) return nullptr;
    // detach() stops the *op*, not the var it produced (ops/clone_op.cc), so a
    // detached var requires grad and is still a leaf. Reading the var's own
    // flag would have missed this and called it a non-leaf.
    if (op->is_stop_grad()) return nullptr;
    for (auto& e : op->_inputs) {
        // Control dependency: make_grad refuses a negative index, so this edge
        // exists for ordering only.
        if (e.reverse().index < 0) continue;
        Var* in = e.node->var();
        // A later reversible freeze of an input does not erase the producer
        // already recorded for this output. Edges disabled at construction
        // are checked below; permanent stop-grad still ends the graph.
        if (in->is_stop_grad()) {
            // Stopped because a non-retained backward released it: the
            // producer existed, so this output is not a leaf (torch keeps
            // grad_fn after the buffers are freed, and in-place updates such
            // as `running_loss += loss` stay legal). A backward that walks
            // into the released var itself still reports it.
            if (in->flag(VarFlags::_graph_freed)) return op;
            continue;
        }
        // An unrecorded view can require grad and create a producer even
        // though this particular input has no backward edge. This differs
        // from an input explicitly frozen when the op was constructed.
        if (is_requires_grad_disabled_edge(in, op)
                && !lookup_unrecorded_view_edge(in, op)) continue;
        return op;
    }
    // A recorded view can rebase over a store made while its source was
    // frozen. It still has a producer and accepts its own gradient, although
    // the rebased producer's input-edge snapshot deliberately carries no
    // gradient back to that source, even after the source is enabled again.
    if (v->autograd_alias && v->autograd_alias->recorded_view_history
            && !v->autograd_alias->created_without_grad
            && !v->autograd_alias->source_edge_enabled
            && v->autograd_alias->creation_version == *v->autograd_alias->version) {
        // Reversible edge snapshots may be disabled, but a permanent stop on
        // every real input still terminates this producer's native history.
        for (auto& e : op->_inputs)
            if (e.reverse().index >= 0 && !e.node->var()->is_stop_grad())
                return op;
    }
    return nullptr;
}

namespace {
PyObject* build_grad_op_info(Op* op, std::unordered_map<Op*, PyObject*>& memo) {
    auto it = memo.find(op);
    if (it != memo.end()) {
        Py_INCREF(it->second);
        return it->second;
    }
    string raw_name = effective_grad_op_raw_name(op);
    vector<ScopedPyObj> edges;
    edges.reserve(op->_inputs.size());
    for (const auto& e : op->_inputs) {
        if (e.is_control()) continue;
        Var* in = e.node->var();
        if (!in || is_python_number_var(in)) continue;
        const bool edge_disabled = !requires_grad(in)
            || (is_requires_grad_disabled_edge(in, op) && !lookup_unrecorded_view_edge(in, op));
        if (edge_disabled) {
            Py_INCREF(Py_None);
            edges.emplace_back(Py_None);
            continue;
        }
        int child_out_nr = 0;
        Op* child_op = resolve_effective_grad_op(in, &child_out_nr);
        if (child_op) {
            ScopedPyObj child_info(build_grad_op_info(child_op, memo));
            if (!child_info.obj) return nullptr;
            ScopedPyObj entry(Py_BuildValue("(sOi)", "op", child_info.obj, child_out_nr));
            if (!entry.obj) return nullptr;
            edges.push_back(move(entry));
        } else {
            ScopedPyObj py_leaf(find_or_wrap_python_tensor(in));
            if (!py_leaf.obj) return nullptr;
            ScopedPyObj entry(Py_BuildValue("(sOL)", "leaf", py_leaf.obj, static_cast<long long>(in->id)));
            if (!entry.obj) return nullptr;
            edges.push_back(move(entry));
        }
    }
    ScopedPyObj edges_tup(PyTuple_New(static_cast<Py_ssize_t>(edges.size())));
    if (!edges_tup.obj) return nullptr;
    for (size_t i = 0; i < edges.size(); ++i) {
        PyTuple_SET_ITEM(edges_tup.obj, static_cast<Py_ssize_t>(i), edges[i].release());
    }
    ScopedPyObj info(Py_BuildValue("(LsO)", static_cast<long long>(op->id), raw_name.c_str(), edges_tup.obj));
    if (!info.obj) return nullptr;
    memo[op] = info.obj;
    return info.release();
}
} // namespace

PyObject* grad_fn_info(VarHolder* vh) {
    if (!vh || !vh->var) {
        Py_RETURN_NONE;
    }
    vh->observe_alias_history();
    int out_nr = 0;
    Op* op = resolve_effective_grad_op(vh->var, &out_nr);
    if (!op) {
        if (jittor::is_backward_leaf(vh->var)) {
            Py_RETURN_NONE;
        }
        int64 released_id = -2 - static_cast<int64>(vh->var->id);
        ScopedPyObj empty_tup(PyTuple_New(0));
        return Py_BuildValue("(LsO)", static_cast<long long>(released_id), "ReleasedBackward0", empty_tup.obj);
    }
    std::unordered_map<Op*, PyObject*> memo;
    return build_grad_op_info(op, memo);
}

static bool grad_seed_requires_grad_var(Var* v, std::unordered_map<Var*, bool>& seen) {
    if (!v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled)) return false;
    auto it = seen.find(v);
    if (it != seen.end()) return it->second;
    seen[v] = false;
    if (v->autograd_alias && v->autograd_alias->requires_grad()) {
        seen[v] = true;
        return true;
    }
    if (!v->input()) {
        bool res = v->flag(VarFlags::_explicit_requires_grad);
        seen[v] = res;
        return res;
    }
    for (auto& edge : v->input()->_inputs) {
        if (edge.reverse().index >= 0 && grad_seed_requires_grad_var(edge.node->var(), seen)) {
            seen[v] = true;
            return true;
        }
    }
    return false;
}

bool grad_seed_requires_grad(Var* v) {
    if (!v) return false;
    std::unordered_map<Var*, bool> seen;
    return grad_seed_requires_grad_var(v, seen);
}

bool grad_seed_requires_grad_vh(VarHolder* vh) {
    if (!vh || !vh->var) return false;
    return grad_seed_requires_grad(vh->var);
}

inline static void assign_attrs(Var* a, Var* b) {
    if (b->flag(VarFlags::_stop_fuse))
        a->set_flag(VarFlags::_stop_fuse);
}

void apply_tensor_hook(Var* var, VarPtr& gradient) {
    // Keep the callback alive if its Python hook removes itself or rebinds
    // the parameter while running. A missing gradient never fires a hook.
    auto callback = var->grad_hook;
    if (!callback || !gradient) return;
    if (gradient->dtype() != var->dtype())
        gradient = make_unary(gradient, var->dtype());
    Var* incoming = gradient.ptr;
    VarPtr replacement;
    callback->func(1, &incoming, 1, &replacement);
    if (!replacement) return;
    USER_CHECK(replacement->shape == gradient->shape)
        << "Tensor gradient hook changed the gradient shape";
    USER_CHECK(replacement->dtype() == gradient->dtype())
        << "Tensor gradient hook changed the gradient dtype";
    auto logical_device_matches = [](Var* a, Var* b) {
        if (a->placement.explicit_backend && b->placement.explicit_backend)
            return a->placement == b->placement;
        if (a->placement.explicit_backend != b->placement.explicit_backend) {
            Var* ex = a->placement.explicit_backend ? a : b;
            Var* im = a->placement.explicit_backend ? b : a;
            if (ex->placement.device.backend == BackendId::Cpu)
                return im->flag(VarFlags::_host_resident) || !runtime_use_cuda();
            return !im->flag(VarFlags::_host_resident) && runtime_use_cuda()
                && (im->device_id < 0 || im->device_id == ex->placement.device.index);
        }
        return a->device_id == b->device_id;
    };
    USER_CHECK(logical_device_matches(replacement.ptr, gradient.ptr))
        << "Tensor gradient hook changed the gradient device";
    gradient = move(replacement);
}

DEFINE_FLAG(int, missing_grad_error, 0, "Raise instead of warning when a target of grad receives no gradient at all and is filled with zeros.");

void warn_grad_break(int i, Var* v) {
    // This used to deduplicate through a process-global map keyed on
    // v->name.c_str(). Almost every var's name is the empty string, so exactly
    // one missing gradient was ever announced per process and every later one
    // -- any var, any later call -- was silent, and training converged to the
    // wrong thing with a clean log. There is no deduplication now: one report
    // per missing target per grad() call.
    std::stringstream target;
    target << "jt.grad: target " << i << " (" << v->dtype() << v->shape;
    if (v->name.size()) target << ", named '" << v->name << "'";
    target << ") does not depend on the loss through a differentiable path";
    if (missing_grad_error) {
        USER_ERROR << target.str() >> ". Drop it from the target list, or clear"
            << "jt.flags.missing_grad_error to get a zero gradient and a"
            << "warning instead.";
    }
    user_warning(target.str() + "; its gradient is zero. Set "
                 "jt.flags.missing_grad_error=1 to raise instead.");
}

static thread_local const vector<Var*>* active_grad_gvars = nullptr;
static thread_local const NodeIndex* active_grad_gvar_index = nullptr;
static thread_local const vector<uint8_t>* active_grad_is_target = nullptr;

// Keep only stable IDs. Materializing a sibling in a tensor hook can
// release a gradient's producer before its private edge is visited.
using PrecomputedGrads = SmallVector<pair<int64, int64>, 4>;
static thread_local PrecomputedGrads* active_precomputed_grads = nullptr;

struct ActiveGradTargetScope {
    PrecomputedGrads precomputed;
    PrecomputedGrads* prev_precomputed = active_precomputed_grads;
    const vector<Var*>* prev_gvars;
    const NodeIndex* prev_index;
    const vector<uint8_t>* prev_target;
    ActiveGradTargetScope(
        const vector<Var*>* gvars,
        const NodeIndex* idx,
        const vector<uint8_t>* tgt
    )
        : prev_gvars(active_grad_gvars),
          prev_index(active_grad_gvar_index),
          prev_target(active_grad_is_target) {
        active_precomputed_grads = &precomputed;
        active_grad_gvars = gvars;
        active_grad_gvar_index = idx;
        active_grad_is_target = tgt;
    }
    ~ActiveGradTargetScope() {
        active_precomputed_grads = prev_precomputed;
        active_grad_gvars = prev_gvars;
        active_grad_gvar_index = prev_index;
        active_grad_is_target = prev_target;
    }
};

void mark_precomputed_grad(Var* edge, Var* gradient) {
    ASSERT(active_precomputed_grads);
    active_precomputed_grads->emplace_back(edge->id, gradient->id);
}

bool is_precomputed_grad(Var* edge, Var* gradient) {
    if (!active_precomputed_grads) return false;
    for (const auto& entry : *active_precomputed_grads)
        if (entry.first == edge->id && entry.second == gradient->id) return true;
    return false;
}

bool posthook_needs_forward_inputs(int64 op_id) {
    return autograd_node_hooks_active_count.load(std::memory_order_relaxed) != 0
        && op_has_registered_node_hook(op_id, true);
}

bool grad_input_reachable(Var* input) {
    return !active_grad_gvar_index || active_grad_gvar_index->get(input) >= 0;
}

bool any_active_grad_target(const vector<VarHolder*>& vars) {
    for (VarHolder* vh : vars) {
        if (!vh || !vh->var) continue;
        Var* v = vh->var;
        if (v->grad_hook) return true;
        if (active_grad_gvar_index && active_grad_is_target) {
            int idx = active_grad_gvar_index->get(v);
            if (idx >= 0 && idx < (int)active_grad_is_target->size()
                    && (*active_grad_is_target)[idx])
                return true;
        }
    }
    return false;
}

bool any_active_grad_target_ptrs(const vector<int64>& ptrs) {
    if (ptrs.empty() || !active_grad_gvars || !active_grad_gvar_index || !active_grad_is_target)
        return false;
    const int n = (int)active_grad_is_target->size();
    for (int64 p : ptrs) {
        if (!p) continue;
        Node* key = reinterpret_cast<Node*>(static_cast<uintptr_t>(p));
        // NodeIndex::get hashes/compares pointer addresses without dereferencing;
        // `idx >= 0` proves `(*active_grad_gvars)[idx]` is a live Var in this grad().
        int idx = active_grad_gvar_index->get(key);
        if (idx >= 0 && idx < n) {
            if ((*active_grad_is_target)[idx] || (*active_grad_gvars)[idx]->grad_hook)
                return true;
        }
    }
    return false;
}

static bool is_user_custom_grad_op(const Op* op) {
    if (!op) return false;
    const char* n = op->name();
    return n && (!std::strcmp(n, "tape") || !std::strcmp(n, "tapes")
                 || !std::strcmp(n, "numpy_code") || !std::strcmp(n, "code"));
}

static string format_forward_op_origin(const Op* op) {
    if (!op || !op->launch_origin) return "";
    LaunchOrigin where;
    if (!runtime_launch_history().origin(op->launch_origin, where)) return "";
    return string(" (forward op '") + op->name_ex() + "' created at " + where.file + ":" + S(where.line) + ")";
}

namespace {

struct GradOpSnapshot {
    Op* op;
    int input_index;
    size_t out_begin;
    size_t out_size;
    size_t in_begin;
    size_t in_size;
};

struct SingleSliceGradInfo {
    bool valid = false;
    SingleAxisSlice sl;
    Var* dout = nullptr;
    Op* slice_op = nullptr;
};

struct PartitionPiece {
    int out_idx;
    SingleAxisSlice sl;
    Var* raw_grad;
    Op* meta_op;
    NanoVector target_shape;
    bool via_reshape;
};

// Reusable host-only scratch for `grad()`. Holds only pure host metadata
// (indices and non-owning pointers cleared immediately on scope exit -- never
// VarPtr/VarHolder, zero GPU VRAM). Bounded in capacity on release so one
// unusually large graph never pins unbounded host RAM.
struct GradScratch {
    bool in_use = false;
    vector<Node*> ts;
    vector<Node*> gnodes;
    vector<Node*> sorted;
    vector<Var*> gvars;
    vector<int> target_id;
    vector<uint8_t> is_target;
    NodeIndex topo_deps;
    NodeIndex grad_nodes;
    NodeIndex gvar_index;
    NodeIndex consumed_grouped_ops;
    NodeIndex grad_held_idx;
    vector<uint8_t> gvar_held;
    vector<Op*> saved_state_ops;
    vector<GradOpSnapshot> outgoing;
    vector<pair<Var*, int>> snapshot_outputs;
    vector<int> snapshot_input_grad_ids;
    vector<char> batched;
    vector<SingleSliceGradInfo> single_slice_info;
    vector<PartitionPiece> cands;

    template <class Vec>
    static inline void clear_and_cap(Vec& v, size_t max_cap = 65536) {
        v.clear();
        if (v.capacity() > max_cap) Vec().swap(v);
    }

    void release() {
        clear_and_cap(ts);
        clear_and_cap(gnodes);
        clear_and_cap(sorted);
        clear_and_cap(gvars);
        clear_and_cap(target_id);
        clear_and_cap(is_target);
        clear_and_cap(gvar_held);
        clear_and_cap(saved_state_ops);
        clear_and_cap(outgoing, 4096);
        clear_and_cap(snapshot_outputs, 8192);
        clear_and_cap(snapshot_input_grad_ids, 8192);
        clear_and_cap(batched, 4096);
        clear_and_cap(single_slice_info);
        clear_and_cap(cands, 4096);
        topo_deps.clear_and_cap(131072);
        grad_nodes.clear_and_cap(131072);
        gvar_index.clear_and_cap(131072);
        consumed_grouped_ops.clear_and_cap(131072);
        grad_held_idx.clear_and_cap(131072);
    }
};

struct GradScratchLease {
    GradScratch* ptr = nullptr;
    unique_ptr<GradScratch> owned;

    GradScratchLease() {
        static thread_local GradScratch tl_scratch;
        if (!tl_scratch.in_use) {
            tl_scratch.in_use = true;
            ptr = &tl_scratch;
        } else {
            owned.reset(new GradScratch());
            ptr = owned.get();
        }
    }
    ~GradScratchLease() {
        if (!owned && ptr) {
            ptr->release();
            ptr->in_use = false;
        }
    }
    GradScratchLease(const GradScratchLease&) = delete;
    GradScratchLease& operator=(const GradScratchLease&) = delete;
    GradScratch& operator*() { return *ptr; }
};

} // namespace

static thread_local bool g_current_grad_retain_graph = true;
static thread_local bool g_current_grad_create_graph = false;

bool current_grad_create_graph() {
    return g_current_grad_create_graph;
}

void set_grad_create_graph(bool enabled) {
    g_current_grad_create_graph = enabled;
}

bool current_grad_retain_graph() {
    return g_current_grad_retain_graph;
}

namespace {
struct ReleasedProvenanceNode {
    int64 var_id = 0;
    bool upstream_populated = false;
    vector<std::shared_ptr<ReleasedProvenanceNode>> parents;
    ReleasedProvenanceNode* next_reclaim = nullptr;

    explicit ReleasedProvenanceNode(int64 id) : var_id(id) {}
    ReleasedProvenanceNode(int64 id, vector<std::shared_ptr<ReleasedProvenanceNode>> p)
        : var_id(id), upstream_populated(!p.empty()), parents(move(p)) {}
};

struct ReleasedProvenanceDeleter {
    void operator()(ReleasedProvenanceNode* raw) const noexcept {
        if (!raw) return;
        // Invoked strictly after the strong refcount transitions 1 -> 0, when
        // weak_ptr::lock() is guaranteed to fail forever. A thread-local
        // intrusive list reclaims arbitrarily deep chains in O(1) stack with
        // zero heap allocations and zero race against weak-anchor acquisition.
        thread_local ReleasedProvenanceNode* pending_head = nullptr;
        thread_local bool draining = false;
        raw->next_reclaim = pending_head;
        pending_head = raw;
        if (draining) return;
        draining = true;
        while (pending_head) {
            ReleasedProvenanceNode* cur = pending_head;
            pending_head = cur->next_reclaim;
            cur->next_reclaim = nullptr;
            delete cur;
        }
        draining = false;
    }
};

using ProvenancePtr = std::shared_ptr<ReleasedProvenanceNode>;

template <typename... Args>
ProvenancePtr make_provenance_node(Args&&... args) {
    return ProvenancePtr(
        new ReleasedProvenanceNode(std::forward<Args>(args)...),
        ReleasedProvenanceDeleter{});
}

struct ReleasedProvenanceRegistry {
    std::mutex mtx;
    unordered_map<int64, ProvenancePtr> released;
    // Weak lifetime-independent anchors keyed by var_id so a later backward
    // through a partial-gradient boundary (or upstream traversal at boundary
    // creation) attaches parents onto the exact anchor referenced by downstream
    // released outputs, remaining reachable even if the boundary Var is freed.
    unordered_map<int64, std::weak_ptr<ReleasedProvenanceNode>> anchors;
    size_t anchor_sweep_limit = 1024;

    ProvenancePtr find_live_anchor_locked(int64 var_id) {
        auto it = anchors.find(var_id);
        if (it == anchors.end()) return nullptr;
        return it->second.lock();
    }

    ProvenancePtr get_or_create_anchor_locked(int64 var_id) {
        auto it = anchors.find(var_id);
        if (it != anchors.end()) {
            if (auto existing = it->second.lock())
                return existing;
        }
        auto node = make_provenance_node(var_id);
        anchors[var_id] = node;
        if (anchors.size() >= anchor_sweep_limit) {
            for (auto ait = anchors.begin(); ait != anchors.end(); ) {
                if (ait->second.expired())
                    ait = anchors.erase(ait);
                else
                    ++ait;
            }
            anchor_sweep_limit = std::max<size_t>(1024, anchors.size() * 2);
        }
        return node;
    }

    static void append_parents_locked(
            const ProvenancePtr& dst,
            const ProvenancePtr& single_parent,
            vector<ProvenancePtr>& extra_parents) {
        if (!dst || !single_parent || dst->upstream_populated) return;
        dst->upstream_populated = true;
        if (extra_parents.empty()) {
            if (single_parent.get() != dst.get())
                dst->parents.push_back(single_parent);
            return;
        }
        dst->parents.reserve(dst->parents.size() + 1 + extra_parents.size());
        if (single_parent.get() != dst.get())
            dst->parents.push_back(single_parent);
        for (auto& p : extra_parents) {
            if (p && p.get() != dst.get())
                dst->parents.push_back(move(p));
        }
    }

    // Wire live differentiable ancestors of a partial-grad boundary or sibling
    // input onto shared anchors before teardown finishes, so even if the
    // boundary Var is freed without its own backward, downstream released
    // outputs remain connected to its upstream leaves. Each anchor is populated
    // at most once (amortized O(V+E)).
    template <typename EdgeDisabledFn>
    ProvenancePtr get_or_populate_boundary_anchor_locked(
            Var* root, EdgeDisabledFn&& is_edge_disabled) {
        auto root_anchor = get_or_create_anchor_locked(root->id);
        if (root_anchor->upstream_populated || !root->input())
            return root_anchor;
        vector<std::pair<Var*, ProvenancePtr>> worklist;
        worklist.emplace_back(root, root_anchor);
        while (!worklist.empty()) {
            Var* cur = worklist.back().first;
            ProvenancePtr cur_anchor = move(worklist.back().second);
            worklist.pop_back();
            if (cur_anchor->upstream_populated) continue;
            cur_anchor->upstream_populated = true;
            if (cur->is_stop_grad() || cur->flag(VarFlags::_requires_grad_disabled))
                continue;
            Op* op = cur->input();
            if (!op || op->is_stop_grad()) continue;
            unordered_set<const ReleasedProvenanceNode*> high_fanin_seen;
            bool use_hash = false;
            for (auto& e : op->_inputs) {
                if (e.is_control() || !e.node->is_var()) continue;
                Var* inp = e.node->var();
                if (inp->is_stop_grad()
                        || inp->flag(VarFlags::_requires_grad_disabled)
                        || is_edge_disabled(inp, op))
                    continue;
                auto inp_anchor = get_or_create_anchor_locked(inp->id);
                if (inp_anchor.get() == cur_anchor.get()) continue;
                bool dup = false;
                if (use_hash) {
                    dup = !high_fanin_seen.insert(inp_anchor.get()).second;
                } else {
                    for (const auto& ex : cur_anchor->parents) {
                        if (ex.get() == inp_anchor.get()) { dup = true; break; }
                    }
                    if (!dup && cur_anchor->parents.size() >= 8) {
                        use_hash = true;
                        high_fanin_seen.reserve(cur_anchor->parents.size() * 2 + 4);
                        for (const auto& ex : cur_anchor->parents)
                            high_fanin_seen.insert(ex.get());
                        high_fanin_seen.insert(inp_anchor.get());
                    }
                }
                if (!dup) {
                    cur_anchor->parents.push_back(inp_anchor);
                    if (!inp_anchor->upstream_populated && inp->input())
                        worklist.emplace_back(inp, move(inp_anchor));
                }
            }
        }
        return root_anchor;
    }
};

ReleasedProvenanceRegistry& released_provenance_registry() {
    static auto* reg = new ReleasedProvenanceRegistry();
    return *reg;
}

bool released_var_intersects_reachable(
        Var* v, const unordered_set<int64>& reachable_var_ids) {
    auto& reg = released_provenance_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.released.find(v->id);
    if (it == reg.released.end() || !it->second) {
        // Fallback when provenance was not recorded (e.g. direct flag set in C++ tests).
        return true;
    }
    unordered_set<const ReleasedProvenanceNode*> seen_nodes;
    vector<const ReleasedProvenanceNode*> stack;
    stack.push_back(it->second.get());
    seen_nodes.insert(it->second.get());
    while (!stack.empty()) {
        const ReleasedProvenanceNode* cur = stack.back();
        stack.pop_back();
        if (cur->var_id != 0 && cur->var_id != v->id) {
            if (reachable_var_ids.count(cur->var_id))
                return true;
        }
        for (const auto& p : cur->parents) {
            if (p && seen_nodes.insert(p.get()).second)
                stack.push_back(p.get());
        }
    }
    return false;
}
} // namespace

void erase_released_var_targets(int64 var_id) {
    ProvenancePtr dropped;
    {
        auto& reg = released_provenance_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.released.find(var_id);
        if (it != reg.released.end()) {
            dropped = move(it->second);
            reg.released.erase(it);
        }
        // A freed Var can never enter a future backward, so drop its weak slot now.
        // Any downstream released outputs still hold strong shared_ptrs to the anchor.
        reg.anchors.erase(var_id);
    }
    // Destroy dropped node outside the mutex.
}

struct GradGraphScope {
    bool prev_retain, prev_create;
    GradGraphScope(bool retain, Var* loss)
        : prev_retain(g_current_grad_retain_graph), prev_create(g_current_grad_create_graph) {
        g_current_grad_retain_graph = retain;
        // create_graph is controlled only by the explicit Python/native scope.
        // Ordinary jt.grad inherits the default false state.
    }
    ~GradGraphScope() {
        g_current_grad_retain_graph = prev_retain;
        g_current_grad_create_graph = prev_create;
    }
};

vector<VarPtr> grad(
    Var* loss,
    vector<Var*> targets,
    bool retain_graph,
    bool materialize_grads
) {
    return grad(loss, move(targets), retain_graph, materialize_grads, false);
}

static void isolate_shared_leaf_gradients(vector<VarPtr>& grads, int64 before_backward,
                                          const vector<uint8_t>& preserve_identity);

vector<VarPtr> grad(
    Var* loss,
    vector<Var*> targets,
    bool retain_graph,
    bool materialize_grads,
    bool preserve_hook_results
) {
    GradGraphScope graph_scope(retain_graph, loss);
    LOGvv << "loss:" >> loss << "targets:" >> targets;
    USER_CHECK(loss->is_float()) << "Loss should be float, got dtype"
        << loss->dtype() << "with shape" << loss->shape
        << "(loss must be a floating-point tensor).";
    USER_CHECK(!loss->flag(VarFlags::_first_order_only))
        << "Higher-order gradients are not supported because this loss "
        << "depends on a first-order-only gradient result.";
    for (size_t idx = 0; idx < targets.size(); ++idx) {
        Var* var = targets[idx];
        USER_CHECK(var->is_float() || var->dtype().is_complex())
            << "Targets of grad should be float or complex, got target[" >> idx
            >> "] with dtype" << var->dtype() << "and shape" << var->shape >> ".";
    }
    // Hand off the unflushed forward tail on non-fusing backends (e.g. ACL)
    // to the async worker so forward launches overlap with backward building.
    runtime_executor().flush_before_grad(loss);
    const int64 before_backward = total_node.load(std::memory_order_relaxed);
    vector<VarPtr> results(targets.size());
    // Only torch.autograd.grad returns the Python tensors observed by hooks.
    // A replacement can also pass through addition to an unhooked target.
    std::unordered_set<int64> replacements;
    vector<uint8_t> preserve_identity;
    auto run_hook = [&](Var* var, VarPtr& gradient) {
        const auto incoming = gradient->id;
        apply_tensor_hook(var, gradient);
        if (preserve_hook_results && gradient->id != incoming)
            replacements.insert(gradient->id);
    };
    {
    // No auto-flush while the backward graph is half built; see
    // `SubmissionPipeline::grad_construction_depth`.
    GradConstructionScope construction(runtime_submission_pipeline());
    // A node whose differentiability or saved backward state an earlier
    // non-retained backward gave up (see the retain_graph branch at the end of
    // this function). Reaching one means the caller is backwarding through a
    // graph that was already released.
    auto is_released_var = [](Var* v) -> bool {
        return v->flag(VarFlags::_graph_freed)
            || (v->flag(VarFlags::_had_backward_producer)
                && !v->input()
                && !v->is_stop_grad()
                && !v->flag(VarFlags::_requires_grad_disabled));
    };
    GradScratchLease scratch_lease;
    auto& scratch = *scratch_lease;
    auto& saved_state_ops = scratch.saved_state_ops;
    saved_state_ops.clear();
    // Forward reachability from targets along differentiable edges only:
    // skip control-only dependencies, stopped producers (e.g. detach()),
    // frozen intermediates, and user-stopped vars, while still traversing
    // vars marked `_graph_freed` so a second backward reports the release.
    auto can_traverse_forward = [](Node* node) -> bool {
        if (node->is_var()) {
            Var* v = node->var();
            if (v->flag(VarFlags::_requires_grad_disabled))
                return false;
            if (v->is_stop_grad() && !v->flag(VarFlags::_graph_freed))
                return false;
            return true;
        }
        return !node->is_stop_grad();
    };
    // successors of targets
    auto& ts = scratch.ts;
    auto& gnodes = scratch.gnodes;
    auto& sorted = scratch.sorted;
    Node* released = nullptr;

    auto collect_grad_subgraph = [&]() {
        released = nullptr;
        ts.assign(targets.begin(), targets.end());
        LOGvv << "Size of successors:" << ts.size();
        gnodes.clear();
        vector<Node*> boundary_seeds;
        unordered_set<int64> reachable_var_ids;
        bool reachable_ids_built = false;
        auto is_released_for_targets = [&](Var* v) -> bool {
            if (!is_released_var(v)) return false;
            if (!reachable_ids_built) {
                reachable_var_ids.reserve(ts.size() * 2 + 1);
                for (Node* n : ts) {
                    if (n && n->is_var()) reachable_var_ids.insert(n->var()->id);
                }
                reachable_ids_built = true;
            }
            return released_var_intersects_reachable(v, reachable_var_ids);
        };
        {
            // Single TraversalQueueMarks replaces both TraversalEpochs and
            // `NodeIndex successors`: queued stamp = forward-reachable from
            // targets, expanded stamp = also backward-reachable from loss.
            TraversalQueueMarks marks("grad_bfs");
            size_t i = 0;
            for (Node* node : ts) marks.mark_queued(node);
            while (i < ts.size()) {
                Node* node = ts[i++];
                if (!can_traverse_forward(node))
                    continue;
                for (auto& o : node->_outputs) {
                    if (o.index < 0)
                        continue;
                    if (!is_requires_grad_disabled_edge(node, o.node)
                            && !marks.contains(o.node)
                            && can_traverse_forward(o.node)) {
                        marks.mark_queued(o.node);
                        ts.push_back(o.node);
                    }
                }
            }
            if (is_released_for_targets(loss))
                released = loss;
            gnodes.reserve(ts.size());
            if (marks.contains(loss)) {
                marks.mark_expanded(loss);
                gnodes.push_back(loss);
            }
            size_t bi = 0;
            while (bi < gnodes.size()) {
                Node* node = gnodes[bi++];
                for (auto& in : node->_inputs) {
                    if (in.is_control())
                        continue;
                    Node* next = in.node;
                    if (is_requires_grad_disabled_edge(next, node)
                            || marks.expanded(next))
                        continue;
                    if (!marks.contains(next)) {
                        // A differentiable predecessor outside `marks` can still
                        // belong to a released branch (e.g. `z = y + x.sum()`
                        // after `y.backward()`). Check it against target
                        // provenance without breaking unrelated target pruning.
                        if (next->is_var()) {
                            Var* nv = next->var();
                            if (is_released_for_targets(nv)) {
                                released = next;
                            } else if (!nv->is_stop_grad()
                                    && !nv->flag(VarFlags::_requires_grad_disabled)
                                    && nv->input() && !nv->input()->is_stop_grad()) {
                                boundary_seeds.push_back(next);
                            }
                        } else if (!next->op()->is_stop_grad()) {
                            if (next->op()->saved_state_released)
                                released = next;
                            else
                                boundary_seeds.push_back(next);
                        }
                        continue;
                    }
                    if (next->is_var() && is_released_for_targets(next->var()))
                        released = next;
                    else if (!next->is_var() && next->op()->saved_state_released)
                        released = next;
                    if (next->is_stop_grad()
                            || (next->is_var()
                                && next->var()->flag(VarFlags::_requires_grad_disabled)))
                        continue;
                    marks.mark_expanded(next);
                    gnodes.push_back(next);
                }
            }
        }
        if (!released && (gnodes.empty() || !boundary_seeds.empty())) {
            // Walk backward from `loss` (when unreachable from targets) or
            // unmarked differentiable boundary inputs (e.g. `z = y*3 + x.sum()`
            // after `y.backward()`) and reject only branches whose consumed
            // target provenance intersects the current `targets`.
            TraversalQueueMarks bmarks("grad_released_check");
            vector<Node*> bq;
            if (gnodes.empty()) {
                bq.push_back(loss);
                bmarks.mark_queued(loss);
            } else {
                for (Node* seed : boundary_seeds) {
                    if (!bmarks.contains(seed)) {
                        bmarks.mark_queued(seed);
                        bq.push_back(seed);
                    }
                }
            }
            for (size_t qi = 0; qi < bq.size() && !released; ++qi) {
                Node* cur = bq[qi];
                for (auto& in : cur->_inputs) {
                    if (in.is_control())
                        continue;
                    Node* next = in.node;
                    if (is_requires_grad_disabled_edge(next, cur)
                            || bmarks.contains(next))
                        continue;
                    if (next->is_var()) {
                        Var* nv = next->var();
                        if (is_released_for_targets(nv)) {
                            released = next;
                            break;
                        }
                        if (nv->is_stop_grad()
                                || nv->flag(VarFlags::_requires_grad_disabled))
                            continue;
                    } else {
                        Op* nop = next->op();
                        if (nop->saved_state_released && gnodes.empty()) {
                            released = next;
                            break;
                        }
                        if (nop->is_stop_grad())
                            continue;
                    }
                    bmarks.mark_queued(next);
                    bq.push_back(next);
                }
            }
        }
        if (released)
            USER_ERROR << "Trying to backward through the graph a second time. This"
                << "backward graph was released by an earlier backward with"
                << "retain_graph=False and cannot be walked again; continuing would"
                << "silently produce zero gradients. Pass retain_graph=True to the"
                << "first backward if you need to backward through the same graph"
                << "twice, or rebuild the forward pass. Released node:" << released;
        LOGvv << "Size of grad nodes:" << gnodes.size();
        sorted.clear();
        toplogical_sort_backward(gnodes, sorted, scratch.topo_deps, [](Node*){});
    };

    collect_grad_subgraph();

    // Resolve dynamic-shape producers ahead of backward construction ONLY when
    // an op in the differentiated subgraph builds a shape-dependent VJP (e.g.
    // dynamic broadcast reduction axes, setitem value-gradient reduction, or
    // reshape target shapes). Re-collect the subgraph after resolution because
    // `run_sync` (graph_optimize / BroadcastToOp dropping `y`) may retire nodes.
    // Purely shape-agnostic dynamic chains (like `(x[x>0]**2).sum()` or
    // `x[x>0].mean()`) stay completely lazy.
    bool resolved_any_dynamic = false;
    unique_ptr<unordered_set<Op*>> visited_grad_dyn_ops;
    for (;;) {
        vector<VarPtr> dyn_hold;
        vector<Var*> dyn_roots;
        for (Node* node : sorted) {
            if (node->is_var()) continue;
            Op* op = node->op();
            if (PREDICT_BRANCH_NOT_TAKEN(op->needs_concrete_shapes_for_grad())) {
                if (!visited_grad_dyn_ops)
                    visited_grad_dyn_ops.reset(new unordered_set<Op*>());
                if (!visited_grad_dyn_ops->insert(op).second) continue;
                for (Var* out : op->outputs())
                    if (out && !out->is_finished()) {
                        dyn_hold.emplace_back(out);
                        dyn_roots.push_back(out);
                    }
            }
        }
        if (dyn_roots.empty()) break;
        // Retain every unfinished Var in the differentiated subgraph before
        // prerequisite resolution so failure recovery can propagate
        // `_execution_failed` to downstream nodes (like `loss`) without ever
        // dereferencing raw `Node*` pointers retired during `run_sync`.
        vector<VarPtr> subgraph_vars;
        subgraph_vars.reserve(sorted.size());
        for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
            Node* node = *it;
            if (node->is_var() && !node->var()->is_finished())
                subgraph_vars.emplace_back(node->var());
        }
        try {
            resolve_dynamic_inputs(runtime_executor(), dyn_roots);
        } catch (...) {
            unordered_set<Var*> failed_vars;
            for (auto& vp : subgraph_vars) {
                if (vp.ptr && vp.ptr->flag(VarFlags::_execution_failed))
                    failed_vars.insert(vp.ptr);
            }
            if (failed_vars.empty()) {
                for (auto& vp : dyn_hold) {
                    if (vp.ptr && !vp.ptr->is_finished()) {
                        vp.ptr->set_flag(VarFlags::_execution_failed);
                        failed_vars.insert(vp.ptr);
                    }
                }
            }
            bool progress = true;
            while (progress) {
                progress = false;
                for (auto& vp : subgraph_vars) {
                    Var* v = vp.ptr;
                    if (!v || v->is_finished() || failed_vars.count(v)) continue;
                    Op* prod = v->input();
                    if (!prod) continue;
                    bool dep_failed = false;
                    for (Var* in : prod->inputs()) {
                        if (failed_vars.count(in) || in->flag(VarFlags::_execution_failed)) {
                            dep_failed = true;
                            break;
                        }
                    }
                    if (dep_failed) {
                        v->set_flag(VarFlags::_execution_failed);
                        failed_vars.insert(v);
                        progress = true;
                    }
                }
            }
            throw;
        }
        resolved_any_dynamic = true;
        collect_grad_subgraph();
    }
    if (resolved_any_dynamic) {
        // Forward-propagate concrete shapes along the fresh backward subgraph
        // so downstream ops and gradient shape checks observe exact extents.
        // Share executor.cc's failure-marking helper so a gradient-time
        // infer_shape() error taints failing outputs & downstream loss vars
        // and lets subsequent sync_all() / unrelated work recover cleanly.
        vector<Op*> forward_ops;
        forward_ops.reserve(sorted.size());
        for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
            Node* node = *it;
            if (!node->is_var()) forward_ops.push_back(node->op());
        }
        for (size_t idx = 0; idx < forward_ops.size(); ++idx) {
            Op* op = forward_ops[idx];
            if (op->is_finished() || op->flag(OpFlags::_no_input_storage)) continue;
            bool has_dyn_in = false;
            for (Var* in : op->inputs()) {
                if (in->has_dynamic_shape() || in->has_unresolved_storage_layout()) {
                    has_dyn_in = true;
                    break;
                }
            }
            if (has_dyn_in) continue;
            bool need_reinfer = op->needs_shape_reinfer();
            if (!need_reinfer) {
                for (Var* out : op->outputs()) {
                    if (out->has_dynamic_shape()) { need_reinfer = true; break; }
                }
            }
            if (need_reinfer)
                infer_shape_or_mark_failed(op, forward_ops, idx);
        }
    }
    size_t n_vars = 0;
    for (Node* node : sorted)
        if (node->is_var()) ++n_vars;
    const size_t n_ops = sorted.size() - n_vars;
    // `grad_nodes` is queried only on Ops (never Vars); sizing `grad_nodes` for
    // `n_ops` and `gvar_index` for `n_vars` halves both hash tables and fuses
    // their population into a single pass over `sorted`.
    auto& grad_nodes = scratch.grad_nodes;
    grad_nodes.reset(n_ops);
    auto& gvars = scratch.gvars;
    gvars.clear();
    gvars.reserve(n_vars);
    // Position of each gradient var in `gvars`. This used to be written into
    // Node::custom_data, the per-node int the executor keeps *its* op and var
    // indices in -- and building the backward ops below re-enters run_sync
    // (Op::init does, for a vary-shape op), so the two numberings were live at
    // the same time on the same nodes.
    auto& gvar_index = scratch.gvar_index;
    gvar_index.reset(n_vars);
    for (Node* node : sorted) {
        if (node->is_var()) {
            Var* v = node->var();
            gvar_index[v] = (int32)gvars.size();
            gvars.push_back(v);
        } else {
            grad_nodes[node] = 1;
        }
    }
    LOGvv << "Size of grad vars:" << gvars.size();
    
    vector<VarPtr> grads(gvars.size());
    // Release all `grads` VarPtrs under a single `GraphMutationMutex` +
    // `SetupFreeBuffer` while consuming each slot immediately before processing
    // it so an exception mid-loop preserves ownership of every remaining entry
    // and never leaks or double-releases.
    struct GradVecBatchRelease {
        vector<VarPtr>& vec;
        bool completed = false;
        explicit GradVecBatchRelease(vector<VarPtr>& v) noexcept : vec(v) {}
        void release_locked() {
            for (auto& vp : vec) {
                Var* v = vp.ptr;
                if (!v) continue;
                vp.ptr = nullptr;
                release_both_liveness_batch_locked(&v, 1);
            }
            completed = true;
        }
        ~GradVecBatchRelease() noexcept {
            if (completed) return;
            bool any = false;
            for (const auto& vp : vec) {
                if (vp.ptr) { any = true; break; }
            }
            if (!any) return;
            try {
                SetupFreeBuffer setup_free_buffer;
                std::lock_guard<GraphMutationMutex> gm_guard(graph_mutation_mutex());
                for (auto& vp : vec) {
                    Var* v = vp.ptr;
                    if (!v) continue;
                    vp.ptr = nullptr;
                    try {
                        release_both_liveness_batch_locked(&v, 1);
                    } catch (const std::exception& e) {
                        LOGe << "error while batch-releasing grad VarPtr: " << e.what();
                    } catch (...) {
                        LOGe << "unknown error while batch-releasing grad VarPtr";
                    }
                }
                completed = true;
            } catch (const std::exception& e) {
                LOGe << "error while setting up batch release for grad VarPtrs: " << e.what();
            } catch (...) {
                LOGe << "unknown error while setting up batch release for grad VarPtrs";
            }
        }
    } grads_batch_release(grads);
    auto& target_id = scratch.target_id;
    target_id.resize(targets.size());
    auto& is_target = scratch.is_target;
    is_target.assign(gvars.size(), 0);
    unique_ptr<unordered_map<Var*, VarPtr>> observed_target_grads;
    for (int i=0; i<targets.size(); i++) {
        Var* var = targets[i];
        // Traversal follows the input-edge snapshot taken by each consumer.
        // Disabling an alias's own accumulator after an old consumer was
        // recorded must not erase that consumer's existing edge. A direct
        // unrecorded backward root still has no accumulator to seed.
        int tid = (var != loss || !var->flag(VarFlags::_unrecorded_view))
            ? gvar_index.get(var) : -1;
        target_id[i] = tid;
        if (tid >= 0) is_target[tid] = true;
    }

    {
    ActiveGradTargetScope active_target_scope(&gvars, &gvar_index, &is_target);

    if (grads.size()) {
        grads[0] = make_number(1.f, loss);
        assign_attrs(grads[0].ptr, loss);
        auto producer = backward_grad_fn(loss);
        if (PREDICT_BRANCH_NOT_TAKEN(bool(loss->grad_hook))) {
            if (is_target[0] && producer && grad_nodes.has(producer)) {
                if (!observed_target_grads)
                    observed_target_grads.reset(new unordered_map<Var*, VarPtr>());
                (*observed_target_grads)[loss] = grads[0].ptr;
            }
            if (!loss->flag(VarFlags::_unrecorded_view) && grads[0])
                run_hook(loss, grads[0]);
        }
    }

    auto& consumed_grouped_ops = scratch.consumed_grouped_ops;
    bool has_consumed_grouped_ops = false;

    auto& single_slice_info = scratch.single_slice_info;
    bool any_single_slice = false;
    auto& outgoing = scratch.outgoing;
    auto& snapshot_outputs = scratch.snapshot_outputs;
    auto& snapshot_input_grad_ids = scratch.snapshot_input_grad_ids;
    auto& batched = scratch.batched;
    auto& cands = scratch.cands;

    // Snapshot one var's outgoing structure immediately before consuming it.
    // Grad construction may append new consumers to this same list, or add
    // outputs to an upstream op that has not been visited yet.
    std::unordered_map<Op*, std::vector<VarPtr>> hooked_op_dins;
    auto run_hooked_ordinary_op = [&](const auto& snapshot, bool& has_hook_out) -> VarPtr {
        Op* op = snapshot.op;
        has_hook_out = false;
        if (PREDICT_BRANCH_NOT_TAKEN(autograd_node_hooks_active_count.load(std::memory_order_relaxed) != 0)) {
            auto cached = hooked_op_dins.find(op);
            if (cached != hooked_op_dins.end()) {
                has_hook_out = true;
                int slot = snapshot.input_index;
                if (slot >= 0 && static_cast<size_t>(slot) < cached->second.size())
                    return cached->second[slot];
                return nullptr;
            }
            if (op_has_registered_node_hook(op->id)) {
                has_hook_out = true;
                int n_o = static_cast<int>(snapshot.out_size);
                vector<VarPtr> owned_douts(n_o);
                vector<Var*> eff_douts(n_o, nullptr);
                bool any_dout = false;
                for (int oi = 0; oi < n_o; ++oi) {
                    int oid = snapshot_outputs[snapshot.out_begin + oi].second;
                    if (oid >= 0 && grads[oid]) {
                        eff_douts[oi] = grads[oid].ptr;
                        any_dout = true;
                    }
                }
                int n_i = static_cast<int>(op->_inputs.size());
                vector<VarPtr> all_dins(n_i);
                if (!any_dout) {
                    hooked_op_dins.emplace(op, move(all_dins));
                    return nullptr;
                }
                ScopedPyObj py_go(wrap_grad_var_tuple(eff_douts.data(), n_o));
                if (g_node_prehook_runner) {
                    ScopedPyObj py_id(PyLong_FromLongLong(static_cast<long long>(op->id)));
                    ScopedPyObj pre_res(PyObject_CallFunctionObjArgs(
                        g_node_prehook_runner, py_id.obj, py_go.obj, nullptr));
                    if (!pre_res.obj) throw std::runtime_error("node prehook failed");
                    if (pre_res.obj != Py_None) {
                        require_hook_contract(PyTuple_Check(pre_res.obj) && PyTuple_GET_SIZE(pre_res.obj) == n_o, "node prehook must return a tuple matching grad_outputs length");
                        for (int oi = 0; oi < n_o; ++oi) {
                            PyObject* item = PyTuple_GET_ITEM(pre_res.obj, oi);
                            if (item == Py_None) {
                                eff_douts[oi] = nullptr;
                            } else {
                                require_hook_contract(PyObject_TypeCheck(item, &PyjtVarHolder.ht_type), "node prehook grad_output must be Tensor or None");
                                Var* rep = GET_RAW_PTR(VarHolder, item)->var;
                                owned_douts[oi] = rep;
                                eff_douts[oi] = rep;
                            }
                        }
                        py_go.reset(wrap_grad_var_tuple(eff_douts.data(), n_o));
                    }
                }
                vector<int> exposed_slots;
                vector<Var*> exposed_ptrs;
                int in_idx = 0;
                for (auto it = op->_inputs.begin(); it != op->_inputs.end(); ++it, ++in_idx) {
                    if (it->is_control()) continue;
                    Var* in_var = it->node->var();
                    if (!in_var || is_python_number_var(in_var)) continue;
                    const bool disabled = !requires_grad(in_var)
                        || (is_requires_grad_disabled_edge(in_var, op)
                            && !lookup_unrecorded_view_edge(in_var, op));
                    VarPtr acc_din;
                    if (!disabled) {
                        for (int oi = 0; oi < n_o; ++oi) {
                            if (!eff_douts[oi]) continue;
                            Var* out_var = snapshot_outputs[snapshot.out_begin + oi].first;
                            bool read_saved = false;
                            VarPtr piece = make_grad(op, out_var, eff_douts[oi], in_var, in_idx, &read_saved);
                            if (read_saved) saved_state_ops.push_back(op);
                            piece = normalize_recorded_gradient(in_var, move(piece));
                            if (piece) {
                                if (acc_din) {
                                    acc_din = make_binary(acc_din, piece, ns_add);
                                    assign_attrs(acc_din.ptr, in_var);
                                } else {
                                    acc_din = move(piece);
                                }
                            }
                        }
                    }
                    all_dins[in_idx] = move(acc_din);
                    exposed_slots.push_back(in_idx);
                    exposed_ptrs.push_back(all_dins[in_idx].ptr);
                }
                if (g_node_posthook_runner) {
                    ScopedPyObj py_gi(wrap_grad_var_tuple(
                        exposed_ptrs.data(), static_cast<int>(exposed_ptrs.size())));
                    ScopedPyObj py_id(PyLong_FromLongLong(static_cast<long long>(op->id)));
                    ScopedPyObj post_res(PyObject_CallFunctionObjArgs(
                        g_node_posthook_runner, py_id.obj, py_gi.obj, py_go.obj, nullptr));
                    if (!post_res.obj) throw std::runtime_error("node hook failed");
                    if (post_res.obj != Py_None) {
                        require_hook_contract(PyTuple_Check(post_res.obj) && PyTuple_GET_SIZE(post_res.obj) == static_cast<Py_ssize_t>(exposed_slots.size()), "node hook must return a tuple matching grad_inputs length");
                        for (size_t k_idx = 0; k_idx < exposed_slots.size(); ++k_idx) {
                            PyObject* item = PyTuple_GET_ITEM(post_res.obj, static_cast<Py_ssize_t>(k_idx));
                            int target_slot = exposed_slots[k_idx];
                            require_hook_contract(exposed_ptrs[k_idx] || item == Py_None,
                                "can't replace a None gradient with a non-None value");
                            if (item == Py_None) {
                                all_dins[target_slot] = nullptr;
                            } else {
                                require_hook_contract(PyObject_TypeCheck(item, &PyjtVarHolder.ht_type), "node hook grad_input must be Tensor or None");
                                all_dins[target_slot] = GET_RAW_PTR(VarHolder, item)->var;
                            }
                        }
                    }
                }
                int slot = snapshot.input_index;
                VarPtr ret = (slot >= 0 && static_cast<size_t>(slot) < all_dins.size())
                    ? all_dins[slot] : VarPtr(nullptr);
                hooked_op_dins.emplace(op, move(all_dins));
                return ret;
            }
        }
        return nullptr;
    };

    for (int i=1; i<gvars.size(); i++) {
        Var* var = gvars[i];
        outgoing.clear();
        snapshot_outputs.clear();
        snapshot_input_grad_ids.clear();
        for (auto it : var->outputs_with_index()) {
            Op* op = it.op;
            if (!grad_nodes.has(op)) continue;
            if (is_requires_grad_disabled_edge(var, op)) continue;
            const bool is_grouped = op->flag(OpFlags::_grads);
            if (is_grouped && has_consumed_grouped_ops && consumed_grouped_ops.has(op))
                continue;

            const size_t ob = snapshot_outputs.size();
            for (Var* out : op->outputs())
                snapshot_outputs.emplace_back(out, gvar_index.get(out));
            const size_t osz = snapshot_outputs.size() - ob;

            const size_t ib = snapshot_input_grad_ids.size();
            if (is_grouped) {
                if (!has_consumed_grouped_ops) {
                    consumed_grouped_ops.reset(sorted.size() - gvars.size());
                    has_consumed_grouped_ops = true;
                }
                consumed_grouped_ops[op] = 1;
                for (Var* in : op->inputs())
                    snapshot_input_grad_ids.push_back(
                        is_requires_grad_disabled_edge(in, op) ? -1 : gvar_index.get(in));
            }
            const size_t isz = snapshot_input_grad_ids.size() - ib;
            outgoing.push_back({op, it.index, ob, osz, ib, isz});
        }

        auto& grad = grads[i];
        #ifdef PREVENT_LARGE_FUSED_OP
        int gsum = 0;
        #endif
        // Many one-element slices of one var (a circuit reading its parameters
        // one gate at a time): their gradients are stacked into one vector and
        // added in a single scatter, rather than one setitem each.
        bool any_batched = false;
        auto mark_batched = [&](int idx) {
            if (!any_batched) {
                batched.assign(outgoing.size(), 0);
                any_batched = true;
            }
            batched[idx] = 1;
        };
        // Grouping bypasses each slice node's VJP. Leave observed nodes
        // on the ordinary path so their pre/post hooks see the original edges.
        const bool group_slices = !autograd_node_hooks_active_count.load(std::memory_order_relaxed);
        if (group_slices && batch_slice_grads > 0 && (int)outgoing.size() >= batch_slice_grads
                && !var->recorded_gradient_shape
                && var->dtype() != ns_bool) {
            vector<int64> offsets;
            vector<int> members;
            for (uint k = 0; k < outgoing.size(); k++) {
                const auto& snapshot = outgoing[k];
                Op* op = snapshot.op;
                if (snapshot.input_index != 0 || !op->is_op(op_ids::getitem())
                        || op->flag(OpFlags::_grads) || snapshot.out_size != 1)
                    continue;
                int id = snapshot_outputs[snapshot.out_begin].second;
                if (id < 0 || !grads[id] || grads[id]->num != 1) continue;
                int64 offset = constant_element_offset(static_cast<GetitemOp*>(op), var);
                if (offset < 0) continue;
                offsets.push_back(offset);
                members.push_back(k);
            }
            if ((int)members.size() >= batch_slice_grads) {
                Op* first = outgoing[members[0]].op;
                const auto req_backend = first->requested_backend();
                const auto graph_place = first->graph_placement();
                const auto f32_prec = first->float32_precision;
                const auto amp_bits = first->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits);
                bool uniform_meta = true;
                for (size_t j = 1; j < members.size(); ++j) {
                    Op* oj = outgoing[members[j]].op;
                    if (oj->requested_backend() != req_backend
                            || oj->graph_placement() != graph_place
                            || oj->float32_precision != f32_prec
                            || oj->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits) != amp_bits) {
                        uniform_meta = false;
                        break;
                    }
                }
                if (uniform_meta) {
                    TraceGradGuard trace_guard(first);
                    AmpGradGuard agg(first);
                    ExecutionBackendScope backend_scope(req_backend);
                    Float32PrecisionScope precision_scope(f32_prec);
                    LaunchOriginScope origin_scope(first->launch_origin);
                    BackwardStorageReadScope storage_reads(first);
                    vector<VarPtr> owned;
                    vector<Var*> values;
                    for (int k : members) {
                        VarPtr value = grads[snapshot_outputs[outgoing[k].out_begin].second];
                        if (value->dtype() != var->dtype()) value = make_unary(value, var->dtype());
                        values.push_back(value.ptr);
                        owned.push_back(move(value));
                    }
                    auto stacked = make_stack_scalars(move(values));
                    VarPtr index;
                    {
                        // Construct scatter indices on the differentiated tensor's
                        // own placement/device rather than the ambient device.
                        TensorPlacement idx_placement = var->placement;
                        TensorPlacementScope idx_scope(idx_placement);
                        if (var->num <= std::numeric_limits<int32>::max()) {
                            vector<int32> narrow(offsets.begin(), offsets.end());
                            index = make_array(narrow.data(), {(int64)narrow.size()}, ns_int32);
                        } else {
                            index = make_array(offsets.data(), {(int64)offsets.size()}, ns_int64);
                        }
                        if (!var->placement.explicit_backend && var->device_id >= 0)
                            index->device_id = var->device_id;
                    }
                    VarPtr acc = grad ? move(grad) : make_number(0, var);
                    VarSlices vs(1);
                    vs.slices[0].set_var(index.ptr);
                    auto flat = make_setitem(make_reshape(acc, {var->num}), move(vs), stacked, ns_add);
                    grad = make_reshape(flat, var->shape);
                    check_backward_storage_read(grad.ptr);
                    if (var->loop_options) grad->loop_options = var->loop_options;
                    assign_attrs(grad.ptr, var);
                    for (int k : members) mark_batched(k);
                }
            }
        }
        // Complete, pairwise-disjoint single-axis slice partition — either direct
        // `getitem` consumers (e.g. MoE `w[0..E-1]`, RoPE `x[..., :h]` / `x[..., h:]`)
        // or through identical-shape `reshape -> getitem` consumers (e.g. fused
        // QKV views unwrapped into separate `reshape` nodes before SDPA): avoid
        // allocating zero-filled buffers and running N additive `setitem` kernels.
        if (group_slices && !grad && outgoing.size() == 1 && !any_batched
                && !var->grad_hook && !var->recorded_gradient_shape
                && !var->flag(VarFlags::_unrecorded_view)
                && var->dtype() != ns_bool && var->num > 0) {
            const auto& sn = outgoing[0];
            Op* op = sn.op;
            if (sn.input_index == 0 && op->is_op(op_ids::getitem())
                    && !op->flag(OpFlags::_grads) && sn.out_size == 1) {
                int oid = snapshot_outputs[sn.out_begin].second;
                SingleAxisSlice sl;
                if (oid >= 0 && grads[oid] && grads[oid]->num > 0
                        && extract_single_axis_slice(static_cast<GetitemOp*>(op), var, sl)
                        && slice_grad_matches_shape(grads[oid].ptr, var->shape, sl)) {
                    if (!any_single_slice) {
                        single_slice_info.assign(gvars.size(), SingleSliceGradInfo{});
                        any_single_slice = true;
                    }
                    single_slice_info[i] = {true, sl, grads[oid].ptr, op};
                }
            }
        }
        if (group_slices && outgoing.size() >= 2 && !var->recorded_gradient_shape
                && var->dtype() != ns_bool && var->num > 0) {
            cands.clear();
            for (uint k = 0; k < outgoing.size(); ++k) {
                if (any_batched && batched[k]) continue;
                const auto& snapshot = outgoing[k];
                Op* op = snapshot.op;
                if (snapshot.input_index != 0 || op->flag(OpFlags::_grads)
                        || snapshot.out_size != 1)
                    continue;
                int id = snapshot_outputs[snapshot.out_begin].second;
                if (id < 0) continue;
                if (op->is_op(op_ids::getitem())) {
                    if (!grads[id] || grads[id]->num <= 0) continue;
                    SingleAxisSlice sl;
                    if (!extract_single_axis_slice(static_cast<GetitemOp*>(op), var, sl))
                        continue;
                    if (!slice_grad_matches_shape(grads[id].ptr, var->shape, sl))
                        continue;
                    cands.push_back({(int)k, sl, grads[id].ptr, op, var->shape, false});
                } else if (any_single_slice && single_slice_info[id].valid) {
                    static const OpId id_reshape = get_op_id("reshape");
                    if (!op->is_op(id_reshape)) continue;
                    Var* r = snapshot_outputs[snapshot.out_begin].first;
                    const auto& info = single_slice_info[id];
                    if (r->dtype() == var->dtype() && r->num == var->num
                            && op->requested_backend() == info.slice_op->requested_backend()
                            && op->graph_placement() == info.slice_op->graph_placement()
                            && op->float32_precision == info.slice_op->float32_precision
                            && op->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits)
                                == info.slice_op->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits)) {
                        cands.push_back({(int)k, info.sl, info.dout, info.slice_op, r->shape, true});
                    }
                }
            }
            if (cands.size() >= 2) {
                // Partition candidates by (via_reshape, target_shape, axis).
                // Each equivalence class is visited at most once so rejected
                // incomplete/non-uniform groups do not trigger O(K^2 log K)
                // rescans and resorts.
                vector<char> cand_visited(cands.size(), 0);
                for (size_t seed = 0; seed < cands.size(); ++seed) {
                    if (cand_visited[seed]) continue;
                    const NanoVector& tshape = cands[seed].target_shape;
                    const int axis = cands[seed].sl.axis;
                    const bool via_reshape = cands[seed].via_reshape;
                    const int nd = (int)tshape.size();
                    vector<size_t> group_idx;
                    for (size_t j = seed; j < cands.size(); ++j) {
                        if (cand_visited[j]) continue;
                        if (cands[j].via_reshape == via_reshape
                                && cands[j].sl.axis == axis
                                && cands[j].target_shape == tshape) {
                            group_idx.push_back(j);
                        }
                    }
                    for (size_t gi : group_idx) cand_visited[gi] = 1;
                    if (group_idx.size() < 2) continue;
                    vector<PartitionPiece> group;
                    group.reserve(group_idx.size());
                    for (size_t gi : group_idx) group.push_back(cands[gi]);
                    std::sort(group.begin(), group.end(),
                              [](const PartitionPiece& a, const PartitionPiece& b) {
                                  if (a.sl.begin != b.sl.begin) return a.sl.begin < b.sl.begin;
                                  return a.sl.end < b.sl.end;
                              });
                    bool complete = (group[0].sl.begin == 0
                                     && group.back().sl.end == tshape[axis]);
                    for (size_t j = 1; complete && j < group.size(); ++j) {
                        if (group[j].sl.begin != group[j - 1].sl.end) complete = false;
                    }
                    if (!complete) continue;
                    Op* first = group[0].meta_op;
                    const auto req_backend = first->requested_backend();
                    const auto graph_place = first->graph_placement();
                    const auto f32_prec = first->float32_precision;
                    const auto amp_bits = first->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits);
                    bool uniform_meta = true;
                    for (size_t j = 1; j < group.size(); ++j) {
                        Op* oj = group[j].meta_op;
                        if (oj->requested_backend() != req_backend
                                || oj->graph_placement() != graph_place
                                || oj->float32_precision != f32_prec
                                || oj->flag(OpFlags::_prefer_32, OpFlags::_amp_nbits) != amp_bits) {
                            uniform_meta = false;
                            break;
                        }
                    }
                    if (!uniform_meta) continue;

                    TraceGradGuard trace_guard(first);
                    AmpGradGuard agg(first);
                    ExecutionBackendScope backend_scope(req_backend);
                    TensorPlacementScope placement_scope(first->graph_placement());
                    Float32PrecisionScope precision_scope(f32_prec);
                    LaunchOriginScope origin_scope(first->launch_origin);
                    BackwardStorageReadScope storage_reads(first);

                    vector<VarPtr> owned;
                    owned.reserve(group.size());
                    for (const auto& p : group) {
                        VarPtr v = p.raw_grad;
                        if (v->dtype() != var->dtype()) v = make_unary(v, var->dtype());
                        owned.push_back(move(v));
                    }

                    // Fast path A: axis == 0 with direct-to-output aliasing via
                    // `make_empty` + `setitem(..., ns_void)` -> `setitem_inplace`
                    // aliases each producer straight into the output slice (0 kernels).
                    bool can_zero_copy_axis0 = (axis == 0 && !grad);
                    if (can_zero_copy_axis0) {
                        int64 inner_elems = var->num / tshape[0];
                        unordered_set<Op*> seen_producers;
                        for (size_t j = 0; j < group.size(); ++j) {
                            Var* vj = owned[j].ptr;
                            Op* prod = vj->input();
                            if (vj->is_finished() || vj->is_sharing() || vj->allocator
                                    || vj->mem_ptr || !vj->_outputs.empty()
                                    || !vj->is_contiguous() || !prod
                                    || prod->flag(OpFlags::_custom_flag)
                                    || prod->is_storage_view()
                                    || prod->outputs().size() != 1
                                    || !seen_producers.insert(prod).second
                                    || vj->num != (group[j].sl.end - group[j].sl.begin) * inner_elems) {
                                can_zero_copy_axis0 = false;
                                break;
                            }
                        }
                    }

                    VarPtr combined;
                    if (can_zero_copy_axis0) {
                        // Emit in ascending producer Var::id order so `setitem_inplace`
                        // control dependencies always point forward in creation order.
                        vector<size_t> order(group.size());
                        for (size_t j = 0; j < group.size(); ++j) order[j] = j;
                        std::sort(order.begin(), order.end(),
                                  [&](size_t a, size_t b) {
                                      return owned[a]->id < owned[b]->id;
                                  });
                        VarPtr acc = var->is_meta
                            ? make_meta_empty_var(tshape.to_vector(), var->dtype())
                            : make_empty(tshape, var->dtype());
                        if (!var->is_meta && !acc->placement.explicit_backend
                                && !var->placement.explicit_backend && var->device_id >= 0)
                            acc->device_id = var->device_id;
                        for (size_t idx : order) {
                            const auto& sl = group[idx].sl;
                            VarSlices vs(1);
                            if (sl.is_int)
                                vs.slices[0].set_int(sl.begin);
                            else {
                                vs.slices[0].slice.start = sl.begin;
                                vs.slices[0].slice.stop = sl.end;
                                vs.slices[0].slice.step = 1;
                                vs.slices[0].slice.mask = 0;
                            }
                            acc = make_setitem(acc, move(vs), owned[idx], ns_void);
                        }
                        combined = move(acc);
                    } else if (!var->is_meta && group.size() <= 32
                               && req_backend == accelerator_backend_id()
                               && ((req_backend == BackendId::Cuda && has_op("fast_cat_n"))
                                   || (req_backend == BackendId::Acl && !current_grad_create_graph()
                                       && nd <= 8 && (var->dtype() == ns_float32 || var->dtype() == ns_float16
                                                      || var->dtype() == ns_bfloat16)
                                       && has_op("mapped_concat")))) {
                        bool same_backend = true;
                        for (size_t j = 0; j < group.size(); ++j) {
                            Var* vj = owned[j].ptr;
                            if (vj->placement.explicit_backend
                                    && vj->placement.device.backend != req_backend) {
                                same_backend = false;
                                break;
                            }
                        }
                        if (same_backend) {
                            vector<VarPtr> reshaped;
                            reshaped.reserve(group.size());
                            vector<Var*> raw_pieces;
                            raw_pieces.reserve(group.size());
                            for (size_t j = 0; j < group.size(); ++j) {
                                if (group[j].sl.is_int) {
                                    NanoVector pshape;
                                    for (int d = 0; d < nd; ++d)
                                        pshape.push_back(d == axis ? 1 : tshape[d]);
                                    reshaped.push_back(make_reshape(owned[j], pshape));
                                    raw_pieces.push_back(reshaped.back().ptr);
                                } else {
                                    raw_pieces.push_back(owned[j].ptr);
                                }
                            }
                            if (req_backend == BackendId::Acl) {
                                // The mapped Cat is inference-only. Scope no_grad
                                // to this first-order VJP, never a user hook or
                                // a differentiable (create_graph) backward.
                                struct NoGradScope {
                                    bool previous = runtime_flag_no_grad();
                                    NoGradScope() { runtime_flag_no_grad() = true; }
                                    ~NoGradScope() { runtime_flag_no_grad() = previous; }
                                } no_grad_scope;
                                static auto make_mapped_concat =
                                    op_constructor<VarPtr, vector<Var*>&&, int>("mapped_concat");
                                combined = make_mapped_concat(move(raw_pieces), axis);
                            } else {
                                static auto make_fast_cat_n =
                                    op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");
                                combined = make_fast_cat_n(move(raw_pieces), axis);
                            }
                        }
                    }

                    if (!combined) {
                        // General fallback (CPU / >32 pieces / mixed placement):
                        // skip zero-fill and additive read-modify-write via ns_void.
                        vector<size_t> order(group.size());
                        for (size_t j = 0; j < group.size(); ++j) order[j] = j;
                        std::sort(order.begin(), order.end(),
                                  [&](size_t a, size_t b) {
                                      return owned[a]->id < owned[b]->id;
                                  });
                        VarPtr acc = var->is_meta
                            ? make_meta_empty_var(tshape.to_vector(), var->dtype())
                            : make_empty(tshape, var->dtype());
                        if (!var->is_meta && !acc->placement.explicit_backend
                                && !var->placement.explicit_backend && var->device_id >= 0)
                            acc->device_id = var->device_id;
                        for (size_t idx : order) {
                            const auto& sl = group[idx].sl;
                            VarSlices vs(axis + 1);
                            for (int d = 0; d < axis; ++d) {
                                vs.slices[d].slice.start = 0;
                                vs.slices[d].slice.stop = 0;
                                vs.slices[d].slice.step = 1;
                                vs.slices[d].slice.mask = 7;
                            }
                            if (sl.is_int)
                                vs.slices[axis].set_int(sl.begin);
                            else {
                                vs.slices[axis].slice.start = sl.begin;
                                vs.slices[axis].slice.stop = sl.end;
                                vs.slices[axis].slice.step = 1;
                                vs.slices[axis].slice.mask = 0;
                            }
                            acc = make_setitem(acc, move(vs), owned[idx], ns_void);
                        }
                        combined = move(acc);
                    }

                    if (via_reshape && combined->shape != var->shape)
                        combined = make_reshape(combined, var->shape);
                    check_backward_storage_read(combined.ptr);
                    if (var->loop_options) combined->loop_options = var->loop_options;
                    assign_attrs(combined.ptr, var);
                    if (!grad)
                        grad = move(combined);
                    else {
                        grad = make_binary(grad, combined, ns_add);
                        assign_attrs(grad.ptr, var);
                    }
                    for (const auto& p : group) mark_batched(p.out_idx);
                }
            }
        }
        for (uint k = 0; k < outgoing.size(); k++) {
            if (any_batched && batched[k]) continue;
            const auto& snapshot = outgoing[k];
            Op* op = snapshot.op;
            int n_o = (int)snapshot.out_size;

            if (op->flag(OpFlags::_grads)) {
                int n_i = (int)snapshot.in_size;
                STACK_ALLOC(Var*, douts, n_o);
                STACK_ALLOC2(VarPtr, dins, n_i);
                bool has_any_dout = false;
                for (int oi=0; oi<n_o; oi++) {
                    int id = snapshot_outputs[snapshot.out_begin + oi].second;
                    if (id>=0) {
                        douts[oi] = grads[id];
                        if (douts[oi]) has_any_dout = true;
                    } else
                        douts[oi] = nullptr;
                }
                if (!has_any_dout) continue;
                const bool tapes_has_hook = PREDICT_BRANCH_NOT_TAKEN(
                    autograd_node_hooks_active_count.load(std::memory_order_relaxed) != 0)
                    && op_has_registered_node_hook(op->id);
                vector<VarPtr> owned_pre_douts;
                ScopedPyObj py_tapes_go;
                if (PREDICT_BRANCH_NOT_TAKEN(tapes_has_hook)) {
                    py_tapes_go.reset(wrap_grad_var_tuple(douts, n_o));
                    if (g_node_prehook_runner) {
                        ScopedPyObj py_id(PyLong_FromLongLong(static_cast<long long>(op->id)));
                        ScopedPyObj pre_res(PyObject_CallFunctionObjArgs(
                            g_node_prehook_runner, py_id.obj, py_tapes_go.obj, nullptr));
                        if (!pre_res.obj) throw std::runtime_error("node prehook failed");
                        if (pre_res.obj != Py_None) {
                            require_hook_contract(PyTuple_Check(pre_res.obj) && PyTuple_GET_SIZE(pre_res.obj) == n_o, "node prehook must return a tuple matching grad_outputs length");
                            owned_pre_douts.resize(n_o);
                            for (int oi = 0; oi < n_o; ++oi) {
                                PyObject* item = PyTuple_GET_ITEM(pre_res.obj, oi);
                                if (item == Py_None) douts[oi] = nullptr;
                                else {
                                    require_hook_contract(PyObject_TypeCheck(item, &PyjtVarHolder.ht_type), "node prehook grad_output must be Tensor or None");
                                    owned_pre_douts[oi] = GET_RAW_PTR(VarHolder, item)->var;
                                    douts[oi] = owned_pre_douts[oi].ptr;
                                }
                            }
                            py_tapes_go.reset(wrap_grad_var_tuple(douts, n_o));
                        }
                    }
                }
                TraceGradGuard trace_guard(op);
                {
                    AmpGradGuard agg(op);
                    Float32PrecisionScope precision_scope(op->float32_precision);
                    LaunchOriginScope origin_scope(op->launch_origin);
                    BackwardStorageReadScope storage_reads(op);
                    op->grads(douts, dins);
                    for (int j=0; j<n_i; ++j)
                        if (dins[j]) check_backward_storage_read(dins[j].ptr);
                    if (storage_reads.read_saved_var)
                        saved_state_ops.push_back(op);
                }
                if (PREDICT_BRANCH_NOT_TAKEN(tapes_has_hook) && g_node_posthook_runner) {
                    // Torch exposes the optional bias slot even when the
                    // native convolution has only two input edges.
                    const bool no_bias = n_i == 2 && std::strcmp(op->name(), "mapped_conv2d") == 0;
                    const int hook_arity = no_bias ? 3 : n_i;
                    vector<Var*> raw_din_ptrs(hook_arity, nullptr);
                    for (int j = 0; j < n_i; ++j) raw_din_ptrs[j] = dins[j].ptr;
                    ScopedPyObj py_gi(wrap_grad_var_tuple(raw_din_ptrs.data(), hook_arity));
                    ScopedPyObj py_id(PyLong_FromLongLong(static_cast<long long>(op->id)));
                    ScopedPyObj post_res(PyObject_CallFunctionObjArgs(
                        g_node_posthook_runner, py_id.obj, py_gi.obj, py_tapes_go.obj, nullptr));
                    if (!post_res.obj) throw std::runtime_error("node hook failed");
                    if (post_res.obj != Py_None) {
                        require_hook_contract(PyTuple_Check(post_res.obj) && PyTuple_GET_SIZE(post_res.obj) == hook_arity, "node hook must return a tuple matching grad_inputs length");
                        for (int j = 0; j < hook_arity; ++j) {
                            PyObject* item = PyTuple_GET_ITEM(post_res.obj, j);
                            require_hook_contract(raw_din_ptrs[j] || item == Py_None,
                                "can't replace a None gradient with a non-None value");
                            if (j >= n_i) continue; // Absent optional bias.
                            if (item == Py_None) dins[j] = nullptr;
                            else {
                                require_hook_contract(PyObject_TypeCheck(item, &PyjtVarHolder.ht_type), "node hook grad_input must be Tensor or None");
                                dins[j] = GET_RAW_PTR(VarHolder, item)->var;
                            }
                        }
                    }
                }
                for (int i=0; i<n_i; i++) {
                    int id = snapshot_input_grad_ids[snapshot.in_begin + i];
                    if (id>=0) {
                        auto din = normalize_recorded_gradient(gvars[id], move(dins[i]));
                        if (din) {
                            if (din->num>=0 && gvars[id]->num>0 && !gvars[id]->recorded_gradient_shape) {
                                if (din->shape != gvars[id]->shape) {
                                    if (is_user_custom_grad_op(op)) {
                                        USER_SHAPE_ERROR << "Custom backward for input " >> i
                                            << "returned gradient with shape" << din->shape
                                            >> ", expected shape" << gvars[id]->shape
                                            >> format_forward_op_origin(op) >> ".";
                                    }
                                    ASSERT(din->shape == gvars[id]->shape)
                                        << "Backward op '" >> op->name_ex()
                                        >> "' produced gradient shape" << din->shape
                                        << "for input " >> i << "with shape" << gvars[id]->shape
                                        >> format_forward_op_origin(op)
                                        << "(dvar" << din << "var" << gvars[id] >> ")";
                                }
                            }
                            auto& grad = grads[id];
                            if (grad) {
                                grad = make_binary(grad, din, ns_add);
                                assign_attrs(grad.ptr, gvars[id]);
                            } else {
                                grad = move(din);
                            }
                        }
                    }
                }
            } else {
                bool handled_by_node_hook = false;
                VarPtr hooked_dvar = run_hooked_ordinary_op(snapshot, handled_by_node_hook);
                if (PREDICT_BRANCH_NOT_TAKEN(handled_by_node_hook)) {
                    if (hooked_dvar) {
                        if (grad) {
                            grad = make_binary(grad, hooked_dvar, ns_add);
                            assign_attrs(grad.ptr, var);
                        } else {
                            grad = move(hooked_dvar);
                        }
                    }
                    continue;
                }
                for (size_t oi = 0; oi < snapshot.out_size; ++oi) {
                    const auto& output = snapshot_outputs[snapshot.out_begin + oi];
                    Var* out = output.first;
                    int id = output.second;
                    if (id<0) continue;
                    Var* dout = grads[id];
                    if (!dout) continue;
                    TraceGradGuard trace_guard(op);
                    if (grad && dout && snapshot.input_index == 0
                            && op->is_op(op_ids::getitem())
                            && !var->recorded_gradient_shape
                            && grad->shape == var->shape
                            && grad->dtype() == var->dtype()
                            // Native ACL setitem supports overwrite only. For
                            // incomplete/overlapping groups add ordinary VJPs.
                            && op->requested_backend() != BackendId::Acl) {
                        // A slice's gradient goes straight into the running
                        // sum: one in-place setitem instead of a zero-filled
                        // input-sized buffer, a setitem into it and a
                        // full-size add -- 400 scalar slices of one parameter
                        // cost 3,186 kernels that way.
                        AmpGradGuard agg(op);
                        Float32PrecisionScope precision_scope(op->float32_precision);
                        LaunchOriginScope origin_scope(op->launch_origin);
                        BackwardStorageReadScope storage_reads(op);
                        auto summed = static_cast<GetitemOp*>(op)->grad_into(grad, dout);
                        check_backward_storage_read(summed.ptr);
                        if (storage_reads.read_saved_var)
                            saved_state_ops.push_back(op);
                        if (var->loop_options) summed->loop_options = var->loop_options;
                        grad = move(summed);
                        assign_attrs(grad.ptr, var);
                        continue;
                    }
                    bool read_saved = false;
                    VarPtr dvar = make_grad(
                        op, out, dout, var, snapshot.input_index, &read_saved);
                    if (read_saved)
                        saved_state_ops.push_back(op);
                    dvar = normalize_recorded_gradient(var, move(dvar));
                    if (dvar && dvar->num>=0 && var->num>0 && !var->recorded_gradient_shape) {
                        // var->num == 0 represents a any match var
                        if (dvar->shape != var->shape) {
                            if (is_user_custom_grad_op(op)) {
                                USER_SHAPE_ERROR << "Custom backward for input " >> snapshot.input_index
                                    << "returned gradient with shape" << dvar->shape
                                    >> ", expected shape" << var->shape
                                    >> format_forward_op_origin(op) >> ".";
                            }
                            ASSERT(dvar->shape == var->shape)
                                << "Backward op '" >> op->name_ex()
                                >> "' produced gradient shape" << dvar->shape
                                << "for input " >> snapshot.input_index << "with shape" << var->shape
                                >> format_forward_op_origin(op)
                                << "(dvar" << dvar << "var" << var >> ")";
                        }
                    }
                    if (!grad)
                        grad = move(dvar);
                    else if (dvar) {
                        grad = make_binary(grad, dvar, ns_add);
                        #ifdef PREVENT_LARGE_FUSED_OP
                        gsum ++;
                        if (gsum>=PREVENT_LARGE_FUSED_OP) {
                            // TODO: this is a dirty fix for
                            // stopping fuse lots of op together,
                            // try to find a better solution
                            grad->set_flag(VarFlags::_stop_fuse);
                        }
                        #endif
                        assign_attrs(grad.ptr, var);
                    }
                }
            }
        }
        // Same story: this var may have collected no gradient at all, in which
        // case grad is null and there is nothing to cast.
        if (grad && auto_mixed_precision_level == 3 && grad->ns != var->ns) {
            grad = make_unary(grad, var->ns);
        }
        // A non-leaf input's returned gradient is observed before its node
        // executes (and before that node's Tensor hooks), if this traversal
        // also differentiates upstream of it. At a terminal target the hooks
        // still run, and the returned gradient includes their replacement.
        if (PREDICT_BRANCH_NOT_TAKEN(grad && var->grad_hook)) {
            if (is_target[i]) {
                auto producer = backward_grad_fn(var);
                if (producer && grad_nodes.has(producer)) {
                    if (!observed_target_grads)
                        observed_target_grads.reset(new unordered_map<Var*, VarPtr>());
                    (*observed_target_grads)[var] = grad.ptr;
                }
            }
            run_hook(var, grad);
        }
    }
    } // ActiveGradTargetScope ends before any teardown/node deletion
    // set zero grad
    for (size_t i=0; i<results.size(); i++) {
        Var* var = targets[i];
        VarPtr& grad = results[i];
        auto id = target_id[i];
        if (id>=0) {
            if (!observed_target_grads || observed_target_grads->empty()) {
                grad = VarPtr(grads[id].ptr);
            } else {
                auto observed = observed_target_grads->find(var);
                if (observed == observed_target_grads->end() || observed->second.ptr == grads[id].ptr)
                    grad = VarPtr(grads[id].ptr);
                else
                    grad = VarPtr(observed->second.ptr);
            }
        }
        // A pass-through hook only observes its own target. Other targets
        // may share its incoming Var and still need an independent copy.
        if (preserve_hook_results && grad
                && (var->grad_hook || (!replacements.empty() && replacements.count(grad->id)))) {
            if (preserve_identity.empty()) preserve_identity.resize(results.size());
            preserve_identity[i] = 1;
        }
        if (!grad && materialize_grads) {
            // TODO: better warning message
            warn_grad_break(i, var);
            grad = make_number(0.f, var);
            assign_attrs(grad.ptr, var);
        }
    }
    // Record only producers this backward actually differentiated. Boundary
    // inputs of a partial grad are not proof that their own graph was consumed.
    // Snapshot ids before the non-retained graph can release these nodes.
    vector<int64> completed_backward_vars;
    if (!retain_graph && !step_backward_probes.empty()) {
        for (Var* v : gvars) {
            Op* producer = backward_grad_fn(v);
            if (producer && grad_nodes.has(producer))
                completed_backward_vars.push_back(v->id);
        }
    }
    if (!retain_graph && !gvars.empty()) {
        // Safe to run concurrently with an in-flight forward async batch:
        // NodeFlags uses atomic loads/RMWs, Var::alloc/share-ring accesses
        // synchronize via share_ring_mutex(), and batch_hold +
        // outputs_need_recomputing pin all in-flight batch vars/ops against
        // Node::free() under graph_mutation_mutex(). Avoiding async_exec_wait()
        // here lets forward execution keep overlapping optimizer construction.
        // `Var::holder` is a live representative of the intrusive multi-wrapper
        // holder ring; verify `holder_link.linked()` so any holder detached via
        // `release_from_holders()` is still treated identically to scanning
        // `runtime_holder_state().holders()`, in O(1) per var instead of O(all).
        auto has_published_holder = [](Var* v) -> bool {
            VarHolder* h = v->holder;
            if (!h) return false;
            if (h->holder_link.linked()) return true;
            for (VarHolder* cur = h->var_holder_next; cur && cur != h; cur = cur->var_holder_next)
                if (cur->holder_link.linked()) return true;
            return false;
        };
        auto& gvar_held = scratch.gvar_held;
        gvar_held.resize(gvars.size());
        for (size_t i = 0; i < gvars.size(); ++i)
            gvar_held[i] = has_published_holder(gvars[i]) ? 1 : 0;
        auto& grad_held_idx = scratch.grad_held_idx;
        bool has_result_held = false;
        for (auto& r : results) {
            Var* rv = r.ptr;
            if (!rv) continue;
            int gi = gvar_index.get(rv);
            if (gi >= 0) gvar_held[gi] = 1;
            if (!has_result_held) {
                grad_held_idx.reset(results.size());
                has_result_held = true;
            }
            grad_held_idx[rv] = 1;
        }
        SetupFreeBuffer setup_free_buffer;
        {
            // Hold GraphMutationMutex once across non-retained teardown and
            // batch-release `grads` under the same SetupFreeBuffer so thousands
            // of `set_stop_grad()` + `~VarPtr()` calls do not bounce the mutex.
            std::lock_guard<GraphMutationMutex> gm_guard(graph_mutation_mutex());
            // Record saved-state consumption on each differentiated non-view op
            // before teardown may release unheld nodes. This preserves pure
            // storage-view edges for sibling losses while catching repeated
            // backward through ops like `h * h` or `h.exp()` whose outputs are held.
            for (Op* op : saved_state_ops) {
                if (op && !op->is_storage_view())
                    op->saved_state_released = true;
            }
            // Mark before releasing: set_stop_grad drops backward liveness and can
            // queue the node for free. The mark records *why* this var stopped
            // being differentiable -- stop_grad alone cannot say -- so a later
            // backward reaching it can report the released graph instead of
            // returning zeros that look like a legitimate x.stop_grad().
            // A held output whose producer this backward consumed keeps its
            // grad_fn in torch (`running_loss += loss` afterwards is legal); the
            // producer is about to be released, so record it now.
            // Compute exact forward-reachable target IDs per gvar so a later
            // backward can reject mixed live+released graphs (`z = y + x.sum()`)
            // without false-positiving on unrelated `autograd.grad(y1+y2, x2)`
            // or `allow_unused=True`.
            // `gvars` is ordered backward-topologically (outputs before inputs,
            // loss at index 0, targets at higher indices). Build a shared O(V+E)
            // provenance DAG in reverse order (inputs -> outputs): single-parent
            // unheld vars forward their parent pointer with zero heap allocation,
            // and kept/boundary vars reuse lifetime-independent shared anchors.
            vector<ProvenancePtr> prov(gvars.size());
            {
                auto& reg = released_provenance_registry();
                std::lock_guard<std::mutex> prov_lock(reg.mtx);
                for (int i = int(gvars.size()) - 1; i >= 0; --i) {
                    Var* v = gvars[i];
                    Op* prod = v->input();
                    ProvenancePtr single_parent;
                    vector<ProvenancePtr> extra_parents;
                    unordered_set<const ReleasedProvenanceNode*> high_fanin_seen;
                    bool use_hash_dedup = false;
                    auto add_parent = [&](const ProvenancePtr& p) {
                        if (!p) return;
                        if (!single_parent) {
                            single_parent = p;
                            return;
                        }
                        if (single_parent.get() == p.get()) return;
                        if (use_hash_dedup) {
                            if (high_fanin_seen.insert(p.get()).second)
                                extra_parents.push_back(p);
                            return;
                        }
                        for (const auto& existing : extra_parents) {
                            if (existing.get() == p.get()) return;
                        }
                        extra_parents.push_back(p);
                        if (extra_parents.size() >= 8) {
                            use_hash_dedup = true;
                            high_fanin_seen.reserve(extra_parents.size() * 2 + 4);
                            high_fanin_seen.insert(single_parent.get());
                            for (const auto& existing : extra_parents)
                                high_fanin_seen.insert(existing.get());
                        }
                    };
                    if (prod && grad_nodes.has(prod)) {
                        for (auto& e : prod->_inputs) {
                            if (e.is_control() || !e.node->is_var()) continue;
                            Var* inp = e.node->var();
                            int pi = gvar_index.get(inp);
                            if (pi > i && prov[pi]) {
                                add_parent(prov[pi]);
                            } else if (pi < 0
                                    && !inp->is_stop_grad()
                                    && !inp->flag(VarFlags::_requires_grad_disabled)
                                    && !is_requires_grad_disabled_edge(inp, prod)) {
                                // Differentiable sibling input outside the first
                                // target-reachable subgraph (e.g. `y = a * b;
                                // grad(y, a)`): attach its shared anchor (with
                                // live upstream ancestors) so a later backward
                                // targeting `b` or its leaves sees the release.
                                add_parent(reg.get_or_populate_boundary_anchor_locked(
                                    inp, is_requires_grad_disabled_edge));
                            }
                        }
                    }
                    Op* grad_prod = backward_grad_fn(v);
                    bool consumed_held = gvar_held[i] && prod && grad_prod && grad_nodes.has(grad_prod);
                    if (consumed_held) {
                        v->set_flag(VarFlags::_had_backward_producer);
                        auto node = reg.get_or_create_anchor_locked(v->id);
                        ReleasedProvenanceRegistry::append_parents_locked(node, single_parent, extra_parents);
                        reg.released[v->id] = node;
                        prov[i] = move(node);
                    } else if (is_target[i] || gvar_held[i]) {
                        auto node = (prod && !grad_nodes.has(prod))
                            ? reg.get_or_populate_boundary_anchor_locked(
                                v, is_requires_grad_disabled_edge)
                            : reg.get_or_create_anchor_locked(v->id);
                        ReleasedProvenanceRegistry::append_parents_locked(node, single_parent, extra_parents);
                        prov[i] = move(node);
                    } else if (auto existing = reg.find_live_anchor_locked(v->id)) {
                        // Unheld intermediate already referenced as a boundary anchor:
                        // populate its parents before pointer forwarding.
                        ReleasedProvenanceRegistry::append_parents_locked(existing, single_parent, extra_parents);
                        prov[i] = move(existing);
                    } else if (single_parent && extra_parents.empty()) {
                        prov[i] = move(single_parent);
                    } else if (single_parent) {
                        vector<ProvenancePtr> merged;
                        merged.reserve(1 + extra_parents.size());
                        merged.push_back(move(single_parent));
                        for (auto& p : extra_parents) merged.push_back(move(p));
                        prov[i] = make_provenance_node(0, move(merged));
                    }
                }
                // Record provenance under `reg.mtx`, then unlock BEFORE calling
                // `set_stop_grad()`, which may synchronously trigger `free_var()`
                // and `erase_released_var_targets()` on the same thread.
                for (int i=int(gvars.size())-1; i>=0; i--) {
                    Var* v = gvars[i];
                    if (gvar_held[i] || !v->liveness.backward.active())
                        continue;
                    Op* prod = v->input();
                    if (prod && prod->is_storage_view())
                        continue;
                    if (prov[i])
                        reg.released[v->id] = prov[i];
                    v->set_flag(VarFlags::_graph_freed);
                }
            }
            for (int i=int(gvars.size())-1; i>=0; i--) {
                Var* v = gvars[i];
                if (gvar_held[i] || !v->liveness.backward.active())
                    continue;
                // Pure storage-view intermediates (reshape, strided slice, expand,
                // reinterpret, clone, storage-view transpose) own no independent
                // activation buffer: their storage is released by pending liveness
                // once forward consumers finish, and their backward only uses
                // static layout metadata. Stopping them here would sever finished
                // view edges under a live base and silently drop sibling branches'
                // gradients (or break released-graph reachability on same-loss
                // second backward) while freeing zero device memory.
                Op* prod = v->input();
                if (prod && prod->is_storage_view())
                    continue;
                v->set_stop_grad();
            }
            for (size_t i = 0; i < grads.size(); ++i) {
                Var* gv = grads[i].ptr;
                if (gv && !has_published_holder(gv)
                        && (!has_result_held || !grad_held_idx.has(gv))) {
                    gv->set_flag(VarFlags::_graph_freed);
                    gv->set_stop_grad();
                }
            }
            if (observed_target_grads) observed_target_grads->clear();
            grads_batch_release.release_locked();
        }
    }
    for (auto& probe : step_backward_probes)
        probe.variables.insert(completed_backward_vars.begin(), completed_backward_vars.end());
    } // Unwind construction, scratch, grads_batch_release, and observed_target_grads before isolating.
    isolate_shared_leaf_gradients(results, before_backward, preserve_identity);
    return results;
}

// Preserve the long-standing three-argument C++ symbol for cached extensions
// and out-of-tree users. The optional binding calls the four-argument overload.
vector<VarPtr> grad(Var* loss, vector<Var*> targets, bool retain_graph) {
    return grad(loss, move(targets), retain_graph, true);
}

// Caller holds `share_ring_mutex()` so `share_src`, `share_prev`, `share_next`,
// `storage`, `mem_ptr`, and `allocator` are observed atomically against async
// worker allocation/unlinking without blocking graph construction outside.
static bool has_exclusive_leaf_storage_locked(
    Var* v,
    int64 before_backward,
    const std::unordered_map<Var*, int>& root_counts
) {
    if (!v || v->is_meta || v->num == 0) return true;
    Var* const v_share_src = atomic_load_acquire_ptr(&v->share_src);
    Var* const v_share_next = atomic_load_acquire_ptr(&v->share_next);
    VarStorage* const v_storage = atomic_load_acquire_ptr(&v->storage);
    if (v->is_finished()) {
        // An already-finished eager CUDA/Triton backward output created during
        // this backward pass has exclusive leaf storage when owned solely by
        // its single grads[i] slot with no aliases, external storage pins, or
        // shared autograd alias state.
        const bool private_alias = !v->autograd_alias
            || (v->autograd_alias.use_count() == 1
                && (!v->autograd_alias->version
                    || v->autograd_alias->version.use_count() == 1));
        if (v->id <= before_backward
                || !v->allocator
                || v->holder != nullptr
                || v_share_src != nullptr
                || v->share_prev != nullptr
                || v_share_next != nullptr
                || (v_storage && v_storage->ref_count() != 1)
                || !private_alias
                || v->borrowed_storage
                || v->capture_owners != 0
                || v->flag(VarFlags::_kept)
                || v->flag(VarFlags::_execution_failed)
                || v->has_dynamic_shape()
                || v->has_unresolved_storage_layout()
                || v->liveness.forward.count() != 1
                || v->liveness.backward.count() != 1
                || !v->_outputs.empty())
            return false;
        auto it = root_counts.find(v);
        return it != root_counts.end() && it->second == 1;
    }
    Var* root = v;
    int depth = 0;
    while (root) {
        if (++depth > 64) return false;
        Var* const r_share_next = atomic_load_acquire_ptr(&root->share_next);
        VarStorage* const r_storage = atomic_load_acquire_ptr(&root->storage);
        if (root->is_finished() || root->id <= before_backward
                || root->holder != nullptr
                || root->share_prev != nullptr
                || r_share_next != nullptr
                || r_storage != nullptr
                || root->borrowed_storage || root->capture_owners != 0
                || root->has_dynamic_shape() || root->has_unresolved_storage_layout()
                || root->liveness.backward.count() != 1)
            return false;
        if (root == v) {
            if (!root->_outputs.empty()) return false;
        } else {
            if (root->_outputs.size() != 1) return false;
        }
        Var* const next_src = atomic_load_acquire_ptr(&root->share_src);
        if (!next_src) break;
        root = next_src;
    }
    auto it = root_counts.find(root);
    return it != root_counts.end() && it->second == 1;
}

static void isolate_shared_leaf_gradients(
    vector<VarPtr>& grads,
    int64 before_backward,
    const vector<uint8_t>& preserve_identity
) {
    static auto make_copy = op_constructor<VarPtr, Var*>("copy");
    static auto make_copy_preserve = op_constructor<VarPtr, Var*, bool>("copy");
    if (grads.empty()) return;
    std::vector<uint8_t> needs_copy(grads.size(), 0);
    bool any_copy = false;
    {
        // Snapshot alias/storage ownership under `share_ring_mutex()` and emit
        // copy ops strictly outside the lock to obey the share-ring lock order.
        std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
        std::unordered_map<Var*, int> root_counts;
        root_counts.reserve(grads.size());
        for (auto& value : grads) {
            if (!value || value->is_meta || value->num == 0) continue;
            Var* root = value.ptr;
            int depth = 0;
            while (depth < 64) {
                Var* const next_src = atomic_load_acquire_ptr(&root->share_src);
                if (!next_src) break;
                root = next_src;
                ++depth;
            }
            root_counts[root]++;
        }
        for (size_t i = 0; i < grads.size(); ++i) {
            auto& value = grads[i];
            if (!value || value->is_meta || value->num == 0) continue;
            if (!preserve_identity.empty() && preserve_identity[i]) continue;
            if (!has_exclusive_leaf_storage_locked(value.ptr, before_backward, root_counts)) {
                needs_copy[i] = 1;
                any_copy = true;
            }
        }
    }
    if (!any_copy) return;
    for (size_t i = 0; i < grads.size(); ++i) {
        if (!needs_copy[i]) continue;
        auto& value = grads[i];
        auto placement = value->placement;
        TensorPlacementScope scope(placement.explicit_backend
            ? placement : current_tensor_placement());
        if (!value->has_dynamic_shape() && !value->has_unresolved_storage_layout()
                && !value->is_contiguous()) {
            value = make_copy_preserve(value.ptr, true);
        } else {
            value = make_copy(value.ptr);
        }
    }
}

} // jittor
