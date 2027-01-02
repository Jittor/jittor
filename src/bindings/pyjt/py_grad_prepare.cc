// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/backend_dispatch.h"
#include "ops/composite/tape_op.h"
#include "runtime/traversal_epoch.h"

namespace jittor {
using namespace compat_fast_detail;

namespace {

PyObject* resolve_authentic_jittor_backend_module(PyObject* mod_name_obj, const char* mstr) {
    if (!mstr || strncmp(mstr, "jittor.backends.", 16) != 0 || mstr[16] == '\0')
        return nullptr;
    PyObject* sys_modules = PyImport_GetModuleDict();
    if (!sys_modules || !PyDict_Check(sys_modules)) return nullptr;
    PyObject* target_mod = PyDict_GetItem(sys_modules, mod_name_obj);
    if (!target_mod || !PyModule_Check(target_mod)) return nullptr;
    static PyObject* k_jittor = PyUnicode_InternFromString("jittor");
    if (!k_jittor) return nullptr;
    PyObject* cur = PyDict_GetItem(sys_modules, k_jittor);
    if (!cur || !PyModule_Check(cur)) return nullptr;
    // Walk the real imported package attribute chain `jittor.backends.<...>`
    // so an orphaned `sys.modules["jittor.backends.fake"]` entry cannot spoof
    // a built-in backend module.
    const char* seg = mstr + 7;  // right after "jittor."
    while (*seg != '\0') {
        const char* dot = strchr(seg, '.');
        const Py_ssize_t len = dot ? static_cast<Py_ssize_t>(dot - seg)
                                   : static_cast<Py_ssize_t>(strlen(seg));
        if (len <= 0) return nullptr;
        PyObjHolder seg_key(PyUnicode_FromStringAndSize(seg, len));
        if (!seg_key.obj) {
            PyErr_Clear();
            return nullptr;
        }
        PyObject* cur_dict = PyModule_GetDict(cur);
        if (!cur_dict || !PyDict_Check(cur_dict)) return nullptr;
        PyObject* next = PyDict_GetItem(cur_dict, seg_key.obj);
        if (!next || !PyModule_Check(next)) return nullptr;
        cur = next;
        if (!dot) break;
        seg = dot + 1;
    }
    return cur == target_mod ? target_mod : nullptr;
}

bool is_builtin_backend_tapes_fn(Op* op) {
    auto* top = dynamic_cast<Tapes*>(op);
    if (!top || !top->callback.python_callable) return false;
    PyObject* cb = reinterpret_cast<PyObject*>(top->callback.python_callable);
    if (!PyMethod_Check(cb)) return false;
    PyObject* self_obj = PyMethod_GET_SELF(cb);
    if (!self_obj) return false;
    PyTypeObject* tp = Py_TYPE(self_obj);
    if (!tp) return false;

    static PyObject* k_grad = PyUnicode_InternFromString("grad");
    static PyObject* k_execute = PyUnicode_InternFromString("execute");
    static PyObject* k_dunder_name = PyUnicode_InternFromString("__name__");
    static PyObject* k_dunder_module = PyUnicode_InternFromString("__module__");
    if (!k_grad || !k_execute || !k_dunder_name || !k_dunder_module) return false;

    // Inspect the class's own `grad` & `execute` PyFunction objects (Tapes
    // binds `self.grad_wrapper` from `jt.Function`). `PyFunction_GetGlobals`
    // is immutable at function creation and points directly to the defining
    // module's dict, so spoofing `cls.__module__` can never forge it.
    PyObject* grad_fn = _PyType_Lookup(tp, k_grad);
    PyObject* exec_fn = _PyType_Lookup(tp, k_execute);
    if (!grad_fn || !PyFunction_Check(grad_fn) || !exec_fn || !PyFunction_Check(exec_fn))
        return false;
    PyObject* fn_globals = PyFunction_GetGlobals(grad_fn);
    if (!fn_globals || !PyDict_Check(fn_globals) || PyFunction_GetGlobals(exec_fn) != fn_globals)
        return false;

    static constexpr int kMaxCachedTypes = 64;
    struct VerifiedBackendTapesEntry {
        PyObject* tp_weakref = nullptr;
        PyObject* grad_weakref = nullptr;
        PyObject* mod_name_key = nullptr;
        unsigned int tp_version_tag = 0;
    };
    static VerifiedBackendTapesEntry cache[kMaxCachedTypes] = {};
    static int next_evict = 0;

    // Fast path: match live weakrefs + tp_version_tag (mutating `cls.__module__`
    // or replacing `cls.grad`/`cls.execute` calls PyType_Modified, invalidating
    // tp_version_tag immediately) and verify sys.modules still owns `fn_globals`.
    const unsigned int cur_ver = tp->tp_version_tag;
    if (cur_ver != 0) {
        PyObject* sys_modules = PyImport_GetModuleDict();
        for (int i = 0; i < kMaxCachedTypes; ++i) {
            const auto& e = cache[i];
            if (e.tp_version_tag != cur_ver || !e.tp_weakref || !e.grad_weakref || !e.mod_name_key)
                continue;
            if (PyWeakref_GetObject(e.tp_weakref) == reinterpret_cast<PyObject*>(tp)
                    && PyWeakref_GetObject(e.grad_weakref) == grad_fn) {
                PyObject* mod_obj = sys_modules ? PyDict_GetItem(sys_modules, e.mod_name_key) : nullptr;
                if (mod_obj && PyModule_Check(mod_obj) && PyModule_GetDict(mod_obj) == fn_globals) {
                    return true;
                }
                break;
            }
        }
    }

    PyObject* g_mod_name = PyDict_GetItem(fn_globals, k_dunder_name);
    if (!g_mod_name || !PyUnicode_Check(g_mod_name)) return false;
    const char* g_mstr = PyUnicode_AsUTF8(g_mod_name);
    if (!g_mstr) {
        PyErr_Clear();
        return false;
    }
    PyObject* real_mod = resolve_authentic_jittor_backend_module(g_mod_name, g_mstr);
    if (!real_mod || PyModule_GetDict(real_mod) != fn_globals) return false;

    // Also verify the live `tp.__module__` matches the defining module so any
    // class whose `__module__` was mutated away immediately stops matching.
    PyObjHolder tp_mod(PyObject_GetAttr(reinterpret_cast<PyObject*>(tp), k_dunder_module));
    if (!tp_mod.obj) {
        PyErr_Clear();
        return false;
    }
    if (!PyUnicode_Check(tp_mod.obj) || PyUnicode_Compare(tp_mod.obj, g_mod_name) != 0) {
        if (PyErr_Occurred()) PyErr_Clear();
        return false;
    }

    const unsigned int verified_ver = tp->tp_version_tag;
    if (verified_ver != 0) {
        PyObject* tp_wr = PyWeakref_NewRef(reinterpret_cast<PyObject*>(tp), nullptr);
        PyObject* g_wr = tp_wr ? PyWeakref_NewRef(grad_fn, nullptr) : nullptr;
        if (tp_wr && g_wr) {
            int slot = -1;
            for (int i = 0; i < kMaxCachedTypes; ++i) {
                if (!cache[i].tp_weakref
                        || PyWeakref_GetObject(cache[i].tp_weakref) == Py_None
                        || PyWeakref_GetObject(cache[i].grad_weakref) == Py_None
                        || (PyWeakref_GetObject(cache[i].tp_weakref) == reinterpret_cast<PyObject*>(tp)
                            && PyWeakref_GetObject(cache[i].grad_weakref) == grad_fn)) {
                    slot = i;
                    break;
                }
            }
            if (slot < 0) {
                slot = next_evict;
                next_evict = (next_evict + 1) & (kMaxCachedTypes - 1);
            }
            Py_XDECREF(cache[slot].tp_weakref);
            Py_XDECREF(cache[slot].grad_weakref);
            Py_XDECREF(cache[slot].mod_name_key);
            Py_INCREF(g_mod_name);
            cache[slot] = {tp_wr, g_wr, g_mod_name, verified_ver};
        } else {
            Py_XDECREF(tp_wr);
            Py_XDECREF(g_wr);
            PyErr_Clear();
        }
    }
    return true;
}

bool is_vjp_seed_direct_tapes_fn(Op* op) {
    auto* top = dynamic_cast<Tapes*>(op);
    if (!top || !top->callback.python_callable) return false;
    PyObject* cb = reinterpret_cast<PyObject*>(top->callback.python_callable);
    if (!PyMethod_Check(cb)) return false;
    PyObject* self_obj = PyMethod_GET_SELF(cb);
    if (!self_obj) return false;
    PyTypeObject* tp = Py_TYPE(self_obj);
    if (!tp) return false;

    static PyObject* k_ag_mod = PyUnicode_InternFromString("jittor.compat.torch.autograd");
    static PyObject* k_vjp_cls = PyUnicode_InternFromString("_VJPSeedDirect");
    static PyObject* k_grad = PyUnicode_InternFromString("grad");
    static PyObject* k_dunder_module = PyUnicode_InternFromString("__module__");
    if (!k_ag_mod || !k_vjp_cls || !k_grad || !k_dunder_module) return false;
    PyObject* sys_modules = PyImport_GetModuleDict();
    PyObject* ag_mod = sys_modules ? PyDict_GetItem(sys_modules, k_ag_mod) : nullptr;
    if (!ag_mod || !PyModule_Check(ag_mod)) return false;
    PyObject* ag_dict = PyModule_GetDict(ag_mod);
    if (!ag_dict || !PyDict_Check(ag_dict)) return false;
    PyObject* expected_cls = PyDict_GetItem(ag_dict, k_vjp_cls);
    if (expected_cls != reinterpret_cast<PyObject*>(tp)) return false;
    PyObject* grad_fn = _PyType_Lookup(tp, k_grad);
    if (!grad_fn || !PyFunction_Check(grad_fn) || PyFunction_GetGlobals(grad_fn) != ag_dict)
        return false;
    PyObjHolder tp_mod(PyObject_GetAttr(reinterpret_cast<PyObject*>(tp), k_dunder_module));
    if (!tp_mod.obj) {
        PyErr_Clear();
        return false;
    }
    if (!PyUnicode_Check(tp_mod.obj) || PyUnicode_Compare(tp_mod.obj, k_ag_mod) != 0) {
        if (PyErr_Occurred()) PyErr_Clear();
        return false;
    }
    return true;
}

}  // namespace

static bool forward_graph_is_pure_native_accelerator(Var* root) {
    if (!root || root->is_finished()) return true;
    const BackendId expected_backend = accelerator_backend_id();
    const bool backend_admitted =
        (expected_backend == BackendId::Cuda && lookup_cuda_eager_adamw_hooks() != nullptr)
        || (expected_backend == BackendId::Acl && lookup_acl_eager_optim_hooks() != nullptr);
    if (!runtime_use_cuda() || !backend_admitted
            || keep_graph || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    static constexpr int kMaxVars = 512;
    static constexpr int kMaxOps = 256;
    vector<Var*> stack;
    stack.reserve(64);
    // Vars and Ops are distinct Nodes. One epoch deduplicates both,
    // retaining the original bounds on each kind of graph node.
    TraversalEpoch seen("grad_optional_prepare.accelerator");
    int var_count = 1, op_count = 0;
    auto first_op = [&](Op* op) {
        if (seen.marked(op)) return false;
        seen.mark(op);
        ++op_count;
        return true;
    };
    std::unordered_set<const Var*> builtin_code_vars;
    stack.push_back(root);
    seen.mark(root);

    auto match_op = [](Op* op, OpId& slot, const char* key) -> bool {
        if (!slot && has_op(key)) slot = get_op_id(key);
        return slot && op->is_op(slot);
    };
    static OpId id_binary{}, id_unary{}, id_reduce{}, id_broadcast_to{};
    static OpId id_reindex{}, id_reindex_reduce{}, id_reshape{}, id_transpose{};
    static OpId id_clone{}, id_matmul{}, id_cublas_matmul{}, id_cublas_bmm{};
    static OpId id_fast_loss{}, id_fast_gelu{}, id_fast_silu{};
    static OpId id_fast_unary_ext{}, id_fast_binary_ext{};
    static OpId id_fast_ln{}, id_fast_rmsn{}, id_fast_cat2{}, id_fast_cat_n{};
    static OpId id_getitem{}, id_get_item{}, id_concat{};
    static OpId id_cudnn_conv{}, id_cudnn_conv3d{}, id_array{}, id_code{};

    auto op_allowed = [&](Op* op, Var* out_v) -> bool {
        if (match_op(op, id_binary, "binary")
                || match_op(op, id_unary, "unary")
                || match_op(op, id_reduce, "reduce")
                || match_op(op, id_broadcast_to, "broadcast_to")
                || match_op(op, id_reindex, "reindex")
                || match_op(op, id_reindex_reduce, "reindex_reduce")
                || match_op(op, id_reshape, "reshape")
                || match_op(op, id_transpose, "transpose")
                || match_op(op, id_clone, "clone")
                || match_op(op, id_matmul, "matmul")
                || match_op(op, id_cublas_matmul, "cublas_matmul")
                || match_op(op, id_cublas_bmm, "cublas_batched_matmul")
                || match_op(op, id_fast_loss, "fast_loss")
                || match_op(op, id_fast_gelu, "fast_gelu")
                || match_op(op, id_fast_silu, "fast_silu")
                || match_op(op, id_fast_unary_ext, "fast_unary_ext")
                || match_op(op, id_fast_binary_ext, "fast_binary_ext")
                || match_op(op, id_fast_ln, "fast_layer_norm")
                || match_op(op, id_fast_rmsn, "fast_rms_norm")
                || match_op(op, id_fast_cat2, "fast_cat2")
                || match_op(op, id_fast_cat_n, "fast_cat_n")
                || match_op(op, id_getitem, "getitem")
                || match_op(op, id_get_item, "get_item")
                || match_op(op, id_concat, "concat")
                || match_op(op, id_cudnn_conv, "cudnn_conv")
                || match_op(op, id_cudnn_conv3d, "cudnn_conv3d"))
            return true;
        if (match_op(op, id_array, "array") && out_v && out_v->num == 1)
            return true;
        if (expected_backend == BackendId::Acl) {
            const auto* acl_hooks = lookup_acl_eager_optim_hooks();
            if (acl_hooks && acl_hooks->is_pure_forward_op
                    && acl_hooks->is_pure_forward_op(op->name()))
                return true;
        }
        return false;
    };
    while (!stack.empty()) {
        Var* v = stack.back();
        stack.pop_back();
        if (!v || v->is_finished()) continue;
        if (v->is_meta || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed))
            return false;
        Op* op = v->input();
        if (!op || op_has_control_deps(op))
            return false;
        // 1-element scalar ArrayOp constants (e.g. loss / accum_steps) are host-placed
        // and fused on GPU; they have no graph inputs.
        if (match_op(op, id_array, "array") && v->num == 1) {
            first_op(op);
            continue;
        }
        // Built-in jittor.backends.* jt.Function wrappers (e.g. GeluTrainingCUDA)
        // emit pure Jittor graph ops and hold a Tapes marker Var with default placement.
        // External / user torch.autograd.Function callbacks (3DGS, fused-ssim, Triton)
        // must keep the pre-backward forward sync.
        if (dynamic_cast<Tapes*>(op) != nullptr) {
            if (is_vjp_seed_direct_tapes_fn(op)) {
                if (!op->flag(OpFlags::_no_input_storage)) return false;
                for (Var* iv : op->inputs()) {
                    if (!iv || iv->is_meta || iv->flag(VarFlags::_execution_failed)
                            || iv->grad_hook)
                        return false;
                    if (iv->is_finished()) {
                        if (iv->num > 1 && (!iv->allocator
                                || allocation_device(iv->allocator).backend != expected_backend))
                            return false;
                    } else if (iv->placement.explicit_backend
                               && iv->placement.device.backend != expected_backend) {
                        return false;
                    }
                }
                if (first_op(op) && op_count > kMaxOps)
                    return false;
                continue;
            }
            if (!is_builtin_backend_tapes_fn(op)) return false;
        } else if (match_op(op, id_code, "code")) {
            if (v->placement.explicit_backend && v->placement.device.backend != expected_backend)
                return false;
            if (builtin_code_vars.count(v) == 0)
                return false;
        } else if (dynamic_cast<TapeOp*>(op) != nullptr) {
            if (v->placement.explicit_backend && v->placement.device.backend != expected_backend)
                return false;
            if (op->_inputs.size() >= 2) {
                Var* body_v = nullptr;
                bool has_builtin_tapes = false;
                for (Var* iv : op->inputs()) {
                    if (!body_v) {
                        body_v = iv;
                    } else if (iv && iv->input() && is_builtin_backend_tapes_fn(iv->input())) {
                        has_builtin_tapes = true;
                    }
                }
                if (has_builtin_tapes && body_v) {
                    builtin_code_vars.insert(body_v);
                }
            }
        } else {
            if (v->placement.explicit_backend && v->placement.device.backend != expected_backend)
                return false;
            if (!op_allowed(op, v))
                return false;
        }
        if (first_op(op)) {
            if (op_count > kMaxOps) return false;
            for (Var* iv : op->inputs()) {
                if (!iv) continue;
                if (iv->is_finished()) {
                    if (iv->is_meta || iv->flag(VarFlags::_execution_failed)) return false;
                    if (iv->num > 1 && (!iv->allocator
                            || allocation_device(iv->allocator).backend != expected_backend))
                        return false;
                    continue;
                }
                if (!seen.marked(iv)) {
                    seen.mark(iv);
                    if (++var_count > kMaxVars) return false;
                    stack.push_back(iv);
                }
            }
        }
    }
    return true;
}

PyObject* grad_optional_prepare(VarHolder* loss,
    const vector<VarHolder*>& targets, bool retain_graph, bool create_graph,
    PyObject* hook_results) {
    bool has_meta = (loss && loss->var && loss->var->is_meta);
    if (!has_meta) {
        for (auto* target : targets) {
            if (target && target->var && target->var->is_meta) {
                has_meta = true;
                break;
            }
        }
    }
    if (!has_meta && loss && loss->var && !loss->var->is_finished()) {
        // Also detect meta inputs beneath a non-meta scalar wrapper (e.g. _VJPSeedDirect).
        TraversalEpoch mvis("grad_optional_prepare.meta");
        std::vector<Var*> mstack;
        mstack.push_back(loss->var);
        while (!mstack.empty() && !has_meta) {
            Var* cur = mstack.back();
            mstack.pop_back();
            if (!cur || mvis.marked(cur)) continue;
            mvis.mark(cur);
            if (cur->is_meta) { has_meta = true; break; }
            if (cur->is_finished()) continue;
            Op* op = cur->input();
            if (!op) continue;
            for (Var* iv : op->inputs()) {
                if (iv) {
                    if (iv->is_meta) { has_meta = true; break; }
                    if (!iv->is_finished()) mstack.push_back(iv);
                }
            }
        }
    }
    if (!has_meta && loss && loss->var && !loss->var->is_finished()
            && !graph_capture_active() && !state_capture_active()) {
        bool need_fwd_sync = retain_graph || create_graph;
        if (!need_fwd_sync) {
            need_fwd_sync = !forward_graph_is_pure_native_accelerator(loss->var);
        }
        if (need_fwd_sync) {
            loss->sync(false, false);
        }
    }
    // Use the same differentiation and alias observation as grad_optional,
    // including any live pre-mutation leaf aliases from no_grad metadata views.
    const int64 before_backward = total_node.load(std::memory_order_relaxed);
    auto grads = grad_with_prior_leaves(
        loss, targets, retain_graph, false, hook_results && PyDict_Check(hook_results));
    vector<Var*> inputs;
    inputs.reserve(targets.size());
    for (auto* target : targets) inputs.push_back(target->var);
    bool prepared = !graph_capture_active();
    // Check after traversal: even an unhooked target can receive a hook's
    // replacement unchanged. Detaching it here would lose its native ID.
    if (hook_results && PyDict_Check(hook_results) && PyDict_Size(hook_results))
        prepared = false;
    for (size_t i = 0; i < grads.size(); ++i)
        if (grads[i] && grads[i]->dtype() != inputs[i]->dtype()) prepared = false;
    std::unordered_map<const Var*, int> grad_ptr_counts;
    if (grads.size() > 1) {
        grad_ptr_counts.reserve(grads.size());
        for (const auto& gv : grads) {
            if (gv.ptr) ++grad_ptr_counts[gv.ptr];
        }
    }
    vector<Maybe<VarHolder>> holders;
    holders.reserve(grads.size());
    for (auto& value : grads) {
        if (!value) {
            holders.emplace_back(nullptr);
            continue;
        }
        // A newly produced, unaliased gradient with one owner can become
        // the stopped leaf directly. Saved values, duplicate outputs returned
        // for multiple leaves, and hook-retained gradients keep a detach view.
        const bool unique_in_grads = grad_ptr_counts.empty() || grad_ptr_counts[value.ptr] == 1;
        bool fresh = unique_in_grads && !value->is_finished() && value->id > before_backward
            && value->liveness.forward.count() == 1 && !value->autograd_alias
            && !value->share_src && !value->share_next && value->input()
            && !value->input()->is_storage_view();
        const bool val_private_alias = !value->autograd_alias
            || (value->autograd_alias.use_count() == 1
                && (!value->autograd_alias->version
                    || value->autograd_alias->version.use_count() == 1));
        if (!fresh && unique_in_grads && value->is_finished() && !value->is_meta && value->num > 0
                && value->id > before_backward
                && value->allocator != nullptr
                && value->liveness.forward.count() == 1
                && value->liveness.backward.count() == 1
                && val_private_alias
                && !value->borrowed_storage
                && !value->share_src && !value->share_prev && !value->share_next
                && (!value->storage || value->storage->ref_count() == 1)
                && !value->holder
                && value->capture_owners == 0
                && !value->flag(VarFlags::_kept)
                && !value->flag(VarFlags::_execution_failed)
                && !value->has_dynamic_shape()
                && !value->has_unresolved_storage_layout()
                && value->_outputs.empty()) {
            // Already-finished eager CUDA/Triton backward output owned solely by
            // grads[i]: keep finished without wrapping in a pending CloneOp.
            fresh = true;
        }
        Var* fresh_view_base = nullptr;
        if (!fresh && unique_in_grads && !value->is_finished() && value->id > before_backward
                && value->liveness.forward.count() == 1 && !value->autograd_alias
                && !value->share_prev && !value->share_next && !value->holder
                && value->_outputs.empty()
                && value->input() && value->input()->is_storage_view()
                && value->input()->_inputs.size() == 1) {
            Var* base = value->input()->inputs().front();
            if (base && (!value->share_src || value->share_src == base)
                    && !base->is_finished() && base->id > before_backward
                    && base->liveness.forward.count() == 0
                    && base->liveness.backward.count() == 1
                    && !base->autograd_alias
                    && !base->share_src && !base->share_prev && !base->share_next
                    && !base->holder
                    && base->_outputs.size() == 1
                    && base->input() && !base->input()->is_storage_view()) {
                fresh = true;
                fresh_view_base = base;
            }
        }
        if (prepared && !create_graph && !fresh) {
            auto placement = value->placement;
            TensorPlacementScope scope(placement.explicit_backend
                ? placement : current_tensor_placement());
            value = detach(value);
        }
        if (prepared && !create_graph && fresh_view_base) {
            fresh_view_base->set_stop_grad();
            fresh_view_base->set_flag(VarFlags::_requires_grad_disabled, 0);
            fresh_view_base->set_flag(VarFlags::_first_order_only, 0);
        }
        auto* holder = new VarHolder(move(value));
        // Torch detach stops the output holder, including its alias policy;
        // stopping just the clone operator is insufficient.
        if (prepared && !create_graph) holder->stop_grad();
        holders.emplace_back(holder);
    }
    PyObjHolder result(to_py_object(holders));
    return PyTuple_Pack(2, result.obj, prepared ? Py_True : Py_False);
}

} // namespace jittor
