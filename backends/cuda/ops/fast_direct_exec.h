// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Unified single-path direct CUDA execution helpers for backend dispatchers
// under backends/cuda/ops/*/*_dispatch.cc.
//
// Each operator owns ONE precompiled .cu launcher and ONE BackendOpSlot entry:
//   - When inputs are already materialized on CUDA and autograd / capture /
//     rematerialization / tracing / profiling / meta-construction are inactive,
//     the dispatcher invokes the .cu launcher directly into a freshly allocated
//     materialized CUDA Var (zero Op / ExecPlan / Graph construction overhead).
//   - Otherwise, the dispatcher constructs the Fast*Op graph node whose run()
//     calls the exact same .cu launcher.
//
// Concurrency, lock-order, and reentrancy guarantees:
//   1. dispatch_slot_fast() holds GraphEntryScope before calling entry.py_fn.
//      Jittor's lock order is entry_mutex BEFORE graph_mutation_mutex().
//      DirectExecCudaScope uses ONLY non-blocking TryExecutorEntryScope AND
//      checks stream ownership / recovery strictly under executor ownership
//      (`!backend_compute_stream_owned_here() || backend_compute_stream_needs_recovery()`
//      inside `compute_ready()`), declining any stream handoff that requires
//      acquisition or recovery. Note: SFRL allocation retries under memory
//      pressure and `DirectLaunchScope` handoff-failure recovery still retain
//      their necessary safety synchronization.
//   2. prepare_direct_exec_cuda() drains any pending deferred async Python
//      releases (and surfaces unobserved async worker errors) BEFORE any input
//      PyObject* or Var* is validated or borrowed, so SFRL allocation retry
//      (`gc_all()` -> `async_exec_wait()`) cannot invoke Python finalizers
//      while DirectExecCudaScope holds execution locks or CUDA guards.
//      Callers extracting elements from mutable Python containers (e.g. list)
//      MUST either use `can_direct_exec_cuda_sequence(seq, ...)` or call
//      `prepare_direct_exec_cuda()` BEFORE extracting borrowed pointers and
//      then validate via `can_direct_exec_cuda_prepared(...)`.
//   3. Wrapper inspection is strictly callback-free in pure C: it verifies
//      canonical plain types, canonical disabled __torch_function__,
//      PyObject_GenericGetAttr, iterates exact instance dicts via PyDict_Next
//      rejecting any non-exact-Unicode key (zero __hash__/__eq__ calls), and
//      accepts only canonical C-slot _torch_object_state with exact None/False
//      inactive markers.
//   4. DirectExecCudaScope separates compute-stream verification from launch
//      arming (`arm_launch()`), verifies real CUDA device binding & restores
//      external caller devices on multi-GPU, keeps LaunchErrorScope active
//      through launch completion/unwind, destroys declined/throwing VarPtrs
//      INSIDE the scope, and exits BEFORE Python output wrapping.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/exec_runner.h"
#include "core/graph.h"
#include "core/memory_profiler.h"
#include "core/op.h"
#include "core/storage_version.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "mem/swap.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/launch_diagnostics.h"
#include "runtime/profiler/memory_history.h"
#include "runtime/profiler/profiler.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/runtime.h"
#include "runtime/tensor_placement.h"

namespace jittor {

DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, trace_py_var);
DECLARE_FLAG(int, use_threading);
DECLARE_RUNTIME_FLAG(bool, no_grad);
extern thread_local bool meta_construction;
EXTERN_LIB int get_autograd_policy();

struct DirectExecOptions {
    bool require_contiguous = true;
    bool require_zero_offset = true;
    bool allow_empty = false;
    bool check_autograd = true;
};

// Resolved physical device, logical TensorPlacement, and autograd stop-grad
// contract for direct-executed outputs, matching generic Op::init() / Var::Var().
//
// Operator-specific autograd note:
//   Default `stop_grad_output` reflects the generic `Op::init()` policy
//   (`no_grad || autograd_policy.stop_outputs_when_inputs_stopped`; non-float /
//   non-complex outputs are always stop_grad). Adopting dispatchers whose graph
//   `Fast*Op` explicitly forces `out->set_stop_grad()` (for example `FastSiluOp`
//   on stopped inputs or `FastLayerNormOp`) MUST set `target.stop_grad_output = true`
//   explicitly and verify direct-vs-graph autograd parity in unit tests.
struct DirectExecTarget {
    int dev_id = -1;
    // explicit_backend == false preserves native FollowRuntime placement without
    // setting the process-global sticky `explicit_tensor_placement_made` flag.
    TensorPlacement placement;
    bool stop_grad_output = true;
};

namespace cuda_direct_detail {

inline bool var_targets_cuda_direct(const Var* v) {
    if (!v) return false;
    if (v->placement.explicit_backend) {
        return v->placement.device.backend == BackendId::Cuda;
    }
    return runtime_use_cuda() && accelerator_backend_id() == BackendId::Cuda;
}

inline bool unicode_key_equals(PyObject* exact_unicode, PyObject* interned_key) {
    return exact_unicode == interned_key
        || PyUnicode_Compare(exact_unicode, interned_key) == 0;
}

// Strictly callback-free inspection of Python tensor wrapper/interception state.
// Never invokes user Python (__getattr__, __bool__, __hash__, __eq__, descriptors):
//   - Requires canonical plain type, canonical disabled __torch_function__, and
//     PyObject_GenericGetAttr.
//   - Iterates exact instance dictionaries via PyDict_Next (pure C, never calls
//     PyDict_GetItem) and rejects any non-exact-Unicode key immediately.
//   - Inspects instance dictionaries even on exact native jt.Var instances.
inline bool has_blocking_direct_wrapper_state(PyObject* obj) {
    if (!obj) return true;
    PyTypeObject* tp = Py_TYPE(obj);
    if (PREDICT_BRANCH_NOT_TAKEN(
            !is_canonical_plain_torch_type(tp, /*allow_param_and_buffer=*/true)
            || !is_canonical_disabled_torch_function(tp)
            || tp->tp_getattro != PyObject_GenericGetAttr)) {
        return true;
    }
    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
    static PyObject* k_jt_op_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_torch_dispatch = PyUnicode_InternFromString("__torch_dispatch__");
    static PyObject* k_torch_function = PyUnicode_InternFromString("__torch_function__");
    static PyObject* k_torch_0d = PyUnicode_InternFromString("_torch_0d");
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    static PyObject* k_force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static PyObject* k_data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
    static PyObject* k_attr_scalar = PyUnicode_InternFromString("scalar_marker");
    static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
    static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
    if (PREDICT_BRANCH_NOT_TAKEN(
            !k_wrapper_meta || !k_jt_op_dispatch || !k_torch_dispatch
            || !k_torch_function || !k_torch_0d || !k_ext_mutable
            || !k_force_cpu || !k_data_owner || !k_obj_state
            || !k_attr_scalar || !k_attr_data_owner || !k_attr_force_cpu)) {
        PyErr_Clear();
        return true;
    }
    if (PREDICT_BRANCH_NOT_TAKEN(tp != &PyjtVarHolder.ht_type)) {
        if (PyObject* attr = _PyType_Lookup(tp, k_wrapper_meta)) {
            if (attr != Py_None) return true;
        }
        if (PyObject* attr = _PyType_Lookup(tp, k_jt_op_dispatch)) {
            if (attr != Py_None) return true;
        }
        if (PyObject* attr = _PyType_Lookup(tp, k_torch_dispatch)) {
            if (attr != Py_None) return true;
        }
    }
    PyObject** dict_ptr = _PyObject_GetDictPtr(obj);
    if (!dict_ptr || !*dict_ptr) {
        return false;
    }
    PyObject* d = *dict_ptr;
    if (PREDICT_BRANCH_NOT_TAKEN(!PyDict_CheckExact(d))) {
        return true;
    }
    if (PyDict_GET_SIZE(d) == 0) {
        return false;
    }
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* val = nullptr;
    PyObject* raw_state = nullptr;
    while (PyDict_Next(d, &pos, &key, &val)) {
        if (PREDICT_BRANCH_NOT_TAKEN(!PyUnicode_CheckExact(key))) {
            return true;
        }
        if (unicode_key_equals(key, k_ext_mutable)) {
            continue;
        }
        if (unicode_key_equals(key, k_wrapper_meta)
                || unicode_key_equals(key, k_jt_op_dispatch)
                || unicode_key_equals(key, k_torch_dispatch)
                || unicode_key_equals(key, k_torch_function)
                || unicode_key_equals(key, k_data_owner)) {
            if (val != Py_None) return true;
            continue;
        }
        if (unicode_key_equals(key, k_torch_0d)
                || unicode_key_equals(key, k_force_cpu)) {
            if (val != Py_False && val != Py_None) return true;
            continue;
        }
        if (unicode_key_equals(key, k_obj_state)) {
            if (val != Py_None) {
                raw_state = val;
            }
            continue;
        }
    }
    if (raw_state != nullptr) {
        Py_INCREF(raw_state);
        PyObjHolder state_ref(raw_state);
        // Only read attributes on the canonical C-slot object-state type
        // (all three fields verified to be PyMemberDescr_Type, zero Python).
        if (!is_canonical_object_state_type(state_ref.obj)) {
            return true;
        }
        PyObjHolder owner(PyObject_GetAttr(state_ref.obj, k_attr_data_owner));
        if (!owner.obj || owner.obj != Py_None) {
            PyErr_Clear();
            return true;
        }
        PyObjHolder s_force_cpu(PyObject_GetAttr(state_ref.obj, k_attr_force_cpu));
        if (!s_force_cpu.obj
                || (s_force_cpu.obj != Py_False && s_force_cpu.obj != Py_None)) {
            PyErr_Clear();
            return true;
        }
        PyObjHolder s_scalar(PyObject_GetAttr(state_ref.obj, k_attr_scalar));
        if (!s_scalar.obj
                || (s_scalar.obj != Py_False && s_scalar.obj != Py_None)) {
            PyErr_Clear();
            return true;
        }
    }
    return false;
}

inline bool py_var_holder_precheck(PyObject* obj, VarHolder*& out_vh) {
    if (PREDICT_BRANCH_NOT_TAKEN(
            !obj || !PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)
            || !GET_INITED_FLAG(VarHolder, 1, obj)
            || has_blocking_direct_wrapper_state(obj))) {
        return false;
    }
    out_vh = GET_RAW_PTR(VarHolder, obj);
    return out_vh != nullptr;
}

inline bool validate_cuda_vh_callback_free(
    VarHolder* vh, Var*& out_var, int& out_dev, bool& out_explicit_placement,
    const DirectExecOptions& opts, bool allow_pending = false
) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (PREDICT_BRANCH_NOT_TAKEN(!vh || !vh->var)) return false;
    Var* v = vh->var;
    if (PREDICT_BRANCH_NOT_TAKEN(!var_targets_cuda_direct(v))) return false;
    if (PREDICT_BRANCH_NOT_TAKEN(v->is_meta || v->borrowed_storage || v->is_sharing()))
        return false;
    const bool finished = v->is_finished();
    if (PREDICT_BRANCH_NOT_TAKEN((!allow_pending && !finished) || (finished && v->input() != nullptr)))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_is_swapped)
            || v->flag(VarFlags::_kept)
            || v->flag(VarFlags::_host_resident)
            || v->flag(VarFlags::_graph_freed)
            || v->flag(VarFlags::_capture_dynamic_input)
            || v->flag(VarFlags::_first_order_only)
            || v->capture_owners != 0
            || v->flags.get(NodeFlags::_fetch)
            || v->grad_hook != nullptr)) {
        return false;
    }
    if (PREDICT_BRANCH_NOT_TAKEN(
            v->has_dynamic_shape() || v->has_unresolved_storage_layout())) {
        return false;
    }
    if (PREDICT_BRANCH_NOT_TAKEN(v->num < 0 || (!opts.allow_empty && v->num == 0))) {
        return false;
    }
    if (PREDICT_BRANCH_NOT_TAKEN((v->size == 0) != (v->num == 0))) {
        return false;
    }
    const int dev = finished ? v->device_id
        : (v->placement.explicit_backend ? v->placement.device.index
            : (v->device_id >= 0 ? v->device_id : current_device()));
    if (PREDICT_BRANCH_NOT_TAKEN(dev < 0 || dev >= 64 || dev >= get_device_count()))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            v->placement.explicit_backend
            && (v->placement.device.index != dev
                || (v->device_id >= 0 && v->device_id != dev))))
        return false;
    if (finished && PREDICT_BRANCH_NOT_TAKEN(
            v->size > 0
                ? (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
                    || v->allocator->device() != dev)
                : (v->allocator && (!v->allocator->is_cuda() || v->allocator->device() != dev)))) {
        return false;
    }
    if (opts.require_contiguous && PREDICT_BRANCH_NOT_TAKEN(!v->is_contiguous())) {
        return false;
    }
    if (opts.require_zero_offset && PREDICT_BRANCH_NOT_TAKEN(v->storage_offset_bytes != 0)) {
        return false;
    }
    if (opts.check_autograd && !runtime_flag_no_grad()) {
        if (PREDICT_BRANCH_NOT_TAKEN(v->autograd_alias != nullptr)) {
            v->refresh_alias_requires_grad();
            const auto& alias = v->autograd_alias;
            if (alias->stale_unrecorded_view()
                    || alias->custom_backward_view
                    || alias->requires_grad()) {
                return false;
            }
            if (!alias->created_without_grad
                    && alias->source
                    && alias->creation_version != alias->load_version()) {
                return false;
            }
        }
        if (PREDICT_BRANCH_NOT_TAKEN(vh->get_requires_grad())) {
            return false;
        }
        if ((get_autograd_policy() & 1) == 0) {
            // In native autograd policy, reversible freezing propagates
            // `_requires_grad_disabled` and retains forward-live producers;
            // only permanently stopped inputs produce an equivalent leaf.
            if (PREDICT_BRANCH_NOT_TAKEN(
                    v->flag(VarFlags::_requires_grad_disabled) || !v->is_stop_grad())) {
                return false;
            }
        }
    }
    out_var = v;
    out_dev = dev;
    out_explicit_placement = v->placement.explicit_backend;
    return true;
#else
    (void)vh; (void)out_var; (void)out_dev; (void)out_explicit_placement;
    (void)opts; (void)allow_pending;
    return false;
#endif
}

inline bool finalize_direct_target(
    int dev_id, bool any_input_explicit, DirectExecTarget& out_target
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const TensorPlacement scoped = current_tensor_placement();
    if (PREDICT_BRANCH_NOT_TAKEN(scoped.explicit_backend)) {
        if (scoped.device.backend != BackendId::Cuda || scoped.device.index != dev_id) {
            return false;
        }
    }
    out_target.dev_id = dev_id;
    if (any_input_explicit || scoped.explicit_backend) {
        out_target.placement = TensorPlacement(Device{BackendId::Cuda, dev_id});
    } else {
        out_target.placement = TensorPlacement();
    }
    out_target.stop_grad_output =
        runtime_flag_no_grad() || ((get_autograd_policy() & 1) != 0);
    return true;
#else
    (void)dev_id;
    (void)any_input_explicit;
    (void)out_target;
    return false;
#endif
}

inline bool compute_checked_direct_bytes(
    const NanoVector& shape, NanoString dtype, int64& out_num, int64& out_bytes
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!dtype.is_dtype())) return false;
    const int64 itemsize = static_cast<int64>(dtype.dsize());
    if (PREDICT_BRANCH_NOT_TAKEN(itemsize <= 0)) return false;
    constexpr int64 max_i64 = std::numeric_limits<int64>::max();
    int64 total = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        const int64 dim = shape[i];
        if (PREDICT_BRANCH_NOT_TAKEN(dim < 0)) return false;
        if (dim == 0) {
            total = 0;
        } else if (total > 0) {
            if (PREDICT_BRANCH_NOT_TAKEN(dim > max_i64 / total)) return false;
            total *= dim;
        }
    }
    if (total > 0 && PREDICT_BRANCH_NOT_TAKEN(itemsize > max_i64 / total)) {
        return false;
    }
    out_num = total;
    out_bytes = total * itemsize;
    return true;
}

// Restores an external caller's CUDA device on multi-GPU after all Jittor
// device/context scopes unwind and right before TryExecutorEntryScope unlocks.
struct CallerDeviceRestoreGuard {
    int caller_dev = -1;

    ~CallerDeviceRestoreGuard() noexcept {
#if defined(IS_CUDA) && !defined(IS_COREX)
        if (caller_dev >= 0) {
            const int prev = caller_dev;
            caller_dev = -1;
            try {
                const auto& bops = backend_ops(BackendId::Cuda);
                if (bops.caller_device && bops.restore_caller_device
                        && bops.caller_device() != prev) {
                    bops.restore_caller_device(prev);
                }
            } catch (...) {}
        }
#endif
    }

    CallerDeviceRestoreGuard() = default;
    CallerDeviceRestoreGuard(const CallerDeviceRestoreGuard&) = delete;
    CallerDeviceRestoreGuard& operator=(const CallerDeviceRestoreGuard&) = delete;
};

} // namespace cuda_direct_detail

// Pure, side-effect-free O(1) check of all process/runtime-wide gates for
// direct CUDA execution.
inline bool can_direct_exec_cuda_global() {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (PREDICT_BRANCH_NOT_TAKEN(accelerator_backend_id() != BackendId::Cuda))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(meta_construction))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            g_host_execution_scope_depth.load(std::memory_order_relaxed) != 0))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            check_graph || keep_graph || save_mem || use_threading
            || profiler_enable || profile_memory_enable
            || trace_py_var || V_ON(1)))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            graph_capture_active() || state_capture_active() || step_trace_active()
            || rematerialization_has_recording_owner()))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            capture_op_stacks.load(std::memory_order_relaxed) != 0))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            backward_storage_read_active_count.load(std::memory_order_relaxed) != 0))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(on_async_worker() || inside_executor()))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            async_exec_inflight.load(std::memory_order_acquire) != 0))
        return false;
    return true;
#else
    return false;
#endif
}

// Check global eligibility and drain any pending deferred async Python releases
// (or surface unobserved async worker errors) BEFORE borrowing any input Var*
// or extracting borrowed elements from mutable Python containers (e.g. list).
// On the idle fast path (`async_exec_inflight == 0` and no queued releases),
// `async_exec_wait()` performs only atomic loads with zero locks or waits.
inline bool prepare_direct_exec_cuda() {
    if (PREDICT_BRANCH_NOT_TAKEN(!can_direct_exec_cuda_global())) return false;
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    async_exec_wait();
    if (PREDICT_BRANCH_NOT_TAKEN(!can_direct_exec_cuda_global())) return false;
    return true;
#else
    return false;
#endif
}

// Prepared N-input PyObject* validation (NO deferred-release drain; strictly
// callback-free). Caller MUST have called `prepare_direct_exec_cuda()` BEFORE
// extracting borrowed pointers from any mutable Python container.
inline bool can_direct_exec_cuda_prepared(
    PyObject* const* objs, size_t n, Var** out_vars,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(n == 0 || !objs || !out_vars)) return false;
    for (size_t i = 0; i < n; ++i) {
        VarHolder* vh = nullptr;
        if (!cuda_direct_detail::py_var_holder_precheck(objs[i], vh)) return false;
    }
    int dev0 = -1;
    bool any_explicit = false;
    for (size_t i = 0; i < n; ++i) {
        VarHolder* vh = GET_RAW_PTR(VarHolder, objs[i]);
        int dev_i = -1;
        bool exp_i = false;
        if (!cuda_direct_detail::validate_cuda_vh_callback_free(
                vh, out_vars[i], dev_i, exp_i, opts)) {
            return false;
        }
        if (i == 0) {
            dev0 = dev_i;
        } else if (PREDICT_BRANCH_NOT_TAKEN(dev_i != dev0)) {
            return false;
        }
        any_explicit = any_explicit || exp_i;
    }
    return cuda_direct_detail::finalize_direct_target(dev0, any_explicit, out_target);
}

// Prepared N-input VarHolder* validation (NO deferred-release drain; strictly
// callback-free). Caller MUST have called `prepare_direct_exec_cuda()` BEFORE
// extracting borrowed VarHolder* pointers from any mutable Python container.
inline bool can_direct_exec_cuda_prepared(
    VarHolder* const* vhs, size_t n, Var** out_vars,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(n == 0 || !vhs || !out_vars)) return false;
    for (size_t i = 0; i < n; ++i) {
        if (PREDICT_BRANCH_NOT_TAKEN(!vhs[i])) return false;
        if (vhs[i]->python_owner
                && cuda_direct_detail::has_blocking_direct_wrapper_state(
                    vhs[i]->python_owner)) {
            return false;
        }
    }
    int dev0 = -1;
    bool any_explicit = false;
    for (size_t i = 0; i < n; ++i) {
        int dev_i = -1;
        bool exp_i = false;
        if (!cuda_direct_detail::validate_cuda_vh_callback_free(
                vhs[i], out_vars[i], dev_i, exp_i, opts)) {
            return false;
        }
        if (i == 0) {
            dev0 = dev_i;
        } else if (PREDICT_BRANCH_NOT_TAKEN(dev_i != dev0)) {
            return false;
        }
        any_explicit = any_explicit || exp_i;
    }
    return cuda_direct_detail::finalize_direct_target(dev0, any_explicit, out_target);
}

// Safe Python list/tuple sequence eligibility check: drains deferred async
// releases BEFORE reading any borrowed item from `seq`, preventing a deferred
// finalizer from mutating or clearing the list underneath borrowed pointers.
inline bool can_direct_exec_cuda_sequence(
    PyObject* seq, vector<Var*>& out_vars,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!seq)) return false;
    const bool is_list = PyList_Check(seq);
    const bool is_tuple = !is_list && PyTuple_Check(seq);
    if (PREDICT_BRANCH_NOT_TAKEN(!is_list && !is_tuple)) return false;
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    // Re-read sequence size & items AFTER prepare_direct_exec_cuda().
    const Py_ssize_t len = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (PREDICT_BRANCH_NOT_TAKEN(len <= 0)) return false;
    PyObject* const* items = is_list
        ? reinterpret_cast<PyListObject*>(seq)->ob_item
        : reinterpret_cast<PyTupleObject*>(seq)->ob_item;
    out_vars.resize(static_cast<size_t>(len));
    if (!can_direct_exec_cuda_prepared(
            items, static_cast<size_t>(len), out_vars.data(), out_target, opts)) {
        out_vars.clear();
        return false;
    }
    return true;
}

// Single-input PyObject* eligibility check (`obj` must be strongly owned by caller).
inline bool can_direct_exec_cuda(
    PyObject* obj, Var*& out_var, DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    PyObject* arr[1] = {obj};
    Var* vars[1] = {nullptr};
    if (!can_direct_exec_cuda_prepared(arr, 1, vars, out_target, opts)) return false;
    out_var = vars[0];
    return true;
}

// Single-input VarHolder* eligibility check (`vh` must remain alive across drain).
inline bool can_direct_exec_cuda(
    VarHolder* vh, Var*& out_var, DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    VarHolder* arr[1] = {vh};
    Var* vars[1] = {nullptr};
    if (!can_direct_exec_cuda_prepared(arr, 1, vars, out_target, opts)) return false;
    out_var = vars[0];
    return true;
}

// Two-input PyObject* eligibility check (positional args strongly owned by caller).
inline bool can_direct_exec_cuda(
    PyObject* a, PyObject* b, Var*& out_a, Var*& out_b,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    PyObject* arr[2] = {a, b};
    Var* vars[2] = {nullptr, nullptr};
    if (!can_direct_exec_cuda_prepared(arr, 2, vars, out_target, opts)) return false;
    out_a = vars[0];
    out_b = vars[1];
    return true;
}

// Two-input VarHolder* eligibility check.
inline bool can_direct_exec_cuda(
    VarHolder* a, VarHolder* b, Var*& out_a, Var*& out_b,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    VarHolder* arr[2] = {a, b};
    Var* vars[2] = {nullptr, nullptr};
    if (!can_direct_exec_cuda_prepared(arr, 2, vars, out_target, opts)) return false;
    out_a = vars[0];
    out_b = vars[1];
    return true;
}

// Three-input PyObject* eligibility check.
inline bool can_direct_exec_cuda(
    PyObject* a, PyObject* b, PyObject* c,
    Var*& out_a, Var*& out_b, Var*& out_c,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    PyObject* arr[3] = {a, b, c};
    Var* vars[3] = {nullptr, nullptr, nullptr};
    if (!can_direct_exec_cuda_prepared(arr, 3, vars, out_target, opts)) return false;
    out_a = vars[0];
    out_b = vars[1];
    out_c = vars[2];
    return true;
}

// Three-input VarHolder* eligibility check.
inline bool can_direct_exec_cuda(
    VarHolder* a, VarHolder* b, VarHolder* c,
    Var*& out_a, Var*& out_b, Var*& out_c,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    VarHolder* arr[3] = {a, b, c};
    Var* vars[3] = {nullptr, nullptr, nullptr};
    if (!can_direct_exec_cuda_prepared(arr, 3, vars, out_target, opts)) return false;
    out_a = vars[0];
    out_b = vars[1];
    out_c = vars[2];
    return true;
}

// N-input PyObject* eligibility check.
// Ownership contract: every `objs[i]` MUST remain strongly owned by the caller
// across `prepare_direct_exec_cuda()` (e.g. CPython vectorcall `args` array).
// For elements from a mutable Python list/tuple, use `can_direct_exec_cuda_sequence()`
// or call `prepare_direct_exec_cuda()` first and then `can_direct_exec_cuda_prepared()`.
inline bool can_direct_exec_cuda(
    PyObject* const* objs, size_t n, Var** out_vars,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    return can_direct_exec_cuda_prepared(objs, n, out_vars, out_target, opts);
}

// N-input VarHolder* eligibility check.
// Ownership contract: every `vhs[i]` MUST remain alive across `prepare_direct_exec_cuda()`.
// For elements from a mutable Python container, call `prepare_direct_exec_cuda()`
// before extraction and then validate via `can_direct_exec_cuda_prepared()`.
inline bool can_direct_exec_cuda(
    VarHolder* const* vhs, size_t n, Var** out_vars,
    DirectExecTarget& out_target,
    const DirectExecOptions& opts = DirectExecOptions()
) {
    if (PREDICT_BRANCH_NOT_TAKEN(!prepare_direct_exec_cuda())) return false;
    return can_direct_exec_cuda_prepared(vhs, n, out_vars, out_target, opts);
}

// Allocate a finished, materialized CUDA Var on `target.dev_id`, preserving
// logical `target.placement` (FollowRuntime vs explicit CUDA) and autograd
// stop-grad contract. Caller MUST hold an active DirectExecCudaScope on
// `target.dev_id` so primary context, real CUDA device, and compute stream tag
// are established before SFRL allocation.
inline VarPtr alloc_direct_cuda_var(
    const NanoVector& shape, NanoString dtype,
    const DirectExecTarget& target, bool is_scalar = false
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    USER_CHECK(!meta_construction)
        << "alloc_direct_cuda_var cannot run while meta construction is active";
    const int dev_id = target.dev_id;
    USER_CHECK(dev_id >= 0 && dev_id < 64 && dev_id < get_device_count())
        << "alloc_direct_cuda_var requires valid CUDA device id, got " << dev_id;
    int64 checked_num = 0;
    int64 checked_bytes = 0;
    USER_CHECK(cuda_direct_detail::compute_checked_direct_bytes(
            shape, dtype, checked_num, checked_bytes))
        << "alloc_direct_cuda_var shape or byte-size invalid/overflowed: shape="
        << shape << " dtype=" << dtype;
    const Device dev{BackendId::Cuda, dev_id};
    const bool stop_grad =
        target.stop_grad_output || (!dtype.is_float() && !dtype.is_complex());
    Var* v = nullptr;
    if (target.placement.explicit_backend) {
        v = new Var(shape, dtype, dev, is_scalar);
        if (!stop_grad) v->flags.set(NodeFlags::_stop_grad, 0);
    } else {
        // Native FollowRuntime placement: construct via standard Var ctor so we
        // never flip the global sticky `explicit_tensor_placement_made` flag.
        v = new Var(shape, dtype);
        v->device_id = dev_id;
        v->placement = TensorPlacement();
        v->flags.set(NodeFlags::_finished, 1);
        v->flags.set(NodeFlags::_stop_grad, stop_grad ? 1 : 0);
        v->set_flag(VarFlags::_stop_fuse, 1);
        if (is_scalar) v->set_flag(VarFlags::_is_scalar, 1);
    }
    v->liveness.forward.own();
    v->liveness.backward.own();
    v->liveness.pending.own();
    VarPtr vp;
    vp.ptr = v;
    ASSERT(vp->num == checked_num && vp->size == checked_bytes
           && ((vp->size == 0) == (vp->num == 0)));
    Allocator* alloc = get_allocator(dev, false);
    if (vp->size > 0) {
        Allocation buf(alloc, static_cast<size_t>(vp->size));
        adopt_var_allocation(vp.ptr, buf);
    } else {
        vp->allocator = alloc;
        vp->storage_capacity_bytes = 0;
        vp->storage_offset_bytes = 0;
        vp->allocation = 0;
        vp->mem_ptr = nullptr;
    }
    return vp;
#else
    (void)shape;
    (void)dtype;
    (void)target;
    (void)is_scalar;
    LOGf << "alloc_direct_cuda_var requires a CUDA build";
    return VarPtr();
#endif
}

// Exception-safe Python wrapping of a direct-executed VarPtr respecting the
// active PyTensorFrontendScope (native jt.Var or compat torch.Tensor).
// Keeps `vp` RAII-owned until `tp_alloc()` succeeds; MUST be called AFTER
// DirectExecCudaScope exits so Python allocation/GC cannot re-enter Jittor
// while execution locks or device overrides are held.
inline PyObject* wrap_direct_cuda_var(VarPtr&& vp) {
    PyObjHolder frontend_type(current_tensor_frontend_type());
    if (!frontend_type.obj) return nullptr;
    auto* vh_type = reinterpret_cast<PyTypeObject*>(frontend_type.obj);
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(move(vp));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    bind_python_tensor_owner(obj.obj);
    return obj.release();
}

// Exception-safe multi-output tuple wrapper: cleans up both partially filled
// tuple elements and remaining VarPtrs on allocation/binding failure.
inline PyObject* wrap_direct_cuda_vars(vector<VarPtr>&& vps) {
    PyObjHolder tup(PyTuple_New(static_cast<Py_ssize_t>(vps.size())));
    if (!tup.obj) return nullptr;
    for (size_t i = 0; i < vps.size(); ++i) {
        PyObject* item = wrap_direct_cuda_var(move(vps[i]));
        if (!item) return nullptr;
        PyTuple_SET_ITEM(tup.obj, static_cast<Py_ssize_t>(i), item);
    }
    return tup.release();
}

// Non-blocking-entry RAII launch scope for direct CUDA kernel execution.
// Acquires in strict order:
//   1. Non-blocking TryExecutorEntryScope (declines via ready()==false if contended)
//   2. Under executor ownership: stream ownership & recovery check (declines via
//      ready()==false if compute-stream ownership is not already held on this
//      thread or recovery sync is pending, avoiding `backend_compute_stream_acquire()`
//      under TryExecutorEntryScope + GIL; SFRL OOM retries and handoff-failure
//      recovery retain their necessary fallback synchronization)
//   3. PrimaryCtxVerifiedScope(dev_id) (fails closed on secondary CUcontext
//      before any device switch)
//   4. Multi-GPU real CUDA device verification + CallerDeviceRestoreGuard +
//      ScopedDeviceSwitchGuard (guards against external cudaSetDevice() bypassing
//      Jittor's tls_bound_device cache)
//   5. LaunchErrorScope (exact device & stream for async error diagnostics)
// Launch publication (`arm_launch()`) is deferred until immediately before the
// first kernel enqueue, so OOM allocations, empty no-ops, and declines never
// publish fictitious accelerator work.
class DirectExecCudaScope {
public:
    explicit DirectExecCudaScope(const DirectExecTarget& target)
        : try_entry_(),
          caller_dev_guard_(),
          target_(target),
          ready_(compute_ready(try_entry_.owns, target.dev_id)),
          dev_id_(ready_ ? target.dev_id : -1),
          primary_ctx_(dev_id_),
          device_guard_(),
          launch_guard_(),
          error_scope_active_(false),
          launched_(false),
          stream_{Device{BackendId::Cpu, -1}, nullptr} {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        if (!ready_) return;
        const int n_dev = get_device_count();
        if (n_dev > 1) {
            const auto& bops = backend_ops(BackendId::Cuda);
            if (!bops.caller_device || !bops.restore_caller_device) {
                ready_ = false;
                return;
            }
            const int actual_dev = bops.caller_device();
            if (actual_dev < 0) {
                ready_ = false;
                return;
            }
            caller_dev_guard_.caller_dev = actual_dev;
            if (actual_dev != dev_id_) {
                // Force real CUDA runtime binding and invalidate Jittor's TLS
                // device cache so an external cudaSetDevice() is never masked.
                bops.restore_caller_device(dev_id_);
                if (bops.caller_device() != dev_id_) {
                    ready_ = false;
                    return;
                }
            }
        }
        const int prev_dev = current_device();
        device_guard_.switch_to(dev_id_, prev_dev);
        stream_ = backend_stream(Device{BackendId::Cuda, dev_id_}, BackendStreamKind::Compute);
        new (&error_scope_storage_) LaunchErrorScope(
            Device{BackendId::Cuda, dev_id_},
            /*exact_stream=*/true,
            reinterpret_cast<uintptr_t>(stream_.handle));
        error_scope_active_ = true;
#endif
    }

    ~DirectExecCudaScope() noexcept {
        launch_guard_.finish_noexcept();
        destroy_error_scope();
    }

    DirectExecCudaScope(const DirectExecCudaScope&) = delete;
    DirectExecCudaScope& operator=(const DirectExecCudaScope&) = delete;

    inline bool ready() const noexcept { return ready_; }
    inline bool launched() const noexcept { return launched_; }
    inline int device_id() const noexcept { return dev_id_; }
    inline const DirectExecTarget& target() const noexcept { return target_; }
    inline BackendStream stream() const noexcept { return stream_; }

    inline VarPtr alloc_var(
        const NanoVector& shape, NanoString dtype, bool is_scalar = false
    ) const {
        ASSERT(ready_) << "DirectExecCudaScope::alloc_var requires ready() == true";
        return alloc_direct_cuda_var(shape, dtype, target_, is_scalar);
    }

    // Arm outstanding-device publication & launch diagnostics immediately
    // before the first kernel enqueue. Safe to call multiple times (idempotent).
    inline void arm_launch() {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        ASSERT(ready_) << "DirectExecCudaScope::arm_launch requires ready() == true";
        if (launched_) return;
        stream_ = launch_guard_.begin_compute(
            Device{BackendId::Cuda, dev_id_}, /*acquire_stream=*/false);
        launched_ = true;
#endif
    }

    // Convenience helper: arms launch right before invoking `fn()`.
    template <typename KernelFn>
    inline void enqueue(KernelFn&& fn) {
        arm_launch();
        std::forward<KernelFn>(fn)();
    }

    // Checked completion on the normal success path: propagates compute-stream
    // handoff errors rather than swallowing them. No-op when nothing launched.
    inline void complete() {
        if (launched_) {
            launch_guard_.complete();
        }
    }

private:
    static inline bool compute_ready(bool owns_entry, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        if (PREDICT_BRANCH_NOT_TAKEN(!owns_entry)) return false;
        if (PREDICT_BRANCH_NOT_TAKEN(
                dev_id < 0 || dev_id >= 64
                || meta_construction
                || accelerator_backend_id() != BackendId::Cuda
                || dev_id >= get_device_count())) {
            return false;
        }
        if (PREDICT_BRANCH_NOT_TAKEN(
                async_exec_inflight.load(std::memory_order_acquire) != 0
                || !backend_compute_stream_owned_here()
                || backend_compute_stream_needs_recovery()
                || graph_capture_active()
                || state_capture_active()
                || step_trace_active()
                || rematerialization_has_recording_owner())) {
            return false;
        }
        return true;
#else
        (void)owns_entry;
        (void)dev_id;
        return false;
#endif
    }

    inline void destroy_error_scope() noexcept {
        if (error_scope_active_) {
            reinterpret_cast<LaunchErrorScope*>(&error_scope_storage_)->~LaunchErrorScope();
            error_scope_active_ = false;
        }
    }

    // Member destruction order (strict reverse of declaration):
    //   1. ~DirectExecCudaScope() body: launch_guard_.finish_noexcept() while
    //      LaunchErrorScope is still active -> destroy LaunchErrorScope
    //   2. launch_guard_ (already finished -> no-op)
    //   3. device_guard_ (restores Jittor current_device if switched)
    //   4. primary_ctx_ (leaves PrimaryCtxVerifiedScope)
    //   5. caller_dev_guard_ (restores external caller CUDA device on multi-GPU)
    //   6. try_entry_ (releases entry_mutex)
    TryExecutorEntryScope try_entry_;
    cuda_direct_detail::CallerDeviceRestoreGuard caller_dev_guard_;
    DirectExecTarget target_;
    bool ready_;
    int dev_id_;
    PrimaryCtxVerifiedScope primary_ctx_;
    ScopedDeviceSwitchGuard device_guard_;
    DirectLaunchScope launch_guard_;
    typename std::aligned_storage<sizeof(LaunchErrorScope), alignof(LaunchErrorScope)>::type
        error_scope_storage_;
    bool error_scope_active_;
    bool launched_;
    BackendStream stream_;
};

// Execute a single-output direct CUDA launcher with airtight RAII lifetime:
//   - `launch` has signature `bool(Var* out, DirectExecCudaScope& scope)`.
//     Call `scope.arm_launch()` (or `scope.enqueue(...)`) immediately before
//     the first kernel enqueue; empty no-ops and declines return without arming.
//   - On decline (`return false`): freshly allocated output Var is destroyed
//     INSIDE DirectExecCudaScope (valid primary context and device, zero
//     SFRL/Var leak) and nullptr is returned for Fast*Op fallback.
//   - On exception: freshly allocated output Var is destroyed INSIDE
//     DirectExecCudaScope, DirectExecCudaScope unwinds cleanly (publishing
//     outstanding work if armed), and the exception propagates to the caller.
//   - On success (`return true`): `scope.complete()` publishes outstanding
//     devices if armed, and DirectExecCudaScope exits cleanly BEFORE
//     wrap_direct_cuda_var() allocates the Python wrapper.
template <typename LaunchFn>
inline PyObject* run_direct_cuda_single(
    const DirectExecTarget& target, const NanoVector& shape, NanoString dtype,
    LaunchFn&& launch, bool is_scalar = false
) {
    VarPtr out;
    {
        DirectExecCudaScope scope(target);
        if (PREDICT_BRANCH_NOT_TAKEN(!scope.ready())) return nullptr;
        VarPtr tmp = scope.alloc_var(shape, dtype, is_scalar);
        if (!launch(tmp.ptr, scope)) return nullptr;
        scope.complete();
        out = move(tmp);
    }
    return wrap_direct_cuda_var(move(out));
}

// Multi-output counterpart to run_direct_cuda_single().
// `launch` has signature `bool(vector<VarPtr>& outs, DirectExecCudaScope& scope)`.
template <typename LaunchFn>
inline PyObject* run_direct_cuda_multi(
    const DirectExecTarget& target, size_t n_outputs,
    const NanoVector* shapes, const NanoString* dtypes,
    LaunchFn&& launch, const bool* is_scalars = nullptr
) {
    vector<VarPtr> outs;
    {
        DirectExecCudaScope scope(target);
        if (PREDICT_BRANCH_NOT_TAKEN(!scope.ready())) return nullptr;
        vector<VarPtr> tmp;
        tmp.reserve(n_outputs);
        for (size_t i = 0; i < n_outputs; ++i) {
            tmp.push_back(scope.alloc_var(
                shapes[i], dtypes[i], is_scalars ? is_scalars[i] : false));
        }
        if (!launch(tmp, scope)) return nullptr;
        scope.complete();
        outs = move(tmp);
    }
    return wrap_direct_cuda_vars(move(outs));
}

} // namespace jittor
