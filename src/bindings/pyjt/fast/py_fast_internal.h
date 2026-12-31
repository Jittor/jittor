#pragma once
#include "bindings/pyjt/py_compat_fast.h"
#include "bindings/pyjt/py_converter.h"
#include "core/exec_runner.h"
#include "core/var_holder.h"
#include "core/grad.h"
#include "core/var_slices.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/py_type_lifetime.h"
#include "ops/op_register.h"
#include "ops/broadcast_to_op.h"
#include "core/op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/fuse_transpose_op.h"
#include "mem/allocator.h"
#include <array>
#include <cmath>
#include <cstring>
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/dispatch_context.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/float32_precision.h"
#include "runtime/async_exec.h"
#include "runtime/launch_diagnostics.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/profiler/profiler.h"
#include "runtime/runtime.h"
#include "runtime/tensor_placement.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/tier0_ops.h"
#include "codegen/nvrtc_compiler.h"
#include "mem/swap.h"
#include "ops/composite/index_bounds.h"
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <descrobject.h>
#include <unordered_map>
#include <unordered_set>

namespace jittor {

DECLARE_FLAG(int, auto_flush_ops);
DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
DECLARE_FLAG(string, nvcc_path);
#endif

// @pyjt(_bind_rocm_silu_provider)
PyObject* bind_rocm_silu_provider(PyObject* fallback, PyObject* checks, PyObject* types,
                                  PyObject* tracing, PyObject* header, PyObject* source);

namespace compat_fast_detail {

// Shared state bound by compat_fast_bind / compat_eager_arithmetic
extern PyObject* tracing_fn;
extern PyObject* concat_fallback_fn;
extern PyObject* concat_selector_state;
extern PyObject* getitem_selector_state;
#if PY_VERSION_HEX >= 0x03090000
extern PyObject* eager_tensor_type;
void maybe_install_eager_mean();
#endif

// CPython derives a builtin's qualified name and pickle reducer from
// __self__. A tuple makes it look like a method named "tuple.cat" and
// serializes the private fallback closure. Give each installation its own
// module state instead. Its only strong reference participates in cyclic GC.
struct PublicDispatch {
    PyObject* state;

    static PublicDispatch* get(PyObject* module) {
        return static_cast<PublicDispatch*>(PyModule_GetState(module));
    }
    static int traverse(PyObject* module, visitproc visit, void* arg) {
        if (auto* slot = get(module)) Py_VISIT(slot->state);
        return 0;
    }
    static int clear(PyObject* module) {
        if (auto* slot = get(module)) Py_CLEAR(slot->state);
        return 0;
    }
    static void release(void* module) {
        clear(static_cast<PyObject*>(module));
    }

    static PyObject* bind(PyMethodDef* method, PyObject* state, const char* path) {
        if (!state) return nullptr;
        static PyModuleDef definition = {
            PyModuleDef_HEAD_INIT, "jittor_core._dispatch", nullptr, sizeof(PublicDispatch),
            nullptr, nullptr, traverse, clear, release
        };
        PyObjHolder module;
        module.obj = PyModule_Create(&definition);
        if (!module.obj) return nullptr;
        PyObjHolder name;
        name.obj = PyUnicode_FromString(path);
        if (!name.obj) return nullptr;
        Py_INCREF(state);
        get(module.obj)->state = state;
        return PyCFunction_NewEx(method, module.obj, name.obj);
    }

    template<PyObject* (*Call)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*)>
    static PyObject* invoke(PyObject* module, PyObject* const* args, Py_ssize_t n, PyObject* kw) {
        auto* slot = get(module);
        if (!slot || !slot->state) {
            PyErr_SetString(PyExc_RuntimeError, "cleared Torch dispatch state");
            return nullptr;
        }
        return Call(slot->state, args, n, kw);
    }
};

// Shared helpers across fast modules
extern PyObject* eager_param_type;
bool extract_pending_host_f32(Var* v, float& out_f32);
PyObject* fast_chunk_impl(PyObject* self, int64 chunks, int64 dim,
                          PyObject* tensor_type, PyObject* param_type);
PyObject* fast_split_impl(PyObject* self, PyObject* split_size_or_sections, int64 dim,
                          PyObject* tensor_type, PyObject* param_type);
PyObject* fast_binary_plain_op(PyObject* a, PyObject* b, int op_kind,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id);
PyObject* fast_view_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n,
                             bool allow_copy = false, bool native_contig_ok = false);
PyObject* fast_expand_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n);
PyObject* fast_transpose_two_ints(PyObject* self, int64 d0, int64 d1);
PyObject* fast_permute_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n);
PyObject* fast_unsqueeze_int(PyObject* self, int64 dim);
PyObject* fast_squeeze_opt(PyObject* self, PyObject* dim_obj);
PyObject* fast_matmul_dispatch(PyObject* a, PyObject* b, bool is_bmm,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id,
                               PyObject* cublas_matmul_provider,
                               PyObject* cublas_bmm_provider);
PyObject* build_lt_linear_inference_shared(PyObject* x, PyObject* weight, PyObject* bias,
                                           PyObject* header, PyObject* source_fn);
PyObject* try_build_lt_linear_epilogue_consumer(PyObject* x, const char* act,
                                                int unary_op_id, PyObject* frontend_type);
bool cuda_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj, bool non_blocking = false);
bool cuda_fast_setitem_basic_impl(PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj);
PyObject* cuda_eager_stack_views(PyObject* tensors, int dim);
#if defined(IS_ROCM) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000
bool try_rocm_fresh_copy(PyObject* dst_obj, PyObject* src_obj);
#endif
bool cuda_fast_inplace_arith_impl(
    PyObject* dst_obj, PyObject* other_obj,
    double alpha, bool alpha_is_int, int64_t alpha_i64, int op_code);
bool concat_selector_unchanged();
bool getitem_selector_unchanged();
bool cached_retain_owner(PyTypeObject* type);
PyObject* make_py_var_typed(PyTypeObject* vh_type, VarPtr&& vp, bool schedule_pending);
PyObject* try_rocm_join(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                        int64 dim, NanoString dtype, bool& direct);
int rocm_clamp_tensor_admitted(PyObject* self, Var* x);
PyObject* try_rocm_fast_gelu(PyObject* x, Var* var, NanoString own, bool low);
bool try_defer_rocm_basic_setitem(PyObject* self, PyObject* value);

inline bool is_var(PyObject* value) {
    return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

inline bool op_has_control_deps(Op* op) {
    if (!op) return false;
    for (auto& e : op->_inputs) {
        if (e.reverse().index < 0) return true;
    }
    return false;
}

inline bool is_floating(NanoString dtype) {
    return dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32
        || dtype == ns_float64;
}

inline bool is_uint(NanoString dtype) {
    return dtype == ns_uint8 || dtype == ns_uint16 || dtype == ns_uint32
        || dtype == ns_uint64;
}

inline PyObject* none() {
    Py_INCREF(Py_None);
    return Py_None;
}

inline PyObject* not_implemented() {
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

inline PyObject* wrap_like(PyObject* self, VarHolder* holder) {
    unique_ptr<VarHolder> owned(holder);
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    return to_py_object<VarHolder*>(owned.release());
}

inline bool basic_item(PyObject* item) {
    if (PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis)
        return true;
    if (!PySlice_Check(item))
        return false;
    auto* slice = reinterpret_cast<PySliceObject*>(item);
    for (PyObject* bound : {slice->start, slice->stop, slice->step}) {
        if (bound != Py_None && !PyLong_CheckExact(bound) && !PyBool_Check(bound))
            return false;
    }
    return true;
}

inline bool exact_int(PyObject* value, int64& out) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    out = PyLong_AsLongLongAndOverflow(value, &overflow);
    return !overflow && !(out == -1 && PyErr_Occurred());
}

inline bool can_read_original_storage(Var* value) {
    auto version = value->peek_storage_version();
    return !version || (!version->value.load(std::memory_order_relaxed)
        && !version->externally_visible.load(std::memory_order_relaxed));
}

VarPtr matching_rotate_half_slices_owned(Var* upper_raw, Var* lower_raw, int64 dim,
                                         Var* neg_outer = nullptr, Op* neg_op = nullptr);
VarPtr matching_rotate_half_source_owned(Var* negative, Var* positive, int64 dim);
bool is_exact_canonical_frontend_var(PyObject* obj);

inline int positive_basic_item(PyObject* item) {
    if (PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis) return 1;
    if (!PySlice_Check(item)) return 0;
    auto* slice = reinterpret_cast<PySliceObject*>(item);
    for (PyObject* bound : {slice->start, slice->stop, slice->step})
        if (bound != Py_None && !PyLong_CheckExact(bound)) return 0;
    if (slice->step == Py_None) return 1;
    int overflow = 0;
    long long step = PyLong_AsLongLongAndOverflow(slice->step, &overflow);
    if (PyErr_Occurred()) return -1;
    return overflow > 0 || (overflow == 0 && step > 0);
}

struct ConcatAmpScope {
    int saved = amp_reg;
    ConcatAmpScope() { amp_reg |= amp_keep_reduce; }
    ~ConcatAmpScope() { amp_reg = saved; }
};

inline bool is_plain_frontend_var(PyObject* obj) {
#if PY_VERSION_HEX >= 0x03090000
    if (eager_tensor_type && Py_TYPE(obj) == reinterpret_cast<PyTypeObject*>(eager_tensor_type))
        return true;
    if (eager_param_type && Py_TYPE(obj) == reinterpret_cast<PyTypeObject*>(eager_param_type))
        return true;
#endif
    if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
    PyTypeObject* t = Py_TYPE(obj);
    static PyObject* fb_key = PyUnicode_InternFromString("_frontend_backend");
    return t == &PyjtVarHolder.ht_type
        || (t->tp_dict && PyDict_GetItem(t->tp_dict, fb_key) != nullptr);
}

// Only a direct, already materialized .data alias can be written without
// Python owner writeback. Recheck the storage on every call: assignment can
// replace either holder independently after the alias was created.
inline bool is_physical_data_alias(PyObject* obj, PyObject* owner, PyObject* state) {
    if (!is_plain_frontend_var(owner) || owner == obj) return false;
    static PyObject* k_path = PyUnicode_InternFromString("data_path");
    PyObject* path = PyObject_GetAttr(state, k_path);
    if (!path) { PyErr_Clear(); return false; }
    bool direct = PyTuple_CheckExact(path) && PyTuple_GET_SIZE(path) == 0;
    Py_DECREF(path);
    if (!direct) return false;
    auto* alias = GET_RAW_PTR(VarHolder, obj)->var;
    auto* base = GET_RAW_PTR(VarHolder, owner)->var;
    return alias && base && alias->is_finished() && base->is_finished()
        && alias->mem_ptr && alias->mem_ptr == base->mem_ptr
        && alias->shape == base->shape && alias->dtype() == base->dtype()
        && base->is_contiguous() && !base->flag(VarFlags::_execution_failed)
        && !base->flag(VarFlags::_kept) && alias->shares_allocation_with(base);
}

inline bool has_blocking_torch_wrapper_state(PyObject* obj, bool allow_physical_data = false) {
    PyObject** dict_ptr = _PyObject_GetDictPtr(obj);
    if (!dict_ptr || !*dict_ptr || PyDict_GET_SIZE(*dict_ptr) == 0)
        return false;
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    PyObject* d = *dict_ptr;
    if (PyDict_GET_SIZE(d) == 1 && PyDict_GetItem(d, k_ext_mutable) != nullptr)
        return false;
    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
    static PyObject* k_force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static PyObject* k_data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
    static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
    static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
    if (PyObject* meta = PyDict_GetItem(d, k_wrapper_meta)) {
        if (meta != Py_None) return true;
    }
    if (PyObject* force_cpu = PyDict_GetItem(d, k_force_cpu)) {
        if (force_cpu != Py_False && force_cpu != Py_None) return true;
    }
    if (PyObject* data_owner = PyDict_GetItem(d, k_data_owner)) {
        if (data_owner != Py_None) return true;
    }
    if (PyObject* state = PyDict_GetItem(d, k_obj_state)) {
        PyObject* owner = PyObject_GetAttr(state, k_attr_data_owner);
        if (!owner) { PyErr_Clear(); return true; }
        bool needs_writeback = owner != Py_None
            && !(allow_physical_data && is_physical_data_alias(obj, owner, state));
        Py_DECREF(owner);
        if (needs_writeback) return true;
        PyObject* s_force_cpu = PyObject_GetAttr(state, k_attr_force_cpu);
        if (!s_force_cpu) { PyErr_Clear(); return true; }
        int forced = PyObject_IsTrue(s_force_cpu);
        Py_DECREF(s_force_cpu);
        if (forced != 0) { PyErr_Clear(); return true; }
    }
    return false;
}

inline bool var_is_non_trainable_for_view(Var* v) {
    if (!v) return false;
    if (v->autograd_alias && v->autograd_alias->inherit_requires_grad)
        v->refresh_alias_requires_grad();
    return v->is_stop_grad() || (v->flag(VarFlags::_requires_grad_disabled) && !v->input());
}

inline bool var_holder_is_non_trainable_for_view(VarHolder* h) {
    if (runtime_flag_no_grad()) return true;
    if (!h || !var_is_non_trainable_for_view(h->var)) return false;
    if (h->view && h->view->base && h->view->base->var
            && !var_is_non_trainable_for_view(h->view->base->var))
        return false;
    return true;
}

inline bool is_fast_eager_accel_backend(BackendId b) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (b == BackendId::Cuda) return true;
#endif
#ifdef IS_ACL
    if (b == BackendId::Acl) return true;
#endif
    return false;
}

inline bool var_targets_cuda(const Var* v) {
    if (!v || accelerator_backend_id() != BackendId::Cuda) return false;
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Cuda;
    return runtime_use_cuda() != 0;
}

inline bool var_targets_accel(const Var* v, BackendId accel) {
    if (!v || accel == BackendId::Cpu) return false;
    if (v->placement.explicit_backend)
        return v->placement.device.backend == accel;
    return runtime_use_cuda() != 0;
}

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)

inline VarPtr alloc_cuda_var(const NanoVector& shape, NanoString dtype, int dev_id, bool is_scalar = false) {
    VarPtr vp(shape, dtype);
    if (is_scalar) vp->set_flag(VarFlags::_is_scalar, 1);
    Device dev{accelerator_backend_id(), dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    adopt_var_allocation(vp.ptr, buf);
    vp->placement = TensorPlacement(dev);
    vp->device_id = dev_id;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

// Roofline fusion-preservation threshold for eager elementwise CUDA ops.
// Tensors up to 2M elements (~4 MiB BF16/FP16, 8 MiB FP32) are host-dispatch
// latency bound and benefit 1.6-5.0x from eager launch; larger tensors are
// memory-bandwidth bound and must stay lazy so multi-op chains fuse.
constexpr int64 kMaxEagerElementwiseNumel = 2LL << 20;

#ifdef IS_ACL

inline bool acl_eager_var_placement_ok(const Var* v) {
    if (!v || !v->allocator) return false;
    const Device alloc_dev = allocation_device(v->allocator);
    if (alloc_dev.backend != BackendId::Acl || alloc_dev.index < 0 || alloc_dev.index >= 64)
        return false;
    if (v->placement.explicit_backend) {
        if (v->placement.device.backend != BackendId::Acl) return false;
        if (v->placement.device.index >= 0 && v->placement.device.index != alloc_dev.index)
            return false;
        return true;
    }
    if (!runtime_use_cuda()) return false;
    // Conservatively decline any explicit frontend placement scope (including
    // explicit ACL device indices) for implicit FollowRuntime inputs so the
    // standard placement resolver validates backend and device index identically.
    if (frontend_placement_request().explicit_backend) return false;
    return true;
}
#endif

inline bool can_eager_cuda_var(PyObject* obj, Var*& out_var, int& dev_id, bool check_grad = true) {
    if (keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_fast_eager_accel_backend(accelerator_backend_id())) return false;
    if (!is_plain_frontend_var(obj) || has_blocking_torch_wrapper_state(obj)) return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (!v || v->flag(VarFlags::_execution_failed)) return false;
    if (vh->view) {
        if (v->storage_offset_bytes != 0) return false;
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (check_grad && !runtime_flag_no_grad() && vh->get_requires_grad()) return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda()) return false;
    if (!v->is_contiguous() || v->device_id < 0 || v->num <= 0) return false;
    out_var = v;
    dev_id = v->device_id;
    return true;
}

struct FastEagerCudaScope {
    PrimaryCtxVerifiedScope primary_ctx_scope;
    TryExecutorEntryScope try_entry;
    std::unique_ptr<ExecutorEntryScope> slow_entry;
    // Member destruction order (reverse): error_scope -> launch_guard
    // (publishes outstanding devices & releases compute handoff while `d` is
    // still current and executor ownership is held) -> device_guard (restores
    // previous device even if a switch hook or begin_compute() throws) -> entry lock.
    ScopedDeviceSwitchGuard device_guard;
    DirectLaunchScope launch_guard;
    LaunchErrorScope error_scope;

    explicit FastEagerCudaScope(int d, bool stream = true)
        : primary_ctx_scope(
#if defined(IS_CUDA) && !defined(IS_COREX)
              (accelerator_backend_id() == BackendId::Cuda) ? d : -1
#else
              -1
#endif
          ),
          error_scope({accelerator_backend_id(), d}) {
        if (!PREDICT_BRANCH_NOT_TAKEN(!(try_entry.owns && d == current_device()
                && (!stream || backend_compute_stream_owned_here())))) {
            if (stream)
                launch_guard.begin_compute({accelerator_backend_id(), d}, false);
            return;
        }
        if (!try_entry.owns)
            slow_entry.reset(new ExecutorEntryScope());
        device_guard.switch_to(d, current_device());
        if (stream)
            launch_guard.begin_compute({accelerator_backend_id(), d}, true);
    }

    ~FastEagerCudaScope() = default;
    FastEagerCudaScope(const FastEagerCudaScope&) = delete;
    FastEagerCudaScope& operator=(const FastEagerCudaScope&) = delete;
};

struct EagerCudaLaunchScope {
    FastEagerCudaScope scope;
    explicit EagerCudaLaunchScope(int device) : scope(device, true) {}
};

struct EagerCudaStreamScope {
    FastEagerCudaScope scope;
    explicit EagerCudaStreamScope(int d) : scope(d, true) {}
};
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)

VarPtr try_eager_cuda_code(const NanoVector& shape, NanoString dtype, Var* const* inputs,
                           size_t count, NativeCudaCode kernel, const char* name);
void run_cat_pair(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_binary(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_silu_mul(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gelu(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_layer_norm(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_row_product(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gemv_16f(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gemv_16f_bias(Var* const* inputs, Var* out, const NativeCudaCode& kernel);

#if !defined(_WIN32)
Var* unwrap_ready_cuda_view(Var* v);
void run_eager_sgemm_nt(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gather_rows_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
void run_eager_gather_pairs_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel);
bool fast_mean_nvrtc_available();
bool fast_cublas_eager_available();
bool fast_cublas_eager_can_launch(int dev_id);
bool fast_mean_nvrtc_launch_mean(const float* x, float* out_mean, int64_t n, int dev_id);
bool fast_mean_nvrtc_launch_affine_mean(const float* src, float* dst, float* out_mean,
                                        int64_t n, float a, float b, int mode, int dev_id);
bool fast_mean_nvrtc_memset_zero_async(void* ptr, size_t nbytes, int dev_id);
bool fast_mean_nvrtc_memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id);
bool fast_mean_nvrtc_launch_index_add_dim0_f32(float* out, const void* idx, const float* val,
                                               const float* scale, int64_t E, int64_t N, int64_t C,
                                               float alpha, int has_scale, int has_alpha,
                                               int idx_i32, int dev_id);
#endif
#endif

} // namespace compat_fast_detail
} // namespace jittor
