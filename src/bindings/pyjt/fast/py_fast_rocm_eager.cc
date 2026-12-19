#include "bindings/pyjt/fast/py_fast_internal.h"

#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
#include "../../../../backends/rocm/runtime/fast_ops/eager.h"
#include "core/graph.h"
#include "core/memory_profiler.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/graph_pool.h"
#include <hip/hip_runtime.h>
#include <climits>
#include <optional>
#endif

namespace jittor {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
DECLARE_FLAG(int, trace_py_var);
DECLARE_FLAG(int, use_threading);
DECLARE_FLAG(bool, no_fuse);
DECLARE_FLAG(fast_shared_ptr<loop_options_t>, compile_options);
bool ordinary_rocm_scatter(PyObject* x);
namespace {
using namespace compat_fast_detail;
using namespace rocm_eager;

const Launchers* launches = nullptr;

bool active() {
    return runtime_use_cuda() && accelerator_backend_id() == BackendId::Rocm
        && !amp_reg && !keep_graph && !save_mem && !check_graph && !use_threading
        && !profiler_enable && !profile_memory_enable && !trace_py_var && !V_ON(1)
        && !graph_capture_active() && !state_capture_active() && !step_trace_active()
        && !rematerialization_has_recording_owner()
        && !async_exec_inflight.load(std::memory_order_acquire);
}

VarHolder* plain(PyObject* value) {
    if (!PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)
            || !is_canonical_plain_torch_type(Py_TYPE(value), /*allow_param_and_buffer=*/false)
            || !is_canonical_disabled_torch_function(Py_TYPE(value))
            || !GET_INITED_FLAG(VarHolder, 1, value)
            || Py_TYPE(value)->tp_getattro != PyObject_GenericGetAttr) return nullptr;
    // Wrapper tensors and special logical layout/ownership markers belong
    // to their Python owners. Do not read Python descriptors on this path.
    static auto* wrapper = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* jtd_key = PyUnicode_InternFromString("_jt_op_dispatch");
    static auto* tf_key = PyUnicode_InternFromString("__torch_function__");
    static auto* td_key = PyUnicode_InternFromString("__torch_dispatch__");
    static auto* scalar = PyUnicode_InternFromString("_torch_0d");
    static auto* data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static auto* cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static auto* state_key = PyUnicode_InternFromString("_torch_object_state");
    if (!wrapper || !jtd_key || !tf_key || !td_key || !scalar || !data_owner || !cpu || !state_key)
        return nullptr;
    auto** dict = _PyObject_GetDictPtr(value);
    for (auto* hook_key : {wrapper, jtd_key, td_key}) {
        auto* hook_attr = _PyType_Lookup(Py_TYPE(value), hook_key);
        if (hook_attr && hook_attr != Py_None) return nullptr;
    }
    if (dict && *dict) {
        for (auto* marker : {wrapper, jtd_key, tf_key, td_key, scalar, data_owner, cpu}) {
            auto* attr = PyDict_GetItem(*dict, marker);
            if (attr && attr != Py_None && attr != Py_False) return nullptr;
        }
        if (auto* raw_state = PyDict_GetItem(*dict, state_key); raw_state && raw_state != Py_None) {
            if (!is_canonical_object_state_type(raw_state)) return nullptr;
            Py_INCREF(value);
            PyObjHolder value_ref(value);
            Py_INCREF(raw_state);
            PyObjHolder state(raw_state);
            for (const char* field : {"scalar_marker", "data_owner", "force_cpu"}) {
                PyObjHolder attr;
                attr.obj = PyObject_GetAttrString(state.obj, field);
                if (!attr.obj) {
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
                    return nullptr;
                }
                if (attr.obj != Py_None && attr.obj != Py_False) return nullptr;
            }
            if (!GET_INITED_FLAG(VarHolder, 1, value)) return nullptr;
            dict = _PyObject_GetDictPtr(value);
            if (dict && *dict) {
                for (auto* marker : {wrapper, jtd_key, tf_key, td_key, scalar, data_owner, cpu}) {
                    auto* attr = PyDict_GetItem(*dict, marker);
                    if (attr && attr != Py_None && attr != Py_False) return nullptr;
                }
            }
        }
    }
    auto* holder = GET_RAW_PTR(VarHolder, value);
    auto* v = holder->var;
    if (!v || holder->has_view_provenance()
            || (v->autograd_alias && v->autograd_alias->source) || v->grad_hook
            || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_first_order_only) || v->capture_owners
            || v->num <= 0 || v->num > INT_MAX || !v->is_contiguous() || v->storage_offset_bytes
            || (!runtime_flag_no_grad() && (holder->get_requires_grad() || !v->is_stop_grad())))
        return nullptr;
    return holder;
}

// Loading may release the GIL. Do it before borrowing tensor metadata or
// taking the executor lock. The table is installed by the HIP extension.
bool can_launch(std::initializer_list<PyObject*> inputs) {
    if (!active()) return false;
    if (launches) return true;
    for (auto* input : inputs) {
        auto* holder = plain(input);
        if (!holder || !holder->var->is_finished() || !holder->var->allocator
                || !holder->var->allocator->is_cuda()) return false;
    }
    PyObjHolder module;
    module.obj = PyImport_ImportModule("jittor.backends.rocm.eager");
    if (!module.obj) return false;
    PyObjHolder load;
    load.obj = PyObject_GetAttrString(module.obj, "load");
    if (!load.obj) return false;
    PyObjHolder loaded;
    loaded.obj = PyObject_CallObject(load.obj, nullptr);
    return loaded.obj && launches && active();
}

bool ready(Var* v, Device device, Allocator* alloc) {
    return v->is_finished() && v->mem_ptr && v->allocator == alloc
        && v->device_id == device.index
        && (!v->placement.explicit_backend || v->placement == TensorPlacement(device));
}

bool dtype_for(NanoString dtype, Dtype& code, bool floats_only = true) {
    if (dtype == ns_float32) code = Dtype::Float;
    else if (dtype == ns_float16) code = Dtype::Half;
    else if (dtype == ns_bfloat16) code = Dtype::BFloat;
    else if (!floats_only && dtype == ns_int32) code = Dtype::Int;
    else if (!floats_only && dtype == ns_int64) code = Dtype::Long;
    else return false;
    return true;
}

struct LaunchScope {
    TryExecutorEntryScope entry;
    Device device{BackendId::Rocm, -1};
    Allocator* alloc = nullptr;
    BackendStream stream{};
    bool launched = false;

    LaunchScope() {
        if (!entry.owns || async_exec_inflight.load(std::memory_order_acquire)) return;
        device.index = current_device();
        auto ambient = frontend_placement_request();
        if (device.index < 0 || device.index >= 64
                || (ambient.explicit_backend && ambient != TensorPlacement(device))) return;
        if (graph_pool_allocator(device)) return;
        alloc = get_regular_allocator(device, false);
    }

    void begin() {
        if (!backend_compute_stream_owned_here()) backend_compute_stream_acquire();
        stream = backend_stream(device, BackendStreamKind::Compute);
        record_active_launch(stream);
        launched = true;
    }

    ~LaunchScope() {
        if (launched && device.index >= 0 && device.index < 64) {
            try {
                backend_compute_stream_release(1ull << device.index);
            } catch (const std::exception& error) {
                LOGe << "ROCm eager compute handoff failed: " << error.what();
            } catch (...) {}
        }
    }

    VarPtr output(const NanoVector& shape, NanoString dtype, TensorPlacement placement) {
        // LaunchScope already resolved the device. An inputless eager result
        // has no producer whose pending liveness needs to be finished. Keep
        // the ordinary constructor's placement and loop policy. In particular,
        // do not publish explicit placement for implicit native tensors.
        VarPtr out;
        if (placement.explicit_backend) {
            out = VarPtr(new Var(shape, dtype, device, false));
            out->set_flag(VarFlags::_placement_published, 0);
            out->set_flag(VarFlags::_stop_fuse, no_fuse);
            out->loop_options = compile_options;
        } else {
            out = VarPtr(shape, dtype);
            out->device_id = device.index;
            out->set_stop_grad();
        }
        out->placement = placement;
        CHECK(out->alloc(alloc));
        return out;
    }
};

PyObject* finish(PyObject* x, VarPtr&& result) {
    result->finish_pending_liveness();
    return make_py_var_typed(Py_TYPE(x), std::move(result), false);
}

VarHolder* still_plain(PyObject* value, Var* expected) {
    if (!expected || !PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)
            || !is_canonical_plain_torch_type(Py_TYPE(value), /*allow_param_and_buffer=*/false)
            || !is_canonical_disabled_torch_function(Py_TYPE(value))
            || !GET_INITED_FLAG(VarHolder, 1, value)
            || Py_TYPE(value)->tp_getattro != PyObject_GenericGetAttr) return nullptr;
    static auto* wrapper = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* jtd_key = PyUnicode_InternFromString("_jt_op_dispatch");
    static auto* tf_key = PyUnicode_InternFromString("__torch_function__");
    static auto* td_key = PyUnicode_InternFromString("__torch_dispatch__");
    static auto* scalar = PyUnicode_InternFromString("_torch_0d");
    static auto* data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static auto* cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    if (!wrapper || !jtd_key || !tf_key || !td_key || !scalar || !data_owner || !cpu) return nullptr;
    for (auto* hook_key : {wrapper, jtd_key, td_key}) {
        auto* hook_attr = _PyType_Lookup(Py_TYPE(value), hook_key);
        if (hook_attr && hook_attr != Py_None) return nullptr;
    }
    if (auto** dict = _PyObject_GetDictPtr(value); dict && *dict) {
        for (auto* marker : {wrapper, jtd_key, tf_key, td_key, scalar, data_owner, cpu}) {
            auto* attr = PyDict_GetItem(*dict, marker);
            if (attr && attr != Py_None && attr != Py_False) return nullptr;
        }
    }
    auto* holder = GET_RAW_PTR(VarHolder, value);
    auto* v = holder->var;
    if (v != expected || holder->has_view_provenance()
            || (v->autograd_alias && v->autograd_alias->source) || v->grad_hook
            || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_first_order_only) || v->capture_owners
            || v->num <= 0 || v->num > INT_MAX || !v->is_contiguous() || v->storage_offset_bytes
            || (!runtime_flag_no_grad() && (holder->get_requires_grad() || !v->is_stop_grad())))
        return nullptr;
    return holder;
}

bool affine(PyObject* value, NanoString x_dtype, const NanoVector& shape, VarPtr& tensor, float& scalar) {
    tensor = nullptr;
    if (value == Py_None) return true;
    if (PyFloat_CheckExact(value) || PyLong_CheckExact(value)) {
        scalar = PyFloat_AsDouble(value);
        return !PyErr_Occurred() && std::isfinite(scalar);
    }
    auto* holder = plain(value);
    if (!holder || holder->var->dtype() != x_dtype || holder->var->shape != shape) return false;
    tensor = VarPtr(holder->var);
    return true;
}

PyObject* run_index(PyObject* x_obj, int64 dim, PyObject* idx_obj, PyObject* src_obj, IndexOp op) {
    if (op == IndexOp::Add && backend_deterministic_algorithms_enabled())
        Py_RETURN_NONE;
    if (!(src_obj ? can_launch({idx_obj, src_obj}) : can_launch({x_obj, idx_obj}))) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    auto* xh = plain(x_obj);
    if (!xh) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    VarPtr x_guard(xh->var);
    auto* ih = plain(idx_obj);
    if (!ih) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    VarPtr ids_guard(ih->var);
    auto* sh = src_obj ? plain(src_obj) : nullptr;
    if (src_obj && !sh) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    VarPtr src_guard(sh ? sh->var : nullptr);
    if (!active()) Py_RETURN_NONE;
    xh = still_plain(x_obj, x_guard.ptr);
    ih = still_plain(idx_obj, ids_guard.ptr);
    sh = src_obj ? still_plain(src_obj, src_guard.ptr) : nullptr;
    if (!xh || !ih || (src_obj && !sh)) Py_RETURN_NONE;
    if (Py_TYPE(x_obj) != Py_TYPE(idx_obj) || (src_obj && Py_TYPE(x_obj) != Py_TYPE(src_obj))) Py_RETURN_NONE;
    auto* x = x_guard.ptr;
    auto* ids = ids_guard.ptr;
    auto* src = src_guard.ptr;
    const int rank = x->shape.size();
    if (dim < 0) dim += rank;
    Dtype dtype;
    if (dim < 0 || dim >= rank || ids->shape.size() != x->shape.size()
            || !dtype_for(x->dtype(), dtype, false)
            || (ids->dtype() != ns_int64 && ids->dtype() != ns_int32)
            || (src && (src->dtype() != x->dtype() || src->shape != ids->shape))) Py_RETURN_NONE;
    unsigned inner = 1;
    for (int axis = 0; axis < rank; ++axis) {
        if (axis != dim && x->shape[axis] != ids->shape[axis]) Py_RETURN_NONE;
        if (axis > dim) inner *= x->shape[axis];
    }
    LaunchScope scope;
    if (!scope.alloc || !ready(ids, scope.device, scope.alloc)
            || (src && !ready(src, scope.device, scope.alloc))) Py_RETURN_NONE;
    std::optional<PyTensorFrontendScope> frontend;
    VarPtr out;
    bool zero = false;
    if (!src) {
        if (!ready(x, scope.device, scope.alloc)) Py_RETURN_NONE;
        out = scope.output(ids->shape, x->dtype(), x->placement);
    } else {
        // Match the operand's dispatch placement even for an implicitly
        // placed destination inside a construction scope.
        const auto placement = x->placement.explicit_backend ? x->placement : current_tensor_placement();
        if (placement.explicit_backend && placement != TensorPlacement(scope.device)) Py_RETURN_NONE;
        // An in-place launch may not overtake a lazy reader, destroy data saved
        // for backward, or bypass the normal view/alias write protocol.
        // saved_storage_readers only traverses share_src, the share ring,
        // and downstream edges. With all three absent there is nothing to
        // scan, so do not allocate its traversal containers on this path.
        if (xh->views || x->share_src || x->share_next || !x->_outputs.empty()
                || (x->autograd_alias && x->autograd_alias->version.use_count() != 1)) Py_RETURN_NONE;
        auto version = x->peek_storage_version();
        if (version && version->externally_visible.load(std::memory_order_relaxed)) Py_RETURN_NONE;
        if (x->is_finished()) {
            if (!ready(x, scope.device, scope.alloc) || x == src || x == ids
                    || x->shares_allocation_with(src) || x->shares_allocation_with(ids)) Py_RETURN_NONE;
        } else {
            if (x->flag(VarFlags::_host_resident)) Py_RETURN_NONE;
            // Recognize a pending broadcast of a host-known +0, as made by
            // zeros_like. Unlike arbitrary pending inputs it needs no flush.
            PyObjHolder literal;
            literal.obj = pending_host_scalar(xh);
            if (!literal.obj) {
                if (PyErr_Occurred()) return nullptr;
                Py_RETURN_NONE;
            }
            if (!PyFloat_CheckExact(literal.obj) || PyFloat_AS_DOUBLE(literal.obj) != 0.0
                    || std::signbit(PyFloat_AS_DOUBLE(literal.obj))) Py_RETURN_NONE;
            zero = true;
        }
        frontend.emplace(x_obj, nullptr, 0, false);
        xh->check_inplace_autograd();
        if (zero) out = scope.output(x->shape, x->dtype(), x->placement);
    }
    check_backward_storage_read(ids);
    if (!zero) check_backward_storage_read(x);
    if (src) check_backward_storage_read(src);
    auto* fault = device_index_fault();
    void* dst = out ? out->mem_ptr : x->mem_ptr;
    // A fresh zero destination has no old data to load. A last-axis FP32
    // row that fits in LDS can be accumulated and initialized in one launch.
    const auto width = x->shape[dim];
    const auto index_width = ids->shape[dim];
    const bool zero_row = zero && op == IndexOp::Add && dtype == Dtype::Float
        && inner == 1 && width >= 256 && width <= 4096 && index_width <= width
        && index_width >= 256 && ids->num / index_width >= 32;
    scope.begin();
    if (zero && !zero_row) {
        const auto status = hipMemsetAsync(dst, 0, x->size, static_cast<hipStream_t>(scope.stream.handle));
        CHECK(status == hipSuccess) << hipGetErrorString(status);
    }
    launches->index(scope.stream.handle, dtype, ids->dtype() == ns_int64,
        src ? src->mem_ptr : x->mem_ptr, ids->mem_ptr, dst, ids->num,
        width, index_width, inner, dim, zero_row ? IndexOp::ZeroAdd : op, fault);
    if (!src) return finish(x_obj, std::move(out));
    if (zero) {
        out->finish_pending_liveness();
        VarHolder replacement(std::move(out));
        xh->assign(&replacement);
    } else {
        xh->record_inplace_write();
    }
    Py_INCREF(x_obj);
    return x_obj;
}
} // namespace
#endif

PyObject* rocm_eager_factory(PyObject* reference_or_shape, PyObject* tensor_type,
                             const char* dtype_name, int device, int fill) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!active() || !PyType_Check(tensor_type) || fill < -1 || fill > 1) Py_RETURN_NONE;
    auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!PyType_IsSubtype(type, &PyjtVarHolder.ht_type)
            || type->tp_getattro != PyObject_GenericGetAttr
            || type->tp_setattro != PyObject_GenericSetAttr) Py_RETURN_NONE;
    NanoVector shape;
    NanoString dtype;
    if (Py_TYPE(reference_or_shape) == type) {
        auto* h = plain(reference_or_shape);
        if (!h || !active() || !h->var->placement.explicit_backend
                || h->var->placement.device.backend != BackendId::Rocm) {
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_NONE;
        }
        shape = h->var->shape;
        dtype = h->var->dtype();
        if (device == -2) device = h->var->placement.device.index;
    } else {
        if (device < -1) Py_RETURN_NONE;
        auto* value = reference_or_shape;
        if (!PyTuple_CheckExact(value) && !PyList_CheckExact(value)) Py_RETURN_NONE;
        const auto rank = Py_SIZE(value);
        if (rank <= 0 || rank > 10) Py_RETURN_NONE;
        auto** dims = PySequence_Fast_ITEMS(value);
        int64 total = 1;
        for (Py_ssize_t i = 0; i < rank; ++i) {
            int64 dim;
            if (!exact_int(dims[i], dim) || dim <= 0
                    || total > INT_MAX / dim) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            total *= dim;
            shape.push_back(dim);
        }
    }
    if (*dtype_name) {
        if (!strcmp(dtype_name, "float32")) dtype = ns_float32;
        else if (!strcmp(dtype_name, "float16")) dtype = ns_float16;
        else if (!strcmp(dtype_name, "bfloat16")) dtype = ns_bfloat16;
        else if (!strcmp(dtype_name, "float64")) dtype = ns_float64;
        else if (!strcmp(dtype_name, "int64")) dtype = ns_int64;
        else if (!strcmp(dtype_name, "int32")) dtype = ns_int32;
        else if (!strcmp(dtype_name, "int16")) dtype = ns_int16;
        else if (!strcmp(dtype_name, "int8")) dtype = ns_int8;
        else if (!strcmp(dtype_name, "uint8")) dtype = ns_uint8;
        else if (!strcmp(dtype_name, "bool")) dtype = ns_bool;
        else Py_RETURN_NONE;
    }
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16
            && dtype != ns_float64 && dtype != ns_int64 && dtype != ns_int32
            && dtype != ns_int16 && dtype != ns_int8 && dtype != ns_uint8 && dtype != ns_bool)
        Py_RETURN_NONE;
    const int current = current_device();
    if (device < 0) device = current;
    if (device < 0 || device != current) Py_RETURN_NONE;
    const TensorPlacement placement(Device{BackendId::Rocm, device});
    // With gradients globally disabled these inputless scalar/empty
    // constructors need only construction placement. The result is wrapped
    // explicitly in `type`; neither constructor uses frontend precision.
    // In grad mode retain the full frontend policy (including the scalar
    // broadcast's autograd initialization).
    std::optional<PyTensorFrontendScope> frontend;
    if (!runtime_flag_no_grad()) frontend.emplace(type);
    TensorPlacementScope placement_scope(placement);
    VarPtr result;
    if (fill == -1) {
        static auto empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
        result = empty(shape, dtype);
        if (!result->is_stop_grad()) result->set_flag(VarFlags::_requires_grad_disabled);
    } else {
        // Keep a pending broadcast of a literal, rather than launching a fill.
        // run_index can consume this directly without reading old storage.
        static auto array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
        static auto broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
        uint64_t bits = fill;
        // All supported scalar representations fit in the inline ArrayOp.
        if (fill) {
            if (dtype == ns_float32) bits = 0x3f800000;
            else if (dtype == ns_float64) bits = 0x3ff0000000000000ULL;
            else if (dtype == ns_float16) bits = 0x3c00;
            else if (dtype == ns_bfloat16) bits = 0x3f80;
        }
        auto scalar = array(&bits, NanoVector(), dtype);
        result = broadcast(scalar, shape, NanoVector());
        result->set_flag(VarFlags::_is_constant);
        result->set_flag(VarFlags::_is_scalar, 0);
        result->set_stop_grad();
    }
    PyObjHolder obj;
    obj.obj = make_py_var_typed(type, std::move(result), true);
    if (!obj.obj) return nullptr;
    static auto* mutable_key = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    if (PyObject_SetAttr(obj.obj, mutable_key, Py_True) < 0) return nullptr;
    return obj.release();
#else
    (void)reference_or_shape; (void)tensor_type; (void)dtype_name; (void)device; (void)fill;
    Py_RETURN_NONE;
#endif
}

void bind_rocm_eager_launchers(PyObject* capsule) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    const auto* table = static_cast<const rocm_eager::Launchers*>(
        PyCapsule_GetPointer(capsule, rocm_eager::capsule_name));
    if (!table) {
        PyErr_Clear();
        throw std::invalid_argument("invalid ROCm eager launchers capsule");
    }
    launches = table;
#else
    (void)capsule;
#endif
}

PyObject* rocm_eager_gelu(PyObject* input, bool tanh) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!can_launch({input})) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    auto* holder = plain(input);
    Dtype dtype;
    if (!holder || !active() || !dtype_for(holder->var->dtype(), dtype)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    auto* x = holder->var;
    LaunchScope scope;
    if (!scope.alloc || !ready(x, scope.device, scope.alloc)) Py_RETURN_NONE;
    check_backward_storage_read(x);
    auto out = scope.output(x->shape, x->dtype(), x->placement);
    scope.begin();
    launches->gelu(scope.stream.handle, dtype, x->mem_ptr, out->mem_ptr, x->num, tanh);
    return finish(input, std::move(out));
#else
    (void)input; (void)tanh;
    Py_RETURN_NONE;
#endif
}

PyObject* rocm_eager_softmax(PyObject* input, int64 dim, bool zero_neg_inf) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!can_launch({input})) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    auto* holder = plain(input);
    Dtype dtype;
    if (!holder || !active() || !dtype_for(holder->var->dtype(), dtype)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    auto* x = holder->var;
    const int rank = x->shape.size();
    if (!rank || (dim != -1 && dim != rank - 1)) Py_RETURN_NONE;
    const int64 width = x->shape[rank - 1];
    if (width <= 0 || width > 4096) Py_RETURN_NONE;
    LaunchScope scope;
    if (!scope.alloc || !ready(x, scope.device, scope.alloc)) Py_RETURN_NONE;
    check_backward_storage_read(x);
    auto out = scope.output(x->shape, x->dtype(), x->placement);
    scope.begin();
    launches->softmax(scope.stream.handle, dtype, x->mem_ptr, out->mem_ptr,
                      x->num / width, width, zero_neg_inf);
    return finish(input, std::move(out));
#else
    (void)input; (void)dim; (void)zero_neg_inf;
    Py_RETURN_NONE;
#endif
}

PyObject* rocm_eager_layer_norm(PyObject* input, NanoVector normalized, PyObject* weight,
                                 PyObject* bias, double eps) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!std::isfinite(float(eps)) || float(eps) <= 0) Py_RETURN_NONE;
    if (!can_launch({input})) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    auto* holder = plain(input);
    Dtype dtype;
    if (!holder || !active() || !dtype_for(holder->var->dtype(), dtype)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    VarPtr x_guard(holder->var);
    auto* x = x_guard.ptr;
    const NanoString x_dtype = x->dtype();
    const int dims = normalized.size();
    const int rank = x->shape.size();
    if (!dims || dims > rank) Py_RETURN_NONE;
    int64 width = 1;
    for (int axis = 0; axis < dims; ++axis) {
        if (normalized[axis] != x->shape[rank - dims + axis] || normalized[axis] <= 0) Py_RETURN_NONE;
        width *= normalized[axis];
        if (width > 4096) Py_RETURN_NONE;
    }
    VarPtr w_guard, b_guard;
    float scale = 1.f, shift = 0.f;
    if (!affine(weight, x_dtype, normalized, w_guard, scale)
            || !affine(bias, x_dtype, normalized, b_guard, shift)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    Var* w = w_guard.ptr;
    Var* b = b_guard.ptr;
    if (!active() || !still_plain(input, x)
            || x->dtype() != x_dtype || (int)x->shape.size() != rank
            || (w && (!still_plain(weight, w) || w->dtype() != x_dtype || w->shape != normalized))
            || (b && (!still_plain(bias, b) || b->dtype() != x_dtype || b->shape != normalized)))
        Py_RETURN_NONE;
    for (int axis = 0; axis < dims; ++axis)
        if (normalized[axis] != x->shape[rank - dims + axis]) Py_RETURN_NONE;
    LaunchScope scope;
    if (!scope.alloc || !ready(x, scope.device, scope.alloc)
            || (w && !ready(w, scope.device, scope.alloc))
            || (b && !ready(b, scope.device, scope.alloc))) Py_RETURN_NONE;
    check_backward_storage_read(x);
    if (w) check_backward_storage_read(w);
    if (b) check_backward_storage_read(b);
    auto out = scope.output(x->shape, x->dtype(), x->placement);
    scope.begin();
    launches->layer_norm(scope.stream.handle, dtype, x->mem_ptr, out->mem_ptr,
        w ? w->mem_ptr : nullptr, b ? b->mem_ptr : nullptr, scale, shift,
        x->num / width, width, eps);
    return finish(input, std::move(out));
#else
    (void)input; (void)normalized; (void)weight; (void)bias; (void)eps;
    Py_RETURN_NONE;
#endif
}

PyObject* rocm_eager_gather(PyObject* x, int64 dim, PyObject* index) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    return run_index(x, dim, index, nullptr, rocm_eager::IndexOp::Gather);
#else
    (void)x; (void)dim; (void)index;
    Py_RETURN_NONE;
#endif
}

PyObject* rocm_eager_scatter_inplace(PyObject* x, int64 dim, PyObject* index, PyObject* src, bool add) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!ordinary_rocm_scatter(x)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    return run_index(x, dim, index, src, add ? rocm_eager::IndexOp::Add : rocm_eager::IndexOp::Scatter);
#else
    (void)x; (void)dim; (void)index; (void)src; (void)add;
    Py_RETURN_NONE;
#endif
}
} // namespace jittor
