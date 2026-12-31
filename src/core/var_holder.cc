// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <unordered_set>
#include <unordered_map>
#include <list>
#include <algorithm>
#include <sstream>
#include <cstdio>
#include <limits>
#include "core/var_holder.h"
#include "ops/composite/tape_op.h"
#include "core/step_readouts.h"
#include "ops/layout_propagation.h"
#include "core/var.h"
#include "core/executor.h"
#include "core/exec_runner.h"
#include "core/event_queue.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/tensor_placement.h"
#include "runtime/async_exec.h"
#include "runtime/graph_capture.h"
#include "core/graph.h"
#include "core/grad.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "mem/allocator/foreign_allocator.h"
#include "mem/allocator/sfrl_allocator.h"
#include "ops/op_register.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/fuse_transpose_op.h"
#include "ops/composite/reshape_op.h"
#include "ops/composite/clone_op.h"
#include "ops/composite/tape_op.h"
#include "ops/composite/strided_view_op.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/setitem_op.h"
#include "ops/composite/indexed_storage_write_cuda.h"
#include "type/fp16_compute.h"
#include "mem/swap.h"
#include "runtime/executor_entry.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/holder_state.h"
#include "runtime/jit_policy.h"
#include "runtime/submission_pipeline.h"
#include "bindings/pyjt/py_converter.h"
#include "ops/composite/fetch_op.h"
#include "mem/mem_info.h"

namespace jittor {

EXTERN_LIB void register_cleanup_callback(void (*cb)());

static inline bool may_have_saved_storage_readers(const Var* v) noexcept {
    return async_exec_inflight.load(std::memory_order_acquire) != 0
        || live_foreign_allocations.load(std::memory_order_acquire) > 0
        || atomic_load_acquire_ptr(&v->share_src) != nullptr
        || atomic_load_acquire_ptr(&v->share_next) != nullptr
        || !v->_outputs.empty();
}

static inline bool any_may_have_saved_storage_readers(const vector<Var*>& vars) noexcept {
    if (PREDICT_BRANCH_NOT_TAKEN(async_exec_inflight.load(std::memory_order_acquire) != 0
            || live_foreign_allocations.load(std::memory_order_acquire) > 0))
        return true;
    for (const Var* v : vars) {
        if (atomic_load_acquire_ptr(&v->share_src) != nullptr
                || atomic_load_acquire_ptr(&v->share_next) != nullptr
                || !v->_outputs.empty())
            return true;
    }
    return false;
}

namespace {
struct VarDataOwner {
    PyObject* holder;
    Var* var;
    VarStoragePtr storage;
};
}

static void free_var_data_owner(PyObject* capsule) {
    auto owner = (VarDataOwner*)PyCapsule_GetPointer(capsule, "jittor.var_data");
    if (!owner) return;
    owner->var->release_both_liveness();
    Py_XDECREF(owner->holder);
    delete owner;
}

PyObject* new_var_data_owner(VarHolder* vh) {
    auto owner = std::unique_ptr<VarDataOwner>(
        new VarDataOwner{GET_OBJ_FROM_RAW_PTR(vh), vh->var, {}});
    auto* var = owner->var;
    // Keeping the Var alive is not enough: a later CUDA consumer can migrate
    // it back to the device and release the host block exported by .data.
    // Pin that exact VarStorage independently of the Var's current storage.
    if (var->mem_ptr) {
        owner->storage = pin_var_storage(var);
        CHECK(owner->storage) << "Cannot retain storage exported by Var.data";
    }
    owner->var->own_both_liveness();
    Py_INCREF(owner->holder);
    auto capsule = PyCapsule_New((void*)owner.get(), "jittor.var_data",
        &free_var_data_owner);
    if (!capsule) {
        owner->var->release_both_liveness();
        Py_DECREF(owner->holder);
        return nullptr;
    }
    var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
    owner.release();
    return capsule;
}

extern thread_local bool meta_construction;

bool set_meta_construction(bool enabled) {
    bool previous = meta_construction;
    meta_construction = enabled;
    return previous;
}

DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
// Validate before constructing a Var: Var::numel and storage_span_bytes use
// signed arithmetic and assume their shape/stride metadata already fits.
int64 checked_meta_product(int64 a, int64 b, const char* context = "meta metadata overflow") {
    USER_CHECK(a >= 0 && b >= 0
        && (!a || b <= std::numeric_limits<int64>::max() / a))
        << context;
    return a * b;
}

int64 checked_meta_sum(int64 a, int64 b, const char* context = "meta metadata overflow") {
    USER_CHECK(a >= 0 && b >= 0 && b <= std::numeric_limits<int64>::max() - a)
        << context;
    return a + b;
}

void checked_meta_dense_shape(const vector<int64>& shape, int64 itemsize) {
    USER_CHECK(shape.size() <= NanoVector::max_tensor_rank)
        << "meta tensor rank exceeds the native limit";
    int64 elements = 1;
    for (auto extent : shape) {
        USER_CHECK(extent >= 0) << "meta tensor requires non-negative dimensions";
        elements = checked_meta_product(elements, extent,
            "Storage size calculation overflowed: integer multiplication overflow");
    }
    checked_meta_product(elements, itemsize,
        "Storage size calculation overflowed: byte size exceeds int64");
    int64 dense_stride = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i)
        dense_stride = checked_meta_product(dense_stride, shape[i] ? shape[i] : int64(1),
            "Storage size calculation overflowed: stride product exceeds int64");
}

int64 checked_meta_span(const vector<int64>& shape, const vector<int64>& strides, int64 itemsize) {
    USER_CHECK(shape.size() == strides.size())
        << "meta_strided_view shape and stride rank must match";
    int64 elements = 1;
    for (uint i = 0; i < shape.size(); ++i) {
        USER_CHECK(shape[i] >= 0 && strides[i] >= 0)
            << "meta_strided_view requires non-negative dimensions and strides";
        elements = checked_meta_product(elements, shape[i], "meta_strided_view metadata overflow");
    }
    checked_meta_product(elements, itemsize, "meta_strided_view metadata overflow");
    // Dense-stride normalization traverses dimensions from the right, even
    // for an empty tensor. Keep its intermediate products representable too.
    int64 dense_stride = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i)
        dense_stride = checked_meta_product(dense_stride, shape[i], "meta_strided_view metadata overflow");
    if (!elements) return 0;
    int64 span = 1;
    for (uint i = 0; i < shape.size(); ++i)
        span = checked_meta_sum(span,
            checked_meta_product(shape[i] - 1, strides[i], "meta_strided_view metadata overflow"),
            "meta_strided_view metadata overflow");
    checked_meta_product(span, itemsize, "meta_strided_view metadata overflow");
    return span;
}

// Public getters repack these values into NanoVector. Reject values whose
// packed width cannot round-trip, even when a singleton dimension uses no span.
NanoVector meta_layout_vector(const vector<int64>& values) {
    NanoVector result;
    for (auto value : values) {
        USER_CHECK(value >= 0 && value < (int64(1) << 61))
            << "Storage size calculation overflowed: unsupported packed width";
        result.push_back(value);
    }
    return result;
}

struct MetaToOp final : Op {
    Var* source;
    Var* output;
    NanoVector out_shape;
    NanoVector out_strides;
    bool has_strides;
    MetaToOp(Var* source, NanoString dtype, NanoVector shape,
             NanoVector strides, bool has_strides)
        : source(source), out_shape(shape), out_strides(strides), has_strides(has_strides) {
        set_flag(OpFlags::_manual_set_vnbb);
        output = create_output(shape, dtype);
        output->is_meta = true;
        output->device_id = -1;
        output->placement = TensorPlacement{};
        if (has_strides)
            output->set_storage_strides(out_strides);
    }
    const char* name() const override { return "meta_to"; }
    bool allows_real_inputs_in_meta() const override { return true; }
    void infer_shape() override {
        output->set_shape(out_shape);
        if (has_strides)
            output->set_storage_strides(out_strides);
    }
    void run() override {
        USER_ERROR << "Cannot execute meta_to: no data storage";
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override {
        (void)out;
        (void)v;
        if (v_index != 0) return nullptr;
        if (source->is_meta) {
            if (dout->dtype() == source->dtype()) return dout;
            static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
            return make_unary(dout, source->dtype());
        }
        USER_ERROR << "Cannot differentiate through real-to-meta conversion";
        return nullptr;
    }
};

// Deliberately graph-only: its edges own the source even after the caller
// drops the base holder. Its definition has no implementation or kernel.
struct MetaStridedViewOp final : Op {
    Var* base;
    Var* output;
    NanoVector view_shape, view_strides;
    size_t byte_offset;
    MetaStridedViewOp(Var* base, NanoVector shape, NanoVector strides, size_t offset)
        : base(base), view_shape(shape), view_strides(strides), byte_offset(offset) {
        set_stop_grad();
        set_flag(OpFlags::_manual_set_vnbb);
        output = create_output(shape, base->dtype());
        output->is_meta = true;
    }
    const char* name() const override { return "meta_strided_view"; }
    bool is_storage_view() const override { return true; }
    void infer_shape() override {
        output->set_shape(view_shape);
        output->storage_strides = view_strides;
        output->share_with(base, byte_offset);
    }
    void run() override {
        USER_ERROR << "Cannot execute meta_strided_view: no data storage";
    }
};
}

VarPtr make_meta_empty_var(vector<int64> shape, NanoString dtype, vector<int64> strides) {
    const bool has_strides = !strides.empty();
    if (has_strides) {
        USER_CHECK(shape.size() <= NanoVector::max_tensor_rank)
            << "meta tensor rank exceeds the native limit";
        checked_meta_span(shape, strides, dtype.dsize());
    } else {
        checked_meta_dense_shape(shape, dtype.dsize());
    }
    NanoVector checked_shape = meta_layout_vector(shape);
    NanoVector checked_strides = has_strides ? meta_layout_vector(strides) : NanoVector();
    VarPtr value(checked_shape, dtype);
    value->is_meta = true;
    value->device_id = -1;
    value->placement = TensorPlacement{};
    if (has_strides)
        value->set_storage_strides(checked_strides);
    return value;
}

VarHolder* meta_empty(vector<int64> shape, NanoString dtype, vector<int64> strides) {
    return new VarHolder(make_meta_empty_var(std::move(shape), dtype, std::move(strides)));
}

VarHolder* meta_to(VarHolder* src, NanoString dtype, vector<int64> strides) {
    USER_CHECK(src && src->var) << "meta_to requires a valid source tensor";
    Var* source = src->var;
    NanoString target_dtype = (dtype == ns_void) ? source->dtype() : dtype;
    vector<int64> shape = source->shape.to_vector();
    USER_CHECK(shape.size() <= NanoVector::max_tensor_rank)
        << "meta_to tensor rank exceeds the native limit";
    const bool has_strides = !strides.empty();
    if (has_strides) {
        checked_meta_span(shape, strides, target_dtype.dsize());
    } else {
        checked_meta_dense_shape(shape, target_dtype.dsize());
    }
    NanoVector layout_shape = meta_layout_vector(shape);
    NanoVector layout_strides = has_strides ? meta_layout_vector(strides) : NanoVector();
    const bool target_diff = target_dtype.is_float() || target_dtype.is_complex();
    const bool record_grad = !runtime_flag_no_grad()
        && target_diff
        && src->get_requires_grad();
    if (!record_grad) {
        VarPtr value(layout_shape, target_dtype);
        value->is_meta = true;
        value->device_id = -1;
        value->placement = TensorPlacement{};
        value->set_stop_grad();
        if (has_strides)
            value->set_storage_strides(layout_strides);
        return new VarHolder(std::move(value));
    }
    static const bool registered = [] {
        op_registry().register_op({"meta_to", __FILE__, ""});
        return true;
    }();
    (void)registered;
    auto* op = new MetaToOp(source, target_dtype, layout_shape, layout_strides, has_strides);
    op->outputs_holder[0]->set_inputs({op});
    VarPtr output(move(op->outputs_holder[0]));
    op->set_inputs({source});
    op->init();
    return new VarHolder(move(output));
}

VarHolder* meta_strided_view(VarHolder* base, vector<int64> shape,
        vector<int64> strides, int64 offset) {
    Var* source = base->var;
    USER_CHECK(source->is_meta && !source->mem_ptr && !source->allocator)
        << "meta_strided_view requires a metadata-only base tensor";
    USER_CHECK(offset >= 0) << "meta_strided_view requires a non-negative offset";
    vector<int64> source_strides;
    // Validate the dense product first, before storage_stride multiplies it.
    int64 source_elements = 1;
    for (auto extent : source->shape) {
        USER_CHECK(extent >= 0) << "meta_strided_view requires a static base shape";
        source_elements = checked_meta_product(source_elements, extent);
    }
    checked_meta_product(source_elements, source->dsize());
    int64 dense_stride = 1;
    for (int i = (int)source->shape.size() - 1; i >= 0; --i)
        dense_stride = checked_meta_product(dense_stride, source->shape[i]);
    for (uint i = 0; i < source->shape.size(); ++i)
        source_strides.push_back(source->storage_stride(i));
    auto capacity = checked_meta_span(source->shape.to_vector(), source_strides, source->dsize());
    auto span = checked_meta_span(shape, strides, source->dsize());
    USER_CHECK(offset <= capacity && span <= capacity - offset)
        << "meta_strided_view exceeds the base metadata storage span";
    auto byte_offset = checked_meta_product(offset, source->dsize());
    USER_CHECK(source->storage_offset_bytes <= (size_t)std::numeric_limits<int64>::max())
        << "meta_strided_view metadata overflow";
    checked_meta_sum(checked_meta_sum((int64)source->storage_offset_bytes, byte_offset),
        checked_meta_product(span, source->dsize()));
    USER_CHECK(shape.size() <= NanoVector::max_tensor_rank)
        << "meta_strided_view tensor rank exceeds the native limit";
    static const bool registered = [] {
        // Graph consumers query operator identity even without execution.
        // Register only that identity, with no CPU or accelerator kernel.
        op_registry().register_op({"meta_strided_view", __FILE__, ""});
        return true;
    }();
    (void)registered;
    auto* op = new MetaStridedViewOp(source, meta_layout_vector(shape),
        meta_layout_vector(strides), (size_t)byte_offset);
    op->outputs_holder[0]->set_inputs({op});
    VarPtr output(move(op->outputs_holder[0]));
    op->set_inputs({source});
    op->init();
    output->set_flag(VarFlags::_inference_tensor, source->flag(VarFlags::_inference_tensor));
    if (!source->autograd_alias) {
        source->autograd_alias = std::make_shared<AutogradAliasState>();
        source->autograd_alias->own_requires_grad = !source->is_stop_grad()
            && !source->flag(VarFlags::_requires_grad_disabled);
    }
    output->autograd_alias = std::make_shared<AutogradAliasState>();
    output->autograd_alias->version = source->autograd_alias->version;
    output->autograd_alias->own_requires_grad = !output->is_stop_grad()
        && !output->flag(VarFlags::_requires_grad_disabled);
    return new VarHolder(move(output));
}

static std::atomic<uint64> scalar_read_storage_epoch{0};

static VarPtr ready_storage_alias_var_impl(Var* original, std::shared_ptr<uint64> alias_version,
                                           bool physical_window) {
    original->require_storage("materialized storage alias");
    USER_CHECK(original->num >= 0 && !original->flag(VarFlags::_execution_failed)
            && original->allocator && (original->mem_ptr || !original->size))
        << "rematerialization needs successfully materialized output storage";

    NanoVector shape = original->shape;
    if (physical_window) {
        shape = NanoVector();
        shape.push_back(original->storage_span_bytes() / original->dsize());
    }
    VarPtr ready(shape, original->dtype());
    if (!physical_window) ready->storage_strides = original->storage_strides;
    ready->device_id = original->device_id;
    ready->placement = original->placement;
    ready->set_flag(VarFlags::_host_resident, original->flag(VarFlags::_host_resident));
    ready->set_stop_grad();
    ready->share_with(original);
    USER_CHECK(ready->alloc(original->allocator)
            && ready->mem_ptr == original->mem_ptr
            && (!original->size || ready->shares_allocation_with(original)))
        << "allocator cannot share rematerialized output storage";

    // Share mutation detection, not trainability or the source graph's owner.
    ready->autograd_alias = std::make_shared<AutogradAliasState>();
    ready->autograd_alias->version = move(alias_version);
    ready->autograd_alias->physical_window = physical_window;
    ready->autograd_alias->creation_version = *ready->autograd_alias->version;
    // Complete only this new inputless leaf. Original nodes remain untouched.
    ready->finish_pending_liveness();
    return ready;
}

static VarPtr ready_storage_alias_impl(VarHolder* source, bool physical_window) {
    return ready_storage_alias_var_impl(source->var, source->ensure_autograd_alias()->version,
                                        physical_window);
}

VarPtr ready_storage_alias(VarHolder* source) {
    return ready_storage_alias_impl(source, false);
}

VarPtr ready_storage_alias_var(Var* original, std::shared_ptr<uint64> alias_version) {
    return ready_storage_alias_var_impl(original, move(alias_version), false);
}

DECLARE_RUNTIME_FLAG(bool, no_grad);

VarHolder* VarHolder::physical_storage_window() {
    var->require_storage("physical storage window");
    const auto backend = allocation_device(var->allocator).backend;
    USER_CHECK(runtime_flag_no_grad() && var->is_finished() && var->num > 0
            && (backend == BackendId::Cuda || backend == BackendId::Rocm))
        << "physical storage window requires a materialized CUDA or ROCm tensor in no_grad mode";
    for (int axis = 0; axis < var->shape.size(); ++axis)
        USER_CHECK(var->storage_stride(axis) > 0)
            << "physical storage window requires positive strides";
    return new VarHolder(ready_storage_alias_impl(this, true));
}

// Holders rebound while a step is being captured, with the Var each held
// first. See `state_capture_begin`.
static PyObject* make_py_weakref(PyObject* owner) {
    if (!owner) return nullptr;
    PyObject* ref = PyWeakref_NewRef(owner, nullptr);
    if (!ref) {
        PyErr_Clear();
        throw std::runtime_error("cannot create weak reference to Python VarHolder");
    }
    return ref;
}

static PyObject* live_weakref_target(PyObject* wr) {
    if (!wr) return nullptr;
    PyObject* target = PyWeakref_GetObject(wr);
    if (!target || target == Py_None) return nullptr;
    return target;
}

struct PyDecrefDeleter {
    void operator()(PyObject* p) const noexcept { Py_XDECREF(p); }
};
using PyOwnedPtr = std::unique_ptr<PyObject, PyDecrefDeleter>;

struct PyStrongRef {
    PyObject* obj = nullptr;
    explicit PyStrongRef(PyObject* p) noexcept : obj(p) { Py_XINCREF(obj); }
    PyStrongRef(PyStrongRef&& o) noexcept : obj(o.obj) { o.obj = nullptr; }
    PyStrongRef& operator=(PyStrongRef&& o) noexcept {
        if (this != &o) {
            Py_XDECREF(obj);
            obj = o.obj;
            o.obj = nullptr;
        }
        return *this;
    }
    PyStrongRef(const PyStrongRef&) = delete;
    PyStrongRef& operator=(const PyStrongRef&) = delete;
    ~PyStrongRef() { Py_XDECREF(obj); }
};

struct StateCaptureEntry {
    VarPtr old_var;
    PyObject* holder_weakref = nullptr;
    StateCaptureEntry(VarPtr&& v, PyObject* wr)
        : old_var(move(v)), holder_weakref(wr) {}
    StateCaptureEntry(StateCaptureEntry&& o) noexcept
        : old_var(move(o.old_var)), holder_weakref(o.holder_weakref) {
        o.holder_weakref = nullptr;
    }
    StateCaptureEntry& operator=(StateCaptureEntry&& o) noexcept {
        if (this != &o) {
            old_var = move(o.old_var);
            Py_XDECREF(holder_weakref);
            holder_weakref = o.holder_weakref;
            o.holder_weakref = nullptr;
        }
        return *this;
    }
    StateCaptureEntry(const StateCaptureEntry&) = delete;
    StateCaptureEntry& operator=(const StateCaptureEntry&) = delete;
    ~StateCaptureEntry() { Py_XDECREF(holder_weakref); }
};

static std::unordered_map<VarHolder*, StateCaptureEntry>* state_capture = nullptr;

static inline void note_rebind(VarHolder* holder) {
    if (PREDICT_BRANCH_NOT_TAKEN(state_capture != nullptr)
            && !state_capture->count(holder))
        state_capture->emplace(
            holder,
            StateCaptureEntry(VarPtr(holder->var), make_py_weakref(holder->python_owner)));
}

// A capture's record stops counting once its holder holds something else.
static inline void drop_capture_record(VarHolder* holder) {
    if (PREDICT_BRANCH_NOT_TAKEN(holder->capture_record)) {
        holder->capture_record = false;
        holder->var->capture_owners--;
    }
}

static bool capture_saw_readback = false;

void state_capture_begin() {
    USER_CHECK(!state_capture) << "a step capture is already recording state";
    state_capture = new std::unordered_map<VarHolder*, StateCaptureEntry>();
    capture_saw_readback = false;
}

PyObject* state_capture_end() {
    unique_ptr<std::unordered_map<VarHolder*, StateCaptureEntry>> records(state_capture);
    state_capture = nullptr;
    if (!records) {
        PyObjHolder empty(PyList_New(0));
        return empty.release();
    }
    // Pass 1: resolve and strongly pin every still-live holder via its CPython
    // weakref BEFORE dereferencing any `VarHolder*` or allocating Python objects
    // (which could trigger GC and destroy other entries now that `state_capture`
    // is null). Never fall back to raw pointer recovery without a live weakref.
    std::unordered_map<VarHolder*, PyStrongRef> live_owners;
    live_owners.reserve(records->size());
    for (auto& kv : *records) {
        PyObject* owner = live_weakref_target(kv.second.holder_weakref);
        if (!owner) continue;
        live_owners.emplace(kv.first, PyStrongRef(owner));
    }
    PyObjHolder result(PyList_New(0));
    // Pass 2: every holder in `live_owners` is pinned for the entire loop.
    for (auto& kv : *records) {
        auto live_it = live_owners.find(kv.first);
        if (live_it == live_owners.end()) continue;
        VarHolder* holder = kv.first;
        if (!holder->python_owner) continue;
        Var* old = kv.second.old_var.ptr;
        // Rebound and back again, or state created inside the capture: a
        // temporary's first Var is not an executed leaf.
        if (holder->var == old || !old->is_finished() || !old->mem_ptr) continue;
        // A root rebind refreshes its physical view holders as bookkeeping.
        // They are not independent state: restoring each with _update writes
        // through the root again, and later replay write-backs can overwrite
        // the root's new bytes with an alias snapshot. The root owns those
        // writes and refreshes the aliases when its record is committed.
        if (holder->view && holder->view->base && holder->view->physical_storage) {
            auto* base = holder->view->base;
            auto found = records->find(base);
            if (found != records->end() && live_owners.count(base) && base->python_owner) {
                auto* previous = found->second.old_var.ptr;
                if (base->var != previous && previous->is_finished() && previous->mem_ptr)
                    continue;
            }
        }
        PyObject* holder_obj = live_it->second.obj;
        Py_INCREF(holder_obj);
        PyObjHolder item(PyTuple_New(3));
        PyTuple_SET_ITEM(item.obj, 0, holder_obj);
        auto* record = new VarHolder(old);
        record->capture_record = true;
        ASSERT(old->capture_owners < UINT16_MAX);
        old->capture_owners++;
        PyTuple_SET_ITEM(item.obj, 1, to_py_object<VarHolder*>(record));
        PyTuple_SET_ITEM(item.obj, 2, to_py_object<VarHolder*>(new VarHolder(holder->var)));
        if (PyList_Append(result.obj, item.obj) < 0)
            throw std::runtime_error("cannot build the step capture's state list");
    }
    return result.release();
}

void add_hold_vars(VarHolder* self) {
    runtime_holder_state().add(self->holder_link, self->pending_link, self,
                               self->var && !self->var->is_finished());
}

void schedule_pending_from_python(VarHolder* holder) {
    if (holder->var->placement.explicit_backend)
        holder->var->set_flag(VarFlags::_placement_published);
    runtime_executor().submit_pending(holder->var);
}

void submit_pending(VarHolder* holder) {
    runtime_executor().submit_pending(holder->var, true);
}

// Everything below that pairs `sync()` with `migrate_to_cpu()` takes the
// executor lock across the pair rather than letting `sync()` take it and drop
// it again. The migration allocates from and frees into the same pools a batch
// uses, and it is where the device-to-host transfer releases the GIL
// (`DeviceWaitScope` in mem/allocator.cc) -- which it only does while this lock
// is held, so holding it here is what makes that release reachable at all.
//
// A host read must also own the exact Var it syncs and copies. The holder's
// `var` is a name another Python thread can rebind while this one is inside a
// sync or a blocking device-to-host copy (both release the GIL). A rebind
// releases the holder's liveness reference; if that was the last one the old
// Var is freed and its storage returned to the allocator, and the read then
// copies from freed memory (the shared-parameter storage race). `VarPtr` owns forward, backward and
// pending liveness, so the read's reference keeps the Var and its storage
// alive until the copy is done, whatever the holder does. The snapshot is
// taken while the GIL is held, so reading `var` cannot interleave with a
// Python rebind; the ownership is what covers the GIL-releasing wait that
// follows.
//
// It is an owner the structural check in graph.cc does not model -- that check
// derives expected counts from holders and graph edges only -- so `graph_check`
// must run before the snapshot is taken and after it is released, never while
// it is held.
struct ReadSnapshot {
    Var* var;
    VarPtr owner;
    explicit ReadSnapshot(Var* v) : var(v), owner(v) {}
};

// Sync Vars the caller has pinned with a ReadSnapshot. Same batch contract as
// the holder-based `sync` below, but it cannot re-read a holder's `var` and
// sync a different Var than the one the caller is about to copy. The read pin
// is visible to graph_check, so the callers check around the pin themselves.
static void sync_owned_vars(const vector<Var*>& vars, bool device_sync,
                            bool weak_sync) {
    runtime_executor().run_sync(vars, device_sync, weak_sync);
}

VarHolder* VarHolder::migrate_to_cpu_() {
    ExecutorEntryScope entry;
    graph_check();
    {
        ReadSnapshot snapshot(var);
        sync_owned_vars({snapshot.var}, true, false);
#ifdef HAS_ACCELERATOR
        migrate_to_cpu(snapshot.var, runtime_executor().allocator);
#endif
    }
    graph_check();
    return this;
}

// Every read of a Var's value by the host. A capture asks whether the call it
// traced read one: its Python path then depends on tensor values, and a
// replay, which does not run that Python, would repeat whatever it did the
// first time.
static int64 host_readbacks = 0;
int64 host_readback_count() { return host_readbacks; }
int64 step_scalar_epoch() { return total_node.load(std::memory_order_relaxed); }

int first_finished(const vector<VarHolder*>& vars) {
    for (int i = 0; i < (int)vars.size(); i++)
        if (vars[i]->var->is_finished()) return i;
    return -1;
}

int first_rebound(const vector<VarHolder*>& holders, const vector<VarHolder*>& olds) {
    CHECK(holders.size() == olds.size());
    for (int i = 0; i < (int)holders.size(); i++)
        if (holders[i]->var != olds[i]->var) return i;
    return -1;
}

int first_changed_step_leaf(const vector<VarHolder*>& holders,
                           const vector<int64>& pointers, const vector<bool>& gradients) {
    USER_CHECK(holders.size() == pointers.size() && holders.size() == gradients.size())
        << "step leaf guard lengths differ";
    for (size_t i = 0; i < holders.size(); ++i)
        if (holders[i]->var_ptr() != pointers[i]
                || holders[i]->get_requires_grad() != gradients[i]) return (int)i;
    return -1;
}

DECLARE_FLAG(int, keep_graph);
#ifdef HAS_ACCELERATOR
DECLARE_FLAG(int, use_cuda_managed_allocator);
#endif

// A read inside a captured step makes the capture unreplayable, and the step
// has to happen exactly once all the same. So from the first read on, the
// step runs as written: nothing more is kept, and what was kept so far --
// which the read is about to execute -- is let go, so that it finishes here
// rather than running again when the refused capture is finished off.
static inline void note_readback() {
    host_readbacks++;
    if (PREDICT_BRANCH_NOT_TAKEN(state_capture != nullptr) && !capture_saw_readback) {
        capture_saw_readback = true;
        keep_graph = 0;
        for (auto* holder : runtime_holder_state().holders())
            if (holder->var && !holder->var->is_finished()) holder->release_kept();
    }
}

bool state_capture_active() { return state_capture != nullptr; }
void note_shape_readback() { note_readback(); }

// Whether a read of a Var's value has to wait for the devices, beyond its
// own producer. It does not: device memory is read back by a copy that waits
// for the stream that produced it, and host memory is written by host ops.
// Only managed memory is read in place, where a device may still be writing.
// Waiting for every device made each `.numpy()` of a host tensor -- a label,
// a scheduler's timestep -- wait for all the work queued before it.
static inline bool readback_waits_for_devices() {
#ifdef HAS_ACCELERATOR
    return use_cuda_managed_allocator;
#else
    return false;
#endif
}

// Whether the value can be read from host memory without running anything.
static inline bool host_value_ready(Var* var) {
    return var->is_finished() && var->mem_ptr && !var->allocator->is_cuda()
        && !var->flag(VarFlags::_execution_failed);
}

static bool array_args_is_contiguous(const ArrayArgs& array) {
    if (!array.storage_strides.size()) return true;
    int64 expected = 1;
    for (int i = int(array.shape.size()) - 1; i >= 0; --i) {
        if (array.shape[i] != 1 && array.storage_strides[i] != expected) return false;
        expected *= std::abs(array.shape[i]);
    }
    return true;
}

static unique_ptr<char[]> pack_contiguous_array_args(const ArrayArgs& array, int64 numel) {
    const int64 dsize = array.dtype.dsize();
    unique_ptr<char[]> packed(new char[numel * dsize]);
    const int nd = int(array.shape.size());
    for (int64 i = 0; i < numel; ++i) {
        int64 rem = i, src_off = 0;
        for (int d = nd - 1; d >= 0; --d) {
            const int64 dim = array.shape[d];
            src_off += (rem % dim) * array.storage_strides[d];
            rem /= dim;
        }
        std::memcpy(packed.get() + i * dsize,
                    (const char*)array.ptr + src_off * dsize, dsize);
    }
    return packed;
}

DataView VarHolder::data() {
    var->require_storage("data access");
    check_backward_storage_read(var);
    note_readback();
    // A host-resident value is read in place: no sync, no GIL release, so the
    // holder cannot change before the view is built.
    if (host_value_ready(var)) {
        Var* target = var;
        return {this, target->mem_ptr, target->shape, target->dtype(),
                target->storage_strides};
    }
    // `new_var_data_owner`, which the conversion builds the view's Python base
    // from, names the holder's current Var. That conversion runs with the GIL
    // held, so it cannot see a rebind that happens after this returns; but one
    // may happen during the GIL-releasing sync below. Then the bytes we synced
    // are not the ones the holder's name refers to, so sync the Var it names
    // now as well and return that one: a view and its base must describe the
    // same storage.
    for (;;) {
        DataView view;
        bool stable = false;
        {
            ExecutorEntryScope entry;
            graph_check();
            {
                ReadSnapshot snapshot(var);
                sync_owned_vars({snapshot.var}, readback_waits_for_devices(), false);
                snapshot.var->set_flag(VarFlags::_execution_failed, 0);
#ifdef HAS_ACCELERATOR
                bool cuda_empty_readback = snapshot.var->storage_span_bytes() == 0
                    && snapshot.var->allocator && snapshot.var->allocator->is_cuda()
                    && !snapshot.var->allocator->is_managed();
                if (!cuda_empty_readback)
                    migrate_to_cpu(snapshot.var, runtime_executor().allocator);
#else
                constexpr bool cuda_empty_readback = false;
#endif
                if (snapshot.var == var) {
                    if (cuda_empty_readback) {
                        // Return a NumPy-owned empty host array rather than exposing
                        // a device pointer through __array_interface__ or detaching
                        // the tensor's CUDA backing allocation.
                        view = {nullptr, nullptr, snapshot.var->shape,
                                snapshot.var->dtype(), {}};
                    } else {
                        view = {this, snapshot.var->mem_ptr, snapshot.var->shape,
                                snapshot.var->dtype(), snapshot.var->storage_strides};
                    }
                    stable = true;
                }
            }
            graph_check();
        }
        if (stable) return view;
    }
}

uint64 VarHolder::raw_ptr() {
    var->require_storage("raw data pointer");
    note_readback();
    ExecutorEntryScope entry;
    graph_check();
    uint64 ptr;
    {
        ReadSnapshot snapshot(var);
        sync_owned_vars({snapshot.var}, true, false);
#ifdef HAS_ACCELERATOR
        migrate_to_cpu(snapshot.var, runtime_executor().allocator);
#endif
        ptr = (uint64)snapshot.var->mem_ptr;
        snapshot.var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
    }
    graph_check();
    return ptr;
}

// Both Vars, described the same way, so the two entry points refuse the same
// things in the same words.
static void check_inplace_target(Var* var, const char* what) {
    USER_CHECK(var->mem_ptr) << what << "needs an allocated tensor";
    USER_CHECK(var->is_contiguous())
        << what << "needs a dense tensor; got strides"
        << var->storage_strides << "for shape" << var->shape;
}

void VarHolder::write_inplace(ArrayArgs&& array) {
    ExecutorEntryScope entry;
    // Not a device sync. The copy below goes to the same device as the
    // buffer and is ordered against the work already queued on it, so the
    // host does not have to stand and wait for the previous step to drain --
    // which is the whole point when this is feeding a kept graph once per
    // step. `sync(false, ...)` still resolves anything this Var is waiting on.
    sync(false, false);
    check_inplace_target(var, "_write_inplace");
    USER_CHECK(array.dtype.dsize() == var->dtype().dsize()
        && array.dtype.is_int() == var->dtype().is_int())
        << "_write_inplace dtype mismatch:" << array.dtype << "into" << var->dtype();
    int64 size = array.dtype.dsize();
    for (int i=0; i<array.shape.size(); i++)
        size *= array.shape[i];
    USER_CHECK(size == var->size)
        << "_write_inplace size mismatch:" << size << "bytes into" << var->size;
    // Wherever the buffer already lives; no migration either way.
    Device dst{};
    if (var->allocator && var->allocator->is_cuda())
        dst = Device{accelerator_backend_id(), var->device_id < 0 ? 0 : var->device_id};
    // Ordered, not blocking: the bytes have to land before the kernels that
    // read them, which is stream order, not a host-side wait. See the H2D
    // branch in the CUDA backend's copy() for why the difference is 1000x.
    var->note_storage_mutation();
    unique_ptr<char[]> packed;
    const void* src_ptr = array.ptr;
    if (var->num > 0 && !array_args_is_contiguous(array)) {
        packed = pack_contiguous_array_args(array, var->num);
        src_ptr = packed.get();
    }
    // sync(false, false) waits for worker submission only. Order the H2D
    // write between the previous and next users of this storage on their PTDS.
    const bool handoff = dst.backend != BackendId::Cpu && dst.index >= 0 && dst.index < 64;
    if (handoff) backend_compute_stream_acquire();
    backend_copy(var->mem_ptr, dst, src_ptr, {}, size, true);
    if (handoff) backend_compute_stream_release(1ull << dst.index);
}

enum class StorageCopy { Direct, Snapshot, NoOp };

static StorageCopy validate_storage_copy(Var* var, Var* source) {
    USER_CHECK(source->dtype() == var->dtype())
        << "_copy_into dtype mismatch:" << source->dtype() << "into" << var->dtype();
    USER_CHECK(source->size == var->size)
        << "_copy_into size mismatch:" << source->size << "bytes into" << var->size;
    if (var->size == 0) return StorageCopy::NoOp;
    USER_CHECK(source->mem_ptr) << "_copy_into needs an allocated source";
    USER_CHECK(var->mem_ptr) << "_copy_into needs an allocated tensor";
    // Basic positive-stride slices and permutations have disjoint elements.
    // Validate that before issuing any write; expanded/overlapping targets
    // cannot be updated by scattering a dense source into their storage.
    auto ordered_dimensions = [](Var* value) {
        vector<std::pair<int64, int64>> dimensions;
        for (uint d=0; d<value->shape.size(); ++d)
            if (value->shape[d] > 1)
                dimensions.emplace_back(value->storage_stride(d), value->shape[d]);
        std::sort(dimensions.begin(), dimensions.end());
        return dimensions;
    };
    bool target_dense = true;
    if (!var->is_contiguous()) {
        vector<int64> var_strides(var->shape.size());
        for (size_t d = 0; d < var->shape.size(); ++d)
            var_strides[d] = var->storage_stride(d);
        USER_CHECK(strides_are_non_overlapping(var->shape, var_strides, var->num, target_dense))
            << "_copy_into needs non-overlapping storage; got strides"
            << var->storage_strides << "for shape" << var->shape;
    }
    bool overlap = false;
    if (source->allocator == var->allocator
            && source->allocation == var->allocation) {
        bool same_layout = source->shape == var->shape;
        if (same_layout)
            for (uint d=0; d<var->shape.size(); ++d)
                if (var->shape[d] > 1
                        && source->storage_stride(d) != var->storage_stride(d))
                    same_layout = false;
        // Identical storage/layout is a no-op, including a strided self-copy.
        if (source->mem_ptr == var->mem_ptr && (same_layout
                || (source->is_contiguous() && var->is_contiguous()))) return StorageCopy::NoOp;
        auto dst_address = reinterpret_cast<uintptr_t>(var->mem_ptr);
        auto src_address = reinterpret_cast<uintptr_t>(source->mem_ptr);
        overlap = dst_address < src_address + source->storage_span_bytes()
            && src_address < dst_address + var->storage_span_bytes();
        int64 source_span = 1;
        bool source_dense = true;
        if (!source->is_contiguous())
            for (auto dimension : ordered_dimensions(source)) {
                source_dense = source_dense && dimension.first == source_span;
                source_span *= dimension.second;
            }
        USER_CHECK(!overlap || !target_dense || !source_dense)
            << "_copy_into source and destination partially overlap";
        if (overlap) {
            // Two gapped views can have overlapping address spans while
            // selecting disjoint elements (even/odd columns, for example).
            // Different residues modulo every stride's common divisor prove
            // disjointness without walking tensor data or allocating an
            // element-address set. Refuse aliases this cannot prove safe.
            int64 divisor = 0;
            for (Var* value : {var, source})
                for (uint d=0; d<value->shape.size(); ++d)
                    if (value->shape[d] > 1) {
                        int64 stride = value->storage_stride(d);
                        while (stride) {
                            int64 remainder = divisor % stride;
                            divisor = stride;
                            stride = remainder;
                        }
                    }
            auto separation = dst_address >= src_address
                ? dst_address-src_address : src_address-dst_address;
            USER_CHECK(divisor && separation % (divisor * var->dsize()))
                << "_copy_into source and destination overlap or cannot be proven disjoint";
        }
    }
    return overlap ? StorageCopy::Snapshot : StorageCopy::Direct;
}

static void validate_logical_copy_alias(VarHolder* target, VarHolder* source) {
    if (target->var == source->var) return;
    auto* target_root = target->view && target->view->base ? target->view->base : target;
    auto* source_root = source->view && source->view->base ? source->view->base : source;
    if (target_root != source_root) return;
    if (target->has_conj_in_view() || source->has_conj_in_view()) return;
    USER_CHECK((!target->view || target->storage_view_is_physical())
            && (!source->view || source->storage_view_is_physical()))
        << "_copy_into source and destination have overlapping logical view storage";
}

void materialize_step_values(const vector<Var*>& roots, bool device_sync);

int preserve_step_readers(const vector<VarHolder*>& storages) {
    if (storages.empty()) return 0;
    // Acquire ExecutorEntryScope BEFORE reading raw Var* pointers or collecting
    // readers so no lock/GIL release can destroy a collected reader before use.
    ExecutorEntryScope entry;
    vector<Var*> written;
    written.reserve(storages.size());
    for (VarHolder* holder : storages)
        if (holder && holder->var) written.push_back(holder->var);
    if (written.empty()) return 0;
    auto readers = saved_storage_readers(written);
    if (readers.empty()) return 0;
    vector<VarPtr> held_readers;
    held_readers.reserve(readers.size());
    for (Var* r : readers) held_readers.emplace_back(r);
    materialize_step_values(readers, false);
    return (int)readers.size();
}

void VarHolder::validate_copy_from(VarHolder* src) {
    var->require_storage("physical copy validation");
    src->var->require_storage("physical copy validation");
    // Reject the unsupported transaction before the custom Function can store
    // bytes. Materialize the real root before constructing its temporary alias.
    USER_CHECK(!state_capture || !view || !view->base)
        << "differentiable view copy during step capture is unsupported";
    ExecutorEntryScope entry;
    if (view && view->base) view->base->sync(false, false);
    sync(false, false);
    src->sync(false, false);
    validate_logical_copy_alias(this, src);
    (void)validate_storage_copy(var, src->var);
    if (view && view->base) {
        for (const auto& step : view->steps) {
            if (step.kind != VarViewStep::Strided) continue;
            USER_CHECK(step.axes.size() == step.strides.size() && step.storage_offset >= 0)
                << "Invalid strided view step";
            int64 numel = 1;
            vector<int64> st_vec(step.strides.size());
            for (size_t d = 0; d < step.axes.size(); ++d) {
                numel *= step.axes[d];
                st_vec[d] = step.strides[d];
            }
            if (numel > 0) {
                bool dense_unused = true;
                USER_CHECK(strides_are_non_overlapping(step.axes, st_vec, numel, dense_unused))
                    << "Cannot copy into an overlapping strided view; got strides"
                    << step.strides << "for shape" << step.axes;
            }
        }
    }
}

void materialize_step_values(const vector<Var*>& roots, bool device_sync) {
    ExecutorEntryScope entry;
    auto& pipeline = runtime_submission_pipeline();
    struct ReadoutScope {
        int& depth;
        explicit ReadoutScope(int& value) : depth(value) { ++depth; }
        ~ReadoutScope() { --depth; }
    } scope(pipeline.step_readout_depth);
    runtime_executor().run_sync(roots, device_sync, false);
}

void materialize_step_readouts(const vector<VarHolder*>& roots, bool device_sync) {
    materialize_step_values(convert(roots), device_sync);
}

void finish_step_readouts(const vector<VarHolder*>& roots) {
    ExecutorEntryScope entry;
    vector<VarPtr> held;
    vector<Var*> values;
    held.reserve(roots.size());
    values.reserve(roots.size());
    for (VarHolder* holder : roots) {
        USER_CHECK(holder && holder->var) << "step readouts require tensor holders";
        held.emplace_back(holder->var);
        values.push_back(holder->var);
    }
    // Allocated, successfully executed kept values are boundaries. Releasing
    // their marks before this sync would repeat in-place optimizer updates.
    // Limit this boundary-aware batch to the trace's explicit roots. Weak
    // sync can pull unrelated pending consumers across a kept boundary into
    // the same fused segment, whose relay inputs then lie outside the batch.
    materialize_step_values(values, false);
    for (Var* value : values) {
        if (value->is_finished() || !value->flag(VarFlags::_kept)) continue;
        USER_CHECK(value->mem_ptr || !value->size)
            << "a completed step readout has no storage";
        value->set_flag(VarFlags::_kept, 0);
        value->finish_pending_liveness();
    }
    for (VarHolder* holder : roots) holder->release_kept();
}

bool try_stage_cuda_step_inputs(const vector<VarHolder*>& targets,
                                const vector<VarHolder*>& sources, bool resolve_pending) {
    if (!runtime_flag_no_grad() || targets.size() != sources.size()
            || state_capture_active() || graph_capture_active()
            || !runtime_use_cuda() || !backend_graph_supported())
        return false;
    if (targets.empty()) return true;
    for (size_t i = 0; i < targets.size(); ++i)
        if (targets[i]->var->is_meta || sources[i]->var->is_meta) return false;

    const BackendId backend = accelerator_backend_id();
    if (backend == BackendId::Cpu) return false;

    async_exec_wait();
    ExecutorEntryScope entry;
    const Device device{backend, current_device()};
    auto ready_on_device = [device](Var* value) {
        if (!value->is_finished() || !value->is_contiguous() || !value->size
                || !value->mem_ptr || !value->allocator
                || value->flag(VarFlags::_execution_failed))
            return false;
        const Device owner = allocation_device(value->allocator);
        return owner.backend == device.backend && owner.index == device.index;
    };
    vector<Var*> destinations, pending;
    destinations.reserve(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
        Var* target = targets[i]->var;
        Var* source = sources[i]->var;
        if (targets[i]->is_view() || !ready_on_device(target)
                || target->shape != source->shape || target->dtype() != source->dtype())
            return false;
        destinations.push_back(target);
        if (ready_on_device(source)) continue;
        if (!resolve_pending || source->is_finished() || source->flag(VarFlags::_kept)
                || source->flag(VarFlags::_execution_failed) || !source->is_contiguous()
                || source->device_id != device.index
                || (source->placement.explicit_backend
                    && source->placement.device.backend != device.backend))
            return false;
        pending.push_back(source);
    }
    if (!pending.empty()) {
        // A pending reader or alias of a destination belongs to the existing
        // ordered write path. Detect either before publishing any sources.
        if (any_may_have_saved_storage_readers(destinations)
                && !saved_storage_readers(destinations).empty()) return false;
        for (Var* source : pending) {
            auto owner = source->peek_storage_version();
            if (owner)
                for (Var* target : destinations)
                    if (target->peek_storage_version() == owner) return false;
        }
        struct KeepGraphScope {
            int previous = keep_graph;
            KeepGraphScope() { keep_graph = 0; }
            ~KeepGraphScope() { keep_graph = previous; }
        } scope;
        // Resolve the caller's inputs as ordinary work, while treating
        // already-executed kept values as boundaries.
        materialize_step_values(pending, false);
        if (!std::all_of(pending.begin(), pending.end(), ready_on_device))
            return false;
    }
    auto overlaps = [](const Var* a, const Var* b) {
        auto x = reinterpret_cast<uintptr_t>(a->mem_ptr);
        auto y = reinterpret_cast<uintptr_t>(b->mem_ptr);
        return x <= y ? y - x < a->size : x - y < b->size;
    };
    // Validate the whole transaction before any copy can overwrite a later
    // source. The ordinary executor path owns views and saved readers.
    for (size_t i = 0; i < targets.size(); ++i)
        for (size_t j = 0; j < targets.size(); ++j)
            if (overlaps(destinations[i], sources[j]->var)
                    || (i < j && overlaps(destinations[i], destinations[j])))
                return false;
    if (any_may_have_saved_storage_readers(destinations)
            && !saved_storage_readers(destinations).empty()) return false;

    vector<VarPtr> held_sources;
    vector<VarPtr> held_targets;
    held_sources.reserve(sources.size());
    held_targets.reserve(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
        targets[i]->check_inplace_autograd();
        held_targets.emplace_back(destinations[i]);
        held_sources.emplace_back(sources[i]->var);
    }
    backend_compute_stream_acquire();
    for (size_t i = 0; i < targets.size(); ++i) {
        targets[i]->record_inplace_write();
        backend_copy(held_targets[i]->mem_ptr, device, held_sources[i]->mem_ptr,
                     device, held_targets[i]->size, true);
    }
    if (device.index >= 0 && device.index < 64)
        backend_compute_stream_release(1ull << device.index);
    return true;
}

bool try_stage_padded_step_inputs(const vector<VarHolder*>& targets,
                                  const vector<VarHolder*>& sources,
                                  const vector<VarHolder*>& tails,
                                  const vector<int>& axes,
                                  bool resolve_pending) {
    if (!runtime_flag_no_grad()
            || targets.size() != sources.size()
            || targets.size() != tails.size()
            || targets.size() != axes.size()
            || state_capture_active() || graph_capture_active()
            || !runtime_use_cuda() || !backend_graph_supported())
        return false;
    if (targets.empty()) return true;

    const BackendId backend = accelerator_backend_id();
    if (backend == BackendId::Cpu) return false;
    const int dev_idx = current_device();
    if (dev_idx < 0 || dev_idx >= 64) return false;

    async_exec_wait();
    ExecutorEntryScope entry;
    const Device device{backend, dev_idx};
    auto ready_on_device = [device](Var* value) {
        if (!value || value->is_meta || !value->is_finished() || !value->is_contiguous()
                || !value->size || !value->mem_ptr || !value->allocator
                || value->flag(VarFlags::_execution_failed))
            return false;
        const Device owner = allocation_device(value->allocator);
        return owner.backend == device.backend && owner.index == device.index;
    };

    struct PlanItem {
        bool padded = false;
        int axis = 0;
        int64 rows = 1;
        size_t row_dst = 0;
        size_t row_src = 0;
        size_t row_tail = 0;
        Var* expected_src = nullptr;
        Var* expected_tail = nullptr;
        NanoVector expected_dst_shape;
        NanoVector expected_src_shape;
        NanoVector expected_tail_shape;
        NanoString expected_dtype;
    };
    vector<PlanItem> plan(targets.size());
    vector<Var*> destinations, pending;
    destinations.reserve(targets.size());

    for (size_t i = 0; i < targets.size(); ++i) {
        if (!targets[i] || !sources[i] || !targets[i]->var || !sources[i]->var)
            return false;
        Var* target = targets[i]->var;
        Var* source = sources[i]->var;
        const int axis = axes[i];
        if (target->is_meta || source->is_meta
                || targets[i]->is_view() || targets[i]->views || target->share_next
                || target->flag(VarFlags::_kept)
                || !ready_on_device(target)
                || target->dtype() != source->dtype())
            return false;

        if (target->shape == source->shape) {
            if (axis != 0 && axis != 1)
                return false;
            plan[i].padded = false;
            plan[i].axis = axis;
            plan[i].expected_src = source;
            plan[i].expected_dst_shape = target->shape;
            plan[i].expected_src_shape = source->shape;
            plan[i].expected_dtype = target->dtype();
        } else {
            if ((axis != 0 && axis != 1) || !tails[i] || !tails[i]->var
                    || tails[i]->var->is_meta)
                return false;
            Var* tail = tails[i]->var;
            if (!ready_on_device(tail) || tail->dtype() != target->dtype())
                return false;
            const auto& tsh = target->shape;
            const auto& ssh = source->shape;
            const auto& lsh = tail->shape;
            if (ssh.size() != tsh.size() || lsh.size() != tsh.size())
                return false;
            const size_t elem = static_cast<size_t>(target->dsize());
            if (elem == 0)
                return false;
            if (axis == 0) {
                if (tsh.size() < 1 || ssh[0] <= 0 || lsh[0] <= 0
                        || ssh[0] > tsh[0] || lsh[0] != tsh[0] - ssh[0])
                    return false;
                size_t inner = elem;
                for (size_t d = 1; d < tsh.size(); ++d) {
                    if (ssh[d] != tsh[d] || lsh[d] != tsh[d] || tsh[d] <= 0)
                        return false;
                    const size_t dim = static_cast<size_t>(tsh[d]);
                    if (dim > std::numeric_limits<size_t>::max() / inner)
                        return false;
                    inner *= dim;
                }
                const size_t s0 = static_cast<size_t>(ssh[0]);
                const size_t l0 = static_cast<size_t>(lsh[0]);
                if (s0 > std::numeric_limits<size_t>::max() / inner
                        || l0 > std::numeric_limits<size_t>::max() / inner)
                    return false;
                const size_t sb = s0 * inner;
                const size_t lb = l0 * inner;
                if (sb > static_cast<size_t>(target->size)
                        || lb != static_cast<size_t>(target->size) - sb
                        || lb != static_cast<size_t>(tail->size))
                    return false;
                plan[i] = {true, 0, 1, static_cast<size_t>(target->size), sb, lb,
                           source, tail, target->shape, source->shape, tail->shape, target->dtype()};
            } else {
                // axis == 1: 2D tensors such as [3, B] M-RoPE positions
                if (tsh.size() != 2 || tsh[0] <= 0 || tsh[0] > 16
                        || ssh[0] != tsh[0] || lsh[0] != tsh[0]
                        || ssh[1] <= 0 || lsh[1] <= 0
                        || ssh[1] > tsh[1] || lsh[1] != tsh[1] - ssh[1])
                    return false;
                const size_t t1 = static_cast<size_t>(tsh[1]);
                const size_t s1 = static_cast<size_t>(ssh[1]);
                const size_t l1 = static_cast<size_t>(lsh[1]);
                if (t1 > std::numeric_limits<size_t>::max() / elem)
                    return false;
                const size_t rdst = t1 * elem;
                const size_t rsrc = s1 * elem;
                const size_t rtail = l1 * elem;
                const size_t rcnt = static_cast<size_t>(tsh[0]);
                if (rsrc + rtail != rdst
                        || rdst > std::numeric_limits<size_t>::max() / rcnt
                        || rcnt * rdst != static_cast<size_t>(target->size)
                        || rcnt * rtail != static_cast<size_t>(tail->size))
                    return false;
                plan[i] = {true, 1, tsh[0], rdst, rsrc, rtail,
                           source, tail, target->shape, source->shape, tail->shape, target->dtype()};
            }
        }

        destinations.push_back(target);
        if (ready_on_device(source)) continue;
        if (!resolve_pending || source->is_finished() || source->flag(VarFlags::_kept)
                || source->flag(VarFlags::_execution_failed) || !source->is_contiguous()
                || source->device_id != device.index
                || (source->placement.explicit_backend
                    && source->placement.device.backend != device.backend))
            return false;
        pending.push_back(source);
    }

    if (!pending.empty()) {
        if (any_may_have_saved_storage_readers(destinations)
                && !saved_storage_readers(destinations).empty())
            return false;
        for (Var* source : pending) {
            auto owner = source->peek_storage_version();
            if (owner)
                for (Var* target : destinations)
                    if (target->peek_storage_version() == owner) return false;
        }
        struct KeepGraphScope {
            int previous = keep_graph;
            KeepGraphScope() { keep_graph = 0; }
            ~KeepGraphScope() { keep_graph = previous; }
        } scope;
        materialize_step_values(pending, false);
    }

    // Re-validate ALL destinations, ALL sources (including previously ready
    // ones that CPU fallback or save_mem swap could have migrated), and all
    // active tails before issuing any device copy.
    for (size_t i = 0; i < targets.size(); ++i) {
        Var* dst = targets[i]->var;
        Var* src = sources[i]->var;
        if (dst != destinations[i] || src != plan[i].expected_src
                || targets[i]->is_view() || targets[i]->views
                || dst->share_next || dst->flag(VarFlags::_kept)
                || !ready_on_device(dst) || !ready_on_device(src)
                || dst->dtype() != plan[i].expected_dtype
                || src->dtype() != plan[i].expected_dtype
                || dst->shape != plan[i].expected_dst_shape
                || src->shape != plan[i].expected_src_shape)
            return false;
        if (plan[i].padded) {
            if (!tails[i] || tails[i]->var != plan[i].expected_tail)
                return false;
            Var* tail = tails[i]->var;
            if (!ready_on_device(tail)
                    || tail->dtype() != plan[i].expected_dtype
                    || tail->shape != plan[i].expected_tail_shape
                    || static_cast<size_t>(plan[i].rows) * plan[i].row_dst != static_cast<size_t>(dst->size)
                    || static_cast<size_t>(plan[i].rows) * plan[i].row_src != static_cast<size_t>(src->size)
                    || static_cast<size_t>(plan[i].rows) * plan[i].row_tail != static_cast<size_t>(tail->size))
                return false;
        } else {
            if (src->size != dst->size)
                return false;
        }
    }

    auto overlaps = [](const Var* a, const Var* b) {
        auto x = reinterpret_cast<uintptr_t>(a->mem_ptr);
        auto y = reinterpret_cast<uintptr_t>(b->mem_ptr);
        return x <= y ? y - x < a->size : x - y < b->size;
    };
    for (size_t i = 0; i < targets.size(); ++i) {
        for (size_t j = 0; j < targets.size(); ++j) {
            if (overlaps(destinations[i], sources[j]->var)
                    || (plan[j].padded && overlaps(destinations[i], tails[j]->var))
                    || (i < j && overlaps(destinations[i], destinations[j])))
                return false;
        }
    }
    if (any_may_have_saved_storage_readers(destinations)
            && !saved_storage_readers(destinations).empty())
        return false;

    vector<VarPtr> held_targets, held_sources, held_tails;
    held_targets.reserve(targets.size());
    held_sources.reserve(sources.size());
    held_tails.resize(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
        targets[i]->check_inplace_autograd();
        held_targets.emplace_back(destinations[i]);
        held_sources.emplace_back(sources[i]->var);
        if (plan[i].padded)
            held_tails[i] = VarPtr(tails[i]->var);
    }

    struct ComputeHandoffGuard {
        uint64_t mask;
        bool active = true;
        explicit ComputeHandoffGuard(int idx) : mask(1ull << idx) {
            backend_compute_stream_acquire();
        }
        void complete() {
            if (!active) return;
            active = false;
            backend_compute_stream_release(mask);
        }
        ~ComputeHandoffGuard() noexcept {
            if (!active) return;
            active = false;
            try {
                backend_compute_stream_release(mask);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "Staging compute stream handoff failed during unwind: %s\n",
                             error.what());
            } catch (...) {
                std::fprintf(stderr, "Staging compute stream handoff failed during unwind: unknown error\n");
            }
        }
        ComputeHandoffGuard(const ComputeHandoffGuard&) = delete;
        ComputeHandoffGuard& operator=(const ComputeHandoffGuard&) = delete;
    } handoff(device.index);

    for (size_t i = 0; i < targets.size(); ++i) {
        targets[i]->record_inplace_write();
        auto* dst_p = static_cast<char*>(held_targets[i]->mem_ptr);
        auto* src_p = static_cast<char*>(held_sources[i]->mem_ptr);
        if (!plan[i].padded) {
            backend_copy(dst_p, device, src_p, device, held_targets[i]->size, true);
        } else {
            auto* tail_p = static_cast<char*>(held_tails[i]->mem_ptr);
            if (plan[i].axis == 0) {
                backend_copy(dst_p, device, src_p, device, plan[i].row_src, true);
                backend_copy(dst_p + plan[i].row_src, device, tail_p, device, plan[i].row_tail, true);
            } else {
                for (int64 r = 0; r < plan[i].rows; ++r) {
                    const size_t doff = static_cast<size_t>(r) * plan[i].row_dst;
                    const size_t soff = static_cast<size_t>(r) * plan[i].row_src;
                    const size_t toff = static_cast<size_t>(r) * plan[i].row_tail;
                    backend_copy(dst_p + doff, device, src_p + soff, device, plan[i].row_src, true);
                    backend_copy(dst_p + doff + plan[i].row_src, device, tail_p + toff, device, plan[i].row_tail, true);
                }
            }
        }
    }
    handoff.complete();
    return true;
}

bool commit_shared_updates(const vector<VarHolder*>& targets,
                           const vector<VarHolder*>& sources) {
    USER_CHECK(targets.size() == sources.size())
        << "shared updates need equal target and source counts";
    // Check the whole batch before committing any mutation. A mixed batch
    // can then fall back without writing an earlier pair twice.
    for (size_t i=0; i<targets.size(); ++i) {
        Var* target = targets[i]->var;
        Var* source = sources[i]->var;
        if (!target->mem_ptr || target->mem_ptr != source->mem_ptr
                || target->allocator != source->allocator
                || target->allocation != source->allocation
                || target->shape != source->shape
                || target->dtype() != source->dtype()
                || !target->is_contiguous() || !source->is_contiguous())
            return false;
    }
    for (size_t i=0; i<targets.size(); ++i)
        targets[i]->copy_into(sources[i], false);
    return true;
}

// A write into metadata has no bytes to change. Validate its logical contract
// without submitting the source graph; real destinations cannot read meta data.
bool VarHolder::metadata_write(VarHolder* target, VarHolder* source, bool check_autograd,
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions,
        std::unordered_set<StorageMutationVersion*>* storage_versions) {
    if (!target->var->is_meta) {
        source->var->require_storage("copy from meta into real tensor");
        return false;
    }
    USER_CHECK(target->var->shape == source->var->shape)
        << "Meta assignment requires matching shapes";
    USER_CHECK(target->var->dtype() == source->var->dtype())
        << "Meta assignment requires matching dtypes";
    if (check_autograd) target->check_inplace_autograd();
    target->record_inplace_write_impl(logical_versions, storage_versions);
    return true;
}

void VarHolder::copy_into(VarHolder* src, bool sync_src) {
    if (metadata_write(this, src)) return;
    copy_into_impl(src, sync_src, nullptr);
}

#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)
#ifdef IS_ROCM
EXTERN_LIB void rocm_fill_bytes(void* dst, Device device, int value, size_t size);
#endif

namespace {
constexpr BackendId byte_fill_backend =
#ifdef IS_ROCM
    BackendId::Rocm;
#else
    BackendId::Cuda;
#endif

void fill_device_bytes(Var* var, int value, const char* trace_name) {
    const Device device = allocation_device(var->allocator);
    USER_CHECK(device.backend == byte_fill_backend) << "fill destination left its accelerator";
    StepTraceDirectOpScope trace(trace_name, device.index, var->size);
    backend_compute_stream_acquire();
#ifdef IS_ROCM
    rocm_fill_bytes(var->mem_ptr, device, value, var->size);
#else
    cuda_fill_bytes(var->mem_ptr, device, value, var->size);
#endif
    if (device.index >= 0 && device.index < 64)
        backend_compute_stream_release(1ull << device.index);
}
} // namespace
#endif

bool VarHolder::try_fill_bool_cuda(bool value) {
    if (var->is_meta) return false;
#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)
    if ((!runtime_flag_no_grad() && !var->is_stop_grad())
            || state_capture_active() || graph_capture_active()
            || var->dtype() != ns_bool || var->num <= 0 || !var->is_contiguous()
            || var->capture_owners || var->flag(VarFlags::_kept)
            || !var->placement.explicit_backend || var->placement.device.backend != byte_fill_backend)
        return false;
    ExecutorEntryScope entry;
    if (var->device_id != current_device() || (view && !storage_view_is_physical())
            || (var->allocator && !var->allocator->is_cuda()))
        return false;
    auto* base = view && view->base ? view->base : this;
    for (auto* record = base->views; record; record = record->next)
        if (!record->owner->storage_view_is_physical()) return false;

    // A self-copy preserves prior readers, materializes the destination and
    // records one mutation. It never copies bytes or rebinds the storage.
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (byte_fill_backend == BackendId::Cuda) {
        cuda_assert_primary_context(var->device_id);
    }
#endif
    copy_into(this, false);
    fill_device_bytes(var, int(value), "fill_bool");
    return true;
#else
    (void)value;
    return false;
#endif
}

bool VarHolder::try_fill_zero_cuda() {
#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)
    if ((!runtime_flag_no_grad() && !var->is_stop_grad())
            || state_capture_active() || graph_capture_active()
            || var->num <= 0 || !var->is_contiguous()
            || var->capture_owners || var->flag(VarFlags::_kept)
            || !var->placement.explicit_backend || var->placement.device.backend != byte_fill_backend)
        return false;
    NanoString dt = var->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float64
            && dt != ns_int8 && dt != ns_int16 && dt != ns_int32 && dt != ns_int64
            && dt != ns_uint8 && dt != ns_bool && dt != ns_complex64 && dt != ns_complex128)
        return false;
    ExecutorEntryScope entry;
    if (var->device_id != current_device() || (view && !storage_view_is_physical())
            || (var->allocator && !var->allocator->is_cuda()))
        return false;
    auto* base = view && view->base ? view->base : this;
    for (auto* record = base->views; record; record = record->next)
        if (!record->owner->storage_view_is_physical()) return false;

    // A self-copy preserves prior readers, materializes the destination and
    // records one mutation; the zero memset is stream-ordered with no sync_all.
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (byte_fill_backend == BackendId::Cuda) {
        cuda_assert_primary_context(var->device_id);
    }
#endif
    copy_into(this, false);
    fill_device_bytes(var, 0, "fill_zero");
    return true;
#else
    return false;
#endif
}

void VarHolder::copy_into_impl(VarHolder* src, bool sync_src,
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions,
        bool check_autograd,
        bool refresh_conj,
        std::unordered_set<StorageMutationVersion*>* storage_versions) {
    var->require_storage("physical storage copy");
    src->var->require_storage("physical storage copy");
    if (check_autograd) check_inplace_autograd();
    ExecutorEntryScope entry;
    // Preserve saved values before a physical write can invalidate their
    // recomputation inputs. Holder sinks may have fused those values away.
    if (PREDICT_BRANCH_NOT_TAKEN(may_have_saved_storage_readers(var))) {
        auto readers = saved_storage_readers({var});
        if (!readers.empty()) materialize_step_values(readers, false);
    }
    // Neither sync waits on the device; both only resolve what the Var is
    // still pending on. The copy itself is stream-ordered against the work
    // already queued, which is what makes this usable once per step.
    if (refresh_conj) {
        if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
            refresh_conj_if_stale();
        if (src && PREDICT_BRANCH_NOT_TAKEN(src->has_conj_in_view()))
            src->refresh_conj_if_stale();
        sync(false, false);
    } else if (!var->is_finished()) {
        // Internal in-place buffer update from copy_view_into_impl: write into
        // the already-validated destination buffer without re-allocating it via
        // refresh_conj_if_stale(), so existing aliases sharing this buffer stay coherent.
        runtime_executor().run_sync({var}, false, false);
    }
    // A kept graph re-executes whenever its output is synced, so a reader
    // that already has the bytes -- the caller of a replayed graph -- must be
    // able to say so instead of paying for the whole graph again.
    if (sync_src) src->sync(false, false);
    USER_CHECK(src->var->mem_ptr || src->var->size == 0)
        << "_copy_into(sync_src=False) needs a source that already holds its "
           "bytes; this one has never been executed";
    validate_logical_copy_alias(this, src);
    auto plan = validate_storage_copy(var, src->var);
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (accelerator_backend_id() == BackendId::Cuda) {
        if (var->allocator && var->allocator->is_cuda()) {
            cuda_assert_primary_context(var->device_id < 0 ? 0 : var->device_id);
        } else if (src->var->allocator && src->var->allocator->is_cuda()) {
            cuda_assert_primary_context(src->var->device_id < 0 ? 0 : src->var->device_id);
        }
    }
#endif
    record_inplace_write_impl(logical_versions, storage_versions);
    if (plan == StorageCopy::NoOp) return;
    // A strided source -- a channels-last activation read as NCHW, a
    // transposed view -- is made dense first; the copy below moves raw bytes.
    unique_ptr<VarHolder> dense;
    if (plan == StorageCopy::Snapshot) {
        // Proven disjoint gapped aliases may interleave within their spans.
        // Snapshot via the existing device copy op before any destination
        // write, rather than reading a source that earlier runs overwrite.
        static auto make_copy = op_constructor<VarPtr, Var*>("copy");
        dense.reset(new VarHolder(make_copy(src->var)));
        dense->sync(false, false);
        src = dense.get();
    } else if (!src->var->is_contiguous()) {
        dense.reset(new VarHolder(contiguous_storage(src->var)));
        dense->sync(false, false);
        src = dense.get();
    }
    check_inplace_target(src->var, "_copy_into source");
    // Already there: an in-place update wrote into this very buffer (a step
    // capture taking over its state, see `capture_owners`).
    if (src->var->mem_ptr == var->mem_ptr) return;
    if (src->var->allocator == var->allocator
            && src->var->allocation == var->allocation) {
        auto dst_address = reinterpret_cast<uintptr_t>(var->mem_ptr);
        auto src_address = reinterpret_cast<uintptr_t>(src->var->mem_ptr);
        USER_CHECK(dst_address + var->size <= src_address
                || src_address + src->var->size <= dst_address)
            << "_copy_into source and destination partially overlap";
    }
    auto device_of = [](Var* v) {
        Device d{};
        if (v->allocator && v->allocator->is_cuda())
            d = Device{accelerator_backend_id(), v->device_id < 0 ? 0 : v->device_id};
        return d;
    };
    auto destination_device = device_of(var);
    auto source_device = device_of(src->var);
    uint64 copy_devices = 0;
    if (destination_device.backend != BackendId::Cpu
            && destination_device.index >= 0 && destination_device.index < 64)
        copy_devices |= (1ull << destination_device.index);
    if (source_device.backend != BackendId::Cpu
            && source_device.index >= 0 && source_device.index < 64)
        copy_devices |= (1ull << source_device.index);
    struct CopyStreamGuard {
        uint64 devices;
        explicit CopyStreamGuard(uint64 devs) : devices(devs) {
            if (devices) backend_compute_stream_acquire();
        }
        ~CopyStreamGuard() {
            if (devices) {
                try { backend_compute_stream_release(devices); } catch (...) {}
            }
        }
    } copy_stream_guard(copy_devices);
    const int trace_dev = destination_device.backend != BackendId::Cpu
        ? destination_device.index
        : (source_device.backend != BackendId::Cpu ? source_device.index : -1);
    StepTraceDirectOpScope copy_trace("copy_into", trace_dev, var->size);
    if (var->is_contiguous()) {
        backend_copy(var->mem_ptr, destination_device,
                     src->var->mem_ptr, source_device, var->size, true);
        return;
    }
    if (destination_device.backend != BackendId::Cpu
            && destination_device.backend == source_device.backend
            && destination_device.index == source_device.index) {
        vector<int64> shape, strides;
        for (uint d = 0; d < var->shape.size(); ++d) {
            shape.push_back(var->shape[d]);
            strides.push_back(var->storage_stride(d));
        }
        if (backend_copy_strided_from_dense(var->mem_ptr, src->var->mem_ptr,
                destination_device, shape, strides, var->dsize())) return;
    }
    // Coalesce the innermost contiguous dimensions. Each run uses the same
    // backend/stream copy as the dense path, without rebinding either holder
    // or reading accelerator data on the host.
    int64 run = 1;
    int leading = var->shape.size();
    for (int d=int(var->shape.size())-1; d>=0; --d) {
        if (var->shape[d] != 1 && var->storage_stride(d) != run) break;
        run *= var->shape[d];
        leading = d;
    }
    auto width = var->dsize();
    for (int64 i=0; i<var->num; i+=run) {
        int64 remainder = i/run, offset = 0;
        for (int d=leading-1; d>=0; --d) {
            offset += (remainder % var->shape[d]) * var->storage_stride(d);
            remainder /= var->shape[d];
        }
        backend_copy(static_cast<char*>(var->mem_ptr)+offset*width, destination_device,
                     static_cast<char*>(src->var->mem_ptr)+i*width, source_device,
                     run*width, true);
    }
}

void VarHolder::release_kept() {
    ExecutorEntryScope entry;
    // Breadth is irrelevant, reaching everything is not: an intermediate is
    // only reclaimable once nothing upstream of the output still carries the
    // mark, and the graph is a DAG, so the visited set is what keeps a
    // diamond from being walked twice.
    vector<Var*> stack{var};
    std::unordered_set<Var*> seen{var};
    while (stack.size()) {
        Var* v = stack.back();
        stack.pop_back();
        v->set_flag(VarFlags::_kept, 0);
        Op* op = v->input();
        if (!op) continue;
        for (Var* in : op->inputs())
            if (seen.insert(in).second)
                stack.push_back(in);
    }
}

void VarHolder::set_data(ArrayArgs&& array) {
    ExecutorEntryScope entry;
    sync(true);
    for (uint i=0; i<var->shape.size(); ++i)
        USER_CHECK(var->shape[i] <= 1 || var->storage_stride(i) != 0)
            << "Dense data assignment requires non-overlapping storage";
    USER_CHECK(array.dtype.dsize() == var->dtype().dsize()
        && array.dtype.is_int() == var->dtype().is_int());
    int64 size = array.dtype.dsize();
    for (int i=0; i<array.shape.size(); i++)
        size *= array.shape[i];
    USER_CHECK(size==var->size);
#ifdef HAS_ACCELERATOR
    migrate_to_cpu(var, runtime_executor().allocator);
#endif
    var->note_storage_mutation();
    unique_ptr<char[]> packed;
    const void* src_ptr = array.ptr;
    if (var->num > 0 && !array_args_is_contiguous(array)) {
        packed = pack_contiguous_array_args(array, var->num);
        src_ptr = packed.get();
    }
    if (var->is_contiguous()) {
        std::memcpy(var->mem_ptr, src_ptr, size);
    } else {
        for (int64 i=0; i<var->num; ++i) {
            int64 remainder=i, offset=0;
            for (int d=int(var->shape.size())-1; d>=0; --d) {
                offset += (remainder % var->shape[d]) * var->storage_stride(d);
                remainder /= var->shape[d];
            }
            std::memcpy((char*)var->mem_ptr+offset*var->dsize(),
                        (const char*)src_ptr+i*var->dsize(), var->dsize());
        }
    }
}

VarHolder::VarHolder(Var* v) : var(v) {
    // Var holder has both forward and backward liveness
    own_holder();
    var->own_both_liveness();
    add_hold_vars(this);
}

VarHolder::VarHolder(VarPtr&& v) {
    var = v.ptr;
    v.ptr = nullptr;
    own_holder();
    add_hold_vars(this);
}

VarHolder::VarHolder(VarHolder* v) : var(v->var) {
    // The source is freed without a destructor below. Unlink it while its
    // address is valid, then publish this replacement without changing Var
    // liveness. An explicitly released source must remain unpublished.
    if (v->var_holder_prev) {
        v->release_holder();
        own_holder();
    }
    runtime_holder_state().replace(v->holder_link, holder_link,
                                   v->pending_link, pending_link, this);
    capture_record = v->capture_record;
    // `v` is discarded without running ~VarHolder, so what ~VarHolder would
    // have relinked has to be relinked here: `v`'s own view record and the
    // records of every view that named `v` as its base. The records themselves
    // do not move, so only the back-pointers on the other side change.
    view = v->view;
    if (view) view->owner = this;
    views = v->views;
    for (auto* w = views; w; w = w->next) w->base = this;
    v->view = nullptr;
    v->views = nullptr;
    // free memory without calling deconstructor
    operator delete(v);
}

// The runtime owner maintains the weak-sync cursor and makes repeated unlink
// safe, including destruction after release_from_holders().
static inline void unlink_from_hold_vars(VarHolder* self) {
    runtime_holder_state().erase(self->holder_link, self->pending_link);
}

void VarHolder::release_from_holders() {
    if (PREDICT_BRANCH_NOT_TAKEN(!var)) return;
    if (runtime_holder_state().contains(holder_link))
        unlink_from_hold_vars(this);
    release_holder();
}

static auto make_array_from_pyobj = op_constructor<VarPtr, PyObject*>("array");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
static auto make_transpose_view = op_constructor<VarPtr, Var*, NanoVector>("transpose");

static auto make_storage_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto make_storage_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
static auto make_dtype_view = op_constructor<VarPtr, Var*, NanoVector, NanoString>("reinterpret_view");
static auto make_strided_view = op_constructor<VarPtr, Var*, NanoVector, NanoVector, int64, int64>("strided_view");
static auto make_strided_view_grad = op_constructor<VarPtr, Var*, Var*, NanoVector, NanoVector, int64, NanoVector, int64, int64>("strided_view");
static VarPtr flat_typed_view(Var* value, NanoString target_dtype) {
    auto dense = contiguous_storage(value);
    if (target_dtype == ns_void || target_dtype == dense->dtype())
        return make_storage_reshape(dense.ptr, NanoVector({dense->num}));
    int64 total_bytes = dense->num * static_cast<int64>(dense->dsize());
    int64 elem_bytes = static_cast<int64>(target_dtype.dsize());
    USER_CHECK(elem_bytes > 0) << "Invalid reinterpret target dtype";
    int64 typed_elems = total_bytes / elem_bytes;
    int64 used_bytes = typed_elems * elem_bytes;
    if (used_bytes == total_bytes)
        return make_dtype_view(dense.ptr, NanoVector({typed_elems}), target_dtype);
    auto u8 = make_dtype_view(dense.ptr, NanoVector({total_bytes}), ns_uint8);
    VarSlices vs(1);
    vs.slices[0].slice = Slice{0, used_bytes, 1, 0};
    auto prefix = make_getitem(u8.ptr, move(vs));
    return make_dtype_view(prefix.ptr, NanoVector({typed_elems}), target_dtype);
}

static VarPtr apply_view_step(Var* value, const VarViewStep& step,
                             bool physical = false) {
    if (step.kind == VarViewStep::Strided) {
        if (step.dtype != ns_void && step.dtype != value->dtype()) {
            auto reinterp = flat_typed_view(value, step.dtype);
            auto result = make_strided_view(
                reinterp.ptr, NanoVector(step.axes), NanoVector(step.strides),
                step.storage_offset, -1);
            result.set_stop_grad(true);
            return result;
        }
        return make_strided_view(value, NanoVector(step.axes), NanoVector(step.strides),
                                 step.storage_offset, -1);
    }
    if (step.kind == VarViewStep::Detach)
        return jittor::detach(value);
    if (step.kind == VarViewStep::Expand)
        return make_storage_broadcast(value, NanoVector(step.axes), NanoVector());
    if (step.kind == VarViewStep::Reshape)
        return make_storage_reshape(value, NanoVector(step.axes));
    if (step.kind == VarViewStep::Conj)
        return make_unary(value, ns_conj);
    if (step.kind == VarViewStep::Reinterpret) {
        auto result = make_dtype_view(value, NanoVector(step.axes), step.dtype);
        if (!step.preserve_grad)
            result.set_stop_grad(true);
        return result;
    }
    if (step.kind == VarViewStep::Transpose)
        return physical ? storage_view_transpose(value, NanoVector(step.axes))
                        : make_transpose_view(value, NanoVector(step.axes));
    return make_getitem(value, VarSlices(step.slices));
}

VarHolder::VarHolder(PyObject* obj, NanoString dtype) {
    auto vp = make_array_from_pyobj(obj);
    if (dtype != ns_void)
        vp = make_unary(vp, dtype);
    var = vp.ptr;
    vp.ptr = nullptr;
    own_holder();
    add_hold_vars(this);
}


static void unlink_view_owner(VarView* view) {
    if (auto* base = view->base) {
        if (view->prev) view->prev->next = view->next;
        else base->views = view->next;
        if (view->next) view->next->prev = view->prev;
    }
    view->base = nullptr;
    Py_CLEAR(view->base_weakref);
    view->prev = view->next = nullptr;
    // A data replacement keeps this record for provenance only.
    view->writeback_anchor.reset();
}

VarView::~VarView() {
    Py_XDECREF(base_owner);
    Py_XDECREF(base_weakref);
    Py_XDECREF(base_owner_weakref);
}

static size_t count_views(VarView* head) {
    size_t n = 0;
    for (auto* w = head; w; w = w->next) ++n;
    return n;
}

void VarHolder::bind_python_owner(PyObject* owner, bool retain_view_base) {
    // Acquire weakrefs without holding a live `VarView*` iterator across
    // allocating Python APIs (`make_py_weakref`), in case GC unlinks a view.
    vector<PyOwnedPtr> new_refs;
    for (size_t needed = count_views(views); new_refs.size() < needed; needed = count_views(views)) {
        new_refs.reserve(needed);
        for (size_t i = new_refs.size(); i < needed; ++i)
            new_refs.emplace_back(make_py_weakref(owner));
    }
    vector<PyOwnedPtr> old_refs;
    old_refs.reserve(new_refs.size());
    python_owner = owner;
    retain_view_base_owner = retain_view_base;
    size_t idx = 0;
    for (auto* w = views; w; w = w->next, ++idx) {
        old_refs.emplace_back(w->base_weakref);
        w->base_weakref = new_refs[idx].release();
    }
    old_refs.clear();
    retain_python_view_base();
}

void VarHolder::retain_python_view_base() {
    if (!retain_view_base_owner || !view || view->base_owner || !view->base)
        return;
    auto* root = view->base;
    // A .data replacement can orphan a root's writeback while its public
    // provenance still names the original root object.
    PyObject* owner = root->view && root->view->base_owner
        ? root->view->base_owner : root->python_owner;
    if (!owner || owner == python_owner) return;
    PyOwnedPtr ref(make_py_weakref(owner));
    Py_INCREF(owner);
    view->base_owner = owner;
    PyOwnedPtr old_ref(view->base_owner_weakref);
    view->base_owner_weakref = ref.release();
}

void VarHolder::clear_collectable_view_base() {
    if (view) {
        Py_CLEAR(view->base_owner);
        Py_CLEAR(view->base_owner_weakref);
    }
}

PyObject* VarHolder::view_base_object() {
    PyObject* owner = nullptr;
    if (view && !view->detached_base) {
        if (view->base_owner)
            owner = live_weakref_target(view->base_owner_weakref);
        if (!owner && view->base && view->base->python_owner) {
            owner = live_weakref_target(view->base_weakref);
            if (owner && owner != view->base->python_owner)
                owner = nullptr;
        }
    }
    if (!owner) owner = Py_None;
    Py_INCREF(owner);
    return owner;
}

PyObject* VarHolder::storage_view_base_object() {
    PyObject* owner = nullptr;
    if (view && view->base && view->base->python_owner) {
        owner = live_weakref_target(view->base_weakref);
        if (owner && owner != view->base->python_owner)
            owner = nullptr;
    }
    if (!owner) owner = Py_None;
    Py_INCREF(owner);
    return owner;
}

VarHolder* VarHolder::storage_flat_view() {
    if (!var->is_finished() || (!var->mem_ptr && var->size)) {
        ExecutorEntryScope entry;
        runtime_executor().run_sync({var}, false, false);
    }
    if (!var->mem_ptr || !var->allocator) {
        NanoVector flat_shape;
        flat_shape.push_back(var->num);
        return new VarHolder(make_storage_reshape(var, flat_shape));
    }
    size_t dsize = var->dsize();
    size_t span = (size_t)var->storage_span_bytes();
    size_t total_bytes = span > 0 ? (var->storage_offset_bytes + span) : 0;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (var->storage && var->storage->capacity_bytes >= 0) {
            total_bytes = std::max(total_bytes, static_cast<size_t>(var->storage->capacity_bytes));
        } else if (var->storage_capacity_bytes >= 0) {
            total_bytes = std::max(total_bytes, static_cast<size_t>(var->storage_capacity_bytes));
        }
        for (Var* peer = var->share_next; peer && peer != var; peer = peer->share_next) {
            if (peer->storage && peer->storage->capacity_bytes >= 0)
                total_bytes = std::max(total_bytes, static_cast<size_t>(peer->storage->capacity_bytes));
            else if (peer->storage_capacity_bytes >= 0)
                total_bytes = std::max(total_bytes, static_cast<size_t>(peer->storage_capacity_bytes));
            size_t peer_span = (size_t)peer->storage_span_bytes();
            if (peer_span > 0)
                total_bytes = std::max(total_bytes, peer->storage_offset_bytes + peer_span);
        }
    }
    if (total_bytes == 0) {
        NanoVector flat_shape;
        flat_shape.push_back(0);
        return new VarHolder(make_storage_reshape(var, flat_shape));
    }
    if (var->storage_offset_bytes == 0 && var->is_contiguous() && var->shape.size() == 1
            && total_bytes == span) {
        return new VarHolder(ready_storage_alias(this));
    }
    NanoVector flat_shape;
    NanoString dt = var->dtype();
    if (dsize > 0 && total_bytes % dsize == 0) {
        flat_shape.push_back((int64)(total_bytes / dsize));
    } else {
        dt = ns_uint8;
        flat_shape.push_back((int64)total_bytes);
    }
    {
        VarPtr flat(flat_shape, dt);
        const int64 rel_to_base = -static_cast<int64>(var->storage_offset_bytes);
        if (materialize_shared_storage_alias(
                flat.ptr, var, rel_to_base,
                /*share_version=*/true, /*inherit_placement=*/true)) {
            flat->set_stop_grad();
            flat->autograd_alias = std::make_shared<AutogradAliasState>();
            flat->autograd_alias->version = ensure_autograd_alias()->version;
            flat->autograd_alias->creation_version = *flat->autograd_alias->version;
            flat->finish_pending_liveness();
            return new VarHolder(move(flat));
        }
    }
    return new VarHolder(ready_storage_alias(this));
}

static bool shares_physical_storage(Var* value, Var* base);

static bool matches_channels_last_strides(const Var* var) {
    int rank = var->shape.size();
    if ((rank != 4 && rank != 5) || (int)var->storage_strides.size() != rank)
        return false;
    int64 c = var->shape[1];
    if (rank == 4) {
        int64 h = var->shape[2], w = var->shape[3];
        int64 exp[4] = {h * w * c, 1, w * c, c};
        for (int i = 0; i < 4; ++i)
            if (var->shape[i] > 1 && var->storage_strides[i] != exp[i]) return false;
        return true;
    }
    int64 d = var->shape[2], h = var->shape[3], w = var->shape[4];
    int64 exp[5] = {d * h * w * c, 1, h * w * c, w * c, c};
    for (int i = 0; i < 5; ++i)
        if (var->shape[i] > 1 && var->storage_strides[i] != exp[i]) return false;
    return true;
}

bool VarHolder::reanchor_views_to_flat(VarHolder* flat) {
    if (!flat || flat == this || view) return false;
    if (!var->is_finished() || !flat->var->is_finished()) {
        ExecutorEntryScope entry;
        vector<Var*> to_sync;
        if (!var->is_finished()) to_sync.push_back(var);
        if (!flat->var->is_finished()) to_sync.push_back(flat->var);
        for (auto* w = views; w; w = w->next)
            if (w->owner && w->owner->var && !w->owner->var->is_finished())
                to_sync.push_back(w->owner->var);
        if (!to_sync.empty())
            runtime_executor().run_sync(to_sync, false, false);
    } else if (views) {
        vector<Var*> to_sync;
        for (auto* w = views; w; w = w->next)
            if (w->owner && w->owner->var && !w->owner->var->is_finished())
                to_sync.push_back(w->owner->var);
        if (!to_sync.empty()) {
            ExecutorEntryScope entry;
            runtime_executor().run_sync(to_sync, false, false);
        }
    }
    if (!shares_physical_storage(var, flat->var)) return false;
    if (!flat->var->is_contiguous() || flat->var->shape.size() != 1) return false;
    if (flat->var->dtype() != var->dtype()) return false;
    vector<VarViewStep> prefix;
    size_t dsize = var->dsize();
    if (dsize == 0 || var->storage_offset_bytes % dsize != 0) return false;
    int64 off = (int64)(var->storage_offset_bytes / dsize);
    if (off > 0 || var->num != flat->var->num) {
        VarSlices slices(1);
        slices.slices[0].slice = Slice{off, off + var->num, 1, 0};
        prefix.emplace_back(move(slices));
    }
    if (var->is_contiguous()) {
        if (var->shape.size() != 1)
            prefix.emplace_back(VarViewStep::Reshape, NanoVector(var->shape));
    } else if (matches_channels_last_strides(var)) {
        if (var->shape.size() == 4) {
            NanoVector nhwc;
            nhwc.push_back(var->shape[0]);
            nhwc.push_back(var->shape[2]);
            nhwc.push_back(var->shape[3]);
            nhwc.push_back(var->shape[1]);
            NanoVector perm;
            perm.push_back(0); perm.push_back(3); perm.push_back(1); perm.push_back(2);
            prefix.emplace_back(VarViewStep::Reshape, move(nhwc));
            prefix.emplace_back(move(perm));
        } else {
            NanoVector ndhwc;
            ndhwc.push_back(var->shape[0]);
            ndhwc.push_back(var->shape[2]);
            ndhwc.push_back(var->shape[3]);
            ndhwc.push_back(var->shape[4]);
            ndhwc.push_back(var->shape[1]);
            NanoVector perm;
            perm.push_back(0); perm.push_back(4); perm.push_back(1); perm.push_back(2); perm.push_back(3);
            prefix.emplace_back(VarViewStep::Reshape, move(ndhwc));
            prefix.emplace_back(move(perm));
        }
    } else if (views) {
        return false;
    }
    // Phase 1a: acquire replacement weakrefs without holding a live `VarView*`
    // iterator across allocating Python APIs (`make_py_weakref`).
    vector<PyOwnedPtr> new_base_refs;
    for (size_t needed = count_views(views); new_base_refs.size() < needed; needed = count_views(views)) {
        new_base_refs.reserve(needed);
        for (size_t i = new_base_refs.size(); i < needed; ++i)
            new_base_refs.emplace_back(make_py_weakref(flat->python_owner));
    }
    // Phase 1b: pure C++ allocation of combined steps (no Python GC possible).
    vector<vector<VarViewStep>> new_steps;
    vector<pair<VarHolder*, PyStrongRef>> reanchored_owners;
    for (auto* w = views; w; w = w->next) {
        if (!prefix.empty()) {
            vector<VarViewStep> combined;
            combined.reserve(prefix.size() + w->steps.size());
            for (const auto& s : prefix) combined.push_back(s);
            for (const auto& s : w->steps) combined.push_back(s);
            new_steps.push_back(move(combined));
        }
        if (w->owner)
            reanchored_owners.emplace_back(w->owner, PyStrongRef(w->owner->python_owner));
    }
    // Phase 2: non-throwing intrusive relink; defer Python decrefs until both
    // intrusive lists are consistent and `retain_python_view_base()` finishes.
    vector<PyOwnedPtr> old_py_refs;
    old_py_refs.reserve(new_base_refs.size() * 3);
    size_t idx = 0;
    for (auto* w = views; w; ++idx) {
        auto* next = w->next;
        if (!prefix.empty()) {
            w->steps = move(new_steps[idx]);
            w->recompute_conj_flags();
        }
        w->base = flat;
        w->prev = nullptr;
        w->next = flat->views;
        if (flat->views) flat->views->prev = w;
        flat->views = w;
        w->physical_storage = w->physical_storage
            && w->owner && shares_physical_storage(w->owner->var, flat->var);
        old_py_refs.emplace_back(w->base_weakref);
        w->base_weakref = new_base_refs[idx].release();
        old_py_refs.emplace_back(w->base_owner);
        w->base_owner = nullptr;
        old_py_refs.emplace_back(w->base_owner_weakref);
        w->base_owner_weakref = nullptr;
        w = next;
    }
    views = nullptr;
    for (auto& entry : reanchored_owners)
        entry.first->retain_python_view_base();
    return true;
}

void VarHolder::drop_view() {
    if (!view) return;
    auto* previous = view;
    view = nullptr;
    unlink_view_owner(previous);
    // Releasing a retained Python root can run user finalizers. They must
    // observe the detached record, never a record currently being destroyed.
    delete previous;
}

static bool shares_physical_storage_unlocked(Var* value, Var* base) {
    if (!value || !base) return false;
    Var* slow = value;
    Var* fast = value;
    while (value) {
        if (value == base) return true;
        if (value->mem_ptr && base->mem_ptr && value->allocator
                && value->allocator == base->allocator
                && value->allocation == base->allocation)
            return true;
        value = value->share_src;
        slow = slow ? slow->share_src : nullptr;
        fast = fast && fast->share_src ? fast->share_src->share_src : nullptr;
        // Malformed sharing cycles cannot establish a view relationship.
        if (slow && slow == fast) return false;
    }
    return false;
}

static bool shares_physical_storage(Var* value, Var* base) {
    // A pending share_with link is positive evidence before allocation. Two
    // null pointers are not; after execution allocation identity is decisive.
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    return shares_physical_storage_unlocked(value, base);
}

void mark_storage_view_input_holders(Var* input) {
    if (!input) return;
    VarHolder* head = input->holder;
    if (!head) return;
    // Fast path: single already-enrolled (or non-Python) holder avoids any
    // Python C-API calls or heap allocation on repeated storage views.
    if (head->var_holder_next == head
            && (head->var != input || !head->python_owner || head->python_owner_weakref))
        return;
    bool any_unmarked = false;
    VarHolder* cur = head;
    do {
        if (cur->var == input && cur->python_owner && !cur->python_owner_weakref) {
            any_unmarked = true;
            break;
        }
        cur = cur->var_holder_next;
    } while (cur && cur != head);
    if (!any_unmarked) return;
    if (!Py_IsInitialized() || !PyGILState_Check()) return;

    // Snapshot and strongly pin eligible Python wrappers before calling
    // allocating Python APIs (`PyWeakref_NewRef`), so GC or reentrant
    // finalizers cannot invalidate holders or mutate the intrusive ring.
    struct PinnedPyOwner {
        PyObject* obj = nullptr;
        explicit PinnedPyOwner(PyObject* p) noexcept : obj(p) { Py_XINCREF(obj); }
        PinnedPyOwner(PinnedPyOwner&& o) noexcept : obj(o.obj) { o.obj = nullptr; }
        PinnedPyOwner& operator=(PinnedPyOwner&& o) noexcept {
            if (this != &o) {
                Py_XDECREF(obj);
                obj = o.obj;
                o.obj = nullptr;
            }
            return *this;
        }
        PinnedPyOwner(const PinnedPyOwner&) = delete;
        PinnedPyOwner& operator=(const PinnedPyOwner&) = delete;
        ~PinnedPyOwner() { Py_XDECREF(obj); }
    };
    struct Candidate {
        VarHolder* holder;
        PinnedPyOwner owner;
    };
    vector<Candidate> candidates;
    cur = head;
    do {
        if (cur->var == input && cur->python_owner && !cur->python_owner_weakref
                && Py_TYPE(cur->python_owner)->tp_weaklistoffset != 0
                && Py_REFCNT(cur->python_owner) > 0) {
            candidates.push_back(Candidate{cur, PinnedPyOwner(cur->python_owner)});
        }
        cur = cur->var_holder_next;
    } while (cur && cur != head);

    for (auto& c : candidates) {
        if (c.holder->var != input || c.holder->python_owner != c.owner.obj
                || c.holder->python_owner_weakref)
            continue;
        PyObject* ref = PyWeakref_NewRef(c.owner.obj, nullptr);
        if (!ref) {
            PyErr_Clear();
            throw std::runtime_error("cannot create weak reference to Python VarHolder");
        }
        if (c.holder->var == input && c.holder->python_owner == c.owner.obj
                && !c.holder->python_owner_weakref) {
            c.holder->python_owner_weakref = ref;
        } else {
            Py_DECREF(ref);
        }
    }
}

struct LivePythonHolderLookup {
    VarHolder* holder = nullptr;
    bool ambiguous = false;
    bool expired = false;
};

static bool py_holder_has_observable_state(PyObject* owner) {
    if (!owner) return false;
    if (Py_TYPE(owner) != &PyjtVarHolder.ht_type) return true;
    PyObject** dict_ptr = _PyObject_GetDictPtr(owner);
    return dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0;
}

static bool has_ambiguous_self_sibling(VarHolder* self) {
    if (!self || !self->var) return false;
    Var* value = self->var;
    VarHolder* head = value->holder;
    if (!head) return false;
    bool self_obs = py_holder_has_observable_state(self->python_owner);
    VarHolder* cur = head;
    do {
        if (cur != self && cur->var == value && cur->python_owner
                && cur->python_owner != self->python_owner
                && Py_REFCNT(cur->python_owner) > 0) {
            if (cur->python_owner_weakref) {
                PyObject* target = PyWeakref_GetObject(cur->python_owner_weakref);
                if (!target || target == Py_None) {
                    cur = cur->var_holder_next;
                    continue;
                }
            }
            if (self_obs || py_holder_has_observable_state(cur->python_owner))
                return true;
        }
        cur = cur->var_holder_next;
    } while (cur && cur != head);
    return false;
}

// Walk `value`'s exact intrusive holder ring (`var_holder_next`) rather than
// scanning the global holder list. For weakref-capable Python wrappers,
// validate liveness strictly through the previously established CPython
// weakref so cyclic-GC callbacks can never recover a dying wrapper; if a
// weakref-capable wrapper lacks an established weakref or multiple wrappers
// have observable Python state, mark `ambiguous` so callers decline.
static LivePythonHolderLookup live_python_holder(Var* value) {
    LivePythonHolderLookup result;
    if (!value) return result;
    VarHolder* head = value->holder;
    if (!head) return result;
    bool any_observable = false;
    VarHolder* cur = head;
    do {
        if (cur->var == value && cur->python_owner) {
            PyObject* owner = cur->python_owner;
            if (Py_TYPE(owner)->tp_weaklistoffset != 0) {
                if (!cur->python_owner_weakref) {
                    result.ambiguous = true;
                    return result;
                }
                PyObject* target = PyWeakref_GetObject(cur->python_owner_weakref);
                if (!target || target == Py_None) {
                    result.expired = true;
                    cur = cur->var_holder_next;
                    continue;
                }
                if (!result.holder) {
                    result.holder = cur;
                    any_observable = py_holder_has_observable_state(owner);
                } else if (result.holder->python_owner != owner) {
                    if (any_observable || py_holder_has_observable_state(owner)) {
                        result.ambiguous = true;
                        return result;
                    }
                }
            } else {
                // Without CPython weakref support, never recover a borrowed
                // PyObject* (an unreachable cyclic object can keep refcnt > 0
                // while sentinel finalizers run). Decline if this wrapper has
                // observable Python state; plain dict-free native Vars have no
                // Python hooks and can be traversed/rewrapped via their C++
                // Var* without touching `owner`.
                if (Py_REFCNT(owner) <= 0) {
                    result.expired = true;
                    cur = cur->var_holder_next;
                    continue;
                }
                if (py_holder_has_observable_state(owner) || cur->collectable_view_base()) {
                    result.ambiguous = true;
                    return result;
                }
            }
        }
        cur = cur->var_holder_next;
    } while (cur && cur != head);
    return result;
}

// Wrap a usable Var without invoking `schedule_pending_from_python()`, so
// root discovery never submits work or triggers blocking synchronization
// even when lazy execution is disabled.
static PyObject* wrap_var_without_scheduling(VarPtr&& src) {
    PyObjHolder frontend_type(current_tensor_frontend_type());
    auto vh_type = reinterpret_cast<PyTypeObject*>(frontend_type.obj);
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(move(src));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    bind_python_tensor_owner(obj.obj);
    if (ptr->python_owner && !ptr->python_owner_weakref
            && Py_TYPE(ptr->python_owner)->tp_weaklistoffset != 0) {
        PyObject* ref = PyWeakref_NewRef(ptr->python_owner, nullptr);
        if (!ref) {
            PyErr_Clear();
            throw std::runtime_error("cannot create weak reference to Python VarHolder");
        }
        ptr->python_owner_weakref = ref;
    }
    return obj.release();
}

PyObject* VarHolder::reshape_view_no_schedule(NanoVector shape) {
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    return wrap_var_without_scheduling(make_reshape(var, move(shape)));
}

PyObject* VarHolder::input_no_schedule(int i) {
    USER_CHECK(!var->is_finished()) << "_input_no_schedule requires an unexecuted tensor";
    USER_CHECK(i >= 0 && i < (int)var->input()->inputs().size())
        << "_input_no_schedule index out of range " << i;
    return wrap_var_without_scheduling(VarPtr(var->input()->input(i)));
}

PyObject* VarHolder::grad_storage_view_input(VarHolder* anchor) {
    observe_alias_history();
    if (!var || var->grad_hook || var->flag(VarFlags::_execution_failed))
        Py_RETURN_NONE;
    if (has_ambiguous_self_sibling(this))
        Py_RETURN_NONE;
    Var* probe = (anchor && anchor->var) ? anchor->var : var;
    Var* cur = var;
    // Traverse storage-less or unowned intermediate views entirely in C++ so
    // we never publish a finished storage-less Var to Python or trigger
    // `schedule_pending_from_python()` during read-only root inspection.
    for (int hop = 0; hop < 16; ++hop) {
        Op* op = backward_grad_fn(cur);
        if (!op || !op->is_storage_view()
                || op->_inputs.size() != 1 || op->_inputs[0].is_control())
            Py_RETURN_NONE;
        Var* src = op->_inputs[0].node->var();
        if (!src || src == cur || src->flag(VarFlags::_execution_failed)
                || src->dtype() != cur->dtype()
                || src->is_stop_grad()
                || src->flag(VarFlags::_requires_grad_disabled))
            Py_RETURN_NONE;
        auto lookup = live_python_holder(src);
        if (lookup.ambiguous || lookup.expired)
            Py_RETURN_NONE;
        if (lookup.holder) {
            if (src->is_finished() && !src->mem_ptr && src->size > 0)
                Py_RETURN_NONE;
            if (!shares_physical_storage(probe, src)
                    && (cur == probe || !shares_physical_storage(cur, src)))
                Py_RETURN_NONE;
            Py_INCREF(lookup.holder->python_owner);
            return lookup.holder->python_owner;
        }
        if (src->is_contiguous()) {
            if (src->is_finished() && !src->mem_ptr && src->size > 0)
                Py_RETURN_NONE;
            if (!shares_physical_storage(probe, src)
                    && (cur == probe || !shares_physical_storage(cur, src)))
                Py_RETURN_NONE;
            return wrap_var_without_scheduling(VarPtr(src));
        }
        // Unowned non-contiguous intermediate: enforce C++ grad_hook and
        // storage continuity before advancing inside C++.
        if (src->grad_hook)
            Py_RETURN_NONE;
        if (src->is_finished()) {
            if (src->mem_ptr) {
                if (!shares_physical_storage(probe, src))
                    Py_RETURN_NONE;
            } else if (!probe->is_finished() || !probe->mem_ptr) {
                Py_RETURN_NONE;
            }
        } else if (!shares_physical_storage(cur, src)) {
            Py_RETURN_NONE;
        }
        cur = src;
    }
    Py_RETURN_NONE;
}

bool VarHolder::same_step_storage(VarHolder* other) {
    Var* reference = other->var;
    if (var->shape != reference->shape || var->dtype() != reference->dtype())
        return false;
    for (int axis = 0; axis < var->shape.size(); ++axis)
        if (var->storage_stride(axis) != reference->storage_stride(axis)) return false;

    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    if (!reference->mem_ptr || !reference->allocator)
        return false;
    Var* current = var;
    Var* fast = current;
    while (current) {
        if (current->mem_ptr) {
            return current->mem_ptr == reference->mem_ptr
                && current->allocator == reference->allocator
                && current->allocation == reference->allocation;
        }
        if (current->share_offset) return false;
        current = current->share_src;
        fast = fast && fast->share_src ? fast->share_src->share_src : nullptr;
        if (current && current == fast) return false;
    }
    return false;
}

bool VarHolder::storage_view_is_physical() {
    if (!view || !view->physical_storage) return false;
    return !view->base || shares_physical_storage(var, view->base->var);
}

static bool autograd_alias_reaches(VarHolder* holder, VarHolder* base) {
    if (!holder || !base) return false;
    auto base_state = base->var->autograd_alias;
    auto slow = holder->var->autograd_alias;
    if (!slow || !base_state) return true;
    auto fast = slow;
    while (slow) {
        if (slow == base_state) return true;
        slow = slow->source;
        if (fast) fast = fast->source;
        if (fast) {
            if (fast == base_state) return true;
            fast = fast->source;
        }
        if (slow && slow == fast) return false;
    }
    return false;
}

bool VarHolder::view_base_is_trainable_leaf() {
    if (!view) return false;
    if (view->detached_base) return false;
    if (view->has_detached_grad_base) {
        PyObject* bo = live_weakref_target(view->base_owner_weakref);
        if (bo && PyObject_TypeCheck(bo, &PyjtVarHolder.ht_type)) {
            auto* boh = GET_RAW_PTR(VarHolder, bo);
            if (boh && boh != this && boh->var) {
                return !boh->var->is_stop_grad()
                    && !boh->var->flag(VarFlags::_requires_grad_disabled)
                    && jittor::is_backward_leaf(boh->var);
            }
        }
        return false;
    }
    auto* owner = this;
    while (owner->view && owner->view->base)
        owner = owner->view->base;
    if (owner != this && !autograd_alias_reaches(this, owner)) return false;
    Var* base = owner->var;
    if (owner->view) {
        // A Python owner may expire while the differentiable view still owns
        // its native graph. Follow only actual view producers to recover the
        // base; a clone/detach or an arithmetic producer is a real boundary.
        while (Op* producer = base->input()) {
            // Tensor(source) has a CloneOp producer but is a real view only
            // when native view metadata records that provenance. Ordinary
            // clone/detach must remain independent boundaries.
            bool constructor_view = dynamic_cast<CloneOp*>(producer)
                && base->autograd_alias && base->autograd_alias->source
                && base->autograd_alias->recorded_view_history;
            if (producer->is_stop_grad()
                    || !(producer->is_op(op_ids::getitem())
                        || dynamic_cast<ReshapeOp*>(producer)
                        || producer->is_op(op_ids::transpose())
                        || dynamic_cast<FuseTransposeOp*>(producer)
                        || producer->is_op(op_ids::broadcast_to())
                        || producer->is_storage_view()
                        || constructor_view)
                    || producer->_inputs.empty())
                break;
            Var* next = producer->_inputs.front().node->var();
            if (next == base) return false;
            base = next;
        }
    }
    return !base->is_stop_grad()
        && !base->flag(VarFlags::_requires_grad_disabled)
        && jittor::is_backward_leaf(base);
}

static bool has_detach_step(const vector<VarViewStep>& steps) {
    return std::any_of(steps.begin(), steps.end(), [](const VarViewStep& step) {
        return step.kind == VarViewStep::Detach;
    });
}

void VarHolder::orphan_views() {
    // A lone detach of the entire tensor has no geometry to preserve.
    // Once the source dies, clone().detach() is an independent leaf. Keep
    // actual view steps and shared records for their storage checks below.
    if (!view && views && !views->next && views->steps.size() == 1
            && views->ends_in_detach()) {
        views->owner->drop_view();
        return;
    }
    // No one sibling necessarily spans the entire allocation. Retain the
    // original geometry without keeping a Python owner or a sync_all sink.
    std::shared_ptr<VarHolder> anchor;
    if (views && views->next && var) {
        for (auto* w = views; w; w = w->next) {
            if (!has_detach_step(w->steps)) continue;
            try {
                // A data rebind can replace storage on the same Var. Pin
                // materialized bytes independently, without its old graph.
                auto source = var->is_finished() && var->allocator && var->mem_ptr
                    ? ready_storage_alias(this) : VarPtr(var);
                auto root = std::make_shared<VarHolder>(move(source));
                root->release_from_holders();
                root->views = views;
                anchor = move(root);
            } catch (const std::exception& e) {
                // This path also runs in ~VarHolder. Always unlink the old base.
                LOGe << "could not retain detached view storage during teardown:" << e.what();
            }
            break;
        }
    }
    for (auto* w = views; w; ) {
        auto* next = w->next;
        w->physical_storage = w->physical_storage
            && shares_physical_storage(w->owner->var, var);
        w->base = anchor.get();
        w->writeback_anchor = anchor;
        Py_CLEAR(w->base_weakref);
        if (!anchor) w->prev = w->next = nullptr;
        w = next;
    }
    views = nullptr;
}

void VarHolder::detach_for_dealloc() {
    python_owner = nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(state_capture != nullptr))
        state_capture->erase(this);
    orphan_views();
    if (view) unlink_view_owner(view);
}

VarHolder* VarHolder::set_view_of(VarHolder* base, VarSlices&& slices,
                                bool inherit_requires_grad) {
    drop_view();
    if (!base) return this;
    for (int i=0; i<slices.n; i++)
        // An advanced index gathers, so its result is a copy -- and the Var*
        // it indexes with would outlive nothing in particular.
        if (slices.slices[i].is_var()) return this;
    if (inherit_requires_grad) {
        bool enabled = base->get_requires_grad();
        // A view whose creation recorded no edge can inherit a later source
        // activation. Its public flag must not create an accumulator or turn
        // an already constructed consumer into a recorded edge.
        bool unrecorded = runtime_flag_no_grad() || !enabled;
        if (unrecorded && var->is_stop_grad()
                && (var->dtype().is_float() || var->dtype().is_complex()))
            start_grad();
        set_requires_grad_impl(enabled);
        if (unrecorded)
            var->set_flag(VarFlags::_unrecorded_view);
    }
    attach_view(base, VarViewStep(move(slices)));
    return this;
}

void VarHolder::attach_view(VarHolder* base, VarViewStep final_step,
                            VarHolder* grad_source) {
    // Flatten: a view of a view is recorded against the root, so that the
    // intermediates of `y[1][2]` are free to die with the expression.
    bool physical = shares_physical_storage(var, base->var)
        && (!base->view || base->view->physical_storage);
    VarHolder* root = base;
    vector<VarViewStep> steps;
    if (base->view && base->view->base) {
        root = base->view->base;
        steps.reserve(base->view->steps.size() + 1);
        for (auto& step : base->view->steps) steps.push_back(step);
    }
    if (root == this) return;
    if (autograd_policy.stop_outputs_when_inputs_stopped) {
        VarHolder* alias_src = grad_source ? grad_source : base;
        auto source = alias_src->ensure_autograd_alias();
        auto state = std::make_shared<AutogradAliasState>();
        state->source = source;
        state->version = base->ensure_autograd_alias()->version;
        state->custom_backward_view = source->custom_backward_view;
        state->multi_output_view = source->multi_output_view;
        state->creation_version = (source->custom_backward_view || source->multi_output_view)
            ? source->creation_version : *state->version;
        state->created_without_grad = runtime_flag_no_grad();
        state->recorded_view_history = !runtime_flag_no_grad() && backward_grad_fn(var);
        state->source_edge_enabled = alias_src->get_requires_grad();
        state->inherit_requires_grad = runtime_flag_no_grad() || !alias_src->get_requires_grad();
        state->own_requires_grad = !state->inherit_requires_grad && get_requires_grad();
        var->autograd_alias = move(state);
        if (var->autograd_alias->inherit_requires_grad) {
            if (var->is_stop_grad()
                    && (var->dtype().is_float() || var->dtype().is_complex())) {
                auto state = var->autograd_alias;
                bool own_requires_grad = state->own_requires_grad;
                start_grad();
                state->own_requires_grad = own_requires_grad;
                var->autograd_alias = move(state);
            }
            var->set_flag(VarFlags::_unrecorded_view);
            var->refresh_alias_requires_grad();
        }
    }
    // Consecutive detaches preserve geometry and cut the same edge.
    // Keep one boundary so repeated detach() does not copy a growing
    // chain or replay redundant writeback steps.
    if (final_step.kind != VarViewStep::Detach || steps.empty()
            || steps.back().kind != VarViewStep::Detach)
        steps.push_back(move(final_step));
    size_t phys_step_off = 0;
    int64 phys_root_bytes = -1;
    if (!physical) {
        if (base->view && shares_physical_storage(var, base->var)) {
            phys_step_off = base->view->physical_step_offset;
            phys_root_bytes = base->view->physical_root_bytes;
        } else {
            phys_step_off = steps.size();
            phys_root_bytes = var->num * static_cast<int64>(var->dsize());
        }
    }
    PyOwnedPtr base_wr(make_py_weakref(root->python_owner));
    view = new VarView{root, this, move(steps), nullptr, root->views, physical,
                       phys_step_off, phys_root_bytes, nullptr,
                       nullptr, nullptr};
    view->base_weakref = base_wr.release();
    view->recompute_conj_flags();
    var->set_flag(VarFlags::_inference_tensor, base->var->flag(VarFlags::_inference_tensor));
    if (root->views) root->views->prev = view;
    root->views = view;
    PyObject* detached_owner = nullptr;
    size_t grad_step_off = 0;
    if (base->view && base->view->detached_base && base->python_owner) {
        detached_owner = base->python_owner;
        grad_step_off = base->view->steps.size();
    } else if (base->view && base->view->has_detached_grad_base && base->view->base_owner) {
        PyObject* live = live_weakref_target(base->view->base_owner_weakref);
        if (live && live == base->view->base_owner) {
            detached_owner = live;
            grad_step_off = base->view->grad_step_offset;
        }
    }
    if (detached_owner) {
        Py_INCREF(detached_owner);
        view->base_owner = detached_owner;
        view->base_owner_weakref = make_py_weakref(detached_owner);
        view->has_detached_grad_base = true;
        view->grad_step_offset = grad_step_off;
    } else {
        retain_python_view_base();
    }
    if (has_conj_in_view()) {
        auto root_tok = root->var->storage_version_token();
        if (var->peek_storage_version() != root_tok)
            var->set_storage_version(root_tok);
        record_conj_sync_version();
    }
}

VarHolder* VarHolder::detach() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        return detach_conj_view();
    const bool native_writeback = !autograd_policy.stop_outputs_when_inputs_stopped
        && !autograd_policy.preserve_requires_grad_on_assignment;
    if (!native_writeback) return new VarHolder(jittor::detach(var));
    if (view && view->base)
        ensure_autograd_alias()->version = view->base->ensure_autograd_alias()->version;
    unique_ptr<VarHolder> out(new VarHolder(jittor::detach(var)));
    // Native lazy assignment replaces a holder's graph node. Share the weak
    // writeback chain so live aliases see its replacement, while prior readers
    // keep their original input. Explicit-grad frontends mutate physical
    // storage directly and must not acquire differentiable view provenance.
    out->attach_view(this, VarViewStep(
        VarViewStep::Detach, NanoVector(var->shape), var->dtype()));
    return out.release();
}

VarHolder* VarHolder::set_transpose_view_of(VarHolder* base, NanoVector axes) {
    USER_CHECK(base) << "transpose view requires a source";
    auto rank = base->var->shape.size();
    USER_CHECK(axes.size() == rank) << "transpose view axes must match source rank";
    vector<bool> seen(rank, false);
    NanoVector normalized;
    for (int i=0; i<rank; ++i) {
        auto axis = axes[i] < 0 ? axes[i] + rank : axes[i];
        USER_CHECK(axis >= 0 && axis < rank && !seen[axis])
            << "transpose view axes must be a permutation";
        seen[axis] = true;
        normalized.push_back(axis);
    }
    drop_view();
    attach_view(base, VarViewStep(move(normalized)));
    return this;
}

bool VarHolder::is_last2_transpose_view() {
    if (!is_view() || view->steps.empty()) return false;
    const auto& step = view->steps.back();
    if (step.kind != VarViewStep::Transpose || step.axes.size() < 2) return false;
    int rank = step.axes.size();
    for (int i=0; i<rank; ++i) {
        int expected = i < rank-2 ? i : (i == rank-2 ? rank-1 : rank-2);
        if (step.axes[i] != expected) return false;
    }
    return true;
}

VarHolder* VarHolder::set_storage_view_of(VarHolder* base, bool expand) {
    USER_CHECK(base) << "Storage view requires a source";
    drop_view();
    NanoVector target_shape(var->shape);
    if (!expand && var->has_dynamic_shape()) {
        if (auto* prod = dynamic_cast<ReshapeOp*>(var->input()))
            target_shape = prod->shape;
    }
    attach_view(base, VarViewStep(expand ? VarViewStep::Expand : VarViewStep::Reshape,
                                  move(target_shape)));
    return this;
}

VarHolder* VarHolder::set_dtype_view_of(VarHolder* base, bool preserve_grad) {
    USER_CHECK(base && shares_physical_storage(var, base->var))
        << "dtype view requires shared physical storage";
    drop_view();
    attach_view(base, VarViewStep(NanoVector(var->shape), var->dtype(), preserve_grad));
    if (!preserve_grad) {
        // Tensor.view(dtype) shares the mutation version but has no autograd
        // relationship, even for a same-dtype view of a trainable source.
        // Establish it as an independent detached gradient root so derived views
        // propagate provenance to this view, rebase differentiable writes onto
        // it, and refresh sibling views from the updated root.
        if (view) {
            view->detached_base = true;
            if (view->has_detached_grad_base) {
                Py_CLEAR(view->base_owner);
                Py_CLEAR(view->base_owner_weakref);
                view->has_detached_grad_base = false;
                view->grad_step_offset = 0;
                retain_python_view_base();
            }
        }
        if (var->autograd_alias) {
            auto state = var->autograd_alias;
            state->source.reset();
            state->inherit_requires_grad = false;
            state->own_requires_grad = false;
            state->created_without_grad = false;
            state->recorded_view_history = false;
            state->source_edge_enabled = false;
            state->multi_output_view = false;
            state->custom_backward_view = false;
            state->creation_version = state->version ? *state->version : 0;
        }
        var->set_flag(VarFlags::_unrecorded_view, 0);
        stop_grad();
    }
    return this;
}

VarHolder* VarHolder::storage_permute(NanoVector axes) {
    return new VarHolder(storage_view_transpose(grad_input(), axes));
}

static bool axes_swap_last2(const NanoVector& axes) {
    const int rank = static_cast<int>(axes.size());
    if (rank < 2) return false;
    for (int i = 0; i < rank - 2; ++i)
        if (axes[i] != i) return false;
    return axes[rank - 2] == rank - 1 && axes[rank - 1] == rank - 2;
}

static Var* unwrap_pending_last2_transpose(Var* v) {
    if (!v || v->is_finished() || !v->input() || v->num <= 0
            || !v->is_contiguous() || v->shape.size() < 2)
        return nullptr;
    const size_t ndim = v->shape.size();
    Var* base = nullptr;
    Op* prod = v->input();
    if (auto* tp = dynamic_cast<TransposeOp*>(prod)) {
        if (!tp->storage_view && axes_swap_last2(tp->axes))
            base = tp->x;
    } else if (auto* r_out = dynamic_cast<ReshapeOp*>(prod)) {
        Var* mid = r_out->x;
        if (mid && !mid->is_finished() && mid->input() && mid->is_contiguous()
                && (v->is_stop_grad() || !mid->is_stop_grad())) {
            if (auto* tp = dynamic_cast<TransposeOp*>(mid->input())) {
                if (!tp->storage_view && axes_swap_last2(tp->axes)
                        && tp->x && !tp->x->is_finished() && tp->x->input()
                        && tp->x->is_contiguous()
                        && (v->is_stop_grad() || !tp->x->is_stop_grad())) {
                    if (auto* r_in = dynamic_cast<ReshapeOp*>(tp->x->input())) {
                        Var* cand = r_in->x;
                        const size_t tr = tp->axes.size();
                        if (cand && cand->shape.size() == ndim
                                && tp->x->shape[tr - 2] == cand->shape[ndim - 2]
                                && tp->x->shape[tr - 1] == cand->shape[ndim - 1]) {
                            base = cand;
                        }
                    }
                }
            }
        }
    }
    if (!base || base->shape.size() != ndim || base->dtype() != v->dtype()
            || !base->is_contiguous() || base->num != v->num
            || base->placement != v->placement
            || (!v->is_stop_grad() && base->is_stop_grad()))
        return nullptr;
    for (size_t i = 0; i + 2 < ndim; ++i)
        if (base->shape[i] != v->shape[i]) return nullptr;
    if (base->shape[ndim - 2] != v->shape[ndim - 1]
            || base->shape[ndim - 1] != v->shape[ndim - 2])
        return nullptr;
    if (auto ver = base->peek_storage_version()) {
        if (ver->externally_visible.load(std::memory_order_relaxed))
            return nullptr;
    }
    return base;
}

VarHolder* VarHolder::transpose_view_base() {
    USER_CHECK(is_last2_transpose_view()) << "tensor is not a live last-two-axis transpose view";
    // When this view's current pending graph node is already a contiguous
    // last-2-axis transpose of `base` (already refreshed by refresh_views on
    // any base reassignment), return a zero-copy reshape alias of `base`
    // directly instead of replaying every earlier view step (which would
    // duplicate an upstream permute/slice chain).
    if (Var* base = unwrap_pending_last2_transpose(var)) {
        if (var->is_stop_grad() && !base->is_stop_grad())
            return new VarHolder(jittor::detach(base));
        static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        return new VarHolder(make_reshape(base, base->shape));
    }
    VarPtr value(view->base->var);
    // Give the Python result its own Var/holder identity. The full basic view
    // aliases storage without stealing the source Var's holder back-pointer.
    if (view->steps.size() == 1)
        value = make_getitem(value.ptr, VarSlices(0));
    for (size_t i=0; i+1<view->steps.size(); ++i)
        value = apply_view_step(value.ptr, view->steps[i]);
    if (var->is_stop_grad() && !value->is_stop_grad())
        value = jittor::detach(value.ptr);
    return new VarHolder(move(value));
}

bool VarHolder::is_pending_last2_transpose() {
    return !is_view() && unwrap_pending_last2_transpose(var) != nullptr;
}

VarHolder* VarHolder::pending_last2_transpose_base() {
    Var* base = is_view() ? nullptr : unwrap_pending_last2_transpose(var);
    USER_CHECK(base) << "tensor is not a pending last-two-axis transpose";
    if (var->is_stop_grad() && !base->is_stop_grad())
        return new VarHolder(jittor::detach(base));
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    return new VarHolder(make_reshape(base, base->shape));
}

NanoVector VarHolder::transpose_view_axes() {
    if (!is_view() || view->steps.empty()) return NanoVector();
    const auto& step = view->steps.back();
    if (step.kind != VarViewStep::Transpose) return NanoVector();
    return step.axes;
}

NanoVector VarHolder::producer_transpose_axes() {
    if (var->is_finished()) return NanoVector();
    Op* op = var->input();
    if (!op) return NanoVector();
    if (auto* transpose = dynamic_cast<TransposeOp*>(op)) return transpose->axes;
    if (auto* transpose = dynamic_cast<FuseTransposeOp*>(op)) return transpose->axes;
    return NanoVector();
}

VarHolder* VarHolder::transpose_view_source() {
    USER_CHECK(transpose_view_axes().size()) << "tensor is not a live transpose view";
    VarHolder* root = view->base;
    VarPtr value(root->var);
    if (view->steps.size() == 1)
        value = make_getitem(value.ptr, VarSlices(0));
    for (size_t i=0; i+1<view->steps.size(); ++i)
        value = apply_view_step(value.ptr, view->steps[i]);
    auto* result = new VarHolder(move(value));
    vector<VarViewStep> steps(view->steps.begin(), view->steps.end() - 1);
    // A view needs a step to write back through; the root itself is one
    // whole-shape reshape away.
    if (steps.empty())
        steps.emplace_back(VarViewStep::Reshape, NanoVector(root->var->shape));
    bool physical = shares_physical_storage(result->var, root->var)
        && (!root->view || root->view->physical_storage);
    PyOwnedPtr base_wr(make_py_weakref(root->python_owner));
    result->view = new VarView{root, result, move(steps), nullptr, root->views, physical,
                               0, -1, nullptr, nullptr, nullptr};
    result->view->base_weakref = base_wr.release();
    if (view->has_detached_grad_base && view->base_owner
            && view->grad_step_offset < result->view->steps.size()) {
        PyObject* live = live_weakref_target(view->base_owner_weakref);
        if (live && live == view->base_owner) {
            Py_INCREF(live);
            result->view->base_owner = live;
            result->view->base_owner_weakref = make_py_weakref(live);
            result->view->has_detached_grad_base = true;
            result->view->grad_step_offset = view->grad_step_offset;
        }
    }
    result->view->recompute_conj_flags();
    if (root->views) root->views->prev = result->view;
    root->views = result->view;
    return result;
}

// Whether one recorded view step still applies to `value`.
//
// A view is a lazy expression over its base's data, so it can only be
// re-derived while that data has the shape the steps were recorded against.
// A rebind can change the number of elements -- `x.data = y` allows it, and
// vLLM-Omni's layerwise offload swaps a parameter for a zero-element
// placeholder -- and re-applying a reshape or expand step to the new data then
// aborts the process (reshape_op.cc: "reshape shape is invalid for input of
// size [x_items(0) == y_items(1152)]"). Slices are left alone: they were
// already only ever recorded against a compatible shape.
static bool view_step_fits(Var* value, const VarViewStep& step) {
    if (step.kind == VarViewStep::Detach)
        return value->shape == step.axes && value->dtype() == step.dtype;
    if (step.kind == VarViewStep::Strided) {
        if (step.axes.size() != step.strides.size() || step.storage_offset < 0)
            return false;
        bool empty = false;
        int64 hi = step.storage_offset;
        for (int i = 0; i < (int)step.axes.size(); ++i) {
            if (step.axes[i] == 0) empty = true;
            if (step.axes[i] > 1) hi += (step.axes[i] - 1) * step.strides[i];
        }
        if (empty) return true;
        NanoString step_dtype = (step.dtype != ns_void) ? step.dtype : value->dtype();
        int64 elem_bytes = static_cast<int64>(step_dtype.dsize());
        if (elem_bytes <= 0) return false;
        int64 total_bytes = (step_dtype != value->dtype())
            ? value->num * static_cast<int64>(value->dsize())
            : value->storage_span_bytes();
        int64 max_elems = total_bytes / elem_bytes;
        return hi < max_elems;
    }
    if (step.kind == VarViewStep::Conj)
        return value->dtype().is_complex();
    if (step.kind == VarViewStep::Reinterpret) {
        int64 target = 1;
        for (int i=0; i<(int)step.axes.size(); ++i) target *= step.axes[i];
        return target * step.dtype.dsize() == value->num * value->dsize();
    }
    if (step.kind == VarViewStep::Slice) return true;
    // A transpose step stores the axes permutation, not a shape: it applies to
    // any value of the same rank.
    if (step.kind == VarViewStep::Transpose)
        return (int)step.axes.size() == value->shape.size();
    // Reshape and Expand both record the *target* shape in `axes`, and each has
    // to be tested against what it actually constrains. Neither constrains the
    // base's rank, and only one constrains the element count.
    //
    // Testing both against both is what this did before, and it rejected the
    // ordinary cases rather than the broken ones: a reshape's target rank is
    // unrelated to its base's by definition, so `x.view(-1)` on anything of
    // rank > 1 failed the rank comparison; and an expand's target holds MORE
    // elements than its source by construction, so every widening expand failed
    // the element-count comparison. A rejected step drops the view, which
    // freezes it at whatever data it last saw and silently stops write-through
    // from ever reaching the base again -- no error, no warning.
    if (step.kind == VarViewStep::Reshape) {
        int64 target = 1;
        int neg_dims = 0;
        for (int i = 0; i < (int)step.axes.size(); i++) {
            if (step.axes[i] < 0) {
                ++neg_dims;
            } else {
                target *= step.axes[i];
            }
        }
        if (neg_dims > 1) return false;
        if (neg_dims == 1) {
            if (value->num == 0) return true;
            return target > 0 && (value->num % target) == 0;
        }
        return target == value->num;
    }
    // Expand: the target is still usable when, aligned from the right, every
    // source axis either already matches it or is 1 and can be widened to it.
    // Extra leading target axes are exactly what broadcasting introduces.
    int extra = (int)step.axes.size() - (int)value->shape.size();
    if (extra < 0) return false;
    for (int i = 0; i < (int)value->shape.size(); i++)
        if (step.axes[i + extra] >= 0
                && value->shape[i] != step.axes[i + extra]
                && value->shape[i] != 1)
            return false;
    return true;
}

static void preserve_copy_storage(VarPtr& value, VarHolder* destination) {
    if (destination->var->is_meta) {
        if (value && value->is_meta
                && value->shape == destination->var->shape
                && value->dtype() == destination->var->dtype()) {
            value->storage_strides = destination->var->storage_strides;
            value->storage_offset_bytes = destination->var->storage_offset_bytes;
            value->storage_capacity_bytes = destination->var->storage_capacity_bytes;
        }
        return;
    }
    if (!destination->var->allocator) return;
    unique_ptr<VarHolder> storage(new VarHolder(ready_storage_alias(destination)));
    VarHolder replacement(move(value));
    replacement.sync(false, false);
    USER_CHECK(replacement.var->shape == storage->var->shape
            && replacement.var->dtype() == storage->var->dtype())
        << "copy commit cannot preserve incompatible storage geometry";
    auto version = storage->var->storage_version_token();
    replacement._update(storage.get(), false);
    replacement.var->set_storage_version(move(version));
    USER_CHECK(replacement.var->mem_ptr == storage->var->mem_ptr)
        << "copy commit did not retain its actual allocation";
    value = VarPtr(replacement.var);
}

static bool var_has_differentiable_consumer(Var* v, Op* ignore_op = nullptr);
static bool shapes_squeeze_compatible(const NanoVector& a, const NanoVector& b);

struct ScopedNoGrad {
    bool prev;
    explicit ScopedNoGrad(bool val) : prev(runtime_flag_no_grad()) { runtime_flag_no_grad() = val; }
    ~ScopedNoGrad() { runtime_flag_no_grad() = prev; }
};

static GradCallback make_nograd_origin_tape_callback(
        const NanoVector& captured_shape, int64 captured_num) {
    return GradCallback(
        [captured_shape, captured_num](int n_douts, Var** douts, int n_dins, VarPtr* dins) {
            (void)n_douts;
            if (n_dins <= 0 || !douts || !douts[0]) return;
            Var* dout = douts[0];
            if (dout->shape == captured_shape) {
                dins[0] = VarPtr(dout);
                return;
            }
            if (dout->num == captured_num
                    && shapes_squeeze_compatible(dout->shape, captured_shape)) {
                auto dense = contiguous_storage(dout);
                dins[0] = make_storage_reshape(dense.ptr, NanoVector(captured_shape));
                return;
            }
            USER_CHECK(false)
                << "Function returned an invalid gradient at index 0 - got "
                << dout->shape << " but expected shape compatible with " << captured_shape;
        },
        []() {}
    );
}

void VarHolder::refresh_transpose_views(bool preserve_grad_policy, VarView* only,
        bool preserve_copy_storage, VarHolder* direct_mutated_owner) {
    auto resolve_detached_grad_root = [](VarView* rec) -> VarHolder* {
        if (!rec || !rec->has_detached_grad_base) return nullptr;
        PyObject* bo = live_weakref_target(rec->base_owner_weakref);
        if (bo && PyObject_TypeCheck(bo, &PyjtVarHolder.ht_type)) {
            auto* boh = GET_RAW_PTR(VarHolder, bo);
            if (boh && boh->var) return boh;
        }
        return nullptr;
    };
    auto is_conj_record_stale = [this](VarView* rec) -> bool {
        if (!rec || !rec->has_conj) return false;
        auto cur_tok = var->peek_storage_version();
        uint64 cur_sv = cur_tok ? cur_tok->value.load(std::memory_order_acquire) : 0;
        uint64 cur_av = var->autograd_alias ? var->autograd_alias->load_version() : 0;
        return !(cur_tok == rec->conj_base_token
            && cur_sv == rec->conj_sync_version
            && cur_av == rec->conj_alias_version);
    };
    auto refresh_one = [&](VarView* record) {
        if (!record || !record->owner) return;
        VarHolder* replay_root = this;
        size_t step_start = 0;
        bool detached_parent_expired = false;
        if (record->has_detached_grad_base) {
            VarHolder* grad_root = resolve_detached_grad_root(record);
            if (grad_root && record->grad_step_offset <= record->steps.size()) {
                replay_root = grad_root;
                step_start = record->grad_step_offset;
            } else {
                detached_parent_expired = true;
            }
        }
        auto state = record->owner->var->autograd_alias;
        bool rebase = !detached_parent_expired && !record->detached_base
            && state && !state->created_without_grad && state->source
            && (state->recorded_view_history || state->source->requires_grad())
            && state->creation_version != *state->version;
        bool conj_keep_grad = !detached_parent_expired && record->has_conj && !record->detached_base
            && state && !state->created_without_grad
            && (state->recorded_view_history || (state->source && state->source->requires_grad()))
            && !record->owner->var->is_stop_grad()
            && !record->owner->var->flag(VarFlags::_unrecorded_view);
        bool record_grad = rebase || conj_keep_grad;
        bool freeze_edge = rebase && state->recorded_view_history && !replay_root->get_requires_grad();
        // Rebuilding a view after an unrecorded store is graph bookkeeping,
        // not a new user operation under that store's no-grad scope. Views
        // originally created with recording enabled keep a recorded producer.
        const bool keep_detached_leaf = runtime_flag_no_grad()
            && record->ends_in_detach() && !record->owner->var->is_stop_grad();
        struct RecordingScope {
            bool previous;
            Var* source;
            bool disabled;
            RecordingScope(bool record, Var* source, bool freeze_edge)
                : previous(runtime_flag_no_grad()), source(source),
                  disabled(source->flag(VarFlags::_requires_grad_disabled)) {
                if (record) runtime_flag_no_grad() = false;
                if (freeze_edge) source->set_flag(VarFlags::_requires_grad_disabled);
            }
            ~RecordingScope() {
                source->set_flag(VarFlags::_requires_grad_disabled, disabled);
                runtime_flag_no_grad() = previous;
            }
        } recording(record_grad || keep_detached_leaf, replay_root->var, freeze_edge);
        VarPtr value(replay_root->var);
        bool fits = true;
        bool physical = !replay_root->view || replay_root->view->physical_storage;
        for (size_t idx = step_start; idx < record->steps.size(); ++idx) {
            const auto& step = record->steps[idx];
            if (!view_step_fits(value.ptr, step)) {
                fits = false;
                break;
            }
            VarPtr next_value;
            if (freeze_edge && !replay_root->var->is_stop_grad()) {
                // Snapshot the disabled source edge without permanently stopping
                // the recorded view. Otherwise rebind_view_result must clone a
                // stopped value and the alias becomes a new backward leaf.
                AutogradPolicyOverride keep_producer(
                    {false, autograd_policy.preserve_requires_grad_on_assignment});
                next_value = apply_view_step(value.ptr, step, record->physical_storage);
            } else {
                next_value = apply_view_step(value.ptr, step, record->physical_storage);
            }
            physical = physical && shares_physical_storage(next_value.ptr, value.ptr);
            value = move(next_value);
        }
        if (fits) {
            VarHolder* owner = record->owner;
            unique_ptr<VarHolder> saved_nograd_origin;
            unique_ptr<VarHolder> saved_hook_origin;
            unique_ptr<VarHolder> saved_deferred_hook_origin;
            std::shared_ptr<GradCallback> temporarily_moved_hook;
            if (record->detached_base || detached_parent_expired) {
                bool owner_stopped = owner->var->is_stop_grad();
                bool owner_trainable = record->detached_base && owner->get_requires_grad()
                    && !owner_stopped
                    && !owner->var->flag(VarFlags::_requires_grad_disabled);
                if (owner_trainable && !jittor::is_backward_leaf(owner->var)) {
                    // `owner` is a detached storage alias that has acquired its own
                    // differentiable non-leaf history (e.g. via `d.copy_(v)` or `d.real = v`).
                    // Refresh its forward values from physical storage while preserving
                    // its existing backward graph without connecting backward to `this`.
                    // Anchor every value-only refresh directly against a stable
                    // `nograd_root_origin` so:
                    //  1. hooks registered before OR after refresh target the same
                    //     logical producer and observe merged pre+post branch grads;
                    //  2. repeated alias refreshes drop transient identity TapeOps and
                    //     keep live Var count O(1) instead of chaining O(N) TapeOps.
                    value = jittor::detach(value.ptr);
                    if (value->is_stop_grad())
                        value.set_stop_grad(false);
                    if (record->has_conj) {
                        auto root_tok = var->storage_version_token();
                        if (value->peek_storage_version() != root_tok)
                            value->set_storage_version(root_tok);
                    }
                    Var* orig_var = nullptr;
                    if (owner->hook_origin && owner->hook_origin->var)
                        saved_hook_origin = move(owner->hook_origin);
                    if (owner->nograd_root_origin && owner->nograd_root_origin->var) {
                        orig_var = owner->nograd_root_origin->var;
                        saved_nograd_origin = move(owner->nograd_root_origin);
                    } else {
                        orig_var = owner->var;
                        saved_nograd_origin.reset(new VarHolder(VarPtr(orig_var)));
                    }
                    // Keep hooks solely on `orig_var` so assign_var never duplicates
                    // them onto transient refresh TapeOp Vars.
                    if (owner->var != orig_var && owner->var->grad_hook) {
                        if (!orig_var->grad_hook)
                            orig_var->grad_hook = move(owner->var->grad_hook);
                        else
                            owner->var->grad_hook.reset();
                    }
                    struct EnableGradScope {
                        bool prev;
                        EnableGradScope() : prev(runtime_flag_no_grad()) { runtime_flag_no_grad() = 0; }
                        ~EnableGradScope() { runtime_flag_no_grad() = prev; }
                    } eg_guard;
                    AutogradPolicyOverride policy_guard({true, true});
                    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
                    VarHolder rep_holder(make_tape(value.ptr));
                    GradCallback cb = make_nograd_origin_tape_callback(
                        NanoVector(orig_var->shape), orig_var->num);
                    new Tapes(vector<Var*>{orig_var}, &rep_holder, move(cb));
                    value = VarPtr(rep_holder.var);
                    if (owner->var == orig_var && orig_var->grad_hook)
                        temporarily_moved_hook = move(orig_var->grad_hook);
                } else if (owner_trainable
                        && jittor::is_backward_leaf(owner->var)
                        && var_has_differentiable_consumer(owner->var)) {
                    // Preserve prior detached leaf Var while live external forward graphs
                    // still depend on it so pre-refresh losses accumulate into `owner.grad`.
                    owner->prune_prior_leaf_vars();
                    auto leaf_hook = owner->var->grad_hook;
                    if (leaf_hook) owner->var->grad_hook.reset();
                    owner->prior_leaf_vars.push_back(
                        unique_ptr<VarHolder>(new VarHolder(VarPtr(owner->var))));
                    value = jittor::detach(value.ptr);
                    if (leaf_hook && !value->grad_hook)
                        value->grad_hook = move(leaf_hook);
                    if (!owner_stopped && value->is_stop_grad())
                        value.set_stop_grad(false);
                } else {
                    value = jittor::detach(value.ptr);
                    if (!owner_stopped && value->is_stop_grad())
                        value.set_stop_grad(false);
                }
            } else if (state && !record_grad
                    && (owner->var->flag(VarFlags::_unrecorded_view)
                        || owner->var->is_stop_grad())) {
                value = jittor::detach(value.ptr);
            }
            if (record->has_conj) {
                auto root_tok = var->storage_version_token();
                if (value->peek_storage_version() != root_tok)
                    value->set_storage_version(root_tok);
            }
            if (rebase && !record->detached_base && !detached_parent_expired
                    && owner != direct_mutated_owner) {
                Var* existing_hook =
                    (owner->deferred_hook_origin && owner->deferred_hook_origin->var
                        && owner->deferred_hook_origin->var->grad_hook)
                    ? owner->deferred_hook_origin->var
                    : ((owner->hook_origin && owner->hook_origin->var
                            && owner->hook_origin->var->grad_hook)
                        ? owner->hook_origin->var
                        : (owner->var->grad_hook ? owner->var : nullptr));
                if (existing_hook && !jittor::is_backward_leaf(existing_hook))
                    saved_deferred_hook_origin.reset(new VarHolder(VarPtr(existing_hook)));
            }
            owner->rebind_view_result(move(value), preserve_grad_policy, preserve_copy_storage);
            if (saved_nograd_origin) {
                if (temporarily_moved_hook && saved_nograd_origin->var)
                    saved_nograd_origin->var->grad_hook = move(temporarily_moved_hook);
                owner->nograd_root_origin = move(saved_nograd_origin);
            }
            if (saved_hook_origin)
                owner->hook_origin = move(saved_hook_origin);
            if (saved_deferred_hook_origin)
                owner->deferred_hook_origin = move(saved_deferred_hook_origin);
            if (owner->has_conj_in_view())
                owner->record_conj_sync_version();
            if (rebase) {
                state->source_edge_enabled = replay_root->get_requires_grad();
                state->recorded_view_history = true;
                state->inherit_requires_grad = false;
                state->own_requires_grad = true;
                if (!state->multi_output_view && !state->custom_backward_view)
                    state->creation_version = *state->version;
                auto* current = owner->var;
                current->set_flag(VarFlags::_unrecorded_view, 0);
                current->set_flag(VarFlags::_requires_grad_disabled, 0);
            }
            record->physical_storage = physical;
        } else if (record->owner) {
            // The view keeps the data it was taken from, which is what torch's
            // views do after `x.data = y` replaces the storage under them.
            record->owner->drop_view();
        }
    };

    if (only) {
        if (only->has_detached_grad_base) {
            VarHolder* grad_root = resolve_detached_grad_root(only);
            if (grad_root && grad_root->view && grad_root->view->base == this
                    && is_conj_record_stale(grad_root->view)) {
                refresh_one(grad_root->view);
            }
        }
        refresh_one(only);
        return;
    }

    // Two passes ensure detached storage aliases (e.g. `d = x.conj().detach()`)
    // are refreshed before any views derived from them (`d.conj()`, `d.imag`).
    for (int pass = 0; pass < 2; ++pass) {
        for (auto* record = views; record; ) {
            auto* next = record->next;
            if ((pass == 0) == record->detached_base)
                refresh_one(record);
            record = next;
        }
    }
}

struct ScopedNoGrad {
    bool prev;
    explicit ScopedNoGrad(bool val) : prev(runtime_flag_no_grad()) { runtime_flag_no_grad() = val; }
    ~ScopedNoGrad() { runtime_flag_no_grad() = prev; }
};

// A store through detach is invisible to backward. Use the new storage
// for forward, and keep the original edge (even under no_grad). A fresh
// detached input lets Tapes stop its producer without modifying the RHS.
static VarPtr detached_writeback(Var* target, Var* value) {
    auto data = jittor::detach(value);
    if (target->is_stop_grad() || target->flag(VarFlags::_requires_grad_disabled))
        return data;
    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
    ScopedNoGrad record(false);
    VarHolder result(make_tape(data.ptr));
    GradCallback identity([](int, Var** grads, int, VarPtr* inputs) {
        if (grads[0]) inputs[0] = VarPtr(grads[0]);
    }, [] {});
    new Tapes(vector<Var*>{target}, &result, move(identity));
    return VarPtr(result.var);
}

static VarPtr view_assignment_value(Var* base, const vector<VarViewStep>& steps, Var* value) {
    const int n = steps.size();
    // Detach has no geometry. Rebuild and invert the whole chain without
    // recording mutation edges, then restore only the original root edge.
    const bool detached = has_detach_step(steps);
    ScopedNoGrad mutation(detached || runtime_flag_no_grad());
    // What each step is applied to. The first is the base itself; the rest are
    // the intermediates, rebuilt rather than remembered.
    vector<VarPtr> targets(n);
    Var* cur = base;
    for (int i=0; i<n-1; i++) {
        targets[i] = apply_view_step(cur, steps[i]);
        cur = targets[i].ptr;
    }
    // Fold the write back outwards: the innermost slice takes `value`, and each
    // level's result is what the level above writes into its own slice.
    VarPtr updated;
    for (int i=n-1; i>=0; i--) {
        Var* target = i ? targets[i-1].ptr : base;
        if (steps[i].kind == VarViewStep::Detach) continue;
        if (steps[i].kind == VarViewStep::Transpose) {
            const auto& axes = steps[i].axes;
            vector<int64> inverse_values(axes.size());
            for (int j=0; j<axes.size(); ++j) inverse_values[axes[j]] = j;
            NanoVector inverse = NanoVector::make(inverse_values.data(), inverse_values.size());
            updated = make_transpose_view(value, move(inverse));
        } else if (steps[i].kind == VarViewStep::Strided) {
            const auto& step = steps[i];
            USER_CHECK(step.axes.size() == step.strides.size() && step.storage_offset >= 0)
                << "Invalid strided view writeback step";
            if (value->num == 0) {
                updated = target;
            } else {
                vector<int64> st_vec(step.strides.size());
                for (size_t d = 0; d < step.strides.size(); ++d) st_vec[d] = step.strides[d];
                bool dense_unused = true;
                USER_CHECK(strides_are_non_overlapping(step.axes, st_vec, value->num, dense_unused))
                    << "Cannot write to a strided view with overlapping storage; got strides"
                    << step.strides << "for shape" << step.axes;
                int64 hi = step.storage_offset;
                for (size_t d = 0; d < step.axes.size(); ++d)
                    if (step.axes[d] > 1) hi += (step.axes[d] - 1) * step.strides[d];
                NanoString step_dtype = (step.dtype != ns_void) ? step.dtype : target->dtype();
                if (step_dtype == target->dtype()) {
                    USER_CHECK(hi < target->num)
                        << "Strided view writeback offset" << hi << "exceeds target size" << target->num;
                    auto out_pos = strided_flat_offsets(
                        step.axes, step.strides, step.storage_offset, target);
                    auto flat_target = make_storage_reshape(
                        contiguous_storage(target).ptr, NanoVector({target->num}));
                    auto flat_value = make_storage_reshape(
                        contiguous_storage(value).ptr, NanoVector({value->num}));
                    VarSlices vs(1);
                    vs.slices[0].set_var(out_pos.ptr);
                    auto flat_updated = make_setitem(flat_target.ptr, move(vs), flat_value.ptr, ns_void);
                    updated = make_storage_reshape(flat_updated.ptr, NanoVector(target->shape));
                } else {
                    auto dense_target = contiguous_storage(target);
                    int64 target_bytes = dense_target->num * static_cast<int64>(dense_target->dsize());
                    int64 elem_bytes = static_cast<int64>(step_dtype.dsize());
                    USER_CHECK(elem_bytes > 0) << "Invalid strided writeback dtype";
                    int64 target_elems = target_bytes / elem_bytes;
                    int64 used_bytes = target_elems * elem_bytes;
                    USER_CHECK(hi < target_elems)
                        << "Strided view writeback offset" << hi
                        << "exceeds target size" << target_elems;
                    VarPtr target_u8;
                    VarPtr flat_target;
                    if (used_bytes == target_bytes) {
                        flat_target = make_dtype_view(
                            dense_target.ptr, NanoVector({target_elems}), step_dtype);
                    } else {
                        target_u8 = make_dtype_view(
                            dense_target.ptr, NanoVector({target_bytes}), ns_uint8);
                        VarSlices pvs(1);
                        pvs.slices[0].slice = Slice{0, used_bytes, 1, 0};
                        auto prefix_u8 = make_getitem(target_u8.ptr, move(pvs));
                        flat_target = make_dtype_view(
                            prefix_u8.ptr, NanoVector({target_elems}), step_dtype);
                    }
                    auto out_pos = strided_flat_offsets(
                        step.axes, step.strides, step.storage_offset, flat_target.ptr);
                    auto flat_value = make_storage_reshape(
                        contiguous_storage(value).ptr, NanoVector({value->num}));
                    VarSlices vs(1);
                    vs.slices[0].set_var(out_pos.ptr);
                    auto flat_updated = make_setitem(flat_target.ptr, move(vs), flat_value.ptr, ns_void);
                    if (used_bytes == target_bytes) {
                        updated = make_dtype_view(
                            flat_updated.ptr, NanoVector(target->shape), target->dtype());
                    } else {
                        auto updated_prefix_u8 = make_dtype_view(
                            flat_updated.ptr, NanoVector({used_bytes}), ns_uint8);
                        VarSlices put_vs(1);
                        put_vs.slices[0].slice = Slice{0, used_bytes, 1, 0};
                        auto updated_u8 = make_setitem(
                            target_u8.ptr, move(put_vs), updated_prefix_u8.ptr, ns_void);
                        updated = make_dtype_view(
                            updated_u8.ptr, NanoVector(target->shape), target->dtype());
                    }
                }
            }
        } else if (steps[i].kind == VarViewStep::Conj) {
            updated = make_unary(value, ns_conj);
        } else if (steps[i].kind == VarViewStep::Reinterpret) {
            // Invert the byte interpretation, never a numeric cast. This
            // lets a later slice assignment write through the dtype view and
            // through any earlier shape/transpose/slice steps to the root.
            updated = make_dtype_view(value, NanoVector(target->shape), target->dtype());
            if (!steps[i].preserve_grad)
                updated.set_stop_grad(true);
        } else if (steps[i].kind == VarViewStep::Expand || steps[i].kind == VarViewStep::Reshape) {
            USER_CHECK(value->num == target->num)
                << "Cannot write to an expanded view with overlapping storage";
            // Inverting a later transpose may leave logical values strided.
            // A writeback reshape may copy; it is not a storage-view request.
            auto dense = contiguous_storage(value);
            updated = make_storage_reshape(dense.ptr, NanoVector(target->shape));
        } else {
            updated = make_setitem(target, VarSlices(steps[i].slices), value, ns_void);
        }
        value = updated.ptr;
    }
    if (detached) return detached_writeback(base, value);
    return updated;
}

static bool replaces_copy_destination(Var* current, Var* replacement) {
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    auto* storage = current->storage;
    return storage && storage != replacement->storage
        && storage->pending_copy_writes.load(std::memory_order_acquire);
}

VarHolder* VarHolder::resolve_detached_grad_root() {
    if (!view || !view->has_detached_grad_base) return nullptr;
    PyObject* bo = live_weakref_target(view->base_owner_weakref);
    if (bo && PyObject_TypeCheck(bo, &PyjtVarHolder.ht_type)) {
        auto* boh = GET_RAW_PTR(VarHolder, bo);
        if (boh && boh->var && view->grad_step_offset < view->steps.size()
                && autograd_alias_reaches(this, boh)) {
            return boh;
        }
    }
    return nullptr;
}

void VarHolder::refresh_detached_derived_views(
        VarHolder* base, bool policy, bool preserve_storage,
        VarHolder* direct_mutated_owner) {
    if (!base || !python_owner) return;
    for (auto* rec = base->views; rec; ) {
        auto* next = rec->next;
        if (rec != this->view && rec->has_detached_grad_base
                && live_weakref_target(rec->base_owner_weakref) == python_owner) {
            base->refresh_transpose_views(policy, rec, preserve_storage, direct_mutated_owner);
        }
        rec = next;
    }
}

void VarHolder::commit_detached_diff_result(
        VarHolder* base, VarPtr&& result, Var* extra_value,
        bool preserve_policy, bool preserve_storage,
        std::unordered_set<std::shared_ptr<uint64>>& logical_versions,
        std::unordered_set<StorageMutationVersion*>& storage_versions,
        VarHolder* direct_mutated_owner) {
    record_inplace_write_impl(&logical_versions, &storage_versions);
    auto root_tok = base->var->storage_version_token();
    rebind_view_result(move(result), preserve_policy, preserve_storage, direct_mutated_owner);
    if (has_conj_in_view()) {
        if (var->peek_storage_version() != root_tok)
            var->set_storage_version(root_tok);
        record_conj_sync_version();
    }
    if (autograd_policy.preserve_requires_grad_on_assignment) {
        if (extra_value && extra_value != var) {
            extra_value->set_storage_version(root_tok);
            rebase_saved_storage_versions(extra_value);
        }
        rebase_saved_storage_versions(var);
    }
    refresh_detached_derived_views(base, preserve_policy, preserve_storage, direct_mutated_owner);
}

bool VarHolder::write_through_view(Var* value, bool preserve_grad_policy,
        bool defer_self_rebase) {
    if (!view || !view->base) return false;
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    if (replaces_copy_destination(view->base->var, value)
            || (view->ends_in_detach() && !view_step_fits(value, view->steps.back()))) {
        // Rebind only the writer. The submitted transfer and its other waiters
        // must keep their original storage, even for a reshaped alias.
        drop_view();
        return false;
    }
    auto anchor = view->writeback_anchor;
    VarHolder* base = view->base;
    VarHolder* direct_owner = defer_self_rebase ? nullptr : this;
    auto needs_detached_autograd_isolation = [&]() -> bool {
        if (base->get_requires_grad() || backward_grad_fn(base->var) || base->has_grad_hook())
            return true;
        if (get_requires_grad() || backward_grad_fn(var) || has_grad_hook())
            return true;
        if (!runtime_flag_no_grad() && value && !value->is_stop_grad()
                && !value->flag(VarFlags::_requires_grad_disabled))
            return true;
        for (auto* rec = base->views; rec; rec = rec->next) {
            VarHolder* sib = rec->owner;
            if (!sib || !sib->var) continue;
            if (sib->get_requires_grad() || backward_grad_fn(sib->var) || sib->has_grad_hook())
                return true;
        }
        return false;
    };
    // Native detach steps restore the root edge in view_assignment_value.
    // Frontend detach aliases use the separate autograd root below.
    const bool linked_to_base = (!view->detached_base && !view->has_detached_grad_base
            && autograd_alias_reaches(this, base))
        || has_detach_step(view->steps)
        || !needs_detached_autograd_isolation();
    if (linked_to_base) {
        auto updated = view_assignment_value(base->var, view->steps, value);
        record_inplace_write();
        base->rebind_view_result(move(updated), preserve_grad_policy, base->var->is_meta, direct_owner);
        if (value && autograd_policy.preserve_requires_grad_on_assignment
                && !runtime_flag_no_grad() && !value->is_stop_grad()) {
            auto token = base->var->storage_version_token();
            if (view && view->base == base && var && var->peek_storage_version() != token)
                var->set_storage_version(token);
            value->set_storage_version(token);
            rebase_saved_storage_versions(value);
        }
        return true;
    }

    // Detached view writeback (`detached_base`, `has_detached_grad_base`, or an
    // autograd-disconnected dtype view): commit physical bytes into `base` without
    // altering `base`'s leaf identity or autograd graph, while preserving any
    // differentiable mutation history on the detached owner (or `this`).
    ExecutorEntryScope entry;
    PyObjHolder owners(PyList_New(0));
    if (base->python_owner)
        CHECKop(PyList_Append(owners.obj, base->python_owner), ==, 0);
    for (auto* record = base->views; record; record = record->next)
        CHECKop(PyList_Append(owners.obj, GET_OBJ_FROM_RAW_PTR(record->owner)), ==, 0);

    const bool value_requires_grad = value && !value->is_stop_grad()
        && !value->flag(VarFlags::_requires_grad_disabled);

    VarHolder* detached_grad_root = resolve_detached_grad_root();
    unique_ptr<VarHolder> detached_grad_updated;
    bool detached_grad_preserve_policy = preserve_grad_policy;
    bool detached_grad_is_diff = false;
    if (detached_grad_root) {
        if (detached_grad_root->has_conj_in_view())
            detached_grad_root->refresh_conj_if_stale();
        detached_grad_is_diff = !runtime_flag_no_grad()
            && (detached_grad_root->get_requires_grad() || value_requires_grad);
        if (detached_grad_is_diff) {
            detached_grad_preserve_policy =
                !(autograd_policy.preserve_requires_grad_on_assignment
                  && !detached_grad_root->get_requires_grad()
                  && value_requires_grad);
            vector<VarViewStep> tail_steps(
                view->steps.begin() + view->grad_step_offset, view->steps.end());
            detached_grad_updated.reset(new VarHolder(
                view_assignment_value(detached_grad_root->var, tail_steps, value)));
            if (!detached_grad_updated->var->is_meta)
                detached_grad_updated->sync(false, false);
        }
    }

    const bool self_is_diff = !detached_grad_root && !runtime_flag_no_grad()
        && (get_requires_grad() || value_requires_grad);
    VarPtr self_diff_result;
    if (self_is_diff && value) {
        self_diff_result = VarPtr(value);
        if (!self_diff_result->is_meta) {
            VarHolder sync_val{VarPtr(value)};
            sync_val.sync(false, false);
        }
    }

    unique_ptr<VarHolder> phys_updated;
    {
        ScopedNoGrad guard(true);
        phys_updated.reset(new VarHolder(
            view_assignment_value(base->var, view->steps, value)));
        if (!phys_updated->var->is_meta)
            phys_updated->sync(false, false);
    }

    // Commit physical bytes to `base` and any materialized sibling views in a
    // single logical/storage-version transaction without altering `base`'s graph.
    std::unordered_set<std::shared_ptr<uint64>> logical_versions;
    std::unordered_set<StorageMutationVersion*> storage_versions;
    if (!base->copy_view_into_impl(phys_updated.get(), false, &logical_versions, &storage_versions))
        base->copy_into_impl(phys_updated.get(), true, &logical_versions, false, true, &storage_versions);

    if (detached_grad_root) {
        if (detached_grad_is_diff && detached_grad_updated) {
            detached_grad_root->commit_detached_diff_result(
                base, VarPtr(detached_grad_updated->var), value,
                detached_grad_preserve_policy, true,
                logical_versions, storage_versions, direct_owner);
        } else {
            detached_grad_root->record_inplace_write_impl(&logical_versions, &storage_versions);
            if (detached_grad_root->view && detached_grad_root->view->base == base)
                base->refresh_transpose_views(preserve_grad_policy, detached_grad_root->view, false, direct_owner);
            detached_grad_root->refresh_detached_derived_views(base, preserve_grad_policy, false, direct_owner);
        }
    } else if (self_is_diff && self_diff_result.ptr) {
        const bool effective_preserve_policy = preserve_grad_policy
            && !(autograd_policy.preserve_requires_grad_on_assignment
                 && !get_requires_grad() && value_requires_grad);
        commit_detached_diff_result(
            base, move(self_diff_result), value,
            effective_preserve_policy, true,
            logical_versions, storage_versions, direct_owner);
    } else {
        record_inplace_write_impl(&logical_versions, &storage_versions);
        base->refresh_transpose_views(preserve_grad_policy, view, false, direct_owner);
        refresh_detached_derived_views(base, preserve_grad_policy, false, direct_owner);
    }
    return true;
}

bool VarHolder::copy_view_into(VarHolder* src) {
    return copy_view_into_impl(src, true);
}

bool VarHolder::copy_view_into_impl(VarHolder* src, bool check_autograd,
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions_out,
        std::unordered_set<StorageMutationVersion*>* storage_versions_out) {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    if (src && PREDICT_BRANCH_NOT_TAKEN(src->has_conj_in_view()))
        src->refresh_conj_if_stale();
    if (metadata_write(this, src, check_autograd, logical_versions_out, storage_versions_out)) return true;
    if (check_autograd) check_inplace_autograd();
    ExecutorEntryScope entry;
    auto* base = view && view->base ? view->base : this;
    bool materialized = false;
    for (auto* record=base->views; record; record=record->next)
        materialized = materialized || !record->owner->storage_view_is_physical();
    if (!materialized) return false;
    // Backend copies may release the GIL. Pin the original Python holders
    // and copy the weak view records before any synchronization can do so.
    auto anchor = base->views ? base->views->writeback_anchor : nullptr;
    PyObjHolder owners(PyList_New(0));
    if (base->python_owner)
        CHECKop(PyList_Append(owners.obj, base->python_owner), ==, 0);
    vector<std::pair<VarHolder*, vector<VarViewStep>>> records;
    for (auto* record=base->views; record; record=record->next) {
        CHECKop(PyList_Append(owners.obj, GET_OBJ_FROM_RAW_PTR(record->owner)), ==, 0);
        if (!record->owner->storage_view_is_physical())
            records.emplace_back(record->owner, record->steps);
    }
    vector<VarViewStep> target_steps;
    if (view && view->base) target_steps = view->steps;
    // Logical views can own distinct physical allocations. Preserve their
    // pending readers as well as the base before refreshing any of them;
    // the caller need not publish unrelated holder sinks to protect these.
    vector<VarHolder*> written{base};
    for (auto& record : records) written.push_back(record.first);
    preserve_step_readers(written);
    // Keep every existing holder and graph node, preparing the complete write
    // on independent device storage.
    sync(false, false);
    src->sync(false, false);
    validate_logical_copy_alias(this, src);
    if (validate_storage_copy(var, src->var) == StorageCopy::NoOp) {
        record_inplace_write_impl(logical_versions_out, storage_versions_out);
        return true;
    }
    static auto make_copy = op_constructor<VarPtr, Var*>("copy");
    VarPtr staged;
    if (!target_steps.empty()) {
        auto snapshot = make_copy(base->var);
        staged = view_assignment_value(snapshot.ptr, target_steps, src->var);
    } else {
        staged = make_copy(src->var);
    }
    unique_ptr<VarHolder> updated(new VarHolder(move(staged)));
    base->sync(false, false);
    updated->sync(false, false);
    validate_storage_copy(base->var, updated->var);
    vector<VarHolder*> destinations;
    vector<unique_ptr<VarHolder>> unique_destinations;
    vector<unique_ptr<VarHolder>> values;
    // Prioritize contiguous / shorter-step-chain owners of materialized buffers
    // so sibling views sharing the same physical allocation are covered once.
    std::stable_sort(records.begin(), records.end(),
        [](const auto& a, const auto& b) {
            bool a_contig = a.first->var->is_contiguous();
            bool b_contig = b.first->var->is_contiguous();
            if (a_contig != b_contig) return a_contig;
            return a.second.size() < b.second.size();
        });
    for (auto& record : records) {
        auto* destination = record.first;
        // Skip siblings whose physical byte span is already completely covered
        // by an earlier contiguous destination sharing the same allocation.
        if (destination->var->mem_ptr && destination->var->allocator) {
            auto dst_lo = reinterpret_cast<uintptr_t>(destination->var->mem_ptr);
            auto dst_hi = dst_lo + static_cast<uintptr_t>(destination->var->storage_span_bytes());
            bool already_covered = false;
            for (VarHolder* prev : destinations) {
                if (prev->var->allocator == destination->var->allocator
                        && prev->var->allocation == destination->var->allocation
                        && prev->var->is_contiguous() && prev->var->mem_ptr) {
                    auto prev_lo = reinterpret_cast<uintptr_t>(prev->var->mem_ptr);
                    auto prev_hi = prev_lo + static_cast<uintptr_t>(prev->var->size);
                    if (prev_lo <= dst_lo && dst_hi <= prev_hi) {
                        already_covered = true;
                        break;
                    }
                }
            }
            if (already_covered) continue;
        }
        VarPtr value(updated->var);
        VarPtr prefix_value;
        for (size_t s_idx = 0; s_idx < record.second.size(); ++s_idx) {
            const auto& step = record.second[s_idx];
            if (s_idx + 1 == record.second.size() && step.kind == VarViewStep::Strided)
                prefix_value = VarPtr(value.ptr);
            USER_CHECK(view_step_fits(value.ptr, step))
                << "_copy_view_into cannot refresh an incompatible retained view";
            value = apply_view_step(value.ptr, step);
        }
        unique_ptr<VarHolder> prepared(new VarHolder(move(value)));
        prepared->sync(false, false);
        // If this sibling is a read-only overlapping strided view whose owner
        // allocation was not already covered above (e.g. parent transpose expired),
        // refresh its contiguous physical backing span directly from `prefix_value`.
        bool dense_unused = true;
        vector<int64> dst_strides(destination->var->shape.size());
        for (size_t d = 0; d < destination->var->shape.size(); ++d)
            dst_strides[d] = destination->var->storage_stride(d);
        if (!destination->var->is_contiguous()
                && !strides_are_non_overlapping(
                    destination->var->shape, dst_strides, destination->var->num, dense_unused)
                && prefix_value.ptr && !record.second.empty()
                && record.second.back().kind == VarViewStep::Strided) {
            int64 span_elems = static_cast<int64>(
                destination->var->storage_span_bytes() / destination->var->dsize());
            const auto& last_step = record.second.back();
            int64 off_elems = last_step.storage_offset;
            unique_ptr<VarHolder> backing(new VarHolder(
                make_strided_view(destination->var, NanoVector({span_elems}), NanoVector({1}), 0, -1)));
            backing->sync(false, false);
            auto flat_prefix = flat_typed_view(prefix_value.ptr, last_step.dtype);
            prepared.reset(new VarHolder(
                make_strided_view(flat_prefix.ptr, NanoVector({span_elems}), NanoVector({1}), off_elems, -1)));
            prepared->sync(false, false);
            destination = backing.get();
            unique_destinations.push_back(move(backing));
            validate_storage_copy(destination->var, prepared->var);
            destinations.push_back(destination);
            values.push_back(move(prepared));
            continue;
        }
        // A read-only expanded sibling repeats the same backing elements;
        // refreshing that backing storage is valid even though writing an
        // arbitrary expanded destination above is refused. Select each
        // repeated axis once, through the existing physical getitem owner.
        VarSlices unique(destination->var->shape.size());
        bool repeated = false;
        for (int d=0; d<unique.n; ++d) {
            if (destination->var->shape[d] > 1 && !destination->var->storage_stride(d)) {
                unique.slices[d].set_int(0);
                repeated = true;
            } else {
                unique.slices[d].slice = Slice{0, 0, 1, 3};
            }
        }
        if (repeated) {
            unique_ptr<VarHolder> backing(new VarHolder(
                make_getitem(destination->var, VarSlices(unique))));
            backing->sync(false, false);
            USER_CHECK(shares_physical_storage(backing->var, destination->var))
                << "_copy_view_into needs a physical expanded backing view";
            prepared.reset(new VarHolder(make_getitem(prepared->var, move(unique))));
            prepared->sync(false, false);
            destination = backing.get();
            unique_destinations.push_back(move(backing));
        }
        // Validate all destinations before changing the first original byte.
        destination->sync(false, false);
        validate_storage_copy(destination->var, prepared->var);
        destinations.push_back(destination);
        values.push_back(move(prepared));
    }
    // One public copy may refresh several real buffers of the same logical
    // view owner. Hold each version owner and advance it once per transaction;
    // physical mutation/readers/copies still run for every allocation.
    // The user-facing autograd check already ran on `this` at entry; internal
    // root and sibling buffer refreshes must not throw mid-commit.
    std::unordered_set<std::shared_ptr<uint64>> local_logical_versions;
    std::unordered_set<StorageMutationVersion*> local_storage_versions;
    auto* logical_versions = logical_versions_out ? logical_versions_out : &local_logical_versions;
    auto* storage_versions = storage_versions_out ? storage_versions_out : &local_storage_versions;
    base->copy_into_impl(updated.get(), true, logical_versions, false, true, storage_versions);
    for (size_t i=0; i<destinations.size(); ++i) {
        destinations[i]->copy_into_impl(
            values[i].get(), true, logical_versions, false, /*refresh_conj=*/false, storage_versions);
        if (destinations[i]->has_conj_in_view())
            destinations[i]->record_conj_sync_version();
    }
    return true;
}

VarHolder::~VarHolder() {
    Py_CLEAR(python_owner_weakref);
    drop_view();
    orphan_views();
    if (PREDICT_BRANCH_NOT_TAKEN(!var)) return;
    if (PREDICT_BRANCH_NOT_TAKEN(state_capture != nullptr))
        state_capture->erase(this);
    drop_capture_record(this);
    unlink_from_hold_vars(this);
    release_holder();
    // Dropping the last holder runs the liveness propagation, which frees
    // nodes, which reaches the allocator: every one of those steps reports by
    // throwing. A destructor is implicitly noexcept, so an escaping error is
    // std::terminate *at this frame* -- the generated tp_dealloc wraps the
    // call in a try, but that catch is downstream of the terminate and never
    // runs. Report and carry on, which is the teardown rule for the rest of
    // the tree (CHECK_ACL_PEEK, peekCudaErrorsAlways).
    try {
        var->release_both_liveness();
    } catch (const std::exception& e) {
        LOGe << "error while releasing a Var, ignored during teardown:"
            << e.what();
    }
}

// assign attributes of b to a
static inline void assign_var(Var* a, Var* b, bool preserve_grad_policy = true) {
    a->autograd_alias = b->autograd_alias;
    if (!preserve_grad_policy && a->autograd_alias) {
        // A real RHS edge can activate a formerly frozen destination. Keep
        // the shared write version, but publish the replacement's actual
        // policy before rebuilding its sibling views.
        a->autograd_alias->own_requires_grad = !a->is_stop_grad()
            && !a->flag(VarFlags::_requires_grad_disabled);
        a->autograd_alias->inherit_requires_grad = false;
    }
    // Transfer gradient hooks only for identity-preserving leaf updates.
    // Non-leaf hooks stay on their original backward edge (never copied onto
    // mutated or refreshed non-leaf Vars, matching PyTorch autograd semantics).
    if (b->grad_hook && jittor::is_backward_leaf(b))
        a->grad_hook = b->grad_hook;
    if (b->flag(VarFlags::_placement_published))
        a->set_flag(VarFlags::_placement_published);
    a->name = move(b->name);
    if (preserve_grad_policy && b->is_stop_grad())
        a->set_stop_grad();
    if (b->flag(VarFlags::_stop_fuse))
        a->set_flag(VarFlags::_stop_fuse);
    if (preserve_grad_policy && b->flag(VarFlags::_explicit_requires_grad))
        a->set_flag(VarFlags::_explicit_requires_grad);
    if (preserve_grad_policy)
        a->set_flag(VarFlags::_requires_grad_disabled,
            b->flag(VarFlags::_requires_grad_disabled));
    if (preserve_grad_policy)
        a->set_flag(VarFlags::_unrecorded_view,
            b->flag(VarFlags::_unrecorded_view));
}

void VarHolder::operator=(VarPtr&& v) {
    rebind_view_result(move(v), true);
}

void VarHolder::rebind_view_result(VarPtr&& v, bool preserve_grad_policy,
        bool preserve_copy_storage, VarHolder* direct_mutated_owner) {
    nograd_root_origin.reset();
    hook_origin.reset();
    deferred_hook_origin.reset();
    if (preserve_copy_storage) jittor::preserve_copy_storage(v, this);
    if (views && replaces_copy_destination(var, v.ptr))
        orphan_views();
    if (preserve_grad_policy && autograd_policy.preserve_requires_grad_on_assignment) {
        if (var->is_stop_grad() != v->is_stop_grad())
            v.set_stop_grad(var->is_stop_grad());
        if (var->flag(VarFlags::_explicit_requires_grad))
            v.ptr->set_flag(VarFlags::_explicit_requires_grad);
    }
    note_rebind(this);
    drop_capture_record(this);
    assign_var(v.ptr, var, preserve_grad_policy);
    const bool owned = var_holder_prev != nullptr;
    release_holder();
    var->release_both_liveness();
    var = v.ptr;
    if (owned) own_holder();
    track_pending();
    v.ptr = nullptr;
    refresh_transpose_views(preserve_grad_policy, nullptr, preserve_copy_storage, direct_mutated_owner);
}

DECLARE_RUNTIME_FLAG(bool, no_grad);
void VarHolder::set_requires_grad(bool flag) {
    if (PREDICT_BRANCH_NOT_TAKEN(
            flag && var->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled())) {
        USER_CHECK(false)
            << "Setting requires_grad=True on inference tensor outside InferenceMode is not allowed.";
    }
    if (autograd_policy.stop_outputs_when_inputs_stopped
            && !flag && get_requires_grad()) {
        var->check_alias_history();
        USER_CHECK(jittor::is_backward_leaf(var))
            << "you can only change requires_grad flags of leaf variables.";
    }
    set_requires_grad_impl(flag);
}

void VarHolder::set_requires_grad_impl(bool flag) {
    auto state = var->autograd_alias;
    if (state) {
        state->own_requires_grad = flag;
    }
    // Explicit activation gives an unrecorded view its own gradient edge.
    // This must precede the equal-value fast path: requires_grad_(True) is
    // meaningful even when the inherited public flag is already true.
    if (flag) var->set_flag(VarFlags::_unrecorded_view, 0);
    // Turning off an inherited flag does not disable the source and does not
    // give this otherwise unrecorded view an accumulator.
    if (state && state->inherit_requires_grad) {
        var->set_flag(VarFlags::_unrecorded_view, !flag);
        var->refresh_alias_requires_grad();
        return;
    }
    if (flag == get_requires_grad()) return;
    if (flag) {
        if (var->is_stop_grad()) {
            start_grad();
        } else {
            // Keep the same Var node so graphs built before a temporary freeze
            // become differentiable again when the flag is restored.
            var->set_flag(VarFlags::_requires_grad_disabled, 0);
        }
    } else {
        // stop_grad() releases backward liveness and is intentionally permanent.
        // requires_grad_(False) is a reversible leaf policy: existing graph edges
        // stay alive, while newly initialized Ops snapshot disabled input edges.
        var->set_flag(VarFlags::_requires_grad_disabled);
    }
}

std::shared_ptr<AutogradAliasState> VarHolder::ensure_autograd_alias() {
    if (!var->autograd_alias) {
        var->autograd_alias = std::make_shared<AutogradAliasState>();
        var->autograd_alias->own_requires_grad = get_requires_grad();
    }
    return var->autograd_alias;
}

void VarHolder::mark_custom_backward_view(VarHolder* base) {
    // The tape already shares storage with the base. Track the shared write
    // version without rebasing the custom gradient edge as an ordinary view.
    auto source = base->ensure_autograd_alias();
    auto state = ensure_autograd_alias();
    state->version = source->version;
    state->creation_version = source->custom_backward_view
        ? source->creation_version : *source->version;
    state->custom_backward_view = true;
}

void VarHolder::mark_multi_output_view() {
    if (runtime_flag_no_grad() || !get_requires_grad())
        return;
    auto state = ensure_autograd_alias();
    if (!state->multi_output_view) {
        state->multi_output_view = true;
        state->creation_version = *state->version;
    }
}

VarHolder* VarHolder::check_inplace_autograd() {
    if (PREDICT_BRANCH_NOT_TAKEN(
            var->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled())) {
        USER_CHECK(false)
            << "Inplace update to inference tensor outside InferenceMode is not allowed. "
               "You can make a clone to get a normal tensor before doing inplace update.";
    }
    if (runtime_flag_no_grad() || !autograd_policy.stop_outputs_when_inputs_stopped) return this;
    if (get_requires_grad() && var->autograd_alias
            && var->autograd_alias->created_without_grad
            && var->autograd_alias->source
            && var->autograd_alias->source->requires_grad()) {
        USER_CHECK(false) << "A view was created in no_grad mode and is being "
            "modified inplace with grad mode enabled.";
    }
    if (get_requires_grad()) {
        USER_CHECK(!var->autograd_alias || !var->autograd_alias->custom_backward_view)
            << "A custom backward view is being modified inplace.";
        USER_CHECK(!var->autograd_alias || !var->autograd_alias->multi_output_view)
            << "Output of a function that returns multiple views is being modified inplace. "
               "Such functions do not allow the output views to be modified inplace. "
               "You should replace the inplace operation by an out-of-place one.";
        USER_CHECK(!jittor::is_backward_leaf(var))
            << "a leaf Variable that requires grad is being used in an in-place operation.";
        USER_CHECK(!view_base_is_trainable_leaf())
            << "a view of a leaf Variable that requires grad is being used in an in-place operation.";
    }
    return this;
}

void VarHolder::record_inplace_write() {
    record_inplace_write_impl(nullptr);
}

void VarHolder::record_inplace_write_impl(
        std::unordered_set<std::shared_ptr<uint64>>* logical_versions,
        std::unordered_set<StorageMutationVersion*>* storage_versions) {
    if (PREDICT_BRANCH_NOT_TAKEN(
            var->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled())) {
        USER_CHECK(false)
            << "Inplace update to inference tensor outside InferenceMode is not allowed. "
               "You can make a clone to get a normal tensor before doing inplace update.";
    }
    auto tok = var->storage_version_token();
    if (!storage_versions || storage_versions->insert(tok.get()).second)
        var->note_storage_mutation();
    if (!var->autograd_alias) {
        // Explicit Tensor policy counts the first real write even if nobody
        // has queried the version or created an alias yet. Native policy keeps
        // its existing no-state fast path; detach/data counters stay unchanged.
        if (!autograd_policy.stop_outputs_when_inputs_stopped) return;
        ensure_autograd_alias();
    }
    auto version = var->autograd_alias->version;
    if (!logical_versions || logical_versions->insert(version).second)
        ++*version;
}

static VarHolder* resolve_view_grad_root(VarHolder* vh, size_t& step_start) {
    step_start = 0;
    if (!vh || !vh->view || !vh->view->base || vh->view->detached_base)
        return nullptr;
    if (vh->view->has_detached_grad_base) {
        PyObject* bo = live_weakref_target(vh->view->base_owner_weakref);
        if (bo && PyObject_TypeCheck(bo, &PyjtVarHolder.ht_type)) {
            auto* boh = GET_RAW_PTR(VarHolder, bo);
            if (boh && boh->var && vh->view->grad_step_offset < vh->view->steps.size()
                    && autograd_alias_reaches(vh, boh)) {
                step_start = vh->view->grad_step_offset;
                return boh;
            }
        }
        return nullptr;
    }
    if (!autograd_alias_reaches(vh, vh->view->base))
        return nullptr;
    return vh->view->base;
}

static bool view_chain_has_grad_hook(const VarHolder* vh, Var* stop_var) {
    if (!vh || !vh->var) return false;
    if (vh->has_grad_hook()) return true;
    if (!vh->view || !stop_var || vh->var == stop_var) return false;
    const uint64* vh_version = vh->var->autograd_alias
        ? vh->var->autograd_alias->version.get() : nullptr;
    Var* cur = vh->var;
    // Walk single-differentiable-input view/metadata edges from `vh->var` back
    // to `stop_var` (exclusive) without ever crossing outside `vh`'s alias family.
    while (cur && cur != stop_var) {
        if (cur->grad_hook) return true;
        if (vh_version && cur->autograd_alias && cur->autograd_alias->version.get() != vh_version)
            break;
        Op* op = backward_grad_fn(cur);
        if (!op) break;
        Var* next_var = nullptr;
        for (Var* in : op->inputs()) {
            if (!in || in->is_stop_grad()) continue;
            if (next_var) { next_var = nullptr; break; }
            next_var = in;
        }
        if (!next_var || next_var == cur) break;
        cur = next_var;
    }
    return false;
}

// Physical view writeback can run eagerly, but consuming autograd history is
// observable: Torch rebases a view using the source policy at its first real
// history query or grad-mode use, not at requires_grad_ or storage inspection.
void VarHolder::observe_alias_history() {
    if (PREDICT_BRANCH_NOT_TAKEN(deferred_hook_origin != nullptr))
        deferred_hook_origin.reset();
    var->refresh_alias_requires_grad();
    var->check_alias_history();
    auto state = var->autograd_alias;
    if (!state || state->created_without_grad || !state->source
            || state->creation_version == *state->version) return;
    // A view that has never recorded a producer still has nothing to query
    // while its source is frozen. Preserve the pending epoch: activating the
    // source later can then rebase this actual write, unlike an untouched view.
    if (!state->recorded_view_history && !state->source->requires_grad()) return;
    size_t grad_step_unused = 0;
    VarHolder* grad_root = resolve_view_grad_root(this, grad_step_unused);
    Var* stop_var = grad_root ? grad_root->var
        : ((view && view->base) ? view->base->var : nullptr);
    const bool root_rg = grad_root ? grad_root->get_requires_grad()
        : ((view && view->base) ? view->base->get_requires_grad() : false);
    if (view && view->base && view->physical_storage
            && state->recorded_view_history
            && state->source_edge_enabled == root_rg
            && shares_physical_storage(var, view->base->var)
            && !view_chain_has_grad_hook(this, stop_var)) {
        // An imperative store changed bytes and the shared version, not this
        // physical view's allocation or recorded source policy. Keep its real
        // producer and materialized buffer when no observable view hook sits
        // on the view chain. Rebuilding it here would discard the original AD
        // owner merely because somebody inspected is_leaf.
        state->creation_version = *state->version;
        return;
    }
    if (view && view->base
            && (state->recorded_view_history || state->source->requires_grad()))
        view->base->refresh_transpose_views(true, view, false, this);
    state->creation_version = *state->version;
}

Var* VarHolder::grad_input() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    if (!runtime_flag_no_grad()) observe_alias_history();
    return var;
}

// Pin ready storage independently of the holder, including for self-assignment.
// A pending source still needs its ordinary detached producer.
static VarPtr materialized_storage_alias(Var* var) {
    const size_t span = static_cast<size_t>(var->storage_span_bytes());
    if (var->mem_ptr && var->is_finished() && var->allocator
            && var->num > 0 && span > 0
            && !var->flag(VarFlags::_kept)
            && !var->flag(VarFlags::_execution_failed)
            && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0) {
        VarPtr vp(var->shape, var->dtype());
        if (var->flag(VarFlags::_is_scalar)) vp->set_flag(VarFlags::_is_scalar, 1);
        vp->storage_strides = var->storage_strides;
        if (materialize_shared_storage_alias(
                vp.ptr, var, 0,
                /*share_version=*/false, /*inherit_placement=*/true)) {
            if (var->name.ptr) vp->name = var->name;
            vp->set_flag(VarFlags::_stop_fuse, 1);
            vp->set_stop_grad();
            vp->finish_pending_liveness();
            return vp;
        }
    }
    return {};
}

VarHolder* VarHolder::storage_data_alias() {
    auto storage = materialized_storage_alias(var);
    VarHolder* alias;
    if (storage) {
        alias = new VarHolder(std::move(storage));
    } else {
        alias = new VarHolder(jittor::detach(var));
        alias->stop_grad();
        if (auto* cop = dynamic_cast<CloneOp*>(alias->var->input()))
            cop->preserve_storage_version = true;
    }
    // Tensor.data shares bytes but has an independent version counter and
    // trainability. Detach above shares the counter for its distinct contract.
    // Neither counter tracks writes through the other, including _copy_into.
    // Both sides and their ordinary views must bypass scalar read caches.
    var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
    alias->var->autograd_alias = std::make_shared<AutogradAliasState>();
    auto token = StorageVersionPtr::make(alias->var->id);
    token->externally_visible.store(true, std::memory_order_relaxed);
    alias->var->set_storage_version(move(token));
    return alias;
}

VarHolder* VarHolder::strided_view(
        NanoVector shape, NanoVector strides, int64 storage_offset) {
    auto* out = new VarHolder(make_strided_view(
        grad_input(), NanoVector(shape), NanoVector(strides), storage_offset, -1));
    out->attach_view(this, VarViewStep(move(shape), move(strides), storage_offset, var->dtype()));
    return out;
}

VarHolder* VarHolder::strided_view_from(
        VarHolder* grad_src, NanoVector shape, NanoVector strides, int64 storage_offset,
        NanoVector self_strides, int64 self_offset) {
    USER_CHECK(grad_src) << "strided_view_from requires a source tensor";
    bool grad_enabled = !runtime_flag_no_grad() && grad_src->get_requires_grad();
    VarPtr out_var;
    if (grad_enabled) {
        out_var = make_strided_view_grad(
            grad_input(), grad_src->grad_input(),
            NanoVector(shape), NanoVector(strides), storage_offset,
            move(self_strides), self_offset, -1);
    } else {
        // Non-differentiable grad_src (e.g. dtype view `x.view(torch.float32)`
        // or no_grad): share storage and version with `this`, never reconnect
        // gradient tracking to `this`.
        ScopedNoGrad guard(true);
        out_var = make_strided_view(
            var, NanoVector(shape), NanoVector(strides), storage_offset, -1);
    }
    auto* out = new VarHolder(move(out_var));
    out->attach_view(
        this,
        VarViewStep(move(shape), move(strides), storage_offset, grad_src->var->dtype()),
        grad_src);
    return out;
}

void VarHolder::resolve_dynamic_shape() {
    if (PREDICT_BRANCH_NOT_TAKEN(!var->is_meta && var_has_dynamic_shape(var))) {
        sync(false, false);
        CHECK(!var_has_dynamic_shape(var)) << var << "has an unresolved dynamic shape";
    }
}

void VarHolder::resolve_dynamic_layout() {
    if (PREDICT_BRANCH_NOT_TAKEN(!var->is_meta
            && (var->has_dynamic_shape() || var->has_unresolved_storage_layout()))) {
        sync(false, false);
        CHECK(!var->has_dynamic_shape() && !var->has_unresolved_storage_layout())
            << var << "has an unresolved dynamic shape or storage layout";
    }
}

int64 VarHolder::physical_storage_nbytes() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()) && view->base)
        return view->base->physical_storage_nbytes();
    if (PREDICT_BRANCH_NOT_TAKEN(var->has_dynamic_shape() || var->has_unresolved_storage_layout()))
        resolve_dynamic_layout();
    size_t elem_bytes = var->dsize();
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    int64 cap_bytes = var->storage_capacity_bytes;
    if (view && !view->physical_storage && view->physical_root_bytes >= 0) {
        // Only fall back to materialized-view provenance when this Var has no
        // verified allocation capacity yet (so swapping onto a smaller tensor
        // does not report the stale provenance size).
        if (cap_bytes < 0)
            cap_bytes = view->physical_root_bytes;
    }
    if (view && view->physical_storage && view->base
            && shares_physical_storage_unlocked(var, view->base->var)) {
        Var* base_var = view->base->var;
        cap_bytes = std::max(cap_bytes, base_var->storage_capacity_bytes);
        int64 base_span = base_var->storage_span_bytes();
        if (base_span > 0) {
            int64 base_reach = static_cast<int64>(
                base_var->storage_offset_bytes + static_cast<size_t>(base_span));
            cap_bytes = std::max(cap_bytes, base_reach);
        }
        if (view->physical_root_bytes >= 0)
            cap_bytes = std::max(cap_bytes, view->physical_root_bytes);
    }
    for (Var* peer = var->share_next; peer && peer != var; peer = peer->share_next) {
        cap_bytes = std::max(cap_bytes, peer->storage_capacity_bytes);
        int64 peer_span = peer->storage_span_bytes();
        if (peer_span > 0) {
            int64 peer_reach = static_cast<int64>(
                peer->storage_offset_bytes + static_cast<size_t>(peer_span));
            cap_bytes = std::max(cap_bytes, peer_reach);
        }
    }
    int64 self_span = var->storage_span_bytes();
    if (self_span > 0) {
        int64 reach_bytes = static_cast<int64>(
            var->storage_offset_bytes + static_cast<size_t>(self_span));
        if (reach_bytes > cap_bytes) cap_bytes = reach_bytes;
    }
    return cap_bytes >= 0
        ? cap_bytes
        : (var->is_contiguous() ? var->num * static_cast<int64>(elem_bytes) : 0);
}

int64 VarHolder::physical_storage_numel() {
    size_t elem_bytes = var->dsize();
    if (elem_bytes == 0) return var->num;
    return physical_storage_nbytes() / static_cast<int64>(elem_bytes);
}

VarHolder* VarHolder::strided_view_in_allocation(
        NanoVector shape, NanoVector strides, int64 storage_offset,
        NanoVector self_strides, int64 self_offset, int64 allocation_numel) {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    bool grad_enabled = !runtime_flag_no_grad() && get_requires_grad();
    VarPtr out_var;
    if (grad_enabled) {
        Var* src = grad_input();
        out_var = make_strided_view_grad(
            src, src, NanoVector(shape), NanoVector(strides), storage_offset,
            move(self_strides), self_offset, allocation_numel);
    } else {
        ScopedNoGrad guard(true);
        out_var = make_strided_view(
            var, NanoVector(shape), NanoVector(strides), storage_offset, allocation_numel);
    }
    auto* out = new VarHolder(move(out_var));
    int64 alloc_bytes = -1;
    {
        size_t elem_bytes = var->dsize();
        if (allocation_numel >= 0 && elem_bytes > 0
                && allocation_numel <= std::numeric_limits<int64>::max() / static_cast<int64>(elem_bytes)) {
            alloc_bytes = allocation_numel * static_cast<int64>(elem_bytes);
        }
    }
    // Never enlarge a materialized tensor's verified physical allocation capacity.
    // Only metadata-only (meta) or unmaterialized lazy views record the nominal
    // allocation hint until physical storage binding verifies exact capacity.
    if (!out->var->mem_ptr && !out->var->storage) {
        if (alloc_bytes > out->var->storage_capacity_bytes)
            out->var->storage_capacity_bytes = alloc_bytes;
    } else if (out->var->storage_capacity_bytes >= 0) {
        alloc_bytes = std::min(alloc_bytes >= 0 ? alloc_bytes : out->var->storage_capacity_bytes,
                               out->var->storage_capacity_bytes);
    }
    auto link_detached_alias = [&](VarHolder* version_owner) {
        if (!autograd_policy.stop_outputs_when_inputs_stopped) return;
        auto source = ensure_autograd_alias();
        auto state = std::make_shared<AutogradAliasState>();
        state->source = source;
        state->version = version_owner->ensure_autograd_alias()->version;
        state->custom_backward_view = source->custom_backward_view;
        state->multi_output_view = source->multi_output_view;
        state->creation_version = (source->custom_backward_view || source->multi_output_view)
            ? source->creation_version : *state->version;
        state->created_without_grad = runtime_flag_no_grad();
        state->recorded_view_history = !runtime_flag_no_grad() && backward_grad_fn(out->var);
        state->source_edge_enabled = get_requires_grad();
        state->inherit_requires_grad = runtime_flag_no_grad() || !get_requires_grad();
        state->own_requires_grad = !state->inherit_requires_grad && out->get_requires_grad();
        out->var->autograd_alias = move(state);
        if (out->var->autograd_alias->inherit_requires_grad) {
            if (out->var->is_stop_grad()
                    && (out->var->dtype().is_float() || out->var->dtype().is_complex())) {
                auto st = out->var->autograd_alias;
                bool own_rg = st->own_requires_grad;
                out->start_grad();
                st->own_requires_grad = own_rg;
                out->var->autograd_alias = move(st);
            }
            out->var->set_flag(VarFlags::_unrecorded_view);
            out->var->refresh_alias_requires_grad();
        }
    };
    int64 hi = storage_offset;
    bool empty = false;
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 0) empty = true;
        if (shape[d] > 1) hi += (shape[d] - 1) * strides[d];
    }
    if (view && view->base) {
        VarHolder* root = view->base;
        bool fits_root = true;
        if (view->physical_storage && !empty) {
            int64 root_bytes = root->var->num * static_cast<int64>(root->var->dsize());
            int64 root_elems = var->dsize() > 0 ? root_bytes / static_cast<int64>(var->dsize()) : 0;
            fits_root = hi < root_elems;
        }
        link_detached_alias(root);
        if (fits_root) {
            // Attach onto the logical writeback root using only the prefix steps
            // up to the materialized allocation, followed by the new Strided step.
            vector<VarViewStep> steps;
            size_t prefix_len = std::min(view->physical_step_offset, view->steps.size());
            steps.reserve(prefix_len + 1);
            for (size_t i = 0; i < prefix_len; ++i)
                steps.push_back(view->steps[i]);
            steps.emplace_back(move(shape), move(strides), storage_offset, var->dtype());
            bool out_physical = view->physical_storage && shares_physical_storage(out->var, root->var);
            PyOwnedPtr base_wr(make_py_weakref(root->python_owner));
            out->view = new VarView{root, out, move(steps), nullptr, root->views, out_physical,
                                    prefix_len, alloc_bytes, nullptr,
                                    nullptr, nullptr};
            out->view->base_weakref = base_wr.release();
            out->view->recompute_conj_flags();
            if (root->views) root->views->prev = out->view;
            root->views = out->view;
            if (view->detached_base && python_owner) {
                Py_INCREF(python_owner);
                out->view->base_owner = python_owner;
                out->view->base_owner_weakref = make_py_weakref(python_owner);
                out->view->has_detached_grad_base = true;
                out->view->grad_step_offset = view->steps.size();
            } else if (view->has_detached_grad_base && view->base_owner) {
                PyObject* live = live_weakref_target(view->base_owner_weakref);
                if (live && live == view->base_owner) {
                    Py_INCREF(live);
                    out->view->base_owner = live;
                    out->view->base_owner_weakref = make_py_weakref(live);
                    out->view->has_detached_grad_base = true;
                    out->view->grad_step_offset = view->grad_step_offset;
                } else {
                    out->retain_python_view_base();
                }
            } else {
                out->retain_python_view_base();
            }
            if (out->has_conj_in_view()) {
                auto root_tok = root->var->storage_version_token();
                if (out->var->peek_storage_version() != root_tok)
                    out->var->set_storage_version(root_tok);
                out->record_conj_sync_version();
            }
        }
    } else {
        const size_t var_off = var->current_storage_offset_bytes();
        if (var_off == 0 && (empty || hi < var->num)) {
            out->attach_view(
                this, VarViewStep(move(shape), move(strides), storage_offset, var->dtype()));
        } else if (var_off > 0
                && (empty || (storage_offset >= self_offset && hi < self_offset + var->num))) {
            int64 rel = empty ? 0 : (storage_offset - self_offset);
            out->attach_view(
                this, VarViewStep(move(shape), move(strides), rel, var->dtype()));
        } else {
            link_detached_alias(this);
        }
    }
    return out;
}

bool VarHolder::has_leaf_accumulator() {
    if (!get_requires_grad() || var->flag(VarFlags::_unrecorded_view)) return false;
    auto state = var->autograd_alias;
    if (state && (state->stale_unrecorded_view()
            || (state->recorded_view_history
                && state->creation_version != *state->version))) return false;
    return jittor::is_backward_leaf(var);
}

bool VarHolder::producer_is_view() {
    if (var->is_finished()) return true;
    Op* op = var->input();
    return op && op->is_storage_view();
}

string VarHolder::producer_unary() {
    if (var->is_finished()) return "";
    Op* op = var->input();
    if (!op || !op->is_op(op_ids::unary()) || op->inputs().size() != 1) return "";
    if (op->inputs().front()->shape != var->shape) return "";
    if (op->ns == ns_cast) return var->dtype().to_cstring();
    return op->ns.to_cstring();
}

string VarHolder::producer_name() {
    if (var->is_finished()) return "";
    Op* op = var->input();
    return op ? string(op->name()) : "";
}

string VarHolder::producer_op() {
    if (var->is_finished()) return "";
    Op* op = var->input();
    return op ? op->name_ex() : "";
}

bool VarHolder::producer_is_plain_bmm() {
    if (var->is_finished()) return false;
    Op* op = var->input();
    return op && op->is_plain_batched_matmul();
}

bool VarHolder::is_pending_contiguous() {
    if (var->is_finished()) return false;
    Op* op = var->input();
    return op && op->is_op(op_ids::contiguous()) && op->inputs().size() == 1;
}

void mark_python_number(VarHolder* holder) {
    holder->var->set_flag(VarFlags::_python_number);
    holder->var->set_stop_grad();
}

VarHolder* VarHolder::start_grad() {
    nograd_root_origin.reset();
    hook_origin.reset();
    deferred_hook_origin.reset();
    if (!var->dtype().is_float() && !var->dtype().is_complex()) {
        std::stringstream message;
        message << "requires_grad has no effect on this " << var->dtype() << var->shape
            << " Var: only floating-point and complex values have gradients.";
        user_warning(message.str());
    }
    bool no_grad_bk = runtime_flag_no_grad();
    AutogradPolicyOverride policy_guard({});
    runtime_flag_no_grad() = 0;
    auto alias_state = var->autograd_alias;
    auto dvar = jittor::detach(var);
    dvar->grad_hook = var->grad_hook;
    const bool owned = var_holder_prev != nullptr;
    release_holder();
    std::swap(dvar.ptr, var);
    if (owned) own_holder();
    track_pending();
    var->autograd_alias = move(alias_state);
    if (var->autograd_alias) {
        var->autograd_alias->own_requires_grad = true;
    }
    runtime_flag_no_grad() = no_grad_bk;
    var->set_flag(VarFlags::_explicit_requires_grad);
    var->set_flag(VarFlags::_requires_grad_disabled, 0);
    return this;
}

bool VarHolder::is_backward_leaf() {
    observe_alias_history();
    return jittor::is_backward_leaf(var);
}

void VarHolder::set_grad_hook(GradCallback&& callback) {
    Var* target = (deferred_hook_origin && deferred_hook_origin->var) ? deferred_hook_origin->var
        : ((hook_origin && hook_origin->var) ? hook_origin->var
            : ((nograd_root_origin && nograd_root_origin->var) ? nograd_root_origin->var : var));
    target->grad_hook = std::make_shared<GradCallback>(move(callback));
}

void VarHolder::clear_grad_hook() {
    if (deferred_hook_origin && deferred_hook_origin->var)
        deferred_hook_origin->var->grad_hook.reset();
    if (hook_origin && hook_origin->var)
        hook_origin->var->grad_hook.reset();
    if (nograd_root_origin && nograd_root_origin->var)
        nograd_root_origin->var->grad_hook.reset();
    var->grad_hook.reset();
}

bool VarHolder::has_grad_hook() const {
    Var* target = (deferred_hook_origin && deferred_hook_origin->var) ? deferred_hook_origin->var
        : ((hook_origin && hook_origin->var) ? hook_origin->var
            : ((nograd_root_origin && nograd_root_origin->var) ? nograd_root_origin->var : var));
    return target && static_cast<bool>(target->grad_hook);
}

PyObject* VarHolder::inplace_view_receiver() {
    if (!view || !view->base || view->detached_base
            || runtime_flag_no_grad() || !get_requires_grad())
        Py_RETURN_NONE;
    if (var->flag(VarFlags::_unrecorded_view)
            || (var->autograd_alias && var->autograd_alias->created_without_grad))
        Py_RETURN_NONE;
    observe_alias_history();
    if (!view || !view->base || view->detached_base || !get_requires_grad())
        Py_RETURN_NONE;
    size_t step_start = 0;
    VarHolder* grad_root = resolve_view_grad_root(this, step_start);
    if (!grad_root || !grad_root->var)
        Py_RETURN_NONE;
    if (jittor::is_backward_leaf(grad_root->var) && grad_root->get_requires_grad())
        Py_RETURN_NONE;
    if (!view_chain_has_grad_hook(this, grad_root->var))
        Py_RETURN_NONE;
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    VarPtr cur(grad_root->grad_input());
    for (size_t idx = step_start; idx < view->steps.size(); ++idx)
        cur = apply_view_step(cur.ptr, view->steps[idx], view->physical_storage);
    if (var->flag(VarFlags::_is_scalar))
        cur->set_flag(VarFlags::_is_scalar, 1);
    if (view->has_conj && view->base && view->base->var) {
        auto root_tok = view->base->var->storage_version_token();
        if (cur->peek_storage_version() != root_tok)
            cur->set_storage_version(root_tok);
    }
    return to_py_object<VarHolder*>(new VarHolder(move(cur)));
}

PyObject* VarHolder::collectable_grad_hook_slow() {
    Var* target = var;
    VarHolder* owner_holder = this;
    bool using_deferred = false;
    if (deferred_hook_origin && deferred_hook_origin->var
            && deferred_hook_origin->var->grad_hook) {
        target = deferred_hook_origin->var;
        owner_holder = deferred_hook_origin.get();
        using_deferred = true;
    } else if (hook_origin && hook_origin->var && hook_origin->var->grad_hook) {
        target = hook_origin->var;
        owner_holder = hook_origin.get();
    } else if (nograd_root_origin && nograd_root_origin->var
            && nograd_root_origin->var->grad_hook) {
        target = nograd_root_origin->var;
        owner_holder = nograd_root_origin.get();
    }
    const bool using_origin = !using_deferred && (target != var);
    if (!target || target->grad_hook.use_count() != 1)
        return nullptr;
    auto sole_holder_check = [](Var* v, VarHolder* h) -> bool {
        if (!v || !h) return false;
        return h->var_holder_prev ? (h->var_holder_next == h) : (v->holder == nullptr);
    };
    // Every registered holder in `runtime_holder_state().holders()` belongs to
    // `var`'s exact-Var intrusive ring (`var_holder_prev`/`var_holder_next`).
    // Checking whether any other registered holder shares `var` is O(1).
    if (!sole_holder_check(target, owner_holder))
        return nullptr;
    if (using_deferred) {
        if (!target->_outputs.empty()) {
            // When an indexed assignment reads its own receiver (e.g. `y[0] = y[0] * 3`),
            // `deferred_hook_origin` (`target`) feeds into `this->var` via the internal
            // writeback subgraph (optionally passing through `view->base_owner` when `this`
            // is the sole Python owner of that base). Expose the hook to cyclic GC iff
            // `this` is the sole holder of `var`, `var` has no consumers, and every
            // differentiable consumer path from `target` stays inside unheld intermediates
            // (or this holder's solely owned base/origins) and terminates at `var`.
            if (!var || !var->_outputs.empty()) return nullptr;
            if (!sole_holder_check(var, this)) return nullptr;

            VarHolder* sole_owned_base = nullptr;
            if (view && view->base_owner && Py_REFCNT(view->base_owner) == 1
                    && PyObject_TypeCheck(view->base_owner, &PyjtVarHolder.ht_type)) {
                auto* bo = GET_RAW_PTR(VarHolder, view->base_owner);
                if (bo && bo != this && bo->var && sole_holder_check(bo->var, bo)) {
                    bool other_views = (bo == view->base)
                        ? (view->prev != nullptr || view->next != nullptr || bo->views != view)
                        : (bo->views != nullptr);
                    if (!other_views)
                        sole_owned_base = bo;
                }
            }

            auto has_no_external_deferred_holder = [&](Var* v) -> bool {
                if (v == target) return true;
                if (sole_owned_base && v == sole_owned_base->var) return true;
                if (nograd_root_origin && v == nograd_root_origin->var)
                    return sole_holder_check(v, nograd_root_origin.get());
                if (hook_origin && v == hook_origin->var)
                    return sole_holder_check(v, hook_origin.get());
                return v->holder == nullptr;
            };

            auto inspect_deferred_node = [&](Var* cur, auto&& push_fn) -> bool {
                if (cur == var) return true;
                if (!has_no_external_deferred_holder(cur)) return false;
                bool saw_diff = false;
                for (Op* consumer : cur->outputs()) {
                    if (!consumer) continue;
                    if (auto* tapes = dynamic_cast<Tapes*>(consumer)) {
                        saw_diff = true;
                        if (tapes->_outputs.size() != 1) return false;
                        Var* marker = tapes->_outputs.front().node->var();
                        if (!marker || marker->holder != nullptr || marker->_outputs.size() != 1)
                            return false;
                        auto* tape_op = dynamic_cast<TapeOp*>(marker->_outputs.front().node);
                        if (!tape_op || tape_op->_outputs.size() != 1) return false;
                        Var* out_v = tape_op->_outputs.front().node->var();
                        if (!out_v) return false;
                        if (!push_fn(out_v)) return false;
                        continue;
                    }
                    if (consumer->is_stop_grad() || is_requires_grad_disabled_edge(cur, consumer))
                        continue;
                    for (Var* out : consumer->outputs()) {
                        if (out && !out->is_stop_grad() && !out->flag(VarFlags::_unrecorded_view)) {
                            saw_diff = true;
                            if (!push_fn(out)) return false;
                        }
                    }
                }
                return saw_diff || cur == target;
            };

            // Fast zero-allocation traversal on the stack for typical self-RHS
            // writeback subgraphs; only spill to heap inside a noexcept boundary.
            constexpr size_t kSmallCap = 64;
            Var* small_visited[kSmallCap];
            Var* small_stack[kSmallCap];
            size_t small_visited_n = 0;
            size_t small_stack_n = 0;
            bool overflowed = false;
            auto small_contains = [&](Var* v) -> bool {
                for (size_t i = 0; i < small_visited_n; ++i)
                    if (small_visited[i] == v) return true;
                return false;
            };
            small_visited[small_visited_n++] = target;
            small_stack[small_stack_n++] = target;
            while (small_stack_n > 0) {
                Var* cur = small_stack[--small_stack_n];
                bool ok = inspect_deferred_node(cur, [&](Var* out_v) -> bool {
                    if (small_contains(out_v)) return true;
                    if (small_visited_n >= kSmallCap || small_stack_n >= kSmallCap) {
                        overflowed = true;
                        return false;
                    }
                    small_visited[small_visited_n++] = out_v;
                    small_stack[small_stack_n++] = out_v;
                    return true;
                });
                if (!ok) {
                    if (!overflowed) return nullptr;
                    break;
                }
            }
            if (overflowed) {
                try {
                    unordered_set<Var*> visited;
                    vector<Var*> stack;
                    visited.insert(target);
                    stack.push_back(target);
                    while (!stack.empty()) {
                        Var* cur = stack.back();
                        stack.pop_back();
                        bool ok = inspect_deferred_node(cur, [&](Var* out_v) -> bool {
                            if (visited.insert(out_v).second)
                                stack.push_back(out_v);
                            return true;
                        });
                        if (!ok) return nullptr;
                    }
                } catch (...) {
                    return nullptr;
                }
            }
        }
    } else if (!using_origin) {
        if (!target->_outputs.empty()) return nullptr;
    } else {
        // When routing through `hook_origin` / `nograd_root_origin`, expose the
        // hook to Python cyclic GC iff `this` is the sole holder of `var`, `var`
        // has no external consumers, and every differentiable path from `target`
        // is an unbranched internal metadata/tape chain terminating at `var`.
        // Uses a zero-allocation Floyd tortoise-and-hare walk (no fixed depth cap).
        if (!var || !var->_outputs.empty()) return nullptr;
        if (!sole_holder_check(var, this)) return nullptr;

        auto has_no_external_holder = [&](Var* v) -> bool {
            if (v == target) return true;
            if (nograd_root_origin && v == nograd_root_origin->var)
                return sole_holder_check(v, nograd_root_origin.get());
            if (hook_origin && v == hook_origin->var)
                return sole_holder_check(v, hook_origin.get());
            return v->holder == nullptr;
        };

        auto advance_sole_internal = [&](Var* cur, bool* saw_any_diff = nullptr) -> Var* {
            if (saw_any_diff) *saw_any_diff = false;
            if (!cur || cur == var) return nullptr;
            if (!has_no_external_holder(cur)) return nullptr;
            Var* next_var = nullptr;
            for (Op* consumer : cur->outputs()) {
                if (!consumer) continue;
                if (auto* tapes = dynamic_cast<Tapes*>(consumer)) {
                    if (saw_any_diff) *saw_any_diff = true;
                    if (tapes->_outputs.size() != 1) return nullptr;
                    Var* marker = tapes->_outputs.front().node->var();
                    if (!marker || marker->holder != nullptr || marker->_outputs.size() != 1)
                        return nullptr;
                    auto* tape_op = dynamic_cast<TapeOp*>(marker->_outputs.front().node);
                    if (!tape_op || tape_op->_outputs.size() != 1) return nullptr;
                    Var* out_v = tape_op->_outputs.front().node->var();
                    if (!out_v || next_var) return nullptr;
                    next_var = out_v;
                    continue;
                }
                if (consumer->is_stop_grad() || is_requires_grad_disabled_edge(cur, consumer))
                    continue;
                Var* diff_out = nullptr;
                for (Var* out : consumer->outputs()) {
                    if (out && !out->is_stop_grad() && !out->flag(VarFlags::_unrecorded_view)) {
                        if (saw_any_diff) *saw_any_diff = true;
                        if (diff_out) return nullptr;
                        diff_out = out;
                    }
                }
                if (!diff_out) continue;
                if (next_var) return nullptr;
                next_var = diff_out;
            }
            return next_var;
        };

        bool target_has_diff = false;
        Var* slow = advance_sole_internal(target, &target_has_diff);
        if (target_has_diff) {
            Var* fast = (slow && slow != var) ? advance_sole_internal(slow) : slow;
            while (slow && fast && slow != var && fast != var) {
                if (slow == fast) return nullptr;
                slow = advance_sole_internal(slow);
                fast = advance_sole_internal(fast);
                if (fast && fast != var) fast = advance_sole_internal(fast);
            }
            if (slow != var && fast != var) return nullptr;
        }
    }
    return reinterpret_cast<PyObject*>(target->grad_hook->python_callable);
}

void VarHolder::clear_collectable_grad_hook() {
    if (collectable_grad_hook()) {
        if (deferred_hook_origin && deferred_hook_origin->var)
            deferred_hook_origin->var->grad_hook.reset();
        if (hook_origin && hook_origin->var)
            hook_origin->var->grad_hook.reset();
        if (nograd_root_origin && nograd_root_origin->var)
            nograd_root_origin->var->grad_hook.reset();
        var->grad_hook.reset();
    }
}

int64 VarHolder::grad_fn_node_id() {
    observe_alias_history();
    Op* op = backward_grad_fn(var);
    if (op) return op->id;
    // A freed producer has no node id left; keep is_leaf == (grad_fn is None)
    // with a stable per-var stand-in that cannot collide with a live id.
    return jittor::is_backward_leaf(var) ? -1 : -2 - (int64)var->id;
}

int64 VarHolder::grad_fn_op_id() {
    observe_alias_history();
    Op* op = backward_grad_fn(var);
    if (!op) return -1;
    // Op::type_id() resolves through get_op_info, which raises for a name that
    // was never registered. A query behind an attribute read must not raise, so
    // an unregistered op answers with the id OpInfo reserves for "unresolved".
    if (!op->registered_op_id && !has_op(op->name())) return 0;
    return op->type_id();
}

string VarHolder::grad_fn_name() {
    observe_alias_history();
    Op* op = backward_grad_fn(var);
    if (op) return op->name_ex();
    return jittor::is_backward_leaf(var) ? string() : string("released");
}

string VarHolder::to_string() {
    return var->to_string();
}

VarHolder* VarHolder::assign(VarHolder* v) {
    return assign_impl(v, true, false, false);
}

VarHolder* VarHolder::assign_indexed_view(VarHolder* v) {
    return assign_impl(v, true, false, true);
}

VarHolder* VarHolder::rebind_detached(VarHolder* v) {
    drop_view();
    orphan_views();
    return assign_impl(v, true, true);
}

// has_conj_in_view() and is_conj_view() are inlined in var_holder.h via cached VarView flags.

bool VarHolder::is_neg_view() const {
    if (!view || var->dtype().is_complex()) return false;
    bool conj_parity = false;
    bool after_complex_to_real = false;
    for (const auto& step : view->steps) {
        if (step.kind == VarViewStep::Conj) {
            if (!after_complex_to_real) conj_parity = !conj_parity;
        } else if (step.kind == VarViewStep::Reinterpret) {
            if (!step.dtype.is_complex() && conj_parity)
                after_complex_to_real = true;
            else if (step.dtype.is_complex())
                after_complex_to_real = false;
        } else if (after_complex_to_real && step.kind == VarViewStep::Slice) {
            if (step.slices.n > 0) {
                const auto& last = step.slices.slices[step.slices.n - 1];
                if (last.is_int()) {
                    if (last.i == 1 || last.i == -1) return true;
                    if (last.i == 0) return false;
                }
            }
        }
    }
    return false;
}

static unique_ptr<VarHolder> build_conj_physical_holder(VarHolder* self) {
    if (!self->view || !self->view->base) return nullptr;
    struct NoGradScope {
        bool prev;
        NoGradScope() : prev(runtime_flag_no_grad()) { runtime_flag_no_grad() = 1; }
        ~NoGradScope() { runtime_flag_no_grad() = prev; }
    } ng_guard;
    AutogradPolicyOverride policy_guard({});
    VarHolder* root = self->view->base;
    root->sync(false, false);
    VarPtr cur(root->var);
    for (const auto& step : self->view->steps) {
        if (step.kind == VarViewStep::Conj) continue;
        if (!view_step_fits(cur.ptr, step)) return nullptr;
        cur = apply_view_step(cur.ptr, step, /*physical=*/true);
    }
    return unique_ptr<VarHolder>(new VarHolder(move(cur)));
}

uint64 VarHolder::conj_storage_address() {
    if (auto phys = build_conj_physical_holder(this))
        return phys->storage_address();
    sync(false, false);
    var->storage_version_token()->externally_visible.store(true, std::memory_order_relaxed);
    return var->mem_ptr
        ? reinterpret_cast<uint64>(var->mem_ptr)
            + (var->storage_span_bytes() == 0 ? var->storage_offset_bytes : 0)
        : 0;
}

int64 VarHolder::conj_storage_offset() {
    if (auto phys = build_conj_physical_holder(this))
        return phys->storage_offset();
    if (PREDICT_BRANCH_NOT_TAKEN(var->has_dynamic_shape() || var->has_unresolved_storage_layout()))
        resolve_dynamic_layout();
    return var->storage_offset_bytes / var->dsize();
}

NanoVector VarHolder::conj_storage_strides() {
    if (auto phys = build_conj_physical_holder(this))
        return phys->get_storage_strides();
    if (PREDICT_BRANCH_NOT_TAKEN(var->has_dynamic_shape() || var->has_unresolved_storage_layout()))
        resolve_dynamic_layout();
    NanoVector strides;
    for (uint i = 0; i < var->shape.size(); ++i) strides.push_back(var->storage_stride(i));
    return strides;
}

bool VarHolder::conj_storage_is_contiguous() {
    if (auto phys = build_conj_physical_holder(this))
        return phys->var->is_contiguous();
    return var->is_contiguous();
}

void VarHolder::record_conj_sync_version() {
    if (!view || !view->base) return;
    VarHolder* root = view->base;
    view->conj_base_token = root->var->storage_version_token();
    view->conj_sync_version = view->conj_base_token
        ? view->conj_base_token->value.load(std::memory_order_acquire) : 0;
    view->conj_alias_version = root->var->autograd_alias
        ? root->var->autograd_alias->load_version() : 0;
}

void refresh_conj_holder_if_stale(VarHolder* holder) {
    if (PREDICT_BRANCH_NOT_TAKEN(holder && holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
}

void VarHolder::refresh_conj_if_stale() {
    if (!has_conj_in_view() || !view->base) return;
    static thread_local bool in_conj_refresh = false;
    if (in_conj_refresh) return;
    VarHolder* root = view->base;
    auto cur_tok = root->var->peek_storage_version();
    uint64 cur_sv = cur_tok ? cur_tok->value.load(std::memory_order_acquire) : 0;
    uint64 cur_av = root->var->autograd_alias
        ? root->var->autograd_alias->load_version() : 0;
    if (cur_tok == view->conj_base_token
            && cur_sv == view->conj_sync_version
            && cur_av == view->conj_alias_version)
        return;
    struct RefreshGuard {
        bool& flag;
        explicit RefreshGuard(bool& f) : flag(f) { flag = true; }
        ~RefreshGuard() { flag = false; }
    } guard(in_conj_refresh);
    root->refresh_transpose_views(/*preserve_grad_policy=*/true, /*only=*/view);
    if (view && view->base)
        record_conj_sync_version();
}

VarHolder* VarHolder::detach_conj_view() {
    refresh_conj_if_stale();
    auto* out = new VarHolder(jittor::detach(var));
    if (!view) return out;
    if (view->base) {
        VarHolder* root = view->base;
        vector<VarViewStep> steps = view->steps;
        PyOwnedPtr base_wr(make_py_weakref(root->python_owner));
        out->view = new VarView{root, out, move(steps), nullptr, root->views,
                                false, 0, -1, nullptr, nullptr, nullptr};
        out->view->base_weakref = base_wr.release();
        out->view->detached_base = true;
        out->view->recompute_conj_flags();
        if (root->views) root->views->prev = out->view;
        root->views = out->view;
        PyObject* root_owner = (root->view && root->view->base_owner)
            ? root->view->base_owner : root->python_owner;
        if (root_owner) {
            Py_INCREF(root_owner);
            out->view->base_owner = root_owner;
            out->view->base_owner_weakref = make_py_weakref(root_owner);
        }
        auto root_tok = root->var->storage_version_token();
        if (out->var->peek_storage_version() != root_tok)
            out->var->set_storage_version(root_tok);
        out->record_conj_sync_version();
        if (autograd_policy.stop_outputs_when_inputs_stopped) {
            auto state = std::make_shared<AutogradAliasState>();
            state->version = root->ensure_autograd_alias()->version;
            state->creation_version = *state->version;
            out->var->autograd_alias = move(state);
        }
    } else {
        out->view = new VarView{nullptr, out, view->steps, nullptr, nullptr,
                                false, 0, -1, nullptr, nullptr, nullptr};
        out->view->detached_base = true;
        out->view->recompute_conj_flags();
    }
    return out;
}

VarHolder* VarHolder::conj_view() {
    USER_CHECK(var->dtype().is_complex()) << "_conj_view requires a complex tensor";
    refresh_conj_if_stale();
    // Ensure the physical root owns a storage mutation token before constructing
    // the conjugated Var so saved-tensor version checks observe alias writes.
    VarHolder* phys_root = (view && view->base) ? view->base : this;
    phys_root->var->storage_version_token();
    // Always preserve the autograd edge from `this` (honoring detach(),
    // retain_grad(), and gradient hooks on intermediate conjugates) while
    // tracking storage geometry & conjugation parity via VarViewStep::Conj.
    auto* out = new VarHolder(make_unary(grad_input(), ns_conj));
    out->attach_view(this, VarViewStep(VarViewStep::Conj));
    out->record_conj_sync_version();
    return out;
}

static bool var_has_differentiable_consumer(Var* v, Op* ignore_op) {
    if (!v) return false;
    for (Op* consumer : v->outputs()) {
        if (!consumer || consumer == ignore_op
                || consumer->is_stop_grad()
                || is_requires_grad_disabled_edge(v, consumer))
            continue;
        for (Var* out : consumer->outputs()) {
            if (out && !out->is_stop_grad() && !out->flag(VarFlags::_unrecorded_view))
                return true;
        }
    }
    return false;
}

void VarHolder::prune_prior_leaf_vars() {
    if (prior_leaf_vars.empty()) return;
    prior_leaf_vars.erase(
        std::remove_if(prior_leaf_vars.begin(), prior_leaf_vars.end(),
            [](const unique_ptr<VarHolder>& h) {
                return !h || !h->var || !var_has_differentiable_consumer(h->var);
            }),
        prior_leaf_vars.end());
}

static bool shapes_squeeze_compatible(const NanoVector& a, const NanoVector& b) {
    if (a == b) return true;
    int64 na = 1, nb = 1;
    vector<int64> anz, bnz;
    for (size_t i = 0; i < a.size(); ++i) {
        na *= a[i];
        if (a[i] != 1) anz.push_back(a[i]);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        nb *= b[i];
        if (b[i] != 1) bnz.push_back(b[i]);
    }
    return na == nb && anz == bnz;
}

vector<VarPtr> grad_with_prior_leaves(
    VarHolder* loss,
    const vector<VarHolder*>& targets,
    bool retain_graph,
    bool keep_unused_null,
    bool preserve_hook_results
) {
    loss->observe_alias_history();
    bool has_priors = false;
    for (auto* v : targets) {
        v->observe_alias_history();
        if (PREDICT_BRANCH_NOT_TAKEN(!v->prior_leaf_vars.empty())) {
            v->prune_prior_leaf_vars();
            if (!v->prior_leaf_vars.empty()) has_priors = true;
        }
    }
    vector<Var*> vs;
    vs.reserve(targets.size());
    for (auto* v : targets) vs.push_back(v->var);
    if (!has_priors) {
        return grad(loss->var, vs, retain_graph, keep_unused_null, preserve_hook_results);
    }
    vector<size_t> prior_owners;
    vector<uint8_t> target_has_prior(targets.size(), 0);
    for (size_t i = 0; i < targets.size(); ++i) {
        for (const auto& ph : targets[i]->prior_leaf_vars) {
            if (ph && ph->var && !ph->var->_outputs.empty()) {
                vs.push_back(ph->var);
                prior_owners.push_back(i);
                target_has_prior[i] = 1;
            }
        }
    }
    // Suppress leaf hooks on targets that have live prior leaf Vars during the
    // raw backward traversal so pre- and post-mutation contributions merge first
    // and each logical leaf's hook executes exactly once on the combined grad.
    struct SavedHook {
        Var* var;
        std::shared_ptr<GradCallback> hook;
        size_t first_target_idx;
    };
    struct HookRestoreGuard {
        vector<SavedHook> saved;
        ~HookRestoreGuard() {
            for (auto& entry : saved) {
                if (entry.var && !entry.var->grad_hook)
                    entry.var->grad_hook = move(entry.hook);
            }
        }
    } hook_guard;
    for (size_t i = 0; i < targets.size(); ++i) {
        if (!target_has_prior[i]) continue;
        Var* tv = targets[i]->var;
        if (!tv || !tv->grad_hook) continue;
        bool seen = false;
        for (const auto& s : hook_guard.saved) {
            if (s.var == tv) { seen = true; break; }
        }
        if (!seen) {
            hook_guard.saved.push_back({tv, move(tv->grad_hook), i});
            tv->grad_hook.reset();
        }
    }
    vector<VarPtr> all_grads;
    {
        all_grads = grad(loss->var, vs, retain_graph, keep_unused_null, preserve_hook_results);
    }
    // Restore suppressed hooks immediately before combining & invoking them once.
    vector<std::pair<Var*, size_t>> hooked_targets;
    hooked_targets.reserve(hook_guard.saved.size());
    for (auto& entry : hook_guard.saved) {
        if (entry.var && !entry.var->grad_hook)
            entry.var->grad_hook = move(entry.hook);
        hooked_targets.emplace_back(entry.var, entry.first_target_idx);
    }
    hook_guard.saved.clear();

    vector<VarPtr> grads;
    grads.reserve(targets.size());
    for (size_t i = 0; i < targets.size(); ++i)
        grads.push_back(move(all_grads[i]));
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    for (size_t k = 0; k < prior_owners.size(); ++k) {
        VarPtr& pg = all_grads[targets.size() + k];
        if (!pg) continue;
        size_t owner = prior_owners[k];
        const NanoVector& dst_shape = targets[owner]->var->shape;
        USER_CHECK(shapes_squeeze_compatible(pg->shape, dst_shape))
            << "Function returned an invalid gradient at index 0 - got "
            << pg->shape << " but expected shape compatible with " << dst_shape;
        if (pg->shape != dst_shape) {
            auto dense = contiguous_storage(pg.ptr);
            pg = make_storage_reshape(dense.ptr, NanoVector(dst_shape));
        }
        if (!grads[owner]) {
            grads[owner] = move(pg);
        } else {
            grads[owner] = make_binary(grads[owner].ptr, pg.ptr, ns_add);
        }
    }
    for (const auto& ht : hooked_targets) {
        Var* tv = ht.first;
        size_t first_idx = ht.second;
        if (!grads[first_idx]) continue;
        apply_tensor_hook(tv, grads[first_idx]);
        for (size_t j = first_idx + 1; j < targets.size(); ++j) {
            if (targets[j]->var == tv)
                grads[j] = VarPtr(grads[first_idx].ptr);
        }
    }
    if (!retain_graph) {
        for (auto* v : targets) {
            if (!v->prior_leaf_vars.empty()) v->prune_prior_leaf_vars();
        }
    }
    return grads;
}

VarHolder* VarHolder::apply_inplace_view(VarHolder* v) {
    USER_CHECK(v && v->var) << "inplace view requires a view result";
    // Enforce all inplace autograd/inference guards before recording any write
    // or mutating tensor metadata.
    check_inplace_autograd();

    const bool was_leaf = jittor::is_backward_leaf(var);
    const bool is_detached_storage_view = (this->view && this->view->base && this->view->detached_base);
    const bool was_view = (this->view && this->view->base && !this->view->detached_base);
    const bool in_no_grad = runtime_flag_no_grad();
    const bool old_rg = get_requires_grad();
    const bool old_stop_grad = var->is_stop_grad();
    const bool old_explicit_rg = var->flag(VarFlags::_explicit_requires_grad);
    const bool old_rg_disabled = var->flag(VarFlags::_requires_grad_disabled);
    const bool old_unrecorded = var->flag(VarFlags::_unrecorded_view);
    auto old_alias = var->autograd_alias;
    NanoVector old_shape(var->shape);
    const int64 old_num = var->num;
    const size_t old_detached_step_count = is_detached_storage_view ? this->view->steps.size() : 0;
    VarHolder* detached_phys_root = is_detached_storage_view ? this->view->base : nullptr;
    PyObject* phys_root_py = nullptr;
    if (is_detached_storage_view && detached_phys_root) {
        if (this->view->base_owner) {
            phys_root_py = live_weakref_target(this->view->base_owner_weakref);
        }
        if (!phys_root_py) {
            phys_root_py = (detached_phys_root->view && detached_phys_root->view->base_owner)
                ? detached_phys_root->view->base_owner : detached_phys_root->python_owner;
        }
        if (phys_root_py == python_owner) phys_root_py = nullptr;
    } else if (was_view && this->view && this->view->base_owner) {
        phys_root_py = live_weakref_target(this->view->base_owner_weakref);
    }
    PyStrongRef phys_root_pin(phys_root_py);

    // Inplace metadata views bump the shared logical version counter (matching PyTorch).
    record_inplace_write();
    if (v == this) {
        return this;
    }
    note_rebind(this);
    drop_capture_record(this);

    VarPtr replacement(v->var);
    const bool detached_leaf_mutation = !was_view && was_leaf && (in_no_grad || !old_rg);
    if (detached_leaf_mutation) {
        nograd_root_origin.reset();
        hook_origin.reset();
        deferred_hook_origin.reset();
        // Move leaf hook solely onto the replacement Var before recording `var`
        // in `prior_leaf_vars` so pre- and post-mutation branches never invoke
        // the hook separately.
        auto leaf_hook = var->grad_hook;
        if (leaf_hook) var->grad_hook.reset();
        // P0-3: Preserve prior leaf Var while live external forward graphs still
        // depend on it so pre-mutation branches still accumulate into this leaf.
        if (old_rg && !old_stop_grad && !old_rg_disabled
                && var_has_differentiable_consumer(var, v->var ? v->var->input() : nullptr)) {
            prune_prior_leaf_vars();
            prior_leaf_vars.push_back(unique_ptr<VarHolder>(new VarHolder(VarPtr(var))));
        }
        // Keep a root leaf mutated under no_grad (or non-trainable) as a genuine
        // detached leaf sharing storage & version, never a stale unrecorded view of itself.
        replacement = jittor::detach(replacement.ptr);
        if (old_stop_grad != replacement->is_stop_grad())
            replacement.set_stop_grad(old_stop_grad);
        replacement->set_flag(VarFlags::_explicit_requires_grad, old_explicit_rg);
        replacement->set_flag(VarFlags::_requires_grad_disabled, old_rg_disabled);
        replacement->set_flag(VarFlags::_unrecorded_view, 0);
        if (is_detached_storage_view && detached_phys_root && detached_phys_root->var) {
            auto root_tok = detached_phys_root->var->storage_version_token();
            if (replacement->peek_storage_version() != root_tok)
                replacement->set_storage_version(root_tok);
        }
        if (var->autograd_alias) {
            auto state = var->autograd_alias;
            state->source.reset();
            state->created_without_grad = false;
            state->recorded_view_history = false;
            state->inherit_requires_grad = false;
            state->source_edge_enabled = false;
            state->own_requires_grad = !old_stop_grad && !old_rg_disabled;
            if (!state->multi_output_view && !state->custom_backward_view)
                state->creation_version = *state->version;
            replacement->autograd_alias = move(state);
        }
        if (leaf_hook && !replacement->grad_hook)
            replacement->grad_hook = move(leaf_hook);
    } else if (!was_view && !was_leaf && in_no_grad && old_rg) {
        // P0-4 Case A & P1-1: Non-leaf root mutated under no_grad() keeps its
        // original pre-mutation producer edge across chained metadata mutations
        // (e.g. h.t_(); h.t_()) without validating transient intermediate shapes.
        struct EnableGradScope {
            bool prev;
            EnableGradScope() : prev(runtime_flag_no_grad()) { runtime_flag_no_grad() = 0; }
            ~EnableGradScope() { runtime_flag_no_grad() = prev; }
        } eg_guard;
        AutogradPolicyOverride policy_guard({true, true});
        Var* orig_var = var;
        if (nograd_root_origin && nograd_root_origin->var) {
            orig_var = nograd_root_origin->var;
        } else {
            nograd_root_origin.reset(new VarHolder(VarPtr(var)));
        }
        replacement->autograd_alias.reset();
        replacement->set_flag(VarFlags::_unrecorded_view, 0);
        if (replacement->is_stop_grad())
            replacement.set_stop_grad(false);
        static auto make_tape = op_constructor<VarPtr, Var*>("tape");
        VarHolder rep_holder(make_tape(replacement.ptr));
        GradCallback cb = make_nograd_origin_tape_callback(
            NanoVector(orig_var->shape), orig_var->num);
        new Tapes(vector<Var*>{orig_var}, &rep_holder, move(cb));
        replacement = VarPtr(rep_holder.var);
        if (var->autograd_alias) {
            auto state = var->autograd_alias;
            if (!state->multi_output_view && !state->custom_backward_view)
                state->creation_version = *state->version;
            replacement->autograd_alias = move(state);
        }
        replacement->set_flag(VarFlags::_unrecorded_view, 0);
    } else {
        // Match PyTorch's AutogradMeta::hooks_ across grad-mode metadata-only
        // view mutations (`t_()`, `squeeze_()`, etc.) using `hook_origin`, while
        // always resetting `nograd_root_origin` so a subsequent `no_grad()`
        // metadata op captures this differentiable post-mutation Var instead of
        // bypassing the grad-mode view edge.
        Var* existing_hook_var = (hook_origin && hook_origin->var && hook_origin->var->grad_hook)
            ? hook_origin->var
            : ((nograd_root_origin && nograd_root_origin->var && nograd_root_origin->var->grad_hook)
                ? nograd_root_origin->var
                : (var->grad_hook ? var : nullptr));
        const bool keep_hook_origin = !was_leaf && !in_no_grad && old_rg
            && existing_hook_var != nullptr;
        if (keep_hook_origin) {
            if (!hook_origin || hook_origin->var != existing_hook_var)
                hook_origin.reset(new VarHolder(VarPtr(existing_hook_var)));
        } else {
            hook_origin.reset();
        }
        deferred_hook_origin.reset();
        nograd_root_origin.reset();
        // Do NOT copy `var->grad_hook` onto `replacement` when `replacement`
        // differentiates through `var`, otherwise pre-mutation hooks fire twice.
        if (was_view) {
            if (in_no_grad && !old_unrecorded
                    && (!old_alias || !old_alias->created_without_grad)
                    && old_rg && v->view && v->view->base && v->view->base != this) {
                // P0-4 Case B: A differentiable view mutated in-place under no_grad()
                // keeps a rebased differentiable view edge against its live root
                // (respecting any detached grad base boundary).
                struct EnableGradScope {
                    bool prev;
                    EnableGradScope() : prev(runtime_flag_no_grad()) { runtime_flag_no_grad() = 0; }
                    ~EnableGradScope() { runtime_flag_no_grad() = prev; }
                } eg_guard;
                AutogradPolicyOverride policy_guard({true, true});
                VarHolder* replay_root = v->view->base;
                size_t step_start = 0;
                if (v->view->has_detached_grad_base) {
                    PyObject* bo = live_weakref_target(v->view->base_owner_weakref);
                    if (bo && PyObject_TypeCheck(bo, &PyjtVarHolder.ht_type)) {
                        auto* boh = GET_RAW_PTR(VarHolder, bo);
                        if (boh && boh->var && v->view->grad_step_offset <= v->view->steps.size()) {
                            replay_root = boh;
                            step_start = v->view->grad_step_offset;
                        }
                    }
                }
                VarPtr cur(replay_root->grad_input());
                for (size_t idx = step_start; idx < v->view->steps.size(); ++idx)
                    cur = apply_view_step(cur.ptr, v->view->steps[idx], /*physical=*/true);
                replacement = move(cur);
                if (v->view->has_conj && v->view->base && v->view->base->var) {
                    auto root_tok = v->view->base->var->storage_version_token();
                    if (replacement->peek_storage_version() != root_tok)
                        replacement->set_storage_version(root_tok);
                }
                if (old_alias) {
                    if (!old_alias->multi_output_view && !old_alias->custom_backward_view)
                        old_alias->creation_version = *old_alias->version;
                    replacement->autograd_alias = old_alias;
                }
                replacement->set_flag(VarFlags::_unrecorded_view, 0);
            } else if (in_no_grad && old_alias) {
                replacement->autograd_alias = old_alias;
                replacement->set_flag(VarFlags::_unrecorded_view, old_unrecorded);
            } else if (replacement->autograd_alias) {
                if (!replacement->autograd_alias->multi_output_view
                        && !replacement->autograd_alias->custom_backward_view)
                    replacement->autograd_alias->creation_version =
                        *replacement->autograd_alias->version;
            }
        } else {
            if (var->autograd_alias) {
                auto state = var->autograd_alias;
                if (!state->multi_output_view && !state->custom_backward_view)
                    state->creation_version = *state->version;
                replacement->autograd_alias = move(state);
            }
            replacement->set_flag(VarFlags::_unrecorded_view, 0);
        }
    }
    if (var->name.ptr && !replacement->name.ptr)
        replacement->name = var->name;
    replacement->set_flag(VarFlags::_inference_tensor, var->flag(VarFlags::_inference_tensor));

    auto compute_inverse_metadata_steps = [](const vector<VarViewStep>& src_steps,
                                             size_t begin_idx,
                                             NanoVector cur_shape,
                                             vector<VarViewStep>& inv_out) -> bool {
        if (begin_idx >= src_steps.size()) return false;
        vector<VarViewStep> fwd_inv;
        for (size_t i = begin_idx; i < src_steps.size(); ++i) {
            const auto& step = src_steps[i];
            if (step.kind == VarViewStep::Transpose) {
                const auto& axes = step.axes;
                vector<int64> inv_vals(axes.size());
                NanoVector next_shape;
                for (size_t j = 0; j < axes.size(); ++j) {
                    inv_vals[axes[j]] = static_cast<int64>(j);
                    next_shape.push_back(cur_shape[axes[j]]);
                }
                NanoVector inv_axes = NanoVector::make(inv_vals.data(), inv_vals.size());
                fwd_inv.emplace_back(move(inv_axes));
                cur_shape = move(next_shape);
            } else if (step.kind == VarViewStep::Reshape) {
                fwd_inv.emplace_back(VarViewStep::Reshape, NanoVector(cur_shape));
                cur_shape = step.axes;
            } else {
                return false;
            }
        }
        for (auto it = fwd_inv.rbegin(); it != fwd_inv.rend(); ++it)
            inv_out.push_back(move(*it));
        return !inv_out.empty();
    };

    if (was_view) {
        // `this` is itself a view of some live root: transfer `v->view` (already
        // flattened against the same root) to `this` so root and siblings are untouched.
        VarView* new_view = nullptr;
        if (v->view && v->view->base && v->view->base != this) {
            new_view = v->view;
            v->view = nullptr;
            new_view->owner = this;
        }
        drop_view();
        if (new_view) {
            this->view = new_view;
            retain_python_view_base();
        }
        if (this->views) orphan_views();
    } else if (is_detached_storage_view) {
        // Keep a detached storage alias (e.g. `d = x.conj().detach()`) detached
        // with `d._base is None` while preserving storage coherence with `x`
        // and rebasing any existing derived views of `d`.
        vector<VarViewStep> extra_steps;
        vector<VarViewStep> inv_steps;
        bool can_rebase_derived = false;
        if (v->view && v->view->base == detached_phys_root
                && v->view->steps.size() > old_detached_step_count) {
            for (size_t i = old_detached_step_count; i < v->view->steps.size(); ++i)
                extra_steps.push_back(v->view->steps[i]);
            can_rebase_derived = compute_inverse_metadata_steps(
                v->view->steps, old_detached_step_count, old_shape, inv_steps);
        }
        VarView* new_view = nullptr;
        if (v->view && v->view->base == detached_phys_root) {
            new_view = v->view;
            v->view = nullptr;
            new_view->owner = this;
            new_view->detached_base = true;
            new_view->has_detached_grad_base = false;
            new_view->grad_step_offset = 0;
            Py_CLEAR(new_view->base_owner);
            Py_CLEAR(new_view->base_owner_weakref);
            new_view->recompute_conj_flags();
        } else {
            v->drop_view();
        }
        drop_view();
        if (new_view) {
            this->view = new_view;
            PyObject* root_owner = phys_root_py;
            if (!root_owner && detached_phys_root) {
                root_owner = (detached_phys_root->view && detached_phys_root->view->base_owner)
                    ? detached_phys_root->view->base_owner : detached_phys_root->python_owner;
            }
            if (root_owner && root_owner != python_owner) {
                Py_INCREF(root_owner);
                this->view->base_owner = root_owner;
                this->view->base_owner_weakref = make_py_weakref(root_owner);
            }
        }
        if (detached_phys_root && python_owner && can_rebase_derived) {
            for (auto* w = detached_phys_root->views; w; w = w->next) {
                if (w == this->view || !w->has_detached_grad_base) continue;
                PyObject* bo = live_weakref_target(w->base_owner_weakref);
                if (bo != python_owner || w->grad_step_offset > w->steps.size()) continue;
                vector<VarViewStep> rebased;
                rebased.reserve(w->steps.size() + extra_steps.size() + inv_steps.size());
                for (size_t i = 0; i < w->grad_step_offset; ++i)
                    rebased.push_back(w->steps[i]);
                for (const auto& s : extra_steps) rebased.push_back(s);
                for (const auto& s : inv_steps) rebased.push_back(s);
                for (size_t i = w->grad_step_offset; i < w->steps.size(); ++i)
                    rebased.push_back(move(w->steps[i]));
                w->steps = move(rebased);
                w->grad_step_offset += extra_steps.size();
                w->recompute_conj_flags();
            }
        }
        if (this->views) orphan_views();
    } else {
        // `this` is a root (or orphaned view): compute exact inverse metadata
        // step(s) before detaching `v`, then rebase every pre-existing child in
        // `this->views` so old children remain live and write through in both directions.
        vector<VarViewStep> inv_steps;
        bool can_rebase_children = false;
        if (v->view && v->view->base == this && !v->view->steps.empty()) {
            can_rebase_children = compute_inverse_metadata_steps(
                v->view->steps, 0, old_shape, inv_steps);
        }
        v->drop_view();
        drop_view();
        if (this->views) {
            if (can_rebase_children && !inv_steps.empty()) {
                for (auto* w = this->views; w; w = w->next) {
                    vector<VarViewStep> rebased;
                    rebased.reserve(inv_steps.size() + w->steps.size());
                    for (const auto& s : inv_steps) rebased.push_back(s);
                    for (auto& s : w->steps) rebased.push_back(move(s));
                    w->steps = move(rebased);
                    w->recompute_conj_flags();
                    if (!w->physical_storage)
                        w->physical_step_offset += inv_steps.size();
                    if (w->has_detached_grad_base)
                        w->grad_step_offset += inv_steps.size();
                }
            } else {
                orphan_views();
            }
        }
    }

    const bool owned = var_holder_prev != nullptr;
    release_holder();
    replacement->own_both_liveness();
    var->release_both_liveness();
    var = replacement.ptr;
    if (owned) own_holder();
    track_pending();
    if (has_conj_in_view())
        record_conj_sync_version();
    return this;
}

VarHolder* VarHolder::assign_impl(VarHolder* v, bool preserve_grad_policy, bool detached,
        bool defer_self_rebase) {
    // Detached rebinding replaces the holder without reading either storage.
    if (!detached && PREDICT_BRANCH_NOT_TAKEN(
            var->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled())) {
        USER_CHECK(false)
            << "Inplace update to inference tensor outside InferenceMode is not allowed. "
               "You can make a clone to get a normal tensor before doing inplace update.";
    }
    if (!detached && var->is_meta != v->var->is_meta && metadata_write(this, v)) return this;
    if (!detached && preserve_grad_policy && autograd_policy.preserve_requires_grad_on_assignment) {
        v->set_requires_grad_impl(get_requires_grad());
    }
    VarPtr replacement(v->var);
    if (detached) {
        if (preserve_grad_policy) {
            bool can_require_grad = replacement->dtype().is_float()
                || replacement->dtype().is_complex();
            bool target_stop_grad = !can_require_grad || var->is_stop_grad();
            if (target_stop_grad != replacement->is_stop_grad())
                replacement.set_stop_grad(target_stop_grad);
            if (can_require_grad && var->flag(VarFlags::_explicit_requires_grad))
                replacement->set_flag(VarFlags::_explicit_requires_grad);
            replacement->set_flag(VarFlags::_requires_grad_disabled,
                can_require_grad && var->flag(VarFlags::_requires_grad_disabled));
        }
        if (var->flag(VarFlags::_stop_fuse))
            replacement->set_flag(VarFlags::_stop_fuse);
    } else if (preserve_grad_policy && autograd_policy.preserve_requires_grad_on_assignment
            && !var->is_stop_grad() && replacement->is_stop_grad()) {
        // A reversibly frozen destination must not become permanently stopped
        // because its replacement was computed under no-grad. Use the same
        // native storage alias normalization as rebind_view_result; the old
        // disabled flag below still snapshots the frozen input edge.
        replacement.set_stop_grad(false);
    }
    if (!detached) {
        // `assign` is the in-place primitive every `x.foo_()` funnels through, so
        // this is the one place that has to know that an in-place write to a view
        // is a write to the thing it is a view of.
        // Validate and build the view writeback BEFORE advancing the version
        // counter so a rejected overlapping write does not poison saved tensors.
        if (write_through_view(replacement.ptr, preserve_grad_policy, defer_self_rebase)) return this;
        // A submitted transfer writes to the original allocation. Keep its
        // aliases there so they can wait on the event even after a rebind.
        if (views && replaces_copy_destination(var, replacement.ptr))
            orphan_views();
        record_inplace_write();
    }
    nograd_root_origin.reset();
    hook_origin.reset();
    deferred_hook_origin.reset();
    note_rebind(this);
    drop_capture_record(this);
    if (detached) {
        // Detached rebinding (Module.to/cpu/cuda) replaces storage with an
        // independent tensor: preserve hooks/name without bumping or aliasing
        // the former view's shared storage_version_token.
        if (var->grad_hook) replacement->grad_hook = var->grad_hook;
        if (var->name.ptr && !replacement->name.ptr) replacement->name = var->name;
    } else {
        replacement->set_flag(VarFlags::_inference_tensor, var->flag(VarFlags::_inference_tensor));
        assign_var(replacement.ptr, var, preserve_grad_policy);
    }
    const bool owned = var_holder_prev != nullptr;
    release_holder();
    replacement->own_both_liveness();
    var->release_both_liveness();
    var = replacement.ptr;
    if (owned) own_holder();
    track_pending();
    refresh_transpose_views(preserve_grad_policy);
    return this;
}

VarHolder* VarHolder::update(VarHolder* v) {
    v->var->set_flag(VarFlags::_out_hint);
    return assign(v);
}

bool VarHolder::has_storage_aliases() {
    ExecutorEntryScope entry;
    sync_all(false);
    runtime_executor().run_sync({var}, false, false);
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    return views != nullptr || var->share_next != nullptr;
}

namespace {
// Hold VarStorage pins, not Vars: rebinding or destroying a holder must not
// recycle storage while DMA still references it. A wait through any destination
// alias releases all copies into that storage. No graph node or implicit join is
// installed: the caller explicitly waits before reading or reusing the bytes.
struct PendingStorageCopy {
    VarStoragePtr destination, source;
    BackendStream stream;
    BackendEvent done;
    bool recorded = false;
    void pin(Var* dst, Var* src) {
        source = pin_var_storage(src);
        USER_CHECK(source) << "copy_into_async requires backed storage";
        destination = pin_var_storage(dst);
        USER_CHECK(destination) << "copy_into_async requires backed storage";
        destination->pending_copy_writes.fetch_add(1, std::memory_order_release);
    }
    ~PendingStorageCopy() {
        if (destination)
            destination->pending_copy_writes.fetch_sub(1, std::memory_order_release);
        backend_ops(done.device.backend).event_destroy(done);
    }
};
std::list<unique_ptr<PendingStorageCopy>> pending_storage_copies;

void wait_storage_copy(PendingStorageCopy& copy) {
    DeviceWaitScope wait;
    const auto& ops = backend_ops(copy.stream.device.backend);
    if (copy.recorded) ops.event_synchronize(copy.done);
    else ops.stream_synchronize(copy.stream); // also recover a failed enqueue
}

void cleanup_storage_copies() {
    for (auto& copy : pending_storage_copies) wait_storage_copy(*copy);
    pending_storage_copies.clear();
}

}

void copy_into_async(VarHolder* dst, VarHolder* src) {
    CHECK(dst && src && dst->var && src->var);
    dst->var->require_storage("asynchronous storage copy");
    src->var->require_storage("asynchronous storage copy");
    async_exec_wait();
    ExecutorEntryScope entry;
    CHECK(dst && src && dst->var && src->var);
    USER_CHECK(!graph_capture_active() && !state_capture)
        << "copy_into_async cannot be recorded in a graph or state capture";
    auto* d = dst->var;
    auto* s = src->var;
    USER_CHECK(d->is_finished() && s->is_finished() &&
        !d->flag(VarFlags::_execution_failed) && !s->flag(VarFlags::_execution_failed))
        << "copy_into_async needs two materialized storages";
    USER_CHECK(d->is_contiguous() && s->is_contiguous())
        << "copy_into_async requires contiguous storage";
    USER_CHECK(d->size == s->size)
        << "copy_into_async needs equal byte sizes, got " << d->size << " and " << s->size;
    if (!d->size) return;
    USER_CHECK(d->mem_ptr && s->mem_ptr && d->allocator && s->allocator)
        << "copy_into_async needs two allocated storages";
    auto target = allocation_device(d->allocator);
    auto source = allocation_device(s->allocator);
    USER_CHECK(target.backend == BackendId::Cpu || source.backend == BackendId::Cpu ||
        (target.backend == source.backend && target.index == source.index))
        << "copy_into_async between different accelerator devices is unsupported";
    if (target.backend == source.backend && target.index == source.index) {
        auto dp = reinterpret_cast<uintptr_t>(d->mem_ptr);
        auto sp = reinterpret_cast<uintptr_t>(s->mem_ptr);
        if (dp == sp) return;
        USER_CHECK(dp < sp ? sp-dp >= d->size : dp-sp >= d->size)
            << "copy_into_async requires non-overlapping storage";
    }
    dst->check_inplace_autograd();
    if (target.backend == BackendId::Cpu && source.backend == BackendId::Cpu) {
        dst->record_inplace_write();
        std::memcpy(d->mem_ptr, s->mem_ptr, d->size);
        return;
    }
    Device device = target.backend == BackendId::Cpu ? source : target;
    auto stream = backend_stream(device, BackendStreamKind::Copy);
    const auto& ops = backend_ops(device.backend);
    auto copy = std::make_unique<PendingStorageCopy>();
    copy->stream = stream;
    copy->done = backend_event(device);
    copy->pin(d, s);
    static const bool registered = [] {
        register_cleanup_callback(cleanup_storage_copies);
        return true;
    }();
    (void)registered;
    if (source.backend != BackendId::Cpu) {
        backend_compute_stream_acquire();
        backend_side_stream_wait_default(BackendStreamKind::Copy, device.index, source.index);
    }
    auto* pending = copy.get();
    pending_storage_copies.push_back(move(copy));
    // Keep the record even if enqueue/record raises: a partially submitted
    // transfer must be drained by copy_wait/cleanup before either block frees.
    dst->record_inplace_write();
    backend_copy_async(d->mem_ptr, target, s->mem_ptr, source, d->size, stream);
    ops.event_record(pending->done, stream);
    pending->recorded = true;
}

void copy_prefix_async(VarHolder* dst, VarHolder* src) {
    async_exec_wait();
    ExecutorEntryScope entry;
    CHECK(dst && src && dst->var && src->var);
    USER_CHECK(!graph_capture_active() && !state_capture)
        << "copy_prefix_async cannot be recorded in a graph or state capture";
    auto* d = dst->var;
    auto* s = src->var;
    if (!d->is_finished() || !s->is_finished()) {
        vector<VarHolder*> vs;
        if (!d->is_finished()) vs.push_back(dst);
        if (!s->is_finished()) vs.push_back(src);
        sync(vs, false, false);
        d = dst->var;
        s = src->var;
    }
    USER_CHECK(d->is_finished() && s->is_finished() &&
        !d->flag(VarFlags::_execution_failed) && !s->flag(VarFlags::_execution_failed))
        << "copy_prefix_async needs two materialized storages";
    USER_CHECK(d->dtype() == s->dtype())
        << "copy_prefix_async dtype mismatch: " << s->dtype() << " into " << d->dtype();
    USER_CHECK(d->is_contiguous() && s->is_contiguous())
        << "copy_prefix_async requires contiguous storage";
    USER_CHECK(s->size <= d->size)
        << "copy_prefix_async requires source bytes <= destination bytes, got "
        << s->size << " > " << d->size;
    if (!s->size) return;
    USER_CHECK(d->mem_ptr && s->mem_ptr && d->allocator && s->allocator)
        << "copy_prefix_async needs two allocated storages";
    auto target = allocation_device(d->allocator);
    auto source = allocation_device(s->allocator);
    USER_CHECK(target.backend == BackendId::Cpu || source.backend == BackendId::Cpu ||
        (target.backend == source.backend && target.index == source.index))
        << "copy_prefix_async between different accelerator devices is unsupported";
    if (target.backend == source.backend && target.index == source.index) {
        auto dp = reinterpret_cast<uintptr_t>(d->mem_ptr);
        auto sp = reinterpret_cast<uintptr_t>(s->mem_ptr);
        if (dp == sp) return;
        USER_CHECK(dp < sp ? sp - dp >= s->size : dp - sp >= s->size)
            << "copy_prefix_async requires non-overlapping storage";
    }
    dst->check_inplace_autograd();
    if (target.backend == BackendId::Cpu && source.backend == BackendId::Cpu) {
        dst->record_inplace_write();
        std::memcpy(d->mem_ptr, s->mem_ptr, s->size);
        return;
    }
    // Bound retained async host/device staging entries without stalling active transfers.
    while (pending_storage_copies.size() >= 32) {
        wait_storage_copy(*pending_storage_copies.front());
        pending_storage_copies.erase(pending_storage_copies.begin());
    }
    Device device = target.backend == BackendId::Cpu ? source : target;
    auto stream = backend_stream(device, BackendStreamKind::Compute);
    const auto& ops = backend_ops(device.backend);
    auto copy = std::make_unique<PendingStorageCopy>();
    copy->stream = stream;
    copy->done = backend_event(device);
    copy->pin(d, s);
    static const bool registered = [] {
        register_cleanup_callback(cleanup_storage_copies);
        return true;
    }();
    (void)registered;
    auto* pending = copy.get();
    pending_storage_copies.push_back(move(copy));
    dst->record_inplace_write();
    backend_copy_async(d->mem_ptr, target, s->mem_ptr, source, s->size, stream);
    ops.event_record(pending->done, stream);
    pending->recorded = true;
}

void copy_wait(VarHolder* dst) {
    CHECK(dst && dst->var);
    dst->var->require_storage("asynchronous storage copy wait");
    async_exec_wait();
    ExecutorEntryScope entry;
    CHECK(dst && dst->var);
    USER_CHECK(!graph_capture_active() && !state_capture)
        << "copy_wait cannot be recorded in a graph or state capture";
    // The wait releases the GIL: another thread may rebind dst meanwhile.
    // Snapshot VarStorage identity (with fallback allocator/allocation) before
    // waiting, never reread the old Var.
    VarStorage* target_storage = nullptr;
    Allocator* allocator = nullptr;
    size_t allocation = 0;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        target_storage = dst->var->storage;
        allocator = dst->var->allocator;
        allocation = dst->var->allocation;
    }
    for (auto it = pending_storage_copies.begin(); it != pending_storage_copies.end();) {
        const auto& held = (*it)->destination;
        bool match = false;
        if (held) {
            if (target_storage)
                match = (held.get() == target_storage);
            else
                match = (held->allocator == allocator && held->allocation == allocation);
        }
        if (!match) {
            ++it;
            continue;
        }
        wait_storage_copy(**it);
        it = pending_storage_copies.erase(it);
    }
}


namespace {
constexpr const char* kStorageVersionCapsuleName = "jittor.storage_version";
void storage_version_capsule_destructor(PyObject* capsule) {
    auto* raw = static_cast<StorageMutationVersion*>(
        PyCapsule_GetPointer(capsule, kStorageVersionCapsuleName));
    StorageVersionPtr::release_raw(raw);
}
} // namespace

PyObject* VarHolder::storage_version_handle() {
    auto token = var->storage_version_token();
    const uint64 var_id = static_cast<uint64>(var->id);
    const uint64 identity = token->identity;
    const uint64 cur_val = token->value.load(std::memory_order_relaxed);
    StorageMutationVersion* raw = token.detach();
    PyObject* cap = PyCapsule_New(
        raw, kStorageVersionCapsuleName, storage_version_capsule_destructor);
    if (!cap) {
        StorageVersionPtr::release_raw(raw);
        return nullptr;
    }
    PyObject* vid_obj = PyLong_FromUnsignedLongLong(var_id);
    PyObject* id_obj = PyLong_FromUnsignedLongLong(identity);
    PyObject* val_obj = PyLong_FromUnsignedLongLong(cur_val);
    if (!vid_obj || !id_obj || !val_obj) {
        Py_XDECREF(vid_obj);
        Py_XDECREF(id_obj);
        Py_XDECREF(val_obj);
        Py_DECREF(cap);
        return nullptr;
    }
    PyObject* tup = PyTuple_New(4);
    if (!tup) {
        Py_DECREF(vid_obj);
        Py_DECREF(id_obj);
        Py_DECREF(val_obj);
        Py_DECREF(cap);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, vid_obj);
    PyTuple_SET_ITEM(tup, 1, id_obj);
    PyTuple_SET_ITEM(tup, 2, val_obj);
    PyTuple_SET_ITEM(tup, 3, cap);
    return tup;
}

bool storage_version_unchanged(PyObject* handle) {
    if (!handle || !PyTuple_Check(handle) || PyTuple_GET_SIZE(handle) != 4)
        return false;
    PyObject* val_obj = PyTuple_GET_ITEM(handle, 2);
    PyObject* cap = PyTuple_GET_ITEM(handle, 3);
    if (!PyCapsule_IsValid(cap, kStorageVersionCapsuleName))
        return false;
    unsigned long long expected = PyLong_AsUnsignedLongLong(val_obj);
    if (expected == (unsigned long long)-1 && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    auto* raw = static_cast<StorageMutationVersion*>(
        PyCapsule_GetPointer(cap, kStorageVersionCapsuleName));
    if (!raw) return false;
    return raw->value.load(std::memory_order_relaxed) == static_cast<uint64>(expected);
}

VarHolder* VarHolder::update_copy_result(VarHolder* value) {
    if (!view || !view->base) {
        check_inplace_autograd();
        auto token = var->storage_version_token();
        const bool preserve_policy = !(autograd_policy.preserve_requires_grad_on_assignment
            && !get_requires_grad() && value && value->get_requires_grad());
        if (value && value->var && var->is_meta == value->var->is_meta) {
            if (value->var->peek_storage_version() != token) {
                value->var->set_storage_version(token);
            }
            if (var->is_meta && var->shape == value->var->shape
                    && var->dtype() == value->var->dtype()) {
                value->var->storage_strides = var->storage_strides;
                value->var->storage_offset_bytes = var->storage_offset_bytes;
                value->var->storage_capacity_bytes = var->storage_capacity_bytes;
            }
        }
        if (!preserve_policy && var->autograd_alias) {
            var->autograd_alias->own_requires_grad = true;
            var->autograd_alias->inherit_requires_grad = false;
        }
        auto* res = _update(value);
        if (!preserve_policy) {
            refresh_transpose_views(false);
        }
        if (var && var->peek_storage_version() == token) {
            rebase_saved_storage_versions(var);
        }
        return res;
    }
    check_inplace_autograd();
    USER_CHECK(!runtime_flag_no_grad()) << "recorded view copy commit requires grad mode";
    USER_CHECK(!state_capture) << "differentiable view copy commit during step capture is unsupported";
    ExecutorEntryScope entry;
    auto* base = view->base;
    // Pin actual holders before sync/copies can release the GIL. Reuse the
    // current recorded view chain, not the Function's tape/data-alias input.
    auto anchor = base->views ? base->views->writeback_anchor : nullptr;
    PyObjHolder owners(PyList_New(0));
    if (base->python_owner)
        CHECKop(PyList_Append(owners.obj, base->python_owner), ==, 0);
    for (auto* record=base->views; record; record=record->next)
        CHECKop(PyList_Append(owners.obj, GET_OBJ_FROM_RAW_PTR(record->owner)), ==, 0);
    const bool preserve_policy = !(autograd_policy.preserve_requires_grad_on_assignment
        && !get_requires_grad() && value->get_requires_grad());
    const bool linked_to_base = !view->detached_base
        && !view->has_detached_grad_base
        && autograd_alias_reaches(this, base);
    VarHolder* detached_grad_root = linked_to_base ? nullptr : resolve_detached_grad_root();
    unique_ptr<VarHolder> detached_grad_updated;
    bool detached_grad_preserve_policy = true;
    if (detached_grad_root) {
        if (detached_grad_root->has_conj_in_view())
            detached_grad_root->refresh_conj_if_stale();
        detached_grad_preserve_policy = !(autograd_policy.preserve_requires_grad_on_assignment
            && !detached_grad_root->get_requires_grad() && value->get_requires_grad());
        vector<VarViewStep> tail_steps(
            view->steps.begin() + view->grad_step_offset, view->steps.end());
        detached_grad_updated.reset(new VarHolder(
            view_assignment_value(detached_grad_root->var, tail_steps, value->var)));
        detached_grad_updated->sync(false, false);
    }
    unique_ptr<VarHolder> updated;
    if (linked_to_base) {
        updated.reset(new VarHolder(
            view_assignment_value(base->var, view->steps, value->var)));
        updated->sync(false, false);
    } else {
        // Target is autograd-detached from `base` (e.g., via a dtype view or detached conj).
        // Compute updated bytes without creating a grad edge on `base`.
        ScopedNoGrad guard(true);
        updated.reset(new VarHolder(
            view_assignment_value(base->var, view->steps, value->var)));
        updated->sync(false, false);
    }
    // User-facing autograd validation already ran on `this` above. Commit
    // storage bytes in a single version transaction without altering `base`'s graph.
    std::unordered_set<std::shared_ptr<uint64>> logical_versions;
    std::unordered_set<StorageMutationVersion*> storage_versions;
    if (!base->copy_view_into_impl(updated.get(), false, &logical_versions, &storage_versions))
        base->copy_into_impl(updated.get(), true, &logical_versions, false, true, &storage_versions);
    if (linked_to_base) {
        VarPtr result(updated->var);
        base->rebind_view_result(move(result), preserve_policy, true, this);
    } else if (detached_grad_root && detached_grad_updated) {
        detached_grad_root->commit_detached_diff_result(
            base, VarPtr(detached_grad_updated->var), value->var,
            detached_grad_preserve_policy, true, logical_versions, storage_versions, this);
    } else {
        commit_detached_diff_result(
            base, VarPtr(value->var), nullptr,
            preserve_policy, true, logical_versions, storage_versions, this);
    }
    return this;
}

bool VarHolder::try_indexed_storage_write(VarHolder* values,
        vector<VarHolder*>&& indices, NanoVector axes, bool strict_bounds) {
    if (var->is_meta || values->var->is_meta) return false;
    for (auto* index : indices)
        if (index->var->is_meta) return false;
    if (!runtime_flag_no_grad() || graph_capture_active()) return false;
    const bool capturing_step = state_capture_active();
    if (!capturing_step && construction_target_backend(var) == BackendId::Rocm) {
        if (keep_graph) return false;
        async_exec_wait();
        if (!runtime_flag_no_grad() || graph_capture_active() || state_capture_active() || keep_graph
                || async_exec_inflight.load(std::memory_order_acquire)) return false;
    }
    auto* root = is_view() ? view->base : this;
    if (!root || (view && !view->physical_storage)) return false;
    for (auto* sibling = root->views; sibling; sibling = sibling->next)
        if (!sibling->physical_storage) return false;
    auto* target = var;
    auto* source = values->var;
    const int rank = target->shape.size();
    const int count = indices.size();
    const auto dtype = target->dtype();
    const auto target_backend = construction_target_backend(target);
    const bool hip_slice = target_backend == BackendId::Rocm;
    const bool single_axis = (count == 1 && axes.size() == 1 && axes[0] > 0);
    if (hip_slice && !capturing_step && keep_graph) return false;
    if (rank <= 0 || rank > 16 || count <= 0 || count > rank || count != axes.size() || axes[0] < 0 || axes[0] >= rank
            || (hip_slice ? count != 1 : (!single_axis && axes[0] != 0))
            || (dtype != ns_float32 && dtype != ns_bfloat16 && dtype != ns_float16)
            || source->dtype() != dtype
            || !source->is_contiguous() || source->shape.size() != rank - count + 1
            || (target_backend != BackendId::Cuda && target_backend != BackendId::Rocm
                && target_backend != BackendId::Acl)
            || construction_target_backend(source) != target_backend
            || ((hip_slice || target_backend == BackendId::Cuda) && source->device_id != target->device_id)) return false;
    if (hip_slice && (target->num <= 0
            || axes[0] < 0 || axes[0] >= rank
            || (!capturing_step && (!target->is_finished() || !target->mem_ptr || target->flag(VarFlags::_kept))))) return false;
    if (target_backend == BackendId::Acl
            && (count != 1 || root != this || !target->is_contiguous()
                || target->storage_offset_bytes != 0))
        return false;

    auto canonical_locked = [](Var* value) {
        while (value->share_src) value = value->share_src;
        return value;
    };
    Var* allocation = nullptr;
    bool write_through_window = false;
    {
        std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
        if (async_exec_inflight.load(std::memory_order_acquire) != 0)
            ring_lock.lock();
        allocation = canonical_locked(root->var);
        if (hip_slice) {
            if (!allocation->mem_ptr) return false;
            if (!allocation->allocator || !allocation->allocator->can_share()
                    || allocation_device(allocation->allocator).backend != BackendId::Rocm
                    || allocation_device(allocation->allocator).index != target->device_id)
                return false;
            if (!capturing_step) {
                if (allocation->flag(VarFlags::_kept)) return false;
                if (allocation != target && allocation->input()
                        && !allocation->input()->saved_storage_versions.empty())
                    return false;
                const auto target_ver = target->peek_storage_version();
                const auto root_alias_ver = root->var->autograd_alias
                    ? root->var->autograd_alias->version : nullptr;
                if (!ring_lock.owns_lock())
                    ring_lock.lock();
                for (Var* peer = allocation->share_next;
                     peer && peer != allocation;
                     peer = peer->share_next) {
                    if (peer->flag(VarFlags::_kept)
                            || peer->peek_storage_version() != target_ver
                            || (peer->autograd_alias
                                && peer->autograd_alias->version != root_alias_ver))
                        return false;
                }
            }
        } else if (!allocation->mem_ptr) {
            // Outside step capture, allow writing directly into a freshly created,
            // unaliased, unread tensor (e.g. StaticCache prefill into torch.zeros)
            // by stopping fusion on the fresh producer so its buffer materializes
            // before IndexedStorageWriteOp writes in place.
            if (capturing_step || root != this || root->view || root->views
                    || allocation != root->var || allocation->share_src || allocation->share_next
                    || allocation->liveness.forward.count() != 1
                    || !allocation->_outputs.empty()
                    || allocation->flag(VarFlags::_kept))
                return false;
            Op* prod = allocation->input();
            if (!prod || !prod->saved_storage_versions.empty()) return false;
            const bool fresh_prod = prod->is_op(op_ids::broadcast_to())
                || prod->is_op(op_ids::empty())
                || prod->is_op(op_ids::array());
            if (!fresh_prod) return false;
        } else if (!capturing_step) {
            if (allocation->flag(VarFlags::_kept)) return false;
            if (allocation->share_next) {
                // A materialized physical window observes this allocation and
                // both version counters directly. An arbitrary shared tensor
                // may instead own a pending read or a different version.
                if (target_backend != BackendId::Cuda || root != this || keep_graph
                        || allocation != root->var
                        || !allocation->autograd_alias || !allocation->is_finished())
                    return false;
                const auto version = allocation->peek_storage_version();
                if (!version) return false;
                if (!ring_lock.owns_lock())
                    ring_lock.lock();
                for (Var* peer = allocation->share_next;
                     peer && peer != allocation;
                     peer = peer->share_next) {
                    if (!peer->autograd_alias || !peer->autograd_alias->physical_window
                            || peer->autograd_alias->version != allocation->autograd_alias->version
                            || peer->peek_storage_version() != version || peer->flag(VarFlags::_kept)
                            || !peer->is_finished() || peer->input() || !peer->_outputs.empty())
                        return false;
                }
                // Pending storage views (e.g. eager_storage_views=0 permute/slice)
                // set `share_src` without joining `share_next` until materialization.
                // Reject any pending storage-sharing output on `allocation`.
                for (Op* reader : allocation->outputs()) {
                    if (reader->is_storage_view())
                        return false;
                    for (Var* out : reader->outputs()) {
                        if (out && !out->is_finished() && canonical_locked(out) == allocation)
                            return false;
                    }
                }
                write_through_window = true;
            }
            if (allocation->input() && !allocation->input()->saved_storage_versions.empty())
                return false;
            for (Op* reader : allocation->outputs())
                if (!reader->saved_storage_versions.empty()) return false;
        }
    }
    auto may_alias = [&](Var* value) {
        Var* cur = value;
        for (int hop = 0; hop < 8 && cur; ++hop) {
            Var* root_value = nullptr;
            {
                std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
                if (async_exec_inflight.load(std::memory_order_acquire) != 0)
                    ring_lock.lock();
                root_value = canonical_locked(cur);
                if (root_value == allocation) return true;
                if (cur->share_next) {
                    for (Var* p = cur->share_next; p && p != cur; p = p->share_next)
                        if (p == allocation) return true;
                }
                if (hip_slice && root_value->share_next) {
                    for (Var* p = root_value->share_next; p && p != root_value; p = p->share_next)
                        if (p == allocation) return true;
                }
                if (hip_slice && !cur->mem_ptr && root_value->mem_ptr && allocation->mem_ptr) {
                    const uintptr_t start = reinterpret_cast<uintptr_t>(allocation->mem_ptr);
                    const uintptr_t other = reinterpret_cast<uintptr_t>(root_value->mem_ptr);
                    if (other < start + allocation->storage_span_bytes()
                            && other + root_value->storage_span_bytes() > start) return true;
                }
                if (cur->mem_ptr && allocation->mem_ptr) {
                    const uintptr_t begin = reinterpret_cast<uintptr_t>(allocation->mem_ptr);
                    const uintptr_t end = begin + allocation->storage_span_bytes();
                    const uintptr_t candidate = reinterpret_cast<uintptr_t>(cur->mem_ptr);
                    return candidate < end && candidate + cur->storage_span_bytes() > begin;
                }
            }
            auto* producer = (hip_slice ? root_value : cur)->input();
            if (!producer) return false;
            if (producer->is_op(op_ids::getitem()) || producer->is_op(op_ids::setitem())) return true;
            if (producer->is_storage_view()) {
                if (hip_slice || producer->_inputs.empty()) return true;
                cur = producer->input(0);
                continue;
            }
            return false;
        }
        return true;
    };
    if (may_alias(source)) return false;
    const int64 rows = indices[0]->var->num;
    const int64 src_rows = (hip_slice || single_axis) ? source->shape[axes[0]] : source->shape[0];
    if (!rows || src_rows != rows || !source->num) return false;
    bool indexed[16]{};
    vector<Var*> native_indices;
    native_indices.reserve(count);
    for (int i = 0; i < count; ++i) {
        const int axis = axes[i];
        auto* index = indices[i]->var;
        if (axis < 0 || axis >= rank || (i && axes[i-1] >= axis)
                || index->shape.size() != 1 || index->num != rows || !index->is_contiguous()
                || (index->dtype() != ns_int32 && index->dtype() != ns_int64)
                || construction_target_backend(index) != target_backend
                || ((hip_slice || target_backend == BackendId::Cuda) && index->device_id != target->device_id)
                || may_alias(index)) return false;
        indexed[axis] = true;
        native_indices.push_back(index);
    }
    std::pair<int64, int64> layout[16];
    int nlayout = 0;
    int dimension = 1;
    for (int i = 0; i < rank; ++i) {
        const int64 stride = target->storage_stride(i);
        const int src_dim = (hip_slice || single_axis) ? i : dimension;
        if (stride < 0 || (!indexed[i] && source->shape[src_dim] != target->shape[i])) return false;
        if (!indexed[i]) ++dimension;
        if (target->shape[i] > 1) layout[nlayout++] = {stride, target->shape[i]};
    }
    std::sort(layout, layout + nlayout);
    int64 extent = 1;
    for (int i = 0; i < nlayout; ++i) {
        const auto& item = layout[i];
        if (item.first < extent || item.first > INT64_MAX / item.second) return false;
        extent = item.first * item.second;
    }
    check_inplace_autograd();
    if (hip_slice && !capturing_step
            && PREDICT_BRANCH_NOT_TAKEN(may_have_saved_storage_readers(allocation))) {
        auto readers = saved_storage_readers({allocation});
        if (!readers.empty()) {
            materialize_step_values(readers, false);
            if (!allocation->mem_ptr) return false;
        }
    }
    if (!allocation->mem_ptr)
        allocation->set_flag(VarFlags::_stop_fuse, 1);
    static auto make_store = op_constructor<VarPtr, Var*, Var*, Var*, vector<Var*>&&, NanoVector, bool>(
        "indexed_storage_write");
    if (hip_slice || (target_backend == BackendId::Cuda && autograd_policy.stop_outputs_when_inputs_stopped)) {
        root->ensure_autograd_alias();
        if (root != this) ensure_autograd_alias();
    }
    auto updated = make_store(root->var, target, source, move(native_indices), axes, strict_bounds);
    if ((hip_slice && !capturing_step) || write_through_window) {
        // Submit the store while the caller still owns the result. In eager
        // mode callers may discard the target holder immediately and retain
        // only a view that shares its allocation.
        VarHolder store(move(updated));
        store.sync(false, false);
    } else {
        *root = move(updated);
    }
    return true;
}

bool VarHolder::try_index_copy_inplace(int64 dim, VarHolder* index, VarHolder* source) {
    if (!index || !source || var->is_meta || index->var->is_meta || source->var->is_meta)
        return false;
    if (!runtime_flag_no_grad() || graph_capture_active())
        return false;
    Var* target = var;
    const int rank = static_cast<int>(target->shape.size());
    if (rank <= 0 || rank > 16 || dim < -rank || dim >= rank)
        return false;
    const int axis = static_cast<int>(dim < 0 ? dim + rank : dim);
    Var* src_v = source->var;
    Var* idx_v = index->var;
    const int idx_rank = static_cast<int>(idx_v->shape.size());
    const int64 rows = idx_v->num;
    USER_CHECK(idx_rank <= 1) << "index_copy_ expects a scalar or vector index";
    USER_CHECK(static_cast<int>(src_v->shape.size()) == rank)
        << "index_copy_ source and destination must have the same rank";
    USER_CHECK(src_v->shape[axis] == rows)
        << "index_copy_ source length along dim must match the number of indices";
    for (int d = 0; d < rank; ++d) {
        USER_CHECK(d == axis || src_v->shape[d] == target->shape[d])
            << "index_copy_ source and destination must have the same slice shape";
    }
    if (construction_target_backend(target) != BackendId::Cuda)
        return false;
    const auto dtype = target->dtype();
    if ((dtype != ns_float32 && dtype != ns_bfloat16 && dtype != ns_float16)
            || src_v->dtype() != dtype)
        return false;
    const auto idx_dtype = idx_v->dtype();
    if (idx_dtype != ns_int32 && idx_dtype != ns_int64)
        return false;
    if (construction_target_backend(src_v) != BackendId::Cuda
            || construction_target_backend(idx_v) != BackendId::Cuda)
        return false;
    if (target->num <= 0 || rows <= 0 || src_v->num <= 0)
        return false;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    // Direct eager CUDA launch when all operands are finished, contiguous
    // (source/index), unaliased on the same CUDA device, with no pending readers,
    // step capture, or inflight async work. Avoids O(N^2) lazy write chains.
    if (!state_capture_active() && !keep_graph && !check_graph
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && !profiler_enable
            && !is_view() && !views
            && target->is_finished() && target->mem_ptr && target->is_contiguous()
            && src_v->is_finished() && src_v->mem_ptr && src_v->is_contiguous()
            && idx_v->is_finished() && idx_v->mem_ptr && idx_v->is_contiguous()
            && target->allocator && target->allocator->is_cuda()
            && src_v->allocator && src_v->allocator->is_cuda()
            && idx_v->allocator && idx_v->allocator->is_cuda()
            && target->allocator->device() == src_v->allocator->device()
            && target->allocator->device() == idx_v->allocator->device()
            && !target->flag(VarFlags::_kept) && !target->flag(VarFlags::_is_swapped)
            && !target->flag(VarFlags::_execution_failed)
            && !src_v->flag(VarFlags::_kept) && !src_v->flag(VarFlags::_is_swapped)
            && !src_v->flag(VarFlags::_execution_failed)
            && !idx_v->flag(VarFlags::_kept) && !idx_v->flag(VarFlags::_is_swapped)
            && !idx_v->flag(VarFlags::_execution_failed)
            && target->allocator->device() >= 0 && target->allocator->device() < 64
            && (!target->input() || target->input()->saved_storage_versions.empty())
            && !may_have_saved_storage_readers(target)
            && backend_ops(BackendId::Cuda).indexed_storage_write != nullptr) {
        TryExecutorEntryScope entry;
        // mem_ptr already includes the view offset. All three operands
        // are dense, so their spans are exactly size bytes.
        auto disjoint = [target](const Var* v) {
            const auto a = reinterpret_cast<uintptr_t>(target->mem_ptr);
            const auto b = reinterpret_cast<uintptr_t>(v->mem_ptr);
            return a < b ? b - a >= uintptr_t(target->size) : a - b >= uintptr_t(v->size);
        };
        if (entry.owns && disjoint(src_v) && disjoint(idx_v)) {
            IndexedStorageLayout layout{};
            layout.rank = rank;
            layout.nindex = 1;
            layout.strict_bounds = true;
            layout.count = src_v->num;
            layout.src_axis = axis;
            layout.dst_contig = 1;
            int64 stride = 1;
            for (int d = rank - 1; d >= 0; --d) {
                layout.shape[d] = target->shape[d];
                layout.stride[d] = stride;
                stride *= target->shape[d];
            }
            int64 outer = 1, inner = 1;
            for (int d = 0; d < axis; ++d) outer *= target->shape[d];
            for (int d = axis + 1; d < rank; ++d) inner *= target->shape[d];
            layout.outer_size = outer;
            layout.inner_size = inner;
            layout.index_rows = rows;
            layout.axes[0] = axis;
            layout.indices[0] = idx_v->mem_ptr;
            layout.is64[0] = (idx_dtype == ns_int64) ? 1 : 0;
            check_inplace_autograd();
            const int dev = target->allocator->device();
            const Device device{BackendId::Cuda, dev};
            const uint64 dev_mask = 1ull << dev;
            struct DirectWriteStreamGuard {
                uint64 devices;
                explicit DirectWriteStreamGuard(uint64 devs) : devices(devs) {
                    backend_compute_stream_acquire();
                }
                void release() {
                    const auto mask = devices;
                    devices = 0;
                    backend_compute_stream_release(mask);
                }
                ~DirectWriteStreamGuard() {
                    if (devices) {
                        // Preserve the original exception during unwinding.
                        try { release(); } catch (...) {}
                    }
                }
            } stream_guard(dev_mask);
            StepTraceDirectOpScope write_trace("indexed_storage_write", dev, src_v->size);
            record_inplace_write();
            record_active_launch(backend_stream(device, BackendStreamKind::Compute));
            publish_outstanding_accelerator_devices(dev_mask);
            CHECK(backend_indexed_storage_write(
                target->ptr<void>(), src_v->ptr<void>(), device,
                static_cast<size_t>(target->dsize()), layout, device_index_fault()));
            stream_guard.release();
            return true;
        }
    }
#endif

    unique_ptr<VarHolder> src_owned;
    VarHolder* src_arg = source;
    if (!src_v->is_contiguous()) {
        src_owned.reset(new VarHolder(contiguous_storage(src_v)));
        src_arg = src_owned.get();
    }
    unique_ptr<VarHolder> idx_owned;
    VarHolder* idx_arg = index;
    if (idx_rank == 0) {
        VarPtr flat = make_storage_reshape(idx_v, NanoVector({1}));
        if (!flat->is_contiguous()) flat = contiguous_storage(flat.ptr);
        idx_owned.reset(new VarHolder(move(flat)));
        idx_arg = idx_owned.get();
    } else if (!idx_v->is_contiguous()) {
        idx_owned.reset(new VarHolder(contiguous_storage(idx_v)));
        idx_arg = idx_owned.get();
    }
    return try_indexed_storage_write(src_arg, vector<VarHolder*>{idx_arg}, NanoVector({axis}), true);
}

bool VarHolder::try_slice_fill_write(NanoVector starts, NanoVector lens,
        NanoVector steps, float64 fill_val) {
    Var* target = var;
    bool grad_free = runtime_flag_no_grad()
        || target->is_stop_grad()
        || target->flag(VarFlags::_requires_grad_disabled);
    if (!grad_free || graph_capture_active() || is_view() || views || target->share_next)
        return false;
    if (!has_op("fast_slice_fill")) return false;
    const bool capturing_step = state_capture_active();
    const int rank = (int)target->shape.size();
    const auto dtype = target->dtype();
    if (rank < 1 || rank > 8 || (int)starts.size() != rank
            || (int)lens.size() != rank || (int)steps.size() != rank
            || !target->is_contiguous()
            || construction_target_backend(target) != BackendId::Cuda)
        return false;
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16
            && dtype != ns_int32 && dtype != ns_int64 && dtype != ns_bool)
        return false;
    for (int d = 0; d < rank; ++d) {
        if (steps[d] < 1 || lens[d] < 0) return false;
        if (lens[d] > 0) {
            int64 last = starts[d] + (lens[d] - 1) * steps[d];
            if (starts[d] < 0 || last >= target->shape[d]) return false;
        }
    }
    auto canonical = [](Var* value) {
        while (value->share_src) value = value->share_src;
        return value;
    };
    Var* allocation = canonical(target);
    if (!allocation->mem_ptr) {
        // Allow writing directly into a freshly created, unaliased tensor
        // (including inside StepCapture, e.g. Swin img_mask = torch.zeros(...))
        // and chaining subsequent fast_slice_fill writes on the same buffer.
        if (target->share_next || target->liveness.forward.count() != 1
                || target->flag(VarFlags::_kept) || !target->_outputs.empty())
            return false;
        static OpId fsf_id = get_op_id("fast_slice_fill");
        static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
        Var* cur = target;
        while (cur != allocation) {
            Op* op = cur->input();
            const bool is_chain_op = op && (op->is_op(fsf_id)
                || (has_op("clone") && op->is_op(clone_id)));
            if (!is_chain_op || op->_inputs.empty())
                return false;
            Var* prev = op->inputs().front();
            if (cur->share_src != prev || prev->share_next
                    || prev->flag(VarFlags::_kept)
                    || prev->liveness.forward.count() != 0
                    || prev->_outputs.size() != 1)
                return false;
            cur = prev;
        }
        Op* prod = allocation->input();
        if (!prod || !prod->saved_storage_versions.empty()) return false;
        const bool fresh_prod = prod->is_op(op_ids::broadcast_to())
            || prod->is_op(op_ids::empty())
            || prod->is_op(op_ids::array())
            || (has_op("clone") && prod->is_op(clone_id));
        if (!fresh_prod) return false;
    } else if (!capturing_step) {
        if (allocation->share_next || allocation->flag(VarFlags::_kept)) return false;
        if (allocation->input() && !allocation->input()->saved_storage_versions.empty())
            return false;
        for (Op* reader : allocation->outputs())
            if (!reader->saved_storage_versions.empty()) return false;
    }
    check_inplace_autograd();
    record_inplace_write();
    if (!allocation->mem_ptr)
        allocation->set_flag(VarFlags::_stop_fuse, 1);
    static auto make_fill = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, float64, bool>(
        "fast_slice_fill");
    auto updated = make_fill(target, starts, lens, steps, fill_val, true);
    *this = move(updated);
    return true;
}

EXTERN_LIB list<VarPtr> fetcher;
EXTERN_LIB list<VarPtr> fetcher_to_free;

VarHolder* VarHolder::_update(VarHolder* v, bool logical_write) {
    if (var->is_meta != v->var->is_meta && metadata_write(this, v)) return this;
    if (!logical_write && var->is_meta) {
        USER_CHECK(var->shape == v->var->shape && var->dtype() == v->var->dtype())
            << "Meta data replacement requires matching metadata";
        return this;
    }
    if (!logical_write) {
        ExecutorEntryScope entry;
        // Finish readers of the old storage before replacing it. The Var and
        // its producer remain the same: recorded consumers and saved backward
        // inputs still refer to this tensor, including on a nonleaf tensor.
        // A detached storage owner also pins the RHS for self/overlap cases.
        auto replacement = materialized_storage_alias(v->var);
        const bool is_unbacked_empty_rhs = !replacement
            && v->var->num == 0 && v->var->storage_span_bytes() == 0
            && v->var->is_finished() && v->var->allocator
            && v->var->storage_offset_bytes == 0
            && v->var->storage_capacity_bytes <= 0
            && !v->var->share_src && !v->var->share_next && !v->view
            && !v->var->flag(VarFlags::_kept) && !v->var->flag(VarFlags::_execution_failed)
            && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0;
        if (is_unbacked_empty_rhs) {
            VarPtr empty_rep(v->var->shape, v->var->dtype());
            empty_rep->storage_strides = v->var->storage_strides;
            empty_rep->storage_offset_bytes = 0;
            empty_rep->storage_capacity_bytes = 0;
            empty_rep->mem_ptr = nullptr;
            empty_rep->allocation = 0;
            empty_rep->allocator = v->var->allocator;
            empty_rep->placement = v->var->placement;
            empty_rep->device_id = v->var->device_id;
            empty_rep->set_flag(VarFlags::_stop_fuse, 1);
            empty_rep->set_stop_grad();
            empty_rep->finish_pending_liveness();
            replacement = std::move(empty_rep);
        }
        const bool replacement_ready = static_cast<bool>(replacement);
        if (!replacement) replacement = jittor::detach(v->var);
        bool skip_sync = false;
        if (replacement_ready && !check_graph && !keep_graph
                && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && fetcher.empty() && fetcher_to_free.empty()
                && var->is_finished() && !var->share_src && !var->capture_owners
                && !var->flag(VarFlags::_kept) && !var->flag(VarFlags::_execution_failed)) {
            bool has_pending_reader = false;
            for (Op* consumer : var->_outputs) {
                if (!consumer->is_finished()) {
                    has_pending_reader = true;
                    break;
                }
            }
            skip_sync = !has_pending_reader;
        }
        if (!skip_sync) {
            sync_all(false);
            runtime_executor().run_sync({var, replacement.ptr}, false, false);
        }
        // Existing views retain their old allocation. Retain this tensor's
        // view provenance for autograd guards, but detach its writeback owner.
        if (view) unlink_view_owner(view);
        orphan_views();
        if (var->shape != replacement->shape && !var->recorded_gradient_shape) {
            bool recorded = backward_grad_fn(var) != nullptr;
            for (Op* consumer : var->outputs())
                recorded = recorded || (!consumer->is_stop_grad()
                    && !is_requires_grad_disabled_edge(var, consumer));
            if (recorded)
                var->recorded_gradient_shape = std::make_shared<const NanoVector>(var->shape);
        }
        if (var->allocator) free_var_mem(var);
        var->dtype() = replacement->dtype();
        var->set_shape(replacement->shape);
        var->storage_strides = replacement->storage_strides;
        var->device_id = replacement->device_id;
        var->placement = replacement->placement;
        auto version = var->storage_version_token();
        if (is_unbacked_empty_rhs) {
            var->storage_offset_bytes = 0;
            var->storage_capacity_bytes = 0;
            var->set_storage_version(move(version));
            CHECK(var->alloc(replacement->allocator));
        } else {
            var->share_with(replacement.ptr);
            var->set_storage_version(move(version));
            CHECK(var->alloc(replacement->allocator));
        }
        scalar_read_storage_epoch.fetch_add(1, std::memory_order_relaxed);
        return this;
    }
    // Python in-place wrappers call `_update` directly. A view must write the
    // replacement through its root instead of rebinding only the view holder.
    if (is_view()) {
        // A previously frozen destination can acquire an RHS autograd edge.
        // Preserve that edge through both the base rebind and its view refresh
        // instead of copying the destination's old stopped policy onto it.
        if (autograd_policy.preserve_requires_grad_on_assignment
                && !get_requires_grad() && v->get_requires_grad()) {
            return assign_impl(v, false);
        }
        return assign(v);
    }
    check_inplace_autograd();
    if (views && replaces_copy_destination(var, v->var))
        orphan_views();
    record_inplace_write();
    v->var->autograd_alias = var->autograd_alias;
    if (var->grad_hook && jittor::is_backward_leaf(var)) v->var->grad_hook = var->grad_hook;
    if (var->flag(VarFlags::_placement_published))
        v->var->set_flag(VarFlags::_placement_published);
    nograd_root_origin.reset();
    hook_origin.reset();
    deferred_hook_origin.reset();
    note_rebind(this);
    drop_capture_record(this);
    const bool owned = var_holder_prev != nullptr;
    release_holder();
    v->var->own_both_liveness();
    var->release_both_liveness();
    var = v->var;
    if (owned) own_holder();
    track_pending();
    var->set_flag(VarFlags::_out_hint);
    refresh_transpose_views();
    return this;
}


static void sync_holders_span(
        VarHolder* const* vh_data, size_t vh_size, bool device_sync, bool weak_sync);

VarHolder* VarHolder::sync(bool device_sync, bool weak_sync) {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    check_backward_storage_read(var);
    VarHolder* self = this;
    sync_holders_span(&self, 1, device_sync, weak_sync);
    return this;
}

#ifdef HAS_ACCELERATOR
// Materialise a host copy of a Var's value without rebinding the Var itself.
//
// A read used to call `migrate_to_cpu`, which replaced the Var's storage with
// a host block. The next device operation then had to copy it back -- measured
// at 20x the cost of the same operation on a tensor that was never read, with
// both copies live in between. A read is a query: it hands the
// caller bytes, it does not move the tensor. So copy into a buffer the
// returned ArrayArgs owns and leave `var->mem_ptr` where it is.
//
// `save_mem` is the exception: there the point of a read is to let go of the
// device allocation, so it keeps the migrating path. Managed memory is read
// in place because the host can address it -- also what the old path did.
static bool host_copy_without_migration(Var* var, ArrayArgs& result) {
    if (save_mem || use_cuda_managed_allocator || !var->mem_ptr
            || !var->allocator || !var->allocator->is_cuda())
        return false;
    // The full storage span: `ArrayArgs` carries `storage_strides`, and the
    // converter indexes the buffer with them, so a view needs its gap bytes
    // too. For a contiguous Var this is exactly its byte size.
    auto bytes = var->storage_span_bytes();
    result.buffer.reset(new char[bytes]);
    if (bytes)
        // A host destination is readable when backend_copy returns, so this
        // is the same blocking device-to-host transfer migrate_to_cpu issued.
        backend_copy(result.buffer.get(), allocation_device(cpu_allocator),
                     var->mem_ptr, allocation_device(var->allocator), bytes);
    result.ptr = result.buffer.get();
    return true;
}
#endif

ArrayArgs VarHolder::fetch_sync() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    var->require_storage("numpy/fetch");
    check_backward_storage_read(var);
    note_readback();
    // Ordinary host reads also flush the pending backlog.
    return read_array(true);
}

ArrayArgs VarHolder::read_array(bool weak_sync) {
    ArrayArgs result;
    // A host-resident value is read in place: no sync, no GIL release, so the
    // holder cannot change before the bytes are copied.
    if (host_value_ready(var)) {
        Var* target = var;
        result.shape = target->shape;
        result.dtype = target->dtype();
        result.storage_strides = target->storage_strides;
        result.ptr = target->mem_ptr;
        return result;
    }
    // Read the holder only after the entry lock is held: the wait may release
    // the GIL, and the Var pinned below is the one this read then copies.
    ExecutorEntryScope entry;
    graph_check();
    {
        ReadSnapshot snapshot(var);
        Var* target = snapshot.var;
        sync_owned_vars({target}, readback_waits_for_devices(), weak_sync);
        target->set_flag(VarFlags::_execution_failed, 0);
        result.shape = target->shape;
        result.dtype = target->dtype();
        result.storage_strides = target->storage_strides;
        #ifdef HAS_ACCELERATOR
        if (!host_copy_without_migration(target, result))
        #endif
        {
            if (save_mem || _HAS_ACCELERATOR)
                migrate_to_cpu(target, runtime_executor().allocator);
            // If another thread rebound this holder while waiting, `snapshot`
            // may be the last owner of `target->mem_ptr`; copy into the
            // returned ArrayArgs buffer before `snapshot` releases it.
            if (target != var && target->mem_ptr && target->size > 0) {
                auto bytes = target->storage_span_bytes();
                result.buffer.reset(new char[bytes]);
                std::memcpy(result.buffer.get(), target->mem_ptr, bytes);
                result.ptr = result.buffer.get();
            } else {
                result.ptr = target->mem_ptr;
            }
        }
    }
    graph_check();
    return result;
}

inline static void cast_item_data(ItemData& data) {
    // The conversion and the dtype rewrite must stay in the same branch: the
    // bfloat16 arm used to be compiled out on ROCm while `dtype = ns_float32`
    // sat outside the #ifndef, so a ROCm bf16 scalar was handed to Python as
    // the raw bit pattern reinterpreted as float32.
    if (data.dtype == ns_float16) {
        auto* fp16 = (float16*)&data;
        float32 value = float32(fp16[0]);
        auto* fp32 = (float32*)&data;
        fp32[0] = value;
        data.dtype = ns_float32;
    } else if (data.dtype == ns_bfloat16) {
        #ifndef IS_ROCM
        auto* bf16 = (bfloat16*)&data;
        float32 value = float32(bf16[0]);
        #else
        // ROCm has no host-side bfloat16 -> float32 conversion operator, but
        // bfloat16 is the high half of a float32: widening is an exact
        // 16-bit shift of the bit pattern.
        uint32 bits = uint32(*(uint16*)&data) << 16;
        float32 value;
        std::memcpy(&value, &bits, sizeof(value));
        #endif
        auto* fp32 = (float32*)&data;
        fp32[0] = value;
        data.dtype = ns_float32;
    }
}

ItemData VarHolder::item() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    var->require_storage("item");
    note_readback();
    return read_item(true);
}

ItemData VarHolder::item_without_migration() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_conj_in_view()))
        refresh_conj_if_stale();
    var->require_storage("item");
    note_readback();
    return read_item(false);
}

vector<uint64> VarHolder::step_guarded_storage_version() {
    if (!var->is_finished() || !var->mem_ptr || !var->allocator
            || dynamic_cast<ForeignAllocator*>(var->allocator)) return {};
    return host_cache_version();
}

// Return true iff `root` is a chain of basic unit-step non-reduction SetitemOps
// that provably overwrites 100% of an unallocated, un-finished EmptyOp along a
// single axis (the standard graph emitted by jt.concat / torch.cat / jt.stack).
// Every non-base value input written into the slices is appended to `extra_inputs`
// so the caller validates all written sources for purity; partial or uninitialized
// EmptyOps return false and remain rejected.
static bool setitem_chain_fully_covers_empty(Var* root, int64 epoch,
                                             vector<Var*>& extra_inputs,
                                             size_t max_hops,
                                             size_t& traversed_extra_nodes) {
    const auto& shape = root->shape;
    const int rank = static_cast<int>(shape.size());
    if (rank <= 0) return false;
    for (int d = 0; d < rank; ++d) {
        if (shape[d] <= 0) return false;
    }
    int cat_dim = -1;
    bool full_overwrite = false;
    vector<std::pair<int64, int64>> intervals;
    vector<Var*> values;
    Var* cur = root;
    for (size_t hop = 0; hop < max_hops; ++hop) {
        if (!cur || cur->id <= epoch || cur->is_finished() || cur->mem_ptr
                || cur->share_next || cur->share_src)
            return false;
        auto ver = cur->peek_storage_version();
        if (ver && ver->externally_visible.load(std::memory_order_relaxed))
            return false;
        Op* op = cur->input();
        if (!op || op->flag(OpFlags::_manual_device)) return false;
        if (op->is_op(op_ids::empty())) {
            if (!full_overwrite) {
                if (intervals.empty() || cat_dim < 0) return false;
                std::sort(intervals.begin(), intervals.end());
                int64 covered = 0;
                for (const auto& iv : intervals) {
                    if (iv.first > covered) return false;
                    if (iv.second > covered) covered = iv.second;
                }
                if (covered < shape[cat_dim]) return false;
            }
            extra_inputs.insert(extra_inputs.end(), values.begin(), values.end());
            traversed_extra_nodes = hop;
            return true;
        }
        if (!op->is_op(op_ids::setitem()) || op->inputs().size() == 0)
            return false;
        auto* sop = static_cast<SetitemOp*>(op);
        if (sop->op != ns_void || sop->pending_dynamic_infer || cur->shape != shape)
            return false;
        const VarSlices& vs = sop->raw_vs;
        if (vs.n > rank) return false;
        int narrowed = -1;
        int64 b_dim = 0, e_dim = 0;
        for (int i = 0; i < vs.n; ++i) {
            const auto& s = vs.slices[i];
            const int64 dim_size = shape[i];
            int64 b = 0, e = dim_size;
            if (s.is_int()) {
                int64 v = s.i < 0 ? s.i + dim_size : s.i;
                if (v < 0 || v >= dim_size) return false;
                b = v;
                e = v + 1;
            } else if (s.is_slice()) {
                const auto& sl = s.slice;
                if (!(sl.mask & 4) && sl.step != 1) return false;
                b = (sl.mask & 1) ? 0 : sl.start;
                e = (sl.mask & 2) ? dim_size : sl.stop;
                if (b < 0) b += dim_size;
                if (e < 0) e += dim_size;
                b = std::max<int64>(0, std::min(b, dim_size));
                e = std::max<int64>(0, std::min(e, dim_size));
                if (e < b) e = b;
            } else {
                return false;
            }
            if (b != 0 || e != dim_size) {
                if (narrowed != -1) return false;
                narrowed = i;
                b_dim = b;
                e_dim = e;
            }
        }
        if (narrowed == -1) {
            full_overwrite = true;
        } else if (!full_overwrite) {
            if (cat_dim >= 0 && cat_dim != narrowed) return false;
            cat_dim = narrowed;
            if (e_dim > b_dim) intervals.emplace_back(b_dim, e_dim);
        }
        bool first = true;
        for (auto* inp : op->inputs()) {
            if (first) {
                first = false;
                continue;
            }
            values.push_back(inp);
        }
        cur = op->inputs().front();
    }
    return false;
}

// Keep the executor entry lock held across validation and the read.
static PyObject* collect_step_readback_guards(Var* var, int64 epoch,
                                             size_t max_nodes, int64 max_elements,
                                             int64 exposed_bytes = 0) {
    std::unordered_set<Var*> seen;
    size_t helper_visited = 0;
    vector<Var*> stack{var};
    PyObjHolder guards(PyList_New(0));
    if (!guards.obj) return nullptr;
    static const std::unordered_set<string> pure_ops{
        "array", "unary", "binary", "ternary", "broadcast_to", "reduce",
        "reindex", "reshape", "transpose", "getitem", "index", "clone",
        "copy", "where", "contiguous", "concat", "mapped_concat",
        "cub_cumsum", "cub_where", "rocprim_cumsum", "fuse_transpose",
        "fast_cat2", "fast_cat_n", "fast_scan", "fast_shape",
        "fast_unary_ext", "fast_binary_ext", "fast_masked_fill",
        "fast_repeat", "fast_gather", "fast_reduce_ext", "fast_arg_reduce",
        "fast_count_nonzero", "fast_cumminmax",
    };
    while (!stack.empty()) {
        auto* value = stack.back();
        stack.pop_back();
        if (!seen.insert(value).second) continue;
        if (seen.size() + helper_visited > max_nodes || value->num < 0 || value->num > max_elements)
            Py_RETURN_NONE;
        if (value->id <= epoch) {
            if (!value->is_finished() || !value->mem_ptr) Py_RETURN_NONE;
            auto* owner = value->holder;
            if (!owner || owner->var != value || !owner->python_owner) {
                owner = nullptr;
                if (auto* head = value->holder) {
                    auto* candidate = head;
                    do {
                        if (candidate->var == value && candidate->python_owner) {
                            owner = candidate;
                            break;
                        }
                        candidate = candidate->var_holder_next;
                    } while (candidate && candidate != head);
                }
                if (!owner) Py_RETURN_NONE;
            }
            auto version = owner->step_guarded_storage_version();
            Py_INCREF(owner->python_owner);
            PyObjHolder source(owner->python_owner);
            PyObjHolder snapshot;
            if (version.empty()) {
                // An exported device pointer can change bytes without bumping
                // the version. Small integral metadata leaves can instead be
                // checked by value before every replay.
                if (exposed_bytes <= 0 || value->size > exposed_bytes || !value->is_contiguous()
                        || !(value->dtype().is_int() || value->dtype().is_bool())
                        || !value->allocator || dynamic_cast<ForeignAllocator*>(value->allocator))
                    Py_RETURN_NONE;
                const auto backend = allocation_device(value->allocator).backend;
                if (backend != BackendId::Cuda && backend != BackendId::Rocm) Py_RETURN_NONE;
                version = owner->saved_storage_version();
                const int64 size = value->size;
                auto array = owner->read_array(false);
                PyObject* bytes = PyBytes_FromStringAndSize(static_cast<const char*>(array.ptr), size);
                if (!bytes) return nullptr;
                snapshot.assign(bytes);
                exposed_bytes -= size;
            }
            PyObjHolder version_obj(to_py_object(std::move(version)));
            if (!version_obj.obj) return nullptr;
            PyObjHolder guard(PyTuple_Pack(3, source.obj, version_obj.obj,
                                         snapshot.obj ? snapshot.obj : Py_None));
            if (!guard.obj || PyList_Append(guards.obj, guard.obj) < 0) return nullptr;
            continue;
        }
        auto* op = value->input();
        if (!op || op->flag(OpFlags::_manual_device)) Py_RETURN_NONE;
        // A lazy in-place spelling can rebind an unallocated temporary to a
        // fresh producer and advance the version before it has any storage.
        // Once allocated, retain the version check because a write can
        // change the bytes without changing the producer.
        auto version = value->peek_storage_version();
        if (version && (version->externally_visible.load(std::memory_order_relaxed)
                        || ((value->is_finished() || value->mem_ptr)
                            && version->value.load(std::memory_order_relaxed)))) Py_RETURN_NONE;
        bool is_pure_setitem = false;
        if (op->is_op(op_ids::setitem()) && op->inputs().size() > 0
                && !op->inputs().front()->is_finished()) {
            vector<Var*> cat_inputs;
            size_t used_nodes = seen.size() + helper_visited;
            size_t rem_hops = (max_nodes >= used_nodes) ? (max_nodes - used_nodes + 1) : 0;
            size_t traversed_extra = 0;
            if (rem_hops > 0
                    && setitem_chain_fully_covers_empty(
                        value, epoch, cat_inputs, rem_hops, traversed_extra)) {
                helper_visited += traversed_extra;
                for (auto* inp : cat_inputs) stack.push_back(inp);
                continue;
            }
            auto* sop = static_cast<SetitemOp*>(op);
            if (sop->op == ns_void) {
                is_pure_setitem = true;
                for (int i = 0; i < sop->vs.n; ++i) {
                    if (sop->vs.slices[i].is_var() || sop->vs.slices[i].is_str()) {
                        is_pure_setitem = false;
                        break;
                    }
                }
            }
        }
        if (!op->is_storage_view() && !is_pure_setitem && !pure_ops.count(op->name()))
            Py_RETURN_NONE;
        if (epoch < 0 && op->is_op(op_ids::array()) && value->num != 1)
            Py_RETURN_NONE;
        for (auto* input : op->inputs()) stack.push_back(input);
    }
    return guards.release();
}

static bool can_guard_step_readback() {
    return runtime_flag_no_grad() && state_capture && !capture_saw_readback && keep_graph == 2;
}

PyObject* VarHolder::step_guarded_scalar(int64 epoch) {
    const auto dtype = var->dtype();
    if (!can_guard_step_readback() || var->num != 1
            || !(dtype.is_int() || dtype.is_bool() || dtype.is_float())) Py_RETURN_NONE;
    ExecutorEntryScope entry;
    PyObjHolder guards(collect_step_readback_guards(var, epoch, 64, 4096));
    if (!guards.obj) return nullptr;
    if (guards.obj == Py_None) Py_RETURN_NONE;
    PyObjHolder scalar(to_py_object(read_item(false)));
    if (!scalar.obj) return nullptr;
    return PyTuple_Pack(2, scalar.obj, guards.obj);
}

PyObject* VarHolder::step_guarded_array(int64 epoch) {
    if (!can_guard_step_readback() || save_mem) Py_RETURN_NONE;
    ExecutorEntryScope entry;
    const int64 exposed_bytes = var->dtype().is_bool() ? 4096 : 0;
    PyObjHolder guards(collect_step_readback_guards(var, epoch, 64, 4096, exposed_bytes));
    if (!guards.obj) return nullptr;
    if (guards.obj == Py_None) Py_RETURN_NONE;
    check_backward_storage_read(var);
    PyObjHolder array(to_py_object(read_array(false)));
    if (!array.obj) return nullptr;
    return PyTuple_Pack(2, array.obj, guards.obj);
}

PyObject* VarHolder::step_guarded_predicate(int64 epoch) {
    const bool pure_const = (epoch < 0);
    const bool allowed = pure_const
        ? (keep_graph == 2 && !graph_capture_active()
           && (!state_capture || !capture_saw_readback))
        : can_guard_step_readback();
    if (!allowed || var->num != 1 || !var->dtype().is_bool())
        Py_RETURN_NONE;
    ExecutorEntryScope entry;
    // Attention predicates reduce a boolean score-sized expression to one
    // value; permit up to 32 Mi elements while keeping traversal bounded.
    PyObjHolder guards(collect_step_readback_guards(var, epoch, 256, 32ll * 1024ll * 1024ll));
    if (!guards.obj) return nullptr;
    if (guards.obj == Py_None) Py_RETURN_NONE;
    if (pure_const && PyList_GET_SIZE(guards.obj) != 0) Py_RETURN_NONE;
    PyObjHolder scalar(to_py_object(read_item(false)));
    if (!scalar.obj) return nullptr;
    return PyTuple_Pack(2, scalar.obj, guards.obj);
}


namespace {
// A scalar read can depend on persistent device tensors (for example, a
// registered integer buffer used in shape arithmetic). Reuse a prior device
// result only when the complete pending expression and its leaves agree.
struct ScalarReadKey {
    SmallVector<uint64, 48> words;
    unsigned budget = 32;

    void push(uint64 value) { words.push_back(value); }

    bool append(Var* value) {
        if (!budget || value->num != 1 || value->shape.size() > 1
                || value->flag(VarFlags::_execution_failed) || value->flag(VarFlags::_kept))
            return false;
        --budget;
        const auto type = value->dtype();
        if (type != ns_bool && type != ns_int32 && type != ns_int64
                && type != ns_float32 && type != ns_float64) return false;
        auto version = value->peek_storage_version();
        if (version && version->externally_visible.load(std::memory_order_relaxed)) return false;
        push(type.data);
        push(value->shape.size());
        if (value->is_finished()) {
            if (!value->mem_ptr || !value->allocator || dynamic_cast<ForeignAllocator*>(value->allocator))
                return false;
            auto storage = value->storage_version_token();
            push(0);
            push(value->id);
            push(storage->identity);
            push(storage->value.load(std::memory_order_relaxed));
            return true;
        }
        if (version && version->value.load(std::memory_order_relaxed)) return false;
        Op* op = value->input();
        if (!op || op->flag(OpFlags::_manual_device)) return false;
        if (op->is_op(op_ids::array())) {
            auto* literal = static_cast<ArrayOp*>(op);
            if (!literal->host_value_known()) return false;
            uint64 bits = 0;
            std::memcpy(&bits, literal->ptr<void>(), type.dsize());
            push(1);
            push(bits);
            return true;
        }
        const NanoString operation = op->ns;
        const bool unary = op->is_op(op_ids::unary())
            && (operation == ns_cast || operation == ns_ceil || operation == ns_negative);
        const bool binary = op->is_op(op_ids::binary())
            && (operation == ns_add || operation == ns_subtract || operation == ns_multiply
                || operation == ns_divide || operation == ns_floor_divide
                || operation == ns_less || operation == ns_less_equal
                || operation == ns_greater || operation == ns_greater_equal
                || operation == ns_equal || operation == ns_not_equal);
        if ((!unary && !binary) || op->_inputs.size() != (unary ? 1 : 2)) return false;
        push(unary ? 2 : 3);
        push(operation.data);
        for (Var* input : op->inputs())
            if (!append(input)) return false;
        return true;
    }
};

struct ScalarRead {
    vector<uint64> key;
    ItemData item;
};

ScalarRead* scalar_read_slot(const ScalarReadKey& key) {
    static thread_local ScalarRead slots[256]{};
    uint64 hash = 0xcbf29ce484222325ULL;
    for (uint64 word : key.words) hash = (hash ^ word) * 0x100000001b3ULL;
    return &slots[(hash ^ (hash >> 32)) % 256];
}

bool use_scalar_read_cache(const Var* value, bool migrate) {
    return !migrate && runtime_flag_no_grad() && !keep_graph && !save_mem
        && value->placement.explicit_backend
        && (value->placement.device.backend == BackendId::Cuda
            || value->placement.device.backend == BackendId::Rocm)
        && !graph_capture_active() && runtime_jit_policy().cuda_kernel_math == "strict";
}

ScalarRead* prepare_scalar_read_key(Var* value, ScalarReadKey& key) {
    key.push(scalar_read_storage_epoch.load(std::memory_order_relaxed));
    key.push(value->placement.device.index);
    return key.append(value) ? scalar_read_slot(key) : nullptr;
}

bool scalar_read_key_matches(const ScalarReadKey& key, const ScalarRead& entry) {
    return key.words.size() == entry.key.size()
        && std::equal(key.words.begin(), key.words.end(), entry.key.begin());
}
} // namespace

ItemData VarHolder::read_item(bool migrate) {
    if (PREDICT_BRANCH_NOT_TAKEN(var_has_dynamic_shape(var))) resolve_dynamic_shape();
    if (!check_graph && async_exec_inflight.load(std::memory_order_acquire)
            && use_scalar_read_cache(var, migrate)) {
        // An inference shape read can hit the scalar cache while unrelated
        // device work is still being submitted. The graph lock protects
        // storage versions and completed nodes. An unresolved expression
        // still uses the regular executor entry, where the holder is read
        // again after acquiring the execution lock.
        std::lock_guard<GraphMutationMutex> graph(graph_mutation_mutex());
        ScalarReadKey key;
        if (auto* prior = prepare_scalar_read_key(var, key))
            if (scalar_read_key_matches(key, *prior)) return prior->item;
    }
    // Keep the entry lock through the final scalar copy, including managed
    // allocations which migrate_to_cpu deliberately leaves on the device.
    ExecutorEntryScope entry;
    graph_check();
    ItemData data{};
    {
        ReadSnapshot snapshot(var);
        // A local with the holder's field name: these checks and copies all
        // act on the read-owned snapshot, and `graph_check` is scoped outside
        // the pin so this extra owner is never visible to it (see ReadSnapshot).
        Var* var = snapshot.var;
        USER_CHECK(var->num==1) << "item() needs a Var with exactly one element, but this one has"
            << var->num << "(shape" << var->shape >> ")";
        // Value-initialize: only dsize bytes are written below, and the
        // converter may read all 8 (unsigned dtypes go through
        // PyLong_FromUnsignedLongLong).
        data.dtype = var->dtype();
        auto dsize = data.dtype.dsize();
        ScalarReadKey key;
        ScalarRead* prior = nullptr;
        if (use_scalar_read_cache(var, migrate)) {
            prior = prepare_scalar_read_key(var, key);
            if (prior && scalar_read_key_matches(key, *prior)) return prior->item;
        }
        auto try_read_pending_host_scalar = [&](Var* v) -> bool {
            if (!v || v->is_finished() || v->num != 1 || v->has_dynamic_shape()
                    || v->flag(VarFlags::_execution_failed))
                return false;
            static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
            static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
            const NanoString dt = v->dtype();
            Var* cur = v;
            int64 elem_off = 0;
            bool has_getitem_off = false;
            for (int hops = 0; hops < 4 && cur && !cur->is_finished(); ++hops) {
                Op* op = cur->input();
                if (cur->has_dynamic_shape() || (op && op->needs_shape_reinfer()))
                    return false;
                // Sharing an allocation does not imply sharing its current value.
                // A pending writer (e.g. fused SGD) must run before we read it.
                if (cur->share_src && op && op->is_storage_view()
                        && host_value_ready(cur->share_src)
                        && cur->share_src->is_contiguous()
                        && cur->share_src->dtype() == dt
                        && cur->share_offset >= 0
                        && cur->share_src->size >= 0
                        && !has_getitem_off
                        && static_cast<size_t>(cur->share_offset) + static_cast<size_t>(dsize)
                            <= static_cast<size_t>(cur->share_src->size)) {
                    std::memcpy(
                        &data.data,
                        static_cast<const char*>(cur->share_src->mem_ptr) + cur->share_offset,
                        dsize);
                    return true;
                }
                if (!op || op->_inputs.size() != 1)
                    return false;
                if ((has_op("clone") && op->is_op(clone_id))
                        || (has_op("reshape") && op->is_op(reshape_id))) {
                    Var* prev = op->inputs().front();
                    if (!prev || prev->dtype() != dt || prev->num != cur->num
                            || prev->has_dynamic_shape())
                        return false;
                    cur = prev;
                    continue;
                }
                if (!has_getitem_off && op->is_op(op_ids::getitem())) {
                    auto* gop = static_cast<GetitemOp*>(op);
                    Var* prev = op->inputs().front();
                    if (!prev || prev->dtype() != dt || prev->has_dynamic_shape()
                            || !prev->is_contiguous()
                            || gop->vs.n != static_cast<int>(prev->shape.size()))
                        return false;
                    int64 flat = 0;
                    for (int a = 0; a < gop->vs.n; ++a) {
                        const auto& s = gop->vs.slices[a];
                        if (!s.is_int()) return false;
                        int64 dim_sz = prev->shape[a];
                        int64 idx_v = s.i < 0 ? (s.i + dim_sz) : s.i;
                        if (idx_v < 0 || idx_v >= dim_sz) return false;
                        flat = flat * dim_sz + idx_v;
                    }
                    elem_off = flat;
                    has_getitem_off = true;
                    cur = prev;
                    continue;
                }
                return false;
            }
            if (cur && host_value_ready(cur) && cur->is_contiguous() && cur->dtype() == dt
                    && elem_off >= 0 && cur->size >= 0) {
                const size_t byte_off = static_cast<size_t>(elem_off) * static_cast<size_t>(dsize);
                if (byte_off + static_cast<size_t>(dsize) <= static_cast<size_t>(cur->size)) {
                    std::memcpy(&data.data, static_cast<const char*>(cur->mem_ptr) + byte_off, dsize);
                    return true;
                }
            }
            return false;
        };
        if (!try_read_pending_host_scalar(var)) {
            if (!host_value_ready(var)) {
                // A blocking backend host copy waits for its producer stream.
                sync_owned_vars({var}, false, false);
                var->set_flag(VarFlags::_execution_failed, 0);
                // An element that shares its storage is read where it lies, below.
                // Moving it to the host moves its whole storage group -- for a view
                // `x[0:1]`, all of `x` -- and the next kernel to read `x` moved it
                // back, with a blocking copy either way: 18.9 us an `x[0:1].item()`
                // against 7.7 on 1.3, whose managed memory made the move a no-op.
                // A var of its own still moves: that is the element alone, and every
                // later read of it is then a host copy rather than a readback.
                bool in_place = var->share_next && var->mem_ptr && var->allocator->is_cuda();
                if (migrate && (save_mem || (_HAS_ACCELERATOR && !in_place)))
                    migrate_to_cpu(var, runtime_executor().allocator);
            }
            #ifdef HAS_ACCELERATOR
            if (var->allocator->is_cuda()) {
                backend_copy(&data.data, {BackendId::Cpu, 0}, var->mem_ptr,
                             allocation_device(var->allocator), dsize);
            } else
            #endif
            {
                std::memcpy(&data.data, var->mem_ptr, dsize);
            }
        }
        if (data.dtype == ns_float16 || data.dtype == ns_bfloat16)
            cast_item_data(data);
        if (prior) {
            prior->key.assign(key.words.begin(), key.words.end());
            prior->item = data;
        }
    }
    graph_check();
    return data;
}

// from fetch_op.cc
EXTERN_LIB list<VarPtr> fetcher;
EXTERN_LIB list<VarPtr> fetcher_to_free;
DECLARE_FLAG(int, keep_graph);

void poll_fetches() {
    {
        // The executor can retire a fetch while it waits for a prior batch.
        // Keep its root alive once we release the graph lock.
        vector<VarPtr> pending;
        {
            ExecutorEntryScope entry;
            pending.reserve(fetcher.size());
            for (const auto& v : fetcher)
                pending.emplace_back(v.ptr);
        }
        if (!pending.empty()) {
            vector<Var*> vars;
            vars.reserve(pending.size());
            for (const auto& v : pending)
                vars.push_back(v.ptr);
            runtime_executor().run_sync(move(vars), false, false);
        }
    }
    #ifdef HAS_ACCELERATOR
    ExecutorEntryScope entry;
    event_queue.flush();
    #endif
}

void flush_fetch_events() {
#ifdef HAS_ACCELERATOR
    ExecutorEntryScope entry;
    event_queue.flush();
#endif
}

void submit_ready_fetches() {
    vector<VarPtr> ready;
    {
        ExecutorEntryScope entry;
        for (const auto& v : fetcher) {
            auto* op = v.ptr->input();
            if (!op) continue;
            bool all_ready = true;
            for (auto* in : op->inputs()) {
                if (!in->is_finished()) {
                    all_ready = false;
                    break;
                }
            }
            if (all_ready)
                ready.emplace_back(v.ptr);
        }
    }
    if (!ready.empty()) {
        vector<Var*> vars;
        vars.reserve(ready.size());
        for (const auto& v : ready)
            vars.push_back(v.ptr);
        runtime_executor().run_sync(move(vars), false, false);
    }
#ifdef HAS_ACCELERATOR
    ExecutorEntryScope entry;
    event_queue.flush();
#endif
}

uint64 latest_fetch_id_py() {
    return latest_fetch_id();
}

uint64 create_fetch_py(const vector<VarHolder*>& inputs, FetchFunc&& func, bool submit_now) {
    static auto make_fetch = op_constructor<VarPtr, vector<Var*>&&, FetchFunc&&>("fetch");
    vector<Var*> vars;
    vars.reserve(inputs.size());
    for (VarHolder* vh : inputs) {
        USER_CHECK(vh && vh->var) << "fetch input must be a valid Var";
        vars.push_back(vh->var);
    }
    VarPtr out = make_fetch(move(vars), move(func));
    uint64 fid = 0;
    if (out && out->input() && out->input()->flags.get(NodeFlags::_fetch))
        fid = static_cast<FetchOp*>(out->input())->fetch_id;
    if (fid) {
        struct FetchRegGuard {
            uint64 id = 0;
            bool committed = false;
            ~FetchRegGuard() noexcept {
                if (id && !committed) {
                    try {
                        retire_fetch_by_id(id);
                    } catch (...) {
                    }
                }
            }
        } reg_guard{fid, false};
        flush_overflow_fetches();
        if (submit_now) {
            ExecutorEntryScope entry;
            submit_fetch_by_id(fid);
        }
        reg_guard.committed = true;
    }
    return fid;
}

bool submit_fetch_py(uint64 fetch_id) {
    ExecutorEntryScope entry;
    return submit_fetch_by_id(fetch_id);
}

bool retire_fetch_py(uint64 fetch_id) {
    return retire_fetch_by_id(fetch_id);
}

bool complete_fetch_py(uint64 fetch_id) {
    list<FetchResult> task;
    {
        ExecutorEntryScope entry(ExecutorEntryScope::NonBlocking{});
        if (!entry.entered) return false;
        GraphEntryScope graph_entry(GraphEntryScope::NonBlocking{});
        if (!graph_entry.entered) return false;
        task = claim_completed_fetch_by_id(fetch_id);
    }
    if (task.empty()) return false;
    struct TaskReleaseGuard {
        list<FetchResult>& task;
        ~TaskReleaseGuard() { release_completed_fetch(std::move(task)); }
    } release_guard{task};
    task.front().call();
    return true;
}

bool has_pending_graph() {
    auto& holder_state = runtime_holder_state();
    return check_graph || keep_graph || graph_capture_active()
        || async_exec_inflight.load(std::memory_order_acquire) != 0
        || holder_state.pending_size() != 0
        || !fetcher.empty() || !fetcher_to_free.empty();
}

#ifdef HAS_ACCELERATOR
static inline void retire_sfrl_stream_blocks_for_synced_mask(
        uint64 synced_mask, uint64 max_epoch) {
    if (!synced_mask) return;
    uint64 mask = synced_mask;
    for (int d = 0; mask; ++d, mask >>= 1) {
        if (!(mask & 1ull)) continue;
        // `sfrl_release_stream_blocks(..., kStreamAny, max_epoch)` publishes
        // `sfrl_note_device_synced(d, max_epoch)` unconditionally and returns
        // after a single atomic acquire load when no tracked stream/event
        // blocks exist on any allocator.
        sfrl_release_stream_blocks(d, SFRLAllocator::kStreamAny, max_epoch);
    }
}

static inline void acquire_compute_stream_if_needed() {
    // An async worker may have finished submitting kernels on its own PTDS
    // while they are still executing on the device. Nonblocking fast sync
    // paths (including `VarHolder::storage_address()`) must join the worker
    // stream before returning to the caller thread's stream.
    if (accelerator_backend_id() != BackendId::Cpu
            && (runtime_use_cuda()
                || explicit_tensor_placement_made.load(std::memory_order_relaxed))
            && !backend_compute_stream_owned_here()) {
        backend_compute_stream_acquire();
    }
}
#endif

void sync_all(bool device_sync) {
    auto& holder_state = runtime_holder_state();
    // Fast path: no pending holders, no active fetchers, not keeping/capturing.
    if (!check_graph && !keep_graph && !graph_capture_active()
            && holder_state.pending_size() == 0
            && fetcher.empty() && fetcher_to_free.empty()) {
        async_exec_wait();
        ExecutorEntryScope entry;
        if (!keep_graph && !graph_capture_active()
                && holder_state.pending_size() == 0
                && fetcher.empty() && fetcher_to_free.empty()) {
            if (device_sync) {
                if (!runtime_use_cuda())
                    backend_ops(BackendId::Cpu).synchronize(0);
                #ifdef HAS_ACCELERATOR
                uint64 wait_devices = pending_fetch_device_mask()
                    | pending_outstanding_accelerator_devices();
                if (runtime_use_cuda() || wait_devices) {
                    int entry_device = runtime_use_cuda() ? current_device() : -1;
                    uint64 sync_mask = wait_devices;
                    if (runtime_use_cuda() && entry_device >= 0 && entry_device < 64)
                        sync_mask |= 1ull << entry_device;
                    runtime_executor().last_is_cuda = false;
                    const uint64 sync_epoch = sfrl_advance_stream_epoch();
                    try {
                        if (runtime_use_cuda()) {
                            auto check_err = backend_ops(accelerator_backend_id()).check_error;
                            if (check_err) check_err();
                        }
                        DeviceWaitScope wait;
                        sync_devices(sync_mask);
                    } catch (const std::exception&) {
                        if (V_ON(1)) display_memory_info(__FILELINE__, false, false);
                        throw;
                    }
                    clear_outstanding_accelerator_devices(sync_mask);
                    retire_sfrl_stream_blocks_for_synced_mask(sync_mask, sync_epoch);
                    event_queue.flush();
                }
                #endif
            } else {
                #ifdef HAS_ACCELERATOR
                acquire_compute_stream_if_needed();
                event_queue.flush();
                #endif
            }
            return;
        }
    }
    vector<Var*> vars;
    vars.reserve(holder_state.pending_size() + fetcher.size());
    holder_state.for_each_pending([&](VarHolder* v) -> bool {
        Var* var = v->var;
        if (var->is_meta || var->is_finished()) return false;
        // Same reason `top_weak_sync` skips these: a kept graph is run on
        // purpose by whoever kept it. `sync_all` cannot finish one anyway --
        // `keep_graph` is what leaves it pending -- so sweeping it up here
        // only re-runs it, every time anyone asks for everything to complete.
        if (var->flag(VarFlags::_kept)) return true;
        // A failed root belongs to the caller that asked for it: an explicit
        // sync still retries and re-raises, but sweeping everything up must
        // not re-run a batch that already reported its error. Without this,
        // every `sync_all` after one failure re-raised it from an unrelated
        // caller (a flag scope's exit flush, then every later test).
        if (var->flag(VarFlags::_execution_failed)) return true;
        // Sinks only. Sweeping every holder and forcing weak_sync=false were
        // both tried against MiniMax-H3's uniform-random-byte video: ~70%
        // failure becomes ~17% and ~33% respectively, and ~17% with both. They
        // raise the chance the Var is evaluated in passing; they do not fix it,
        // so the root cause is not here. See section 48 of the H3 results doc.
        if (!var->_outputs.size())
            vars.push_back(var);
        return true;
    });
    for (auto& v : fetcher) {
        if (!fetch_depends_on_failed(v.ptr))
            vars.push_back(v.ptr);
    }
    graph_check();
    runtime_executor().run_sync(vars, device_sync); //need sync at last
    #ifdef HAS_ACCELERATOR
    if (device_sync) {
        // Also wait for any asynchronously submitted explicit accelerator work
        // whose roots were already materialized or whose holders were released.
        sync_outstanding_accelerator_devices();
    } else {
        // A ready fetch callback must progress even when no pending graph
        // remains. run_sync drains callbacks after a device wait; an async
        // caller deliberately avoids that wait and may otherwise poll forever.
        // CUDA enqueues these callbacks only after its transfer completes.
        ExecutorEntryScope entry;
        event_queue.flush();
    }
    #endif
    graph_check();
}

static void sync_holders_span(
        VarHolder* const* vh_data, size_t vh_size, bool device_sync, bool weak_sync) {
    for (size_t i = 0; i < vh_size; ++i) {
        if (vh_data[i] && PREDICT_BRANCH_NOT_TAKEN(vh_data[i]->has_conj_in_view()))
            vh_data[i]->refresh_conj_if_stale();
    }
    auto& holder_state = runtime_holder_state();
    if (!check_graph && !keep_graph && !graph_capture_active()
            && fetcher.empty() && fetcher_to_free.empty()
            && (!weak_sync || holder_state.pending_size() == 0)) {
        auto all_ready = [&](uint64& extra_devices) -> bool {
            extra_devices = 0;
            for (size_t i = 0; i < vh_size; ++i) {
                Var* v = vh_data[i]->var;
                if (!v->is_finished() || v->flag(VarFlags::_kept)
                        || v->flag(VarFlags::_execution_failed) || v->num < 0
                        || (!v->mem_ptr && v->size))
                    return false;
                #ifdef HAS_ACCELERATOR
                if (device_sync) {
                    if (v->allocator && v->allocator->is_cuda()) {
                        int d = v->allocator->device();
                        if (d >= 0 && d < 64) extra_devices |= 1ull << d;
                    } else if (v->placement.explicit_backend
                            && v->placement.device.backend != BackendId::Cpu) {
                        int d = v->placement.device.index;
                        if (d >= 0 && d < 64) extra_devices |= 1ull << d;
                    }
                }
                #endif
            }
            return true;
        };
        bool pre_all_finished = true;
        if (!weak_sync) {
            for (size_t i = 0; i < vh_size; ++i) {
                if (!vh_data[i]->var->is_finished()) {
                    pre_all_finished = false;
                    break;
                }
            }
        }
        if (pre_all_finished) {
        uint64 extra_devices = 0;
        async_exec_wait();
        ExecutorEntryScope entry;
        if (!keep_graph && !graph_capture_active()
                && fetcher.empty() && fetcher_to_free.empty()
                && (!weak_sync || holder_state.pending_size() == 0)
                && all_ready(extra_devices)) {
                if (device_sync) {
                    if (!runtime_use_cuda())
                        backend_ops(BackendId::Cpu).synchronize(0);
                    #ifdef HAS_ACCELERATOR
                    uint64 fetch_devices = pending_fetch_device_mask();
                    uint64 wait_devices = fetch_devices | extra_devices;
                    if (runtime_use_cuda() || wait_devices) {
                        int entry_device = runtime_use_cuda() ? current_device() : -1;
                        uint64 sync_mask = wait_devices;
                        if (runtime_use_cuda() && entry_device >= 0 && entry_device < 64)
                            sync_mask |= 1ull << entry_device;
                        runtime_executor().last_is_cuda = false;
                        const uint64 sync_epoch = sfrl_advance_stream_epoch();
                        try {
                            if (runtime_use_cuda()) {
                                auto check_err = backend_ops(accelerator_backend_id()).check_error;
                                if (check_err) check_err();
                            }
                            DeviceWaitScope wait;
                            sync_devices(sync_mask);
                        } catch (const std::exception&) {
                            if (V_ON(1)) display_memory_info(__FILELINE__, false, false);
                            throw;
                        }
                        clear_outstanding_accelerator_devices(sync_mask);
                        retire_sfrl_stream_blocks_for_synced_mask(sync_mask, sync_epoch);
                        event_queue.flush();
                    }
                    #endif
                } else {
                    #ifdef HAS_ACCELERATOR
                    acquire_compute_stream_if_needed();
                    #endif
                }
                return;
        }
        }
    }
    vector<Var*> vars;
    vars.reserve(vh_size);
    for (size_t i = 0; i < vh_size; ++i) vars.push_back(vh_data[i]->var);
    graph_check();
    runtime_executor().run_sync(vars, device_sync, weak_sync); //need sync at last
    graph_check();
}

void sync(const vector<VarHolder*>& vh, bool device_sync, bool weak_sync) {
    sync_holders_span(vh.data(), vh.size(), device_sync, weak_sync);
}

void sync_async(const vector<VarHolder*>& vh) {
    if (vh.empty()) return;
    if (!check_graph && !keep_graph && !graph_capture_active()
            && fetcher.empty() && fetcher_to_free.empty()) {
        bool all_fin = true;
        for (auto* h : vh) {
            if (!h || !h->var || !h->var->is_finished()
                    || h->var->flag(VarFlags::_kept)
                    || h->var->flag(VarFlags::_execution_failed)
                    || h->var->num < 0
                    || (!h->var->mem_ptr && h->var->size)) {
                all_fin = false;
                break;
            }
        }
        if (all_fin) return;
    }
    vector<Var*> vars;
    vars.reserve(vh.size());
    for (auto* v : vh)
        if (v && v->var) vars.push_back(v->var);
    if (vars.empty()) return;
    graph_check();
    runtime_executor().run_sync(vars, /*device_sync=*/false, /*weak_sync=*/false,
                                /*may_defer=*/true, /*defer_only=*/false);
    graph_check();
}

void sync_before_backward(const vector<VarHolder*>& vh, VarHolder* loss) {
    vector<Var*> vars;
    vars.reserve(vh.size());
    for (auto* v : vh)
        if (v && v->var) vars.push_back(v->var);
    Var* loss_var = (loss && loss->var) ? loss->var : nullptr;
    graph_check();
    runtime_executor().sync_before_backward(move(vars), loss_var);
    graph_check();
}

void flush_after_step(const vector<VarHolder*>& vh) {
    vector<Var*> vars;
    vars.reserve(vh.size());
    for (auto* v : vh)
        if (v && v->var) vars.push_back(v->var);
    runtime_executor().flush_after_step(move(vars));
}

vector<ArrayArgs> fetch_sync(const vector<VarHolder*>& vh) {
    note_readback();
    vector<ArrayArgs> ret(vh.size());
    ExecutorEntryScope entry;
    graph_check();
    {
        // Pin exactly the Vars this batch syncs and copies: a holder rebind
        // during the GIL-releasing wait must not release them (the shared-parameter storage race).
        vector<VarPtr> owners;
        vector<Var*> vars;
        owners.reserve(vh.size());
        vars.reserve(vh.size());
        for (auto* holder : vh) {
            owners.emplace_back(holder->var);
            vars.push_back(owners.back().ptr);
        }
        sync_owned_vars(vars, readback_waits_for_devices(), true);
        for (uint i=0; i<vh.size(); i++) {
            Var* var = vars[i];
            ret[i].shape = var->shape;
            ret[i].dtype = var->dtype();
            ret[i].storage_strides = var->storage_strides;
            #ifdef HAS_ACCELERATOR
            if (host_copy_without_migration(var, ret[i]))
                continue;
            #endif
            if (save_mem || _HAS_ACCELERATOR)
                migrate_to_cpu(var, runtime_executor().allocator);
            if (var != vh[i]->var && var->mem_ptr && var->size > 0) {
                auto bytes = var->storage_span_bytes();
                ret[i].buffer.reset(new char[bytes]);
                std::memcpy(ret[i].buffer.get(), var->mem_ptr, bytes);
                ret[i].ptr = ret[i].buffer.get();
            } else {
                ret[i].ptr = var->mem_ptr;
            }
        }
    }
    graph_check();
    return ret;
}

string VarHolder::debug_msg() {
    std::stringstream ss;
    ss << var;
    return ss.str();
}

int VarHolder::grad() {
    USER_ERROR << R""(Jittor Var doesn't have this interface, please change
your code as below::

    model = Model()
    optimizer = SGD(model.parameters())
    ...
    optimizer.backward(loss)
    
    for p in model.parameters():
        # prev code:
        # grad = p.grad

        # change to:
        grad = p.opt_grad(optimizer)
)"";
    return 0;
}


static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");

DECLARE_RUNTIME_FLAG(bool, no_grad);

VarHolder* ternary_out_hint(VarHolder* cond, VarHolder* x, VarHolder* y) {
    if (!runtime_flag_no_grad())
        cond->var->set_flag(VarFlags::_out_hint);
    return new VarHolder(make_ternary(cond->var, x->var, y->var));
}

void migrate_all_to_cpu() {
    sync_all(true);
    if (save_mem || _HAS_ACCELERATOR)
        for (auto vh : runtime_holder_state().holders()) {
            auto v = vh->var;
            // if (v->_outputs.size()) continue;
            if (v->allocator && v->mem_ptr && !v->allocator->is_cuda())
                migrate_to_cpu(v, cpu_allocator);
        }
}

} // jittor
