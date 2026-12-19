#include "bindings/pyjt/py_serving_ops.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/executor.h"
#include "core/graph.h"
#include "core/op.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "ops/composite/mapped_matmul_op.h"
#include "ops/composite/tape_op.h"
#include "ops/layout_propagation.h"
#include "ops/op_register.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/dispatch_context.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/graph_pool.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, auto_flush_ops);
DECLARE_FLAG(int64, auto_flush_bytes);

namespace {
struct NullablePyObj {
    PyObject* obj = nullptr;
    explicit NullablePyObj(PyObject* p = nullptr) noexcept : obj(p) {}
    ~NullablePyObj() { Py_XDECREF(obj); }
    NullablePyObj(const NullablePyObj&) = delete;
    NullablePyObj& operator=(const NullablePyObj&) = delete;
    PyObject* release() noexcept {
        PyObject* out = obj;
        obj = nullptr;
        return out;
    }
};

inline bool is_graph_accel_backend(BackendId backend) {
    return backend != BackendId::Cpu && backend == accelerator_backend_id();
}

auto make_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    string&&, vector<string>&&, string&&, string&&, vector<string>&&, string&&,
    DataMap&&, string&&>("code");
thread_local uint64 g_cudagraph_step_epoch = 0;
}

void step_cudagraph_mark_step_begin() {
    ++g_cudagraph_step_epoch;
}

uint64 step_cudagraph_mark_epoch() {
    return g_cudagraph_step_epoch;
}

uint64 cuda_graph_direct_output_ptr(PyObject* output, PyObject* protected_vars) {
    if (!PyObject_TypeCheck(output, &PyjtVarHolder.ht_type)) return 0;
    VarHolder* out_h = GET_RAW_PTR(VarHolder, output);
    Var* v = out_h->var;
    if (!v || out_h->is_view() || v->flag(VarFlags::_execution_failed)) return 0;
    if (v->num <= 0 || v->size <= 0 || !v->is_contiguous() || v->storage_offset_bytes != 0)
        return 0;
    if (v->share_src != nullptr || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda())
        return 0;
    if (is_graph_pool_allocator(v->allocator)) return 0;

    // Must be a computed kept output of this capture (or a ready_storage_alias
    // sharing a computed kept root such as a captured backward gradient).
    // An unfinished output that already shares storage with another Var cannot
    // be claimed as a private direct-output buffer.
    if (!v->is_finished()) {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (v->share_next != nullptr) return 0;
    }
    bool is_computed_kept = (!v->is_finished() && v->flag(VarFlags::_kept)
        && v->input() && !v->input()->is_op(op_ids::array()));
    if (!is_computed_kept && v->is_finished() && v->share_next) {
        for (Var* m = v->share_next; m != v; m = m->share_next) {
            if (!m->is_finished() && m->flag(VarFlags::_kept)
                    && m->input() && !m->input()->is_op(op_ids::array())) {
                is_computed_kept = true;
                break;
            }
        }
    }
    if (!is_computed_kept) return 0;

    if (protected_vars && protected_vars != Py_None) {
        PyObjHolder seq(PySequence_Fast(protected_vars, "protected_vars"));
        if (!seq.obj) {
            PyErr_Clear();
            return 0;
        }
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        const uintptr_t vx = reinterpret_cast<uintptr_t>(v->mem_ptr);
        const size_t vsz = static_cast<size_t>(v->size);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type)) continue;
            Var* p = GET_RAW_PTR(VarHolder, items[i])->var;
            if (!p) continue;
            if (p == v || v->shares_allocation_with(p)) return 0;
            if (p->mem_ptr && p->size > 0) {
                const uintptr_t px = reinterpret_cast<uintptr_t>(p->mem_ptr);
                const int64 span = p->storage_span_bytes();
                const size_t psz = static_cast<size_t>(span > 0 ? span : p->size);
                const bool overlaps = (vx <= px) ? (px - vx < vsz) : (vx - px < psz);
                if (overlaps) return 0;
            }
        }
    }
    return reinterpret_cast<uint64>(v->mem_ptr);
}

PyObject* make_ready_cuda_graph_output(PyObject* output) {
    if (!PyObject_TypeCheck(output, &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
    VarHolder* out_h = GET_RAW_PTR(VarHolder, output);
    if (!out_h->var || !out_h->var->mem_ptr || !out_h->var->allocator) Py_RETURN_NONE;
    PyTensorFrontendScope frontend(Py_TYPE(output));
    VarPtr ready = ready_storage_alias(out_h);
    return to_py_object<VarHolder*>(new VarHolder(move(ready)));
}

PyObject* try_rms_norm_cuda(PyObject* x, PyObject* weight, PyObject* epsilon,
                           PyObject* source_fn) {
    if (amp_reg || !PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type)
            || !(PyFloat_CheckExact(epsilon) || PyLong_CheckExact(epsilon)))
        Py_RETURN_NONE;
    VarHolder* xh = GET_RAW_PTR(VarHolder, x);
    VarHolder* gh = GET_RAW_PTR(VarHolder, weight);
    Var* input = xh->var;
    Var* gamma = gh->var;
    if (!runtime_flag_no_grad()
            && (xh->get_requires_grad() || gh->get_requires_grad()))
        Py_RETURN_NONE;
    NanoString dt = input->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || gamma->dtype() != dt || !input->shape.size())
        Py_RETURN_NONE;
    for (int i = 0; i < input->shape.size(); ++i)
        if (input->shape[i] <= 0) Py_RETURN_NONE;
    int64 hidden = input->shape[input->shape.size()-1];
    if (hidden > 16384 || gamma->shape.size() != 1 || gamma->shape[0] != hidden)
        Py_RETURN_NONE;
    double eps = PyFloat_AsDouble(epsilon);
    if (PyErr_Occurred()) {
        // The Python contract declines an integer too large for a float.
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return nullptr;
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (!std::isfinite(eps) || eps <= 0) Py_RETURN_NONE;
    if (query_dispatch_context({input, gamma}).backend != "cuda") Py_RETURN_NONE;

    if (accelerator_backend_id() == BackendId::Cuda && has_op("fast_rms_norm")) {
        static auto make_fast_rms = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        return to_py_object<VarHolder*>(new VarHolder(make_fast_rms(input, gamma, eps)));
    }
    if (dt != ns_float32) Py_RETURN_NONE;

    int64 threads = 32;
    while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
    PyObjHolder source(PyObject_CallFunction(source_fn, "LLLd", (long long)hidden,
        (long long)threads, (long long)(threads/32), eps));
    if (!source.obj) return nullptr;
    Py_ssize_t length;
    const char* text = PyUnicode_AsUTF8AndSize(source.obj, &length);
    if (!text) return nullptr;

    PyTensorFrontendScope scope(x, nullptr, 0, false);
    // The generated code-op constructor normalizes storage strides, just as
    // jt.code does. Source text is owned and cached by the CUDA backend.
    // Pass eps via DataMap so different eps values share one compiled kernel.
    unique_ptr<VarHolder> result(new VarHolder(make_code(input->shape,
        input->dtype(), {input, gamma}, "", {}, "", string(text, length), {}, "",
        DataMap{{"eps", eps}}, "")));
    result->stop_grad();
    return to_py_object<VarHolder*>(result.release());
}

PyObject* try_rocm_clip_grad_l2(PyObject* grads, PyObject* tensor_type,
                               double max_norm, PyObject* source) {
#if defined(IS_ROCM)
    // Leave stateful replay, ordinary view/alias updates and differentiable
    // gradients to the existing front-end path. Decline before publishing a
    // write so the fallback never sees a partially updated batch.
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
            || amp_reg || keep_graph || graph_capture_active() || state_capture_active()
            || step_trace_active() || !PyList_CheckExact(grads)) Py_RETURN_NONE;
    const auto count = PyList_GET_SIZE(grads);
    if (count < 2 || count > 128) Py_RETURN_NONE;
    const Device device{BackendId::Rocm, current_device()};
    const auto requested = frontend_placement_request();
    if (requested.explicit_backend && (requested.device.backend != device.backend
            || requested.device.index != device.index)) Py_RETURN_NONE;
    const auto workspace_blocks = 1024 / count;
    vector<Var*> inputs;
    vector<VarHolder*> holders;
    vector<NanoVector> shapes(1); // scalar norm
    inputs.reserve(count);
    holders.reserve(count);
    shapes.reserve(count + 2);
    std::unordered_set<Var*> seen;
    seen.reserve(count);
    int64 longest = 0;
    static auto* update_key = PyUnicode_InternFromString("update");
    static auto* wrapper_key = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* jtd_key = PyUnicode_InternFromString("_jt_op_dispatch");
    static auto* tf_key = PyUnicode_InternFromString("__torch_function__");
    static auto* td_key = PyUnicode_InternFromString("__torch_dispatch__");
    static auto* scalar_0d_key = PyUnicode_InternFromString("_torch_0d");
    static auto* data_owner_key = PyUnicode_InternFromString("_torch_data_owner");
    static auto* force_cpu_key = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static auto* object_state_key = PyUnicode_InternFromString("_torch_object_state");
    if (!update_key || !wrapper_key || !jtd_key || !tf_key || !td_key
            || !scalar_0d_key || !data_owner_key || !force_cpu_key || !object_state_key)
        return nullptr;
    auto is_canonical_var_update = [](PyObject* descr) -> bool {
        if (!descr || Py_TYPE(descr) != &PyMethodDescr_Type) return false;
        auto* md = reinterpret_cast<PyMethodDescrObject*>(descr);
        return md->d_common.d_type == &PyjtVarHolder.ht_type
            && md->d_method && md->d_method->ml_name
            && strcmp(md->d_method->ml_name, "update") == 0;
    };
    auto is_canonical_clip_type = [&](PyTypeObject* tp) -> bool {
        if (!tp || !is_canonical_plain_torch_type(tp, /*allow_param_and_buffer=*/false))
            return false;
        if (tp->tp_getattro != PyObject_GenericGetAttr
                || !is_canonical_var_update(_PyType_Lookup(tp, update_key))
                || !is_canonical_disabled_torch_function(tp))
            return false;
        for (PyObject* hook_key : {wrapper_key, jtd_key, td_key}) {
            auto* hook = _PyType_Lookup(tp, hook_key);
            if (hook && hook != Py_None) return false;
        }
        return true;
    };
    auto has_blocking_instance_marker = [&](PyObject* dict) -> bool {
        if (PyDict_GetItem(dict, update_key)) return true;
        for (PyObject* marker_key : {wrapper_key, jtd_key, tf_key, td_key,
                                     scalar_0d_key, data_owner_key, force_cpu_key}) {
            auto* attr = PyDict_GetItem(dict, marker_key);
            if (attr && attr != Py_None && attr != Py_False) return true;
        }
        return false;
    };
    if (!PyType_Check(tensor_type)) Py_RETURN_NONE;
    auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!is_canonical_clip_type(type)) Py_RETURN_NONE;
    vector<PyObjHolder> snapshot(count);
    vector<VarPtr> pinned_vars;
    pinned_vars.reserve(count);
    bool has_object_state = false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* obj = PyList_GET_ITEM(grads, i);
        PyTypeObject* obj_tp = Py_TYPE(obj);
        if ((obj_tp != type && obj_tp != &PyjtVarHolder.ht_type)
                || !is_canonical_clip_type(obj_tp)
                || !GET_INITED_FLAG(VarHolder, 1, obj)) Py_RETURN_NONE;
        Py_INCREF(obj);
        snapshot[i].obj = obj;
        auto** attrs = _PyObject_GetDictPtr(obj);
        if (attrs && *attrs) {
            if (has_blocking_instance_marker(*attrs))
                Py_RETURN_NONE;
            if (auto* raw_state = PyDict_GetItem(*attrs, object_state_key);
                    raw_state && raw_state != Py_None)
                has_object_state = true;
        }
        Var* value = GET_RAW_PTR(VarHolder, obj)->var;
        if (!value) Py_RETURN_NONE;
        pinned_vars.emplace_back(value);
    }
    if (has_object_state) {
        for (Py_ssize_t i = 0; i < count; ++i) {
            auto* obj = snapshot[i].obj;
            auto** attrs = _PyObject_GetDictPtr(obj);
            if (!attrs || !*attrs) continue;
            auto* raw_state = PyDict_GetItem(*attrs, object_state_key);
            if (!raw_state || raw_state == Py_None) continue;
            if (!is_canonical_object_state_type(raw_state)) Py_RETURN_NONE;
            Py_INCREF(raw_state);
            PyObjHolder state_ref;
            state_ref.obj = raw_state;
            for (const char* field : {"scalar_marker", "data_owner", "force_cpu"}) {
                PyObject* attr = PyObject_GetAttrString(state_ref.obj, field);
                if (!attr) {
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                        PyErr_Clear();
                        Py_RETURN_NONE;
                    }
                    return nullptr;
                }
                bool active = (attr != Py_None && attr != Py_False);
                Py_DECREF(attr);
                if (active) Py_RETURN_NONE;
            }
        }
        if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
                || amp_reg || keep_graph || graph_capture_active() || state_capture_active()
                || step_trace_active() || current_device() != device.index
                || PyList_GET_SIZE(grads) != count)
            Py_RETURN_NONE;
        const auto cur_requested = frontend_placement_request();
        if (cur_requested.explicit_backend && (cur_requested.device.backend != device.backend
                || cur_requested.device.index != device.index))
            Py_RETURN_NONE;
        if (!is_canonical_clip_type(type))
            Py_RETURN_NONE;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* obj = snapshot[i].obj;
        PyTypeObject* obj_tp = Py_TYPE(obj);
        if (PyList_GET_ITEM(grads, i) != obj
                || (obj_tp != type && obj_tp != &PyjtVarHolder.ht_type)
                || !is_canonical_clip_type(obj_tp)
                || !GET_INITED_FLAG(VarHolder, 1, obj))
            Py_RETURN_NONE;
        auto** attrs = _PyObject_GetDictPtr(obj);
        if (attrs && *attrs && has_blocking_instance_marker(*attrs))
            Py_RETURN_NONE;
        auto* holder = GET_RAW_PTR(VarHolder, obj);
        Var* value = holder->var;
        if (value != pinned_vars[i].ptr
                || holder->has_view_provenance() || holder->get_requires_grad()
                || holder->views || value->share_src || value->share_next
                || value->dtype() != ns_float32 || value->num <= 0
                || !value->is_contiguous() || value->storage_offset_bytes
                || !value->placement.explicit_backend || value->placement.device.backend != device.backend
                || value->placement.device.index != device.index
                || !seen.insert(value).second) Py_RETURN_NONE;
        holders.push_back(holder);
        inputs.push_back(value);
        shapes.push_back(value->shape);
        longest = std::max(longest, value->num);
    }
    const auto blocks = std::min<int64>(workspace_blocks, 1 + (longest - 1) / 2048);
    shapes.emplace_back(NanoVector{count * blocks});

    // This source is specialized only by arity. The result/source pointers
    // and max_norm remain runtime arguments.
    struct ClipSource {
        PyObject* source;
        const string* token;
        std::shared_ptr<CodeEntrySlot> entry;
    };
    // CodeOp's JIT key also specializes on input ranks; do not share a
    // cached entry across a different shape signature.
    const bool same_rank = std::all_of(shapes.begin() + 1, shapes.end() - 1,
        [&](const NanoVector& shape) { return shape.size() == shapes[1].size(); });
    static std::map<std::pair<Py_ssize_t, int>, ClipSource> sources;
    const auto key = std::make_pair(count, same_rank ? int(shapes[1].size()) : -1);
    auto found = sources.find(key);
    if (found == sources.end() || found->second.source != source) {
        USER_CHECK(PyTuple_CheckExact(source) && PyTuple_GET_SIZE(source) == 2);
        Py_ssize_t header_size, body_size;
        const auto* header = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(source, 0), &header_size);
        if (!header) return nullptr;
        const auto* body = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(source, 1), &body_size);
        if (!body) return nullptr;
        const auto& token = code_source_token(string(header, header_size), string(body, body_size));
        // Own the source tuple for the identity check. CodeOp itself needs
        // only the interned token, which outlives this bounded cache.
        if (sources.size() >= 256) {
            for (auto& item : sources) Py_DECREF(item.second.source);
            sources.clear();
            found = sources.end();
        }
        if (found != sources.end()) {
            Py_DECREF(found->second.source);
            sources.erase(found);
        }
        found = sources.emplace(key, ClipSource{source, &token, same_rank
            ? std::make_shared<CodeEntrySlot>() : nullptr}).first;
        Py_INCREF(source);
    }
    static auto build = op_constructor<vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&,
        vector<Var*>&&, const string*, const string*, CodeScalars&&, DataMap&&, string&&,
        std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
        std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");
    PyTensorFrontendScope frontend(snapshot[0].obj, nullptr, 0, false);
    CodeScalars scalars;
    scalars.push_back(max_norm);
    auto results = build(move(shapes), vector<NanoString>(count + 2, ns_float32), move(inputs),
                         nullptr, found->second.token, move(scalars), {}, "rocm",
                         found->second.entry, {}, "", {}, "", nullptr, nullptr);
    for (auto& result : results) result->set_stop_grad();
    for (Py_ssize_t i = 0; i < count; ++i) {
        VarHolder replacement(move(results[i + 1]));
        holders[i]->update(&replacement);
    }
    return to_py_object<VarHolder*>(new VarHolder(move(results[0])));
#else
    (void)grads; (void)tensor_type; (void)max_norm; (void)source;
    Py_RETURN_NONE;
#endif
}

PyObject* try_snapshot_cuda_step_output(PyObject* source, bool allow_grad, bool allow_direct) {
    if ((!runtime_flag_no_grad() && !allow_grad) || state_capture_active() || graph_capture_active()
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    Var* value = GET_RAW_PTR(VarHolder, source)->var;
    if (!value->is_finished() || !value->is_contiguous() || !value->size
            || !value->mem_ptr || !value->allocator || value->flag(VarFlags::_execution_failed))
        Py_RETURN_NONE;
    const Device device = allocation_device(value->allocator);
    if (!is_graph_accel_backend(device.backend)) Py_RETURN_NONE;

    PyTensorFrontendScope frontend(Py_TYPE(source));
    if (allow_direct && !allow_grad && value->is_stop_grad() && value->allocator->can_share()) {
        return to_py_object<VarHolder*>(new VarHolder(ready_storage_alias(GET_RAW_PTR(VarHolder, source))));
    }
    ExecutorEntryScope entry;
    VarPtr snapshot(value->shape, value->dtype());
    snapshot->placement = value->placement;
    snapshot->device_id = value->device_id;
    if (allow_grad && !runtime_flag_no_grad() && (value->dtype().is_float() || value->dtype().is_complex())) {
        snapshot->flags.set(NodeFlags::_stop_grad, 0);
        snapshot->set_flag(VarFlags::_requires_grad_disabled, 0);
    } else {
        snapshot->set_stop_grad();
    }
    // The snapshot is owned by the caller and may outlive the graph pool.
    CHECK(snapshot->alloc(get_regular_allocator(device, false)));
    backend_compute_stream_acquire();
    backend_copy(snapshot->mem_ptr, device, value->mem_ptr, device, value->size, true);
    if (device.index >= 0 && device.index < 64)
        backend_compute_stream_release(1ull << device.index);
    snapshot->finish_pending_liveness();
    return to_py_object<VarHolder*>(new VarHolder(move(snapshot)));
}

namespace {

constexpr const char* kReplayedResultGradError =
    "jt.grad: the loss depends on the result of a captured or replayed "
    "jt.capture_step call, which has no autograd history: its values were "
    "copied out of the recorded step, so the gradient that flows into the step "
    "would silently be dropped. Compute the gradient inside the step function, "
    "or call the step under jt.no_grad() (or with stop_grad inputs and "
    "parameters) to use its result as a constant.";

PyObject* make_replayed_result_obj(Var* val_var, PyTypeObject* py_type,
                                   const vector<Var*>& diff_vars) {
    vector<Var*> active;
    active.reserve(diff_vars.size());
    std::unordered_set<Var*> seen;
    seen.reserve(diff_vars.size());
    for (Var* src : diff_vars) {
        if (!src || src->is_stop_grad() || src->flag(VarFlags::_requires_grad_disabled))
            continue;
        if (seen.insert(src).second) active.push_back(src);
    }
    if (active.empty()) return nullptr;
    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
    PyTensorFrontendScope frontend(py_type);
    unique_ptr<VarHolder> taped(new VarHolder(make_tape(val_var)));
    GradCallback cb(
        [](int, Var**, int, VarPtr*) {
            throw std::runtime_error(kReplayedResultGradError);
        },
        []() {});
    new Tapes(move(active), taped.get(), move(cb));
    return to_py_object<VarHolder*>(taped.release());
}

constexpr const char* kFastCudaStepReplayCapsule = "jittor.fast_cuda_step_replay";
constexpr size_t kFastHostStateLimit = 4096;
constexpr int kFastHostStateMaxDepth = 64;

struct FastArgSlot {
    enum class Kind : uint8_t { Var, VarAlias, Scalar, Seq, Dict, Object };
    Kind kind = Kind::Scalar;
    PyTypeObject* py_type = nullptr; // owned ref for Var/Seq
    NanoVector shape;
    NanoString dtype;
    int input_idx = -1;
    PyObject* expected = nullptr; // owned ref for Scalar/Object
    vector<FastArgSlot> children;
    vector<std::pair<PyObject*, FastArgSlot>> dict_entries; // owned keys

    FastArgSlot() = default;
    FastArgSlot(const FastArgSlot&) = delete;
    FastArgSlot& operator=(const FastArgSlot&) = delete;
    FastArgSlot(FastArgSlot&& o) noexcept
        : kind(o.kind), py_type(o.py_type), shape(move(o.shape)), dtype(o.dtype),
          input_idx(o.input_idx), expected(o.expected), children(move(o.children)),
          dict_entries(move(o.dict_entries)) {
        o.py_type = nullptr;
        o.expected = nullptr;
    }
    FastArgSlot& operator=(FastArgSlot&& o) noexcept {
        if (this != &o) {
            release();
            kind = o.kind;
            py_type = o.py_type;
            shape = move(o.shape);
            dtype = o.dtype;
            input_idx = o.input_idx;
            expected = o.expected;
            children = move(o.children);
            dict_entries = move(o.dict_entries);
            o.py_type = nullptr;
            o.expected = nullptr;
        }
        return *this;
    }
    void release() {
        Py_XDECREF((PyObject*)py_type);
        Py_XDECREF(expected);
        for (auto& kv : dict_entries) Py_XDECREF(kv.first);
        py_type = nullptr;
        expected = nullptr;
        dict_entries.clear();
        children.clear();
    }
    ~FastArgSlot() { release(); }
};

struct FastKwargSlot {
    PyObject* key = nullptr; // owned ref
    FastArgSlot slot;

    FastKwargSlot() = default;
    FastKwargSlot(const FastKwargSlot&) = delete;
    FastKwargSlot& operator=(const FastKwargSlot&) = delete;
    FastKwargSlot(FastKwargSlot&& o) noexcept : key(o.key), slot(move(o.slot)) {
        o.key = nullptr;
    }
    FastKwargSlot& operator=(FastKwargSlot&& o) noexcept {
        if (this != &o) {
            Py_XDECREF(key);
            key = o.key;
            slot = move(o.slot);
            o.key = nullptr;
        }
        return *this;
    }
    ~FastKwargSlot() { Py_XDECREF(key); }
};

struct HostStateOp {
    enum class Kind : uint8_t {
        Scalar,
        VarIdentity,
        Seen,
        Seq,
        Dict,
        ObjIdentity,
        Object,
        KeyCheck,
        SlotRead,
        Missing,
    };
    Kind kind = Kind::Scalar;
    PyObject* obj = nullptr;      // owned ref
    PyTypeObject* type = nullptr; // owned ref
    int32_t count = 0;            // seen index / seq len / dict len / object dict len (-1 = no dict)
    int32_t aux = 0;              // n_slots for Object

    HostStateOp() = default;
    HostStateOp(const HostStateOp&) = delete;
    HostStateOp& operator=(const HostStateOp&) = delete;
    HostStateOp(HostStateOp&& o) noexcept
        : kind(o.kind), obj(o.obj), type(o.type), count(o.count), aux(o.aux) {
        o.obj = nullptr;
        o.type = nullptr;
    }
    HostStateOp& operator=(HostStateOp&& o) noexcept {
        if (this != &o) {
            Py_XDECREF(obj);
            Py_XDECREF((PyObject*)type);
            kind = o.kind;
            obj = o.obj;
            type = o.type;
            count = o.count;
            aux = o.aux;
            o.obj = nullptr;
            o.type = nullptr;
        }
        return *this;
    }
    ~HostStateOp() {
        Py_XDECREF(obj);
        Py_XDECREF((PyObject*)type);
    }
};

struct FastPtrGuard {
    PyObject* holder_obj = nullptr; // owned ref
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
};

struct FastScalarGuard {
    PyObject* holder_obj = nullptr; // owned ref
    VarHolder* holder = nullptr;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct FastFoldedLeaf {
    PyObject* holder_obj = nullptr; // owned ref
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct FastGradLeaf {
    PyObject* holder_obj = nullptr; // owned ref
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
    bool requires_grad = false;
};

struct FastConstInput {
    int input_idx = 0;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct CudaStepDirectOutState {
    std::thread::id owner_thread;
    bool multi_thread = false;
    uint64 creation_epoch = 0;
    uint64 last_direct_out_epoch = 0;
    // Keyed by (Var*, Var::id) so NodePool address reuse cannot alias a fresh
    // external caller Var with an earlier internal share-ring member.
    std::unordered_map<Var*, int64> internal_vars;
};

constexpr const char* kCudaStepDirectOutCapsuleName = "jittor.cuda_step_direct_out_state";

void destroy_cuda_step_direct_out_state(PyObject* capsule) {
    auto* ptr = static_cast<std::shared_ptr<CudaStepDirectOutState>*>(
        PyCapsule_GetPointer(capsule, kCudaStepDirectOutCapsuleName));
    delete ptr;
}

std::shared_ptr<CudaStepDirectOutState> make_direct_out_state(
    const vector<VarHolder*>& graph_outs, uint64 creation_epoch
) {
    auto st = std::make_shared<CudaStepDirectOutState>();
    st->owner_thread = std::this_thread::get_id();
    st->creation_epoch = creation_epoch;
    st->last_direct_out_epoch = creation_epoch;
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    for (VarHolder* h : graph_outs) {
        if (!h || !h->var) continue;
        Var* v = h->var;
        st->internal_vars[v] = v->id;
        if (Var* m = v->share_next) {
            while (m && m != v) {
                st->internal_vars[m] = m->id;
                m = m->share_next;
            }
        }
    }
    return st;
}

bool materialize_cuda_step_output_readers(const vector<VarHolder*>& graph_outs) {
    vector<Var*> written;
    written.reserve(graph_outs.size());
    for (VarHolder* h : graph_outs) {
        if (h && h->var) written.push_back(h->var);
    }
    if (written.empty()) return false;
    auto readers = saved_storage_readers(written);
    if (readers.empty()) return false;
    struct KeepZeroScope {
        int previous = keep_graph;
        KeepZeroScope() { keep_graph = 0; }
        ~KeepZeroScope() { keep_graph = previous; }
    } keep_zero;
    materialize_step_values(readers, false);
    return true;
}

// Detach live external share-ring aliases of `graph_outs` onto fresh regular
// CUDA buffers before overwriting `graph_outs` (or releasing the graph).
// Caller must hold ExecutorEntryScope and have acquired the compute stream if
// `stream_acquired` is true; otherwise this acquires/releases it on demand.
bool detach_and_bump_cuda_step_direct_outputs(
    CudaStepDirectOutState* st,
    const vector<VarHolder*>& graph_outs,
    bool force_detach,
    bool stream_acquired
) {
    if (!st) return false;
    const bool became_multi_thread = !st->multi_thread
        && std::this_thread::get_id() != st->owner_thread;
    if (became_multi_thread)
        st->multi_thread = true;
    const uint64 cur_epoch = g_cudagraph_step_epoch;
    const bool allow_direct = !force_detach && !st->multi_thread
        && (cur_epoch != st->creation_epoch);
    const bool need_cow = force_detach || became_multi_thread
        || (!st->multi_thread && cur_epoch != st->creation_epoch
            && cur_epoch == st->last_direct_out_epoch);
    auto is_internal = [&](Var* m) {
        auto it = st->internal_vars.find(m);
        return it != st->internal_vars.end() && it->second == m->id;
    };

    if (need_cow) {
        for (VarHolder* out_h : graph_outs) {
            Var* val = out_h ? out_h->var : nullptr;
            if (!val || !val->mem_ptr || !val->allocator) continue;
            Device dev = allocation_device(val->allocator);
            if (!is_graph_accel_backend(dev.backend)) continue;
            Allocator* old_alloc = val->allocator;
            size_t old_allocation = val->allocation;
            char* base_ptr = val->storage_span_bytes() == 0
                ? static_cast<char*>(val->mem_ptr)
                : static_cast<char*>(val->mem_ptr) - val->storage_offset_bytes;

            size_t total_bytes = 0;
            bool has_ext = false;
            {
                std::lock_guard<std::mutex> guard(share_ring_mutex());
                if (Var* m = val->share_next) {
                    size_t val_end = static_cast<size_t>(
                        (static_cast<char*>(val->mem_ptr) - base_ptr) + val->storage_span_bytes());
                    total_bytes = val_end;
                    while (m && m != val) {
                        if (!is_internal(m) && m->mem_ptr
                                && m->allocator == old_alloc && m->allocation == old_allocation) {
                            has_ext = true;
                            size_t m_end = static_cast<size_t>(
                                (static_cast<char*>(m->mem_ptr) - base_ptr) + m->storage_span_bytes());
                            if (m_end > total_bytes) total_bytes = m_end;
                        }
                        m = m->share_next;
                    }
                }
            }
            if (!has_ext || total_bytes == 0) continue;

            Allocator* reg_alloc = get_regular_allocator(dev, false);
            Allocation fresh(reg_alloc, total_bytes);
            if (!stream_acquired) backend_compute_stream_acquire();
            try {
                backend_copy(fresh.ptr, dev, base_ptr, dev, total_bytes, true);
            } catch (...) {
                if (!stream_acquired && dev.index >= 0 && dev.index < 64) {
                    try { backend_compute_stream_release(1ull << dev.index); } catch (...) {}
                }
                throw;
            }
            if (!stream_acquired && dev.index >= 0 && dev.index < 64)
                backend_compute_stream_release(1ull << dev.index);

            vector<Var*> ext_members;
            vector<size_t> offsets;
            vector<size_t> spans;
            {
                std::lock_guard<std::mutex> guard(share_ring_mutex());
                if (Var* m = val->share_next) {
                    while (m && m != val) {
                        Var* nxt = m->share_next;
                        if (!is_internal(m) && m->mem_ptr
                                && m->allocator == old_alloc && m->allocation == old_allocation) {
                            ext_members.push_back(m);
                        }
                        m = nxt;
                    }
                }
                if (!ext_members.empty()) {
                    offsets.resize(ext_members.size());
                    spans.resize(ext_members.size());
                    for (size_t k = 0; k < ext_members.size(); ++k) {
                        offsets[k] = static_cast<size_t>(
                            static_cast<char*>(ext_members[k]->mem_ptr) - base_ptr);
                        spans[k] = static_cast<size_t>(ext_members[k]->storage_span_bytes());
                        if (k > 0) {
                            CHECK(reg_alloc->share_with(spans[k], fresh.allocation, offsets[k]));
                        }
                    }
                    for (Var* ext : ext_members) share_group_unlink_locked(ext);
                    if (ext_members.size() >= 2) {
                        Var* head = ext_members[0];
                        head->share_next = head->share_prev = head;
                        for (size_t k = 1; k < ext_members.size(); ++k) {
                            Var* child = ext_members[k];
                            child->share_prev = head;
                            child->share_next = head->share_next;
                            head->share_next->share_prev = child;
                            head->share_next = child;
                        }
                    }
                    auto new_ver = StorageVersionPtr::make(ext_members[0]->id);
                    for (size_t k = 0; k < ext_members.size(); ++k) {
                        Var* ext = ext_members[k];
                        ext->mem_ptr = static_cast<char*>(fresh.ptr) + offsets[k];
                        if (spans[k] > 0) ext->storage_offset_bytes = offsets[k];
                        ext->storage_capacity_bytes = static_cast<int64>(total_bytes);
                        ext->allocation = fresh.allocation;
                        ext->allocator = reg_alloc;
                        ext->set_storage_version(new_ver);
                    }
                }
            }
            if (!ext_members.empty()) {
                for (size_t k = 0; k < ext_members.size(); ++k) {
                    old_alloc->free(base_ptr + offsets[k], spans[k], old_allocation);
                }
                fresh.ptr = nullptr;
                fresh.allocator = nullptr;
                fresh.allocation = 0;
            }
        }
    }

    if (!force_detach) {
        for (VarHolder* out_h : graph_outs) {
            if (out_h && out_h->var && out_h->var->peek_storage_version())
                out_h->var->note_storage_mutation();
        }
    }
    if (allow_direct) st->last_direct_out_epoch = cur_epoch;
    return allow_direct;
}

struct FastCudaStepReplay {
    int64 graph_handle = 0;
    int64 pool_handle = 0;
    BackendId backend = BackendId::Cpu;
    bool guard_external_backward = false;
    bool expect_no_grad = true;
    int output_kind = 3; // 0=single var, 1=tuple, 2=list, 3=list for _rebuild
    std::shared_ptr<CudaStepDirectOutState> direct_out_state;

    vector<FastArgSlot> pos_slots;
    vector<FastKwargSlot> kw_slots;
    vector<PyObject*> target_objs;
    vector<VarHolder*> targets;
    vector<PyObject*> pending_root_objs;
    vector<VarHolder*> pending_roots;
    vector<FastFoldedLeaf> folded_leaves;
    vector<FastGradLeaf> grad_leaves;
    vector<FastConstInput> const_inputs;
    vector<PyObject*> state_holder_objs;
    vector<VarHolder*> state_holders;
    vector<PyObject*> state_old_objs;
    vector<VarHolder*> state_olds;
    vector<Var*> state_old_vars;
    vector<PyObject*> obj_arg_roots;
    vector<vector<HostStateOp>> host_state_tapes;
    vector<PyObject*> seen_scratch;
    vector<FastPtrGuard> leaf_ptr_guards;
    vector<FastScalarGuard> scalar_guards;
    struct FastModuleMode {
        PyObject* weakref_obj = nullptr;
        bool expected = true;
    };
    vector<FastModuleMode> fast_module_modes;
    vector<std::pair<PyObject*, PyObject*>> guards;
    vector<PyObject*> prologue_hooks;
    vector<bool> out_requires_grad;
    vector<PyObject*> diff_leaf_objs;
    vector<VarHolder*> diff_leaves;
    vector<PyObject*> graph_out_objs;
    vector<VarHolder*> graph_outs;
    vector<PyTypeObject*> graph_out_types;

    ~FastCudaStepReplay() {
        for (auto* o : target_objs) Py_XDECREF(o);
        for (auto* o : pending_root_objs) Py_XDECREF(o);
        for (auto& fl : folded_leaves) Py_XDECREF(fl.holder_obj);
        for (auto& gl : grad_leaves) Py_XDECREF(gl.holder_obj);
        for (auto* o : state_holder_objs) Py_XDECREF(o);
        for (auto* o : state_old_objs) Py_XDECREF(o);
        for (auto* o : obj_arg_roots) Py_XDECREF(o);
        for (auto& pg : leaf_ptr_guards) Py_XDECREF(pg.holder_obj);
        for (auto& sg : scalar_guards) Py_XDECREF(sg.holder_obj);
        for (auto& fm : fast_module_modes) Py_XDECREF(fm.weakref_obj);
        for (auto& g : guards) {
            Py_XDECREF(g.first);
            Py_XDECREF(g.second);
        }
        for (auto* o : prologue_hooks) Py_XDECREF(o);
        for (auto* o : diff_leaf_objs) Py_XDECREF(o);
        for (auto* o : graph_out_objs) Py_XDECREF(o);
    }
};

void fast_cuda_step_replay_destructor(PyObject* capsule) {
    auto* state = static_cast<FastCudaStepReplay*>(
        PyCapsule_GetPointer(capsule, kFastCudaStepReplayCapsule));
    delete state;
}

bool parse_version3(PyObject* seq_obj, uint64& v0, uint64& v1, uint64& v2) {
    PyObjHolder seq(PySequence_Fast(seq_obj, "version sequence"));
    if (!seq.obj) { PyErr_Clear(); return false; }
    if (PySequence_Fast_GET_SIZE(seq.obj) != 3) return false;
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    v0 = PyLong_AsUnsignedLongLong(items[0]);
    v1 = PyLong_AsUnsignedLongLong(items[1]);
    v2 = PyLong_AsUnsignedLongLong(items[2]);
    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
    return true;
}

inline bool is_auto_scalar(PyObject* val) {
    return val == Py_None || PyBool_Check(val) || PyLong_CheckExact(val)
        || PyFloat_CheckExact(val) || PyUnicode_CheckExact(val);
}

inline bool same_scalar_or_key(PyObject* val, PyObject* expected) {
    if (val == expected) return true;
    if (Py_TYPE(val) != Py_TYPE(expected)) return false;
    int eq = PyObject_RichCompareBool(val, expected, Py_EQ);
    if (eq < 0) { PyErr_Clear(); return false; }
    return eq == 1;
}

bool build_arg_slot(PyObject* val, int& next_input_idx,
                    std::unordered_map<VarHolder*, int>& seen_vars,
                    FastArgSlot& out, int depth = 0) {
    if (depth > 16) return false;
    if (PyObject_TypeCheck(val, &PyjtVarHolder.ht_type)) {
        auto* vh = GET_RAW_PTR(VarHolder, val);
        auto it = seen_vars.find(vh);
        if (it != seen_vars.end()) {
            out.kind = FastArgSlot::Kind::VarAlias;
            out.input_idx = it->second;
            return true;
        }
        out.kind = FastArgSlot::Kind::Var;
        out.py_type = Py_TYPE(val);
        Py_INCREF((PyObject*)out.py_type);
        out.shape = vh->var->shape;
        out.dtype = vh->var->dtype();
        out.input_idx = next_input_idx++;
        seen_vars.emplace(vh, out.input_idx);
        return true;
    }
    if (is_auto_scalar(val)) {
        out.kind = FastArgSlot::Kind::Scalar;
        Py_INCREF(val);
        out.expected = val;
        return true;
    }
    if (PyTuple_CheckExact(val) || PyList_CheckExact(val)) {
        out.kind = FastArgSlot::Kind::Seq;
        out.py_type = Py_TYPE(val);
        Py_INCREF((PyObject*)out.py_type);
        const bool is_tuple = PyTuple_CheckExact(val);
        Py_ssize_t n = is_tuple ? PyTuple_GET_SIZE(val) : PyList_GET_SIZE(val);
        out.children.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = is_tuple ? PyTuple_GET_ITEM(val, i) : PyList_GET_ITEM(val, i);
            FastArgSlot child;
            if (!build_arg_slot(item, next_input_idx, seen_vars, child, depth + 1)) return false;
            out.children.push_back(move(child));
        }
        return true;
    }
    if (PyDict_CheckExact(val)) {
        out.kind = FastArgSlot::Kind::Dict;
        out.dict_entries.reserve(PyDict_GET_SIZE(val));
        PyObject *k = nullptr, *v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(val, &pos, &k, &v)) {
            if (!is_auto_scalar(k)) return false;
            FastArgSlot child;
            if (!build_arg_slot(v, next_input_idx, seen_vars, child, depth + 1)) return false;
            Py_INCREF(k);
            out.dict_entries.emplace_back(k, move(child));
        }
        return true;
    }
    // Arbitrary Python object argument matched by exact identity (mirrors
    // `_spec`'s `("other", type.__name__, id(value))` while keeping it alive).
    out.kind = FastArgSlot::Kind::Object;
    Py_INCREF(val);
    out.expected = val;
    return true;
}

bool match_arg_slot(PyObject* val, const FastArgSlot& slot, bool guard_external_backward,
                    vector<VarHolder*>* given) {
    switch (slot.kind) {
        case FastArgSlot::Kind::Var: {
            if (Py_TYPE(val) != slot.py_type) return false;
            auto* vh = GET_RAW_PTR(VarHolder, val);
            if (guard_external_backward && vh->get_requires_grad()) return false;
            Var* v = vh->var;
            if (v->shape != slot.shape || v->dtype() != slot.dtype) return false;
            if (given) {
                for (int k = 0; k < slot.input_idx; ++k) {
                    if ((*given)[k] == vh) return false;
                }
                (*given)[slot.input_idx] = vh;
            }
            return true;
        }
        case FastArgSlot::Kind::VarAlias: {
            if (!PyObject_TypeCheck(val, &PyjtVarHolder.ht_type)) return false;
            if (!given) return false;
            return GET_RAW_PTR(VarHolder, val) == (*given)[slot.input_idx];
        }
        case FastArgSlot::Kind::Scalar:
            return same_scalar_or_key(val, slot.expected);
        case FastArgSlot::Kind::Object:
            return val == slot.expected;
        case FastArgSlot::Kind::Seq: {
            if (Py_TYPE(val) != slot.py_type) return false;
            const bool is_tuple = PyTuple_CheckExact(val);
            Py_ssize_t n = is_tuple ? PyTuple_GET_SIZE(val) : PyList_GET_SIZE(val);
            if (n != (Py_ssize_t)slot.children.size()) return false;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = is_tuple ? PyTuple_GET_ITEM(val, i) : PyList_GET_ITEM(val, i);
                if (!match_arg_slot(item, slot.children[i], guard_external_backward, given))
                    return false;
            }
            return true;
        }
        case FastArgSlot::Kind::Dict: {
            if (!PyDict_CheckExact(val)
                    || PyDict_GET_SIZE(val) != (Py_ssize_t)slot.dict_entries.size())
                return false;
            PyObject *k = nullptr, *v = nullptr;
            Py_ssize_t pos = 0;
            size_t idx = 0;
            while (PyDict_Next(val, &pos, &k, &v)) {
                if (idx >= slot.dict_entries.size()) return false;
                if (!same_scalar_or_key(k, slot.dict_entries[idx].first)) return false;
                if (!match_arg_slot(v, slot.dict_entries[idx].second,
                                    guard_external_backward, given))
                    return false;
                ++idx;
            }
            return idx == slot.dict_entries.size();
        }
    }
    return false;
}

bool match_call_args(const FastCudaStepReplay& state, PyObject* args, PyObject* kwargs,
                     vector<VarHolder*>* given) {
    if (!PyTuple_Check(args) || PyTuple_GET_SIZE(args) != (Py_ssize_t)state.pos_slots.size())
        return false;
    if (kwargs == nullptr || kwargs == Py_None) {
        if (!state.kw_slots.empty()) return false;
    } else {
        if (!PyDict_Check(kwargs)
                || PyDict_GET_SIZE(kwargs) != (Py_ssize_t)state.kw_slots.size())
            return false;
    }
    for (size_t i = 0; i < state.pos_slots.size(); ++i) {
        if (!match_arg_slot(PyTuple_GET_ITEM(args, i), state.pos_slots[i],
                            state.guard_external_backward, given))
            return false;
    }
    if (!state.kw_slots.empty()) {
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        size_t idx = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            if (idx >= state.kw_slots.size()) return false;
            const auto& kw = state.kw_slots[idx];
            if (!same_scalar_or_key(key, kw.key)) return false;
            if (!match_arg_slot(val, kw.slot, state.guard_external_backward, given))
                return false;
            ++idx;
        }
        if (idx != state.kw_slots.size()) return false;
    }
    return true;
}

PyObject* host_state_dict_key() {
    static PyObject* k = PyUnicode_InternFromString("__dict__");
    return k;
}

PyObject* host_state_slots_key() {
    static PyObject* k = PyUnicode_InternFromString("__slots__");
    return k;
}

PyObject* host_state_weakref_key() {
    static PyObject* k = PyUnicode_InternFromString("__weakref__");
    return k;
}

bool build_host_state_node(PyObject* value, vector<HostStateOp>& tape,
                           vector<PyObject*>& seen, size_t& budget, int depth) {
    if (depth > kFastHostStateMaxDepth || budget > kFastHostStateLimit) return false;
    if (is_auto_scalar(value)) {
        ++budget;
        HostStateOp op;
        op.kind = HostStateOp::Kind::Scalar;
        Py_INCREF(value);
        op.obj = value;
        tape.push_back(move(op));
        return true;
    }
    if (PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)) {
        ++budget;
        HostStateOp op;
        op.kind = HostStateOp::Kind::VarIdentity;
        Py_INCREF(value);
        op.obj = value;
        tape.push_back(move(op));
        return true;
    }
    for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] == value) {
            ++budget;
            HostStateOp op;
            op.kind = HostStateOp::Kind::Seen;
            op.count = (int32_t)i;
            tape.push_back(move(op));
            return true;
        }
    }
    seen.push_back(value);
    ++budget; // type entry
    if (budget > kFastHostStateLimit) return false;

    if (PyTuple_CheckExact(value) || PyList_CheckExact(value)) {
        const bool is_tuple = PyTuple_CheckExact(value);
        Py_ssize_t n = is_tuple ? PyTuple_GET_SIZE(value) : PyList_GET_SIZE(value);
        ++budget; // len entry
        HostStateOp op;
        op.kind = HostStateOp::Kind::Seq;
        op.type = Py_TYPE(value);
        Py_INCREF((PyObject*)op.type);
        op.count = (int32_t)n;
        tape.push_back(move(op));
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = is_tuple ? PyTuple_GET_ITEM(value, i) : PyList_GET_ITEM(value, i);
            if (!build_host_state_node(item, tape, seen, budget, depth + 1)) return false;
        }
        return true;
    }
    if (PyDict_CheckExact(value)) {
        Py_ssize_t n = PyDict_GET_SIZE(value);
        ++budget; // len entry
        HostStateOp op;
        op.kind = HostStateOp::Kind::Dict;
        op.count = (int32_t)n;
        tape.push_back(move(op));
        PyObject *k = nullptr, *v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(value, &pos, &k, &v)) {
            if (!build_host_state_node(k, tape, seen, budget, depth + 1)) return false;
            if (!build_host_state_node(v, tape, seen, budget, depth + 1)) return false;
        }
        return true;
    }
    if (PyType_Check(value) || PyCallable_Check(value)) {
        ++budget;
        HostStateOp op;
        op.kind = HostStateOp::Kind::ObjIdentity;
        op.type = Py_TYPE(value);
        Py_INCREF((PyObject*)op.type);
        Py_INCREF(value);
        op.obj = value;
        tape.push_back(move(op));
        return true;
    }

    PyTypeObject* kind = Py_TYPE(value);
    PyObjHolder attrs;
    PyObject* raw_attrs = PyObject_GetAttr(value, host_state_dict_key());
    if (!raw_attrs) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); return false; }
        PyErr_Clear();
    } else if (raw_attrs == Py_None) {
        Py_DECREF(raw_attrs);
    } else {
        attrs.obj = raw_attrs;
        PyObject** dptr = _PyObject_GetDictPtr(value);
        if (!dptr || *dptr != attrs.obj || !PyDict_CheckExact(attrs.obj))
            return false;
    }

    vector<PyObjHolder> slots;
    PyObject* mro = kind->tp_mro;
    if (!mro || !PyTuple_Check(mro)) return false;
    Py_ssize_t nmro = PyTuple_GET_SIZE(mro);
    for (Py_ssize_t i = 0; i < nmro; ++i) {
        PyObject* cls = PyTuple_GET_ITEM(mro, i);
        PyObject* raw_sl = PyObject_GetAttr(cls, host_state_slots_key());
        if (!raw_sl) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); return false; }
            PyErr_Clear();
            continue;
        }
        PyObjHolder sl(raw_sl);
        if (PyUnicode_Check(sl.obj)) return false; // unusual str __slots__; let Python handle
        PyObject* raw_seq = PySequence_Fast(sl.obj, "slots");
        if (!raw_seq) { PyErr_Clear(); return false; }
        PyObjHolder seq(raw_seq);
        Py_ssize_t ns = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        for (Py_ssize_t j = 0; j < ns; ++j) {
            if (!PyUnicode_Check(items[j])) return false;
            if (PyUnicode_Compare(items[j], host_state_dict_key()) == 0
                    || PyUnicode_Compare(items[j], host_state_weakref_key()) == 0)
                continue;
            Py_INCREF(items[j]);
            slots.emplace_back(items[j]);
        }
    }

    if (!attrs.obj && slots.empty()) {
        ++budget;
        HostStateOp op;
        op.kind = HostStateOp::Kind::ObjIdentity;
        op.type = kind;
        Py_INCREF((PyObject*)op.type);
        Py_INCREF(value);
        op.obj = value;
        tape.push_back(move(op));
        return true;
    }

    HostStateOp obj_op;
    obj_op.kind = HostStateOp::Kind::Object;
    obj_op.type = kind;
    Py_INCREF((PyObject*)obj_op.type);
    obj_op.count = attrs.obj ? (int32_t)PyDict_GET_SIZE(attrs.obj) : -1;
    obj_op.aux = (int32_t)slots.size();
    if (attrs.obj) ++budget; // len(attrs)
    tape.push_back(move(obj_op));

    if (attrs.obj) {
        PyObject *k = nullptr, *v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(attrs.obj, &pos, &k, &v)) {
            ++budget;
            HostStateOp kop;
            kop.kind = HostStateOp::Kind::KeyCheck;
            Py_INCREF(k);
            kop.obj = k;
            tape.push_back(move(kop));
            if (!build_host_state_node(v, tape, seen, budget, depth + 1)) return false;
        }
    }
    for (const auto& sname_holder : slots) {
        PyObject* sname = sname_holder.obj;
        ++budget;
        HostStateOp sop;
        sop.kind = HostStateOp::Kind::SlotRead;
        Py_INCREF(sname);
        sop.obj = sname;
        tape.push_back(move(sop));
        PyObject* raw_sval = PyObject_GetAttr(value, sname);
        if (!raw_sval) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); return false; }
            PyErr_Clear();
            ++budget;
            HostStateOp mop;
            mop.kind = HostStateOp::Kind::Missing;
            tape.push_back(move(mop));
        } else {
            PyObjHolder sval(raw_sval);
            if (!build_host_state_node(sval.obj, tape, seen, budget, depth + 1)) return false;
        }
    }
    return budget <= kFastHostStateLimit;
}

bool verify_host_state_node(PyObject* value, const vector<HostStateOp>& tape,
                            size_t& pc, vector<PyObject*>& seen) {
    if (pc >= tape.size()) return false;
    if (is_auto_scalar(value)) {
        const auto& op = tape[pc++];
        return op.kind == HostStateOp::Kind::Scalar && same_scalar_or_key(value, op.obj);
    }
    if (PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)) {
        const auto& op = tape[pc++];
        return op.kind == HostStateOp::Kind::VarIdentity && value == op.obj;
    }
    for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] == value) {
            const auto& op = tape[pc++];
            return op.kind == HostStateOp::Kind::Seen && op.count == (int32_t)i;
        }
    }
    seen.push_back(value);
    const auto& op = tape[pc++];
    switch (op.kind) {
        case HostStateOp::Kind::Seq: {
            if (Py_TYPE(value) != op.type) return false;
            const bool is_tuple = PyTuple_CheckExact(value);
            Py_ssize_t n = is_tuple ? PyTuple_GET_SIZE(value) : PyList_GET_SIZE(value);
            if (n != (Py_ssize_t)op.count) return false;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = is_tuple ? PyTuple_GET_ITEM(value, i) : PyList_GET_ITEM(value, i);
                if (!verify_host_state_node(item, tape, pc, seen)) return false;
            }
            return true;
        }
        case HostStateOp::Kind::Dict: {
            if (!PyDict_CheckExact(value) || PyDict_GET_SIZE(value) != (Py_ssize_t)op.count)
                return false;
            PyObject *k = nullptr, *v = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(value, &pos, &k, &v)) {
                if (!verify_host_state_node(k, tape, pc, seen)) return false;
                if (!verify_host_state_node(v, tape, pc, seen)) return false;
            }
            return true;
        }
        case HostStateOp::Kind::ObjIdentity:
            return Py_TYPE(value) == op.type && value == op.obj;
        case HostStateOp::Kind::Object: {
            if (Py_TYPE(value) != op.type) return false;
            if (op.count >= 0) {
                PyObject** dptr = _PyObject_GetDictPtr(value);
                if (!dptr || !*dptr || !PyDict_CheckExact(*dptr)
                        || PyDict_GET_SIZE(*dptr) != (Py_ssize_t)op.count)
                    return false;
                PyObject *k = nullptr, *v = nullptr;
                Py_ssize_t pos = 0;
                while (PyDict_Next(*dptr, &pos, &k, &v)) {
                    if (pc >= tape.size()) return false;
                    const auto& kop = tape[pc++];
                    if (kop.kind != HostStateOp::Kind::KeyCheck
                            || !same_scalar_or_key(k, kop.obj))
                        return false;
                    if (!verify_host_state_node(v, tape, pc, seen)) return false;
                }
            } else {
                PyObject** dptr = _PyObject_GetDictPtr(value);
                if (dptr && *dptr) return false;
            }
            for (int32_t s = 0; s < op.aux; ++s) {
                if (pc >= tape.size()) return false;
                const auto& sop = tape[pc++];
                if (sop.kind != HostStateOp::Kind::SlotRead) return false;
                PyObject* raw_sval = PyObject_GetAttr(value, sop.obj);
                if (!raw_sval) {
                    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); return false; }
                    PyErr_Clear();
                    if (pc >= tape.size() || tape[pc++].kind != HostStateOp::Kind::Missing)
                        return false;
                } else {
                    PyObjHolder sval(raw_sval);
                    if (!verify_host_state_node(sval.obj, tape, pc, seen)) return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

PyObject* tag_replayed_result(PyObject* value, PyObject* sources) {
    if (!PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)) {
        Py_INCREF(value);
        return value;
    }
    PyObjHolder seq(PySequence_Fast(sources, "sources"));
    if (!seq.obj) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    vector<Var*> diff_vars;
    diff_vars.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type))
            diff_vars.push_back(GET_RAW_PTR(VarHolder, items[i])->var);
    }
    PyObject* tagged = make_replayed_result_obj(
        GET_RAW_PTR(VarHolder, value)->var, Py_TYPE(value), diff_vars);
    if (!tagged) {
        Py_INCREF(value);
        return value;
    }
    return tagged;
}

PyObject* create_cuda_step_direct_out_state(PyObject* graph_outs, uint64 creation_epoch) {
    PyObjHolder seq(PySequence_Fast(graph_outs, "graph_outs"));
    if (!seq.obj) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    vector<VarHolder*> ptrs;
    ptrs.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type))
            ptrs.push_back(GET_RAW_PTR(VarHolder, items[i]));
    }
    auto* holder = new std::shared_ptr<CudaStepDirectOutState>(
        make_direct_out_state(ptrs, creation_epoch));
    PyObject* cap = PyCapsule_New(holder, kCudaStepDirectOutCapsuleName,
                                  destroy_cuda_step_direct_out_state);
    if (!cap) delete holder;
    return cap;
}

bool prepare_cuda_step_direct_outputs(PyObject* state_capsule, PyObject* graph_outs,
                                      bool force_detach) {
    if (!state_capsule || state_capsule == Py_None
            || !PyCapsule_IsValid(state_capsule, kCudaStepDirectOutCapsuleName))
        return false;
    auto* sp = static_cast<std::shared_ptr<CudaStepDirectOutState>*>(
        PyCapsule_GetPointer(state_capsule, kCudaStepDirectOutCapsuleName));
    if (!sp || !*sp) return false;
    PyObjHolder seq(PySequence_Fast(graph_outs, "graph_outs"));
    if (!seq.obj) {
        PyErr_Clear();
        return false;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    vector<VarHolder*> ptrs;
    ptrs.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type))
            ptrs.push_back(GET_RAW_PTR(VarHolder, items[i]));
    }
    ExecutorEntryScope entry;
    materialize_cuda_step_output_readers(ptrs);
    return detach_and_bump_cuda_step_direct_outputs(sp->get(), ptrs, force_detach, false);
}

PyObject* build_fast_cuda_step_replay(
    int64 graph_handle, int64 pool_handle, bool guard_external_backward,
    bool expect_no_grad, PyObject* pos_args, PyObject* kwargs, PyObject* targets,
    PyObject* pending_roots, PyObject* folded_leaves, PyObject* grad_leaves,
    PyObject* const_inputs, PyObject* state_holders, PyObject* state_olds,
    PyObject* guards, PyObject* prologue_hooks, PyObject* out_requires_grad,
    PyObject* diff_leaves, PyObject* graph_outs, int output_kind,
    PyObject* object_arguments, PyObject* scalar_guards, PyObject* leaf_ptr_guards,
    PyObject* direct_out_state, PyObject* fast_module_modes) {
    if (!graph_handle || output_kind < 0 || output_kind > 3) Py_RETURN_NONE;
    if (!PyTuple_Check(pos_args)) Py_RETURN_NONE;
    if (kwargs != Py_None && !PyDict_Check(kwargs)) Py_RETURN_NONE;

    unique_ptr<FastCudaStepReplay> state(new FastCudaStepReplay());
    state->graph_handle = graph_handle;
    state->pool_handle = pool_handle;
    state->backend = accelerator_backend_id();
    state->guard_external_backward = guard_external_backward;
    state->expect_no_grad = expect_no_grad;
    state->output_kind = output_kind;

    int next_input_idx = 0;
    std::unordered_map<VarHolder*, int> seen_vars;
    Py_ssize_t n_pos = PyTuple_GET_SIZE(pos_args);
    state->pos_slots.reserve(n_pos);
    for (Py_ssize_t i = 0; i < n_pos; ++i) {
        FastArgSlot slot;
        if (!build_arg_slot(PyTuple_GET_ITEM(pos_args, i), next_input_idx, seen_vars, slot))
            Py_RETURN_NONE;
        state->pos_slots.push_back(move(slot));
    }
    if (kwargs != Py_None) {
        Py_ssize_t n_kw = PyDict_GET_SIZE(kwargs);
        state->kw_slots.reserve(n_kw);
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            if (!PyUnicode_CheckExact(key)) Py_RETURN_NONE;
            FastKwargSlot kw;
            if (!build_arg_slot(val, next_input_idx, seen_vars, kw.slot)) Py_RETURN_NONE;
            Py_INCREF(key);
            kw.key = key;
            state->kw_slots.push_back(move(kw));
        }
    }

    auto collect_var_holders = [](PyObject* seq_obj, vector<PyObject*>& objs,
                                  vector<VarHolder*>& ptrs) -> bool {
        PyObjHolder seq(PySequence_Fast(seq_obj, "var sequence"));
        if (!seq.obj) { PyErr_Clear(); return false; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        objs.reserve(n);
        ptrs.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type)) return false;
            Py_INCREF(items[i]);
            objs.push_back(items[i]);
            ptrs.push_back(GET_RAW_PTR(VarHolder, items[i]));
        }
        return true;
    };

    if (!collect_var_holders(targets, state->target_objs, state->targets)) Py_RETURN_NONE;
    if ((int)state->targets.size() != next_input_idx) Py_RETURN_NONE;
    if (!collect_var_holders(pending_roots, state->pending_root_objs, state->pending_roots))
        Py_RETURN_NONE;
    if (!collect_var_holders(graph_outs, state->graph_out_objs, state->graph_outs))
        Py_RETURN_NONE;
    if (output_kind == 0 && state->graph_outs.size() != 1) Py_RETURN_NONE;
    state->graph_out_types.reserve(state->graph_out_objs.size());
    for (PyObject* o : state->graph_out_objs) state->graph_out_types.push_back(Py_TYPE(o));
    if (direct_out_state && direct_out_state != Py_None
            && PyCapsule_IsValid(direct_out_state, kCudaStepDirectOutCapsuleName)) {
        auto* sp = static_cast<std::shared_ptr<CudaStepDirectOutState>*>(
            PyCapsule_GetPointer(direct_out_state, kCudaStepDirectOutCapsuleName));
        if (sp && *sp) state->direct_out_state = *sp;
    }
    if (!state->direct_out_state) {
        state->direct_out_state = make_direct_out_state(state->graph_outs, g_cudagraph_step_epoch);
    }

    if (state_holders != Py_None && state_olds != Py_None) {
        if (!collect_var_holders(state_holders, state->state_holder_objs, state->state_holders))
            Py_RETURN_NONE;
        if (!collect_var_holders(state_olds, state->state_old_objs, state->state_olds))
            Py_RETURN_NONE;
        if (state->state_holders.size() != state->state_olds.size()) Py_RETURN_NONE;
        state->state_old_vars.reserve(state->state_olds.size());
        for (VarHolder* h : state->state_olds) state->state_old_vars.push_back(h->var);
    }

    if (guards != Py_None) {
        PyObjHolder seq(PySequence_Fast(guards, "guards"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->guards.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder pair(PySequence_Fast(items[i], "guard"));
            if (!pair.obj || PySequence_Fast_GET_SIZE(pair.obj) != 2) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** kv = PySequence_Fast_ITEMS(pair.obj);
            if (!PyCallable_Check(kv[0])) Py_RETURN_NONE;
            Py_INCREF(kv[0]);
            Py_INCREF(kv[1]);
            state->guards.emplace_back(kv[0], kv[1]);
        }
    }

    if (prologue_hooks != Py_None) {
        PyObjHolder seq(PySequence_Fast(prologue_hooks, "prologue_hooks"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->prologue_hooks.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyCallable_Check(items[i])) Py_RETURN_NONE;
            Py_INCREF(items[i]);
            state->prologue_hooks.push_back(items[i]);
        }
    }

    state->out_requires_grad.assign(state->graph_outs.size(), false);
    if (out_requires_grad != Py_None) {
        PyObjHolder seq(PySequence_Fast(out_requires_grad, "out_requires_grad"));
        if (!seq.obj || PySequence_Fast_GET_SIZE(seq.obj) != (Py_ssize_t)state->graph_outs.size()) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        for (size_t i = 0; i < state->graph_outs.size(); ++i) {
            int req = PyObject_IsTrue(items[i]);
            if (req < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            state->out_requires_grad[i] = (req != 0);
        }
    }

    if (diff_leaves != Py_None) {
        if (!collect_var_holders(diff_leaves, state->diff_leaf_objs, state->diff_leaves))
            Py_RETURN_NONE;
    }

    if (folded_leaves != Py_None) {
        PyObjHolder seq(PySequence_Fast(folded_leaves, "folded_leaves"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->folded_leaves.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder entry(PySequence_Fast(items[i], "folded_leaf"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 3) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** f = PySequence_Fast_ITEMS(entry.obj);
            if (!PyObject_TypeCheck(f[0], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            int64 ptr = PyLong_AsLongLong(f[1]);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            FastFoldedLeaf fl;
            if (!parse_version3(f[2], fl.var_id, fl.identity, fl.version)) Py_RETURN_NONE;
            Py_INCREF(f[0]);
            fl.holder_obj = f[0];
            fl.holder = GET_RAW_PTR(VarHolder, f[0]);
            fl.var_ptr = ptr;
            state->folded_leaves.push_back(fl);
        }
    }

    if (grad_leaves != Py_None && PySequence_Size(grad_leaves) > 0) {
        PyObjHolder outer(PySequence_Fast(grad_leaves, "grad_leaves"));
        if (!outer.obj || PySequence_Fast_GET_SIZE(outer.obj) != 3) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        PyObject** parts = PySequence_Fast_ITEMS(outer.obj);
        PyObjHolder lseq(PySequence_Fast(parts[0], "leaves"));
        PyObjHolder pseq(PySequence_Fast(parts[1], "ptrs"));
        PyObjHolder rseq(PySequence_Fast(parts[2], "reqs"));
        if (!lseq.obj || !pseq.obj || !rseq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(lseq.obj);
        if (PySequence_Fast_GET_SIZE(pseq.obj) != n || PySequence_Fast_GET_SIZE(rseq.obj) != n)
            Py_RETURN_NONE;
        PyObject** li = PySequence_Fast_ITEMS(lseq.obj);
        PyObject** pi = PySequence_Fast_ITEMS(pseq.obj);
        PyObject** ri = PySequence_Fast_ITEMS(rseq.obj);
        state->grad_leaves.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyObject_TypeCheck(li[i], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            int64 ptr = PyLong_AsLongLong(pi[i]);
            int req = PyObject_IsTrue(ri[i]);
            if (PyErr_Occurred() || req < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            FastGradLeaf gl;
            Py_INCREF(li[i]);
            gl.holder_obj = li[i];
            gl.holder = GET_RAW_PTR(VarHolder, li[i]);
            gl.var_ptr = ptr;
            gl.requires_grad = (req != 0);
            state->grad_leaves.push_back(gl);
        }
    } else if (PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    if (const_inputs != Py_None) {
        PyObjHolder seq(PySequence_Fast(const_inputs, "const_inputs"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->const_inputs.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder entry(PySequence_Fast(items[i], "const_input"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 2) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** c = PySequence_Fast_ITEMS(entry.obj);
            long idx = PyLong_AsLong(c[0]);
            if (PyErr_Occurred() || idx < 0 || idx >= (long)state->targets.size()) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            FastConstInput ci;
            ci.input_idx = (int)idx;
            if (!parse_version3(c[1], ci.var_id, ci.identity, ci.version)) Py_RETURN_NONE;
            state->const_inputs.push_back(ci);
        }
    }

    auto append_ptr_guards = [&](PyObject* seq_obj) -> bool {
        PyObjHolder seq(PySequence_Fast(seq_obj, "ptr_guards"));
        if (!seq.obj) { PyErr_Clear(); return false; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->leaf_ptr_guards.reserve(state->leaf_ptr_guards.size() + n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder pair(PySequence_Fast(items[i], "ptr_guard"));
            if (!pair.obj || PySequence_Fast_GET_SIZE(pair.obj) != 2) {
                PyErr_Clear();
                return false;
            }
            PyObject** kv = PySequence_Fast_ITEMS(pair.obj);
            if (!PyObject_TypeCheck(kv[0], &PyjtVarHolder.ht_type)) return false;
            int64 ptr = PyLong_AsLongLong(kv[1]);
            if (PyErr_Occurred()) { PyErr_Clear(); return false; }
            FastPtrGuard pg;
            Py_INCREF(kv[0]);
            pg.holder_obj = kv[0];
            pg.holder = GET_RAW_PTR(VarHolder, kv[0]);
            pg.var_ptr = ptr;
            state->leaf_ptr_guards.push_back(pg);
        }
        return true;
    };

    if (object_arguments != nullptr && object_arguments != Py_None) {
        PyObjHolder tuple_obj(PySequence_Fast(object_arguments, "object_arguments"));
        if (!tuple_obj.obj || PySequence_Fast_GET_SIZE(tuple_obj.obj) != 2) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        PyObject** parts = PySequence_Fast_ITEMS(tuple_obj.obj);
        PyObjHolder objs(PySequence_Fast(parts[0], "objects"));
        if (!objs.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n_objs = PySequence_Fast_GET_SIZE(objs.obj);
        PyObject** obj_items = PySequence_Fast_ITEMS(objs.obj);
        state->obj_arg_roots.reserve(n_objs);
        state->host_state_tapes.reserve(n_objs);
        size_t budget = 0;
        for (Py_ssize_t i = 0; i < n_objs; ++i) {
            vector<HostStateOp> tape;
            vector<PyObject*> seen;
            if (!build_host_state_node(obj_items[i], tape, seen, budget, 0))
                Py_RETURN_NONE;
            Py_INCREF(obj_items[i]);
            state->obj_arg_roots.push_back(obj_items[i]);
            state->host_state_tapes.push_back(move(tape));
        }
        if (parts[1] != Py_None && !append_ptr_guards(parts[1]))
            Py_RETURN_NONE;
    }

    if (leaf_ptr_guards != nullptr && leaf_ptr_guards != Py_None) {
        if (!append_ptr_guards(leaf_ptr_guards))
            Py_RETURN_NONE;
    }

    if (scalar_guards != nullptr && scalar_guards != Py_None) {
        PyObjHolder seq(PySequence_Fast(scalar_guards, "scalar_guards"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->scalar_guards.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder entry(PySequence_Fast(items[i], "scalar_guard"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 2) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** sg = PySequence_Fast_ITEMS(entry.obj);
            if (!PyObject_TypeCheck(sg[0], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            FastScalarGuard g;
            if (!parse_version3(sg[1], g.var_id, g.identity, g.version)) Py_RETURN_NONE;
            Py_INCREF(sg[0]);
            g.holder_obj = sg[0];
            g.holder = GET_RAW_PTR(VarHolder, sg[0]);
            state->scalar_guards.push_back(g);
        }
    }

    if (fast_module_modes != nullptr && fast_module_modes != Py_None) {
        NullablePyObj seq(PySequence_Fast(fast_module_modes, "fast_module_modes"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->fast_module_modes.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj pair(PySequence_Fast(items[i], "fast_module_mode"));
            if (!pair.obj || PySequence_Fast_GET_SIZE(pair.obj) != 2) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** kv = PySequence_Fast_ITEMS(pair.obj);
            if (!PyWeakref_CheckRef(kv[0])) Py_RETURN_NONE;
            int exp = PyObject_IsTrue(kv[1]);
            if (exp < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            Py_INCREF(kv[0]);
            state->fast_module_modes.push_back({kv[0], exp != 0});
        }
    }

    PyObject* cap = PyCapsule_New(
        state.get(), kFastCudaStepReplayCapsule, fast_cuda_step_replay_destructor);
    if (!cap) return nullptr;
    state.release();
    return cap;
}

bool match_fast_cuda_step_replay_args(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    auto* state = static_cast<FastCudaStepReplay*>(
        PyCapsule_GetPointer(capsule, kFastCudaStepReplayCapsule));
    if (!state) { PyErr_Clear(); return false; }
    if (bool(runtime_flag_no_grad()) != state->expect_no_grad) return false;
    vector<VarHolder*> given(state->targets.size(), nullptr);
    return match_call_args(*state, args, kwargs, &given);
}

PyObject* try_fast_cuda_step_replay(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    const BackendId backend = accelerator_backend_id();
    if (graph_capture_active() || state_capture_active()
            || !runtime_flag_use_cuda()
            || backend == BackendId::Cpu || !backend_graph_supported())
        Py_RETURN_NONE;
    auto* state = static_cast<FastCudaStepReplay*>(
        PyCapsule_GetPointer(capsule, kFastCudaStepReplayCapsule));
    if (!state) { PyErr_Clear(); Py_RETURN_NONE; }
    if (state->backend != backend || bool(runtime_flag_no_grad()) != state->expect_no_grad)
        Py_RETURN_NONE;

    const size_t n_inputs = state->targets.size();
    vector<VarHolder*> given(n_inputs, nullptr);
    if (!match_call_args(*state, args, kwargs, &given))
        Py_RETURN_NONE;

    for (size_t i = 0; i < state->obj_arg_roots.size(); ++i) {
        size_t pc = 0;
        state->seen_scratch.clear();
        const auto& tape = state->host_state_tapes[i];
        if (!verify_host_state_node(state->obj_arg_roots[i], tape, pc, state->seen_scratch)
                || pc != tape.size())
            Py_RETURN_NONE;
    }
    for (const auto& pg : state->leaf_ptr_guards) {
        if (pg.holder->var_ptr() != pg.var_ptr) Py_RETURN_NONE;
    }
    for (const auto& sg : state->scalar_guards) {
        auto v = sg.holder->step_guarded_storage_version();
        if (v.size() != 3 || v[0] != sg.var_id || v[1] != sg.identity || v[2] != sg.version)
            Py_RETURN_NONE;
    }

    for (const auto& ci : state->const_inputs) {
        VarHolder* src = given[ci.input_idx];
        if (src->placement_backend() != int(backend)) Py_RETURN_NONE;
        auto v = src->step_guarded_storage_version();
        if (v.size() != 3 || v[0] != ci.var_id || v[1] != ci.identity || v[2] != ci.version)
            Py_RETURN_NONE;
    }
    for (VarHolder* root : state->pending_roots) {
        if (root->var->is_finished()) Py_RETURN_NONE;
    }
    for (const auto& fl : state->folded_leaves) {
        if (fl.holder->var_ptr() != fl.var_ptr) Py_RETURN_NONE;
        auto v = fl.holder->step_guarded_storage_version();
        if (v.size() != 3 || v[0] != fl.var_id || v[1] != fl.identity || v[2] != fl.version)
            Py_RETURN_NONE;
    }
    for (size_t i = 0; i < state->state_holders.size(); ++i) {
        if (state->state_holders[i]->var != state->state_olds[i]->var)
            Py_RETURN_NONE;
    }
    for (const auto& gl : state->grad_leaves) {
        if (gl.holder->var_ptr() != gl.var_ptr
                || gl.holder->get_requires_grad() != gl.requires_grad)
            Py_RETURN_NONE;
    }
    if (!state->fast_module_modes.empty()) {
        static PyObject* kIsTrain = PyUnicode_InternFromString("is_train");
        for (const auto& fm : state->fast_module_modes) {
            PyObject* mod = PyWeakref_GetObject(fm.weakref_obj);
            if (!mod || mod == Py_None) Py_RETURN_NONE;
            PyObject** dptr = _PyObject_GetDictPtr(mod);
            if (!dptr || !*dptr || !PyDict_Check(*dptr)) Py_RETURN_NONE;
            PyObject* val = PyDict_GetItem(*dptr, kIsTrain);
            bool cur = true;
            if (val) {
                int t = PyObject_IsTrue(val);
                if (t < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                cur = (t == 1);
            }
            if (cur != fm.expected) Py_RETURN_NONE;
        }
    }
    for (const auto& g : state->guards) {
        PyObjHolder cur(PyObject_CallNoArgs(g.first));
        if (!cur.obj) return nullptr;
        int eq = PyObject_RichCompareBool(cur.obj, g.second, Py_EQ);
        if (eq < 0) { PyErr_Clear(); Py_RETURN_NONE; }
        if (eq != 1) Py_RETURN_NONE;
    }

    const Device device{backend, current_device()};
    auto ready_on_device = [device](Var* value) {
        if (!value->is_finished() || !value->is_contiguous() || !value->size
                || !value->mem_ptr || !value->allocator
                || value->flag(VarFlags::_execution_failed))
            return false;
        const Device owner = allocation_device(value->allocator);
        return owner.backend == device.backend && owner.index == device.index;
    };
    auto overlaps = [](const Var* a, const Var* b) {
        auto x = reinterpret_cast<uintptr_t>(a->mem_ptr);
        auto y = reinterpret_cast<uintptr_t>(b->mem_ptr);
        return x <= y ? y - x < a->size : x - y < b->size;
    };

    vector<Var*> destinations;
    destinations.reserve(n_inputs);

    struct PoolScopeGuard {
        int64 token = 0;
        explicit PoolScopeGuard(int64 pool) {
            if (pool) token = graph_pool_scope_begin(pool, false);
        }
        ~PoolScopeGuard() {
            if (token) graph_pool_scope_end(token);
        }
    } pool_guard(state->pool_handle);

    {
        ExecutorEntryScope entry;
        async_exec_wait();
        for (VarHolder* root : state->pending_roots) {
            if (root->var->is_finished()) Py_RETURN_NONE;
        }
        if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;

        for (VarHolder* out_h : state->graph_outs) {
            if (!ready_on_device(out_h->var)) Py_RETURN_NONE;
        }
        if (!state->state_old_vars.empty()
                && !saved_storage_readers(state->state_old_vars).empty())
            Py_RETURN_NONE;

        vector<Var*> pending;
        for (size_t i = 0; i < n_inputs; ++i) {
            VarHolder* target_h = state->targets[i];
            Var* target = target_h->var;
            Var* source = given[i]->var;
            if (target_h->is_view() || !ready_on_device(target)
                    || target->shape != source->shape || target->dtype() != source->dtype())
                Py_RETURN_NONE;
            destinations.push_back(target);
            if (ready_on_device(source)) continue;
            if (source->is_finished() || source->flag(VarFlags::_kept)
                    || source->flag(VarFlags::_execution_failed) || !source->is_contiguous()
                    || (source->device_id != device.index && source->device_id != -1)
                    || (source->placement.explicit_backend
                        && source->placement.device.backend != device.backend))
                Py_RETURN_NONE;
            pending.push_back(source);
        }

        if (!pending.empty()) {
            if (!saved_storage_readers(destinations).empty()) Py_RETURN_NONE;
            for (Var* source : pending) {
                auto owner = source->peek_storage_version();
                if (owner)
                    for (Var* target : destinations)
                        if (target->peek_storage_version() == owner) Py_RETURN_NONE;
            }
            struct KeepZeroScope {
                int previous = keep_graph;
                KeepZeroScope() { keep_graph = 0; }
                ~KeepZeroScope() { keep_graph = previous; }
            } keep_zero;
            materialize_step_values(pending, false);
            if (!std::all_of(pending.begin(), pending.end(), ready_on_device))
                Py_RETURN_NONE;
            for (VarHolder* root : state->pending_roots) {
                if (root->var->is_finished()) Py_RETURN_NONE;
            }
            if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;
        }

        for (size_t i = 0; i < n_inputs; ++i)
            for (size_t j = 0; j < n_inputs; ++j)
                if (overlaps(destinations[i], given[j]->var)
                        || (i < j && overlaps(destinations[i], destinations[j])))
                    Py_RETURN_NONE;
        if (!destinations.empty() && !saved_storage_readers(destinations).empty())
            Py_RETURN_NONE;
    }

    // Materialize any pending lazy consumers reading previous direct graph
    // outputs before running prologue hooks or launching into graph buffers.
    {
        ExecutorEntryScope entry;
        if (materialize_cuda_step_output_readers(state->graph_outs)) {
            if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;
        }
    }

    // All read-only guards and input readiness passed; safe to advance
    // prologue hooks (e.g. live optimizer step counters) once.
    for (PyObject* hook : state->prologue_hooks) {
        PyObjHolder res(PyObject_CallNoArgs(hook));
        if (!res.obj) return nullptr;
    }

    const bool outer_no_grad = runtime_flag_no_grad();
    bool allow_direct_out = false;
    const size_t n_outs = state->graph_outs.size();
    vector<VarPtr> snapshots;
    snapshots.reserve(n_outs);
    {
        ExecutorEntryScope entry;
        struct KeepGraphTwoScope {
            int previous = keep_graph;
            KeepGraphTwoScope() { keep_graph = 2; }
            ~KeepGraphTwoScope() { keep_graph = previous; }
        } keep_two;
        struct NoGradScope {
            bool previous = runtime_flag_no_grad();
            NoGradScope() { runtime_flag_no_grad() = true; }
            ~NoGradScope() { runtime_flag_no_grad() = previous; }
        } no_grad_scope;

        vector<VarPtr> held_sources;
        vector<VarPtr> held_targets;
        held_sources.reserve(n_inputs);
        held_targets.reserve(n_inputs);
        for (size_t i = 0; i < n_inputs; ++i) {
            state->targets[i]->check_inplace_autograd();
            held_targets.emplace_back(destinations[i]);
            held_sources.emplace_back(given[i]->var);
        }

        Allocator* regular_alloc = nullptr;
        {
            struct StreamScope {
                int dev_index;
                explicit StreamScope(int d) : dev_index(d) {
                    backend_compute_stream_acquire();
                }
                ~StreamScope() {
                    if (dev_index >= 0 && dev_index < 64) {
                        try {
                            backend_compute_stream_release(1ull << dev_index);
                        } catch (const std::exception& error) {
                            LOGe << "Fast step replay stream release failed: " << error.what();
                        }
                    }
                }
            } stream_scope(device.index);

            for (size_t i = 0; i < n_inputs; ++i) {
                state->targets[i]->record_inplace_write();
                if (held_targets[i]->mem_ptr != held_sources[i]->mem_ptr) {
                    backend_copy(held_targets[i]->mem_ptr, device, held_sources[i]->mem_ptr,
                                 device, held_targets[i]->size, true);
                }
            }

            allow_direct_out = detach_and_bump_cuda_step_direct_outputs(
                state->direct_out_state.get(), state->graph_outs, false, true);

            int64 launch_scope = graph_pool_enter_launch(state->graph_handle);
            try {
                note_graph_launch_begin();
                backend_graph_launch(reinterpret_cast<void*>(state->graph_handle));
                note_graph_launch_end();
                graph_note_mutated_storage(state->graph_handle);
            } catch (...) {
                graph_pool_leave_launch(launch_scope);
                throw;
            }
            graph_pool_leave_launch(launch_scope);

            for (size_t i = 0; i < n_outs; ++i) {
                Var* val = state->graph_outs[i]->var;
                const bool direct_i = allow_direct_out
                    && (outer_no_grad || !state->out_requires_grad[i])
                    && val->is_finished() && val->is_stop_grad()
                    && val->allocator && val->allocator->can_share();
                if (direct_i) {
                    snapshots.push_back(ready_storage_alias(state->graph_outs[i]));
                    continue;
                }
                if (!regular_alloc) regular_alloc = get_regular_allocator(device, false);
                VarPtr snap(val->shape, val->dtype());
                snap->placement = val->placement;
                snap->device_id = val->device_id;
                if (!outer_no_grad && state->out_requires_grad[i]
                        && (val->dtype().is_float() || val->dtype().is_complex())) {
                    snap->flags.set(NodeFlags::_stop_grad, 0);
                    snap->set_flag(VarFlags::_requires_grad_disabled, 0);
                } else {
                    snap->set_stop_grad();
                }
                CHECK(snap->alloc(regular_alloc));
                backend_copy(snap->mem_ptr, device, val->mem_ptr, device, val->size, true);
                snap->finish_pending_liveness();
                snapshots.push_back(move(snap));
            }
        }
    }

    // Build differentiable leaf list once only if any output requires grad.
    vector<Var*> diff_vars;
    bool need_diff = false;
    if (!runtime_flag_no_grad()) {
        for (bool req : state->out_requires_grad) {
            if (req) { need_diff = true; break; }
        }
    }
    if (need_diff) {
        diff_vars.reserve(state->diff_leaves.size() + n_inputs);
        for (VarHolder* h : state->diff_leaves) diff_vars.push_back(h->var);
        for (VarHolder* g : given) {
            if (g->get_requires_grad()) diff_vars.push_back(g->var);
        }
    }

    auto wrap_out = [&](size_t i) -> PyObject* {
        if (!runtime_flag_no_grad() && state->out_requires_grad[i] && !diff_vars.empty()) {
            PyObject* tagged = make_replayed_result_obj(
                snapshots[i].ptr, state->graph_out_types[i], diff_vars);
            if (tagged) return tagged;
        }
        PyTensorFrontendScope frontend(state->graph_out_types[i]);
        return to_py_object<VarHolder*>(new VarHolder(move(snapshots[i])));
    };

    if (state->output_kind == 0) {
        return wrap_out(0);
    }
    if (state->output_kind == 1) {
        PyObject* tup = PyTuple_New(n_outs);
        if (!tup) return nullptr;
        for (size_t i = 0; i < n_outs; ++i) {
            PyObject* item = wrap_out(i);
            if (!item) { Py_DECREF(tup); return nullptr; }
            PyTuple_SET_ITEM(tup, i, item);
        }
        return tup;
    }
    PyObject* lst = PyList_New(n_outs);
    if (!lst) return nullptr;
    for (size_t i = 0; i < n_outs; ++i) {
        PyObject* item = wrap_out(i);
        if (!item) { Py_DECREF(lst); return nullptr; }
        PyList_SET_ITEM(lst, i, item);
    }
    return lst;
}

namespace {

constexpr const char* kFastGraphReplayCapsule = "jittor.fast_graph_replay";

struct FastBindingEntry {
    PyObject* child_ref = nullptr; // owned weakref
    bool expected_mode = true;
    PyObject* expected_keys = nullptr; // owned frozenset
    vector<std::pair<PyObject*, PyObject*>> var_slots; // owned key, owned Var
    vector<std::pair<PyObject*, PyObject*>> mod_slots; // owned key, owned weakref
    vector<PyObject*> none_slots; // owned keys
    vector<PyObject*> other_keys; // owned keys

    FastBindingEntry() = default;
    FastBindingEntry(const FastBindingEntry&) = delete;
    FastBindingEntry& operator=(const FastBindingEntry&) = delete;
    FastBindingEntry(FastBindingEntry&& o) noexcept
        : child_ref(o.child_ref), expected_mode(o.expected_mode),
          expected_keys(o.expected_keys), var_slots(move(o.var_slots)),
          mod_slots(move(o.mod_slots)), none_slots(move(o.none_slots)),
          other_keys(move(o.other_keys)) {
        o.child_ref = nullptr;
        o.expected_keys = nullptr;
    }
    ~FastBindingEntry() {
        Py_XDECREF(child_ref);
        Py_XDECREF(expected_keys);
        for (auto& kv : var_slots) { Py_XDECREF(kv.first); Py_XDECREF(kv.second); }
        for (auto& kv : mod_slots) { Py_XDECREF(kv.first); Py_XDECREF(kv.second); }
        for (auto* k : none_slots) Py_XDECREF(k);
        for (auto* k : other_keys) Py_XDECREF(k);
    }
};

struct FastBindingContainer {
    enum class Kind : uint8_t { Layers, Params, ValuesDict, ValuesList };
    PyObject* child_ref = nullptr; // owned weakref
    Kind kind = Kind::Layers;
    PyObject* attr_key = nullptr; // owned interned attr name
    vector<PyObject*> keys; // owned keys (empty for ValuesList)
    vector<PyObject*> vals; // owned values (weakrefs for Module entries in Layers)
    vector<uint8_t> val_is_weakref;

    FastBindingContainer() = default;
    FastBindingContainer(const FastBindingContainer&) = delete;
    FastBindingContainer& operator=(const FastBindingContainer&) = delete;
    FastBindingContainer(FastBindingContainer&& o) noexcept
        : child_ref(o.child_ref), kind(o.kind), attr_key(o.attr_key),
          keys(move(o.keys)), vals(move(o.vals)), val_is_weakref(move(o.val_is_weakref)) {
        o.child_ref = nullptr;
        o.attr_key = nullptr;
    }
    ~FastBindingContainer() {
        Py_XDECREF(child_ref);
        Py_XDECREF(attr_key);
        for (auto* k : keys) Py_XDECREF(k);
        for (auto* v : vals) Py_XDECREF(v);
    }
};

struct FastGraphParam {
    PyObject* holder_obj = nullptr;
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct FastGraphReplay {
    int64 graph_handle = 0;
    int expected_amp_reg = 0;
    bool expected_autocast = false;
    int64 output_bytes = 0;
    int64 pending_out_bytes = 0;
    int output_kind = 3; // 0=single var, 1=tuple, 2=list, 3=list for _rebuild

    PyObject* module_cls = nullptr;
    PyObject* autocast_state = nullptr;

    vector<FastArgSlot> pos_slots;
    vector<FastKwargSlot> kw_slots;
    vector<PyObject*> target_objs;
    vector<VarHolder*> targets;
    vector<PyObject*> cap_output_objs;
    vector<VarHolder*> cap_outputs;
    vector<PyObject*> graph_out_objs;
    vector<VarHolder*> graph_outs;
    vector<PyTypeObject*> graph_out_types;
    vector<FastGraphParam> params;
    vector<FastBindingEntry> binding_entries;
    vector<FastBindingContainer> binding_containers;

    ~FastGraphReplay() {
        Py_XDECREF(module_cls);
        Py_XDECREF(autocast_state);
        for (auto* o : target_objs) Py_XDECREF(o);
        for (auto* o : cap_output_objs) Py_XDECREF(o);
        for (auto* o : graph_out_objs) Py_XDECREF(o);
        for (auto& p : params) Py_XDECREF(p.holder_obj);
    }
};

void fast_graph_replay_destructor(PyObject* capsule) {
    auto* state = static_cast<FastGraphReplay*>(
        PyCapsule_GetPointer(capsule, kFastGraphReplayCapsule));
    delete state;
}

bool match_graph_call_args(const FastGraphReplay& state, PyObject* args, PyObject* kwargs,
                           vector<VarHolder*>* given) {
    if (!PyTuple_Check(args) || PyTuple_GET_SIZE(args) != (Py_ssize_t)state.pos_slots.size())
        return false;
    if (kwargs == nullptr || kwargs == Py_None) {
        if (!state.kw_slots.empty()) return false;
    } else {
        if (!PyDict_Check(kwargs)
                || PyDict_GET_SIZE(kwargs) != (Py_ssize_t)state.kw_slots.size())
            return false;
    }
    for (size_t i = 0; i < state.pos_slots.size(); ++i) {
        if (!match_arg_slot(PyTuple_GET_ITEM(args, i), state.pos_slots[i], false, given))
            return false;
    }
    if (!state.kw_slots.empty()) {
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        size_t idx = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            if (idx >= state.kw_slots.size()) return false;
            const auto& kw = state.kw_slots[idx];
            if (!same_scalar_or_key(key, kw.key)) return false;
            if (!match_arg_slot(val, kw.slot, false, given)) return false;
            ++idx;
        }
        if (idx != state.kw_slots.size()) return false;
    }
    return true;
}

bool read_torch_autocast_active(PyObject* autocast_state) {
    static PyObject* kActive = PyUnicode_InternFromString("active");
    PyObject* attr = PyObject_GetAttr(autocast_state, kActive);
    if (!attr) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            return false;
        }
        PyErr_Clear();
        return false;
    }
    int truth = PyObject_IsTrue(attr);
    Py_DECREF(attr);
    if (truth < 0) { PyErr_Clear(); return false; }
    return truth == 1;
}

PyObject* cached_ordered_dict_type() {
    static PyObject* od_type = nullptr;
    static bool looked_up = false;
    if (!looked_up) {
        looked_up = true;
        PyObject* mod = PyImport_ImportModule("collections");
        if (mod) {
            od_type = PyObject_GetAttrString(mod, "OrderedDict");
            Py_DECREF(mod);
        }
        if (PyErr_Occurred()) PyErr_Clear();
    }
    return od_type;
}

bool verify_fast_graph_bindings(const FastGraphReplay& state) {
    static PyObject* kIsTrain = PyUnicode_InternFromString("is_train");
    PyObject* module_cls = state.module_cls;

    for (const auto& e : state.binding_entries) {
        PyObject* child = PyWeakref_GetObject(e.child_ref);
        if (!child || child == Py_None) return false;
        PyObject** dptr = _PyObject_GetDictPtr(child);
        if (!dptr || !*dptr || !PyDict_Check(*dptr)) return false;
        PyObject* attrs = *dptr;

        PyObject* tr = PyDict_GetItem(attrs, kIsTrain);
        bool cur_mode = true;
        if (tr) {
            if (PyBool_Check(tr)) {
                cur_mode = (tr == Py_True);
            } else {
                Py_INCREF(tr);
                PyObjHolder tr_guard(tr);
                int t = PyObject_IsTrue(tr);
                if (t < 0) { PyErr_Clear(); return false; }
                cur_mode = (t == 1);
            }
        }
        if (cur_mode != e.expected_mode) return false;

        Py_ssize_t present = 0;
        for (const auto& kv : e.var_slots) {
            if (PyDict_GetItem(attrs, kv.first) != kv.second) return false;
            ++present;
        }
        for (const auto& kv : e.mod_slots) {
            PyObject* mod = PyWeakref_GetObject(kv.second);
            if (!mod || mod == Py_None) return false;
            if (PyDict_GetItem(attrs, kv.first) != mod) return false;
            ++present;
        }
        for (PyObject* k : e.none_slots) {
            if (PyDict_GetItem(attrs, k) != Py_None) return false;
            ++present;
        }
        for (PyObject* k : e.other_keys) {
            PyObject* v = PyDict_GetItem(attrs, k);
            if (v) {
                if (PyObject_TypeCheck(v, &PyjtVarHolder.ht_type)) return false;
                Py_INCREF(v);
                PyObjHolder v_guard(v);
                int is_mod = PyObject_IsInstance(v, module_cls);
                if (is_mod != 0) {
                    if (is_mod < 0) PyErr_Clear();
                    return false;
                }
                ++present;
            }
        }
        if (present != PyDict_GET_SIZE(attrs)) {
            SmallVector<PyObject*, 8> extra_vals;
            struct DecrefExtras {
                SmallVector<PyObject*, 8>& vals;
                ~DecrefExtras() { for (PyObject* o : vals) Py_DECREF(o); }
            } extras_guard{extra_vals};
            PyObject *k = nullptr, *v = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(attrs, &pos, &k, &v)) {
                int in_exp = PySet_Contains(e.expected_keys, k);
                if (in_exp < 0) { PyErr_Clear(); return false; }
                if (in_exp == 0) {
                    if (PyObject_TypeCheck(v, &PyjtVarHolder.ht_type)) return false;
                    Py_INCREF(v);
                    extra_vals.push_back(v);
                }
            }
            for (PyObject* ev : extra_vals) {
                int is_mod = PyObject_IsInstance(ev, module_cls);
                if (is_mod != 0) {
                    if (is_mod < 0) PyErr_Clear();
                    return false;
                }
            }
        }
    }

    PyObject* od_type = cached_ordered_dict_type();
    for (const auto& c : state.binding_containers) {
        PyObject* child = PyWeakref_GetObject(c.child_ref);
        if (!child || child == Py_None) return false;
        PyObject** dptr = _PyObject_GetDictPtr(child);
        if (!dptr || !*dptr || !PyDict_Check(*dptr)) return false;
        PyObject* cur = PyDict_GetItem(*dptr, c.attr_key);
        if (!cur) return false;

        if (c.kind == FastBindingContainer::Kind::ValuesList) {
            if (!PyList_Check(cur) || PyList_GET_SIZE(cur) != (Py_ssize_t)c.vals.size())
                return false;
            for (size_t i = 0; i < c.vals.size(); ++i) {
                if (PyList_GET_ITEM(cur, i) != c.vals[i]) return false;
            }
        } else if (PyDict_CheckExact(cur)) {
            if (PyDict_GET_SIZE(cur) != (Py_ssize_t)c.keys.size())
                return false;
            PyObject *k = nullptr, *v = nullptr;
            Py_ssize_t pos = 0;
            size_t idx = 0;
            while (PyDict_Next(cur, &pos, &k, &v)) {
                if (idx >= c.keys.size()) return false;
                if (!same_scalar_or_key(k, c.keys[idx])) return false;
                if (c.val_is_weakref[idx]) {
                    PyObject* exp = PyWeakref_GetObject(c.vals[idx]);
                    if (!exp || exp == Py_None || v != exp) return false;
                } else {
                    if (v != c.vals[idx]) return false;
                }
                ++idx;
            }
            if (idx != c.keys.size()) return false;
        } else if (od_type && reinterpret_cast<PyObject*>(Py_TYPE(cur)) == od_type) {
            // OrderedDict stores its logical order in a linked list separate
            // from the underlying dict hash table, so iterate via OrderedDict's
            // own iterator to detect move_to_end() reorderings (e.g. nn.Sequential).
            if (PyDict_GET_SIZE(cur) != (Py_ssize_t)c.keys.size())
                return false;
            PyObject* iter_raw = PyObject_GetIter(cur);
            if (!iter_raw) { PyErr_Clear(); return false; }
            PyObjHolder iter(iter_raw);
            size_t idx = 0;
            while (true) {
                PyObject* k_raw = PyIter_Next(iter.obj);
                if (!k_raw) {
                    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
                    break;
                }
                PyObjHolder k_hold(k_raw);
                if (idx >= c.keys.size()) return false;
                if (!same_scalar_or_key(k_hold.obj, c.keys[idx])) return false;
                PyObject* v = PyDict_GetItem(cur, k_hold.obj);
                if (!v) return false;
                if (c.val_is_weakref[idx]) {
                    PyObject* exp = PyWeakref_GetObject(c.vals[idx]);
                    if (!exp || exp == Py_None || v != exp) return false;
                } else {
                    if (v != c.vals[idx]) return false;
                }
                ++idx;
            }
            if (idx != c.keys.size()) return false;
        } else {
            // Custom dict subclass: fall back to Python _ModuleBindings.valid().
            return false;
        }
    }
    return true;
}

bool verify_fast_graph_guards(const FastGraphReplay& state, PyObject* args, PyObject* kwargs,
                              vector<VarHolder*>* given) {
    for (VarHolder* out_h : state.cap_outputs) {
        if (out_h->var->is_finished()) return false;
    }
    if (!match_graph_call_args(state, args, kwargs, given)) return false;
    if (amp_reg != state.expected_amp_reg) return false;
    if (read_torch_autocast_active(state.autocast_state) != state.expected_autocast)
        return false;
    if (!verify_fast_graph_bindings(state)) return false;
    for (const auto& p : state.params) {
        Var* v = p.holder->var;
        if (reinterpret_cast<int64>(v) != p.var_ptr || uint64(v->id) != p.var_id)
            return false;
        auto tok = v->storage_version_token();
        if (tok->identity != p.identity
                || tok->value.load(std::memory_order_relaxed) != p.version)
            return false;
    }
    return true;
}

} // namespace

PyObject* build_fast_graph_replay(
    int64 graph_handle, PyObject* pos_args, PyObject* kwargs,
    PyObject* targets, PyObject* cap_outputs, PyObject* graph_outs,
    PyObject* params, PyObject* binding_entries, PyObject* binding_containers,
    PyObject* module_cls, PyObject* autocast_state,
    int expected_amp_reg, bool expected_autocast,
    int64 output_bytes, int output_kind) {
    if (!graph_handle || output_kind < 0 || output_kind > 3) Py_RETURN_NONE;
    if (!PyTuple_Check(pos_args)) Py_RETURN_NONE;
    if (kwargs != Py_None && !PyDict_Check(kwargs)) Py_RETURN_NONE;
    if (!module_cls || module_cls == Py_None || !autocast_state || autocast_state == Py_None)
        Py_RETURN_NONE;

    unique_ptr<FastGraphReplay> state(new FastGraphReplay());
    state->graph_handle = graph_handle;
    state->expected_amp_reg = expected_amp_reg;
    state->expected_autocast = expected_autocast;
    state->output_bytes = output_bytes;
    state->output_kind = output_kind;
    Py_INCREF(module_cls);
    state->module_cls = module_cls;
    Py_INCREF(autocast_state);
    state->autocast_state = autocast_state;

    int next_input_idx = 0;
    std::unordered_map<VarHolder*, int> seen_vars;
    Py_ssize_t n_pos = PyTuple_GET_SIZE(pos_args);
    state->pos_slots.reserve(n_pos);
    for (Py_ssize_t i = 0; i < n_pos; ++i) {
        FastArgSlot slot;
        if (!build_arg_slot(PyTuple_GET_ITEM(pos_args, i), next_input_idx, seen_vars, slot))
            Py_RETURN_NONE;
        state->pos_slots.push_back(move(slot));
    }
    if (kwargs != Py_None) {
        Py_ssize_t n_kw = PyDict_GET_SIZE(kwargs);
        state->kw_slots.reserve(n_kw);
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            if (!PyUnicode_CheckExact(key)) Py_RETURN_NONE;
            FastKwargSlot kw;
            if (!build_arg_slot(val, next_input_idx, seen_vars, kw.slot)) Py_RETURN_NONE;
            Py_INCREF(key);
            kw.key = key;
            state->kw_slots.push_back(move(kw));
        }
    }

    auto collect_var_holders = [](PyObject* seq_obj, vector<PyObject*>& objs,
                                  vector<VarHolder*>& ptrs) -> bool {
        NullablePyObj seq(PySequence_Fast(seq_obj, "var sequence"));
        if (!seq.obj) { PyErr_Clear(); return false; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        objs.reserve(n);
        ptrs.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type)) return false;
            Py_INCREF(items[i]);
            objs.push_back(items[i]);
            ptrs.push_back(GET_RAW_PTR(VarHolder, items[i]));
        }
        return true;
    };

    if (!collect_var_holders(targets, state->target_objs, state->targets)) Py_RETURN_NONE;
    if ((int)state->targets.size() != next_input_idx) Py_RETURN_NONE;
    if (!collect_var_holders(cap_outputs, state->cap_output_objs, state->cap_outputs))
        Py_RETURN_NONE;
    if (!collect_var_holders(graph_outs, state->graph_out_objs, state->graph_outs))
        Py_RETURN_NONE;
    if (state->cap_outputs.size() != state->graph_outs.size()) Py_RETURN_NONE;
    if (output_kind == 0 && state->graph_outs.size() != 1) Py_RETURN_NONE;
    state->graph_out_types.reserve(state->graph_out_objs.size());
    for (PyObject* o : state->graph_out_objs) state->graph_out_types.push_back(Py_TYPE(o));

    // Parse cap.params: sequence of (holder, var_ptr, saved_storage_version)
    {
        NullablePyObj seq(PySequence_Fast(params, "params"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->params.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj entry(PySequence_Fast(items[i], "param"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 3) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** p = PySequence_Fast_ITEMS(entry.obj);
            if (!PyObject_TypeCheck(p[0], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            int64 ptr = PyLong_AsLongLong(p[1]);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            FastGraphParam fp;
            if (!parse_version3(p[2], fp.var_id, fp.identity, fp.version)) Py_RETURN_NONE;
            Py_INCREF(p[0]);
            fp.holder_obj = p[0];
            fp.holder = GET_RAW_PTR(VarHolder, p[0]);
            fp.var_ptr = ptr;
            state->params.push_back(fp);
        }
    }

    // Parse _ModuleBindings.entries
    {
        NullablePyObj seq(PySequence_Fast(binding_entries, "binding_entries"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->binding_entries.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj entry(PySequence_Fast(items[i], "binding_entry"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 8) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** f = PySequence_Fast_ITEMS(entry.obj);
            if (!PyWeakref_CheckRef(f[0])) Py_RETURN_NONE;
            int fast_mode = PyObject_IsTrue(f[1]);
            int mode = PyObject_IsTrue(f[2]);
            if (fast_mode != 1 || mode < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            if (f[3] == Py_None || !PyAnySet_Check(f[3])) Py_RETURN_NONE;

            FastBindingEntry be;
            Py_INCREF(f[0]); be.child_ref = f[0];
            be.expected_mode = (mode != 0);
            Py_INCREF(f[3]); be.expected_keys = f[3];

            NullablePyObj vs(PySequence_Fast(f[4], "var_slots"));
            NullablePyObj ms(PySequence_Fast(f[5], "mod_slots"));
            NullablePyObj ns(PySequence_Fast(f[6], "none_slots"));
            NullablePyObj os(PySequence_Fast(f[7], "other_keys"));
            if (!vs.obj || !ms.obj || !ns.obj || !os.obj) { PyErr_Clear(); Py_RETURN_NONE; }

            Py_ssize_t nv = PySequence_Fast_GET_SIZE(vs.obj);
            be.var_slots.reserve(nv);
            for (Py_ssize_t j = 0; j < nv; ++j) {
                NullablePyObj kv(PySequence_Fast(PySequence_Fast_GET_ITEM(vs.obj, j), "kv"));
                if (!kv.obj || PySequence_Fast_GET_SIZE(kv.obj) != 2) {
                    PyErr_Clear(); Py_RETURN_NONE;
                }
                PyObject* k = PySequence_Fast_GET_ITEM(kv.obj, 0);
                PyObject* v = PySequence_Fast_GET_ITEM(kv.obj, 1);
                Py_INCREF(k); Py_INCREF(v);
                be.var_slots.emplace_back(k, v);
            }

            Py_ssize_t nm = PySequence_Fast_GET_SIZE(ms.obj);
            be.mod_slots.reserve(nm);
            for (Py_ssize_t j = 0; j < nm; ++j) {
                NullablePyObj kv(PySequence_Fast(PySequence_Fast_GET_ITEM(ms.obj, j), "kv"));
                if (!kv.obj || PySequence_Fast_GET_SIZE(kv.obj) != 2) {
                    PyErr_Clear(); Py_RETURN_NONE;
                }
                PyObject* k = PySequence_Fast_GET_ITEM(kv.obj, 0);
                PyObject* v = PySequence_Fast_GET_ITEM(kv.obj, 1);
                if (!PyWeakref_CheckRef(v)) Py_RETURN_NONE;
                Py_INCREF(k); Py_INCREF(v);
                be.mod_slots.emplace_back(k, v);
            }

            Py_ssize_t nn = PySequence_Fast_GET_SIZE(ns.obj);
            be.none_slots.reserve(nn);
            for (Py_ssize_t j = 0; j < nn; ++j) {
                PyObject* k = PySequence_Fast_GET_ITEM(ns.obj, j);
                Py_INCREF(k);
                be.none_slots.push_back(k);
            }

            Py_ssize_t no = PySequence_Fast_GET_SIZE(os.obj);
            be.other_keys.reserve(no);
            for (Py_ssize_t j = 0; j < no; ++j) {
                PyObject* k = PySequence_Fast_GET_ITEM(os.obj, j);
                Py_INCREF(k);
                be.other_keys.push_back(k);
            }
            state->binding_entries.push_back(move(be));
        }
    }

    // Parse _ModuleBindings.containers
    {
        NullablePyObj seq(PySequence_Fast(binding_containers, "binding_containers"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->binding_containers.reserve(n);
        static PyObject* kLayers = PyUnicode_InternFromString("layers");
        static PyObject* kParams = PyUnicode_InternFromString("params");
        static PyObject* kValues = PyUnicode_InternFromString("_values");
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj entry(PySequence_Fast(items[i], "binding_container"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 4) {
                PyErr_Clear(); Py_RETURN_NONE;
            }
            PyObject** f = PySequence_Fast_ITEMS(entry.obj);
            if (!PyWeakref_CheckRef(f[0]) || !PyUnicode_CheckExact(f[1])) Py_RETURN_NONE;
            const char* kind_s = PyUnicode_AsUTF8(f[1]);
            if (!kind_s) { PyErr_Clear(); Py_RETURN_NONE; }

            FastBindingContainer bc;
            Py_INCREF(f[0]); bc.child_ref = f[0];
            if (std::strcmp(kind_s, "layers") == 0) {
                bc.kind = FastBindingContainer::Kind::Layers;
                Py_INCREF(kLayers); bc.attr_key = kLayers;
            } else if (std::strcmp(kind_s, "params") == 0) {
                bc.kind = FastBindingContainer::Kind::Params;
                Py_INCREF(kParams); bc.attr_key = kParams;
            } else if (std::strcmp(kind_s, "_values_dict") == 0) {
                bc.kind = FastBindingContainer::Kind::ValuesDict;
                Py_INCREF(kValues); bc.attr_key = kValues;
            } else if (std::strcmp(kind_s, "_values_list") == 0) {
                bc.kind = FastBindingContainer::Kind::ValuesList;
                Py_INCREF(kValues); bc.attr_key = kValues;
            } else {
                Py_RETURN_NONE;
            }

            NullablePyObj vseq(PySequence_Fast(f[3], "vals"));
            if (!vseq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
            Py_ssize_t nv = PySequence_Fast_GET_SIZE(vseq.obj);
            bc.vals.reserve(nv);
            bc.val_is_weakref.reserve(nv);
            for (Py_ssize_t j = 0; j < nv; ++j) {
                PyObject* v = PySequence_Fast_GET_ITEM(vseq.obj, j);
                Py_INCREF(v);
                bc.vals.push_back(v);
                bool is_wr = (bc.kind == FastBindingContainer::Kind::Layers)
                    && PyWeakref_CheckRef(v);
                bc.val_is_weakref.push_back(is_wr ? 1 : 0);
            }

            if (bc.kind != FastBindingContainer::Kind::ValuesList) {
                NullablePyObj kseq(PySequence_Fast(f[2], "keys"));
                if (!kseq.obj || PySequence_Fast_GET_SIZE(kseq.obj) != nv) {
                    PyErr_Clear(); Py_RETURN_NONE;
                }
                bc.keys.reserve(nv);
                for (Py_ssize_t j = 0; j < nv; ++j) {
                    PyObject* k = PySequence_Fast_GET_ITEM(kseq.obj, j);
                    Py_INCREF(k);
                    bc.keys.push_back(k);
                }
            }
            state->binding_containers.push_back(move(bc));
        }
    }

    PyObject* cap = PyCapsule_New(
        state.get(), kFastGraphReplayCapsule, fast_graph_replay_destructor);
    if (!cap) return nullptr;
    state.release();
    return cap;
}

bool check_fast_graph_replay_auto(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    auto* state = static_cast<FastGraphReplay*>(
        PyCapsule_GetPointer(capsule, kFastGraphReplayCapsule));
    if (!state) { PyErr_Clear(); return false; }
    vector<VarHolder*> given(state->targets.size(), nullptr);
    return verify_fast_graph_guards(*state, args, kwargs, &given);
}

PyObject* try_fast_graph_replay(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    const BackendId accel = accelerator_backend_id();
    if (graph_capture_active() || state_capture_active()
            || !runtime_flag_use_cuda()
            || accel == BackendId::Cpu || !backend_graph_supported())
        Py_RETURN_NONE;
    auto* state = static_cast<FastGraphReplay*>(
        PyCapsule_GetPointer(capsule, kFastGraphReplayCapsule));
    if (!state) { PyErr_Clear(); Py_RETURN_NONE; }

    // Flush pending non-kept work BEFORE checking guards so any queued op that
    // mutates a captured parameter/buffer or finishes a captured output is
    // visible to verify_fast_graph_guards().
    if (state->pending_out_bytes >= (1LL << 20)) {
        const int64 flush_bytes = auto_flush_bytes;
        if (flush_bytes > 0 && auto_flush_ops > 0
                && state->pending_out_bytes >= flush_bytes) {
            state->pending_out_bytes = 0;
            flush_pending_non_kept_entry();
        }
    }

    const size_t n_inputs = state->targets.size();
    vector<VarHolder*> given(n_inputs, nullptr);
    if (!verify_fast_graph_guards(*state, args, kwargs, &given))
        Py_RETURN_NONE;

    const Device device{accel, current_device()};
    auto ready_on_device = [device](Var* value) {
        if (!value->is_finished() || !value->is_contiguous() || !value->size
                || !value->mem_ptr || !value->allocator
                || value->flag(VarFlags::_execution_failed))
            return false;
        const Device owner = allocation_device(value->allocator);
        return owner.backend == device.backend && owner.index == device.index;
    };
    auto overlaps = [](const Var* a, const Var* b) {
        auto x = reinterpret_cast<uintptr_t>(a->mem_ptr);
        auto y = reinterpret_cast<uintptr_t>(b->mem_ptr);
        return x <= y ? y - x < a->size : x - y < b->size;
    };

    const size_t n_outs = state->graph_outs.size();
    vector<VarPtr> outputs;
    outputs.reserve(n_outs);
    {
        ExecutorEntryScope entry;
        async_exec_wait();
        for (VarHolder* cap_out : state->cap_outputs) {
            if (cap_out->var->is_finished()) Py_RETURN_NONE;
        }
        if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;

        for (VarHolder* out_h : state->graph_outs) {
            if (!ready_on_device(out_h->var)) Py_RETURN_NONE;
        }

        vector<Var*> destinations;
        destinations.reserve(n_inputs);
        vector<Var*> pending;
        for (size_t i = 0; i < n_inputs; ++i) {
            VarHolder* target_h = state->targets[i];
            Var* target = target_h->var;
            Var* source = given[i]->var;
            if (target_h->is_view() || !ready_on_device(target)
                    || target->shape != source->shape || target->dtype() != source->dtype())
                Py_RETURN_NONE;
            destinations.push_back(target);
            if (ready_on_device(source)) continue;
            if (source->is_finished() || source->flag(VarFlags::_kept)
                    || source->flag(VarFlags::_execution_failed) || !source->is_contiguous()
                    || (source->device_id != device.index && source->device_id != -1)
                    || (source->placement.explicit_backend
                        && source->placement.device.backend != device.backend))
                Py_RETURN_NONE;
            pending.push_back(source);
        }

        if (!pending.empty()) {
            if (!saved_storage_readers(destinations).empty()) Py_RETURN_NONE;
            for (Var* source : pending) {
                auto owner = source->peek_storage_version();
                if (owner)
                    for (Var* target : destinations)
                        if (target->peek_storage_version() == owner) Py_RETURN_NONE;
            }
            struct KeepZeroScope {
                int previous = keep_graph;
                KeepZeroScope() { keep_graph = 0; }
                ~KeepZeroScope() { keep_graph = previous; }
            } keep_zero;
            materialize_step_values(pending, false);
            if (!std::all_of(pending.begin(), pending.end(), ready_on_device))
                Py_RETURN_NONE;
            for (VarHolder* out_h : state->cap_outputs) {
                if (out_h->var->is_finished()) Py_RETURN_NONE;
            }
            if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;
        }

        for (size_t i = 0; i < n_inputs; ++i)
            for (size_t j = 0; j < n_inputs; ++j)
                if (overlaps(destinations[i], given[j]->var)
                        || (i < j && overlaps(destinations[i], destinations[j])))
                    Py_RETURN_NONE;
        if (!destinations.empty() && !saved_storage_readers(destinations).empty())
            Py_RETURN_NONE;

        struct NoGradScope {
            bool previous = runtime_flag_no_grad();
            NoGradScope() { runtime_flag_no_grad() = true; }
            ~NoGradScope() { runtime_flag_no_grad() = previous; }
        } no_grad_scope;

        vector<VarPtr> held_sources;
        vector<VarPtr> held_targets;
        held_sources.reserve(n_inputs);
        held_targets.reserve(n_inputs);
        for (size_t i = 0; i < n_inputs; ++i) {
            state->targets[i]->check_inplace_autograd();
            held_targets.emplace_back(destinations[i]);
            held_sources.emplace_back(given[i]->var);
        }

        Allocator* regular_alloc = get_regular_allocator(device, false);
        {
            struct StreamScope {
                int dev_index;
                explicit StreamScope(int d) : dev_index(d) {
                    backend_compute_stream_acquire();
                }
                ~StreamScope() {
                    if (dev_index >= 0 && dev_index < 64) {
                        try {
                            backend_compute_stream_release(1ull << dev_index);
                        } catch (const std::exception& error) {
                            LOGe << "Fast graph replay stream release failed: " << error.what();
                        }
                    }
                }
            } stream_scope(device.index);

            for (size_t i = 0; i < n_inputs; ++i) {
                state->targets[i]->record_inplace_write();
                if (held_targets[i]->mem_ptr != held_sources[i]->mem_ptr) {
                    backend_copy(held_targets[i]->mem_ptr, device, held_sources[i]->mem_ptr,
                                 device, held_targets[i]->size, true);
                }
            }

            int64 launch_scope = graph_pool_enter_launch(state->graph_handle);
            try {
                note_graph_launch_begin();
                backend_graph_launch(reinterpret_cast<void*>(state->graph_handle));
                note_graph_launch_end();
            } catch (...) {
                graph_pool_leave_launch(launch_scope);
                throw;
            }
            graph_pool_leave_launch(launch_scope);

            for (size_t i = 0; i < n_outs; ++i) {
                Var* val = state->graph_outs[i]->var;
                VarPtr snap(val->shape, val->dtype());
                snap->placement = val->placement;
                snap->device_id = val->device_id;
                snap->set_stop_grad();
                CHECK(snap->alloc(regular_alloc));
                backend_copy(snap->mem_ptr, device, val->mem_ptr, device, val->size, true);
                snap->finish_pending_liveness();
                outputs.push_back(move(snap));
            }
        }
    }

    state->pending_out_bytes += state->output_bytes;

    auto wrap_out = [&](size_t i) -> PyObject* {
        PyTensorFrontendScope frontend(state->graph_out_types[i]);
        return to_py_object<VarHolder*>(new VarHolder(move(outputs[i])));
    };

    if (state->output_kind == 0) return wrap_out(0);
    if (state->output_kind == 1) {
        PyObject* tup = PyTuple_New(n_outs);
        if (!tup) return nullptr;
        for (size_t i = 0; i < n_outs; ++i) {
            PyObject* item = wrap_out(i);
            if (!item) { Py_DECREF(tup); return nullptr; }
            PyTuple_SET_ITEM(tup, i, item);
        }
        return tup;
    }
    PyObject* lst = PyList_New(n_outs);
    if (!lst) return nullptr;
    for (size_t i = 0; i < n_outs; ++i) {
        PyObject* item = wrap_out(i);
        if (!item) { Py_DECREF(lst); return nullptr; }
        PyList_SET_ITEM(lst, i, item);
    }
    return lst;
}

PyObject* effective_device_fast(PyObject* var_obj) {
    if (!PyObject_TypeCheck(var_obj, &PyjtVarHolder.ht_type)) {
        PyErr_SetString(PyExc_TypeError, "_effective_device_fast expects a Var");
        return nullptr;
    }
    VarHolder* vh = GET_RAW_PTR(VarHolder, var_obj);
    Var* v = vh->var;
    int backend = vh->placement_backend();
    if (backend == 0) return PyLong_FromLong(-1);
    if (backend > 0) return PyLong_FromLong(v->device_id);

    static PyObject* kPendingHostCopy = PyUnicode_InternFromString("_pending_host_copy");
    bool pending_host = false;
    if (Py_TYPE(var_obj) == &PyjtVarHolder.ht_type) {
        PyObject** dptr = _PyObject_GetDictPtr(var_obj);
        if (dptr && *dptr) {
            PyObject* attr = PyDict_GetItem(*dptr, kPendingHostCopy);
            if (attr) {
                int truth = PyObject_IsTrue(attr);
                if (truth < 0) return nullptr;
                pending_host = (truth == 1);
            }
        }
    } else {
        NullablePyObj attr(PyObject_GetAttr(var_obj, kPendingHostCopy));
        if (attr.obj) {
            int truth = PyObject_IsTrue(attr.obj);
            if (truth < 0) return nullptr;
            pending_host = (truth == 1);
        } else if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
        } else {
            return nullptr;
        }
    }
    if (pending_host) return PyLong_FromLong(-1);
    auto ctx = query_dispatch_context(&v, 1);
    if (ctx.backend == "cpu") return PyLong_FromLong(-1);
    int idx = v->device_id;
    return PyLong_FromLong(idx >= 0 ? idx : current_device());
}

namespace {

struct NativeVarRootPin {
    VarPtr ptr;
    NativeVarRootPin() = default;
    explicit NativeVarRootPin(Var* v) : ptr(v) {
        if (ptr.ptr) register_native_var_root(ptr.ptr);
    }
    ~NativeVarRootPin() {
        if (ptr.ptr) unregister_native_var_root(ptr.ptr);
    }
    NativeVarRootPin(const NativeVarRootPin&) = delete;
    NativeVarRootPin& operator=(const NativeVarRootPin&) = delete;
    void reset(Var* v) {
        VarPtr next(v);
        if (next.ptr) register_native_var_root(next.ptr);
        Var* old = ptr.ptr;
        if (old) unregister_native_var_root(old);
        ptr = move(next);
    }
    Var* get() const { return ptr.ptr; }
};

inline bool var_needs_grad(const Var* v) {
    return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
}

inline void save_var_version(Tapes* tapes, Var* v) {
    if (!v) return;
    auto tok = v->storage_version_token();
    const uint64 ver = tok->value.load(std::memory_order_relaxed);
    for (auto& existing : tapes->saved_storage_versions) {
        if (existing.original_id == v->id) {
            existing.token = move(tok);
            existing.version = ver;
            return;
        }
    }
    tapes->saved_storage_versions.push_back({move(tok), ver, v->id});
}

struct MappedMatmulAdjointState {
    // Non-transposed operand (bytes needed by 2nd-order backward) and base of
    // transposed operand. The transposed view itself is pinned in `Tapes::_inputs`
    // (owning backward liveness without pending liveness so `_no_input_storage`
    // keeps the unused transpose copy lazy).
    Var* view_raw = nullptr;
    NativeVarRootPin live_operand;
    NativeVarRootPin base;
    NanoString prod_dtype;
    bool arp = false;
};

struct MappedMatmulGradState {
    // Raw pointers to the caller's operands, kept alive by `Tapes::_inputs`
    // without owning `pending` liveness (otherwise `exec_plan`'s weak_sync
    // eagerly executes the unused forward transpose view!).
    Var* a_raw = nullptr;
    Var* b_raw = nullptr;
    NativeVarRootPin aa;
    NativeVarRootPin bb;
    NanoString prod_dtype;
    bool trans_a = false;
    bool trans_b = false;
    bool arp = false;
};

inline Var* cast_if_needed(Var* v, NanoString dtype, VarPtr& hold) {
    if (v->dtype() == dtype) return v;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    hold = make_unary(v, dtype);
    return hold.ptr;
}

inline VarPtr make_bwd_mapped_matmul(Var* a, Var* b, bool trans_a, bool trans_b, bool arp) {
    static auto make_mapped_matmul =
        op_constructor<VarPtr, Var*, Var*, bool, bool, bool, vector<Var*>&&>("mapped_matmul");
    VarPtr out = make_mapped_matmul(a, b, trans_a, trans_b, arp, {});
    if (auto* mm = dynamic_cast<MappedMatmulOp*>(out->input()))
        mm->constructed_no_grad = false;
    return out;
}

VarPtr wrap_adjoint_b_t(Var* da, Var* g, Var* b, Var* bb, bool arp) {
    // da = g @ b^T = g @ bb (where b = bb^T).
    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
    auto st = std::make_shared<MappedMatmulAdjointState>();
    st->view_raw = b;
    st->live_operand.reset(g);
    st->base.reset(bb);
    st->prod_dtype = da->dtype();
    st->arp = arp;

    VarPtr taped_ptr = make_tape(da);
    VarHolder taped_h(taped_ptr.ptr);
    GradCallback cb(
        [st](int, Var** douts, int, VarPtr* dins) {
            VarPtr h_cast;
            Var* h = cast_if_needed(douts[0], st->prod_dtype, h_cast);
            if (var_needs_grad(st->live_operand.get())) {
                // d(g) = h @ b = h @ bb^T
                dins[0] = make_bwd_mapped_matmul(h, st->base.get(), false, true, st->arp);
            }
            if (var_needs_grad(st->view_raw)) {
                // d(b) = h^T @ g
                dins[1] = make_bwd_mapped_matmul(h, st->live_operand.get(), true, false, st->arp);
            }
        },
        []() {});
    auto* tapes = new Tapes(vector<Var*>{g, b}, &taped_h, move(cb));
    if (!runtime_flag_no_grad()) {
        save_var_version(tapes, g);
        save_var_version(tapes, bb);
    }
    return taped_ptr;
}

VarPtr wrap_adjoint_a_t(Var* db, Var* a, Var* aa, Var* g, bool arp) {
    // db = a^T @ g = aa @ g (where a = aa^T).
    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
    auto st = std::make_shared<MappedMatmulAdjointState>();
    st->view_raw = a;
    st->live_operand.reset(g);
    st->base.reset(aa);
    st->prod_dtype = db->dtype();
    st->arp = arp;

    VarPtr taped_ptr = make_tape(db);
    VarHolder taped_h(taped_ptr.ptr);
    GradCallback cb(
        [st](int, Var** douts, int, VarPtr* dins) {
            VarPtr h_cast;
            Var* h = cast_if_needed(douts[0], st->prod_dtype, h_cast);
            if (var_needs_grad(st->view_raw)) {
                // d(a) = g @ h^T
                dins[0] = make_bwd_mapped_matmul(st->live_operand.get(), h, false, true, st->arp);
            }
            if (var_needs_grad(st->live_operand.get())) {
                // d(g) = a @ h = aa^T @ h
                dins[1] = make_bwd_mapped_matmul(st->base.get(), h, true, false, st->arp);
            }
        },
        []() {});
    auto* tapes = new Tapes(vector<Var*>{a, g}, &taped_h, move(cb));
    if (!runtime_flag_no_grad()) {
        save_var_version(tapes, aa);
        save_var_version(tapes, g);
    }
    return taped_ptr;
}

} // namespace

PyObject* wrap_mapped_matmul_operand_grads(
    PyObject* product_obj, PyObject* a_obj, PyObject* b_obj,
    PyObject* aa_obj, PyObject* bb_obj) {
    if (runtime_flag_no_grad()) Py_RETURN_NONE;
    if (!PyObject_TypeCheck(product_obj, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(a_obj, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b_obj, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(aa_obj, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(bb_obj, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    Var* prod = GET_RAW_PTR(VarHolder, product_obj)->var;
    Var* a = GET_RAW_PTR(VarHolder, a_obj)->var;
    Var* b = GET_RAW_PTR(VarHolder, b_obj)->var;
    Var* aa = GET_RAW_PTR(VarHolder, aa_obj)->var;
    Var* bb = GET_RAW_PTR(VarHolder, bb_obj)->var;
    if (prod->is_finished()) Py_RETURN_NONE;
    auto* mm = dynamic_cast<MappedMatmulOp*>(prod->input());
    if (!mm || !mm->bias.empty() || mm->a != aa || mm->b != bb) Py_RETURN_NONE;
    if (!a->dtype().is_float() || a->dtype() != b->dtype() || a->dtype() != prod->dtype())
        Py_RETURN_NONE;
    const size_t ndim = a->shape.size();
    if (ndim < 2 || b->shape.size() != ndim || aa->shape.size() != ndim || bb->shape.size() != ndim)
        Py_RETURN_NONE;
    for (size_t i = 0; i + 2 < ndim; ++i) {
        if (a->shape[i] != b->shape[i] || a->shape[i] != aa->shape[i] || b->shape[i] != bb->shape[i])
            Py_RETURN_NONE;
    }
    if (mm->trans_a) {
        if (a->shape[ndim - 2] != aa->shape[ndim - 1] || a->shape[ndim - 1] != aa->shape[ndim - 2])
            Py_RETURN_NONE;
    } else if (a != aa) {
        Py_RETURN_NONE;
    }
    if (mm->trans_b) {
        if (b->shape[ndim - 2] != bb->shape[ndim - 1] || b->shape[ndim - 1] != bb->shape[ndim - 2])
            Py_RETURN_NONE;
    } else if (b != bb) {
        Py_RETURN_NONE;
    }
    if (a->shape[ndim - 1] != b->shape[ndim - 2]) Py_RETURN_NONE;

    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
    auto st = std::make_shared<MappedMatmulGradState>();
    st->a_raw = a;
    st->b_raw = b;
    st->aa.reset(aa);
    st->bb.reset(bb);
    st->prod_dtype = prod->dtype();
    st->trans_a = mm->trans_a;
    st->trans_b = mm->trans_b;
    st->arp = mm->allow_reduced_precision;

    PyTensorFrontendScope frontend(Py_TYPE(product_obj));
    unique_ptr<VarHolder> taped(new VarHolder(make_tape(prod)));
    GradCallback cb(
        [st](int, Var** douts, int, VarPtr* dins) {
            VarPtr g_cast;
            Var* g = cast_if_needed(douts[0], st->prod_dtype, g_cast);
            if (var_needs_grad(st->a_raw)) {
                if (st->trans_b) {
                    VarPtr da = make_bwd_mapped_matmul(g, st->bb.get(), false, false, st->arp);
                    if (!runtime_flag_no_grad() && var_needs_grad(st->b_raw)) {
                        da = wrap_adjoint_b_t(da.ptr, g, st->b_raw, st->bb.get(), st->arp);
                    }
                    dins[0] = move(da);
                } else {
                    dins[0] = make_bwd_mapped_matmul(g, st->bb.get(), false, true, st->arp);
                }
            }
            if (var_needs_grad(st->b_raw)) {
                if (st->trans_a) {
                    VarPtr db = make_bwd_mapped_matmul(st->aa.get(), g, false, false, st->arp);
                    if (!runtime_flag_no_grad() && var_needs_grad(st->a_raw)) {
                        db = wrap_adjoint_a_t(db.ptr, st->a_raw, st->aa.get(), g, st->arp);
                    }
                    dins[1] = move(db);
                } else {
                    dins[1] = make_bwd_mapped_matmul(st->aa.get(), g, true, false, st->arp);
                }
            }
        },
        []() {});
    auto* tapes = new Tapes(vector<Var*>{a, b}, taped.get(), move(cb));
    save_var_version(tapes, aa);
    save_var_version(tapes, bb);
    return to_py_object<VarHolder*>(taped.release());
}

bool optim_params_plain(PyObject* params, PyObject* exact_var_type, bool require_trainable) {
    if (!PyList_CheckExact(params) && !PyTuple_CheckExact(params)) return false;
    if (!PyType_Check(exact_var_type)) return false;
    auto* vtype = reinterpret_cast<PyTypeObject*>(exact_var_type);
    if (!PyType_IsSubtype(vtype, &PyjtVarHolder.ht_type)) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(params);
    PyObject** items = PySequence_Fast_ITEMS(params);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* p = items[i];
        if (Py_TYPE(p) != vtype) return false;
        PyObject** dp = _PyObject_GetDictPtr(p);
        if (dp && *dp && PyDict_GET_SIZE(*dp) > 0) return false;
        if (require_trainable && !GET_RAW_PTR(VarHolder, p)->get_requires_grad())
            return false;
    }
    return true;
}

bool optim_state_buffers_aligned(PyObject* params, PyObject* state_lists, PyObject* var_type) {
    (void)var_type;
    if (!PyList_CheckExact(params) || !PyList_CheckExact(state_lists)) return false;
    const Py_ssize_t n = PyList_GET_SIZE(params);
    const Py_ssize_t m = PyList_GET_SIZE(state_lists);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* p = PyList_GET_ITEM(params, i);
        if (!PyObject_TypeCheck(p, &PyjtVarHolder.ht_type)) return false;
        Var* pv = GET_RAW_PTR(VarHolder, p)->var;
        for (Py_ssize_t j = 0; j < m; ++j) {
            PyObject* sl = PyList_GET_ITEM(state_lists, j);
            if (!PyList_CheckExact(sl) || PyList_GET_SIZE(sl) != n) return false;
            PyObject* b = PyList_GET_ITEM(sl, i);
            if (!PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)) return false;
            Var* bv = GET_RAW_PTR(VarHolder, b)->var;
            if (bv->placement != pv->placement || bv->device_id != pv->device_id)
                return false;
        }
    }
    return true;
}

bool optim_batch_update_vars(PyObject* targets, PyObject* values, PyObject* exact_var_type) {
    if (!PyList_CheckExact(targets) || !PyList_CheckExact(values) || !PyType_Check(exact_var_type))
        return false;
    auto* vtype = reinterpret_cast<PyTypeObject*>(exact_var_type);
    if (!PyType_IsSubtype(vtype, &PyjtVarHolder.ht_type)) return false;
    const Py_ssize_t n = PyList_GET_SIZE(targets);
    if (PyList_GET_SIZE(values) != n) return false;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* t = PyList_GET_ITEM(targets, i);
        PyObject* v = PyList_GET_ITEM(values, i);
        if (Py_TYPE(t) != vtype || !PyObject_TypeCheck(v, &PyjtVarHolder.ht_type))
            return false;
        if (GET_RAW_PTR(VarHolder, t)->var->dtype() != GET_RAW_PTR(VarHolder, v)->var->dtype())
            return false;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* th = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(targets, i));
        auto* vh = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(values, i));
        th->update(vh);
    }
    return true;
}

bool optim_batch_store_grads(PyObject* slots, PyObject* grads, PyObject* exact_var_type) {
    if (!PyList_CheckExact(slots) || (!PyList_CheckExact(grads) && !PyTuple_CheckExact(grads))
            || !PyType_Check(exact_var_type))
        return false;
    auto* vtype = reinterpret_cast<PyTypeObject*>(exact_var_type);
    if (!PyType_IsSubtype(vtype, &PyjtVarHolder.ht_type)) return false;
    const Py_ssize_t n = PyList_GET_SIZE(slots);
    if (PySequence_Fast_GET_SIZE(grads) != n) return false;
    PyObject** g_items = PySequence_Fast_ITEMS(grads);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* s = PyList_GET_ITEM(slots, i);
        PyObject* g = g_items[i];
        if (Py_TYPE(s) != vtype || !g || g == Py_None
                || !PyObject_TypeCheck(g, &PyjtVarHolder.ht_type))
            return false;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* sh = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(slots, i));
        auto* gh = GET_RAW_PTR(VarHolder, g_items[i]);
        gh->stop_grad();
        sh->update(gh);
    }
    return true;
}

bool optim_batch_zero_grad(PyObject* grads, PyObject* zeros, PyObject* exact_var_type) {
    if (!PyList_CheckExact(grads) || !PyList_CheckExact(zeros) || !PyType_Check(exact_var_type))
        return false;
    auto* vtype = reinterpret_cast<PyTypeObject*>(exact_var_type);
    if (!PyType_IsSubtype(vtype, &PyjtVarHolder.ht_type)) return false;
    const Py_ssize_t n = PyList_GET_SIZE(grads);
    if (PyList_GET_SIZE(zeros) != n) return false;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g = PyList_GET_ITEM(grads, i);
        PyObject* z = PyList_GET_ITEM(zeros, i);
        if (Py_TYPE(g) != vtype || Py_TYPE(z) != vtype)
            return false;
        PyObject** gdp = _PyObject_GetDictPtr(g);
        if (gdp && *gdp && PyDict_GET_SIZE(*gdp) > 0) return false;
        PyObject** zdp = _PyObject_GetDictPtr(z);
        if (zdp && *zdp && PyDict_GET_SIZE(*zdp) > 0) return false;
        Var* gv = GET_RAW_PTR(VarHolder, g)->var;
        Var* zv = GET_RAW_PTR(VarHolder, z)->var;
        if (zv->shape != gv->shape || zv->dtype() != gv->dtype()
                || zv->placement != gv->placement || zv->device_id != gv->device_id)
            return false;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* gh = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(grads, i));
        auto* zh = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(zeros, i));
        gh->update(zh);
    }
    return true;
}

PyObject* optim_fused_sgd_acl_fast(
    PyObject* params, PyObject* velocities, PyObject* gradients,
    double lr, double momentum, double weight_decay, double dampening,
    bool nesterov, bool first_step) {
    if (!runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl)
        Py_RETURN_NONE;
    if (!PyList_CheckExact(params) || !PyList_CheckExact(velocities)
            || !PyList_CheckExact(gradients))
        Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(params);
    if (n <= 0 || PyList_GET_SIZE(velocities) != n || PyList_GET_SIZE(gradients) != n)
        Py_RETURN_NONE;

    auto ambient = current_tensor_placement();
    if (ambient.explicit_backend && ambient.device.backend != BackendId::Acl)
        Py_RETURN_NONE;
    const int cur_dev = current_device();
    int batch_dev = -1;
    auto check_acl_var = [&](Var* v) -> bool {
        if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Acl)
            return false;
        if (v->allocator && !v->allocator->is_cuda())
            return false;
        if (v->flag(VarFlags::_host_resident))
            return false;
        const int dev = v->placement.explicit_backend
            ? v->placement.device.index
            : (v->allocator ? v->allocator->device() : (v->device_id >= 0 ? v->device_id : cur_dev));
        if (dev < 0) return false;
        if (batch_dev < 0) batch_dev = dev;
        else if (dev != batch_dev) return false;
        return true;
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* po = PyList_GET_ITEM(params, i);
        PyObject* vo = PyList_GET_ITEM(velocities, i);
        PyObject* go = PyList_GET_ITEM(gradients, i);
        if (!PyObject_TypeCheck(po, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(vo, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(go, &PyjtVarHolder.ht_type))
            Py_RETURN_NONE;
        Var* pv = GET_RAW_PTR(VarHolder, po)->var;
        Var* vv = GET_RAW_PTR(VarHolder, vo)->var;
        Var* gv = GET_RAW_PTR(VarHolder, go)->var;
        if (pv->dtype() != ns_float32 || vv->dtype() != ns_float32 || gv->dtype() != ns_float32)
            Py_RETURN_NONE;
        if (vv->shape != pv->shape || gv->shape != pv->shape)
            Py_RETURN_NONE;
        if (!check_acl_var(pv) || !check_acl_var(vv) || !check_acl_var(gv))
            Py_RETURN_NONE;
    }

    vector<VarPtr> keep_alive;
    vector<Var*> p_vars, v_vars, g_vars;
    p_vars.reserve(static_cast<size_t>(n));
    v_vars.reserve(static_cast<size_t>(n));
    g_vars.reserve(static_cast<size_t>(n));

    auto ensure_contig = [&](Var* v) -> Var* {
        if (v->is_contiguous()) return v;
        VarPtr c = contiguous_storage(v);
        Var* raw = c.ptr;
        keep_alive.push_back(move(c));
        return raw;
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        Var* pv = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(params, i))->var;
        Var* vv = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(velocities, i))->var;
        Var* gv = GET_RAW_PTR(VarHolder, PyList_GET_ITEM(gradients, i))->var;
        p_vars.push_back(ensure_contig(pv));
        v_vars.push_back(ensure_contig(vv));
        g_vars.push_back(ensure_contig(gv));
    }

    static auto make_fused_sgd =
        op_constructor<vector<VarPtr>, vector<Var*>&&, vector<Var*>&&, vector<Var*>&&,
                       float64, float64, float64, float64, bool, bool, bool, vector<Var*>&&>(
            "fused_sgd");

    PyTensorFrontendScope frontend(Py_TYPE(PyList_GET_ITEM(params, 0)));
    vector<Var*> no_rate;
    auto res = make_fused_sgd(
        move(p_vars), move(v_vars), move(g_vars),
        lr, momentum, weight_decay, dampening, nesterov, false, first_step, move(no_rate));
    if (static_cast<Py_ssize_t>(res.size()) != 2 * n)
        Py_RETURN_NONE;

    NullablePyObj out_p(PyList_New(n));
    NullablePyObj out_v(PyList_New(n));
    if (!out_p.obj || !out_v.obj)
        return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* np_obj = to_py_object<VarHolder*>(new VarHolder(move(res[i])));
        if (!np_obj) return nullptr;
        PyList_SET_ITEM(out_p.obj, i, np_obj);
        if (momentum == 0.0) {
            PyObject* old_v = PyList_GET_ITEM(velocities, i);
            Py_INCREF(old_v);
            PyList_SET_ITEM(out_v.obj, i, old_v);
        } else {
            PyObject* nv_obj = to_py_object<VarHolder*>(new VarHolder(move(res[n + i])));
            if (!nv_obj) return nullptr;
            PyList_SET_ITEM(out_v.obj, i, nv_obj);
        }
    }
    NullablePyObj tup(PyTuple_New(2));
    if (!tup.obj) return nullptr;
    PyTuple_SET_ITEM(tup.obj, 0, out_p.release());
    PyTuple_SET_ITEM(tup.obj, 1, out_v.release());
    return tup.release();
}

} // namespace jittor
