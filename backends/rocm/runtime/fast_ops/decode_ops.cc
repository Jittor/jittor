// Included by the pyjt registration header in the on-demand ROCm extension.
// No op definitions are registered; a miss leaves the caller's graph intact.
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_module_call.h"
#include "core/graph.h"
#include "core/memory_profiler.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "runtime/graph_pool.h"
#include "runtime/rematerialization_scope.h"
#include <climits>
#include <cmath>

namespace jittor {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
DECLARE_FLAG(int, trace_py_var);
DECLARE_FLAG(int, use_threading);
DECLARE_FLAG(int, auto_mixed_precision_level);
namespace {
using namespace compat_fast_detail;
using namespace rocm_decode;

bool eager_active() {
    return runtime_flag_no_grad() && runtime_use_cuda() && accelerator_backend_id() == BackendId::Rocm
        && !amp_reg && !auto_mixed_precision_level && !keep_graph && !save_mem && !check_graph
        && !use_threading && !trace_py_var && !profiler_enable && !profile_memory_enable && !V_ON(1)
        && !graph_capture_active() && !state_capture_active() && !step_trace_active()
        && !rematerialization_has_recording_owner()
        && !async_exec_inflight.load(std::memory_order_acquire);
}

// Inspect only exact frontend types and their live ownership markers. In
// particular, never treat a wrapper subclass as its backing native payload.
Var* plain(PyObject* obj) {
    if (!is_plain_frontend_var(obj) || !GET_INITED_FLAG(VarHolder, 1, obj)
            || Py_TYPE(obj)->tp_getattro != PyObject_GenericGetAttr) return nullptr;
    static auto* wrapper = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* scalar = PyUnicode_InternFromString("_torch_0d");
    static auto* owner = PyUnicode_InternFromString("_torch_data_owner");
    static auto* cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static auto* state_key = PyUnicode_InternFromString("_torch_object_state");
    if (!wrapper || !scalar || !owner || !cpu || !state_key) return nullptr;
    auto* attr = _PyType_Lookup(Py_TYPE(obj), wrapper);
    if (attr && attr != Py_None) return nullptr;
    auto** dict = _PyObject_GetDictPtr(obj);
    if (dict && *dict) {
        for (auto* marker : {wrapper, scalar, owner, cpu}) {
            attr = PyDict_GetItem(*dict, marker);
            if (attr && attr != Py_None && attr != Py_False) return nullptr;
        }
        // Logical ownership state is handled by the ordinary frontend.
        if (auto* state = PyDict_GetItem(*dict, state_key); state && state != Py_None)
            return nullptr;
    }
    auto* holder = GET_RAW_PTR(VarHolder, obj);
    auto* v = holder->var;
    if (!v || v->grad_hook || v->capture_owners || v->num <= 0
            || (holder->view && !can_read_original_storage(v))
            || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_first_order_only)) return nullptr;
    return v;
}

bool tracks_gradient(Var* v) {
    v->refresh_alias_requires_grad();
    return !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
}

Type float_type(NanoString dtype) {
    if (dtype == ns_float32) return Type::Float;
    if (dtype == ns_float16) return Type::Half;
    if (dtype == ns_bfloat16) return Type::BFloat;
    return Type::None;
}

// Recognize expand + reshape of a singleton group dimension while the
// expansion is still pending. Peeling only pure nodes keeps any ordering
// edges, unusual slices, already materialized repeats, and other layouts on
// the ordinary path. We never construct an alias that needs its own sync.
Var* pure_input(Var* v, OpId id) {
    if (!v || v->is_finished()) return nullptr;
    auto* op = v->input();
    if (!op || !op->is_op(id) || op->_inputs.empty() || op_has_control_deps(op)) return nullptr;
    return op->inputs().front();
}

Var* skip_clones(Var* v) {
    static const auto clone = get_op_id("clone");
    while (auto* input = pure_input(v, clone)) v = input;
    return v;
}

Var* repeated_source(Var* v) {
    static const auto reshape = get_op_id("reshape");
    auto* repeated = skip_clones(pure_input(skip_clones(v), reshape));
    if (auto* input = pure_input(repeated, op_ids::contiguous())) repeated = skip_clones(input);
    auto* singleton = skip_clones(pure_input(repeated, op_ids::broadcast_to()));
    if (!singleton || singleton->shape.size() != 5 || repeated->shape.size() != 5) return nullptr;
    const auto& s = repeated->shape;
    const NanoVector singleton_shape = {s[0], s[1], 1, s[3], s[4]};
    if (s[1] <= 0 || s[2] <= 1 || s[0] != v->shape[0] || s[1] * s[2] != v->shape[1]
            || s[3] != v->shape[2] || s[4] != v->shape[3]
            || singleton->shape != singleton_shape) return nullptr;
    if (singleton->is_finished() && !singleton->input()) {
        if (singleton->storage_offset_bytes == 0
                && singleton->dtype() == v->dtype()
                && can_read_original_storage(singleton))
            return singleton;
        return nullptr;
    }
    auto* src = pure_input(singleton, op_ids::getitem());
    if (src && !singleton->input()->is_storage_view()) return nullptr;
    if (!src) src = pure_input(singleton, reshape);
    const NanoVector source_shape = {s[0], s[1], s[3], s[4]};
    if (!src || src->shape != source_shape
            || src->storage_offset_bytes != singleton->storage_offset_bytes
            || src->dtype() != v->dtype() || !can_read_original_storage(src)) return nullptr;
    for (int i = 0; i < 4; ++i)
        if (src->shape[i] > 1 && src->storage_stride(i) != singleton->storage_stride(i + (i >= 2)))
            return nullptr;
    return src;
}

Layout4 layout(Var* v, int rank) {
    Layout4 result{};
    for (int i = 0; i < rank; ++i) result.stride[4 - rank + i] = v->storage_stride(i);
    return result;
}

Layout4 kv_layout(Var* v) {
    if (v->shape.size() == 5) {
        Layout4 result{};
        result.stride[0] = v->storage_stride(0);
        result.stride[1] = v->storage_stride(1);
        result.stride[2] = v->storage_stride(3);
        result.stride[3] = v->storage_stride(4);
        return result;
    }
    return layout(v, 4);
}

bool dense_channels_last(Var* v) {
    if (v->shape.size() != 4 || v->storage_offset_bytes != 0) return false;
    int64_t expected = 1;
    for (int axis : {1, 3, 2, 0}) {
        const int64_t len = v->shape[axis];
        if (len <= 0 || (len > 1 && v->storage_stride(axis) != expected)) return false;
        expected *= len;
    }
    return true;
}

bool wave64_device(int device) {
    // ROCm builds may also target wave32 devices. Do not run a wave64
    // reduction on one, and do not query properties on every launch.
    static int widths[64]{};
    if (!widths[device]) {
        hipDeviceProp_t props{};
        const auto status = hipGetDeviceProperties(&props, device);
        CHECK(status == hipSuccess) << hipGetErrorString(status);
        widths[device] = props.warpSize;
    }
    return widths[device] == 64;
}

bool materialized(Var* v) {
    return v->is_finished() && v->mem_ptr && v->allocator;
}

struct Launch {
    TryExecutorEntryScope entry;
    Device device{BackendId::Rocm, -1};
    Allocator* allocator = nullptr;

    Launch() {
        if (!entry.owns || async_exec_inflight.load(std::memory_order_acquire)) return;
        device.index = current_device();
        auto placement = frontend_placement_request();
        if (device.index < 0 || device.index >= 64 || graph_pool_allocator(device)
                || (placement.explicit_backend && placement != TensorPlacement(device))) return;
        allocator = get_regular_allocator(device, false);
    }

    bool ready(Var* v) const {
        return allocator && materialized(v)
            && (v->allocator == allocator || v->allocator == &delay_free)
            && v->allocator->device() == device.index && v->device_id == device.index
            && (!v->placement.explicit_backend || v->placement == TensorPlacement(device));
    }

    VarPtr output(const NanoVector& shape, NanoString dtype, TensorPlacement placement) const {
        VarPtr out(shape, dtype);
        out->placement = placement;
        out->device_id = device.index;
        out->set_stop_grad();
        CHECK(out->alloc(allocator));
        return out;
    }

    hipStream_t begin() const {
        if (!backend_compute_stream_owned_here()) backend_compute_stream_acquire();
        auto stream = backend_stream(device, BackendStreamKind::Compute);
        record_active_launch(stream);
        return reinterpret_cast<hipStream_t>(stream.handle);
    }

    void end() const {
        backend_compute_stream_release(1ull << device.index);
        const auto status = hipGetLastError();
        CHECK(status == hipSuccess) << hipGetErrorString(status);
    }
};

PyObject* wrap(VarPtr&& out, PyObject* like) {
    out->finish_pending_liveness();
    return make_py_var_typed(Py_TYPE(like), std::move(out), false);
}

bool matching_frontend_type(std::initializer_list<PyObject*> operands) {
    auto it = operands.begin();
    PyTypeObject* type = Py_TYPE(*it);
    for (++it; it != operands.end(); ++it) {
        if (*it && *it != Py_None && Py_TYPE(*it) != type) return false;
    }
    PyObjHolder expected;
    expected.obj = fast_wrap_plain_frontend_type(*operands.begin());
    if (!expected.obj) {
        PyErr_Clear();
        return false;
    }
    return expected.obj == reinterpret_cast<PyObject*>(type);
}

} // namespace
#endif

PyObject* rocm_fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* mask,
                                bool causal, PyObject* scale, bool gqa) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!eager_active()) Py_RETURN_NONE;
    auto* a = plain(q);
    auto* b = plain(k);
    auto* c = plain(v);
    auto* m = mask == Py_None ? nullptr : plain(mask);
    if (!a || !b || !c || (mask != Py_None && !m) || (m && causal)
            || !matching_frontend_type({q, k, v, mask})
            || a->placement != b->placement || a->placement != c->placement
            || (m && m->placement != a->placement)
            || tracks_gradient(a) || tracks_gradient(b) || tracks_gradient(c)
            || (m && tracks_gradient(m))) Py_RETURN_NONE;
    const auto& qs = a->shape;
    const auto& ks = b->shape;
    const auto& vs = c->shape;
    if (qs.size() != 4 || qs[2] != 1 || ks.size() != 4 || vs.size() != 4) Py_RETURN_NONE;
    const auto batch = qs[0], heads = qs[1], width = qs[3];
    const auto kv = ks[1], length = ks[2], value_width = vs[3];
    if (batch <= 0 || heads <= 0 || batch > INT_MAX / heads || kv <= 0 || heads % kv
            || (!gqa && heads != kv) || length <= 0 || length > token_tile * max_splits
            || width <= 0 || width > INT_MAX - 256 || value_width <= 0 || value_width > INT_MAX - 256
            || ks[0] != batch || vs[0] != batch || ks[3] != width || vs[1] != kv
            || vs[2] != length) Py_RETURN_NONE;
    const NanoString dtype = a->dtype();
    const auto type = float_type(dtype);
    if (type == Type::None || b->dtype() != dtype || c->dtype() != dtype) Py_RETURN_NONE;
    int64 group = heads / kv;
    if (group == 1 && !b->is_finished() && !c->is_finished()) {
        auto* k_src = repeated_source(b);
        auto* v_src = repeated_source(c);
        if (k_src && v_src && k_src->shape[1] == v_src->shape[1]) {
            b = k_src;
            c = v_src;
            group = heads / b->shape[1];
        }
    }
    if (!materialized(a) || !materialized(b) || !materialized(c) || (m && !materialized(m))) Py_RETURN_NONE;
    Launch launch;
    if (!launch.ready(a) || !launch.ready(b) || !launch.ready(c) || (m && !launch.ready(m))
            || !wave64_device(launch.device.index)) Py_RETURN_NONE;
    Attention args{};
    args.mask_type = Type::None;
    if (m) {
        const int rank = m->shape.size();
        if (rank < 1 || rank > 4) Py_RETURN_NONE;
        if (m->dtype() == ns_bool) args.mask_type = Type::Bool;
        else if (m->dtype() == dtype || m->dtype() == ns_float32) args.mask_type = float_type(m->dtype());
        else Py_RETURN_NONE;
        const int64 dims[] = {batch, heads, 1, length};
        for (int i = 0; i < rank; ++i) {
            const int axis = 4 - rank + i;
            if (m->shape[i] != 1 && m->shape[i] != dims[axis]) Py_RETURN_NONE;
            args.mask.stride[axis] = m->shape[i] == 1 ? 0 : m->storage_stride(i);
        }
    }
    const double default_scale = 1.0 / std::sqrt(double(width));
    double factor = default_scale;
    if (scale != Py_None) {
        if (PyFloat_CheckExact(scale)) factor = PyFloat_AS_DOUBLE(scale);
        else if (PyLong_CheckExact(scale)) {
            factor = PyLong_AsDouble(scale);
            if (PyErr_Occurred()) return nullptr;
        } else Py_RETURN_NONE;
    }
    if (!std::isfinite(float(factor))) Py_RETURN_NONE;
    args.q_scale = float(factor);
    args.k_scale = args.score_scale = 1.f;
    if (type != Type::Float && !m && !causal
            && a->storage_stride(3) == 1
            && b->storage_stride(b->shape.size() - 1) == 1
            && c->storage_stride(c->shape.size() - 1) == 1
            && std::abs(factor - default_scale) <= 1e-12) {
        args.q_scale = 1.f;
        args.score_scale = float(factor);
    } else if (type == Type::Float && std::abs(factor) > 1.) {
        args.k_scale = float(std::sqrt(std::abs(factor)));
        args.q_scale = std::copysign(args.k_scale, factor);
    }
    args.q = layout(a, 4);
    args.k = kv_layout(b);
    args.v = kv_layout(c);
    args.heads = heads;
    args.group = group;
    args.length = length;
    args.width = width;
    args.value_width = value_width;
    args.causal = causal;
    args.chunk = token_tile;
    args.splits = (length + args.chunk - 1) / args.chunk;
    const int64 slots = batch * heads * args.splits;
    if (args.splits > 1 && slots > (1 << 23) / (value_width + 2)) Py_RETURN_NONE;
    auto out = launch.output({batch, heads, 1, value_width}, dtype, a->placement);
    VarPtr scratch;
    if (args.splits > 1) scratch = launch.output({slots * (value_width + 2)}, ns_float32, a->placement);
    auto stream = launch.begin();
    sdpa(a->mem_ptr, b->mem_ptr, c->mem_ptr, m ? m->mem_ptr : nullptr, out->mem_ptr,
         scratch ? scratch->ptr<float>() : nullptr, batch * heads, type, args, stream);
    launch.end();
    if (scratch) scratch->finish_pending_liveness();
    return wrap(std::move(out), q);
#else
    (void)q; (void)k; (void)v; (void)mask; (void)causal; (void)scale; (void)gqa;
    Py_RETURN_NONE;
#endif
}

// Reuse the stock single-query provider's prepared source for pending dense
// operands. Unlike the direct launcher, this builds an ordinary graph node
// and leaves projections/cache updates lazy.
PyObject* rocm_pending_sdpa(PyObject* q, PyObject* k, PyObject* v, PyObject* scale,
                            bool gqa, PyObject* source, PyObject* types) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    using namespace compat_fast_detail;
    if (!eager_active() || !PyCallable_Check(source)) Py_RETURN_NONE;
    if (!PyTuple_CheckExact(types)) Py_RETURN_NONE;
    auto* type = Py_TYPE(q);
    if (type != Py_TYPE(k) || type != Py_TYPE(v)) Py_RETURN_NONE;
    PyObject* slots = nullptr;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2) Py_RETURN_NONE;
        if (PyTuple_GET_ITEM(row, 0) == reinterpret_cast<PyObject*>(type))
            slots = PyTuple_GET_ITEM(row, 1);
    }
    if (!slots || !PyTuple_CheckExact(slots)) Py_RETURN_NONE;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(slots); ++i) {
        auto* slot = PyTuple_GET_ITEM(slots, i);
        if (!PyTuple_CheckExact(slot) || PyTuple_GET_SIZE(slot) != 2) Py_RETURN_NONE;
        auto* name = PyTuple_GET_ITEM(slot, 0);
        auto* expected = PyTuple_GET_ITEM(slot, 1);
        if (!PyUnicode_CheckExact(name)) Py_RETURN_NONE;
        auto* actual = _PyType_Lookup(type, name);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) Py_RETURN_NONE;
        for (auto* obj : {q, k, v}) {
            auto** dict = _PyObject_GetDictPtr(obj);
            if (dict && *dict && PyDict_GetItem(*dict, name)) Py_RETURN_NONE;
        }
    }
    auto* a = plain(q);
    auto* b = plain(k);
    auto* c = plain(v);
    if (!a || !b || !c || a->shape.size() != 4 || b->shape.size() != 4
            || b->shape != c->shape || a->shape[2] != 1
            || a->shape[0] != b->shape[0] || a->shape[3] != b->shape[3]
            || !a->is_contiguous() || !b->is_contiguous() || !c->is_contiguous()
            || a->storage_offset_bytes || b->storage_offset_bytes || c->storage_offset_bytes)
        Py_RETURN_NONE;
    const auto width = a->shape[3], length = b->shape[2], heads = a->shape[1];
    const auto kv = b->shape[1], batch = a->shape[0];
    if (width <= 0 || width > 256 || length < 128 || length > 4096
            || heads <= 0 || kv <= 0 || heads % kv || (!gqa && heads != kv)
            || batch <= 0 || batch > INT_MAX / heads) Py_RETURN_NONE;
    const auto dtype = a->dtype();
    if (float_type(dtype) == Type::None || b->dtype() != dtype || c->dtype() != dtype)
        Py_RETURN_NONE;
    // The Python provider can peel an explicit repeat of grouped heads.
    // Leave that optimization to its owner rather than building a larger
    // attention graph on the expanded operands.
    if (!gqa && repeated_source(b) && repeated_source(c)) Py_RETURN_NONE;
    const double factor = 1.0 / std::sqrt(double(width));
    if (scale != Py_None) {
        double val;
        if (PyFloat_CheckExact(scale)) val = PyFloat_AS_DOUBLE(scale);
        else if (PyLong_CheckExact(scale)) {
            val = PyLong_AsDouble(scale);
            if (PyErr_Occurred()) return nullptr;
        } else Py_RETURN_NONE;
        if (!std::isfinite(val) || std::abs(val - factor) > 1e-12) Py_RETURN_NONE;
    }
    int device = a->device_id;
    if (device < 0 || device >= 64 || device != current_device()) Py_RETURN_NONE;
    auto placement = frontend_placement_request();
    for (auto* input : {a, b, c}) {
        if (!input->placement.explicit_backend
                || input->placement != TensorPlacement(Device{BackendId::Rocm, device})
                || input->device_id != device || input->storage_stride(3) != 1
                || (placement.explicit_backend && placement != input->placement)) Py_RETURN_NONE;
    }
    static int supported[64]{};
    if (!supported[device]) {
        hipDeviceProp_t props{};
        auto status = hipGetDeviceProperties(&props, device);
        CHECK(status == hipSuccess) << hipGetErrorString(status);
        supported[device] = std::strncmp(props.gcnArchName, "gfx928", 6) == 0
            && (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':') ? 1 : -1;
    }
    if (supported[device] != 1) Py_RETURN_NONE;
    const int64 rows = batch * heads;
    bool split = length > 512 && rows * length <= (1 << 23);
    const int tile = (width + 15) / 16 * 16;
    const bool exact = width % 16 == 0;
    using Key = std::tuple<uint32, bool, int, bool>;
    struct Entry { const string* token; std::shared_ptr<CodeEntrySlot> slot; };
    static std::map<Key, Entry> entries;
    static PyObject* source_owner = nullptr;
    if (!source_owner) {
        Py_INCREF(source);
        source_owner = source;
    }
    if (source_owner != source) Py_RETURN_NONE;
    auto key = std::make_tuple(uint32(dtype), split, tile, exact);
    auto it = entries.find(key);
    if (it == entries.end()) {
        PyObjHolder text(PyObject_CallFunction(source, "sOOiO", "none", dtype == ns_float32 ? Py_True : Py_False,
                                              split ? Py_True : Py_False, tile, exact ? Py_True : Py_False));
        if (!text.obj) return nullptr;
        const char* code = PyUnicode_AsUTF8(text.obj);
        if (!code) return nullptr;
        if (entries.size() >= 128) entries.clear();
        it = entries.emplace(key, Entry{&code_source_token("#include <cstdint>\n#include <cmath>\n#include <hip/hip_runtime.h>", code),
                                        std::make_shared<CodeEntrySlot>()}).first;
        if (GET_RAW_PTR(VarHolder, q)->var != a || GET_RAW_PTR(VarHolder, k)->var != b
                || GET_RAW_PTR(VarHolder, v)->var != c) Py_RETURN_NONE;
    }
    PyTensorFrontendScope scope(q, nullptr, 0, false);
    vector<Var*> inputs{GET_RAW_PTR(VarHolder, q)->grad_input(), GET_RAW_PTR(VarHolder, k)->grad_input(),
                        GET_RAW_PTR(VarHolder, v)->grad_input()};
    if (inputs[0] != a || inputs[1] != b || inputs[2] != c) Py_RETURN_NONE;
    static auto build = op_constructor<vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&,
        vector<Var*>&&, const string*, const string*, CodeScalars&&, DataMap&&, string&&,
        std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
        std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");
    vector<NanoVector> shapes{a->shape};
    vector<NanoString> dtypes{dtype};
    if (split) {
        shapes.push_back({rows, length});
        dtypes.push_back(ns_float32);
    }
    auto out = build(std::move(shapes), std::move(dtypes), std::move(inputs), nullptr,
                     it->second.token, {}, {}, "rocm", it->second.slot, {}, "", {}, "",
                     nullptr, nullptr);
    for (auto& item : out) item->set_stop_grad();
    return make_py_var_typed(type, std::move(out[0]), true);
#else
    (void)q; (void)k; (void)v; (void)scale; (void)gqa; (void)source; (void)types;
    Py_RETURN_NONE;
#endif
}

PyObject* rocm_fast_cat2(PyObject* tensors, int64_t dim) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!eager_active() || (concat_selector_state && !concat_selector_unchanged())
            || kernel_op_registered("tensor.setitem")) Py_RETURN_NONE;
    const bool tuple = PyTuple_CheckExact(tensors);
    if (tuple ? PyTuple_GET_SIZE(tensors) != 2
              : !PyList_CheckExact(tensors) || PyList_GET_SIZE(tensors) != 2) Py_RETURN_NONE;
    auto* x = tuple ? PyTuple_GET_ITEM(tensors, 0) : PyList_GET_ITEM(tensors, 0);
    auto* y = tuple ? PyTuple_GET_ITEM(tensors, 1) : PyList_GET_ITEM(tensors, 1);
    auto* a = plain(x);
    auto* b = plain(y);
    if (!a || !b || !matching_frontend_type({x, y}) || a->placement != b->placement
            || !materialized(a) || !materialized(b)
            || tracks_gradient(a) || tracks_gradient(b) || a->dtype() != b->dtype() || b->num > INT_MAX || a->num > INT_MAX - b->num)
        Py_RETURN_NONE;
    const auto dtype = a->dtype();
    if (float_type(dtype) == Type::None && dtype != ns_int32 && dtype != ns_int64) Py_RETURN_NONE;
    const int rank = a->shape.size();
    if (dim < 0) dim += rank;
    if (dim < 0 || dim >= rank || int(b->shape.size()) != rank) Py_RETURN_NONE;
    const bool dense = a->is_contiguous() && b->is_contiguous();
    if (!dense && rank > 4) Py_RETURN_NONE;
    if (!dense && rank == 4 && dim == 1
            && (dtype == ns_float16 || dtype == ns_bfloat16)
            && dense_channels_last(a) && dense_channels_last(b))
        Py_RETURN_NONE;
    Launch launch;
    if (!launch.ready(a) || !launch.ready(b)) Py_RETURN_NONE;
    NanoVector shape;
    Cat args{};
    uint32_t outer = 1;
    for (int i = 0; i < rank; ++i) {
        if (i != dim && a->shape[i] != b->shape[i]) Py_RETURN_NONE;
        if (i < dim) outer *= a->shape[i];
        shape.push_back(a->shape[i] + (i == dim ? b->shape[i] : 0));
    }
    args.count = a->num + b->num;
    if (dense) {
        args.left = a->num / outer;
        args.right = b->num / outer;
    } else {
        args.a = layout(a, rank);
        args.b = layout(b, rank);
        for (int i = 0; i < 4; ++i) args.extent[i] = i < 4 - rank ? 1 : shape[i - (4 - rank)];
        args.dim = 4 - rank + dim;
        args.left = a->shape[dim];
    }
    auto out = launch.output(shape, dtype, a->placement);
    auto stream = launch.begin();
    cat2(a->mem_ptr, b->mem_ptr, out->mem_ptr, dtype.dsize(), dense, args, stream);
    launch.end();
    return wrap(std::move(out), x);
#else
    (void)tensors; (void)dim;
    Py_RETURN_NONE;
#endif
}

#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
namespace {
PyObject* eager_rms(PyObject* x, Var* a, Var* w, double eps) {
    if (!eager_active() || plain(x) != a) Py_RETURN_NONE;
    Launch launch;
    if (!launch.ready(a) || !launch.ready(w) || !wave64_device(launch.device.index)) Py_RETURN_NONE;
    const auto width = a->shape[a->shape.size() - 1];
    auto out = launch.output(a->shape, a->dtype(), a->placement);
    auto stream = launch.begin();
    rms(a->mem_ptr, w->mem_ptr, out->mem_ptr, a->num / width, width, float(eps), stream);
    launch.end();
    return wrap(std::move(out), x);
}
} // namespace
#endif

PyObject* rocm_fast_rms_launcher() {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    return PyCapsule_New(reinterpret_cast<void*>(&eager_rms), rocm_decode::rms_capsule, nullptr);
#else
    Py_RETURN_NONE;
#endif
}
} // namespace jittor
