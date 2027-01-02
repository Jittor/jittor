// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/backend_dispatch.h"
#include <atomic>
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "runtime/async_exec.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace jittor {

DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, fuse_op_limit);
DECLARE_FLAG(int, fuse_op_hard_limit);
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {

using SlotTable = std::array<std::array<BackendOpEntry, kBackendOpSlotCount>, kBackendSlotBackendCount>;

SlotTable& op_table() {
    // Intentionally leaked process-lifetime flat table (zero static-dtor order issues).
    static auto* table = new SlotTable();
    return *table;
}

static constexpr const char* kSlotNames[kBackendOpSlotCount] = {
    "unary_ext",
    "binary_ext",
    "silu",
    "glu",
    "prelu",
    "softmax",
    "loss",
    "nll_loss",
    "cross_entropy",
    "multi_tensor_l2_norm",
    "multi_tensor_clip_scale",
    "cosine_sim",
    "layer_norm",
    "rms_norm",
    "reduce_ext",
    "arg_reduce",
    "scan",
    "cumminmax",
    "count_nonzero",
    "order",
    "unique",
    "nonzero",
    "masked_select",
    "searchsorted",
    "embedding",
    "gather",
    "scatter",
    "masked_fill",
    "shape",
    "repeat",
    "cat2",
    "cat_n",
    "slice_fill",
    "avg_pool",
    "max_pool",
    "resize",
    "grid_sample",
    "affine_grid",
    "pad4d",
    "dot",
    "linalg_pair",
    "sdpa",
    "diag",
    "group_norm",
    "cross",
    "linalg",
};

const std::unordered_map<string, BackendOpSlot>& slot_name_map() {
    static auto* m = []() {
        auto* map = new std::unordered_map<string, BackendOpSlot>();
        map->reserve(kBackendOpSlotCount * 2);
        for (size_t i = 0; i < kBackendOpSlotCount; ++i) {
            (*map)[kSlotNames[i]] = static_cast<BackendOpSlot>(i);
        }
        return map;
    }();
    return *m;
}

inline BackendId infer_dispatch_backend(PyObject* const* args, Py_ssize_t nargs) {
    VarHolder* vh = nullptr;
    if (nargs > 0 && args[0]) {
        PyObject* a0 = args[0];
        if (PyObject_TypeCheck(a0, &PyjtVarHolder.ht_type)) {
            vh = GET_RAW_PTR(VarHolder, a0);
        } else if (PyList_Check(a0) && PyList_GET_SIZE(a0) > 0) {
            PyObject* elem = PyList_GET_ITEM(a0, 0);
            if (PyObject_TypeCheck(elem, &PyjtVarHolder.ht_type))
                vh = GET_RAW_PTR(VarHolder, elem);
        } else if (PyTuple_Check(a0) && PyTuple_GET_SIZE(a0) > 0) {
            PyObject* elem = PyTuple_GET_ITEM(a0, 0);
            if (PyObject_TypeCheck(elem, &PyjtVarHolder.ht_type))
                vh = GET_RAW_PTR(VarHolder, elem);
        }
    }
    if (vh && vh->var && vh->var->placement.explicit_backend) {
        return vh->var->placement.device.backend;
    }
    return runtime_use_cuda() ? accelerator_backend_id() : BackendId::Cpu;
}

inline PyObject* dispatch_slot_fast(BackendOpSlot slot, PyObject* const* args, Py_ssize_t nargs) {
    BackendId bid = infer_dispatch_backend(args, nargs);
    size_t bidx = static_cast<size_t>(bid);
    if (bidx >= kBackendSlotBackendCount) Py_RETURN_NONE;
    const BackendOpEntry& entry = op_table()[bidx][static_cast<size_t>(slot)];
    if (!entry.py_fn) Py_RETURN_NONE;
    if (!entry.allow_amp && amp_reg != 0) Py_RETURN_NONE;
    try {
        GraphEntryScope graph_entry{true};
        PyTensorFrontendScope frontend_scope(
            nullptr, const_cast<PyObject**>(args), static_cast<int64>(nargs), true);
        PyObject* res = entry.py_fn(args, nargs);
        if (res) return res;
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(e), e.what());
        return nullptr;
    }
}

struct BackendOpCallableObject {
    PyObject_HEAD
    BackendOpSlot slot;
#if PY_VERSION_HEX >= 0x03090000
    vectorcallfunc vectorcall;
#endif
};

#if PY_VERSION_HEX >= 0x03090000
static PyObject* backend_op_vectorcall(
    PyObject* self_obj, PyObject* const* args, size_t nargsf, PyObject* kwnames
) {
    if (kwnames && PyTuple_GET_SIZE(kwnames) > 0) {
        PyErr_SetString(PyExc_TypeError, "backend op dispatcher accepts positional arguments only");
        return nullptr;
    }
    auto* self = reinterpret_cast<BackendOpCallableObject*>(self_obj);
    return dispatch_slot_fast(self->slot, args, PyVectorcall_NARGS(nargsf));
}
#else
static PyObject* backend_op_tp_call(PyObject* self_obj, PyObject* args, PyObject* kwargs) {
    if (kwargs && PyDict_GET_SIZE(kwargs) > 0) {
        PyErr_SetString(PyExc_TypeError, "backend op dispatcher accepts positional arguments only");
        return nullptr;
    }
    auto* self = reinterpret_cast<BackendOpCallableObject*>(self_obj);
    Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    PyObject* const* items = nargs > 0 ? &PyTuple_GET_ITEM(args, 0) : nullptr;
    return dispatch_slot_fast(self->slot, items, nargs);
}
#endif

static PyObject* backend_op_repr(PyObject* self_obj) {
    auto* self = reinterpret_cast<BackendOpCallableObject*>(self_obj);
    return PyUnicode_FromFormat("<jittor.BackendOp '%s'>", backend_op_slot_name(self->slot));
}

static PyTypeObject BackendOpCallableType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "jittor_core.BackendOpCallable",      /* tp_name */
    sizeof(BackendOpCallableObject),      /* tp_basicsize */
    0,                                    /* tp_itemsize */
    nullptr,                              /* tp_dealloc */
#if PY_VERSION_HEX >= 0x03090000
    offsetof(BackendOpCallableObject, vectorcall), /* tp_vectorcall_offset */
#else
    0,                                    /* tp_print */
#endif
    nullptr,                              /* tp_getattr */
    nullptr,                              /* tp_setattr */
    nullptr,                              /* tp_as_async */
    backend_op_repr,                      /* tp_repr */
    nullptr,                              /* tp_as_number */
    nullptr,                              /* tp_as_sequence */
    nullptr,                              /* tp_as_mapping */
    nullptr,                              /* tp_hash */
#if PY_VERSION_HEX >= 0x03090000
    PyVectorcall_Call,                    /* tp_call */
#else
    backend_op_tp_call,                   /* tp_call */
#endif
    nullptr,                              /* tp_str */
    nullptr,                              /* tp_getattro */
    nullptr,                              /* tp_setattro */
    nullptr,                              /* tp_as_buffer */
#if PY_VERSION_HEX >= 0x03090000
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL, /* tp_flags */
#else
    Py_TPFLAGS_DEFAULT,                   /* tp_flags */
#endif
    "Lock-free C++ backend operator dispatcher callable", /* tp_doc */
};

static bool ensure_callable_type_ready() {
    static bool ready = false;
    if (!ready) {
        if (PyType_Ready(&BackendOpCallableType) < 0) return false;
        ready = true;
    }
    return true;
}

} // namespace

const char* backend_op_slot_name(BackendOpSlot slot) {
    size_t idx = static_cast<size_t>(slot);
    USER_CHECK(idx < kBackendOpSlotCount) << "Invalid BackendOpSlot " << idx;
    return kSlotNames[idx];
}

bool parse_backend_op_slot(const string& name, BackendOpSlot& out) {
    const auto& m = slot_name_map();
    auto it = m.find(name);
    if (it == m.end()) return false;
    out = it->second;
    return true;
}

void register_backend_op(
    BackendId backend,
    BackendOpSlot slot,
    BackendPyDispatchFn py_fn,
    const char* impl_name,
    uint32_t dtype_mask,
    bool allow_amp
) {
    size_t bidx = static_cast<size_t>(backend);
    size_t sidx = static_cast<size_t>(slot);
    USER_CHECK(bidx < kBackendSlotBackendCount) << "Invalid BackendId " << bidx;
    USER_CHECK(sidx < kBackendOpSlotCount) << "Invalid BackendOpSlot " << sidx;
    USER_CHECK(py_fn != nullptr && impl_name && impl_name[0] != '\0')
        << "Backend op registration requires non-null handler and impl_name";
    auto& entry = op_table()[bidx][sidx];
    USER_CHECK(entry.py_fn == nullptr)
        << "Duplicate backend op registration for slot " << kSlotNames[sidx]
        << " on backend " << bidx;
    entry.py_fn = py_fn;
    entry.impl_name = impl_name;
    entry.dtype_mask = dtype_mask;
    entry.allow_amp = allow_amp;
}

const BackendOpEntry& lookup_backend_op(BackendId backend, BackendOpSlot slot) {
    size_t bidx = static_cast<size_t>(backend);
    size_t sidx = static_cast<size_t>(slot);
    USER_CHECK(bidx < kBackendSlotBackendCount && sidx < kBackendOpSlotCount);
    return op_table()[bidx][sidx];
}

vector<string> backend_dtype_mask_names(uint32_t mask) {
    static constexpr struct { uint32_t bit; const char* name; } kBits[] = {
        {kDtypeFloat32,  "float32"},
        {kDtypeFloat16,  "float16"},
        {kDtypeBFloat16, "bfloat16"},
        {kDtypeFloat64,  "float64"},
        {kDtypeInt32,    "int32"},
        {kDtypeInt64,    "int64"},
        {kDtypeInt16,    "int16"},
        {kDtypeInt8,     "int8"},
        {kDtypeUInt8,    "uint8"},
        {kDtypeBool,     "bool"},
    };
    vector<string> out;
    for (const auto& item : kBits) {
        if (mask & item.bit) out.emplace_back(item.name);
    }
    return out;
}

PyObject* get_backend_op_callable(const string& slot_name) {
    BackendOpSlot slot;
    USER_CHECK(parse_backend_op_slot(slot_name, slot))
        << "Unknown backend op slot: " << slot_name;
    if (!ensure_callable_type_ready()) return nullptr;
    static std::array<PyObject*, kBackendOpSlotCount> cache{};
    size_t idx = static_cast<size_t>(slot);
    if (!cache[idx]) {
        auto* obj = PyObject_New(BackendOpCallableObject, &BackendOpCallableType);
        if (!obj) return nullptr;
        obj->slot = slot;
#if PY_VERSION_HEX >= 0x03090000
        obj->vectorcall = backend_op_vectorcall;
#endif
        cache[idx] = reinterpret_cast<PyObject*>(obj);
    }
    Py_INCREF(cache[idx]);
    return cache[idx];
}

vector<string> backend_dispatched_ops(const string& backend) {
    BackendId bid = backend_registry().get(backend).id;
    size_t bidx = static_cast<size_t>(bid);
    vector<string> result;
    if (bidx >= kBackendSlotBackendCount) return result;
    const auto& row = op_table()[bidx];
    for (size_t i = 0; i < kBackendOpSlotCount; ++i) {
        if (row[i].py_fn != nullptr)
            result.emplace_back(kSlotNames[i]);
    }
    return result;
}

vector<string> backend_op_dtypes(const string& backend, const string& slot_name) {
    BackendOpSlot slot;
    if (!parse_backend_op_slot(slot_name, slot)) return {};
    BackendId bid = backend_registry().get(backend).id;
    size_t bidx = static_cast<size_t>(bid);
    if (bidx >= kBackendSlotBackendCount) return {};
    const auto& entry = op_table()[bidx][static_cast<size_t>(slot)];
    if (!entry.py_fn) return {};
    return backend_dtype_mask_names(entry.dtype_mask);
}

string backend_op_impl_name(const string& backend, const string& slot_name) {
    BackendOpSlot slot;
    if (!parse_backend_op_slot(slot_name, slot)) return "";
    BackendId bid = backend_registry().get(backend).id;
    size_t bidx = static_cast<size_t>(bid);
    if (bidx >= kBackendSlotBackendCount) return "";
    const auto& entry = op_table()[bidx][static_cast<size_t>(slot)];
    return entry.py_fn ? string(entry.impl_name) : string();
}

int nvrtc_fusible_unary_ext_budget(int op_code, NanoString dtype, int flags_arg) {
    const bool is_f32 = (dtype == ns_float32);
    switch (static_cast<FastUnaryOp>(op_code)) {
        // Safe across fp32/fp16/bf16: bit-exact in fp16/bf16 (verified over
        // all 65,536 bit patterns) and <= 1 ULP on fp32 extremes/boundaries.
        // Hardswish is excluded: its multiplicative fallback overflows 1e38
        // and yields -inf -> NaN unlike fast_unary_ext's piecewise branch.
        case FastUnaryOp::Gelu:        return is_f32 ? 10 : 12;
        case FastUnaryOp::Hardsigmoid: return 14;
        case FastUnaryOp::Clamp:       return (flags_arg == 3) ? 6 : 3;
        case FastUnaryOp::Hardtanh:    return 6;
        // Safe in fp32 only: in fp16/bf16 their decompositions exceed
        // fuse_op_limit=16, materialize widened intermediates, or introduce
        // double-rounding / constant quantization drift vs fast_unary_ext.
        case FastUnaryOp::GeluTanh:    return is_f32 ? 18 : 0;
        case FastUnaryOp::LeakyRelu:   return is_f32 ? 7  : 0;
        case FastUnaryOp::Softplus:    return is_f32 ? 14 : 0;
        case FastUnaryOp::Mish:        return is_f32 ? 14 : 0;
        case FastUnaryOp::Logsigmoid:  return is_f32 ? 18 : 0;
        case FastUnaryOp::Softsign:    return is_f32 ? 5  : 0;
        case FastUnaryOp::Tanhshrink:  return is_f32 ? 2  : 0;
        case FastUnaryOp::Rsqrt:       return is_f32 ? 5  : 0;
        case FastUnaryOp::Log2:        return is_f32 ? 4  : 0;
        case FastUnaryOp::Deg2Rad:     return is_f32 ? 4  : 0;
        case FastUnaryOp::Rad2Deg:     return is_f32 ? 4  : 0;
        default:                       return 0;
    }
}

bool can_fuse_lazy_unary_input(Var* x, int decomposed_ops) {
    // Do not read non-atomic `mem_ptr` while an async worker batch is in flight
    // (`Var::alloc()` publishes `mem_ptr` without holding the graph lock).
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) return false;
    GraphEntryScope graph_entry{true};
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) return false;
    if (!x || decomposed_ops <= 0) return false;
    if (x->is_finished() || x->mem_ptr != nullptr) return false;
    if (x->flag(VarFlags::_stop_fuse)) return false;
    const bool grad_off = runtime_flag_no_grad()
        || x->is_stop_grad()
        || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) return false;
    if (x->num <= 1 || x->num >= std::numeric_limits<int32_t>::max()) return false;
    if (x->shape.size() > 8 || !x->is_contiguous()) return false;
    Op* prod = x->input();
    if (!prod) return false;
    const uint ptype = prod->type();
    if (ptype != OpType::element && ptype != OpType::broadcast) return false;

    // Respect fuser.cc's op-count limits (`fuse_op_limit` on half-precision
    // chains, `fuse_op_hard_limit` on all chains) so declining an opaque fast
    // op never forces fuser.cc to split into extra kernel launches.
    const int hard_lim = fuse_op_hard_limit > 0 ? fuse_op_hard_limit : 0;
    const int half_lim = fuse_op_limit > 0 ? fuse_op_limit : 0;
    if (hard_lim == 0 && half_lim == 0) return true;

    auto is_half_dtype = [](NanoString d) {
        return d == ns_float16 || d == ns_bfloat16;
    };
    bool has_half = is_half_dtype(x->dtype());
    auto active_limit = [&]() {
        int lim = hard_lim;
        if (has_half && half_lim > 0)
            lim = (lim > 0) ? std::min(lim, half_lim) : half_lim;
        return lim;
    };
    int limit = active_limit();
    if (limit > 0 && decomposed_ops + 1 > limit) return false;

    // Bounded walk over upstream unmaterialized element/broadcast ops using
    // stack-local buffers (zero heap allocation on the hot path).
    constexpr int kMaxStack = 64;
    constexpr int kMaxSeen = 128;
    Var* stack_buf[kMaxStack];
    Var* seen_buf[kMaxSeen];
    int sp = 0;
    int seen_n = 0;
    auto mark_seen = [&](Var* v) -> int {
        for (int i = 0; i < seen_n; ++i)
            if (seen_buf[i] == v) return 0; // already visited
        if (seen_n >= kMaxSeen) return -1;   // overflow
        seen_buf[seen_n++] = v;
        return 1;
    };
    mark_seen(x);
    stack_buf[sp++] = x;
    int upstream_ops = 0;
    while (sp > 0) {
        Var* cur = stack_buf[--sp];
        if (is_half_dtype(cur->dtype())) {
            has_half = true;
            limit = active_limit();
        }
        Op* op = cur->input();
        if (!op) continue;
        const uint ot = op->type();
        if (ot != OpType::element && ot != OpType::broadcast) continue;
        // Broadcast of a materialized leaf folds into strided indexing without
        // inflating fuser.cc's group_size; count element ops and the root
        // broadcast (if `x` itself is a broadcast_to).
        if (ot == OpType::element || cur == x) {
            upstream_ops++;
            if (limit > 0 && upstream_ops + decomposed_ops > limit)
                return false;
        }
        for (Var* inp : op->inputs()) {
            if (!inp || inp->is_finished() || inp->mem_ptr != nullptr) continue;
            if (inp->flag(VarFlags::_stop_fuse)) continue;
            if (is_half_dtype(inp->dtype())) {
                has_half = true;
                limit = active_limit();
                if (limit > 0 && upstream_ops + decomposed_ops > limit)
                    return false;
            }
            Op* iop = inp->input();
            if (!iop) continue;
            const uint iot = iop->type();
            if (iot != OpType::element && iot != OpType::broadcast) continue;
            int status = mark_seen(inp);
            if (status < 0) return limit == 0;
            if (status > 0) {
                if (sp >= kMaxStack) return limit == 0;
                stack_buf[sp++] = inp;
            }
        }
    }
    return limit == 0 || (upstream_ops + decomposed_ops <= limit);
}

namespace {
std::atomic<CudaPackedBmmLaunchFn> g_cuda_packed_bmm_launcher{nullptr};
std::atomic<CudaBmmDirectDispatchFn> g_cuda_bmm_direct_dispatch{nullptr};
std::atomic<FastCat2NegADimQueryFn> g_fast_cat2_neg_a_dim_query{nullptr};
std::atomic<const AclEagerMatmulHooks*> g_acl_eager_matmul_hooks{nullptr};
std::atomic<const AclEagerOptimHooks*> g_acl_eager_optim_hooks{nullptr};
std::atomic<const CudaEagerAdamwHooks*> g_cuda_eager_adamw_hooks{nullptr};
std::atomic<CudaEagerClipGradNormFn> g_cuda_eager_clip_grad_norm{nullptr};
} // namespace

void register_cuda_packed_bmm_launcher(CudaPackedBmmLaunchFn fn) {
    g_cuda_packed_bmm_launcher.store(fn, std::memory_order_release);
}
CudaPackedBmmLaunchFn lookup_cuda_packed_bmm_launcher() {
    return g_cuda_packed_bmm_launcher.load(std::memory_order_acquire);
}
void register_cuda_bmm_direct_dispatch(CudaBmmDirectDispatchFn fn) {
    g_cuda_bmm_direct_dispatch.store(fn, std::memory_order_release);
}
CudaBmmDirectDispatchFn lookup_cuda_bmm_direct_dispatch() {
    return g_cuda_bmm_direct_dispatch.load(std::memory_order_acquire);
}

void register_acl_eager_matmul_hooks(const AclEagerMatmulHooks* hooks) {
    g_acl_eager_matmul_hooks.store(hooks, std::memory_order_release);
}
const AclEagerMatmulHooks* lookup_acl_eager_matmul_hooks() {
    return g_acl_eager_matmul_hooks.load(std::memory_order_acquire);
}
void register_acl_eager_optim_hooks(const AclEagerOptimHooks* hooks) {
    g_acl_eager_optim_hooks.store(hooks, std::memory_order_release);
}
const AclEagerOptimHooks* lookup_acl_eager_optim_hooks() {
    return g_acl_eager_optim_hooks.load(std::memory_order_acquire);
}
void register_cuda_eager_adamw_hooks(const CudaEagerAdamwHooks* hooks) {
    g_cuda_eager_adamw_hooks.store(hooks, std::memory_order_release);
}
const CudaEagerAdamwHooks* lookup_cuda_eager_adamw_hooks() {
    return g_cuda_eager_adamw_hooks.load(std::memory_order_acquire);
}
void register_cuda_eager_clip_grad_norm(CudaEagerClipGradNormFn fn) {
    g_cuda_eager_clip_grad_norm.store(fn, std::memory_order_release);
}
CudaEagerClipGradNormFn lookup_cuda_eager_clip_grad_norm() {
    return g_cuda_eager_clip_grad_norm.load(std::memory_order_acquire);
}

void register_fast_cat2_neg_a_dim_query(FastCat2NegADimQueryFn fn) {
    g_fast_cat2_neg_a_dim_query.store(fn, std::memory_order_release);
}
bool is_fast_cat2_neg_a_dim(const Op* op, int dim) {
    auto fn = g_fast_cat2_neg_a_dim_query.load(std::memory_order_acquire);
    return fn && op && fn(op, dim);
}

bool py_can_fuse_lazy_unary_ext(PyObject* x, int op_code, int flags_arg) {
    if (!x || !PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)) return false;
    VarHolder* vh = GET_RAW_PTR(VarHolder, x);
    if (!vh || !vh->var) return false;
    const int budget = nvrtc_fusible_unary_ext_budget(op_code, vh->var->dtype(), flags_arg);
    return budget > 0 && can_fuse_lazy_unary_input(vh->var, budget);
}

} // namespace jittor
