// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/backend_dispatch.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "runtime/device.h"
#include "runtime/runtime.h"
#include <array>
#include <cstddef>
#include <cstring>
#include <unordered_map>

namespace jittor {

DECLARE_FLAG(int, amp_reg);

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
        PyTensorFrontendScope frontend_scope(
            nullptr, const_cast<PyObject**>(args), static_cast<int64>(nargs), true);
        PyObject* res = entry.py_fn(args, nargs);
        if (res) return res;
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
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

} // namespace jittor
