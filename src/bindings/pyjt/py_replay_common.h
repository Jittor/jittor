#pragma once

#include <Python.h>
#include <unordered_map>
#include "bindings/pyjt/py_converter.h"
#include "core/common.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "runtime/backend.h"

namespace jittor {
namespace py_replay_detail {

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

inline bool parse_version3(PyObject* seq_obj, uint64& v0, uint64& v1, uint64& v2) {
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

inline bool build_arg_slot(PyObject* val, int& next_input_idx,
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

inline bool match_arg_slot(PyObject* val, const FastArgSlot& slot, bool guard_external_backward,
                    vector<VarHolder*>* given, vector<PyObject*>* given_objs = nullptr) {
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
            if (given_objs) {
                Py_XDECREF((*given_objs)[slot.input_idx]);
                Py_INCREF(val);
                (*given_objs)[slot.input_idx] = val;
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
                if (!match_arg_slot(item, slot.children[i], guard_external_backward, given, given_objs))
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
                                    guard_external_backward, given, given_objs))
                    return false;
                ++idx;
            }
            return idx == slot.dict_entries.size();
        }
    }
    return false;
}

} // namespace py_replay_detail
} // namespace jittor
