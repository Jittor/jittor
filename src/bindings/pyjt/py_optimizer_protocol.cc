// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#if PY_VERSION_HEX < 0x030A0000
#include <frameobject.h>
#endif

namespace jittor {
using namespace compat_fast_detail;

bool try_optimizer_copies(PyObject* targets, PyObject* values) {
    if (!runtime_flag_no_grad() || graph_capture_active()
            || accelerator_backend_id() != BackendId::Cuda
            || !PyList_CheckExact(targets) || !PyList_CheckExact(values))
        return false;
    auto count = PyList_GET_SIZE(targets);
    if (!count || count != PyList_GET_SIZE(values)) return false;
    // A backend copy can release the GIL. Caller-owned lists may then change;
    // immutable snapshots keep every holder alive throughout the whole batch.
    PyObjHolder target_owners(PyList_AsTuple(targets));
    PyObjHolder value_owners(PyList_AsTuple(values));
    vector<VarHolder*> dst, src;
    dst.reserve(count);
    src.reserve(count);
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* a = PyTuple_GET_ITEM(target_owners.obj, i);
        auto* b = PyTuple_GET_ITEM(value_owners.obj, i);
        if (!PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)) return false;
        auto* d = GET_RAW_PTR(VarHolder, a);
        auto* s = GET_RAW_PTR(VarHolder, b);
        auto* dv = d->var;
        auto* sv = s->var;
        if (d->view || s->view || !dv->is_finished() || !sv->is_finished()
                || dv->flag(VarFlags::_kept) || sv->flag(VarFlags::_kept)
                || !dv->mem_ptr || !sv->mem_ptr || !dv->allocator || !sv->allocator
                || !dv->allocator->is_cuda() || !sv->allocator->is_cuda()
                || dv->device_id != sv->device_id || dv->dtype() != sv->dtype()
                || dv->shape != sv->shape || !dv->is_contiguous() || !sv->is_contiguous())
            return false;
        dst.push_back(d);
        src.push_back(s);
    }
    // Retain logical-alias refresh, saved-reader/version checks, source
    // synchronization and stream ordering in the existing copy primitives.
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!dst[i]->copy_view_into(src[i])) dst[i]->copy_into(src[i], true);
    }
    return true;
}

namespace {
bool canonical_optimizer_holder(PyObject* value, PyObject* types) {
    if (!PyTuple_CheckExact(types)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i)
        if ((PyObject*)Py_TYPE(value) == PyTuple_GET_ITEM(types, i))
            return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
    return false;
}

PyObject* no_optimizer_metadata_batch() { Py_RETURN_NONE; }

void append_optimizer_index(PyObject* result, Py_ssize_t index) {
    PyObjHolder item(PyLong_FromSsize_t(index));
    if (!item.obj || PyList_Append(result, item.obj) < 0)
        throw std::runtime_error("could not publish optimizer metadata indices");
}
}

static bool is_plain_or_tracked_param_list(PyObject* obj);

PyObject* try_optimizer_shape_changes(PyObject* params, PyObject* moments,
    PyObject* variances, PyObject* canonical_types) {
    if ((!is_plain_or_tracked_param_list(params) && !PyTuple_CheckExact(params))
            || !PyList_CheckExact(moments)
            || !PyList_CheckExact(variances)) return no_optimizer_metadata_batch();
    auto parameter = [&](Py_ssize_t i) {
        return PyTuple_CheckExact(params) ? PyTuple_GET_ITEM(params, i)
                                         : PyList_GET_ITEM(params, i);
    };
    auto count = std::min(PyTuple_CheckExact(params) ? PyTuple_GET_SIZE(params)
                                                   : PyList_GET_SIZE(params),
        std::min(PyList_GET_SIZE(moments), PyList_GET_SIZE(variances)));
    // Validate before reading anything. A Python-owned shape must be observed
    // only by the original loop, including when it is in a later slot.
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!canonical_optimizer_holder(parameter(i), canonical_types)
                || !canonical_optimizer_holder(PyList_GET_ITEM(moments, i), canonical_types)
                || !canonical_optimizer_holder(PyList_GET_ITEM(variances, i), canonical_types))
            return no_optimizer_metadata_batch();
    }
    PyObjHolder result(PyList_New(0));
    for (Py_ssize_t i = 0; i < count; ++i) {
        const auto& shape = GET_RAW_PTR(VarHolder, parameter(i))->var->shape;
        if (shape != GET_RAW_PTR(VarHolder, PyList_GET_ITEM(moments, i))->var->shape
                || shape != GET_RAW_PTR(VarHolder, PyList_GET_ITEM(variances, i))->var->shape)
            append_optimizer_index(result.obj, i);
    }
    return result.release();
}


namespace {
bool optimizer_string_keys(PyObject* dict) {
    if (!PyDict_CheckExact(dict)) return false;
#if PY_VERSION_HEX >= 0x03060000 && PY_VERSION_HEX < 0x030C0000
    // PEP 509 guarantees ma_version_tag is globally unique across all dict
    // instances and bumped on every mutation; under the GIL a tiny ring cache
    // turns repeated scans of builtins/globals/type dicts into O(1) hits.
    const uint64_t ver = reinterpret_cast<PyDictObject*>(dict)->ma_version_tag;
    static constexpr int kCacheSize = 32;
    struct DictVerEntry { PyObject* dict; uint64_t ver; };
    static DictVerEntry cache[kCacheSize] = {};
    static int next_slot = 0;
    if (ver != 0) {
        for (int i = 0; i < kCacheSize; ++i) {
            if (cache[i].ver == ver && cache[i].dict == dict) return true;
        }
    }
#endif
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(dict, &position, &key, &value))
        if (!PyUnicode_CheckExact(key)) return false;
#if PY_VERSION_HEX >= 0x03060000 && PY_VERSION_HEX < 0x030C0000
    if (ver != 0) {
        for (int i = 0; i < kCacheSize; ++i) {
            if (cache[i].dict == dict) {
                cache[i].ver = ver;
                return true;
            }
        }
        cache[next_slot] = {dict, ver};
        next_slot = (next_slot + 1) & (kCacheSize - 1);
    }
#endif
    return true;
}

PyObject* intern_cstr_key(const char* name) {
    static constexpr int kMaxKeys = 64;
    struct KeyEntry { const char* ptr; PyObject* obj; };
    static KeyEntry entries[kMaxKeys] = {};
    static int count = 0;
    for (int i = 0; i < count; ++i) {
        if (entries[i].ptr == name) return entries[i].obj;
    }
    for (int i = 0; i < count; ++i) {
        if (strcmp(entries[i].ptr, name) == 0) return entries[i].obj;
    }
    PyObject* obj = PyUnicode_InternFromString(name);
    if (!obj) return nullptr;
    if (count < kMaxKeys) {
        entries[count++] = {name, obj};
        return obj;
    }
    Py_DECREF(obj);
    return nullptr;
}

PyObject* optimizer_type_field(PyObject* type, const char* name) {
    PyObject* key = intern_cstr_key(name);
    return key ? _PyType_Lookup((PyTypeObject*)type, key) : nullptr;
}

bool optimizer_function_code(PyObject* function, PyObject* code) {
    return code == Py_None || (PyFunction_Check(function)
        && PyFunction_GET_CODE(function) == code);
}

bool optimizer_function_bindings(PyObject* function, PyObject* expected) {
    if (!function || !PyFunction_Check(function) || !PyTuple_CheckExact(expected)) return false;
    auto* globals = PyFunction_GET_GLOBALS(function);
    if (!optimizer_string_keys(globals)) return false;
    PyObjHolder builtins;
#if PY_VERSION_HEX >= 0x030A0000
    static PyObject* k_builtins = PyUnicode_InternFromString("__builtins__");
    builtins.obj = k_builtins ? PyObject_GetAttr(function, k_builtins) : nullptr;
    if (!builtins.obj) return false;
#else
    // CPython < 3.10 frame construction (PyFrame_New) inherits the active
    // frame's f_builtins when caller and callee share globals; otherwise it
    // resolves builtins from globals["__builtins__"].
    PyFrameObject* frame = PyEval_GetFrame();
    if (!frame) return false;
    if (frame->f_globals == globals) {
        if (!frame->f_builtins || !PyDict_CheckExact(frame->f_builtins)) return false;
        Py_INCREF(frame->f_builtins);
        builtins.obj = frame->f_builtins;
    } else {
        static PyObject* k_builtins = PyUnicode_InternFromString("__builtins__");
        PyObject* raw_b = k_builtins ? PyDict_GetItemWithError(globals, k_builtins) : nullptr;
        if (!raw_b) return false;
        if (PyDict_CheckExact(raw_b)) {
            Py_INCREF(raw_b);
            builtins.obj = raw_b;
        } else if (PyModule_CheckExact(raw_b)) {
            PyObject* md = PyModule_GetDict(raw_b);
            if (!md || !PyDict_CheckExact(md)) return false;
            Py_INCREF(md);
            builtins.obj = md;
        } else {
            return false;
        }
    }
#endif
    if (!optimizer_string_keys(builtins.obj)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected); ++i) {
        auto* pair = PyTuple_GET_ITEM(expected, i);
        if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) return false;
        auto* key = PyTuple_GET_ITEM(pair, 0);
        if (!PyUnicode_CheckExact(key)) return false;
        auto* value = PyDict_GetItemWithError(globals, key);
        if (!value) value = PyDict_GetItemWithError(builtins.obj, key);
        if (value != PyTuple_GET_ITEM(pair, 1)) return false;
    }
    return true;
}

bool optimizer_adam_protocol(PyObject* protocol, PyObject* types) {
    if (!PyTuple_CheckExact(protocol) || PyTuple_GET_SIZE(protocol) != 11
            || !PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 3)
        return false;
    auto* step_type = PyTuple_GET_ITEM(protocol, 0);
    auto* steps_type = PyTuple_GET_ITEM(protocol, 1);
    if (!PyType_Check(step_type) || !PyType_Check(steps_type)) return false;
    auto* contracts = PyTuple_GET_ITEM(protocol, 2);
    if (!PyTuple_CheckExact(contracts)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(contracts); ++i) {
        auto* contract = PyTuple_GET_ITEM(contracts, i);
        if (!PyTuple_CheckExact(contract) || PyTuple_GET_SIZE(contract) != 4)
            return false;
        auto* owner = PyTuple_GET_ITEM(contract, 0);
        auto* name = PyTuple_GET_ITEM(contract, 1);
        auto* method = PyTuple_GET_ITEM(contract, 2);
        if (!PyType_Check(owner) || !PyUnicode_CheckExact(name)
                || _PyType_Lookup((PyTypeObject*)owner, name) != method
                || !optimizer_function_code(method, PyTuple_GET_ITEM(contract, 3)))
            return false;
    }
    // Only private, detached epoch counters can bypass the Python property.
    // Guard the property and its accessor code, not just the containing class.
    auto* property_contract = PyTuple_GET_ITEM(protocol, 10);
    if (!PyTuple_CheckExact(property_contract) || PyTuple_GET_SIZE(property_contract) != 5)
        return false;
    auto* property = PyTuple_GET_ITEM(property_contract, 0);
    if (optimizer_type_field(step_type, "value") != property
            || Py_TYPE(property) != &PyProperty_Type
            || optimizer_type_field(step_type, "counter")
            || optimizer_type_field(step_type, "_value")
            || optimizer_type_field(step_type, "_capture_epoch")) return false;
    PyObjHolder getter, setter;
    static PyObject* k_fget = PyUnicode_InternFromString("fget");
    static PyObject* k_fset = PyUnicode_InternFromString("fset");
    getter.obj = k_fget ? PyObject_GetAttr(property, k_fget) : nullptr;
    setter.obj = k_fset ? PyObject_GetAttr(property, k_fset) : nullptr;
    if (getter.obj != PyTuple_GET_ITEM(property_contract, 1)
            || setter.obj != PyTuple_GET_ITEM(property_contract, 3)
            || !optimizer_function_code(getter.obj, PyTuple_GET_ITEM(property_contract, 2))
            || !optimizer_function_code(setter.obj, PyTuple_GET_ITEM(property_contract, 4)))
        return false;
    auto* globals = PyTuple_GET_ITEM(protocol, 7);
    if (!optimizer_string_keys(globals)
            || PyDict_GetItemString(globals, "_AdamStep") != step_type
            || PyDict_GetItemString(globals, "_AdamSteps") != steps_type
            || PyDict_GetItemString(globals, "jt") != PyTuple_GET_ITEM(protocol, 8))
        return false;
    auto* runtime = PyTuple_GET_ITEM(protocol, 8);
    if (!PyModule_Check(runtime)
            || Py_TYPE(runtime)->tp_getattro != PyModule_Type.tp_getattro
            || PyModule_GetDict(runtime) == nullptr
            || PyDict_GetItemString(PyModule_GetDict(runtime), "Var") != PyTuple_GET_ITEM(types, 0)
            || Py_TYPE(PyTuple_GET_ITEM(types, 0)) != &PyType_Type)
        return false;
    auto* builtins = PyTuple_GET_ITEM(protocol, 9);
    auto* int_method = optimizer_type_field(step_type, "__int__");
    auto* set_method = optimizer_type_field(steps_type, "__setitem__");
    if (!optimizer_function_bindings(int_method, builtins)
            || !optimizer_function_bindings(set_method, builtins)
            || !optimizer_function_bindings(getter.obj, builtins)
            || !optimizer_function_bindings(setter.obj, builtins)
            || !optimizer_function_bindings(
                optimizer_type_field(step_type, "_detach_capture_epoch"), builtins)) return false;
    auto* grad_getter = PyTuple_GET_ITEM(protocol, 6);
    if (!PyTuple_CheckExact(grad_getter) || PyTuple_GET_SIZE(grad_getter) != 2
            || !optimizer_function_code(PyTuple_GET_ITEM(grad_getter, 0),
                                        PyTuple_GET_ITEM(grad_getter, 1))) return false;
    auto* function = PyTuple_GET_ITEM(grad_getter, 0);
    if (!optimizer_function_bindings(function, builtins)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* type = PyTuple_GET_ITEM(types, i);
        auto* meta = Py_TYPE(type);
        if (!PyType_Check(type) || !is_standard_meta_getattro(meta)
                || optimizer_type_field(reinterpret_cast<PyObject*>(meta), "shape")
                || optimizer_type_field(reinterpret_cast<PyObject*>(meta), "requires_grad")
                || optimizer_type_field(reinterpret_cast<PyObject*>(meta), "_frontend_native_requires_grad")
                || (optimizer_type_field(type, "shape") != PyTuple_GET_ITEM(protocol, 3)
                    && !is_canonical_tensor_shape_descr(optimizer_type_field(type, "shape")))
                || optimizer_type_field(type, "__getattribute__") != PyTuple_GET_ITEM(protocol, 5))
            return false;
        auto* descriptor = optimizer_type_field(type, "requires_grad");
        if (descriptor == PyTuple_GET_ITEM(protocol, 4)) continue;
        if (!descriptor || Py_TYPE(descriptor) != &PyProperty_Type
                || optimizer_type_field(type, "_frontend_native_requires_grad")
                    != PyTuple_GET_ITEM(protocol, 4)) return false;
        PyObjHolder fget;
        fget.obj = PyObject_GetAttrString(descriptor, "fget");
        if (fget.obj != function) return false;
    }
    return !PyErr_Occurred();
}

PyObject* optimizer_adam_counter(PyObject* value, PyObject* step_type,
                                 bool allow_integer) {
    if (allow_integer && PyLong_CheckExact(value)) return value;
    if ((PyObject*)Py_TYPE(value) != step_type) return nullptr;
    auto** pointer = _PyObject_GetDictPtr(value);
    if (!pointer || !*pointer || !optimizer_string_keys(*pointer)
            || PyDict_GetItemString(*pointer, "set")
            || PyDict_GetItemString(*pointer, "_detach_capture_epoch")
            || PyDict_GetItemString(*pointer, "_capture_epoch") != Py_None) return nullptr;
    auto* counter = PyDict_GetItemString(*pointer, "counter");
    auto* number = PyDict_GetItemString(*pointer, "_value");
    return counter == Py_None && number && PyLong_CheckExact(number) ? number : nullptr;
}
}

static bool is_plain_or_tracked_param_list(PyObject* obj);

PyObject* try_optimizer_adam_entries(PyObject* group, PyObject* gradients,
    PyObject* steps, PyObject* types, PyObject* protocol, bool advance) {
    if (!runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || graph_capture_active() || !optimizer_string_keys(group)
            || !PyList_CheckExact(gradients) || !PyList_Check(steps))
        return no_optimizer_metadata_batch();
    auto* params = PyDict_GetItemString(group, "params");
    auto* moments = PyDict_GetItemString(group, "m");
    auto* variances = PyDict_GetItemString(group, "values");
    if (!params || !moments || !variances
            || (!is_plain_or_tracked_param_list(params) && !PyTuple_CheckExact(params))
            || !PyList_CheckExact(moments) || !PyList_CheckExact(variances))
        return no_optimizer_metadata_batch();
    auto count = PyTuple_CheckExact(params) ? PyTuple_GET_SIZE(params) : PyList_GET_SIZE(params);
    PyObjHolder result;
    result.obj = PyList_New(count);
    if (!result.obj) return nullptr;
    // Allocate tracked Python containers before validating the live metadata.
    // No GC-triggering allocation then interrupts native holder/counter reads.
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* item = advance ? PyLong_FromSsize_t(i) : PyTuple_New(5);
        if (!item) return nullptr;
        PyList_SET_ITEM(result.obj, i, item);
    }
    if (!optimizer_adam_protocol(protocol, types))
        return PyErr_Occurred() ? nullptr : no_optimizer_metadata_batch();
    if ((PyObject*)Py_TYPE(steps) != PyTuple_GET_ITEM(protocol, 1))
        return no_optimizer_metadata_batch();
    // Allocation above may have run a finalizer. Re-read every group container
    // and validate the entire call before observing a holder or changing steps.
    if (!optimizer_string_keys(group)) return no_optimizer_metadata_batch();
    params = PyDict_GetItemString(group, "params");
    moments = PyDict_GetItemString(group, "m");
    variances = PyDict_GetItemString(group, "values");
    if (!params || !moments || !variances
            || (!is_plain_or_tracked_param_list(params) && !PyTuple_CheckExact(params))
            || !PyList_CheckExact(moments) || !PyList_CheckExact(variances)
            || (PyTuple_CheckExact(params) ? PyTuple_GET_SIZE(params) : PyList_GET_SIZE(params)) != count
            || PyList_GET_SIZE(gradients) != count || PyList_GET_SIZE(moments) != count
            || PyList_GET_SIZE(variances) != count || PyList_GET_SIZE(steps) < count)
        return no_optimizer_metadata_batch();
    auto parameter = [&](Py_ssize_t i) {
        return PyTuple_CheckExact(params) ? PyTuple_GET_ITEM(params, i) : PyList_GET_ITEM(params, i);
    };
    auto* step_type = PyTuple_GET_ITEM(protocol, 0);
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* gradient = PyList_GET_ITEM(gradients, i);
        if (!canonical_optimizer_holder(parameter(i), types)
                || (gradient != Py_None && !canonical_optimizer_holder(gradient, types))
                || !optimizer_adam_counter(PyList_GET_ITEM(steps, i), step_type, !advance))
            return no_optimizer_metadata_batch();
    }
    Py_ssize_t used = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* p = parameter(i);
        auto* gradient = PyList_GET_ITEM(gradients, i);
        auto* holder = GET_RAW_PTR(VarHolder, p);
        if (!holder->get_requires_grad() || gradient == Py_None
                || holder->var->shape != GET_RAW_PTR(VarHolder, gradient)->var->shape)
            continue;
        auto* counter = PyList_GET_ITEM(steps, i);
        auto* number = optimizer_adam_counter(counter, step_type, !advance);
        if (advance) {
            PyObjHolder one, next;
            one.obj = PyLong_FromLong(1);
            if (!one.obj) return nullptr;
            next.obj = PyNumber_Add(number, one.obj);
            if (!next.obj || PyDict_SetItemString(*_PyObject_GetDictPtr(counter), "_value", next.obj) < 0)
                return nullptr;
            auto* index = PyList_GET_ITEM(result.obj, i);
            Py_INCREF(index);
            auto* previous = PyList_GET_ITEM(result.obj, used);
            PyList_SET_ITEM(result.obj, used, index);
            Py_DECREF(previous);
        } else {
            auto* row = PyList_GET_ITEM(result.obj, used);
            PyObject* values[] = {p, PyList_GET_ITEM(moments, i),
                PyList_GET_ITEM(variances, i), gradient, number};
            for (int j = 0; j < 5; ++j) {
                Py_INCREF(values[j]);
                PyTuple_SET_ITEM(row, j, values[j]);
            }
        }
        ++used;
    }
    if (PyList_SetSlice(result.obj, used, count, nullptr) < 0) return nullptr;
    return result.release();
}


namespace {
bool gradient_property_function(PyObject* function, PyObject* code,
    PyObject* closure, PyObject* protocol) {
    if (!PyFunction_Check(function) || PyFunction_GET_CODE(function) != code
            || !PyTuple_CheckExact(closure)) return false;
    auto* cells = PyFunction_GET_CLOSURE(function);
    if (!cells || PyTuple_GET_SIZE(cells) != PyTuple_GET_SIZE(closure)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(cells); ++i) {
        auto* actual = PyCell_GET(PyTuple_GET_ITEM(cells, i));
        auto* expected = PyTuple_GET_ITEM(closure, i);
        if (actual == expected) continue;
        if (!actual || !PyUnicode_CheckExact(actual) || !PyUnicode_CheckExact(expected)
                || PyUnicode_Compare(actual, expected) != 0) return false;
    }
    auto* globals = PyFunction_GET_GLOBALS(function);
    return optimizer_string_keys(globals)
        && PyDict_GetItemString(globals, "get_tensor_object_state") == PyTuple_GET_ITEM(protocol, 6)
        && optimizer_function_bindings(function, PyTuple_GET_ITEM(protocol, 8));
}

bool gradient_publication_protocol(PyObject* types, PyObject* protocol) {
    if (!PyTuple_CheckExact(protocol) || PyTuple_GET_SIZE(protocol) != 11) return false;
    auto* state_type = PyTuple_GET_ITEM(protocol, 0);
    auto* getter = PyTuple_GET_ITEM(protocol, 6);
    if (!PyType_Check(state_type)
            || ((PyTypeObject*)state_type)->tp_getattro != PyObject_GenericGetAttr
            || ((PyTypeObject*)state_type)->tp_setattro != PyObject_GenericSetAttr
            || optimizer_type_field(state_type, "grad") != PyTuple_GET_ITEM(protocol, 1)
            || Py_TYPE(PyTuple_GET_ITEM(protocol, 1)) != &PyMemberDescr_Type
            || !optimizer_function_code(getter, PyTuple_GET_ITEM(protocol, 7))
            || !optimizer_function_bindings(getter, PyTuple_GET_ITEM(protocol, 8))) return false;
    auto* globals = PyFunction_GET_GLOBALS(getter);
    auto* key = PyDict_GetItemString(globals, "_STATE_KEY");
    if (PyDict_GetItemString(globals, "TensorObjectState") != state_type
            || !key || !PyUnicode_CheckExact(key)
            || PyUnicode_CompareWithASCIIString(key, "_torch_object_state") != 0) return false;
    // Read the same property and underlying holder dict as vars()/object's
    // setter. A subclass, replaced descriptor, closure or helper stays Python.
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* type = PyTuple_GET_ITEM(types, i);
        if (optimizer_type_field(type, "__dict__") != PyTuple_GET_ITEM(protocol, 9)
                || optimizer_type_field(type, "stop_grad") != PyTuple_GET_ITEM(protocol, 10))
            return false;
        // Legacy native Vars have no frontend state property; they cannot
        // participate in this batch, but remain a canonical gradient type.
        auto* descriptor = optimizer_type_field(type, "_torch_grad");
        if (!descriptor) continue;
        if (Py_TYPE(descriptor) != &PyProperty_Type) return false;
        static PyObject* k_fget2 = PyUnicode_InternFromString("fget");
        static PyObject* k_fset2 = PyUnicode_InternFromString("fset");
        PyObjHolder get(k_fget2 ? PyObject_GetAttr(descriptor, k_fget2) : nullptr);
        PyObjHolder set(k_fset2 ? PyObject_GetAttr(descriptor, k_fset2) : nullptr);
        if (!get.obj || !set.obj
                || !gradient_property_function(get.obj, PyTuple_GET_ITEM(protocol, 2),
                    PyTuple_GET_ITEM(protocol, 3), protocol)
                || !gradient_property_function(set.obj, PyTuple_GET_ITEM(protocol, 4),
                    PyTuple_GET_ITEM(protocol, 5), protocol)) return false;
    }
    return !PyErr_Occurred();
}
}

namespace {
bool optimizer_batch_policy(PyObject* protocol, PyObject* writer) {
    if (!PyTuple_CheckExact(protocol) || PyTuple_GET_SIZE(protocol) != 3
            || !PyFunction_Check(PyTuple_GET_ITEM(protocol, 0))) return false;
    auto* function = PyTuple_GET_ITEM(protocol, 0);
    return optimizer_function_code(function, PyTuple_GET_ITEM(protocol, 1))
        && optimizer_function_bindings(function, PyTuple_GET_ITEM(protocol, 2))
        && PyDict_GetItemString(PyFunction_GET_GLOBALS(function), "_optimizer_update") == writer;
}

bool optimizer_plain_type_dicts(PyTypeObject* type,
                               std::unordered_set<PyTypeObject*>& checked) {
    if (!type->tp_mro || !PyTuple_CheckExact(type->tp_mro)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(type->tp_mro); ++i) {
        auto* base = PyTuple_GET_ITEM(type->tp_mro, i);
        if (!PyType_Check(base)) return false;
        auto* cls = (PyTypeObject*)base;
        if (!checked.insert(cls).second) continue;
#if PY_VERSION_HEX >= 0x030C0000
        // Static builtins such as object keep their dict in interpreter state.
        auto* dict = PyType_GetDict(cls);
#else
        auto* dict = cls->tp_dict;
#endif
        if (!dict || !optimizer_string_keys(dict)) return false;
    }
    return true;
}

// Ordinary function lookup cannot run Python. A metaclass or descriptor can;
// leave those to the original getter rather than calling them speculatively.
int optimizer_plain_writer(PyTypeObject* type, PyObject* writer, PyObject* key,
                           std::unordered_set<PyTypeObject*>& checked) {
    auto* meta = Py_TYPE(type);
    if (!is_standard_meta_getattro(meta)
            || !optimizer_plain_type_dicts(type, checked)
            || !optimizer_plain_type_dicts(meta, checked)
            || _PyType_Lookup(meta, key)) return -1;
    auto* found = _PyType_Lookup(type, key);
    if (found == writer) return 1;
    return !found || PyFunction_Check(found) ? 0 : -1;
}
}

PyObject* try_pack_optimizer_updates(PyObject* active, PyObject* updates,
    PyObject* types, PyObject* writer, PyObject* protocol) {
    auto sequence = [](PyObject* value) {
        return PyList_CheckExact(value) || PyTuple_CheckExact(value);
    };
    if (!sequence(active) || !sequence(updates) || !PyTuple_CheckExact(types)
            || !PyFunction_Check(writer)) Py_RETURN_NONE;
    auto size = [](PyObject* value) {
        return PyTuple_CheckExact(value) ? PyTuple_GET_SIZE(value) : PyList_GET_SIZE(value);
    };
    auto item = [](PyObject* value, Py_ssize_t i) {
        return PyTuple_CheckExact(value) ? PyTuple_GET_ITEM(value, i) : PyList_GET_ITEM(value, i);
    };
    auto count = size(active);
    if (count != size(updates) || count > PY_SSIZE_T_MAX / 3) Py_RETURN_NONE;
    PyObjHolder targets(PyList_New(count * 3)), values(PyList_New(count * 3));
    if (!targets.obj || !values.obj) return nullptr;
    PyObjHolder result(PyTuple_Pack(2, targets.obj, values.obj));
    if (!result.obj) return nullptr;
    PyObjHolder key(PyUnicode_FromString("_optimizer_update"));
    if (!key.obj) return nullptr;
    // Tracked allocations can run a finalizer. Read the original live lists
    // again afterwards; do not use an earlier parameter/update snapshot.
    if (size(active) != count || size(updates) != count
            || !optimizer_batch_policy(protocol, writer)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* type = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(type)
                || Py_TYPE(type)->tp_richcompare != PyType_Type.tp_richcompare)
            Py_RETURN_NONE;
    }
    std::unordered_set<PyTypeObject*> checked, writers;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* row = item(active, i);
        auto* triple = item(updates, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 5
                || !PyTuple_CheckExact(triple) || PyTuple_GET_SIZE(triple) != 3)
            Py_RETURN_NONE;
        for (int j = 0; j < 3; ++j) {
            auto* target = PyTuple_GET_ITEM(row, j);
            auto* value = PyTuple_GET_ITEM(triple, j);
            if (!canonical_optimizer_holder(target, types)
                    || !canonical_optimizer_holder(value, types)) Py_RETURN_NONE;
            auto* type = Py_TYPE(target);
            if (writers.insert(type).second
                    && optimizer_plain_writer(type, writer, key.obj, checked) != 1) {
                if (PyErr_Occurred()) return nullptr;
                Py_RETURN_NONE;
            }
            Py_INCREF(target);
            PyList_SET_ITEM(targets.obj, i * 3 + j, target);
            Py_INCREF(value);
            PyList_SET_ITEM(values.obj, i * 3 + j, value);
        }
    }
    return result.release();
}

PyObject* try_optimizer_writers(PyObject* targets, PyObject* writer, PyObject* protocol) {
    if ((!PyList_CheckExact(targets) && !PyTuple_CheckExact(targets))
            || !PyFunction_Check(writer)) Py_RETURN_NONE;
    PyObjHolder key(PyUnicode_FromString("_optimizer_update"));
    if (!key.obj) return nullptr;
    if (!optimizer_batch_policy(protocol, writer)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    std::unordered_set<PyTypeObject*> checked, writers;
    auto count = PyTuple_CheckExact(targets) ? PyTuple_GET_SIZE(targets) : PyList_GET_SIZE(targets);
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* target = PyTuple_CheckExact(targets)
            ? PyTuple_GET_ITEM(targets, i) : PyList_GET_ITEM(targets, i);
        auto* type = Py_TYPE(target);
        if (!writers.insert(type).second) continue;
        auto matches = optimizer_plain_writer(type, writer, key.obj, checked);
        if (PyErr_Occurred()) return nullptr;
        if (matches < 0) Py_RETURN_NONE;
        if (!matches) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static bool is_plain_or_tracked_param_list(PyObject* obj) {
    if (PyList_CheckExact(obj)) return true;
    if (!PyList_Check(obj)) return false;
    PyTypeObject* tp = Py_TYPE(obj);
    static PyObject* list_getitem = optimizer_type_field((PyObject*)&PyList_Type, "__getitem__");
    static PyObject* list_len = optimizer_type_field((PyObject*)&PyList_Type, "__len__");
    static PyObject* list_iter = optimizer_type_field((PyObject*)&PyList_Type, "__iter__");
    return optimizer_type_field((PyObject*)tp, "__getitem__") == list_getitem
        && optimizer_type_field((PyObject*)tp, "__len__") == list_len
        && optimizer_type_field((PyObject*)tp, "__iter__") == list_iter;
}

bool try_publish_fresh_gradients(PyObject* groups, PyObject* gradients,
    PyObject* filled, PyObject* types, PyObject* metadata_protocol,
    PyObject* state_protocol) {
    if (graph_capture_active() || !PyList_CheckExact(groups)
            || !PyDict_CheckExact(gradients) || Py_TYPE(filled) != &PySet_Type
            || PySet_Size(filled) != 0) return false;
    static PyObject* k_grad = PyUnicode_InternFromString("grad");
    static PyObject* k_params = PyUnicode_InternFromString("params");
    static PyObject* k_grads = PyUnicode_InternFromString("grads");
    static PyObject* k_state = PyUnicode_InternFromString("_torch_object_state");
    // Allocate the only tracked container before checking live metadata.
    // The remaining validation and slot writes invoke no Python callbacks or
    // GC-triggering allocations, and never release the GIL.
    PyObjHolder keys(PyList_New(0));
    if (!keys.obj) throw std::runtime_error("could not allocate gradient identities");
    auto protocols_match = [&] {
        return optimizer_adam_protocol(metadata_protocol, types)
            && gradient_publication_protocol(types, state_protocol);
    };
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(gradients, &position, &key, &value))
        if (!PyLong_CheckExact(key)) return false;
    struct Row { PyObject *parameter, *gradient, *state, *slots, *key; Py_ssize_t index; };
    vector<Row> rows;
    std::unordered_set<PyObject*> seen;
    for (Py_ssize_t j = 0; j < PyList_GET_SIZE(groups); ++j) {
        auto* group = PyList_GET_ITEM(groups, j);
        if (!optimizer_string_keys(group)) return false;
        auto* params = PyDict_GetItem(group, k_params);
        auto* slots = PyDict_GetItem(group, k_grads);
        if (!params || !is_plain_or_tracked_param_list(params)
                || !slots || !PyList_CheckExact(slots)
                || PyList_GET_SIZE(params) != PyList_GET_SIZE(slots)) return false;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(params); ++i) {
            if (PyList_GET_ITEM(slots, i) != Py_None) return false;
            auto* p = PyList_GET_ITEM(params, i);
            PyObjHolder identity(PyLong_FromVoidPtr(p));
            if (!identity.obj || PyList_Append(keys.obj, identity.obj) < 0)
                throw std::runtime_error("could not allocate gradient identity");
            auto* g = PyDict_GetItemWithError(gradients, identity.obj);
            if (!g) return false;
            // Backward visits every live optimizer. Defer the accessor checks
            // until the first matching gradient, before inspecting either holder.
            if (rows.empty() && !protocols_match()) return false;
            if (!canonical_optimizer_holder(p, types) || !seen.insert(p).second
                    || !optimizer_type_field((PyObject*)Py_TYPE(p), "_torch_grad")
                    || !canonical_optimizer_holder(g, types)) return false;
            auto* holder = GET_RAW_PTR(VarHolder, p);
            if (holder->view || !holder->get_requires_grad()) return false;
            auto* gradient = GET_RAW_PTR(VarHolder, g);
            if (gradient->view || !gradient->var->is_stop_grad()
                    || holder->var->shape != gradient->var->shape
                    || holder->var->dtype() != gradient->var->dtype()) return false;
            auto** attrs = _PyObject_GetDictPtr(p);
            if (!attrs || !*attrs || !optimizer_string_keys(*attrs)) return false;
            auto* state = PyDict_GetItem(*attrs, k_state);
            if (!state || (PyObject*)Py_TYPE(state) != PyTuple_GET_ITEM(state_protocol, 0)) return false;
            PyObjHolder previous(PyObject_GetAttr(state, k_grad));
            if (!previous.obj) {
                if (!PyErr_ExceptionMatches(PyExc_AttributeError))
                    throw std::runtime_error("could not inspect gradient slot");
                PyErr_Clear();
                return false;
            }
            if (PyList_GET_ITEM(slots, i) != Py_None || previous.obj != Py_None)
                return false;
            rows.push_back({p, g, state, slots, identity.obj, i});
        }
    }
    if (rows.empty()) return protocols_match();
    for (const auto& row : rows) {
        // stop_grad also resets alias/first-order policy on an already stopped
        // gradient. Keep that operation rather than assuming it is a no-op.
        GET_RAW_PTR(VarHolder, row.gradient)->stop_grad();
        Py_INCREF(row.gradient);
        if (PyList_SetItem(row.slots, row.index, row.gradient) < 0
                || PyObject_SetAttr(row.state, k_grad, row.gradient) < 0
                || PySet_Add(filled, row.key) < 0)
            throw std::runtime_error("could not publish fresh gradient");
    }
    return true;
}

} // namespace jittor
