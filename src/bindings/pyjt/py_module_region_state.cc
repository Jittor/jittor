// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {

bool module_state_valid(PyObject* members, PyObject* list_containers,
    PyObject* dict_containers, PyObject* parameters, PyObject* pointers,
    PyObject* grads) {
    if (!PyList_CheckExact(members) || !PyList_CheckExact(list_containers)
            || !PyList_CheckExact(dict_containers) || !PyList_CheckExact(parameters)
            || !PyList_CheckExact(pointers) || !PyList_CheckExact(grads))
        return false;

    static PyObject* k_is_train = PyUnicode_InternFromString("is_train");
    static PyObject* k_hook_table_created = PyUnicode_InternFromString("_hook_table_created");
    static PyObject* k_fwd_pre_hooks = PyUnicode_InternFromString("_forward_pre_hooks");
    static PyObject* k_fwd_hooks = PyUnicode_InternFromString("_forward_hooks");
    static PyObject* k_in_bwd_hooks = PyUnicode_InternFromString("_input_backward_hooks");
    static PyObject* k_out_bwd_hooks = PyUnicode_InternFromString("_output_backward_hooks");
    static PyObject* k_full_bwd_hooks = PyUnicode_InternFromString("_full_backward_hooks");
    static PyObject* k_forward = PyUnicode_InternFromString("forward");
    static PyObject* k_execute = PyUnicode_InternFromString("execute");
    static PyObject* k_fsdp_state = PyUnicode_InternFromString("_fsdp_state");
    static PyObject* k_hf_hook = PyUnicode_InternFromString("_hf_hook");

    const auto eq_id = [](PyObject* obj, PyObject* expected_id) -> bool {
        unsigned long long exp = PyLong_AsUnsignedLongLong(expected_id);
        if (exp == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        return static_cast<uintptr_t>(exp) == reinterpret_cast<uintptr_t>(obj);
    };
    const auto eq_key = [](PyObject* a, PyObject* b) -> bool {
        if (a == b) return true;
        int rc = PyObject_RichCompareBool(a, b, Py_EQ);
        if (rc < 0) {
            PyErr_Clear();
            return false;
        }
        return rc == 1;
    };

    const Py_ssize_t n_members = PyList_GET_SIZE(members);
    for (Py_ssize_t i = 0; i < n_members; ++i) {
        PyObject* item = PyList_GET_ITEM(members, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 6) return false;
        PyObject* weak = PyTuple_GET_ITEM(item, 0);
        PyObject* exp_cls = PyTuple_GET_ITEM(item, 1);
        PyObject* exp_keys = PyTuple_GET_ITEM(item, 2);
        PyObject* exp_vals = PyTuple_GET_ITEM(item, 3);
        PyObject* exp_fwd = PyTuple_GET_ITEM(item, 4);
        PyObject* exp_exec = PyTuple_GET_ITEM(item, 5);
        if (!PyWeakref_CheckRef(weak) || !PyTuple_CheckExact(exp_keys)
                || !PyTuple_CheckExact(exp_vals))
            return false;
        PyObject* child = PyWeakref_GetObject(weak);
        if (!child || child == Py_None || reinterpret_cast<PyObject*>(Py_TYPE(child)) != exp_cls)
            return false;
        PyObject** dict_ptr = _PyObject_GetDictPtr(child);
        if (!dict_ptr || !*dict_ptr || !PyDict_CheckExact(*dict_ptr)) return false;
        PyObject* attrs = *dict_ptr;

        PyObject* is_train = PyDict_GetItem(attrs, k_is_train);
        if (!is_train) is_train = _PyType_Lookup(Py_TYPE(child), k_is_train);
        if (!is_train) return false;
        if (is_train != Py_False) {
            int truthy = PyObject_IsTrue(is_train);
            if (truthy != 0) {
                if (truthy < 0) PyErr_Clear();
                return false;
            }
        }

        PyObject* hook_flag = PyDict_GetItem(attrs, k_hook_table_created);
        if (!hook_flag) hook_flag = _PyType_Lookup(Py_TYPE(child), k_hook_table_created);
        if (hook_flag && hook_flag != Py_False) {
            int ht = PyObject_IsTrue(hook_flag);
            if (ht < 0) {
                PyErr_Clear();
                return false;
            }
            if (ht != 0) {
                PyObject* const hook_keys[5] = {
                    k_fwd_pre_hooks, k_fwd_hooks, k_in_bwd_hooks, k_out_bwd_hooks, k_full_bwd_hooks
                };
                for (int h = 0; h < 5; ++h) {
                    PyObject* hdict = PyDict_GetItem(attrs, hook_keys[h]);
                    if (hdict) {
                        int non_empty = PyObject_IsTrue(hdict);
                        if (non_empty != 0) {
                            if (non_empty < 0) PyErr_Clear();
                            return false;
                        }
                    }
                }
            }
        }

        PyObject* cur_fwd = _PyType_Lookup(Py_TYPE(child), k_forward);
        if ((cur_fwd ? cur_fwd : Py_None) != exp_fwd) return false;
        PyObject* cur_exec = _PyType_Lookup(Py_TYPE(child), k_execute);
        if (cur_exec != exp_exec) return false;

        if (PyDict_GetItem(attrs, k_forward)
                || PyDict_GetItem(attrs, k_fsdp_state)
                || PyDict_GetItem(attrs, k_hf_hook))
            return false;

        const Py_ssize_t n_attrs = PyTuple_GET_SIZE(exp_keys);
        if (PyDict_GET_SIZE(attrs) != n_attrs || PyTuple_GET_SIZE(exp_vals) != n_attrs)
            return false;
        Py_ssize_t pos = 0, idx = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(attrs, &pos, &k, &v)) {
            if (idx >= n_attrs
                    || !eq_key(k, PyTuple_GET_ITEM(exp_keys, idx))
                    || !eq_id(v, PyTuple_GET_ITEM(exp_vals, idx)))
                return false;
            ++idx;
        }
        if (idx != n_attrs) return false;
    }

    const Py_ssize_t n_lists = PyList_GET_SIZE(list_containers);
    for (Py_ssize_t i = 0; i < n_lists; ++i) {
        PyObject* item = PyList_GET_ITEM(list_containers, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 2) return false;
        PyObject* lst = PyTuple_GET_ITEM(item, 0);
        PyObject* exp_ids = PyTuple_GET_ITEM(item, 1);
        if (!PyList_CheckExact(lst) || !PyTuple_CheckExact(exp_ids)) return false;
        const Py_ssize_t n = PyTuple_GET_SIZE(exp_ids);
        if (PyList_GET_SIZE(lst) != n) return false;
        for (Py_ssize_t j = 0; j < n; ++j)
            if (!eq_id(PyList_GET_ITEM(lst, j), PyTuple_GET_ITEM(exp_ids, j)))
                return false;
    }

    const Py_ssize_t n_dicts = PyList_GET_SIZE(dict_containers);
    for (Py_ssize_t i = 0; i < n_dicts; ++i) {
        PyObject* item = PyList_GET_ITEM(dict_containers, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3) return false;
        PyObject* dct = PyTuple_GET_ITEM(item, 0);
        PyObject* exp_keys = PyTuple_GET_ITEM(item, 1);
        PyObject* exp_ids = PyTuple_GET_ITEM(item, 2);
        if (!PyDict_CheckExact(dct) || !PyTuple_CheckExact(exp_keys)
                || !PyTuple_CheckExact(exp_ids))
            return false;
        const Py_ssize_t n = PyTuple_GET_SIZE(exp_keys);
        if (PyDict_GET_SIZE(dct) != n || PyTuple_GET_SIZE(exp_ids) != n) return false;
        Py_ssize_t pos = 0, idx = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(dct, &pos, &k, &v)) {
            if (idx >= n
                    || !eq_key(k, PyTuple_GET_ITEM(exp_keys, idx))
                    || !eq_id(v, PyTuple_GET_ITEM(exp_ids, idx)))
                return false;
            ++idx;
        }
        if (idx != n) return false;
    }

    const Py_ssize_t n_params = PyList_GET_SIZE(parameters);
    if (PyList_GET_SIZE(pointers) != n_params || PyList_GET_SIZE(grads) != n_params)
        return false;
    for (Py_ssize_t i = 0; i < n_params; ++i) {
        PyObject* p_obj = PyList_GET_ITEM(parameters, i);
        if (!PyObject_TypeCheck(p_obj, &PyjtVarHolder.ht_type)) return false;
        auto* holder = GET_RAW_PTR(VarHolder, p_obj);
        long long exp_ptr = PyLong_AsLongLong(PyList_GET_ITEM(pointers, i));
        if (exp_ptr == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        bool exp_grad = (PyList_GET_ITEM(grads, i) == Py_True);
        if (holder->var_ptr() != static_cast<int64>(exp_ptr)
                || holder->get_requires_grad() != exp_grad)
            return false;
    }
    return true;
}

PyObject* region_tensor_specs(PyObject* tensors) {
    if (!PyList_CheckExact(tensors)) Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(tensors);
    PyObjHolder out(PyTuple_New(n));
    if (!out.obj) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* obj = PyList_GET_ITEM(tensors, i);
        if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
        auto* holder = GET_RAW_PTR(VarHolder, obj);
        Var* v = holder->var;
        if (!v || !v->is_contiguous()) Py_RETURN_NONE;

        const Py_ssize_t ndim = static_cast<Py_ssize_t>(v->shape.size());
        PyObjHolder shape_t(PyTuple_New(ndim));
        PyObjHolder strides_t(PyTuple_New(ndim));
        if (!shape_t.obj || !strides_t.obj) return nullptr;
        for (Py_ssize_t d = 0; d < ndim; ++d) {
            PyObject* s = PyLong_FromLongLong(static_cast<long long>(v->shape[static_cast<size_t>(d)]));
            PyObject* st = PyLong_FromLongLong(static_cast<long long>(v->storage_stride(static_cast<uint>(d))));
            if (!s || !st) {
                Py_XDECREF(s);
                Py_XDECREF(st);
                return nullptr;
            }
            PyTuple_SET_ITEM(shape_t.obj, d, s);
            PyTuple_SET_ITEM(strides_t.obj, d, st);
        }

        PyObjHolder entry(PyTuple_New(7));
        if (!entry.obj) return nullptr;
        PyObject* ttype = reinterpret_cast<PyObject*>(Py_TYPE(obj));
        Py_INCREF(ttype);
        PyObject* dtype_id = PyLong_FromUnsignedLong(static_cast<unsigned long>(v->dtype().data));
        PyObject* backend_id = PyLong_FromLong(static_cast<long>(holder->placement_backend()));
        PyObject* dev_id = PyLong_FromLong(static_cast<long>(holder->device_id()));
        PyObject* req_grad = holder->get_requires_grad() ? Py_True : Py_False;
        Py_INCREF(req_grad);
        if (!dtype_id || !backend_id || !dev_id) {
            Py_DECREF(ttype);
            Py_XDECREF(dtype_id);
            Py_XDECREF(backend_id);
            Py_XDECREF(dev_id);
            Py_DECREF(req_grad);
            return nullptr;
        }
        PyTuple_SET_ITEM(entry.obj, 0, ttype);
        PyTuple_SET_ITEM(entry.obj, 1, shape_t.release());
        PyTuple_SET_ITEM(entry.obj, 2, dtype_id);
        PyTuple_SET_ITEM(entry.obj, 3, backend_id);
        PyTuple_SET_ITEM(entry.obj, 4, dev_id);
        PyTuple_SET_ITEM(entry.obj, 5, strides_t.release());
        PyTuple_SET_ITEM(entry.obj, 6, req_grad);
        PyTuple_SET_ITEM(out.obj, i, entry.release());
    }
    return out.release();
}

} // namespace jittor
