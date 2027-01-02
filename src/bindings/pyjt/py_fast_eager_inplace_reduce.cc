// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_fast_eager_internal.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#endif
#ifdef IS_ACL
#include "bindings/pyjt/fast/py_acl_arith_decl.h"
#endif
#include <cstring>

namespace jittor {
using namespace compat_fast_detail;

#if PY_VERSION_HEX >= 0x03090000

namespace compat_fast_detail {
bool eager_reduce_methods_ready = false;
} // namespace compat_fast_detail

namespace {

PyObject* extra_autocast_order = nullptr;
uint64 extra_binding_thread = 0;
PyObject* eager_copy_fallback = nullptr;
PyObject* eager_inplace_fallback[9] = {};
PyObject* eager_getitem_fallback = nullptr;
PyObject* eager_mean_fallback = nullptr;
bool eager_mean_checked = false;
PyObject* eager_sum_fallback = nullptr;
bool eager_sum_checked = false;
PyObject* eager_truediv_fallback[2] = {};
PyObject* eager_setitem_fallback = nullptr;
PyObject* eager_graph_replay_state = nullptr;
PyObject* eager_core_dict = nullptr;
PyObject* eager_orig_fast_getitem = nullptr;
PyObject* stack_attr_key = nullptr;
PyObject* fast_getitem_key = nullptr;
PyObject* alpha_kw_key = nullptr;

inline void install_eager_mean_if_ready();

bool graph_replay_stack_active() {
    if (!eager_graph_replay_state) return false;
    PyObject* stack = PyObject_GetAttr(eager_graph_replay_state, stack_attr_key);
    if (!stack) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            PyObjHolder empty_tuple(PyTuple_New(0));
            if (empty_tuple.obj && PyObject_SetAttr(eager_graph_replay_state, stack_attr_key, empty_tuple.obj) < 0)
                PyErr_Clear();
            else
                PyErr_Clear();
            return false;
        }
        PyErr_Clear();
        return true;
    }
    bool active = PyTuple_Check(stack) ? (PyTuple_GET_SIZE(stack) > 0) : (PyObject_IsTrue(stack) != 0);
    Py_DECREF(stack);
    return active;
}

PyObject* eager_copy_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    bool copy_args_ok = (n == 1 && !keywords) || (n == 2 && !keywords && PyBool_Check(args[1]));
    if (!copy_args_ok && n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1) {
        PyObject* kw = PyTuple_GET_ITEM(keywords, 0);
        if (PyUnicode_CheckExact(kw) && PyUnicode_CompareWithASCIIString(kw, "non_blocking") == 0
                && PyBool_Check(args[1]))
            copy_args_ok = true;
    }
    bool non_blocking = false;
    if (copy_args_ok && (n == 2 || (n == 1 && keywords))) {
        if (!PyBool_Check(args[1])) copy_args_ok = false;
        else non_blocking = (args[1] == Py_True);
    }
    if (copy_args_ok
            && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        try {
            GraphEntryScope entry{true};
            bool copied = false;
            if (PREDICT_BRANCH_NOT_TAKEN(accelerator_backend_id() == BackendId::Rocm)) {
                if (auto fn = rocm_arith_hooks().try_fresh_copy)
                    copied = fn(self, args[0]);
            } else {
                copied = cuda_fast_copy_impl(self, args[0], non_blocking);
            }
            if (copied) {
                Py_INCREF(self);
                return self;
            }
        } catch (const std::exception& error) {
            return set_py_exception(error);
        }
    }
    PyObjHolder method(PyMethod_New(eager_copy_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

template <int OpCode, int FallbackSlot>
PyObject* eager_inplace_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        PyObject *other_obj = nullptr, *alpha_obj = nullptr;
        bool args_ok = false;
        if (n == 1 && !keywords) {
            other_obj = args[0];
            args_ok = true;
        } else if (OpCode == 0 || OpCode == 1) {
            if (n == 2 && !keywords) {
                other_obj = args[0]; alpha_obj = args[1]; args_ok = true;
            } else if (n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1
                    && PyTuple_GET_ITEM(keywords, 0) == alpha_kw_key) {
                other_obj = args[0]; alpha_obj = args[1]; args_ok = true;
            }
        }
        if (args_ok) {
            double alpha = 1.0;
            bool alpha_is_int = true, alpha_ok = true;
            int64_t alpha_i64 = 1;
            if (alpha_obj) {
                if (!PyBool_Check(alpha_obj) && PyLong_CheckExact(alpha_obj)) {
                    int ovf = 0;
                    long long v = PyLong_AsLongLongAndOverflow(alpha_obj, &ovf);
                    if (ovf != 0 || PyErr_Occurred()) { PyErr_Clear(); alpha_ok = false; }
                    else { alpha_i64 = static_cast<int64_t>(v); alpha = static_cast<double>(v); }
                } else if (PyFloat_CheckExact(alpha_obj)) {
                    alpha = PyFloat_AS_DOUBLE(alpha_obj);
                    alpha_is_int = false;
                } else {
                    alpha_ok = false;
                }
            }
            if (alpha_ok) {
                try {
                    GraphEntryScope entry{true};
                    if (cuda_fast_inplace_arith_impl(
                            self, other_obj, alpha, alpha_is_int, alpha_i64, OpCode)) {
                        Py_INCREF(self);
                        return self;
                    }
                } catch (const std::exception& error) {
                    return set_py_exception(error);
                }
            }
        }
    }
    PyObjHolder method(PyMethod_New(eager_inplace_fallback[FallbackSlot], self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

template <bool IsMean>
PyObject* eager_reduce_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    PyObject* fb = IsMean ? eager_mean_fallback : eager_sum_fallback;
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return call_method_fallback(fb, self, args, n, keywords);
#if defined(IS_CUDA) && !defined(IS_COREX)
    try {
        if (PyObject* direct = cuda_arith::try_direct_reduce_method(
                self, args, n, keywords, IsMean, extra_autocast_order, extra_binding_thread))
            return direct;
        if (PyErr_Occurred()) return nullptr;
        if constexpr (IsMean) {
            if (n == 0 && !keywords) {
                if (PyObject* affine = cuda_arith::try_pending_affine_mean(
                        self, extra_autocast_order, extra_binding_thread))
                    return affine;
                if (PyErr_Occurred()) return nullptr;
            }
        }
    } catch (const std::exception& error) {
        return set_py_exception(error);
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* direct = acl_arith::try_direct_reduce_method(
                self, args, n, keywords, IsMean, extra_autocast_order, extra_binding_thread))
            return direct;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        return set_py_exception(error);
    }
#endif
    PyObjHolder method(PyMethod_New(fb, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_mean_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return eager_reduce_call<true>(self, args, n, keywords);
}

PyObject* eager_sum_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return eager_reduce_call<false>(self, args, n, keywords);
}

inline void try_install_named_reduce_descr(PyTypeObject* ttype, const char* attr,
                                           const char* expected_py_name,
                                           PyMethodDef* method_def,
                                           PyObject*& fallback_slot, bool& checked_flag) {
    if (checked_flag) return;
    PyObject* existing = PyDict_GetItemString(ttype->tp_dict, attr);
    if (!existing) return;
    if (Py_TYPE(existing) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == method_def) {
        checked_flag = true;
        return;
    }
    if (PyFunction_Check(existing)) {
        PyObject* fname = PyObject_GetAttrString(existing, "__name__");
        bool matches = fname && PyUnicode_CheckExact(fname)
            && strcmp(PyUnicode_AsUTF8(fname), expected_py_name) == 0;
        Py_XDECREF(fname);
        if (matches) {
            assign_py_ref(fallback_slot, existing);
            PyObjHolder descr(PyDescr_NewMethod(ttype, method_def));
            if (descr.obj && PyObject_SetAttrString(eager_tensor_type, attr, descr.obj) == 0)
                checked_flag = true;
            else
                PyErr_Clear();
        }
    }
}

inline void install_eager_mean_if_ready() {
    if (!eager_tensor_type) return;
    auto* ttype = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    if (!ttype->tp_dict) return;
    static PyMethodDef mean_method = {"mean", as_pycfunc(eager_mean_call), METH_FASTCALL | METH_KEYWORDS, nullptr};
    static PyMethodDef sum_method = {"sum", as_pycfunc(eager_sum_call), METH_FASTCALL | METH_KEYWORDS, nullptr};
    try_install_named_reduce_descr(ttype, "mean", "_method_mean", &mean_method, eager_mean_fallback, eager_mean_checked);
    try_install_named_reduce_descr(ttype, "sum", "_torch_var_sum", &sum_method, eager_sum_fallback, eager_sum_checked);
    eager_reduce_methods_ready = eager_mean_checked && eager_sum_checked;
}

PyObject* eager_getitem_call(PyObject* self, PyObject* index) {
    if (!torch_dispatch_mode_active && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && eager_core_dict
            && PyDict_GetItem(eager_core_dict, fast_getitem_key) == eager_orig_fast_getitem) {
        try {
            GraphEntryScope entry{true};
            PyObject* fast = fast_getitem(self, index);
            if (fast != Py_NotImplemented) return fast;
            Py_DECREF(fast);
        } catch (const UserIndexError& error) {
            if (!PyErr_Occurred()) {
                string message = error.what();
                auto location = message.rfind(" (getitem_op.cc:");
                if (location != string::npos) message.resize(location);
                PyErr_SetString(PyExc_IndexError, message.c_str());
            }
            return nullptr;
        } catch (const std::exception& error) {
            return set_py_exception(error);
        }
    }
    return PyObject_CallFunctionObjArgs(eager_getitem_fallback, self, index, nullptr);
}

template <bool Reflected>
PyObject* eager_truediv_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!torch_dispatch_mode_active && n == 1 && !keywords) {
        try {
            if (PyObject* res = cuda_arith::try_eager_truediv(
                    self, args[0], Reflected, extra_autocast_order, extra_binding_thread))
                return res;
            if (PyErr_Occurred()) return nullptr;
        } catch (const std::exception& error) {
            return set_py_exception(error);
        }
    }
#endif
    PyObject* fb = eager_truediv_fallback[Reflected ? 1 : 0];
    if (n == 1 && !keywords)
        return PyObject_CallFunctionObjArgs(fb, self, args[0], nullptr);
    PyObjHolder method(PyMethod_New(fb, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_setitem_call(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (n == 2 && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        try {
            if (!keep_graph && !graph_capture_active() && !state_capture_active()
                    && is_plain_frontend_var(args[1])) {
                async_exec_wait();
            }
            GraphEntryScope entry{true};
            if (cuda_fast_setitem_basic_impl(self, args[0], args[1]))
                Py_RETURN_NONE;
        } catch (const std::exception& error) {
            return set_py_exception(error);
        }
    }
    if (n == 2)
        return PyObject_CallFunctionObjArgs(eager_setitem_fallback, self, args[0], args[1], nullptr);
    PyObjHolder method(PyMethod_New(eager_setitem_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, static_cast<size_t>(n), nullptr);
}

} // namespace

namespace compat_fast_detail {

void maybe_install_eager_mean() {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked || !eager_sum_checked))
        install_eager_mean_if_ready();
}

bool install_eager_tensor_extra_methods(PyObject* tensor_type, PyObject* autocast_order,
                                        uint64 binding_thread) {
    if (!alpha_kw_key) {
        alpha_kw_key = PyUnicode_InternFromString("alpha");
        stack_attr_key = PyUnicode_InternFromString("stack");
        fast_getitem_key = PyUnicode_InternFromString("_fast_getitem");
    }
    eager_mean_checked = false;
    eager_sum_checked = false;
    eager_reduce_methods_ready = false;
    assign_py_ref(extra_autocast_order, autocast_order);
    extra_binding_thread = binding_thread;

    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!ttype->tp_dict) return true;
    auto install_slot_if_new = [&](PyMethodDef* def, PyObject*& fb_slot) -> bool {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, def->ml_name);
        if (!existing || (Py_TYPE(existing) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == def))
            return true;
        assign_py_ref(fb_slot, existing);
        PyObjHolder descr(PyDescr_NewMethod(ttype, def));
        return descr.obj && PyObject_SetAttrString(tensor_type, def->ml_name, descr.obj) >= 0;
    };

    static PyMethodDef copy_method = {"copy_", as_pycfunc(eager_copy_call), METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* existing_copy = PyDict_GetItemString(ttype->tp_dict, "copy_");
    if (existing_copy && !(Py_TYPE(existing_copy) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing_copy)->d_method == &copy_method)) {
        PyObjHolder gr_mod(PyImport_ImportModule("jittor._runtime.graph_replay"));
        if (gr_mod.obj) {
            PyObjHolder st(PyObject_GetAttrString(gr_mod.obj, "_capture_state"));
            if (st.obj) assign_py_ref(eager_graph_replay_state, st.obj);
            else PyErr_Clear();
        } else {
            PyErr_Clear();
        }
        if (!install_slot_if_new(&copy_method, eager_copy_fallback)) return false;
    }

    static PyMethodDef inplace_methods[9] = {
        {"add_",         as_pycfunc(eager_inplace_call<0, 0>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__iadd__",     as_pycfunc(eager_inplace_call<0, 1>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"sub_",         as_pycfunc(eager_inplace_call<1, 2>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__isub__",     as_pycfunc(eager_inplace_call<1, 3>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"mul_",         as_pycfunc(eager_inplace_call<2, 4>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"multiply_",    as_pycfunc(eager_inplace_call<2, 5>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__imul__",     as_pycfunc(eager_inplace_call<2, 6>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"div_",         as_pycfunc(eager_inplace_call<3, 7>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__itruediv__", as_pycfunc(eager_inplace_call<3, 8>), METH_FASTCALL | METH_KEYWORDS, nullptr},
    };
    for (int i = 0; i < 9; ++i)
        if (!install_slot_if_new(&inplace_methods[i], eager_inplace_fallback[i])) return false;

    static PyMethodDef getitem_method = {"__getitem__", as_pycfunc(eager_getitem_call), METH_O, nullptr};
    PyObject* existing_getitem = PyDict_GetItemString(ttype->tp_dict, "__getitem__");
    if (existing_getitem && !(Py_TYPE(existing_getitem) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing_getitem)->d_method == &getitem_method)) {
        PyObjHolder core_mod(PyImport_ImportModule("jittor_core"));
        if (core_mod.obj) {
            PyObject* cdict = PyModule_GetDict(core_mod.obj);
            PyObject* orig_fg = cdict ? PyDict_GetItem(cdict, fast_getitem_key) : nullptr;
            if (cdict && orig_fg) {
                assign_py_ref(eager_core_dict, cdict);
                assign_py_ref(eager_orig_fast_getitem, orig_fg);
                if (!install_slot_if_new(&getitem_method, eager_getitem_fallback)) return false;
            }
        } else {
            PyErr_Clear();
        }
    }

    static PyMethodDef truediv_methods[2] = {
        {"__truediv__",  as_pycfunc(eager_truediv_call<false>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rtruediv__", as_pycfunc(eager_truediv_call<true>),  METH_FASTCALL | METH_KEYWORDS, nullptr},
    };
    for (int i = 0; i < 2; ++i)
        if (!install_slot_if_new(&truediv_methods[i], eager_truediv_fallback[i])) return false;

    static PyMethodDef setitem_method = {"__setitem__", as_pycfunc(eager_setitem_call), METH_FASTCALL, nullptr};
    if (!install_slot_if_new(&setitem_method, eager_setitem_fallback)) return false;

    return true;
}

} // namespace compat_fast_detail

#endif // PY_VERSION_HEX >= 0x03090000
} // namespace jittor
