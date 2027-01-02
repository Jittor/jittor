// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_fast_eager_internal.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#endif

namespace jittor {
using namespace compat_fast_detail;

namespace {

#if PY_VERSION_HEX >= 0x03090000
enum FastViewSlot {
    FV_VIEW = 0, FV_RESHAPE = 1, FV_TRANSPOSE = 2, FV_PERMUTE = 3,
    FV_UNSQUEEZE = 4, FV_SQUEEZE = 5, FV_CONTIGUOUS = 6, FV_EXPAND = 7, FV_COUNT = 8
};

PyObject* fast_view_fallbacks[FV_COUNT] = {};
PyObject* fast_view_tensor_type = nullptr;
PyObject* fast_view_param_type = nullptr;
PyObject* fast_view_jt_dict = nullptr;
PyObject* fast_view_native_contiguous = nullptr;

inline bool native_contiguous_active() {
    static PyObject* key = PyUnicode_InternFromString("contiguous");
    return key && PyDict_GetItem(fast_view_jt_dict, key) == fast_view_native_contiguous;
}

inline bool is_fast_view_self(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    return tp == reinterpret_cast<PyTypeObject*>(fast_view_tensor_type)
        || (fast_view_param_type && tp == reinterpret_cast<PyTypeObject*>(fast_view_param_type));
}

template <int Slot>
PyObject* fast_tensor_view_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    try {
        if (!torch_dispatch_mode_active && !kwnames && is_fast_view_self(self)
                && !PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view())) {
            PyObject* out = nullptr;
            if (Slot == FV_VIEW || Slot == FV_RESHAPE) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_view_from_vec(
                        self, args, n, Slot == FV_RESHAPE,
                        Slot == FV_RESHAPE && native_contiguous_active());
                }
            } else if (Slot == FV_EXPAND) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_expand_from_vec(self, args, n);
                }
            } else if (Slot == FV_TRANSPOSE) {
                if (n == 2) {
                    int64 d0, d1;
                    if (exact_int(args[0], d0) && exact_int(args[1], d1)) {
                        GraphEntryScope entry{true};
                        out = compat_fast_detail::fast_transpose_two_ints(self, d0, d1);
                    } else {
                        PyErr_Clear();
                    }
                }
            } else if (Slot == FV_PERMUTE) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_permute_from_vec(self, args, n);
                }
            } else if (Slot == FV_UNSQUEEZE) {
                if (n == 1) {
                    int64 d;
                    if (exact_int(args[0], d)) {
                        GraphEntryScope entry{true};
                        out = compat_fast_detail::fast_unsqueeze_int(self, d);
                    } else {
                        PyErr_Clear();
                    }
                }
            } else if (Slot == FV_SQUEEZE) {
                if (n == 0 || n == 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_squeeze_opt(self, n == 1 ? args[0] : Py_None);
                }
            } else if (Slot == FV_CONTIGUOUS) {
                if (n == 0 && !has_blocking_torch_wrapper_state(self)) {
                    Var* v = GET_RAW_PTR(VarHolder, self)->var;
                    if (!v->has_dynamic_shape() && !v->has_unresolved_storage_layout()) {
                        if (v->is_contiguous()) {
                            Py_INCREF(self);
                            return self;
                        }
                        if (v->placement.explicit_backend
                                && (v->placement.device.backend == BackendId::Cpu
                                    || v->placement.device.backend == BackendId::Cuda)
                                && native_contiguous_active()) {
                            GraphEntryScope entry{true};
#if defined(IS_CUDA) && !defined(IS_COREX)
                            if (v->placement.device.backend == BackendId::Cuda) {
                                out = cuda_arith::try_strided_materialize(
                                    self, GET_RAW_PTR(VarHolder, self), v->shape);
                            }
#endif
                            if (!out && !PyErr_Occurred()) {
                                PyTensorFrontendScope frontend(
                                    reinterpret_cast<PyTypeObject*>(fast_view_tensor_type));
                                TensorPlacementScope place(v->placement);
                                out = to_py_object<VarHolder*>(
                                    new VarHolder(contiguous_storage(GET_RAW_PTR(VarHolder, self)->grad_input())));
                            }
                        }
                    }
                }
            }
            if (out || PyErr_Occurred()) return out;
        }
        return call_method_fallback(fast_view_fallbacks[Slot], self, args, n, kwnames);
    } catch (const std::exception& error) {
        return set_py_exception(error);
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in tensor view");
        return nullptr;
    }
}
#endif // PY_VERSION_HEX >= 0x03090000

PyObject* kw_out = nullptr;
PyObject* kw_min = nullptr;
PyObject* kw_max = nullptr;
PyObject* kw_min_v = nullptr;
PyObject* kw_max_v = nullptr;
PyObject* kw_dim = nullptr;
PyObject* kw_axis = nullptr;

inline void ensure_op_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!kw_out)) {
        kw_out = PyUnicode_InternFromString("out");
        kw_min = PyUnicode_InternFromString("min");
        kw_max = PyUnicode_InternFromString("max");
        kw_min_v = PyUnicode_InternFromString("min_v");
        kw_max_v = PyUnicode_InternFromString("max_v");
        kw_dim = PyUnicode_InternFromString("dim");
        kw_axis = PyUnicode_InternFromString("axis");
    }
}

PyObject* fast_add_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        if (n == 2 && !kwnames) {
            PyObject* ttype = PyTuple_GET_ITEM(state, 1);
            PyObject* ptype = PyTuple_GET_ITEM(state, 2);
            PyObject* ac = PyTuple_GET_ITEM(state, 3);
            uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
            PyObject* res = compat_fast_detail::fast_binary_plain_op(
                args[0], args[1], 0, ttype, ptype, ac, tid);
            if (res || PyErr_Occurred()) return res;
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        return set_py_exception(error);
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in add");
        return nullptr;
    }
}

PyObject* fast_clamp_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        PyObject* ac = PyTuple_GET_ITEM(state, 3);
        uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));

        if (n >= 1 && n <= 3
                && compat_fast_detail::is_plain_frontend_obj(args[0], ttype, ptype)
                && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                && PyList_GET_SIZE(ac) == 0) {
            PyObject* x_obj = args[0];
            bool has_min = (n >= 2), has_max = (n >= 3), kw_ok = true;
            PyObject* min_v = has_min ? args[1] : Py_None;
            PyObject* max_v = has_max ? args[2] : Py_None;
            if (kwnames) {
                ensure_op_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if (k == kw_min || k == kw_min_v) {
                        if (has_min) { kw_ok = false; break; }
                        has_min = true; min_v = v;
                    } else if (k == kw_max || k == kw_max_v) {
                        if (has_max) { kw_ok = false; break; }
                        has_max = true; max_v = v;
                    } else {
                        kw_ok = false; break;
                    }
                }
            }
            auto scalar_bound_ok = [](PyObject* obj, bool x_is_float) -> bool {
                if (obj == Py_None || PyLong_CheckExact(obj)) return true;
                return PyFloat_CheckExact(obj) && x_is_float;
            };
            if (kw_ok && (min_v != Py_None || max_v != Py_None)
                    && !has_blocking_torch_wrapper_state(x_obj)) {
                Var* xv = GET_RAW_PTR(VarHolder, x_obj)->var;
                NanoString dt = xv->dtype();
                bool is_fl = is_floating(dt);
                bool is_si = dt == ns_int8 || dt == ns_int16 || dt == ns_int32 || dt == ns_int64;
                if ((is_fl || is_si) && scalar_bound_ok(min_v, is_fl) && scalar_bound_ok(max_v, is_fl)) {
                    if (GET_RAW_PTR(VarHolder, x_obj)->get_requires_grad())
                        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
                    GraphEntryScope entry{true};
                    PyObject* res = fast_clamp(x_obj, min_v, max_v);
                    if (!res) return nullptr;
                    if (res != Py_NotImplemented) return res;
                    Py_DECREF(res);
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        return set_py_exception(error);
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in clamp");
        return nullptr;
    }
}

PyObject* fast_where_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        if (n == 3 && !kwnames) {
            PyObject* ttype = PyTuple_GET_ITEM(state, 1);
            PyObject* ptype = PyTuple_GET_ITEM(state, 2);
            PyObject* ac = PyTuple_GET_ITEM(state, 3);
            uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
            PyObject *c_obj = args[0], *a_obj = args[1], *b_obj = args[2];
            if (!amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                    && PyList_GET_SIZE(ac) == 0
                    && compat_fast_detail::is_plain_frontend_obj(c_obj, ttype, ptype)
                    && compat_fast_detail::is_plain_frontend_obj(a_obj, ttype, ptype)
                    && compat_fast_detail::is_plain_frontend_obj(b_obj, ttype, ptype)
                    && !has_blocking_torch_wrapper_state(c_obj)
                    && !has_blocking_torch_wrapper_state(a_obj)
                    && !has_blocking_torch_wrapper_state(b_obj)) {
                if (runtime_flag_no_grad()
                        && (accelerator_backend_id() == BackendId::Cuda
                            || (runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl))) {
                    PyObject* eager = cuda_eager_where(c_obj, a_obj, b_obj);
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
                GraphEntryScope entry{true};
                auto* ch = GET_RAW_PTR(VarHolder, c_obj);
                auto* ah = GET_RAW_PTR(VarHolder, a_obj);
                auto* bh = GET_RAW_PTR(VarHolder, b_obj);
                if (PREDICT_BRANCH_NOT_TAKEN(ch->has_conj_in_view())) ch->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(ah->has_conj_in_view())) ah->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(bh->has_conj_in_view())) bh->refresh_conj_if_stale();
                Var *cv = ch->var, *av = ah->var, *bv = bh->var;
                if (cv->dtype() == ns_bool && av->dtype() == bv->dtype()
                        && cv->placement.explicit_backend && av->placement.explicit_backend
                        && bv->placement.explicit_backend
                        && cv->placement == av->placement && av->placement == bv->placement
                        && cv->device_id == av->device_id && av->device_id == bv->device_id
                        && (av->placement.device.backend == BackendId::Cuda
                            || av->placement.device.backend == BackendId::Cpu)) {
                    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
                    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(ttype));
                    TensorPlacementScope place(av->placement);
                    VarPtr out = make_ternary(ch->grad_input(), ah->grad_input(), bh->grad_input());
                    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        return set_py_exception(error);
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in where");
        return nullptr;
    }
}

PyObject* fast_stack_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        PyObject* ac = PyTuple_GET_ITEM(state, 3);
        uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
        if (n >= 1 && n <= 2 && !amp_reg && !graph_capture_active()
                && PyThreadState_GetID(PyThreadState_Get()) == tid
                && PyList_GET_SIZE(ac) == 0) {
            PyObject* seq_obj = args[0];
            int64 dim = 0;
            bool has_dim = (n >= 2), has_out = false;
            bool ok = (PyTuple_CheckExact(seq_obj) || PyList_CheckExact(seq_obj));
            if (ok && n == 2 && !exact_int(args[1], dim)) { PyErr_Clear(); ok = false; }
            if (ok && kwnames) {
                ensure_op_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if ((k == kw_dim || k == kw_axis) && !has_dim) {
                        has_dim = true;
                        if (!exact_int(v, dim)) { PyErr_Clear(); ok = false; break; }
                    } else if (k == kw_out && !has_out && v == Py_None) {
                        has_out = true;
                    } else {
                        ok = false; break;
                    }
                }
            }
            if (ok) {
                Py_ssize_t count = PySequence_Fast_GET_SIZE(seq_obj);
                if (count >= 2 && count <= 32) {
                    PyObject** items = PySequence_Fast_ITEMS(seq_obj);
                    bool all_plain = true;
                    for (Py_ssize_t i = 0; i < count; ++i) {
                        if (!compat_fast_detail::is_plain_frontend_obj(items[i], ttype, ptype)
                                || has_blocking_torch_wrapper_state(items[i])) {
                            all_plain = false; break;
                        }
                    }
                    if (all_plain) {
                        for (Py_ssize_t i = 0; i < count; ++i) {
                            auto* ih = GET_RAW_PTR(VarHolder, items[i]);
                            if (PREDICT_BRANCH_NOT_TAKEN(ih->has_conj_in_view()))
                                ih->refresh_conj_if_stale();
                        }
                        Var* v0 = GET_RAW_PTR(VarHolder, items[0])->var;
                        int nd = static_cast<int>(v0->shape.size());
                        int64 d = dim < 0 ? dim + nd + 1 : dim;
#ifdef IS_ACL
                        if (d >= 0 && d <= nd && v0->num > 0
                                && !v0->has_dynamic_shape() && !v0->has_unresolved_storage_layout()
                                && runtime_flag_no_grad()
                                && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl) {
                            PyObject* eager = cuda_eager_stack(seq_obj, static_cast<int>(d));
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
#endif
#if defined(IS_CUDA) && !defined(IS_COREX)
                        if (d >= 0 && d <= nd && v0->num > 0
                                && !v0->has_dynamic_shape() && !v0->has_unresolved_storage_layout()
                                && v0->placement.explicit_backend
                                && v0->placement.device.backend == BackendId::Cuda) {
                            bool maybe_rope_tag = (count == 2 && d == nd && runtime_flag_no_grad()
                                && !v0->is_finished());
                            bool maybe_ssm = (count >= 4 && runtime_flag_no_grad()
                                && nd == 2 && !GET_RAW_PTR(VarHolder, items[count - 1])->var->is_finished());
                            if (!maybe_rope_tag && !maybe_ssm) {
                                bool compat = true;
                                for (Py_ssize_t i = 1; i < count; ++i) {
                                    Var* vi = GET_RAW_PTR(VarHolder, items[i])->var;
                                    if (vi->dtype() != v0->dtype() || vi->shape != v0->shape
                                            || vi->has_dynamic_shape() || vi->has_unresolved_storage_layout()
                                            || !vi->placement.explicit_backend
                                            || vi->placement != v0->placement
                                            || vi->device_id != v0->device_id) {
                                        compat = false; break;
                                    }
                                }
                                if (compat) {
                                    if (PyObject* res = cuda_arith::try_fast_stack_cuda(
                                            seq_obj, items, count, static_cast<int>(d), nd, ttype))
                                        return res;
                                    if (PyErr_Occurred()) return nullptr;
                                }
                            }
                        }
#endif
                    }
                }
            }
        }
#endif
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        return set_py_exception(error);
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in stack");
        return nullptr;
    }
}

PyObject* make_op_cfunc(PyMethodDef* def, PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order) {
    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObjHolder tid_obj(PyLong_FromUnsignedLongLong(tid));
    PyObjHolder state(PyTuple_Pack(5, fallback, tensor_type,
        param_type ? param_type : Py_None, autocast_order, tid_obj.obj));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) {
        PyErr_Clear();
        owner = Py_None;
        Py_INCREF(owner);
    }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(def, state.obj, owner_hold.obj);
}

} // namespace

void install_fast_tensor_views(PyObject* tensor_type, PyObject* param_type,
                               PyObject* jt_dict, PyObject* native_contiguous) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type)) << "tensor_type must be a type";
    USER_CHECK(PyDict_Check(jt_dict)) << "jt_dict must be a dict";
    assign_py_ref(fast_view_jt_dict, jt_dict);
    assign_py_ref(fast_view_native_contiguous, native_contiguous);
    assign_py_ref(fast_view_tensor_type, tensor_type);
    assign_py_ref(fast_view_param_type, param_type == Py_None ? nullptr : param_type);
    assign_py_ref(eager_param_type, param_type == Py_None ? nullptr : param_type);
    static PyMethodDef view_defs[FV_COUNT] = {
        {"view",       as_pycfunc(fast_tensor_view_call<FV_VIEW>),       METH_FASTCALL | METH_KEYWORDS,
         "view($self, /, *shape)\n--\n\nReturns a new tensor with the same data as the self tensor but of a different shape."},
        {"reshape",    as_pycfunc(fast_tensor_view_call<FV_RESHAPE>),    METH_FASTCALL | METH_KEYWORDS,
         "reshape($self, /, *shape)\n--\n\nReturns a tensor with the same data and number of elements as self, with the specified shape."},
        {"transpose",  as_pycfunc(fast_tensor_view_call<FV_TRANSPOSE>),  METH_FASTCALL | METH_KEYWORDS,
         "transpose($self, /, dim0, dim1)\n--\n\nReturns a tensor that is a transposed version of self."},
        {"permute",    as_pycfunc(fast_tensor_view_call<FV_PERMUTE>),    METH_FASTCALL | METH_KEYWORDS,
         "permute($self, /, *dims)\n--\n\nReturns a view of the original tensor with its dimensions permuted."},
        {"unsqueeze",  as_pycfunc(fast_tensor_view_call<FV_UNSQUEEZE>),  METH_FASTCALL | METH_KEYWORDS,
         "unsqueeze($self, /, dim)\n--\n\nReturns a new tensor with a dimension of size one inserted at the specified position."},
        {"squeeze",    as_pycfunc(fast_tensor_view_call<FV_SQUEEZE>),    METH_FASTCALL | METH_KEYWORDS,
         "squeeze($self, /, dim=None)\n--\n\nReturns a tensor with all specified dimensions of input of size 1 removed."},
        {"contiguous", as_pycfunc(fast_tensor_view_call<FV_CONTIGUOUS>), METH_FASTCALL | METH_KEYWORDS,
         "contiguous($self, /, memory_format=None)\n--\n\nReturns a contiguous in memory tensor containing the same data as self tensor."},
        {"expand",     as_pycfunc(fast_tensor_view_call<FV_EXPAND>),     METH_FASTCALL | METH_KEYWORDS,
         "expand($self, /, *sizes)\n--\n\nReturns a new view of the self tensor with singleton dimensions expanded to a larger size."},
    };
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!ttype->tp_dict) return;
    for (int i = 0; i < FV_COUNT; ++i) {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, view_defs[i].ml_name);
        if (!existing) {
            PyObjHolder name_key(PyUnicode_FromString(view_defs[i].ml_name));
            if (name_key.obj) existing = _PyType_Lookup(ttype, name_key.obj);
        }
        if (existing && !(Py_TYPE(existing) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &view_defs[i])) {
            assign_py_ref(fast_view_fallbacks[i], existing);
            PyObjHolder descr(PyDescr_NewMethod(ttype, &view_defs[i]));
            if (!descr.obj || PyObject_SetAttrString(tensor_type, view_defs[i].ml_name, descr.obj) < 0)
                return;
        }
    }
#else
    (void)tensor_type; (void)param_type; (void)jt_dict; (void)native_contiguous;
#endif
}

PyObject* make_fast_add(PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"add", as_pycfunc(fast_add_call), METH_FASTCALL | METH_KEYWORDS,
        "add($self, /, input, other, *, alpha=1, out=None)\n--\n\nElementwise addition."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_clamp(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"clamp", as_pycfunc(fast_clamp_call), METH_FASTCALL | METH_KEYWORDS,
        "clamp($self, /, input, min=None, max=None, min_v=None, max_v=None, *, out=None)\n--\n\nClamp elements into [min, max]."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_where(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"where", as_pycfunc(fast_where_call), METH_FASTCALL | METH_KEYWORDS,
        "where($self, /, condition, input=None, other=None, *, out=None)\n--\n\nSelect elements by condition."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_stack(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"stack", as_pycfunc(fast_stack_call), METH_FASTCALL | METH_KEYWORDS,
        "stack($self, /, tensors, dim=0, *, axis=None, out=None)\n--\n\nConcatenate tensors along a new dimension."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

} // namespace jittor
