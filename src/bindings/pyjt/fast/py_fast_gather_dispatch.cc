// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_gather_dispatch.h"
#include "ops/backend_dispatch.h"
#include <memory>

namespace jittor {
namespace compat_fast_detail {

namespace {

inline bool gather_owner_tuples_match(PyObject* bindings) {
    if (!bindings || !PyTuple_CheckExact(bindings)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(bindings, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1))
                != PyTuple_GET_ITEM(item, 2))
            return false;
    }
    return true;
}

inline bool gather_frontend_types_match(PyObject* self, PyObject* index, PyObject* canon_type) {
    return resolve_gather_canon_type(self, index) == canon_type;
}

} // namespace

// Unified C++ guard for both NativeOperation("gather") and _jt_gather on CUDA.
// Never holds borrowed Python references across reentrant Python callbacks:
// cold-path _ensure_cuda_indexing() takes a strong reference and restarts
// verification from scratch with a bounded retry count.
bool cuda_gather_fast_env_ready(bool check_compat_context,
                                PyObject* native_ops_state,
                                PyObject* gather_bindings,
                                bool& did_ensure) {
    did_ensure = false;
    static PyObject* k_mod_na = PyUnicode_InternFromString("jittor.compat.torch.native_api");
    static PyObject* k_mod_fe = PyUnicode_InternFromString("jittor.compat.torch.frontend");
    static PyObject* k_mod_ty = PyUnicode_InternFromString("jittor.compat.torch.types");
    static PyObject* k_mod_ai = PyUnicode_InternFromString("jittor.ops.advanced_indexing");
    static PyObject* k_mod_disp = PyUnicode_InternFromString("jittor._runtime.dispatch");
    static PyObject* k_tf = PyUnicode_InternFromString("tensor_frontend");
    static PyObject* k_gf = PyUnicode_InternFromString("_GATHER_FRONTEND");
    static PyObject* k_pr = PyUnicode_InternFromString("_placement_request");
    static PyObject* k_gp = PyUnicode_InternFromString("_GATHER_PLACEMENT");
    static PyObject* k_dd = PyUnicode_InternFromString("default_device");
    static PyObject* k_gdd = PyUnicode_InternFromString("_GATHER_DEFAULT_DEVICE");
    static PyObject* k_defdev = PyUnicode_InternFromString("_DEFAULT_DEVICE");
    static PyObject* k_adc = PyUnicode_InternFromString("_active_device_context");
    static PyObject* k_adc_fn = PyUnicode_InternFromString("active_device_context");
    static PyObject* k_ddc = PyUnicode_InternFromString("_DEFAULT_DEVICE_CONTEXT");
    static PyObject* k_stack = PyUnicode_InternFromString("stack");
    static PyObject* k_loaded = PyUnicode_InternFromString("_CUDA_INDEXING_LOADED");
    static PyObject* k_ensure = PyUnicode_InternFromString("_ensure_cuda_indexing");
    static PyObject* k_gather = PyUnicode_InternFromString("gather");
    static PyObject* k_orig_try = PyUnicode_InternFromString("_ORIG_TRY_DISPATCH");
    static PyObject* k_orig_sel = PyUnicode_InternFromString("_ORIG_SELECT_KERNEL");
    static PyObject* k_orig_dc = PyUnicode_InternFromString("_ORIG_DISPATCH_CONTEXT");
    static PyObject* k_orig_cands = PyUnicode_InternFromString("_ORIG_CANDIDATES");
    static PyObject* k_orig_bof = PyUnicode_InternFromString("_ORIG_BACKEND_OF");
    static PyObject* k_orig_idim = PyUnicode_InternFromString("_ORIG_INDEXING_DIM");
    static PyObject* k_orig_iidx = PyUnicode_InternFromString("_ORIG_INDEXING_INDEX");
    static PyObject* k_orig_dt = PyUnicode_InternFromString("_ORIG_DTYPE_NAME");
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_cands = PyUnicode_InternFromString("_candidates");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");
    static PyObject* k_idim = PyUnicode_InternFromString("_indexing_dim");
    static PyObject* k_iidx = PyUnicode_InternFromString("_indexing_index");
    static PyObject* k_dt = PyUnicode_InternFromString("_jittor_dtype_name");
    static PyObject* k_cgc = PyUnicode_InternFromString("_CANONICAL_GATHER_CUDA");
    static PyObject* k_cgs = PyUnicode_InternFromString("_CANONICAL_GATHER_SUPPORTS");

    bool refreshed_load = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (gather_bindings && !gather_owner_tuples_match(gather_bindings))
            return false;
        PyObject* mods = PyImport_GetModuleDict();
        if (!mods) return false;
        PyObject* m_ai = PyDict_GetItem(mods, k_mod_ai);
        if (!m_ai || !PyModule_Check(m_ai)) return false;
        PyObject* d_ai = PyModule_GetDict(m_ai);
        if (!d_ai) return false;

        if (check_compat_context) {
            PyObject* m_na = PyDict_GetItem(mods, k_mod_na);
            PyObject* m_fe = PyDict_GetItem(mods, k_mod_fe);
            PyObject* m_ty = PyDict_GetItem(mods, k_mod_ty);
            if (!m_na || !m_fe || !m_ty) return false;
            PyObject* d_na = PyModule_GetDict(m_na);
            PyObject* d_fe = PyModule_GetDict(m_fe);
            PyObject* d_ty = PyModule_GetDict(m_ty);
            if (!d_na || !d_fe || !d_ty) return false;

            PyObject* gf = PyDict_GetItem(d_na, k_gf);
            PyObject* gp = PyDict_GetItem(d_na, k_gp);
            PyObject* gdd = PyDict_GetItem(d_na, k_gdd);
            if (!gf || PyDict_GetItem(d_na, k_tf) != gf) return false;
            if (!gp || PyDict_GetItem(d_fe, k_pr) != gp) return false;
            if (!gdd || PyDict_GetItem(d_fe, k_dd) != gdd) return false;
            if (PyDict_GetItem(d_fe, k_defdev) != Py_None) return false;
            PyObject* fe_adc = PyDict_GetItem(d_fe, k_adc);
            PyObject* ty_adc = PyDict_GetItem(d_ty, k_adc_fn);
            if (fe_adc != Py_None && (!ty_adc || fe_adc != ty_adc)) return false;
            PyObject* ddc = PyDict_GetItem(d_ty, k_ddc);
            if (!ddc) return false;
            PyObject* stack = PyObject_GetAttr(ddc, k_stack);
            if (!stack) {
                if (PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
                else return false;
            } else {
                bool non_empty = (stack != Py_None)
                    && (!PyList_CheckExact(stack) || PyList_GET_SIZE(stack) != 0);
                Py_DECREF(stack);
                if (non_empty) return false;
            }

            PyObject* g_fn = PyDict_GetItem(d_ai, k_gather);
            if (!g_fn || !native_op_delegate_matches(native_ops_state, k_gather, g_fn))
                return false;
        }

        if (PyDict_GetItem(d_ai, k_loaded) != Py_True) {
            if (refreshed_load) return false;
            PyObject* ensure_raw = PyDict_GetItem(d_ai, k_ensure);
            if (!ensure_raw) return false;
            Py_INCREF(ensure_raw);
            PyObjHolder ensure_hold(ensure_raw);
            refreshed_load = true;
            did_ensure = true;
            PyObject* r = PyObject_CallNoArgs(ensure_hold.obj);
            if (!r) return false;
            Py_DECREF(r);
            continue;
        }

        PyObject* m_disp = PyDict_GetItem(mods, k_mod_disp);
        if (!m_disp || !PyModule_Check(m_disp)) return false;
        PyObject* d_disp = PyModule_GetDict(m_disp);
        if (!d_disp) return false;
        PyObject* orig_try = PyDict_GetItem(d_ai, k_orig_try);
        PyObject* orig_sel = PyDict_GetItem(d_ai, k_orig_sel);
        PyObject* orig_dc = PyDict_GetItem(d_ai, k_orig_dc);
        PyObject* orig_cands = PyDict_GetItem(d_ai, k_orig_cands);
        PyObject* orig_bof = PyDict_GetItem(d_ai, k_orig_bof);
        if (!orig_try || !orig_sel || !orig_dc || !orig_cands || !orig_bof) return false;
        if (PyDict_GetItem(d_ai, k_try) != orig_try
                || PyDict_GetItem(d_disp, k_try) != orig_try
                || PyDict_GetItem(d_disp, k_sel) != orig_sel
                || PyDict_GetItem(d_disp, k_dc) != orig_dc
                || PyDict_GetItem(d_disp, k_cands) != orig_cands
                || PyDict_GetItem(d_ai, k_idim) != PyDict_GetItem(d_ai, k_orig_idim)
                || PyDict_GetItem(d_ai, k_iidx) != PyDict_GetItem(d_ai, k_orig_iidx)
                || PyDict_GetItem(d_ai, k_dt) != PyDict_GetItem(d_ai, k_orig_dt)) {
            return false;
        }
        PyObject** dc_dict_ptr = _PyObject_GetDictPtr(orig_dc);
        if (!dc_dict_ptr || !*dc_dict_ptr
                || PyDict_GetItem(*dc_dict_ptr, k_bof) != orig_bof) {
            return false;
        }
        PyObject* cgc = PyDict_GetItem(d_ai, k_cgc);
        PyObject* cgs = PyDict_GetItem(d_ai, k_cgs);
        if (!cgc || !cgs) return false;
        static uint64_t cached_epoch = 0;
        static PyObject* cached_cgc = nullptr;
        static PyObject* cached_cgs = nullptr;
        static bool cached_ok = false;
        const uint64_t cur_ep = kernel_registry_epoch();
        if (cached_epoch != cur_ep || cached_cgc != cgc || cached_cgs != cgs) {
            cached_epoch = cur_ep;
            cached_cgc = cgc;
            cached_cgs = cgs;
            cached_ok = kernel_cuda_has_no_candidates("tensor.gather")
                || kernel_is_sole_cuda_provider("tensor.gather", cgc, cgs);
        }
        return cached_ok;
    }
    return false;
}

PyObject* try_jt_gather_cuda(PyObject* self, PyObject* dim, PyObject* index,
                             PyObject* frontend, PyObject* canon_type,
                             PyObject* native_type, PyObject* gather_bindings,
                             int ndim, int64 axis) {
    if (!gather_bindings) return not_implemented();
    Var* x = GET_RAW_PTR(VarHolder, self)->var;
    Var* ids = GET_RAW_PTR(VarHolder, index)->var;
    if (!x || !ids || !x->is_finished() || ids->num <= 0 || x->is_meta || ids->is_meta
            || has_blocking_torch_wrapper_state(self)
            || has_blocking_torch_wrapper_state(index)
            || has_custom_op_dispatch_obj(self)
            || has_custom_op_dispatch_obj(index))
        return not_implemented();
    for (int d = 0; d < ndim; ++d)
        if (d != axis && ids->shape[d] != x->shape[d]) return not_implemented();

    bool did_ensure = false;
    if (!cuda_gather_fast_env_ready(false, nullptr, gather_bindings, did_ensure))
        return PyErr_Occurred() ? nullptr : not_implemented();

    if (did_ensure) {
        if (!GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, index)
                || !gather_frontend_types_match(self, index, canon_type)
                || has_blocking_torch_wrapper_state(self)
                || has_blocking_torch_wrapper_state(index)
                || has_custom_op_dispatch_obj(self)
                || has_custom_op_dispatch_obj(index))
            return not_implemented();
        x = GET_RAW_PTR(VarHolder, self)->var;
        ids = GET_RAW_PTR(VarHolder, index)->var;
        if (!x || !ids || !x->is_finished() || x->num < 0 || ids->num <= 0
                || x->is_meta || ids->is_meta
                || static_cast<int>(x->shape.size()) != ndim
                || static_cast<int>(ids->shape.size()) != ndim
                || axis < 0 || axis >= ndim
                || (ids->dtype() != ns_int32 && ids->dtype() != ns_int64))
            return not_implemented();
        for (int d = 0; d < ndim; ++d)
            if (d != axis && ids->shape[d] != x->shape[d]) return not_implemented();
        const auto& xp_re = x->placement;
        const auto& ip_re = ids->placement;
        if (xp_re.explicit_backend != ip_re.explicit_backend) return not_implemented();
        if (xp_re.explicit_backend
                && (xp_re.device.backend != ip_re.device.backend
                    || xp_re.device.index != ip_re.device.index))
            return not_implemented();
        if ((frontend != Py_None && !xp_re.explicit_backend)
                || construction_target_backend(x) != BackendId::Cuda)
            return not_implemented();
    }

    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::Gather);
    if (!entry.py_fn) return not_implemented();
    const TensorPlacement xp = x->placement;
    static PyObject* k_strict0 = PyLong_FromLong(0);
    static PyObject* k_strict16 = PyLong_FromLong(16);
    static PyObject* k_shape3 = PyLong_FromLong(3);
    const bool use_strict = (canon_type != native_type
                             && xp.explicit_backend && xp.device.backend == BackendId::Cuda);
    PyObject* gargs[5] = {self, index, dim, use_strict ? k_strict16 : k_strict0, k_shape3};
    GraphEntryScope graph_entry{true};
    std::unique_ptr<PyTensorFrontendScope> outer;
    if (frontend != Py_None)
        outer.reset(new PyTensorFrontendScope(reinterpret_cast<PyTypeObject*>(frontend)));
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    std::unique_ptr<TensorPlacementScope> place;
    if (xp.explicit_backend)
        place.reset(new TensorPlacementScope(xp));
    PyObject* res = entry.py_fn(gargs, 5);
    if (!res) return PyErr_Occurred() ? nullptr : not_implemented();
    return res;
}

} // namespace compat_fast_detail

namespace {

PyObject* gather_bindings = nullptr;
PyObject* gather_getitem_owner = nullptr;
auto make_gather_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");

int gather_logical_scalar(PyObject* obj) {
    PyObjHolder marker;
    marker.obj = PyObject_GetAttrString(obj, "_torch_0d");
    if (!marker.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
        PyErr_Clear();
        return 0;
    }
    return PyObject_IsTrue(marker.obj);
}

bool gather_bindings_match(const char* backend) {
    if (!gather_bindings || !gather_getitem_owner) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(gather_bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(gather_bindings, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1))
                != PyTuple_GET_ITEM(item, 2)) return false;
    }
    return kernel_backend_has_no_candidates("tensor.gather", backend)
        && kernel_backend_has_no_candidates("tensor.getitem", backend);
}

} // namespace

void gather_fast_bind(PyObject* bindings, PyObject* getitem_owner) {
    if (!PyTuple_CheckExact(bindings) || !PyCallable_Check(getitem_owner))
        throw std::invalid_argument("invalid gather dispatcher bindings");
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(bindings, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3
                || !PyDict_CheckExact(PyTuple_GET_ITEM(item, 0))
                || !PyUnicode_CheckExact(PyTuple_GET_ITEM(item, 1)))
            throw std::invalid_argument("invalid gather dispatcher binding");
    }
    Py_INCREF(bindings);
    Py_INCREF(getitem_owner);
    Py_XDECREF(gather_bindings);
    Py_XDECREF(gather_getitem_owner);
    gather_bindings = bindings;
    gather_getitem_owner = getitem_owner;
}

PyObject* jt_gather(PyObject* self, PyObject* dim, PyObject* index, PyObject* frontend) {
    using namespace compat_fast_detail;
    if (!PyLong_CheckExact(dim) || PyBool_Check(dim)
            || !PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(index, &PyjtVarHolder.ht_type)
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, index))
        return not_implemented();
    PyObject* native_type = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
    PyObject* canon_type = resolve_gather_canon_type(self, index);
    if (!canon_type) return not_implemented();
    PyObjHolder active_type(current_tensor_frontend_type());
    if (frontend == Py_None ? (canon_type != native_type && canon_type != active_type.obj)
            : (!PyType_Check(frontend) || canon_type != frontend
                || (active_type.obj != native_type && active_type.obj != frontend)))
        return not_implemented();
    auto* data_holder = GET_RAW_PTR(VarHolder, self);
    auto* index_holder = GET_RAW_PTR(VarHolder, index);
    Var* x = data_holder->var;
    Var* ids = index_holder->var;
    int ndim = x->shape.size(), overflow = 0;
    int64 axis = PyLong_AsLongLongAndOverflow(dim, &overflow);
    if (PyErr_Occurred()) return nullptr;
    if (overflow || ndim == 0 || axis < -ndim || axis >= ndim
            || x->num < 0 || ids->num < 0 || (int)ids->shape.size() != ndim
            || (ids->dtype() != ns_int32 && ids->dtype() != ns_int64)) return not_implemented();
    if (canon_type != native_type && ndim == 1) {
        int a = gather_logical_scalar(self), b = gather_logical_scalar(index);
        if (a < 0 || b < 0) return nullptr;
        if (a || b) return not_implemented();
    }
    if (axis < 0) axis += ndim;
    for (int d = 0; d < ndim; ++d)
        if (d != axis && ids->shape[d] > x->shape[d]) return not_implemented();
    const auto& xp = x->placement;
    const auto& ip = ids->placement;
    if (xp.explicit_backend != ip.explicit_backend) return not_implemented();
    if (xp.explicit_backend && (xp.device.backend != ip.device.backend || xp.device.index != ip.device.index))
        return not_implemented();
    if (frontend != Py_None && !xp.explicit_backend) return not_implemented();
    const auto backend = construction_target_backend(x);
    if (backend == BackendId::Cuda)
        return try_jt_gather_cuda(self, dim, index, frontend, canon_type, native_type, gather_bindings, ndim, axis);
    if ((canon_type != native_type && xp.explicit_backend && xp.device.backend == BackendId::Cuda)
            || !gather_bindings_match(backend_name(backend)))
        return not_implemented();
    PyObjHolder method;
    method.obj = PyObject_GetAttrString(self, "getitem");
    if (!method.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
        PyErr_Clear();
        return not_implemented();
    }
    if (!PyMethod_Check(method.obj) || PyMethod_GET_FUNCTION(method.obj) != gather_getitem_owner
            || PyMethod_GET_SELF(method.obj) != self) return not_implemented();

    std::unique_ptr<PyTensorFrontendScope> outer;
    if (frontend != Py_None)
        outer.reset(new PyTensorFrontendScope(reinterpret_cast<PyTypeObject*>(frontend)));
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    x = data_holder->grad_input();
    ids = index_holder->grad_input();
    VarSlices slices(ndim);
    for (int d = 0; d < ndim; ++d) {
        if (d == axis) slices.slices[d].set_var(ids);
        else slices.slices[d].set_str("i" + S(d));
    }
    return to_py_object<VarHolder*>(new VarHolder(make_gather_getitem(x, move(slices))));
}

} // namespace jittor
