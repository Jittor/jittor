// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "runtime/backend.h"
#ifdef IS_ACL
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif
#include <cstring>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

#if ((defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)) || defined(IS_ACL)
static PyObject* accelerator_fast_empty_args(PyObject* const* args, Py_ssize_t n,
    const char* dtype_name, PyObject* tensor_type, int dev_id, bool zero_fill = false,
    PyObject* size_type = nullptr) {
    const BackendId accel_backend = accelerator_backend_id();
    const bool rocm = accel_backend == BackendId::Rocm;
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda()
            || (rocm ? zero_fill : !is_fast_eager_accel_backend(accel_backend))
            || !dtype_name || !PyType_Check(tensor_type) || n <= 0)
        return none();
    NanoString dtype;
    if (strcmp(dtype_name, "float32") == 0) dtype = ns_float32;
    else if (strcmp(dtype_name, "float16") == 0) dtype = ns_float16;
    else if (strcmp(dtype_name, "bfloat16") == 0) dtype = ns_bfloat16;
    else if (strcmp(dtype_name, "float64") == 0) dtype = ns_float64;
    else if (strcmp(dtype_name, "int64") == 0) dtype = ns_int64;
    else if (strcmp(dtype_name, "int32") == 0) dtype = ns_int32;
    else if (strcmp(dtype_name, "int16") == 0) dtype = ns_int16;
    else if (strcmp(dtype_name, "int8") == 0) dtype = ns_int8;
    else if (strcmp(dtype_name, "uint8") == 0) dtype = ns_uint8;
    else if (strcmp(dtype_name, "bool") == 0) dtype = ns_bool;
    else return none();

    NanoVector shape;
    PyObject* const* dims = args;
    Py_ssize_t ndim = n;
    bool unpacked_seq = false;
    if (n == 1 && (PyList_CheckExact(args[0]) || PyTuple_CheckExact(args[0])
            || (rocm ? reinterpret_cast<PyObject*>(Py_TYPE(args[0])) == size_type
                     : PyTuple_Check(args[0])))) {
        ndim = Py_SIZE(args[0]);
        dims = PySequence_Fast_ITEMS(args[0]);
        unpacked_seq = true;
    }
    if (ndim < 0 || ndim > 10 || (ndim == 0 && (rocm || !unpacked_seq))) return none();
    int64 total = 1;
    for (Py_ssize_t i = 0; i < ndim; ++i) {
        int64 dim = 0;
        if (!exact_int(dims[i], dim) || dim < 0) {
            PyErr_Clear();
            return none();
        }
        if (dim > 0 && total > std::numeric_limits<int64>::max() / dim) return none();
        total *= dim;
        shape.push_back(dim);
    }
    if (total > std::numeric_limits<int64>::max() / static_cast<int64>(dtype.dsize()))
        return none();

    int cur_dev = current_device();
    if (cur_dev < 0) return none();
    if (dev_id < 0) dev_id = cur_dev;
    if (dev_id != cur_dev) return none();

    auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
    PyObjHolder result;
#if defined(IS_ROCM)
    if (!PyType_IsSubtype(type, &PyjtVarHolder.ht_type)) return none();
    // Same lazy EmptyOp, frontend and placement as the Python constructor.
    // Do not acquire a HIP stream or allocate from the eager factory wrapper.
    static auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
    PyTensorFrontendScope frontend(type);
    TensorPlacementScope placement(TensorPlacement(Device{accel_backend, dev_id}));
    auto value = make_empty(shape, dtype);
    if (!value->is_stop_grad()) value->set_flag(VarFlags::_requires_grad_disabled);
    result.obj = make_py_var_typed(type, std::move(value), true);
#else
    FastEagerCudaScope entry(dev_id, zero_fill);
    VarPtr out = alloc_cuda_var(shape, dtype, dev_id, ndim == 0);
    if (zero_fill && out->mem_ptr && out->size > 0) {
        StepTraceDirectOpScope trace("cuda_fast_zeros", dev_id, out->size);
#if defined(IS_CUDA) && !defined(IS_COREX)
        if (accel_backend == BackendId::Cuda) {
            cuda_fill_bytes(out->mem_ptr, Device{BackendId::Cuda, dev_id}, 0, out->size);
        }
#endif
#ifdef IS_ACL
        if (accel_backend == BackendId::Acl) {
            if (!acl_eager_memset_zero(out->mem_ptr, static_cast<size_t>(out->size), dev_id))
                return none();
        }
#endif
    }
    result.obj = make_py_var_typed(type, std::move(out), false);
#endif
    if (!result.obj) return nullptr;
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    if (PyObject_SetAttr(result.obj, k_ext_mutable, Py_True) < 0) return nullptr;
    return result.release();
}
#endif

PyObject* cuda_fast_empty(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    PyObject* arg = shape_obj;
    return accelerator_fast_empty_args(&arg, 1, dtype_name, tensor_type, dev_id, false);
#else
    (void)shape_obj; (void)dtype_name; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

PyObject* cuda_fast_zeros(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    PyObject* arg = shape_obj;
    return accelerator_fast_empty_args(&arg, 1, dtype_name, tensor_type, dev_id, true);
#else
    (void)shape_obj; (void)dtype_name; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

namespace {
#if PY_VERSION_HEX >= 0x03090000
PyObject* empty_kw_device = nullptr;
PyObject* empty_kw_dtype = nullptr;
PyObject* empty_kw_requires_grad = nullptr;
PyObject* empty_fresh_key = nullptr;
PyObject* empty_fimpls_key = nullptr;
PyObject* empty_name_key = nullptr;
PyObject* zeros_name_key = nullptr;
PyObject* empty_type_attr = nullptr;
PyObject* empty_index_attr = nullptr;

#if ((defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)) || defined(IS_ACL)
inline bool exact_unicode_eq(PyObject* value, PyObject* interned_key) {
    if (value == interned_key) return true;
    if (!PyUnicode_CheckExact(value) || !interned_key) return false;
    int cmp = PyUnicode_Compare(value, interned_key);
    if (cmp == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    return cmp == 0;
}
int parse_cuda_dev_c(PyObject* dev) {
    const bool is_acl = (accelerator_backend_id() == BackendId::Acl);
    static PyObject* k_cuda = PyUnicode_InternFromString("cuda");
    static PyObject* k_npu = PyUnicode_InternFromString("npu");
    static PyObject* k_acl = PyUnicode_InternFromString("acl");
    if (dev == k_cuda || (is_acl && (dev == k_npu || dev == k_acl))) return -1;
    if (PyUnicode_CheckExact(dev)) {
        Py_ssize_t length;
        const char* s = PyUnicode_AsUTF8AndSize(dev, &length);
        if (!s) { PyErr_Clear(); return -2; }
        if (memchr(s, '\0', length)) return -2;
        if (strcmp(s, "cuda") == 0 || (is_acl && (strcmp(s, "npu") == 0 || strcmp(s, "acl") == 0)))
            return -1;
        const char* p = nullptr;
        if (strncmp(s, "cuda:", 5) == 0) p = s + 5;
        else if (is_acl && strncmp(s, "npu:", 4) == 0) p = s + 4;
        else if (is_acl && strncmp(s, "acl:", 4) == 0) p = s + 4;
        if (p && *p != '\0') {
            char* end = nullptr;
            long v = strtol(p, &end, 10);
            if (end == s + length && v >= 0 && v < 1024) return static_cast<int>(v);
        }
        return -2;
    }
    PyObject* dev_type = PyObject_GetAttr(dev, empty_type_attr);
    if (!dev_type) { PyErr_Clear(); return -2; }
    bool is_cuda = exact_unicode_eq(dev_type, k_cuda)
        || (is_acl && (exact_unicode_eq(dev_type, k_npu) || exact_unicode_eq(dev_type, k_acl)));
    Py_DECREF(dev_type);
    if (!is_cuda) return -2;
    PyObject* idx = PyObject_GetAttr(dev, empty_index_attr);
    if (!idx) { PyErr_Clear(); return -1; }
    int res = -2;
    if (idx == Py_None) res = -1;
    else if (PyLong_CheckExact(idx)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
        if (!overflow && v >= 0 && v < 1024) res = static_cast<int>(v);
    }
    Py_DECREF(idx);
    return res;
}
#endif

PyObject* eager_alloc_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords, bool zero_fill) {
#ifndef IS_ROCM
    maybe_install_eager_mean();
#endif
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if ((defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)) || defined(IS_ACL)
    if (!torch_dispatch_mode_active && n >= 1 && keywords && (!zero_fill || accelerator_backend_id() != BackendId::Rocm)) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(keywords);
        if (nkw >= 1 && nkw <= 3) {
            PyObject* tensor_type = PyTuple_GET_ITEM(state, 1);
            PyObject* factories_dict = PyTuple_GET_ITEM(state, 2);
            PyObject* orig_fresh = PyTuple_GET_ITEM(state, 3);
            PyObject* dtype_cache = PyTuple_GET_ITEM(state, 4);
            PyObject* default_impl = PyTuple_GET_ITEM(state, 5);
            PyObject* ctx_state = PyTuple_GET_ITEM(state, 6);
            PyObject* get_default_dtype = PyTuple_GET_ITEM(state, 7);
            bool fresh_ok = zero_fill || (PyDict_GetItem(factories_dict, empty_fresh_key) == orig_fresh);
            if (fresh_ok) {
                PyObject* dev = nullptr;
                PyObject* req_dtype = nullptr;
                bool ok = true;
                for (Py_ssize_t k = 0; k < nkw; ++k) {
                    PyObject* kw = PyTuple_GET_ITEM(keywords, k);
                    PyObject* val = args[n + k];
                    if (exact_unicode_eq(kw, empty_kw_device)) {
                        dev = val;
                    } else if (exact_unicode_eq(kw, empty_kw_dtype)) {
                        req_dtype = val;
                    } else if (exact_unicode_eq(kw, empty_kw_requires_grad)) {
                        if (val != Py_False) { ok = false; break; }
                    } else {
                        ok = false; break;
                    }
                }
#ifdef IS_ROCM
                // Custom device-like objects may expose live descriptors.
                // Let the ordinary resolver own those calls and diagnostics.
                // The ROCm continuation carries the live namespace dictionary,
                // ordinary getter, and exact frontend types/methods it inlines.
                const bool rocm_state = PyTuple_CheckExact(get_default_dtype)
                    && PyTuple_GET_SIZE(get_default_dtype) == 5;
                static auto* grad_key = PyUnicode_InternFromString("requires_grad_");
                ok = ok && dev && rocm_state && PyType_Check(tensor_type)
                    && _PyType_Lookup(reinterpret_cast<PyTypeObject*>(tensor_type), grad_key)
                        == PyTuple_GET_ITEM(get_default_dtype, 4)
                    && (PyUnicode_CheckExact(dev)
                        || reinterpret_cast<PyObject*>(Py_TYPE(dev)) == PyTuple_GET_ITEM(get_default_dtype, 2));
#endif
                if (ok && dev && dev != Py_None) {
                    int dev_id = parse_cuda_dev_c(dev);
                    if (dev_id >= -1) {
#ifndef IS_ROCM
                        PyObjHolder default_dt_owned;
#endif
                        if (!req_dtype || req_dtype == Py_None) {
#ifdef IS_ROCM
                            if (rocm_state) {
                                // The ordinary getter reads this live install state. A
                                // replaced getter belongs to the Python continuation.
                                static auto* getter_key = PyUnicode_InternFromString("get_default_dtype");
                                static auto* misc_key = PyUnicode_InternFromString("core_misc");
                                auto* root = PyTuple_GET_ITEM(get_default_dtype, 0);
                                if (PyDict_CheckExact(root)
                                        && PyDict_GetItem(root, getter_key) == PyTuple_GET_ITEM(get_default_dtype, 1)) {
                                    auto* misc = PyDict_GetItem(ctx_state, misc_key);
                                    if (misc && PyDict_CheckExact(misc))
                                        req_dtype = PyDict_GetItem(misc, empty_kw_dtype);
                                }
                            }
#else
                            if (get_default_dtype != Py_None) {
                                default_dt_owned.obj = PyObject_CallNoArgs(get_default_dtype);
                                if (!default_dt_owned.obj) return nullptr;
                                req_dtype = default_dt_owned.obj;
                            }
#endif
                        }
                        const char* dt_cstr = nullptr;
                        if (req_dtype && req_dtype != Py_None) {
                            if (PyUnicode_CheckExact(req_dtype)) {
                                Py_ssize_t length;
                                dt_cstr = PyUnicode_AsUTF8AndSize(req_dtype, &length);
                                if (!dt_cstr) return nullptr;
                                if (memchr(dt_cstr, '\0', length)) dt_cstr = nullptr;
                            } else {
                                PyObject* cached = PyDict_GetItem(dtype_cache, req_dtype);
                                if (cached && PyUnicode_CheckExact(cached))
                                    dt_cstr = PyUnicode_AsUTF8(cached);
                            }
                        }
                        if (dt_cstr) {
                            PyObject* fimpls = PyDict_GetItem(ctx_state, empty_fimpls_key);
                            PyObject* name_key = zero_fill ? zeros_name_key : empty_name_key;
                            PyObject* cur_impl_borrowed = nullptr;
                            PyObjHolder cur_impl_owned;
                            if (fimpls) {
                                if (PyDict_CheckExact(fimpls)) {
                                    cur_impl_borrowed = PyDict_GetItem(fimpls, name_key);
                                } else {
                                    cur_impl_owned.obj = PyObject_GetItem(fimpls, name_key);
                                    if (!cur_impl_owned.obj) PyErr_Clear();
                                    cur_impl_borrowed = cur_impl_owned.obj;
                                }
                            }
                            PyObject* expected_func = PyTuple_GET_ITEM(state, 8);
                            PyObject* expected_args = PyTuple_GET_ITEM(state, 9);
                            auto partial_unchanged = [&](PyObject* impl) -> bool {
                                if (expected_func == Py_None || expected_args == Py_None) return false;
                                static PyObject* k_func = PyUnicode_InternFromString("func");
                                static PyObject* k_args = PyUnicode_InternFromString("args");
                                static PyObject* k_kw = PyUnicode_InternFromString("keywords");
                                if (!k_func || !k_args || !k_kw) return false;
                                PyObjHolder cur_func;
                                cur_func.obj = PyObject_GetAttr(impl, k_func);
                                if (!cur_func.obj) { PyErr_Clear(); return false; }
                                if (cur_func.obj != expected_func) return false;
                                PyObjHolder cur_args;
                                cur_args.obj = PyObject_GetAttr(impl, k_args);
                                if (!cur_args.obj) { PyErr_Clear(); return false; }
                                if (cur_args.obj != expected_args) {
                                    if (!PyTuple_CheckExact(cur_args.obj)
                                            || PyTuple_GET_SIZE(cur_args.obj) != PyTuple_GET_SIZE(expected_args))
                                        return false;
                                    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected_args); ++i) {
                                        if (PyTuple_GET_ITEM(cur_args.obj, i) != PyTuple_GET_ITEM(expected_args, i))
                                            return false;
                                    }
                                }
                                PyObjHolder cur_kw;
                                cur_kw.obj = PyObject_GetAttr(impl, k_kw);
                                if (!cur_kw.obj) { PyErr_Clear(); return false; }
                                if (cur_kw.obj != Py_None
                                        && !(PyDict_CheckExact(cur_kw.obj) && PyDict_GET_SIZE(cur_kw.obj) == 0))
                                    return false;
                                return true;
                            };
                            if (cur_impl_borrowed == default_impl && partial_unchanged(cur_impl_borrowed)) {
                                try {
                                    GraphEntryScope entry{true};
                                    PyObject* size_type = nullptr;
#ifdef IS_ROCM
                                    size_type = PyTuple_GET_ITEM(get_default_dtype, 3);
#endif
                                    PyObject* res = accelerator_fast_empty_args(
                                        args, n, dt_cstr, tensor_type, dev_id, zero_fill, size_type);
                                    if (!res) return nullptr;
                                    if (res != Py_None) return res;
                                    Py_DECREF(res);
                                } catch (const std::exception& error) {
                                    if (!PyErr_Occurred())
                                        PyErr_SetString(python_error_class(error), error.what());
                                    return nullptr;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)state; (void)zero_fill;
#endif
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}

PyObject* eager_empty_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return eager_alloc_call(state, args, n, keywords, false);
}

PyObject* eager_zeros_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    return eager_alloc_call(state, args, n, keywords, true);
}

void init_empty_interns() {
    if (!empty_kw_device) {
        empty_kw_device = PyUnicode_InternFromString("device");
        empty_kw_dtype = PyUnicode_InternFromString("dtype");
        empty_kw_requires_grad = PyUnicode_InternFromString("requires_grad");
        empty_fresh_key = PyUnicode_InternFromString("_fresh_cuda_empty");
        empty_fimpls_key = PyUnicode_InternFromString("factory_implementations");
        empty_name_key = PyUnicode_InternFromString("empty");
        zeros_name_key = PyUnicode_InternFromString("zeros");
        empty_type_attr = PyUnicode_InternFromString("type");
        empty_index_attr = PyUnicode_InternFromString("index");
    }
}
void snapshot_partial_metadata(PyObject* impl, PyObjHolder& out_func, PyObjHolder& out_args) {
    PyObjHolder f;
    f.obj = PyObject_GetAttrString(impl, "func");
    if (!f.obj) PyErr_Clear();
    PyObjHolder a;
    a.obj = PyObject_GetAttrString(impl, "args");
    if (!a.obj) PyErr_Clear();
    PyObjHolder kw;
    kw.obj = PyObject_GetAttrString(impl, "keywords");
    if (!kw.obj) PyErr_Clear();
    const bool empty_kw = kw.obj && (kw.obj == Py_None
        || (PyDict_CheckExact(kw.obj) && PyDict_GET_SIZE(kw.obj) == 0));
    if (f.obj && a.obj && PyTuple_CheckExact(a.obj) && empty_kw) {
        out_func.obj = f.release();
        out_args.obj = a.release();
    } else {
        Py_INCREF(Py_None);
        out_func.obj = Py_None;
        Py_INCREF(Py_None);
        out_args.obj = Py_None;
    }
}
#endif
} // namespace

PyObject* make_fast_empty(PyObject* fallback, PyObject* tensor_type,
    PyObject* factories_dict, PyObject* orig_fresh_empty,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state,
    PyObject* get_default_dtype) {
#if PY_VERSION_HEX >= 0x03090000
    init_empty_interns();
    static PyMethodDef empty_method = {
        "empty", reinterpret_cast<PyCFunction>(eager_empty_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* def_dt = get_default_dtype ? get_default_dtype : Py_None;
    PyObjHolder expected_func, expected_args;
    snapshot_partial_metadata(default_impl, expected_func, expected_args);
    PyObjHolder state;
    state.obj = PyTuple_Pack(10, fallback, tensor_type, factories_dict,
        orig_fresh_empty, dtype_cache, default_impl, ctx_state, def_dt,
        expected_func.obj, expected_args.obj);
    if (!state.obj) return nullptr;
    PyObjHolder owner;
    owner.obj = PyObject_GetAttrString(fallback, "__module__");
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&empty_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)factories_dict; (void)orig_fresh_empty;
    (void)dtype_cache; (void)default_impl; (void)ctx_state; (void)get_default_dtype;
    Py_INCREF(fallback);
    return fallback;
#endif
}

#if PY_VERSION_HEX >= 0x03090000
static PyObject* zeros_like_name_key = nullptr;
static PyObject* zeros_like_var_key = nullptr;
static PyObject* zeros_like_is_meta = nullptr;
static PyObject* zeros_like_torch_meta = nullptr;
static PyObject* zeros_like_torch_meta_data = nullptr;

inline void init_zeros_like_interns() {
    init_empty_interns();
    if (!zeros_like_name_key) {
        zeros_like_name_key = PyUnicode_InternFromString("zeros_like");
        zeros_like_var_key = PyUnicode_InternFromString("Var");
        zeros_like_is_meta = PyUnicode_InternFromString("_is_meta");
        zeros_like_torch_meta = PyUnicode_InternFromString("_jittor_torch_meta");
        zeros_like_torch_meta_data = PyUnicode_InternFromString("_jittor_torch_meta_data");
    }
}

static PyObject* eager_zeros_like_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), keywords);
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    if (n == 1 && !keywords) {
        const BackendId accel_backend = accelerator_backend_id();
        if (!keep_graph && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && runtime_use_cuda()
                && is_fast_eager_accel_backend(accel_backend)) {
            PyObject* x = args[0];
            PyObject* tensor_type = PyTuple_GET_ITEM(state, 1);
            PyObject* ns_dict = PyTuple_GET_ITEM(state, 2);
            PyObject* default_impl = PyTuple_GET_ITEM(state, 3);
            PyObject* ctx_state = PyTuple_GET_ITEM(state, 4);
            PyObject* expected_func = PyTuple_GET_ITEM(state, 5);
            PyObject* expected_args = PyTuple_GET_ITEM(state, 6);
            if (reinterpret_cast<PyObject*>(Py_TYPE(x)) == tensor_type
                    && GET_INITED_FLAG(VarHolder, 1, x)
                    && PyDict_CheckExact(ns_dict)
                    && PyDict_GetItem(ns_dict, zeros_like_var_key) == tensor_type) {
                bool meta_blocked = false;
                PyObject** dict_ptr = _PyObject_GetDictPtr(x);
                if (dict_ptr && *dict_ptr && PyDict_CheckExact(*dict_ptr) && PyDict_GET_SIZE(*dict_ptr) > 0) {
                    PyObject* d = *dict_ptr;
                    auto truthy = [&](PyObject* k) -> bool {
                        PyObject* v = PyDict_GetItem(d, k);
                        return v != nullptr && v != Py_None && v != Py_False;
                    };
                    meta_blocked = truthy(zeros_like_is_meta) || truthy(zeros_like_torch_meta)
                        || truthy(zeros_like_torch_meta_data);
                }
                if (!meta_blocked && !has_blocking_torch_wrapper_state(x)) {
                    auto* vh = GET_RAW_PTR(VarHolder, x);
                    Var* xv = vh->var;
                    auto has_canonical_contiguous_strides = [](const Var* v) -> bool {
                        if (!v->is_contiguous()) return false;
                        if (v->storage_strides.size() == 0) return true;
                        const size_t nd = v->shape.size();
                        if (v->storage_strides.size() != nd) return false;
                        int64 expected = 1;
                        for (size_t i = nd; i-- > 0;) {
                            if (v->storage_strides[i] != expected) return false;
                            expected *= v->shape[i];
                        }
                        return true;
                    };
                    if (xv && !xv->is_meta && xv->num > 0
                            && has_canonical_contiguous_strides(xv)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == accel_backend) {
                        int dev_id = xv->device_id;
                        if (dev_id < 0) dev_id = xv->placement.device.index;
                        if (dev_id >= 0 && dev_id < 64) {
                            const NanoString dtype = xv->dtype();
                            const bool dt_ok = (dtype == ns_float32 || dtype == ns_float16
                                || dtype == ns_bfloat16 || dtype == ns_float64
                                || dtype == ns_int64 || dtype == ns_int32
                                || dtype == ns_int16 || dtype == ns_int8
                                || dtype == ns_uint8 || dtype == ns_bool);
                            if (dt_ok) {
                                PyObject* fimpls = PyDict_CheckExact(ctx_state)
                                    ? PyDict_GetItem(ctx_state, empty_fimpls_key) : nullptr;
                                PyObject* cur_impl = nullptr;
                                PyObjHolder cur_owned;
                                if (fimpls) {
                                    if (PyDict_CheckExact(fimpls)) {
                                        cur_impl = PyDict_GetItem(fimpls, zeros_like_name_key);
                                    } else {
                                        cur_owned.obj = PyObject_GetItem(fimpls, zeros_like_name_key);
                                        if (!cur_owned.obj) PyErr_Clear();
                                        cur_impl = cur_owned.obj;
                                    }
                                }
                                bool delegate_ok = (cur_impl == default_impl);
                                if (delegate_ok && expected_func != Py_None && expected_args != Py_None) {
                                    static PyObject* k_func = PyUnicode_InternFromString("func");
                                    static PyObject* k_args = PyUnicode_InternFromString("args");
                                    static PyObject* k_kw = PyUnicode_InternFromString("keywords");
                                    PyObjHolder cf(PyObject_GetAttr(cur_impl, k_func));
                                    PyObjHolder ca(PyObject_GetAttr(cur_impl, k_args));
                                    PyObjHolder ck(PyObject_GetAttr(cur_impl, k_kw));
                                    if (!cf.obj || !ca.obj || !ck.obj) {
                                        PyErr_Clear();
                                        delegate_ok = false;
                                    } else if (cf.obj != expected_func) {
                                        delegate_ok = false;
                                    } else if (ca.obj != expected_args) {
                                        if (!PyTuple_CheckExact(ca.obj)
                                                || PyTuple_GET_SIZE(ca.obj) != PyTuple_GET_SIZE(expected_args)) {
                                            delegate_ok = false;
                                        } else {
                                            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected_args); ++i) {
                                                if (PyTuple_GET_ITEM(ca.obj, i) != PyTuple_GET_ITEM(expected_args, i)) {
                                                    delegate_ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (delegate_ok && ck.obj != Py_None
                                            && !(PyDict_CheckExact(ck.obj) && PyDict_GET_SIZE(ck.obj) == 0)) {
                                        delegate_ok = false;
                                    }
                                }
                                if (delegate_ok) {
                                    try {
                                        auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
                                        // Re-read holder var and copy shape by value after delegate checks;
                                        // acquire executor ownership non-blockingly so the GIL is never dropped.
                                        Var* xv_now = vh->var;
                                        int dev_now = (xv_now && xv_now->device_id >= 0)
                                            ? xv_now->device_id
                                            : (xv_now ? xv_now->placement.device.index : -1);
                                        if (xv_now && !xv_now->is_meta && xv_now->num > 0
                                                && has_canonical_contiguous_strides(xv_now)
                                                && xv_now->placement.explicit_backend
                                                && xv_now->placement.device.backend == accel_backend
                                                && xv_now->dtype() == dtype
                                                && dev_now == dev_id) {
                                            const NanoVector shape = xv_now->shape;
                                            const bool is_scalar = (shape.size() == 0);
                                            VarPtr out;
                                            bool launched = false;
                                            {
                                                struct TryZerosLikeScope {
                                                    PrimaryCtxVerifiedScope primary_ctx_scope;
                                                    TryExecutorEntryScope try_entry;
                                                    std::unique_ptr<ExecutorEntryScope> slow_entry;
                                                    ScopedDeviceSwitchGuard device_guard;
                                                    DirectLaunchScope launch_guard;
                                                    LaunchErrorScope error_scope;
                                                    bool acquired = false;
                                                    explicit TryZerosLikeScope(int d, BackendId b)
                                                        : primary_ctx_scope(
#if defined(IS_CUDA) && !defined(IS_COREX)
                                                              (b == BackendId::Cuda) ? d : -1
#else
                                                              -1
#endif
                                                          ),
                                                          error_scope({b, d}) {
                                                        if (!PREDICT_BRANCH_NOT_TAKEN(!(try_entry.owns && d == current_device()
                                                                && backend_compute_stream_owned_here()))) {
                                                            launch_guard.begin_compute({b, d}, false);
                                                            acquired = true;
                                                            return;
                                                        }
                                                        if (!try_entry.owns) {
                                                            slow_entry.reset(new ExecutorEntryScope(ExecutorEntryScope::NonBlocking{}));
                                                            if (!slow_entry->entered) {
                                                                slow_entry.reset();
                                                                return;
                                                            }
                                                        }
                                                        device_guard.switch_to(d, current_device());
                                                        launch_guard.begin_compute({b, d}, true);
                                                        acquired = true;
                                                    }
                                                };
                                                TryZerosLikeScope scope(dev_id, accel_backend);
                                                if (scope.acquired) {
                                                    out = alloc_cuda_var(shape, dtype, dev_id, is_scalar);
                                                    StepTraceDirectOpScope trace("cuda_fast_zeros", dev_id, out->size);
#if defined(IS_CUDA) && !defined(IS_COREX)
                                                    if (accel_backend == BackendId::Cuda) {
                                                        cuda_fill_bytes(out->mem_ptr, Device{BackendId::Cuda, dev_id}, 0, out->size);
                                                        scope.launch_guard.complete();
                                                        launched = true;
                                                    }
#endif
#ifdef IS_ACL
                                                    if (accel_backend == BackendId::Acl) {
                                                        if (acl_eager_memset_zero(out->mem_ptr, static_cast<size_t>(out->size), dev_id)) {
                                                            scope.launch_guard.complete();
                                                            launched = true;
                                                        }
                                                    }
#endif
                                                }
                                            }
                                            if (launched) {
                                                PyObjHolder result(make_py_var_typed(type, std::move(out), false));
                                                if (!result.obj) return nullptr;
                                                static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
                                                if (PyObject_SetAttr(result.obj, k_ext_mutable, Py_True) < 0) return nullptr;
                                                return result.release();
                                            }
                                        }
                                    } catch (const std::exception& error) {
                                        if (!PyErr_Occurred())
                                            PyErr_SetString(python_error_class(error), error.what());
                                        return nullptr;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)state;
#endif
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), keywords);
}
#endif

PyObject* make_fast_zeros_like(PyObject* fallback, PyObject* tensor_type,
    PyObject* namespace_dict, PyObject* default_impl, PyObject* ctx_state) {
#if PY_VERSION_HEX >= 0x03090000
    init_zeros_like_interns();
    static PyMethodDef zeros_like_method = {
        "zeros_like", reinterpret_cast<PyCFunction>(eager_zeros_like_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObjHolder expected_func, expected_args;
    snapshot_partial_metadata(default_impl, expected_func, expected_args);
    PyObjHolder state(PyTuple_Pack(7, fallback, tensor_type, namespace_dict,
        default_impl, ctx_state, expected_func.obj, expected_args.obj));
    if (!state.obj) return nullptr;
    PyObjHolder owner(PyObject_GetAttrString(fallback, "__module__"));
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&zeros_like_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)namespace_dict; (void)default_impl; (void)ctx_state;
    Py_INCREF(fallback);
    return fallback;
#endif
}

PyObject* make_fast_zeros(PyObject* fallback, PyObject* tensor_type,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state,
    PyObject* get_default_dtype) {
#if PY_VERSION_HEX >= 0x03090000
    init_empty_interns();
    static PyMethodDef zeros_method = {
        "zeros", reinterpret_cast<PyCFunction>(eager_zeros_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* def_dt = get_default_dtype ? get_default_dtype : Py_None;
    PyObjHolder expected_func, expected_args;
    snapshot_partial_metadata(default_impl, expected_func, expected_args);
    PyObjHolder state;
    state.obj = PyTuple_Pack(10, fallback, tensor_type, Py_None,
        Py_None, dtype_cache, default_impl, ctx_state, def_dt,
        expected_func.obj, expected_args.obj);
    if (!state.obj) return nullptr;
    PyObjHolder owner;
    owner.obj = PyObject_GetAttrString(fallback, "__module__");
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&zeros_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)dtype_cache; (void)default_impl; (void)ctx_state; (void)get_default_dtype;
    Py_INCREF(fallback);
    return fallback;
#endif
}


} // namespace jittor
