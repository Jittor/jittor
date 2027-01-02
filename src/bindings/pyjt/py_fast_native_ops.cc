// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_decode_internal.h"
#include "runtime/backend.h"
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif
#include <cstring>

namespace jittor {
using namespace compat_fast_detail;

namespace {
PyObject* nop_autocast_order = nullptr;
uint64 nop_thread_id = 0;

// ---- NativeOperation.__call__ C++ fast dispatcher ----
PyObject* nop_fallback = nullptr;
PyObject* nop_tensor_type = nullptr;
PyObject* nop_param_type = nullptr;
PyObject* nop_cublas_matmul = nullptr;
PyObject* nop_cublas_bmm = nullptr;
PyObject* nop_native_ops = nullptr;
PyObject* nop_kind_key = nullptr;
PyObject* nop_opkey_key = nullptr;
PyObject* nop_fft_fast_key = nullptr;
PyObject* nop_kw_dim = nullptr;
PyObject* nop_kw_chunks = nullptr;
PyObject* nop_kw_split_size = nullptr;

inline void nop_replace_ref(PyObject*& slot, PyObject* val) {
    Py_XINCREF(val);
    Py_XDECREF(slot);
    slot = val;
}

// Kind codes assigned on NativeOperation instances in compat/torch/native_api.py:
//   1 = matmul, 2 = bmm, 3 = mul/multiply, 4 = sub/subtract,
//   5 = chunk, 6 = split, 7 = squeeze, 8 = unsqueeze,
//   9 = transpose, 10 = permute, 11 = reshape, 12 = gather,
//   100 + op_id = eager unary, 200 + op_id = eager binary


PyObject* fast_native_op_call(PyObject* self, PyObject* const* args,
                              Py_ssize_t n, PyObject* kwnames) {
    try {
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    PyObject* kind_obj = (dict && nop_kind_key) ? PyDict_GetItem(dict, nop_kind_key) : nullptr;
    if (!torch_dispatch_mode_active && kind_obj && PyLong_CheckExact(kind_obj)) {
        const long kind = PyLong_AS_LONG(kind_obj);
        PyObject* res = nullptr;
            if (kind == 1 && n == 2 && !kwnames) {
                GraphEntryScope entry{true};
                res = fast_matmul_dispatch(args[0], args[1], false,
                    nop_tensor_type, nop_param_type, nop_autocast_order,
                    nop_thread_id, nop_cublas_matmul, nop_cublas_bmm);
            } else if (kind == 2 && n == 2 && !kwnames) {
                GraphEntryScope entry{true};
                res = fast_matmul_dispatch(args[0], args[1], true,
                    nop_tensor_type, nop_param_type, nop_autocast_order,
                    nop_thread_id, nop_cublas_matmul, nop_cublas_bmm);
            } else if (kind == 3 && n == 2 && !kwnames) {
                res = fast_binary_plain_op(args[0], args[1], 2,
                    nop_tensor_type, nop_param_type, nop_autocast_order, nop_thread_id);
            } else if (kind == 4 && n == 2 && !kwnames) {
                res = fast_binary_plain_op(args[0], args[1], 1,
                    nop_tensor_type, nop_param_type, nop_autocast_order, nop_thread_id);
            } else if (kind == 5 && n >= 1 && n <= 3) {
                PyObject* x_obj = args[0];
                bool has_chunks = (n >= 2);
                bool has_dim = (n >= 3);
                PyObject* chunks_obj = has_chunks ? args[1] : nullptr;
                PyObject* dim_obj = has_dim ? args[2] : nullptr;
                bool ok = true;
                if (kwnames) {
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == nop_kw_dim && !has_dim) { has_dim = true; dim_obj = v; }
                        else if (k == nop_kw_chunks && !has_chunks) { has_chunks = true; chunks_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 chunks = 0, dim = 0;
                if (ok && chunks_obj && exact_int_arg(chunks_obj, chunks)
                        && (!dim_obj || exact_int_arg(dim_obj, dim))) {
                    GraphEntryScope entry{true};
                    res = fast_chunk_impl(x_obj, chunks, dim, nop_tensor_type, nop_param_type);
                }
            } else if (kind == 6 && n >= 1 && n <= 3) {
                PyObject* x_obj = args[0];
                bool has_sz = (n >= 2);
                bool has_dim = (n >= 3);
                PyObject* sz_obj = has_sz ? args[1] : nullptr;
                PyObject* dim_obj = has_dim ? args[2] : nullptr;
                bool ok = true;
                if (kwnames) {
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == nop_kw_dim && !has_dim) { has_dim = true; dim_obj = v; }
                        else if (k == nop_kw_split_size && !has_sz) { has_sz = true; sz_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 dim = 0;
                if (ok && sz_obj && (!dim_obj || exact_int_arg(dim_obj, dim))) {
                    GraphEntryScope entry{true};
                    res = fast_split_impl(x_obj, sz_obj, dim, nop_tensor_type, nop_param_type);
                }
            } else if (kind == 7 && !kwnames && (n == 1 || n == 2)
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                GraphEntryScope entry{true};
                res = fast_squeeze_opt(args[0], n == 2 ? args[1] : Py_None);
            } else if (kind == 8 && !kwnames && n == 2
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                int64 d = 0;
                if (exact_int_arg(args[1], d)) {
                    GraphEntryScope entry{true};
                    res = fast_unsqueeze_int(args[0], d);
                }
            } else if (kind == 9 && !kwnames && n == 3
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                int64 d0 = 0, d1 = 0;
                if (exact_int_arg(args[1], d0) && exact_int_arg(args[2], d1)) {
                    GraphEntryScope entry{true};
                    res = fast_transpose_two_ints(args[0], d0, d1);
                }
            } else if (kind == 10 && !kwnames && n >= 2
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                GraphEntryScope entry{true};
                res = fast_permute_from_vec(args[0], args + 1, n - 1);
            } else if (kind == 11 && !kwnames && n >= 2
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)) {
                GraphEntryScope entry{true};
                res = fast_view_from_vec(args[0], args + 1, n - 1);
#if defined(IS_CUDA) && !defined(IS_COREX)
            } else if (kind == 12 && !kwnames && n == 3
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && accelerator_backend_id() == BackendId::Cuda) {
                res = cuda_decode_ops::fast_torch_gather_cuda(
                    args[0], args[1], args[2], nop_tensor_type, nop_param_type, nop_native_ops);
                if (PyErr_Occurred()) return nullptr;
            } else if ((kind == 13 || kind == 14) && n >= 1
                    && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && accelerator_backend_id() == BackendId::Cuda) {
                PyObject* fft_fn = nop_fft_fast_key ? PyDict_GetItem(dict, nop_fft_fast_key) : nullptr;
                if (fft_fn && fft_fn != Py_None) {
                    Py_INCREF(fft_fn);
                    PyObjHolder fft_fn_hold(fft_fn);
                    res = PyObject_Vectorcall(fft_fn_hold.obj, args, static_cast<size_t>(n), kwnames);
                    if (!res) return nullptr;
                    if (res == Py_None) {
                        Py_DECREF(res);
                        res = nullptr;
                    }
                }
#endif
            } else if (kind >= 100 && kind < 200 && !kwnames && n == 1
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)
                    && (accelerator_backend_id() == BackendId::Cuda
                        || (runtime_flag_no_grad() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl))) {
                PyObject* eager = cuda_eager_unary(args[0], static_cast<int>(kind - 100));
                if (!eager) return nullptr;
                if (eager != Py_None) return eager;
                Py_DECREF(eager);
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (kind == 100 + static_cast<long>(FastUnaryOp::Sigmoid)
                        && accelerator_backend_id() == BackendId::Cuda) {
                    res = cuda_decode_ops::fast_torch_sigmoid_lazy_cuda(
                        args[0], nop_tensor_type, nop_param_type, nop_native_ops);
                    if (PyErr_Occurred()) return nullptr;
                }
#endif
            } else if (kind >= 200 && kind < 300 && !kwnames && n == 2
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)
                    && is_plain_compat_var(args[1], nop_tensor_type, nop_param_type)
                    && (accelerator_backend_id() == BackendId::Cuda
                        || (runtime_flag_no_grad() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl))) {
                PyObject* eager = cuda_eager_binary(args[0], args[1], static_cast<int>(kind - 200));
                if (!eager) return nullptr;
                if (eager != Py_None) return eager;
                Py_DECREF(eager);
            } else if (kind == 0 && !kwnames && (n == 1 || n == 2)
                    && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
                    && nop_autocast_order && PyList_GET_SIZE(nop_autocast_order) == 0
                    && accelerator_backend_id() == BackendId::Cuda
                    && is_plain_compat_var(args[0], nop_tensor_type, nop_param_type)
                    && (n == 1 || is_plain_compat_var(args[1], nop_tensor_type, nop_param_type))) {
                PyObject* opkey = nop_opkey_key ? PyDict_GetItem(dict, nop_opkey_key) : nullptr;
                if (opkey && PyUnicode_CheckExact(opkey)) {
                    const char* kstr = PyUnicode_AsUTF8(opkey);
                    if (!kstr) return nullptr;
                    PyObject* eager = nullptr;
                    const char c0 = kstr[0];
                    if (n == 1) {
                        if (c0 == 'i') {
                            if (std::strcmp(kstr, "isnan") == 0) eager = cuda_eager_predicate(args[0], 0);
                            else if (std::strcmp(kstr, "isinf") == 0) eager = cuda_eager_predicate(args[0], 1);
                            else if (std::strcmp(kstr, "isfinite") == 0) eager = cuda_eager_predicate(args[0], 2);
                        } else if (c0 == 'b' && std::strcmp(kstr, "bitwise_not") == 0) {
                            eager = cuda_eager_bitwise(args[0], Py_None, 5);
                        } else if (c0 == 'l' && std::strcmp(kstr, "logical_not") == 0) {
                            eager = cuda_eager_bitwise(args[0], Py_None, 9);
                        }
                    } else {
                        if (c0 == 'b') {
                            if (std::strcmp(kstr, "bitwise_and") == 0) eager = cuda_eager_bitwise(args[0], args[1], 0);
                            else if (std::strcmp(kstr, "bitwise_or") == 0) eager = cuda_eager_bitwise(args[0], args[1], 1);
                            else if (std::strcmp(kstr, "bitwise_xor") == 0) eager = cuda_eager_bitwise(args[0], args[1], 2);
                        } else if (c0 == 'l') {
                            if (std::strcmp(kstr, "logical_and") == 0) eager = cuda_eager_bitwise(args[0], args[1], 6);
                            else if (std::strcmp(kstr, "logical_or") == 0) eager = cuda_eager_bitwise(args[0], args[1], 7);
                            else if (std::strcmp(kstr, "logical_xor") == 0) eager = cuda_eager_bitwise(args[0], args[1], 8);
                            else if (std::strcmp(kstr, "less") == 0) eager = cuda_eager_compare(args[0], args[1], 2);
                            else if (std::strcmp(kstr, "less_equal") == 0) eager = cuda_eager_compare(args[0], args[1], 3);
                        } else if (c0 == 'g') {
                            if (std::strcmp(kstr, "greater") == 0) eager = cuda_eager_compare(args[0], args[1], 4);
                            else if (std::strcmp(kstr, "greater_equal") == 0) eager = cuda_eager_compare(args[0], args[1], 5);
                        }
                    }
                    if (eager) {
                        if (eager != Py_None) return eager;
                        Py_DECREF(eager);
                    } else if (PyErr_Occurred()) {
                        return nullptr;
                    }
                }
            }
        if (res || PyErr_Occurred()) return res;
    }

    Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
    PyObject* stack_buf[10];
    vector<PyObject*> heap_buf;
    PyObject** argv = stack_buf;
    if (total + 1 > 10) {
        heap_buf.resize(total + 1);
        argv = heap_buf.data();
    }
    argv[0] = self;
    for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
    return PyObject_Vectorcall(nop_fallback, argv, static_cast<size_t>(n + 1), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in NativeOperation call");
        return nullptr;
    }
}


} // namespace

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
namespace compat_fast_detail {
bool eager_16f_autocast_clear() {
    if (amp_reg) return false;
    if (!nop_autocast_order) {
#if PY_VERSION_HEX >= 0x03090000
        return eager_tensor_type == nullptr;
#else
        return true;
#endif
    }
    return PyThreadState_GetID(PyThreadState_Get()) == nop_thread_id
        && PyList_GET_SIZE(nop_autocast_order) == 0;
}
} // namespace compat_fast_detail
#endif

void install_fast_native_ops(PyObject* native_op_cls, PyObject* tensor_type,
                             PyObject* param_type, PyObject* autocast_order,
                             PyObject* cublas_matmul_provider,
                             PyObject* cublas_bmm_provider,
                             PyObject* native_torch_ops) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(native_op_cls)) << "native_op_cls must be a type";
    if (!nop_kind_key) {
        nop_kind_key = PyUnicode_InternFromString("_fast_op_kind");
        nop_opkey_key = PyUnicode_InternFromString("_operation_key");
        nop_fft_fast_key = PyUnicode_InternFromString("_fast_fft_call");
        nop_kw_dim = PyUnicode_InternFromString("dim");
        nop_kw_chunks = PyUnicode_InternFromString("chunks");
        nop_kw_split_size = PyUnicode_InternFromString("split_size_or_sections");
    }
    nop_replace_ref(nop_tensor_type, tensor_type);
    nop_replace_ref(nop_param_type, param_type == Py_None ? nullptr : param_type);
    nop_replace_ref(nop_autocast_order, autocast_order);
    nop_replace_ref(nop_cublas_matmul, cublas_matmul_provider == Py_None ? nullptr : cublas_matmul_provider);
    nop_replace_ref(nop_cublas_bmm, cublas_bmm_provider == Py_None ? nullptr : cublas_bmm_provider);
    nop_replace_ref(nop_native_ops, (!native_torch_ops || native_torch_ops == Py_None) ? nullptr : native_torch_ops);
    nop_thread_id = PyThreadState_GetID(PyThreadState_Get());
    maybe_install_eager_mean();

    static PyMethodDef call_def = {
        "__call__",
        reinterpret_cast<PyCFunction>(fast_native_op_call),
        METH_FASTCALL | METH_KEYWORDS,
        "__call__($self, /, *args, **kwargs)\n--\n\nExecute native operation."
    };
    auto* cls = reinterpret_cast<PyTypeObject*>(native_op_cls);
    PyObject* existing = cls->tp_dict ? PyDict_GetItemString(cls->tp_dict, "__call__") : nullptr;
    if (existing && !(Py_TYPE(existing) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &call_def)) {
        nop_replace_ref(nop_fallback, existing);
        PyObjHolder descr(PyDescr_NewMethod(cls, &call_def));
        if (!descr.obj || PyObject_SetAttrString(native_op_cls, "__call__", descr.obj) < 0)
            return;
    }
#else
    (void)native_op_cls; (void)tensor_type; (void)param_type;
    (void)autocast_order; (void)cublas_matmul_provider; (void)cublas_bmm_provider;
    (void)native_torch_ops;
#endif
}

static int fast_func_traverse(PyObject* self_obj, visitproc visit, void* arg) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    Py_VISIT(fn->fallback);
    Py_VISIT(fn->tensor_type);
    Py_VISIT(fn->param_type);
    Py_VISIT(fn->autocast_order);
    Py_VISIT(fn->extra);
    Py_VISIT(fn->extra2);
    Py_VISIT(fn->extra3);
    Py_VISIT(fn->name);
    Py_VISIT(fn->qualname);
    Py_VISIT(fn->module_name);
    Py_VISIT(fn->doc);
    Py_VISIT(fn->text_signature);
    Py_VISIT(fn->self_obj);
    Py_VISIT(fn->cached_signature);
    return 0;
}

static int fast_func_clear(PyObject* self_obj) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    Py_CLEAR(fn->fallback);
    Py_CLEAR(fn->tensor_type);
    Py_CLEAR(fn->param_type);
    Py_CLEAR(fn->autocast_order);
    Py_CLEAR(fn->extra);
    Py_CLEAR(fn->extra2);
    Py_CLEAR(fn->extra3);
    Py_CLEAR(fn->name);
    Py_CLEAR(fn->qualname);
    Py_CLEAR(fn->module_name);
    Py_CLEAR(fn->doc);
    Py_CLEAR(fn->text_signature);
    Py_CLEAR(fn->self_obj);
    Py_CLEAR(fn->cached_signature);
    return 0;
}

static void fast_func_dealloc(PyObject* self_obj) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    PyObject_GC_UnTrack(self_obj);
    if (fn->weakreflist) PyObject_ClearWeakRefs(self_obj);
    fast_func_clear(self_obj);
    PyObject_GC_Del(self_obj);
}

static PyObject* fast_func_repr(PyObject* self_obj) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    if (!fn->name) {
        return PyUnicode_FromString("<cleared function>");
    }
    if (fn->repr_kind == 1) {
        return PyUnicode_FromFormat("<built-in function %U>", fn->name);
    }
    if (fn->repr_kind == 2) {
        return PyUnicode_FromFormat("<built-in method %U of type object at %p>",
            fn->name, static_cast<void*>(fn));
    }
    return PyUnicode_FromFormat("<function %U at %p>", fn->name, static_cast<void*>(fn));
}

static PyObject* fast_func_get_name(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    PyObject* v = fn->name ? fn->name : Py_None;
    Py_INCREF(v);
    return v;
}

static PyObject* fast_func_get_qualname(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    PyObject* v = fn->qualname ? fn->qualname : Py_None;
    Py_INCREF(v);
    return v;
}

static PyObject* fast_func_get_module(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    PyObject* v = fn->module_name ? fn->module_name : Py_None;
    Py_INCREF(v);
    return v;
}

static PyObject* fast_func_get_doc(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    PyObject* v = fn->doc ? fn->doc : Py_None;
    Py_INCREF(v);
    return v;
}

static PyObject* fast_func_get_text_sig(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    PyObject* v = fn->text_signature ? fn->text_signature : Py_None;
    Py_INCREF(v);
    return v;
}

static PyObject* fast_func_get_signature(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    if (fn->cached_signature) {
        Py_INCREF(fn->cached_signature);
        return fn->cached_signature;
    }
    PyObject* inspect_mod = PyImport_ImportModule("inspect");
    if (!inspect_mod) return nullptr;
    PyObject* sig = nullptr;
    if (fn->text_signature) {
        PyObject* sig_cls = PyObject_GetAttrString(inspect_mod, "Signature");
        PyObject* fromstr = PyObject_GetAttrString(inspect_mod, "_signature_fromstr");
        if (sig_cls && fromstr) {
            sig = PyObject_CallFunctionObjArgs(fromstr, sig_cls, self_obj, fn->text_signature, nullptr);
            if (!sig) PyErr_Clear();
        } else {
            PyErr_Clear();
        }
        Py_XDECREF(fromstr);
        Py_XDECREF(sig_cls);
    }
    if (!sig && fn->fallback) {
        PyObject* sig_fn = PyObject_GetAttrString(inspect_mod, "signature");
        if (sig_fn) {
            sig = PyObject_CallFunctionObjArgs(sig_fn, fn->fallback, nullptr);
            if (!sig) PyErr_Clear();
            Py_DECREF(sig_fn);
        } else {
            PyErr_Clear();
        }
    }
    Py_DECREF(inspect_mod);
    if (!sig) {
        PyErr_SetString(PyExc_AttributeError, "object has no attribute '__signature__'");
        return nullptr;
    }
    fn->cached_signature = sig;
    Py_INCREF(sig);
    return sig;
}

static PyObject* fast_func_get_self(PyObject* self_obj, void*) {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    if (fn->self_obj) {
        Py_INCREF(fn->self_obj);
        return fn->self_obj;
    }
    PyErr_SetString(PyExc_AttributeError, "'function' object has no attribute '__self__'");
    return nullptr;
}

static PyGetSetDef fast_func_getset[] = {
    {"__name__", fast_func_get_name, nullptr, nullptr, nullptr},
    {"__qualname__", fast_func_get_qualname, nullptr, nullptr, nullptr},
    {"__module__", fast_func_get_module, nullptr, nullptr, nullptr},
    {"__doc__", fast_func_get_doc, nullptr, nullptr, nullptr},
    {"__text_signature__", fast_func_get_text_sig, nullptr, nullptr, nullptr},
    {"__signature__", fast_func_get_signature, nullptr, nullptr, nullptr},
    {"__self__", fast_func_get_self, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyTypeObject fast_func_types[2] = {
    {PyVarObject_HEAD_INIT(nullptr, 0)},
    {PyVarObject_HEAD_INIT(nullptr, 0)},
};
static bool fast_func_types_ready = false;

static bool ensure_fast_func_types() {
    if (fast_func_types_ready) return true;
    const char* names[2] = {"function", "builtin_function_or_method"};
    for (int i = 0; i < 2; ++i) {
        auto& t = fast_func_types[i];
        t.tp_name = names[i];
        t.tp_basicsize = sizeof(compat_fast_detail::PyjtFastFuncObject);
        t.tp_itemsize = 0;
        t.tp_dealloc = fast_func_dealloc;
        t.tp_vectorcall_offset = offsetof(compat_fast_detail::PyjtFastFuncObject, vectorcall);
        t.tp_repr = fast_func_repr;
        t.tp_call = PyVectorcall_Call;
        t.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC;
        t.tp_traverse = fast_func_traverse;
        t.tp_clear = fast_func_clear;
        t.tp_weaklistoffset = offsetof(compat_fast_detail::PyjtFastFuncObject, weakreflist);
        t.tp_getset = fast_func_getset;
        if (PyType_Ready(&t) < 0) return false;
    }
    fast_func_types_ready = true;
    return true;
}

namespace compat_fast_detail {

PyObject* lookup_torch_c_nn_module() {
    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return nullptr;
    PyObject* mod = PyDict_GetItemString(mods, "torch._C._nn");
    if (mod && PyModule_Check(mod)) {
        Py_INCREF(mod);
        return mod;
    }
    PyObject* torch_mod = PyDict_GetItemString(mods, "torch");
    if (!torch_mod) return nullptr;
    PyObject* c_mod = PyObject_GetAttrString(torch_mod, "_C");
    if (!c_mod) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* nn_mod = PyObject_GetAttrString(c_mod, "_nn");
    Py_DECREF(c_mod);
    if (!nn_mod) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyModule_Check(nn_mod)) {
        Py_DECREF(nn_mod);
        return nullptr;
    }
    return nn_mod;
}

PyObject* make_fast_func_object(
    vectorcallfunc vectorcall,
    PyObject* fallback,
    PyObject* tensor_type,
    PyObject* param_type,
    PyObject* autocast_order,
    uint64 tid,
    PyObject* extra,
    PyObject* extra2,
    PyObject* extra3,
    const char* name,
    const char* qualname,
    const char* module_name,
    const char* doc,
    const char* text_signature,
    PyObject* self_obj,
    int repr_kind) {
    if (!ensure_fast_func_types()) return nullptr;
    PyTypeObject* tp = &fast_func_types[repr_kind == 0 ? 0 : 1];
    auto* obj = PyObject_GC_New(PyjtFastFuncObject, tp);
    if (!obj) return nullptr;
    obj->vectorcall = vectorcall;
    obj->fallback = nullptr;
    obj->tensor_type = nullptr;
    obj->param_type = nullptr;
    obj->autocast_order = nullptr;
    obj->extra = nullptr;
    obj->extra2 = nullptr;
    obj->extra3 = nullptr;
    obj->name = nullptr;
    obj->qualname = nullptr;
    obj->module_name = nullptr;
    obj->doc = nullptr;
    obj->text_signature = nullptr;
    obj->self_obj = nullptr;
    obj->cached_signature = nullptr;
    obj->weakreflist = nullptr;
    obj->tid = tid;
    obj->repr_kind = repr_kind;
    PyObject_GC_Track(obj);

    obj->fallback = fallback; Py_XINCREF(fallback);
    obj->tensor_type = tensor_type; Py_XINCREF(tensor_type);
    obj->param_type = param_type; Py_XINCREF(param_type);
    obj->autocast_order = autocast_order; Py_XINCREF(autocast_order);
    obj->extra = extra; Py_XINCREF(extra);
    obj->extra2 = extra2; Py_XINCREF(extra2);
    obj->extra3 = extra3; Py_XINCREF(extra3);
    obj->self_obj = self_obj; Py_XINCREF(self_obj);
    obj->name = PyUnicode_FromString(name);
    obj->qualname = PyUnicode_FromString(qualname);
    obj->module_name = PyUnicode_FromString(module_name);
    obj->doc = doc ? PyUnicode_FromString(doc) : nullptr;
    obj->text_signature = text_signature ? PyUnicode_FromString(text_signature) : nullptr;
    if (!obj->name || !obj->qualname || !obj->module_name
            || (doc && !obj->doc) || (text_signature && !obj->text_signature)) {
        Py_DECREF(reinterpret_cast<PyObject*>(obj));
        return nullptr;
    }
    return reinterpret_cast<PyObject*>(obj);
}

} // namespace compat_fast_detail


namespace compat_fast_detail {
bool is_exact_canonical_frontend_var(PyObject* obj) {
    if (!obj) return false;
    PyTypeObject* tp = Py_TYPE(obj);
    const bool canonical = (tp == &PyjtVarHolder.ht_type)
        || (eager_tensor_type && tp == reinterpret_cast<PyTypeObject*>(eager_tensor_type))
        || (eager_param_type && tp == reinterpret_cast<PyTypeObject*>(eager_param_type));
    if (!canonical) return false;
    return GET_INITED_FLAG(VarHolder, 1, obj) != 0;
}
} // namespace compat_fast_detail

} // namespace jittor
