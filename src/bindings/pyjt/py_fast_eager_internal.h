// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
namespace compat_fast_detail {

enum BinaryCode {
    B_ADD = 0,
    B_RADD = 1,
    B_SUB = 2,
    B_RSUB = 3,
    B_MUL = 4,
    B_RMUL = 5,
    B_TRUEDIV = 6,
    B_RTRUEDIV = 7,
    B_MOD = 8,
    B_COUNT = 9
};

template <typename Fn>
constexpr PyCFunction as_pycfunc(Fn fn) noexcept {
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn));
}

inline void assign_py_ref(PyObject*& slot, PyObject* value) noexcept {
    Py_XINCREF(value);
    PyObject* old = slot;
    slot = value;
    Py_XDECREF(old);
}

inline PyObject* set_py_exception(const std::exception& error) {
    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
    return nullptr;
}

// Mirror PyTensorFrontendScope's float32 precision policy on `no_outer_placement`
// fast binary shortcuts so ops carry matching Float32PrecisionPolicy in `count_fuse`.
struct FrontendPrecisionGuard {
    Float32PrecisionPolicy previous;
    bool active = false;
    explicit FrontendPrecisionGuard(PyTypeObject* type) {
        previous = current_float32_precision_policy();
        if (previous.matmul >= 0) return;
        int matmul = 0, cudnn = 0;
        if (frontend_precision_tiers(reinterpret_cast<PyObject*>(type), matmul, cudnn)) {
            set_float32_precision_policy({matmul, cudnn});
            active = true;
        }
    }
    ~FrontendPrecisionGuard() {
        if (active) set_float32_precision_policy(previous);
    }
    FrontendPrecisionGuard(const FrontendPrecisionGuard&) = delete;
    FrontendPrecisionGuard& operator=(const FrontendPrecisionGuard&) = delete;
};

inline bool is_plain_frontend_obj(PyObject* obj, PyObject* tensor_type, PyObject* param_type) {
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == reinterpret_cast<PyTypeObject*>(tensor_type)
        || (param_type && param_type != Py_None && tp == reinterpret_cast<PyTypeObject*>(param_type));
}

inline PyObject* call_method_fallback(PyObject* fn, PyObject* self,
                                      PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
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
    return PyObject_Vectorcall(fn, argv, static_cast<size_t>(n + 1), kwnames);
}

inline bool eager_cuda_arithmetic(PyObject* autocast_order, uint64 thread) {
    return runtime_flag_no_grad() && !keep_graph && !amp_reg
        && PyThreadState_GetID(PyThreadState_Get()) == thread
        && !PyList_GET_SIZE(autocast_order)
        && accelerator_backend_id() == BackendId::Cuda;
}

inline bool same_accelerator_placement(const Var* a, const Var* b) {
    const auto backend = accelerator_backend_id();
    return a->placement.explicit_backend && b->placement.explicit_backend
        && a->placement.device.backend == backend
        && b->placement.device.backend == backend
        && a->device_id == b->device_id;
}

inline bool has_any_offer(PyObject* tensor, PyObject* const* keys,
                          size_t count, PyObject* ext_mutable_key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    if (!dict || !*dict) return false;
    PyObject* d = *dict;
    Py_ssize_t sz = PyDict_GET_SIZE(d);
    if (sz == 0) return false;
    if (sz == 1 && ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) != nullptr)
        return false;
    for (size_t i = 0; i < count; ++i)
        if (PyDict_GetItem(d, keys[i]) != nullptr) return true;
    return false;
}

bool type_has_no_class_fusion_offers(PyTypeObject* type, unsigned int& cached_version,
                                     PyObject* const* add_offers, PyObject* const* mul_offers,
                                     PyObject* rotate_half_key);

PyObject* eager_rotate_half(PyObject* like, Var* source);

#if PY_VERSION_HEX >= 0x03090000
extern bool eager_reduce_methods_ready;
bool install_eager_tensor_extra_methods(PyObject* tensor_type, PyObject* autocast_order,
                                        uint64 binding_thread);
#endif

} // namespace compat_fast_detail

struct RocmArithHooks {
    void (*bind_neox_rope_cat)(PyObject* source_tuple);
    PyObject* (*try_plain_binary)(
        PyObject* self, PyObject* other, int code,
        PyObject* autocast_order, uint64 binding_thread,
        PyObject* ext_mutable_key, PyObject* rotate_half_key,
        PyObject* const* add_offers, PyObject* const* mul_offers);
    bool (*eager_binary_ready)(
        PyObject* self, PyObject* other,
        PyObject* autocast_order, uint64 binding_thread);
    bool (*check_binary_offers_admitted)(
        PyObject* self, PyObject* other,
        PyObject* rotate_half_key, PyObject* rope_sin_key,
        PyObject* const* add_offers, PyObject* const* mul_offers);
    PyObject* (*try_eager_cat)(
        PyObject* tensors, PyTypeObject* type, int64 axis,
        PyObject* autocast_order, uint64 binding_thread);
    bool (*try_fresh_copy)(PyObject* dst_obj, PyObject* src_obj);
};

EXTERN_LIB void register_rocm_arith_hooks(const RocmArithHooks& hooks) noexcept;
const RocmArithHooks& rocm_arith_hooks() noexcept;

} // namespace jittor
