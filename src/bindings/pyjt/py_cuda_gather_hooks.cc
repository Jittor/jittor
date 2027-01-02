// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_cuda_gather_hooks.h"
#include "bindings/pyjt/fast/py_fast_gather_dispatch.h"
#include "mem/allocator/sfrl_allocator.h"
#include "ops/backend_dispatch.h"
#include <memory>

namespace jittor {

std::atomic<const CudaGatherBridgeHooks*> g_cuda_gather_bridge_hooks{nullptr};

void register_cuda_gather_bridge_hooks(const CudaGatherBridgeHooks* hooks) {
    g_cuda_gather_bridge_hooks.store(hooks, std::memory_order_release);
}

PyObject* cuda_direct_launch_guard() {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->direct_launch_guard) {
        return h->direct_launch_guard();
    }
    PyErr_SetString(PyExc_RuntimeError, "CUDA direct launch guard is unavailable");
    return nullptr;
}

uint64 fast_cublas_eager_cached_handle_count() {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    return (h && h->cublas_eager_cached_handle_count)
        ? h->cublas_eager_cached_handle_count() : 0;
}

void cuda_record_var_stream(VarHolder* holder, uint64 stream_handle) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->record_var_stream) {
        h->record_var_stream(holder, stream_handle);
        return;
    }
    if (!holder || !holder->var) return;
    Var* v = holder->var;
    if (!v->is_finished()) {
        if (v->placement.explicit_backend
                && (v->placement.device.backend == BackendId::Cpu
                    || v->placement.device.backend != accelerator_backend_id()))
            return;
        holder->sync(false, false);
        v = holder->var;
        if (!v || !v->is_finished()) return;
    }
    if (!v->allocator || !v->allocator->is_cuda()) return;
    sfrl_record_block_stream(v->allocator, v->allocation, stream_handle);
}

uint64 cuda_fast_slice_write_vec16_count() {
    const auto* h = lookup_cuda_eager_adamw_hooks();
    return (h && h->slice_write_vec16_count) ? h->slice_write_vec16_count() : 0;
}

int cuda_fast_ops_test_scratch_wait_event_count_py() {
    const auto* h = lookup_cuda_eager_adamw_hooks();
    return (h && h->scratch_wait_event_count) ? h->scratch_wait_event_count() : 0;
}

PyObject* sfrl_cached_block_owner_tag_py(int device, uint64 ptr) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->sfrl_cached_block_owner_tag) {
        return h->sfrl_cached_block_owner_tag(device, ptr);
    }
    uint64 tag = 0;
    if (!sfrl_cached_block_owner_tag(device, ptr, tag)) {
        Py_RETURN_NONE;
    }
    return PyLong_FromUnsignedLongLong(tag);
}

namespace compat_fast_detail {

void run_cat_pair(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_cat_pair) h->run_cat_pair(inputs, out, kernel);
}

void run_eager_binary(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_binary) h->run_eager_binary(inputs, out, kernel);
}

void run_eager_silu_mul(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_silu_mul) h->run_eager_silu_mul(inputs, out, kernel);
}

void run_eager_gelu(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_gelu) h->run_eager_gelu(inputs, out, kernel);
}

void run_eager_layer_norm(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_layer_norm) h->run_eager_layer_norm(inputs, out, kernel);
}

void run_eager_row_product(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_row_product) h->run_eager_row_product(inputs, out, kernel);
}

void run_eager_gemv_16f(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_gemv_16f) h->run_eager_gemv_16f(inputs, out, kernel);
}

void run_eager_gemv_16f_bias(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_gemv_16f_bias) h->run_eager_gemv_16f_bias(inputs, out, kernel);
}

void run_eager_sgemm_nt(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_sgemm_nt) h->run_eager_sgemm_nt(inputs, out, kernel);
}

void run_eager_gather_rows_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_gather_rows_2d_f32) h->run_eager_gather_rows_2d_f32(inputs, out, kernel);
}

void run_eager_gather_pairs_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const auto* h = lookup_cuda_gather_bridge_hooks();
    if (h && h->run_eager_gather_pairs_2d_f32) h->run_eager_gather_pairs_2d_f32(inputs, out, kernel);
}

} // namespace compat_fast_detail

namespace {

PyObject* gather_bindings = nullptr;
PyObject* gather_getitem_owner = nullptr;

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

    static auto make_gather_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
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
