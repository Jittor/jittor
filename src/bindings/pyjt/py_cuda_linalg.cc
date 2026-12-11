// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_cuda_linalg.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_obj_holder.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/tensor_placement.h"

namespace jittor {

extern PyHeapTypeObject PyjtVarHolder;
DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace {

inline PyObject* none_obj() {
    Py_INCREF(Py_None);
    return Py_None;
}

#if defined(IS_CUDA) && !defined(IS_COREX)

inline bool can_cuda_linalg_var(PyObject* obj, Var*& out_var, int& dev_id) {
    if (keep_graph || graph_capture_active() || state_capture_active() || amp_reg != 0
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (!compat_fast_detail::is_plain_frontend_var(obj)
            || compat_fast_detail::has_blocking_torch_wrapper_state(obj))
        return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (!v || v->flag(VarFlags::_execution_failed)) return false;
    if (vh->view) {
        if (v->storage_offset_bytes != 0) return false;
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (!runtime_flag_no_grad() && vh->get_requires_grad())
        return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda())
        return false;
    if (!v->is_contiguous() || v->device_id < 0 || v->num <= 0)
        return false;
    out_var = v;
    dev_id = v->device_id;
    return true;
}

struct LinalgCudaLaunchScope {
    ExecutorEntryScope entry;
    int dev_id;
    int restore_dev = -1;
    explicit LinalgCudaLaunchScope(int d) : dev_id(d) {
        int cur = current_device();
        if (d != cur) {
            restore_dev = cur;
            set_current_device(d);
        }
        backend_compute_stream_acquire();
    }
    ~LinalgCudaLaunchScope() {
        if (dev_id >= 0 && dev_id < 64) {
            try { backend_compute_stream_release(1ull << dev_id); } catch (...) {}
        }
        if (restore_dev >= 0) {
            try { set_current_device(restore_dev); } catch (...) {}
        }
    }
};

inline VarPtr alloc_cuda_linalg_var(
    const NanoVector& shape, NanoString dtype, int dev_id, bool is_scalar = false
) {
    Device dev{BackendId::Cuda, dev_id};
    Var* v = new Var(shape, dtype, dev, is_scalar);
    v->liveness.forward.own();
    v->liveness.backward.own();
    v->liveness.pending.own();
    VarPtr vp;
    vp.ptr = v;
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    vp->mem_ptr = buf.ptr;
    vp->allocator = buf.allocator;
    vp->allocation = buf.allocation;
    buf.ptr = nullptr;
    buf.allocator = nullptr;
    buf.allocation = 0;
    return vp;
}

inline PyObject* wrap_cuda_linalg_var(PyObject* like, VarPtr&& vp) {
    PyObjHolder type_ref(fast_wrap_plain_frontend_type(like));
    auto* vh_type = reinterpret_cast<PyTypeObject*>(type_ref.obj);
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(std::move(vp));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    bind_python_tensor_owner(obj.obj);
    return obj.release();
}

[[noreturn]] inline void throw_linalg_error(const char* msg, int rc, int64 batch) {
    if (batch > 1) {
        int bad = -1 - rc;
        throw UserLinAlgError(
            string(msg) + " (matrix " + std::to_string(bad) + " of the batch)");
    }
    throw UserLinAlgError(msg);
}

#endif

} // namespace

void cuda_eager_set_lib_path(int kind, const string& path) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    cuda_fast_set_lib_path(kind, path.c_str());
#else
    (void)kind;
    (void)path;
#endif
}

PyObject* cuda_eager_solve_f32(PyObject* A, PyObject* B, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_a = -1, dev_b = -1;
    if (!can_cuda_linalg_var(A, av, dev_a) || !can_cuda_linalg_var(B, bv, dev_b)) return none_obj();
    if (dev_a != dev_b || av->dtype() != ns_float32 || bv->dtype() != ns_float32) return none_obj();
    int andim = (int)av->shape.size();
    int bndim = (int)bv->shape.size();
    if (andim < 2) return none_obj();
    int64 N = av->shape[andim - 1];
    if (av->shape[andim - 2] != N || N <= 0) return none_obj();
    bool vec_rhs = (bndim == andim - 1);
    if (!vec_rhs && bndim != andim) return none_obj();
    int64 batch = 1;
    for (int i = 0; i < andim - 2; ++i) {
        if (av->shape[i] != bv->shape[i]) return none_obj();
        batch *= av->shape[i];
    }
    if (batch <= 0 || bv->shape[andim - 2] != N) return none_obj();
    int64 K = vec_rhs ? 1 : bv->shape[andim - 1];
    if (K <= 0) return none_obj();
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out = alloc_cuda_linalg_var(bv->shape, ns_float32, dev_a);
    int rc = cuda_fast_solve_batched_f32(
        dev_a, static_cast<const float*>(av->mem_ptr),
        static_cast<const float*>(bv->mem_ptr),
        static_cast<float*>(out->mem_ptr), batch, N, K);
    if (rc < 0) throw_linalg_error("Singular matrix", rc, batch);
    if (rc == 0) return none_obj();
    if (enable_grad_out) out->flags.set(NodeFlags::_stop_grad, 0);
    return wrap_cuda_linalg_var(B, std::move(out));
#else
    (void)A; (void)B; (void)enable_grad_out;
    return none_obj();
#endif
}

PyObject* cuda_eager_inv_f32(PyObject* A, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    int dev_a = -1;
    if (!can_cuda_linalg_var(A, av, dev_a)) return none_obj();
    if (av->dtype() != ns_float32) return none_obj();
    int nd = (int)av->shape.size();
    if (nd < 2) return none_obj();
    int64 N = av->shape[nd - 1];
    if (av->shape[nd - 2] != N || N <= 0) return none_obj();
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) batch *= av->shape[i];
    if (batch <= 0) return none_obj();
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out = alloc_cuda_linalg_var(av->shape, ns_float32, dev_a);
    int rc = cuda_fast_inv_batched_f32(
        dev_a, static_cast<const float*>(av->mem_ptr),
        static_cast<float*>(out->mem_ptr), batch, N);
    if (rc < 0) throw_linalg_error("Singular matrix", rc, batch);
    if (rc == 0) return none_obj();
    if (enable_grad_out) out->flags.set(NodeFlags::_stop_grad, 0);
    return wrap_cuda_linalg_var(A, std::move(out));
#else
    (void)A; (void)enable_grad_out;
    return none_obj();
#endif
}

PyObject* cuda_eager_det_f32(PyObject* A, bool keep_2d_unit, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    int dev_a = -1;
    if (!can_cuda_linalg_var(A, av, dev_a)) return none_obj();
    if (av->dtype() != ns_float32) return none_obj();
    int nd = (int)av->shape.size();
    if (nd < 2) return none_obj();
    int64 N = av->shape[nd - 1];
    if (av->shape[nd - 2] != N || N <= 0) return none_obj();
    NanoVector out_shape;
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) {
        out_shape.push_back(av->shape[i]);
        batch *= av->shape[i];
    }
    if (batch <= 0) return none_obj();
    bool is_scalar = (!keep_2d_unit && nd == 2);
    if (keep_2d_unit && nd == 2) out_shape.push_back(1);
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out = alloc_cuda_linalg_var(out_shape, ns_float32, dev_a, is_scalar);
    if (!cuda_fast_det_slogdet_batched_f32(
            dev_a, static_cast<const float*>(av->mem_ptr),
            static_cast<float*>(out->mem_ptr), nullptr, nullptr, batch, N))
        return none_obj();
    if (enable_grad_out) out->flags.set(NodeFlags::_stop_grad, 0);
    return wrap_cuda_linalg_var(A, std::move(out));
#else
    (void)A; (void)keep_2d_unit; (void)enable_grad_out;
    return none_obj();
#endif
}

PyObject* cuda_eager_slogdet_f32(PyObject* A, bool keep_2d_unit, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    int dev_a = -1;
    if (!can_cuda_linalg_var(A, av, dev_a)) return none_obj();
    if (av->dtype() != ns_float32) return none_obj();
    int nd = (int)av->shape.size();
    if (nd < 2) return none_obj();
    int64 N = av->shape[nd - 1];
    if (av->shape[nd - 2] != N || N <= 0) return none_obj();
    NanoVector out_shape;
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) {
        out_shape.push_back(av->shape[i]);
        batch *= av->shape[i];
    }
    if (batch <= 0) return none_obj();
    bool is_scalar = (!keep_2d_unit && nd == 2);
    if (keep_2d_unit && nd == 2) out_shape.push_back(1);
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out_sign = alloc_cuda_linalg_var(out_shape, ns_float32, dev_a, is_scalar);
    VarPtr out_logabs = alloc_cuda_linalg_var(out_shape, ns_float32, dev_a, is_scalar);
    if (!cuda_fast_det_slogdet_batched_f32(
            dev_a, static_cast<const float*>(av->mem_ptr),
            nullptr,
            static_cast<float*>(out_sign->mem_ptr),
            static_cast<float*>(out_logabs->mem_ptr), batch, N))
        return none_obj();
    if (enable_grad_out) {
        out_sign->flags.set(NodeFlags::_stop_grad, 0);
        out_logabs->flags.set(NodeFlags::_stop_grad, 0);
    }
    PyObjHolder py_s(wrap_cuda_linalg_var(A, std::move(out_sign)));
    if (!py_s.obj) return nullptr;
    PyObjHolder py_l(wrap_cuda_linalg_var(A, std::move(out_logabs)));
    if (!py_l.obj) return nullptr;
    PyObject* tup = PyTuple_New(2);
    if (!tup) return nullptr;
    PyTuple_SET_ITEM(tup, 0, py_s.release());
    PyTuple_SET_ITEM(tup, 1, py_l.release());
    return tup;
#else
    (void)A; (void)keep_2d_unit; (void)enable_grad_out;
    return none_obj();
#endif
}

PyObject* cuda_eager_cholesky_f32(PyObject* A, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    int dev_a = -1;
    if (!can_cuda_linalg_var(A, av, dev_a)) return none_obj();
    if (av->dtype() != ns_float32) return none_obj();
    int nd = (int)av->shape.size();
    if (nd < 2) return none_obj();
    int64 N = av->shape[nd - 1];
    if (av->shape[nd - 2] != N || N <= 0) return none_obj();
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) batch *= av->shape[i];
    if (batch <= 0) return none_obj();
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out = alloc_cuda_linalg_var(av->shape, ns_float32, dev_a);
    int rc = cuda_fast_cholesky_batched_f32(
        dev_a, static_cast<const float*>(av->mem_ptr),
        static_cast<float*>(out->mem_ptr), batch, N);
    if (rc < 0) throw_linalg_error("Matrix is not positive definite", rc, batch);
    if (rc == 0) return none_obj();
    if (enable_grad_out) out->flags.set(NodeFlags::_stop_grad, 0);
    return wrap_cuda_linalg_var(A, std::move(out));
#else
    (void)A; (void)enable_grad_out;
    return none_obj();
#endif
}

PyObject* cuda_eager_qr_f32(PyObject* A, int mode_id, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (mode_id < 0 || mode_id > 2) return none_obj();
    Var* av = nullptr;
    int dev_a = -1;
    if (!can_cuda_linalg_var(A, av, dev_a)) return none_obj();
    if (av->dtype() != ns_float32) return none_obj();
    int nd = (int)av->shape.size();
    if (nd < 2) return none_obj();
    int64 M = av->shape[nd - 2];
    int64 N = av->shape[nd - 1];
    if (M <= 0 || N <= 0) return none_obj();
    int64 K = (M < N) ? M : N;
    int64 q_cols = (mode_id == 1) ? M : K;
    int64 r_rows = (mode_id == 1) ? M : K;
    NanoVector q_shape, r_shape;
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) {
        int64 d = av->shape[i];
        batch *= d;
        q_shape.push_back(d);
        r_shape.push_back(d);
    }
    if (batch <= 0) return none_obj();
    q_shape.push_back(M); q_shape.push_back(q_cols);
    r_shape.push_back(r_rows); r_shape.push_back(N);
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out_r = alloc_cuda_linalg_var(r_shape, ns_float32, dev_a);
    if (mode_id == 2) {
        if (!cuda_fast_qr_batched_f32(
                dev_a, static_cast<const float*>(av->mem_ptr),
                nullptr, static_cast<float*>(out_r->mem_ptr), batch, M, N, 2))
            return none_obj();
        if (enable_grad_out) out_r->flags.set(NodeFlags::_stop_grad, 0);
        PyObjHolder py_r(wrap_cuda_linalg_var(A, std::move(out_r)));
        if (!py_r.obj) return nullptr;
        PyObject* tup = PyTuple_New(2);
        if (!tup) return nullptr;
        Py_INCREF(Py_None);
        PyTuple_SET_ITEM(tup, 0, Py_None);
        PyTuple_SET_ITEM(tup, 1, py_r.release());
        return tup;
    }
    VarPtr out_q = alloc_cuda_linalg_var(q_shape, ns_float32, dev_a);
    if (!cuda_fast_qr_batched_f32(
            dev_a, static_cast<const float*>(av->mem_ptr),
            static_cast<float*>(out_q->mem_ptr),
            static_cast<float*>(out_r->mem_ptr), batch, M, N, mode_id))
        return none_obj();
    if (enable_grad_out) {
        out_q->flags.set(NodeFlags::_stop_grad, 0);
        out_r->flags.set(NodeFlags::_stop_grad, 0);
    }
    PyObjHolder py_q(wrap_cuda_linalg_var(A, std::move(out_q)));
    if (!py_q.obj) return nullptr;
    PyObjHolder py_r(wrap_cuda_linalg_var(A, std::move(out_r)));
    if (!py_r.obj) return nullptr;
    PyObject* tup = PyTuple_New(2);
    if (!tup) return nullptr;
    PyTuple_SET_ITEM(tup, 0, py_q.release());
    PyTuple_SET_ITEM(tup, 1, py_r.release());
    return tup;
#else
    (void)A; (void)mode_id; (void)enable_grad_out;
    return none_obj();
#endif
}

PyObject* cuda_eager_svd_f32(PyObject* A, bool enable_grad_out) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    int dev_a = -1;
    if (!can_cuda_linalg_var(A, av, dev_a)) return none_obj();
    if (av->dtype() != ns_float32) return none_obj();
    int nd = (int)av->shape.size();
    if (nd < 2) return none_obj();
    int64 M = av->shape[nd - 2];
    int64 N = av->shape[nd - 1];
    if (M <= 0 || N <= 0) return none_obj();
    int64 K = (M < N) ? M : N;
    NanoVector u_shape, s_shape, vh_shape;
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) {
        int64 d = av->shape[i];
        batch *= d;
        u_shape.push_back(d);
        s_shape.push_back(d);
        vh_shape.push_back(d);
    }
    if (batch <= 0) return none_obj();
    u_shape.push_back(M); u_shape.push_back(K);
    s_shape.push_back(K);
    vh_shape.push_back(K); vh_shape.push_back(N);
    LinalgCudaLaunchScope launch(dev_a);
    VarPtr out_u = alloc_cuda_linalg_var(u_shape, ns_float32, dev_a);
    VarPtr out_s = alloc_cuda_linalg_var(s_shape, ns_float32, dev_a);
    VarPtr out_vh = alloc_cuda_linalg_var(vh_shape, ns_float32, dev_a);
    int rc = cuda_fast_svd_batched_f32(
            dev_a, static_cast<const float*>(av->mem_ptr),
            static_cast<float*>(out_u->mem_ptr),
            static_cast<float*>(out_s->mem_ptr),
            static_cast<float*>(out_vh->mem_ptr), batch, M, N);
    if (rc < 0) throw_linalg_error("svd failed to converge or input contains non-finite values", rc, batch);
    if (rc == 0) return none_obj();
    if (enable_grad_out) {
        out_u->flags.set(NodeFlags::_stop_grad, 0);
        out_s->flags.set(NodeFlags::_stop_grad, 0);
        out_vh->flags.set(NodeFlags::_stop_grad, 0);
    }
    PyObjHolder py_u(wrap_cuda_linalg_var(A, std::move(out_u)));
    if (!py_u.obj) return nullptr;
    PyObjHolder py_s(wrap_cuda_linalg_var(A, std::move(out_s)));
    if (!py_s.obj) return nullptr;
    PyObjHolder py_vh(wrap_cuda_linalg_var(A, std::move(out_vh)));
    if (!py_vh.obj) return nullptr;
    PyObject* tup = PyTuple_New(3);
    if (!tup) return nullptr;
    PyTuple_SET_ITEM(tup, 0, py_u.release());
    PyTuple_SET_ITEM(tup, 1, py_s.release());
    PyTuple_SET_ITEM(tup, 2, py_vh.release());
    return tup;
#else
    (void)A; (void)enable_grad_out;
    return none_obj();
#endif
}

} // namespace jittor
