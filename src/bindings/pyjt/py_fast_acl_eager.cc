// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "runtime/backend.h"
#include <cstring>
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif

namespace jittor {
using namespace compat_fast_detail;

#ifdef IS_ACL
bool acl_pending_complex_zero(Var* x) {
    // A real-valued zero test would lose signed zeros or imaginary bits.
    auto* expand = x->input();
    if (!expand || !expand->is_op(op_ids::broadcast_to())
            || expand->_inputs.size() != 1 || op_has_control_deps(expand))
        return false;
    auto* scalar = expand->input(0);
    if (!scalar || scalar->is_finished() || scalar->num != 1
            || scalar->dtype() != ns_complex64 || scalar->size != 8)
        return false;
    auto version = scalar->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    auto* op = scalar->input();
    if (!op || !op->is_op(op_ids::array()) || op_has_control_deps(op))
        return false;
    auto* arr = static_cast<ArrayOp*>(op);
    const uint64_t zero = 0;
    if (!arr->host_value_known() || std::memcmp(arr->ptr<char>(), &zero, sizeof(zero)))
        return false;
    return true;
}
#endif

PyObject* acl_eager_gather_py(PyObject* x_obj, int64 dim, PyObject* idx_obj) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    Var* xv = nullptr;
    Var* iv = nullptr;
    int x_dev = -1, i_dev = -1;
    if (!can_eager_cuda_var(x_obj, xv, x_dev, true)
            || !can_eager_cuda_var(idx_obj, iv, i_dev, false)
            || x_dev != i_dev || x_dev < 0 || x_dev >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv) || !acl_eager_var_placement_ok(iv))
        Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend && !iv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8 || static_cast<int>(iv->shape.size()) != nd) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) Py_RETURN_NONE;
    for (int a = 0; a < nd; ++a) {
        if (a != d && iv->shape[a] > xv->shape[a]) Py_RETURN_NONE;
    }
    if (iv->dtype() != ns_int64 && iv->dtype() != ns_int32) Py_RETURN_NONE;
    if (xv->dtype().is_complex() && (xv->dtype() != ns_complex64 || iv->num > INT64_MAX / 8))
        Py_RETURN_NONE;
    VarPtr out;
    {
        FastEagerCudaScope scope(x_dev, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(iv->shape, xv->dtype(), x_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_gather", x_dev, out->size);
        if (!acl_eager_gather(xv, static_cast<int>(d), iv, out.ptr))
            Py_RETURN_NONE;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)dim; (void)idx_obj;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_topk_py(PyObject* x_obj, int64 k, int64 dim, bool largest, bool sorted) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "tensor.topk", "acl", "jittor.backends.acl.kernels.tensor", "topk_acl",
            "topk_supported");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd || k <= 0 || k > xv->shape[d]) Py_RETURN_NONE;
    NanoVector out_shape;
    for (int i = 0; i < nd; ++i)
        out_shape.push_back(i == d ? k : xv->shape[i]);
    VarPtr out_v, out_i;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out_v = alloc_cuda_var(out_shape, xv->dtype(), dev_id, false);
        out_i = alloc_cuda_var(out_shape, ns_int64, dev_id, false);
        if (keep_implicit) {
            out_v->placement = TensorPlacement{};
            out_i->placement = TensorPlacement{};
        }
        StepTraceDirectOpScope trace("acl_eager_topk", dev_id, out_v->size);
        if (!acl_eager_topk(xv, static_cast<int64_t>(k), static_cast<int>(d),
                            largest, sorted, out_v.ptr, out_i.ptr))
            Py_RETURN_NONE;
    }
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    PyObjHolder v_py(wrap_like(x_obj, new VarHolder(std::move(out_v))));
    if (!v_py.obj) return nullptr;
    PyObjHolder i_py(wrap_like(x_obj, new VarHolder(std::move(out_i))));
    if (!i_py.obj) return nullptr;
    return PyTuple_Pack(2, v_py.obj, i_py.obj);
#else
    (void)x_obj; (void)k; (void)dim; (void)largest; (void)sorted;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_sort_py(PyObject* x_obj, int64 dim, bool descending, bool stable) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) Py_RETURN_NONE;
    VarPtr out_v, out_i;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out_v = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, false);
        out_i = alloc_cuda_var(xv->shape, ns_int64, dev_id, false);
        if (keep_implicit) {
            out_v->placement = TensorPlacement{};
            out_i->placement = TensorPlacement{};
        }
        StepTraceDirectOpScope trace("acl_eager_sort", dev_id, out_v->size);
        if (!acl_eager_sort(xv, static_cast<int>(d), descending, stable,
                            out_v.ptr, out_i.ptr))
            Py_RETURN_NONE;
    }
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    PyObjHolder v_py(wrap_like(x_obj, new VarHolder(std::move(out_v))));
    if (!v_py.obj) return nullptr;
    PyObjHolder i_py(wrap_like(x_obj, new VarHolder(std::move(out_i))));
    if (!i_py.obj) return nullptr;
    return PyTuple_Pack(2, v_py.obj, i_py.obj);
#else
    (void)x_obj; (void)dim; (void)descending; (void)stable;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_group_norm_py(PyObject* x_obj, int64 num_groups,
                                  PyObject* weight_obj, PyObject* bias_obj, double eps) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "nn.group_norm", "acl", "jittor.backends.acl.kernels.normalization",
            "_group_norm_cuda_acl");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    if (xv->shape.size() < 2 || xv->shape.size() > 8 || num_groups <= 0) Py_RETURN_NONE;
    const int64 C = xv->shape[1];
    if (C <= 0 || (C % num_groups) != 0) Py_RETURN_NONE;
    Var* wv = nullptr;
    if (weight_obj != Py_None) {
        if (PyFloat_CheckExact(weight_obj) || PyLong_CheckExact(weight_obj)) {
            double v = PyFloat_AsDouble(weight_obj);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            if (v != 1.0) Py_RETURN_NONE;
        } else {
            int dev_w = -1;
            if (!can_eager_cuda_var(weight_obj, wv, dev_w, true) || dev_w != dev_id
                    || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != C
                    || !acl_eager_var_placement_ok(wv))
                Py_RETURN_NONE;
        }
    }
    Var* bv = nullptr;
    if (bias_obj != Py_None) {
        if (PyFloat_CheckExact(bias_obj) || PyLong_CheckExact(bias_obj)) {
            double v = PyFloat_AsDouble(bias_obj);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            if (v != 0.0) Py_RETURN_NONE;
        } else {
            int dev_b = -1;
            if (!can_eager_cuda_var(bias_obj, bv, dev_b, true) || dev_b != dev_id
                    || bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != C
                    || !acl_eager_var_placement_ok(bv))
                Py_RETURN_NONE;
        }
    }
    const bool keep_implicit = !xv->placement.explicit_backend
        && (!wv || !wv->placement.explicit_backend)
        && (!bv || !bv->placement.explicit_backend);
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_group_norm", dev_id, out->size);
        if (!acl_eager_group_norm(xv, wv, bv, static_cast<int64_t>(num_groups), eps, out.ptr))
            Py_RETURN_NONE;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)num_groups; (void)weight_obj; (void)bias_obj; (void)eps;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_arg_reduce_py(PyObject* x_obj, int64 dim, bool keepdim, bool is_min) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "tensor.arg_reduce", "acl", "jittor.backends.acl.kernels.tensor", "arg_reduce_acl");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x_obj, xv, dev_id, true) || dev_id < 0 || dev_id >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv)) Py_RETURN_NONE;
    const bool keep_implicit = !xv->placement.explicit_backend;
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || nd > 8) Py_RETURN_NONE;
    int64 d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) Py_RETURN_NONE;
    NanoVector out_shape;
    for (int i = 0; i < nd; ++i) {
        if (i == d) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(xv->shape[i]);
        }
    }
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(out_shape, ns_int64, dev_id, out_shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace(is_min ? "acl_eager_argmin" : "acl_eager_argmax",
                                     dev_id, out->size);
        if (!acl_eager_arg_reduce(xv, static_cast<int>(d), keepdim, is_min, out.ptr))
            Py_RETURN_NONE;
    }
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)dim; (void)keepdim; (void)is_min;
    Py_RETURN_NONE;
#endif
}

PyObject* acl_eager_sdpa_py(PyObject* q_obj, PyObject* k_obj, PyObject* v_obj,
                            double scale, bool is_causal) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "nn.scaled_dot_product_attention", "acl",
            "jittor.backends.acl.kernels.ops.flashattention_op",
            "scaled_dot_product_attention_acl");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole) Py_RETURN_NONE;
    Var* qv = nullptr;
    Var* kv = nullptr;
    Var* vv = nullptr;
    int q_dev = -1, k_dev = -1, v_dev = -1;
    if (!can_eager_cuda_var(q_obj, qv, q_dev, true)
            || !can_eager_cuda_var(k_obj, kv, k_dev, true)
            || !can_eager_cuda_var(v_obj, vv, v_dev, true)
            || q_dev != k_dev || q_dev != v_dev || q_dev < 0 || q_dev >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(qv)
            || !acl_eager_var_placement_ok(kv)
            || !acl_eager_var_placement_ok(vv))
        Py_RETURN_NONE;
    const bool keep_implicit = !qv->placement.explicit_backend
        && !kv->placement.explicit_backend
        && !vv->placement.explicit_backend;
    VarPtr out;
    {
        FastEagerCudaScope scope(q_dev, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(qv->shape, qv->dtype(), q_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_sdpa", q_dev, out->size);
        if (!acl_eager_sdpa(qv, kv, vv, scale, is_causal, out.ptr))
            Py_RETURN_NONE;
    }
    return wrap_like(q_obj, new VarHolder(std::move(out)));
#else
    (void)q_obj; (void)k_obj; (void)v_obj; (void)scale; (void)is_causal;
    Py_RETURN_NONE;
#endif
}


PyObject* acl_eager_conv_transpose2d_py(
    PyObject* x_obj, PyObject* w_obj, PyObject* bias_obj,
    int64 sh, int64 sw, int64 ph, int64 pw, int64 oph, int64 opw,
    int64 dh, int64 dw, int64 groups, bool allow_hf32) {
#ifdef IS_ACL
    const BackendId accel_backend = accelerator_backend_id();
    if (!runtime_flag_no_grad() || !eager_16f_autocast_clear() || keep_graph || amp_reg
            || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accel_backend != BackendId::Acl)
        Py_RETURN_NONE;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "conv_transpose2d", "acl",
            "jittor.backends.acl.kernels.neural", "conv_transpose2d_acl",
            "conv_transpose2d_supported");
        cached_epoch = cur_epoch;
    }
    if (!cached_sole || !acl_dispatch_owners_unchanged()) Py_RETURN_NONE;
    if (!is_exact_canonical_frontend_var(x_obj) || !is_exact_canonical_frontend_var(w_obj))
        Py_RETURN_NONE;
    const bool has_bias = (bias_obj != nullptr && bias_obj != Py_None);
    if (has_bias && !is_exact_canonical_frontend_var(bias_obj))
        Py_RETURN_NONE;
    Var* xv = nullptr;
    Var* wv = nullptr;
    Var* bv = nullptr;
    int x_dev = -1, w_dev = -1, b_dev = -1;
    if (!can_eager_cuda_var(x_obj, xv, x_dev, true)
            || !can_eager_cuda_var(w_obj, wv, w_dev, true)
            || x_dev != w_dev || x_dev < 0 || x_dev >= 64)
        Py_RETURN_NONE;
    if (!acl_eager_var_placement_ok(xv) || !acl_eager_var_placement_ok(wv))
        Py_RETURN_NONE;
    if (has_bias) {
        if (!can_eager_cuda_var(bias_obj, bv, b_dev, true)
                || b_dev != x_dev || !acl_eager_var_placement_ok(bv))
            Py_RETURN_NONE;
    }
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt || (bv && bv->dtype() != dt)) Py_RETURN_NONE;
    if (dt != ns_float16 && dt != ns_float32
            && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
        Py_RETURN_NONE;
    if (dt == ns_float32 && !allow_hf32 && !acl_soc_supports_fp32_cube())
        Py_RETURN_NONE;
    const char* soc = acl_soc_name();
    if (!soc || (std::strncmp(soc, "Ascend910B", 10) != 0
            && std::strncmp(soc, "Ascend310P", 10) != 0))
        Py_RETURN_NONE;
    if (xv->shape.size() != 4 || wv->shape.size() != 4)
        Py_RETURN_NONE;
    const int64_t N = xv->shape[0], C = xv->shape[1], H = xv->shape[2], W = xv->shape[3];
    const int64_t wi = wv->shape[0], wo = wv->shape[1], kh = wv->shape[2], kw = wv->shape[3];
    int64_t oc = 0, oh = 0, ow = 0;
    if (!compat_fast_detail::checked_acl_conv_transpose2d_geometry(
            N, C, H, W, wi, wo, kh, kw,
            sh, sw, ph, pw, oph, opw, dh, dw,
            groups, xv->dsize(), oc, oh, ow))
        Py_RETURN_NONE;
    if (bv && (bv->shape.size() != 1 || bv->shape[0] != oc)) Py_RETURN_NONE;

    NanoVector out_shape;
    out_shape.push_back_check_overflow(N);
    out_shape.push_back_check_overflow(oc);
    out_shape.push_back_check_overflow(oh);
    out_shape.push_back_check_overflow(ow);
    const bool keep_implicit = !xv->placement.explicit_backend
        && !wv->placement.explicit_backend
        && (!bv || !bv->placement.explicit_backend);
    VarPtr out;
    {
        FastEagerCudaScope scope(x_dev, true);
        if (!scope.try_entry.owns) Py_RETURN_NONE;
        out = alloc_cuda_var(out_shape, xv->dtype(), x_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_conv_transpose2d", x_dev, out->size);
        if (!acl_eager_conv_transpose2d(
                xv, wv, bv, out.ptr,
                static_cast<int>(sh), static_cast<int>(sw),
                static_cast<int>(ph), static_cast<int>(pw),
                static_cast<int>(oph), static_cast<int>(opw),
                static_cast<int>(dh), static_cast<int>(dw),
                static_cast<int>(groups), allow_hf32))
            Py_RETURN_NONE;
    }
    return wrap_like(x_obj, new VarHolder(std::move(out)));
#else
    (void)x_obj; (void)w_obj; (void)bias_obj;
    (void)sh; (void)sw; (void)ph; (void)pw; (void)oph; (void)opw;
    (void)dh; (void)dw; (void)groups; (void)allow_hf32;
    Py_RETURN_NONE;
#endif
}

#ifdef IS_ACL
bool acl_eager_autocast_clear() {
    return eager_16f_autocast_clear();
}
bool acl_dispatch_owners_unchanged() {
    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return false;
    static PyObject* k_mod = PyUnicode_InternFromString("jittor._runtime.dispatch");
    PyObject* mod = PyDict_GetItem(mods, k_mod);
    if (!mod) return false;
    PyObject* md = PyModule_GetDict(mod);
    if (!md) return false;
    static PyObject* k_select = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_select_owner = PyUnicode_InternFromString("_NATIVE_SELECT_OWNER");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_dc_owner = PyUnicode_InternFromString("_NATIVE_DISPATCH_CONTEXT");
    static PyObject* k_td = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_td_owner = PyUnicode_InternFromString("_NATIVE_TRY_DISPATCH_OWNER");
    static PyObject* k_native_sel = PyUnicode_InternFromString("_NATIVE_SELECT");
    static PyObject* k_native_sel_fn = PyUnicode_InternFromString("_NATIVE_SELECT_FN");
    static PyObject* k_bo = PyUnicode_InternFromString("_backend_of");
    PyObject* sel = PyDict_GetItem(md, k_select);
    PyObject* sel_own = PyDict_GetItem(md, k_select_owner);
    PyObject* dc = PyDict_GetItem(md, k_dc);
    PyObject* dc_own = PyDict_GetItem(md, k_dc_owner);
    PyObject* td = PyDict_GetItem(md, k_td);
    PyObject* td_own = PyDict_GetItem(md, k_td_owner);
    PyObject* nsel = PyDict_GetItem(md, k_native_sel);
    PyObject* nsel_fn = PyDict_GetItem(md, k_native_sel_fn);
    if (!sel || !sel_own || sel != sel_own
            || !dc || !dc_own || dc != dc_own
            || !td || !td_own || td != td_own
            || nsel == Py_False)
        return false;
    if (nsel && nsel != Py_None && (!nsel_fn || nsel_fn == Py_None || nsel != nsel_fn))
        return false;
    PyObject* orig_bo = PyDict_GetItem(md, k_bo);
    PyObject** dc_dict_ptr = _PyObject_GetDictPtr(dc);
    if (orig_bo && dc_dict_ptr && *dc_dict_ptr) {
        PyObject* cur_bo = PyDict_GetItem(*dc_dict_ptr, k_bo);
        if (cur_bo != orig_bo) return false;
    }
    return true;
}
#else
bool acl_eager_autocast_clear() {
    return true;
}
bool acl_dispatch_owners_unchanged() {
    return true;
}
#endif


} // namespace jittor
