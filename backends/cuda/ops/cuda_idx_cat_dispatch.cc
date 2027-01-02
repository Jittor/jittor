// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/backend_dispatch.h"
#include <cmath>

#if defined(IS_CUDA) && !defined(IS_COREX)

namespace jittor {
using namespace compat_fast_detail;

namespace {

bool should_defer_nhwc_cat_impl(const vector<Var*>& vars, NanoString dtype) {
    // Defer 4-D dim=1 inference concat on CUDA when any input is a channels-last
    // (NHWC) view to `jittor.concat` -> `try_concat_nhwc_channels_cuda` so it
    // stays in NHWC instead of transposing every NHWC input to NCHW.
    if (vars.empty() || !runtime_flag_no_grad() || !var_targets_cuda(vars[0])
            || (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32))
        return false;
    for (auto* v : vars) {
        if (!v->is_contiguous()
                && v->storage_offset_bytes == 0
                && v->storage_strides.size() == 4
                && v->storage_strides[1] == 1) {
            return true;
        }
    }
    return false;
}

PyObject* try_fast_cat_impl(PyObject* seq_tuple, PyObject** items, Py_ssize_t n,
                            const vector<Var*>& vars, int ndim, int64 dim,
                            NanoString dtype) {
    // Single-path precompiled multi-input CUDA concatenation via
    // BackendOpSlot::Cat2 / CatN (direct-exec when materialized & no_grad,
    // FastCat2Op / FastCatNOp otherwise — zero duplicate eager side-paths).
    if (accelerator_backend_id() != BackendId::Cuda
            || (dtype.dsize() != 1 && dtype.dsize() != 2
                && dtype.dsize() != 4 && dtype.dsize() != 8)
            || query_dispatch_context(vars).backend != "cuda")
        return nullptr;

    if (n == 2
            && !(state_capture_active() && runtime_flag_no_grad()
                 && (!(vars[0]->is_contiguous() && vars[1]->is_contiguous())
                     || compat_fast_detail::matching_rotate_half_source_owned(vars[0], vars[1], dim)))
            && ((vars[0]->is_contiguous() && vars[1]->is_contiguous()) || ndim <= 4)) {
        const BackendOpEntry& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::Cat2);
        if (entry.py_fn && (entry.allow_amp || amp_reg == 0)) {
            PyObjHolder dim_obj(PyLong_FromLongLong(dim));
            if (!dim_obj.obj) return nullptr;
            PyObject* call_args[4] = {items[0], items[1], dim_obj.obj, Py_False};
            PyTensorFrontendScope frontend_scope(nullptr, items, n, true);
            PyObject* res = entry.py_fn(call_args, 4);
            if (res) return res;
            if (PyErr_Occurred()) return nullptr;
        }
    }
    if (n >= 3) {
        // The graph op handles row strides and materializes unsupported
        // layouts. Only the dispatcher may select the bounded direct path.
        const BackendOpEntry& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::CatN);
        if (entry.py_fn && (entry.allow_amp || amp_reg == 0)) {
            PyObjHolder dim_obj(PyLong_FromLongLong(dim));
            if (!dim_obj.obj) return nullptr;
            PyObject* call_args[2] = {seq_tuple, dim_obj.obj};
            PyTensorFrontendScope frontend_scope(nullptr, items, n, true);
            PyObject* res = entry.py_fn(call_args, 2);
            if (res) return res;
            if (PyErr_Occurred()) return nullptr;
        }
    }
    return nullptr;
}

inline bool fancy_unicode_key_eq(PyObject* exact_u, PyObject* interned) {
    return exact_u == interned || PyUnicode_Compare(exact_u, interned) == 0;
}

// Callback-free wrapper inspection matching Stage-0 fast_direct_exec.h contract:
// never invokes __getattr__, __bool__, __hash__, __eq__, or Python descriptors.
inline bool has_blocking_fancy_wrapper_state(PyObject* obj) {
    if (!obj || !PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)
            || !GET_INITED_FLAG(VarHolder, 1, obj)) {
        return true;
    }
    PyTypeObject* tp = Py_TYPE(obj);
    if (!tensor_type_dispatch_info(tp).is_canonical_plain_no_protocol(/*allow_param_and_buffer=*/true)) {
        return true;
    }
    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
    static PyObject* k_jt_op_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_torch_dispatch = PyUnicode_InternFromString("__torch_dispatch__");
    static PyObject* k_torch_function = PyUnicode_InternFromString("__torch_function__");
    static PyObject* k_torch_0d = PyUnicode_InternFromString("_torch_0d");
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    static PyObject* k_force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static PyObject* k_data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
    static PyObject* k_const_idx = PyUnicode_InternFromString("_jittor_constant_index_value");
    static PyObject* k_attr_scalar = PyUnicode_InternFromString("scalar_marker");
    static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
    static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
    if (!k_wrapper_meta || !k_jt_op_dispatch || !k_torch_dispatch || !k_torch_function
            || !k_torch_0d || !k_ext_mutable || !k_force_cpu || !k_data_owner
            || !k_obj_state || !k_const_idx || !k_attr_scalar || !k_attr_data_owner
            || !k_attr_force_cpu) {
        PyErr_Clear();
        return true;
    }
    PyObject** dict_ptr = _PyObject_GetDictPtr(obj);
    if (!dict_ptr || !*dict_ptr) return false;
    PyObject* d = *dict_ptr;
    if (!PyDict_CheckExact(d)) return true;
    if (PyDict_GET_SIZE(d) == 0) return false;
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* val = nullptr;
    PyObject* raw_state = nullptr;
    while (PyDict_Next(d, &pos, &key, &val)) {
        if (!PyUnicode_CheckExact(key)) return true;
        if (fancy_unicode_key_eq(key, k_ext_mutable)) continue;
        if (fancy_unicode_key_eq(key, k_const_idx)) return true;
        if (fancy_unicode_key_eq(key, k_wrapper_meta)
                || fancy_unicode_key_eq(key, k_jt_op_dispatch)
                || fancy_unicode_key_eq(key, k_torch_dispatch)
                || fancy_unicode_key_eq(key, k_torch_function)
                || fancy_unicode_key_eq(key, k_data_owner)) {
            if (val != Py_None) return true;
            continue;
        }
        if (fancy_unicode_key_eq(key, k_torch_0d)
                || fancy_unicode_key_eq(key, k_force_cpu)) {
            if (val != Py_False && val != Py_None) return true;
            continue;
        }
        if (fancy_unicode_key_eq(key, k_obj_state)) {
            if (val != Py_None) raw_state = val;
            continue;
        }
    }
    if (raw_state != nullptr) {
        Py_INCREF(raw_state);
        PyObjHolder state_ref(raw_state);
        if (!is_canonical_object_state_type(state_ref.obj)) return true;
        PyObjHolder owner(PyObject_GetAttr(state_ref.obj, k_attr_data_owner));
        if (!owner.obj || owner.obj != Py_None) { PyErr_Clear(); return true; }
        PyObjHolder s_fc(PyObject_GetAttr(state_ref.obj, k_attr_force_cpu));
        if (!s_fc.obj || (s_fc.obj != Py_False && s_fc.obj != Py_None)) { PyErr_Clear(); return true; }
        PyObjHolder s_sc(PyObject_GetAttr(state_ref.obj, k_attr_scalar));
        if (!s_sc.obj || (s_sc.obj != Py_False && s_sc.obj != Py_None)) { PyErr_Clear(); return true; }
    }
    return false;
}

inline bool is_full_slice_obj(PyObject* obj) {
    if (!PySlice_Check(obj)) return false;
    auto* sl = reinterpret_cast<PySliceObject*>(obj);
    return sl->start == Py_None && sl->stop == Py_None && sl->step == Py_None;
}

// Single-path fancy 1D/2D CUDA indexing:
// handles x[idx], x[idx, :], x[None, idx], x[None, idx, :], x[idx0, idx1], x[idx0, idx1, None]
// via BackendOpSlot::Gather (direct-exec or FastGatherOp).
PyObject* try_fast_fancy_getitem_cuda_impl(PyObject* self, PyObject* index) {
    if (accelerator_backend_id() != BackendId::Cuda) return nullptr;
    if (kernel_op_registered("tensor.getitem")) return nullptr;
    if (getitem_selector_state && !getitem_selector_unchanged()) return nullptr;
    if (has_blocking_fancy_wrapper_state(self)) return nullptr;

    PyObject* idx_a = nullptr;
    PyObject* idx_b = nullptr;
    int shape_mode = 0; // 0=plain, 1=leading None, 2=trailing None on fancy2d
    int min_rank = 1;

    if (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type)) {
        idx_a = index;
        min_rank = 1;
    } else if (PyTuple_CheckExact(index)) {
        Py_ssize_t n = PyTuple_GET_SIZE(index);
        if (n == 2) {
            PyObject* s0 = PyTuple_GET_ITEM(index, 0);
            PyObject* s1 = PyTuple_GET_ITEM(index, 1);
            if (s0 == Py_None && PyObject_TypeCheck(s1, &PyjtVarHolder.ht_type)) {
                idx_a = s1;
                shape_mode = 1;
                min_rank = 1;
            } else if (PyObject_TypeCheck(s0, &PyjtVarHolder.ht_type) && is_full_slice_obj(s1)) {
                idx_a = s0;
                min_rank = 2;
            } else if (PyObject_TypeCheck(s0, &PyjtVarHolder.ht_type)
                    && PyObject_TypeCheck(s1, &PyjtVarHolder.ht_type)) {
                idx_a = s0;
                idx_b = s1;
                min_rank = 2;
            } else {
                return nullptr;
            }
        } else if (n == 3) {
            PyObject* s0 = PyTuple_GET_ITEM(index, 0);
            PyObject* s1 = PyTuple_GET_ITEM(index, 1);
            PyObject* s2 = PyTuple_GET_ITEM(index, 2);
            if (s0 == Py_None && PyObject_TypeCheck(s1, &PyjtVarHolder.ht_type) && is_full_slice_obj(s2)) {
                idx_a = s1;
                shape_mode = 1;
                min_rank = 2;
            } else if (PyObject_TypeCheck(s0, &PyjtVarHolder.ht_type)
                    && PyObject_TypeCheck(s1, &PyjtVarHolder.ht_type)
                    && s2 == Py_None) {
                idx_a = s0;
                idx_b = s1;
                shape_mode = 2;
                min_rank = 2;
            } else {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    } else {
        return nullptr;
    }

    if (has_blocking_fancy_wrapper_state(idx_a)) return nullptr;
    if (idx_b && has_blocking_fancy_wrapper_state(idx_b)) return nullptr;

    auto* self_holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(self_holder->has_conj_in_view()))
        self_holder->refresh_conj_if_stale();
    Var* var = self_holder->var;
    if (!var || var->is_meta || var->shape.size() < min_rank) return nullptr;
    if (var->placement.explicit_backend && var->placement.device.backend != BackendId::Cuda)
        return nullptr;
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend) {
        if (ambient.device.backend != BackendId::Cuda) return nullptr;
        if (var->placement.explicit_backend
                && ambient.device.index != std::max(var->device_id, 0))
            return nullptr;
    }
    const size_t dsz = var->dsize();
    if (dsz != 1 && dsz != 2 && dsz != 4 && dsz != 8) return nullptr;
    const BackendOpEntry& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::Gather);
    if (!entry.py_fn) return nullptr;
    if (!entry.allow_amp && amp_reg != 0) return nullptr;

    static PyObject* k_zero = PyLong_FromLong(0);
    static PyObject* k_one = PyLong_FromLong(1);
    static PyObject* k_two = PyLong_FromLong(2);
    static PyObject* k_three = PyLong_FromLong(3);
    if (!k_zero || !k_one || !k_two || !k_three) { PyErr_Clear(); return nullptr; }

    if (!idx_b) {
        Var* iv = GET_RAW_PTR(VarHolder, idx_a)->var;
        if (!iv || iv->is_meta || iv->shape.size() != 1
                || (iv->dtype() != ns_int32 && iv->dtype() != ns_int64))
            return nullptr;
        PyObject* call_args[5] = {self, idx_a, k_zero, k_one, shape_mode == 1 ? k_one : k_zero};
        PyTensorFrontendScope frontend_scope(nullptr, call_args, 2, true);
        return entry.py_fn(call_args, shape_mode == 1 ? 5 : 4);
    }

    Var* i0v = GET_RAW_PTR(VarHolder, idx_a)->var;
    Var* i1v = GET_RAW_PTR(VarHolder, idx_b)->var;
    if (!i0v || !i1v || i0v->is_meta || i1v->is_meta
            || i0v->shape.size() != 1 || i1v->shape.size() != 1
            || i0v->shape[0] != i1v->shape[0]
            || (i0v->dtype() != ns_int32 && i0v->dtype() != ns_int64)
            || (i1v->dtype() != ns_int32 && i1v->dtype() != ns_int64))
        return nullptr;
    PyObject* call_args[6] = {self, idx_a, idx_b, k_zero, k_three, shape_mode == 2 ? k_two : k_zero};
    PyTensorFrontendScope frontend_scope(nullptr, call_args, 3, true);
    return entry.py_fn(call_args, shape_mode == 2 ? 6 : 5);
}

bool try_fast_clamp_cuda_impl(PyObject* self, Var* x, NanoString dtype,
                              PyObject* min_v, PyObject* max_v, PyObject*& out) {
    // Precompiled zero-JIT CUDA clamp for float32/float16/bfloat16 (both no_grad & grad).
    if ((dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
            || amp_reg || accelerator_backend_id() != BackendId::Cuda
            || construction_target_backend(x) != BackendId::Cuda)
        return false;

    int cflags = 0;
    double lo = 0.0, hi = 0.0;
    bool ok = true;
    if (min_v != Py_None) {
        lo = PyFloat_AsDouble(min_v);
        if (lo == -1.0 && PyErr_Occurred()) { PyErr_Clear(); ok = false; }
        cflags |= 1;
    }
    if (ok && max_v != Py_None) {
        hi = PyFloat_AsDouble(max_v);
        if (hi == -1.0 && PyErr_Occurred()) { PyErr_Clear(); ok = false; }
        cflags |= 2;
    }
    if (!ok || std::isnan(lo) || std::isnan(hi))
        return false;

    if ((runtime_flag_no_grad() || x->is_stop_grad()) && !graph_capture_active()
            && !keep_graph && x->mem_ptr && x->is_finished()
            && x->allocator && x->allocator->is_cuda()
            && x->is_contiguous() && x->device_id >= 0) {
        PyObject* eager = cuda_eager_unary(self, static_cast<int>(FastUnaryOp::Clamp), lo, hi, cflags);
        if (!eager) {
            out = nullptr;
            return true;
        }
        if (eager != Py_None) {
            out = eager;
            return true;
        }
        Py_DECREF(eager);
    }
    if (has_op("fast_unary_ext")
            && (!min_v || min_v == Py_None || std::isfinite(lo))
            && (!max_v || max_v == Py_None || std::isfinite(hi))) {
        static auto make_fast_unary_ext =
            op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        VarPtr res = make_fast_unary_ext(x, static_cast<int>(FastUnaryOp::Clamp), lo, hi, cflags);
        out = to_py_object<VarHolder*>(new VarHolder(std::move(res)));
        return true;
    }
    return false;
}

inline bool can_eager_cuda_readable_var(PyObject* obj, Var*& out_var, int& dev_id) {
    if (keep_graph || save_mem || profiler_enable || amp_reg
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (!is_plain_frontend_var(obj) || has_blocking_torch_wrapper_state(obj))
        return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (!v || v->is_meta || v->borrowed_storage
            || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_is_swapped) || v->flag(VarFlags::_host_resident))
        return false;
    if (vh->view) {
        if (!vh->storage_view_is_physical()) return false;
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (!runtime_flag_no_grad() && (vh->get_requires_grad() || !v->is_stop_grad())) return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda())
        return false;
    if (!v->is_contiguous() || v->num <= 0) return false;
    if (v->placement.explicit_backend) {
        if (v->placement.device.backend != BackendId::Cuda) return false;
    } else if (!runtime_use_cuda()) {
        return false;
    }
    int d = v->device_id;
    if (d < 0) d = allocation_device(v->allocator).index;
    if (d < 0 || d >= 64 || d != current_device()) return false;
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend
            && (ambient.device.backend != BackendId::Cuda || ambient.device.index != d))
        return false;
    out_var = v;
    dev_id = d;
    return true;
}

PyObject* cuda_eager_stack_views_impl(PyObject* tensors, int dim) {
    if (!(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors))) return none();
    PyObjHolder seq(PySequence_Tuple(tensors));
    if (!seq.obj) {
        PyErr_Clear();
        return none();
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    if (n < 2 || n > 32) return none();
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    Var* first = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_readable_var(items[0], first, dev_id)) return none();
    int eb = static_cast<int>(first->dsize());
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return none();
    int nd = static_cast<int>(first->shape.size());
    int d = dim < 0 ? dim + nd + 1 : dim;
    if (d < 0 || d > nd) return none();
    const void* ptrs[32];
    int64_t dim_bytes[32];
    ptrs[0] = first->mem_ptr;
    for (Py_ssize_t i = 1; i < n; ++i) {
        Var* vi = nullptr;
        int dev_i = -1;
        if (!can_eager_cuda_readable_var(items[i], vi, dev_i) || dev_i != dev_id
                || vi->dtype() != first->dtype() || vi->shape != first->shape)
            return none();
        ptrs[i] = vi->mem_ptr;
    }
    int64_t bytes;
    if (!fast_checked_mul_nonneg_i64(first->size, n, bytes)) return none();
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= first->shape[i];
    for (int i = d; i < nd; ++i) inner *= first->shape[i];
    int64_t chunk_bytes = inner * eb;
    for (Py_ssize_t i = 0; i < n; ++i) dim_bytes[i] = chunk_bytes;
    NanoVector out_shape;
    for (int i = 0; i < d; ++i) out_shape.push_back(first->shape[i]);
    out_shape.push_back(static_cast<int64>(n));
    for (int i = d; i < nd; ++i) out_shape.push_back(first->shape[i]);
    FastEagerCudaScope scope(dev_id, true);
    VarPtr out = alloc_cuda_var(out_shape, first->dtype(), dev_id, false);
    StepTraceDirectOpScope trace("cuda_eager_stack_views", dev_id, out->size);
    cuda_fast_cat_n_contig(ptrs, dim_bytes, static_cast<int>(n), out->mem_ptr, outer);
    return wrap_like(items[0], new VarHolder(std::move(out)));
}

PyObject* cuda_eager_var_std_fast_impl(
    PyObject* x, PyObject* dim_obj, double correction, bool keepdim, bool take_sqrt
) {
    if (runtime_flag_cuda_kernel_math() != "strict") return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_readable_var(x, xv, dev_id))
        return none();
    int dt_id = -1;
    if (xv->dtype() == ns_float32) dt_id = 0;
    else if (xv->dtype() == ns_float16) dt_id = 1;
    else if (xv->dtype() == ns_bfloat16) dt_id = 2;
    else return none();
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || xv->num <= 0) return none();

    int64 rows = 0;
    int64 width = 0;
    NanoVector out_shape;
    if (dim_obj == Py_None) {
        rows = 1;
        width = xv->num;
        if (keepdim) {
            for (int i = 0; i < nd; ++i) out_shape.push_back(1);
        }
    } else if (PyLong_CheckExact(dim_obj) && !PyBool_Check(dim_obj)) {
        int overflow = 0;
        int64 dim = PyLong_AsLongLongAndOverflow(dim_obj, &overflow);
        if (overflow) return none();
        if (dim < 0) dim += nd;
        if (dim != nd - 1) return none();
        width = xv->shape[nd - 1];
        rows = xv->num / width;
        for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
        if (keepdim) out_shape.push_back(1);
    } else {
        return none();
    }

    if (width < 1 || rows <= 0 || width > 65536)
        return none();

    FastEagerCudaScope scope(dev_id, true);
    VarPtr out = alloc_cuda_var(out_shape, xv->dtype(), dev_id, out_shape.size() == 0);
    StepTraceDirectOpScope trace(
        take_sqrt ? "cuda_eager_std_fast" : "cuda_eager_var_fast", dev_id, out->size);
    cuda_fast_var_std_welford_typed(
        xv->mem_ptr, out->mem_ptr, rows, width, correction, take_sqrt ? 1 : 0, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_sum_lastdim_impl(PyObject* x, int64 dim, bool keepdim) {
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    if (runtime_flag_cuda_kernel_math() != "strict" || dim < -1) return none();
    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::ReduceExt);
    if (!entry.py_fn) return none();
    GraphEntryScope graph_entry{true};
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_readable_var(x, xv, dev_id))
        return none();
    const NanoString dt = xv->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
        return none();
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || xv->num <= 0) return none();
    PyObjHolder dim_mode_hold;
    PyObject* mode_arg = Py_False;
    if (dim >= 0) {
        if (dim != nd - 1) return none();
        dim_mode_hold.assign(PyLong_FromLongLong(dim));
        if (!dim_mode_hold.obj) return nullptr;
        mode_arg = dim_mode_hold.obj;
    }
    int64 width = xv->shape[nd - 1];
    if (width <= 0) return none();
    static PyObject* k_sum = PyLong_FromLong(6);
    static PyObject* k_zero = PyFloat_FromDouble(0.0);
    PyObject* rargs[5] = {x, k_sum, k_zero, keepdim ? Py_True : Py_False, mode_arg};
    PyTensorFrontendScope frontend(x, nullptr, 0, false);
    PyObject* res = entry.py_fn(rargs, 5);
    if (res) return res;
    if (PyErr_Occurred()) return nullptr;
    return none();
}

struct CudaIdxCatHooksRegistrar {
    CudaIdxCatHooksRegistrar() {
        CudaIdxCatHooks hooks = {
            should_defer_nhwc_cat_impl,
            try_fast_cat_impl,
            try_fast_fancy_getitem_cuda_impl,
            try_fast_clamp_cuda_impl,
            cuda_eager_stack_views_impl,
            cuda_eager_var_std_fast_impl,
            cuda_eager_sum_lastdim_impl,
        };
        register_cuda_idx_cat_hooks(hooks);
    }
} g_cuda_idx_cat_hooks_registrar;

} // namespace
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX)
