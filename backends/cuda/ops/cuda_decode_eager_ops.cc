// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "ops/binary_op.h"
#include "ops/unary_op.h"

namespace jittor {
namespace cuda_decode_ops {
using namespace compat_fast_detail;

static bool can_eager_cuda_readonly_contiguous_var(
    Var* v, VarHolder* vh, int& dev_id, bool allow_empty
) {
    if (!v || v->is_meta || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept)
            || v->capture_owners)
        return false;
    if (!allow_empty && v->num <= 0) return false;
    if (v->num < 0) return false;
    if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cuda)
        return false;
    if (vh && vh->view) {
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (v->num == 0) {
        if (!v->is_finished() || !v->allocator || !v->allocator->is_cuda())
            return false;
        dev_id = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
        return dev_id >= 0 && dev_id == current_device();
    }
    if (!v->is_finished() || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
            || !v->is_contiguous())
        return false;
    dev_id = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
    return dev_id >= 0 && dev_id == current_device();
}

PyObject* cuda_eager_bool_reduce(PyObject* x, bool is_all) {
    if (keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return none();
    if (!is_plain_frontend_var(x) || has_blocking_torch_wrapper_state(x))
        return none();
    auto* xh = GET_RAW_PTR(VarHolder, x);
    Var* xv = xh->var;
    if (!xv || xv->is_meta || xv->flag(VarFlags::_execution_failed) || xv->capture_owners)
        return none();
    if (xv->dtype() != ns_bool) return none();
    if (xv->placement.explicit_backend && xv->placement.device.backend != BackendId::Cuda)
        return none();

    int mode = -1;
    int dt_id = 0;
    const void* src_ptr = nullptr;
    int64 n = xv->num;
    int dev_id = -1;

    if (n == 0) {
        if (!xv->is_finished()
                || !can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/true))
            return none();
        bool queried = false;
        if (!classify_cuda_override_clear(queried)) return none();
        if (queried) {
            xv = xh->var;
            if (!xv || !xv->is_finished() || xv->dtype() != ns_bool || xv->num != 0) return none();
            if (!can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/true))
                return none();
        }
        EagerCudaLaunchScope launch(dev_id);
        VarPtr out = alloc_cuda_var(NanoVector(), ns_bool, dev_id, /*is_scalar=*/true);
        cuda_fast_bool_reduce_all_any(
            nullptr, static_cast<uint8_t*>(out->mem_ptr), nullptr, 0, 0, 0, is_all ? 1 : 0);
        return wrap_like(x, new VarHolder(std::move(out)));
    }

    if (xv->is_finished()) {
        if (!can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/false))
            return none();
        bool queried = false;
        if (!classify_cuda_override_clear(queried)) return none();
        if (queried) {
            xv = xh->var;
            if (!xv || !xv->is_finished() || xv->dtype() != ns_bool || xv->num != n)
                return none();
            if (!can_eager_cuda_readonly_contiguous_var(xv, xh, dev_id, /*allow_empty=*/false))
                return none();
        }
        mode = 0;
        src_ptr = xv->mem_ptr;
    } else {
        Op* prod = xv->input();
        auto* uop = dynamic_cast<UnaryOp*>(prod);
        if (!uop || uop->layout_value || op_has_control_deps(uop)
                || uop->_inputs.size() != 1 || !uop->x)
            return none();
        if (uop->ns == ns_isnan) mode = 1;
        else if (uop->ns == ns_isinf) mode = 2;
        else if (uop->ns == ns_isfinite) mode = 3;
        else return none();
        Var* sv = uop->x;
        if (sv->shape != xv->shape || sv->num != xv->num) return none();
        const int sdt = eager_common_dtype_id(sv->dtype());
        if (sdt < 0 || sdt > 2) return none();
        if (!can_eager_cuda_readonly_contiguous_var(sv, sv->holder, dev_id, /*allow_empty=*/false))
            return none();
        bool queried = false;
        if (!classify_cuda_override_clear(queried)) return none();
        if (queried) {
            xv = xh->var;
            if (!xv || xv->is_finished() || xv->input() != prod) return none();
            if (!can_eager_cuda_readonly_contiguous_var(sv, sv->holder, dev_id, /*allow_empty=*/false))
                return none();
        }
        dt_id = sdt;
        src_ptr = sv->mem_ptr;
    }

    EagerCudaLaunchScope launch(dev_id);
    Device dev{BackendId::Cuda, dev_id};
    VarPtr out = alloc_cuda_var(NanoVector(), ns_bool, dev_id, /*is_scalar=*/true);
    int32_t* scratch_ptr = nullptr;
    std::unique_ptr<Allocation> scratch_alloc;
    if (n > 4096) {
        scratch_alloc = std::make_unique<Allocation>(get_allocator(dev, true), sizeof(int32_t));
        if (!scratch_alloc->ptr) return none();
        scratch_ptr = static_cast<int32_t*>(scratch_alloc->ptr);
    }
    cuda_fast_bool_reduce_all_any(
        src_ptr, static_cast<uint8_t*>(out->mem_ptr), scratch_ptr,
        n, mode, dt_id, is_all ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_prod(PyObject* x, int dim, bool keepdim) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd < 2) return none();
    if (dim < 0) dim += nd;
    if (dim != nd - 1) return none();
    int64 width = xv->shape[nd - 1];
    int64 rows = xv->num / width;
    if (width < 2 || width > 2048 || rows < 8) return none();
    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    if (keepdim) out_shape.push_back(1);
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_id, out_shape.size() == 0);
    cuda_fast_prod_lastdim_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr), rows, width);
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_layer_norm(PyObject* x, PyObject* weight, PyObject* bias, double eps) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0 || xv->shape.size() < 1) return none();
    int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    const void* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != hidden)
            return none();
        wp = wv->mem_ptr;
    }
    const void* bp = nullptr;
    if (bias != Py_None) {
        Var* bv = nullptr;
        int dev_b = -1;
        if (!can_eager_cuda_var(bias, bv, dev_b) || dev_b != dev_id
                || bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != hidden)
            return none();
        bp = bv->mem_ptr;
    }
    int64 rows = xv->num / hidden;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id);
    cuda_fast_layer_norm(xv->mem_ptr, wp, bp, out->mem_ptr, rows, hidden, static_cast<float>(eps), dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_silu(PyObject* x) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    if (xv->num > kMaxEagerElementwiseNumel) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, xv->shape.size() == 0);
    cuda_fast_silu(xv->mem_ptr, out->mem_ptr, xv->num, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_histc(PyObject* x, int64 bins, double min_val, double max_val) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    if (bins <= 0 || !(max_val > min_val)) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({bins}, ns_float32, dev_id);
    cuda_fast_histc_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        xv->num, bins, static_cast<float>(min_val), static_cast<float>(max_val));
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_stack(PyObject* tensors, int dim) {
    if (!(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors))) return none();
    PyObjHolder seq(PySequence_Fast(tensors, "tensors"));
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    if (n < 2 || n > 8) return none();
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    Var* first = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(items[0], first, dev_id)) return none();
    int eb = (int)first->dsize();
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return none();
    int nd = (int)first->shape.size();
    int d = dim < 0 ? dim + nd + 1 : dim;
    if (d < 0 || d > nd) return none();
    const void* ptrs[8];
    int64_t dim_bytes[8];
    ptrs[0] = first->mem_ptr;
    for (Py_ssize_t i = 1; i < n; ++i) {
        Var* vi = nullptr;
        int dev_i = -1;
        if (!can_eager_cuda_var(items[i], vi, dev_i) || dev_i != dev_id
                || vi->dtype() != first->dtype() || vi->shape != first->shape)
            return none();
        ptrs[i] = vi->mem_ptr;
    }
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= first->shape[i];
    for (int i = d; i < nd; ++i) inner *= first->shape[i];
    int64_t chunk_bytes = inner * eb;
    for (Py_ssize_t i = 0; i < n; ++i) dim_bytes[i] = chunk_bytes;
    NanoVector out_shape;
    for (int i = 0; i < d; ++i) out_shape.push_back(first->shape[i]);
    out_shape.push_back((int64)n);
    for (int i = d; i < nd; ++i) out_shape.push_back(first->shape[i]);
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, first->dtype(), dev_id);
    cuda_fast_cat_n_contig(ptrs, dim_bytes, (int)n, out->mem_ptr, outer);
    return wrap_like(items[0], new VarHolder(std::move(out)));
}

PyObject* cuda_eager_rms_norm(PyObject* x, PyObject* weight, double eps, bool round_before_weight) {
    Var* xv = nullptr;
    Var* add_a = nullptr;
    Var* add_b = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) {
        if (keep_graph || graph_capture_active() || state_capture_active()
                || async_exec_inflight.load(std::memory_order_acquire) != 0
                || accelerator_backend_id() != BackendId::Cuda
                || !is_plain_frontend_var(x)
                || has_blocking_torch_wrapper_state(x))
            return none();
        auto* xh = GET_RAW_PTR(VarHolder, x);
        Var* pending = xh->var;
        if (!pending || pending->is_finished() || xh->view || xh->views
                || pending->share_next || !pending->_outputs.empty()
                || pending->flag(VarFlags::_kept)
                || pending->flag(VarFlags::_execution_failed))
            return none();
        const bool no_grad_mode = runtime_flag_no_grad();
        if (!no_grad_mode && (xh->get_requires_grad()
                || (!pending->is_stop_grad() && !pending->flag(VarFlags::_requires_grad_disabled))))
            return none();
        auto* bop = dynamic_cast<BinaryOp*>(pending->input());
        if (!bop || bop->ns != ns_add || bop->layout_value || !bop->x || !bop->y) return none();
        auto ready_input = [&](Var* v) -> bool {
            if (!v->mem_ptr || !v->is_finished() || v->flag(VarFlags::_execution_failed)
                    || !v->allocator || !v->allocator->is_cuda()
                    || !v->is_contiguous() || v->storage_offset_bytes != 0
                    || v->device_id < 0 || v->num <= 0)
                return false;
            if (!no_grad_mode && (v->autograd_alias
                    || (!v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled))))
                return false;
            return v->dtype() == pending->dtype() && v->shape == pending->shape;
        };
        if (!ready_input(bop->x) || !ready_input(bop->y) || bop->x->device_id != bop->y->device_id)
            return none();
        xv = pending;
        add_a = bop->x;
        add_b = bop->y;
        dev_id = add_a->device_id;
    }
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0 || xv->shape.size() < 1) return none();
    int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    const void* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != hidden)
            return none();
        wp = wv->mem_ptr;
    }
    int64 rows = xv->num / hidden;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id);
    if (add_a) {
        cuda_fast_add_rms_norm(
            add_a->mem_ptr, add_b->mem_ptr, wp, out->mem_ptr, rows, hidden, static_cast<float>(eps),
            dt_id, round_before_weight ? 1 : 0);
    } else {
        cuda_fast_rms_norm(
            xv->mem_ptr, wp, out->mem_ptr, rows, hidden, static_cast<float>(eps),
            dt_id, round_before_weight ? 1 : 0);
    }
    return wrap_like(x, new VarHolder(std::move(out)));
}

PyObject* cuda_eager_arange_i64(int64 start, int64 length, int64 step,
                                PyObject* tensor_type, int dev_id) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || length < 0 || !PyType_Check(tensor_type))
        return none();
    if (dev_id < 0) dev_id = current_device();
    if (dev_id < 0) dev_id = 0;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({length}, ns_int64, dev_id);
    if (length > 0) {
        cuda_fast_arange_i64(static_cast<int64_t*>(out->mem_ptr), start, step, length);
    }
    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(tensor_type));
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
}

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
