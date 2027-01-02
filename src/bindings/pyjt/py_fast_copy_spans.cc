// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "runtime/backend.h"
#include "runtime/cuda_streams.h"
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif
#include <cstring>
#include <limits>
#include <mutex>

namespace jittor {
using namespace compat_fast_detail;

namespace compat_fast_detail {

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
// Uses shared jittor::is_pure_view_op / jittor::finished_view_op_blocks_inplace_write from core/op.h.

bool resolve_cuda_mutable_dst(
    PyObject* dst_obj, MutableCudaDst& out,
    const Op* const* ignored_ops, int n_ignored
) {
    const BackendId accel_backend = accelerator_backend_id();
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_fast_eager_accel_backend(accel_backend)
            || !is_plain_frontend_var(dst_obj)
            || has_blocking_torch_wrapper_state(dst_obj, accel_backend == BackendId::Cuda))
        return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    Var* dst = dst_holder->var;
    if (!dst || dst->num <= 0 || !dst->is_contiguous()
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed)
            || PREDICT_BRANCH_NOT_TAKEN(
                dst->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    if (!var_targets_accel(dst, accel_backend))
        return false;
    if (dst_holder->view && !dst_holder->storage_view_is_physical())
        return false;
    VarHolder* view_base = (dst_holder->view && dst_holder->view->base)
        ? dst_holder->view->base : dst_holder;
    for (auto* record = view_base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }

    Var* dst_root = nullptr;
    void* dst_ptr = nullptr;
    Allocator* dst_alloc = nullptr;
    size_t dst_allocation = 0;
    Op* allowed_base_out_op = nullptr;

    if (!dst->is_finished() && !dst->mem_ptr && dst->input()
            && dst->input()->is_op(op_ids::empty())
            && dst->_outputs.empty() && !dst->share_src && !dst->share_next
            && !dst->capture_owners && !dst_holder->view && !dst_holder->views) {
        dst_holder->sync(false, false);
        dst = dst_holder->var;
        if (!dst || dst->num <= 0 || !dst->is_contiguous()
                || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed))
            return false;
    }
    if (dst->mem_ptr && dst->is_finished()) {
        if (!dst->allocator || !dst->allocator->is_cuda()) return false;
        dst_root = dst;
        dst_ptr = dst->mem_ptr;
        dst_alloc = dst->allocator;
        dst_allocation = dst->allocation;
    } else if (!dst->is_finished() && dst->is_contiguous() && dst->share_src) {
        if (!dst->_outputs.empty() || dst->capture_owners) return false;
        static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
        static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
        Var* base = dst->share_src;
        if (!base->mem_ptr || !base->is_finished() || !base->allocator
                || !base->allocator->is_cuda() || !base->is_contiguous()
                || base->flag(VarFlags::_kept) || base->flag(VarFlags::_execution_failed))
            return false;
        Var* cur = dst;
        Op* last_op = nullptr;
        int hops = 0;
        while (cur && cur != base && !cur->is_finished()) {
            if (++hops > 16) return false;
            Op* op = cur->input();
            if (!op || op_has_control_deps(op) || op->_inputs.empty()
                    || !op->saved_storage_versions.empty())
                return false;
            if (!op->is_op(op_ids::getitem())
                    && !(has_op("reshape") && op->is_op(reshape_id))
                    && !(has_op("clone") && op->is_op(clone_id)))
                return false;
            if (cur != dst && !cur->_outputs.empty()) {
                for (Op* o : cur->_outputs)
                    if (o != last_op) return false;
            }
            last_op = op;
            cur = op->inputs().front();
        }
        if (cur != base) return false;
        if (dst->share_offset < 0
                || static_cast<size_t>(dst->share_offset) + static_cast<size_t>(dst->size)
                    > static_cast<size_t>(base->size))
            return false;
        dst_root = base;
        dst_ptr = static_cast<char*>(base->mem_ptr) + dst->share_offset;
        dst_alloc = base->allocator;
        dst_allocation = base->allocation;
        allowed_base_out_op = last_op;
    } else {
        return false;
    }

    const int dev_id = dst_root->device_id < 0
        ? allocation_device(dst_alloc).index : dst_root->device_id;
    if (dev_id < 0) return false;

    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst_ptr);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(dst->size);
    bool saw_saved_ver = false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto check_member = [&](Var* m) -> bool {
            if (!m) return true;
            bool overlaps = (m == dst || m == dst_root);
            if (!overlaps && m->mem_ptr && m->allocator == dst_alloc
                    && m->allocation == dst_allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return true;
            if (m->capture_owners) return false;
            if (m->input() && !m->input()->saved_storage_versions.empty()) {
                if (!(m->is_finished() && m->mem_ptr && m->input()->is_finished()))
                    return false;
                saw_saved_ver = true;
            }
            for (Op* out_op : m->_outputs) {
                if (m == dst_root && allowed_base_out_op && out_op == allowed_base_out_op)
                    continue;
                if (ignored_ops) {
                    bool skip = false;
                    for (int ii = 0; ii < n_ignored; ++ii) {
                        if (ignored_ops[ii] == out_op) { skip = true; break; }
                    }
                    if (skip) continue;
                }
                if (!finished_view_op_blocks_inplace_write(out_op, saw_saved_ver))
                    continue;
                return false;
            }
            return true;
        };
        if (!check_member(dst_root)) return false;
        if (dst_root->share_next) {
            for (Var* m = dst_root->share_next; m != dst_root; m = m->share_next) {
                if (!check_member(m)) return false;
            }
        }
    }
    if (saw_saved_ver && !saved_storage_readers({dst_root}).empty())
        return false;

    out.holder = dst_holder;
    out.var = dst;
    out.root = dst_root;
    out.ptr = dst_ptr;
    out.alloc = dst_alloc;
    out.allocation = dst_allocation;
    out.dev_id = dev_id;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (accel_backend == BackendId::Cuda) {
        cuda_assert_primary_context(dev_id);
    }
#endif
    return true;
}

void note_cuda_mutable_span_written(
    const MutableCudaDst& d, const void* span_ptr, size_t span_bytes
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (d.alloc && d.alloc->is_cuda() && d.dev_id >= 0
            && accelerator_backend_id() == BackendId::Cuda) {
        cuda_assert_primary_context(d.dev_id);
    }
#endif
    // As in _copy_into, one write advances the destination token once.
    // Ordinary views already share it, while .data only shares the bytes.
    d.var->note_storage_mutation();
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(span_ptr);
    const uintptr_t dst_hi = dst_lo + span_bytes;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto version = d.var->peek_storage_version();
        auto invalidate_peer = [&](Var* m) {
            if (m == d.var) return;
            bool overlaps = (m == d.root);
            if (!overlaps && m->mem_ptr && m->allocator == d.alloc
                    && m->allocation == d.allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return;
            // A write through an independent counter invalidates cached
            // scalar reads without changing the peer's saved tensor version.
            auto peer = m->peek_storage_version();
            if (peer && peer != version)
                peer->externally_visible.store(true, std::memory_order_relaxed);
        };
        invalidate_peer(d.root);
        if (d.root->share_next) {
            for (Var* m = d.root->share_next; m != d.root; m = m->share_next)
                invalidate_peer(m);
        }
    }
    auto ver = d.holder->ensure_autograd_alias()->version;
    ++*ver;
    if (d.holder->view && d.holder->view->base) {
        auto bver = d.holder->view->base->ensure_autograd_alias()->version;
        if (bver != ver) ++*bver;
    }
}

bool resolve_cuda_readable_src(
    Var* src, const NanoVector& expected_shape, int expected_dev_id,
    bool allow_float_cast, ReadyCudaSrc& out, Var** pending_root_out = nullptr
) {
    if (!src || src->shape != expected_shape || src->flag(VarFlags::_execution_failed)) return false;
    if (src->placement.explicit_backend && src->placement.device.backend != accelerator_backend_id())
        return false;
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    Var* sv = src;
    int hops = 0;
    while (sv && !sv->is_finished()) {
        if (++hops > 16) return false;
        Op* op = sv->input();
        if (!op || op_has_control_deps(op) || op->_inputs.empty()) break;
        if ((has_op("clone") && op->is_op(clone_id))
                || (has_op("reshape") && op->is_op(reshape_id))) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num || prev->dtype() != sv->dtype()
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        if (allow_float_cast && op->is_op(op_ids::unary())
                && op->ns == ns_cast && sv->dtype() == ns_float32) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num
                    || (prev->dtype() != ns_float16 && prev->dtype() != ns_bfloat16)
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        break;
    }
    if (!sv || sv->flag(VarFlags::_execution_failed)) return false;
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || !sv->allocator->is_cuda() || !sv->is_contiguous())
            return false;
        const int src_dev = sv->device_id < 0
            ? allocation_device(sv->allocator).index : sv->device_id;
        if (src_dev != expected_dev_id) return false;
        out.ptr = sv->mem_ptr;
        out.alloc = sv->allocator;
        out.allocation = sv->allocation;
        out.dtype = sv->dtype();
        return true;
    }
    if (!sv->is_finished() && sv->is_contiguous() && sv->share_src) {
        Op* sop = sv->input();
        if (!sop || op_has_control_deps(sop)
                || (!sop->is_op(op_ids::getitem())
                    && !(has_op("reshape") && sop->is_op(reshape_id))
                    && !(has_op("clone") && sop->is_op(clone_id))))
            return false;
        Var* base = sv->share_src;
        if (base->mem_ptr && base->is_finished() && base->allocator
                && base->allocator->is_cuda() && base->is_contiguous()
                && !base->flag(VarFlags::_execution_failed)) {
            Var* cur = sv;
            int vhops = 0;
            while (cur && cur != base && !cur->is_finished()) {
                if (++vhops > 16) return false;
                Op* cur_op = cur->input();
                if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                    return false;
                cur = cur_op->inputs().front();
            }
            if (cur == base) {
                const int base_dev = base->device_id < 0
                    ? allocation_device(base->allocator).index : base->device_id;
                if (base_dev == expected_dev_id
                        && sv->share_offset >= 0
                        && static_cast<size_t>(sv->share_offset) + static_cast<size_t>(sv->size)
                            <= static_cast<size_t>(base->size)) {
                    out.ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
                    out.alloc = base->allocator;
                    out.allocation = base->allocation;
                    out.dtype = sv->dtype();
                    return true;
                }
            }
        }
    }
    if (pending_root_out && !sv->is_finished() && sv->is_contiguous()
            && (!sv->placement.explicit_backend || sv->placement.device.backend == BackendId::Cuda)) {
        *pending_root_out = sv;
    }
    return false;
}
#endif

} // namespace compat_fast_detail

static bool has_unsupported_pin_strides(const NanoVector& shape, const NanoVector& strides) {
    if (strides.size() == 0) return false;
    if (shape.size() != strides.size()) return true;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (strides[i] < 0) return true;
        if (shape[i] > 1 && strides[i] == 0) return true;
    }
    return false;
}

static VarPtr alloc_pinned_host_var_impl(
    const NanoVector& shape, NanoString dtype, Allocator* alloc,
    const NanoVector* storage_strides = nullptr
) {
    VarPtr vp(shape, dtype);
    if (shape.size() == 0) vp->set_flag(VarFlags::_is_scalar, 1);
    if (storage_strides && storage_strides->size() > 0 && storage_strides->size() == shape.size()) {
        // Assign directly so explicit singleton strides (e.g. shape (2, 1, 3),
        // strides (3, 10, 1)) are preserved even when logically contiguous.
        vp->storage_strides = *storage_strides;
    }
    const int64 span_bytes = vp->storage_span_bytes();
    if (span_bytes > 0) {
        Allocation buf(alloc, static_cast<size_t>(span_bytes));
        adopt_var_allocation(vp.ptr, buf);
    }
    vp->placement = TensorPlacement(Device{BackendId::Cpu, 0});
    vp->device_id = 0;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

PyObject* empty_pinned_host(NanoVector shape, NanoString dtype, PyObject* tensor_type) {
    if (!PyType_Check(tensor_type) || dtype.dsize() == 0) Py_RETURN_NONE;
    int64 total = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < 0) Py_RETURN_NONE;
        if (shape[i] > 0 && total > std::numeric_limits<int64>::max() / shape[i])
            Py_RETURN_NONE;
        total *= shape[i];
    }
    if (total <= 0 || total > std::numeric_limits<int64>::max() / static_cast<int64>(dtype.dsize()))
        Py_RETURN_NONE;
    Allocator* alloc = get_pinned_host_allocator();
    if (!alloc) Py_RETURN_NONE;
#if defined(IS_CUDA) && !defined(IS_COREX)
    compat_fast_detail::drain_h2d_inflight(false);
#endif
    VarPtr vp = alloc_pinned_host_var_impl(shape, dtype, alloc);
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(TensorPlacement(Device{BackendId::Cpu, 0}));
    return to_py_object<VarHolder*>(new VarHolder(std::move(vp)));
}

PyObject* pin_host_tensor(PyObject* src_obj, PyObject* tensor_type) {
    if (!is_var(src_obj) || !PyType_Check(tensor_type)
            || has_blocking_torch_wrapper_state(src_obj))
        Py_RETURN_NONE;
    Allocator* alloc = get_pinned_host_allocator();
    if (!alloc) Py_RETURN_NONE;
#if defined(IS_CUDA) && !defined(IS_COREX)
    compat_fast_detail::drain_h2d_inflight(false);
#endif
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) {
        async_exec_wait();
    }
    auto* sh = GET_RAW_PTR(VarHolder, src_obj);
    if (!sh->var || sh->var->flag(VarFlags::_execution_failed))
        Py_RETURN_NONE;
    if (sh->var->num > 0 && (!sh->var->is_finished() || !sh->var->mem_ptr)) {
        sh->sync(false, false);
    }
    Var* sv = sh->var;
    if (!sv || sv->flag(VarFlags::_execution_failed)) Py_RETURN_NONE;
    if (sv->size <= 0 || !sv->mem_ptr || !sv->allocator) Py_RETURN_NONE;
    if (has_unsupported_pin_strides(sv->shape, sv->storage_strides)) {
        Py_RETURN_NONE;
    }
    const int64 span_bytes = sv->storage_span_bytes();
    if (span_bytes <= 0) Py_RETURN_NONE;
#ifdef HAS_ACCELERATOR
    Device accel_dev{};
#endif
    const bool from_accel = sv->allocator->is_cuda();
    if (from_accel) {
#if !defined(HAS_ACCELERATOR)
        Py_RETURN_NONE;
#else
        // Derive accelerator backend from allocator metadata rather than
        // hardcoding BackendId::Cuda (non-CUDA pinned allocators are gated
        // separately in get_pinned_host_allocator()).
        accel_dev = allocation_device(sv->allocator);
        if (sv->device_id >= 0) accel_dev.index = sv->device_id;
        if (accel_dev.backend == BackendId::Cpu || accel_dev.index < 0) Py_RETURN_NONE;
#endif
    }
    VarPtr vp = alloc_pinned_host_var_impl(
        sv->shape, sv->dtype(), alloc,
        sv->storage_strides.size() == 0 ? nullptr : &sv->storage_strides);
    if (from_accel) {
#ifdef HAS_ACCELERATOR
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
        if (compat_fast_detail::is_fast_eager_accel_backend(accel_dev.backend)) {
            compat_fast_detail::FastEagerCudaScope scope(accel_dev.index, true);
            backend_copy(vp->mem_ptr, Device{}, sv->mem_ptr, accel_dev, static_cast<size_t>(span_bytes));
        } else {
            backend_copy(vp->mem_ptr, Device{}, sv->mem_ptr, accel_dev, static_cast<size_t>(span_bytes));
        }
#else
        backend_copy(vp->mem_ptr, Device{}, sv->mem_ptr, accel_dev, static_cast<size_t>(span_bytes));
#endif
#endif
    } else {
        std::memcpy(vp->mem_ptr, sv->mem_ptr, static_cast<size_t>(span_bytes));
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(TensorPlacement(Device{BackendId::Cpu, 0}));
    return to_py_object<VarHolder*>(new VarHolder(std::move(vp)));
}

bool is_pinned_host_var(PyObject* var_obj) {
    if (!is_var(var_obj)) return false;
    auto* vh = GET_RAW_PTR(VarHolder, var_obj);
    Var* v = vh ? vh->var : nullptr;
    if (!v || v->num <= 0) return false;
    if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cpu)
        return false;
    auto resolves_to_pinned = [](Var* start) -> bool {
        Var* cur = start;
        int hops = 0;
        while (cur && !cur->mem_ptr && ++hops <= 32) {
            Var* next = atomic_load_acquire_ptr(&cur->share_src);
            if (!next) break;
            cur = next;
        }
        return cur && cur->mem_ptr && is_explicit_pinned_host_allocator(cur->allocator);
    };
    if (v->mem_ptr) {
        return is_explicit_pinned_host_allocator(v->allocator);
    }
    if (vh->is_view() && vh->view && vh->view->physical_storage
            && vh->view->base && vh->view->base->var
            && resolves_to_pinned(vh->view->base->var)) {
        return true;
    }
    return resolves_to_pinned(v);
}

#if defined(IS_ROCM) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000
bool compat_fast_detail::try_rocm_fresh_copy(PyObject* dst_obj, PyObject* src_obj) {
    auto* type = Py_TYPE(dst_obj);
    if (!runtime_flag_no_grad() || keep_graph || graph_capture_active()
            || state_capture_active() || accelerator_backend_id() != BackendId::Rocm
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || reinterpret_cast<PyObject*>(type) != eager_tensor_type || type != Py_TYPE(src_obj)
            || !GET_INITED_FLAG(VarHolder, 1, dst_obj) || !GET_INITED_FLAG(VarHolder, 1, src_obj))
        return false;
    auto* dst = GET_RAW_PTR(VarHolder, dst_obj);
    auto* src = GET_RAW_PTR(VarHolder, src_obj);
    auto* a = dst->var;
    auto* b = src->var;
    if (a->mem_ptr || a->is_finished() || a->num <= 0 || dst->view || dst->views
            || a->share_src || a->capture_owners || !a->_outputs.empty()
            || a->dtype() != b->dtype() || a->shape != b->shape
            || !a->placement.explicit_backend || a->placement.device.backend != BackendId::Rocm
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    auto* producer = a->input();
    if (!producer || !producer->is_op(op_ids::empty()) || !tracing_fn) return false;
    static auto* check_key = PyUnicode_InternFromString("_check_inplace_autograd");
    static auto* copy_key = PyUnicode_InternFromString("_copy_into");
    static auto* view_key = PyUnicode_InternFromString("_copy_view_into");
    static auto* meta_key = PyUnicode_InternFromString("_jittor_torch_meta");
    static auto* wrapper_key = PyUnicode_InternFromString("_torch_wrapper_meta");
    auto* native_type = &PyjtVarHolder.ht_type;
    auto has_attr = [](PyObject* obj, PyObject* key) {
        auto** dict = _PyObject_GetDictPtr(obj);
        return (dict && *dict && PyDict_GetItem(*dict, key)) || _PyType_Lookup(Py_TYPE(obj), key);
    };
    if (type->tp_getattro != PyObject_GenericGetAttr
            || has_attr(dst_obj, wrapper_key) || has_attr(dst_obj, meta_key)
            || has_attr(src_obj, wrapper_key) || has_attr(src_obj, meta_key))
        return false;
    auto** attrs = _PyObject_GetDictPtr(dst_obj);
    for (auto* key : {check_key, copy_key, view_key}) {
        auto* writer = _PyType_Lookup(native_type, key);
        if (!writer || Py_TYPE(writer) != &PyMethodDescr_Type
                || _PyType_Lookup(type, key) != writer
                || (attrs && *attrs && PyDict_GetItem(*attrs, key)))
            return false;
    }
    PyObjHolder tracing;
    tracing.obj = PyObject_CallNoArgs(tracing_fn);
    if (!tracing.obj) throw std::runtime_error("cannot query step tracing state");
    if (tracing.obj != Py_False) return false;

    // Exactly the usual storage writer (including disjointness and storage
    // versions). Resolve both roots together, not all pending holder sinks.
    PyTensorFrontendScope frontend(Py_TYPE(dst_obj));
    sync({dst, src}, false, false);
    if (!dst->var->mem_ptr || !src->var->mem_ptr) return false;
    if (!dst->copy_view_into(src)) dst->copy_into(src, false);
    return true;
}
#endif


} // namespace jittor
