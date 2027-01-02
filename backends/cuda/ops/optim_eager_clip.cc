// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA eager multi-tensor norm and clip_grad_norm_ direct-exec dispatch.
// Compiled only on CUDA builds (IS_CUDA && !IS_COREX) and registered into core
// backend_dispatch hooks.

#include "ops/optim_eager_common.h"
#include "ops/dispatch_common.h"
#include "ops/backend_dispatch.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;
using namespace cuda_optim_eager_detail;

#if defined(IS_CUDA) && !defined(IS_COREX)
extern bool try_cuda_eager_eval_scalar_dag_to_var(Var* root, VarPtr& out_var);
#endif

namespace {

#if defined(IS_CUDA) && !defined(IS_COREX)

inline bool resolve_finished_cuda_norm_src(Var* src, const void*& out_ptr, int& out_dev_id) {
    if (!src || src->is_meta || src->flag(VarFlags::_execution_failed)
            || src->flag(VarFlags::_kept) || !src->is_contiguous())
        return false;
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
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
        break;
    }
    if (!sv || sv->flag(VarFlags::_execution_failed) || sv->flag(VarFlags::_kept)) return false;
    if (sv->num == 0) {
        out_ptr = nullptr;
        out_dev_id = -1;
        return true;
    }
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || !sv->allocator->is_cuda() || !sv->is_contiguous()) return false;
        const int d = sv->device_id < 0 ? allocation_device(sv->allocator).index : sv->device_id;
        if (d < 0 || d >= 64) return false;
        out_ptr = sv->mem_ptr;
        out_dev_id = d;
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
        if (base->mem_ptr && base->is_finished() && base->allocator && base->allocator->is_cuda()
                && base->is_contiguous() && !base->flag(VarFlags::_execution_failed)
                && !base->flag(VarFlags::_kept)) {
            Var* cur = sv;
            int vhops = 0;
            while (cur && cur != base && !cur->is_finished()) {
                if (++vhops > 16) return false;
                Op* cur_op = cur->input();
                if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                    return false;
                cur = cur_op->inputs().front();
            }
            if (cur == base && sv->share_offset >= 0
                    && static_cast<size_t>(sv->share_offset) + static_cast<size_t>(sv->size)
                        <= static_cast<size_t>(base->size)) {
                const int d = base->device_id < 0
                    ? allocation_device(base->allocator).index : base->device_id;
                if (d < 0 || d >= 64) return false;
                out_ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
                out_dev_id = d;
                return true;
            }
        }
    }
    return false;
}

PyObject* try_cuda_eager_clip_grad_norm_impl(PyObject* grads_obj, double max_norm,
                                             double eps, PyObject* result_type, double order) {
    if (keep_graph || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !PyList_CheckExact(grads_obj)
            || !PyType_Check(result_type)
            || !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(result_type), &PyjtVarHolder.ht_type)
            || (order != 2.0 && order != 1.0 && !std::isinf(order))
            || (std::isinf(order) && order < 0.0))
        Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(grads_obj);
    if (n <= 0 || n > std::numeric_limits<int>::max() - 63) Py_RETURN_NONE;

    const bool no_grad_mode = runtime_flag_no_grad();

    // Read-only eager norm mode (eps < 0): used by vector_norm / _foreach_norm
    // to run cuda_fast_multi_tensor_norm directly on already-finished CUDA
    // tensors (including .data / .detach() / contiguous views) without building
    // lazy graph ops or mutating inputs. eps <= -1.5 forces float64 output.
    if (eps < 0.0) {
        const bool force_f64 = (eps <= -1.5);
        const void* stack_ptrs[16];
        int64_t stack_numels[16];
        uint8_t stack_dtypes[16];
        vector<const void*> heap_ptrs;
        vector<int64_t> heap_numels;
        vector<uint8_t> heap_dtypes;
        const bool use_stack = (n <= 16);
        if (!use_stack) {
            heap_ptrs.reserve(static_cast<size_t>(n));
            heap_numels.reserve(static_cast<size_t>(n));
            heap_dtypes.reserve(static_cast<size_t>(n));
        }
        bool has_f32 = false, has_f16 = false, has_bf16 = false, has_f64 = false;
        int dev_id = -1;
        int active = 0;
        VarPtr eager_scalar_tmp;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* g_obj = PyList_GET_ITEM(grads_obj, i);
            if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj, true))
                Py_RETURN_NONE;
            auto* gh = GET_RAW_PTR(VarHolder, g_obj);
            Var* gv = gh->var;
            if (!gv || gv->is_meta) Py_RETURN_NONE;
            if (!no_grad_mode
                    && (gh->get_requires_grad()
                        || (!gv->is_stop_grad() && !gv->flag(VarFlags::_requires_grad_disabled))))
                Py_RETURN_NONE;
            const NanoString dt = gv->dtype();
            uint8_t dt_id = 255;
            if (dt == ns_float32) { dt_id = 0; has_f32 = true; }
            else if (dt == ns_float16) { dt_id = 1; has_f16 = true; }
            else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
            else if (dt == ns_float64) { dt_id = 3; has_f64 = true; }
            else Py_RETURN_NONE;

            const void* ptr = nullptr;
            int d = -1;
            if (!resolve_finished_cuda_norm_src(gv, ptr, d)) {
                if (n == 1 && !gv->is_finished() && gv->num == 1
                        && gv->dtype() == ns_float32 && gv->is_contiguous()
                        && try_cuda_eager_eval_scalar_dag_to_var(gv, eager_scalar_tmp)
                        && eager_scalar_tmp.ptr && eager_scalar_tmp->is_finished()
                        && eager_scalar_tmp->mem_ptr && eager_scalar_tmp->allocator
                        && eager_scalar_tmp->allocator->is_cuda()) {
                    ptr = eager_scalar_tmp->mem_ptr;
                    d = eager_scalar_tmp->device_id < 0
                        ? allocation_device(eager_scalar_tmp->allocator).index
                        : eager_scalar_tmp->device_id;
                } else {
                    Py_RETURN_NONE;
                }
            }
            if (gv->num > 0) {
                if (d < 0) Py_RETURN_NONE;
                if (dev_id < 0) dev_id = d;
                else if (dev_id != d) Py_RETURN_NONE;
                ++active;
            }
            if (use_stack) {
                stack_ptrs[i] = ptr;
                stack_numels[i] = gv->num;
                stack_dtypes[i] = dt_id;
            } else {
                heap_ptrs.push_back(ptr);
                heap_numels.push_back(gv->num);
                heap_dtypes.push_back(dt_id);
            }
        }
        if (dev_id < 0 || active == 0) Py_RETURN_NONE;
        const bool out_is_f64 = force_f64 || has_f64;
        const int out_kind = (!out_is_f64 && !has_f32 && has_f16 && !has_bf16) ? 1
            : ((!out_is_f64 && !has_f32 && !has_f16 && has_bf16) ? 2 : 0);
        const void* const* ptrs_data = use_stack ? stack_ptrs : heap_ptrs.data();
        const int64_t* numels_data = use_stack ? stack_numels : heap_numels.data();
        const uint8_t* dtypes_data = use_stack ? stack_dtypes : heap_dtypes.data();
        VarPtr total_norm;
        {
            FastEagerCudaScope scope(dev_id, true);
            total_norm = alloc_cuda_var(NanoVector(), out_is_f64 ? ns_float64 : ns_float32, dev_id, true);
            if (n == 1 && numels_data[0] == 1 && !out_is_f64 && dtypes_data[0] == 0) {
                cuda_fast_unary_f32(
                    FastUnaryOp::Abs,
                    static_cast<const float*>(ptrs_data[0]),
                    static_cast<float*>(total_norm->mem_ptr),
                    1, 0.0f, 0.0f, 0);
            } else {
                const int chunks = std::max(1, (active + 63) / 64);
                const size_t elem_sz = out_is_f64 ? sizeof(double) : sizeof(float);
                Device dev{BackendId::Cuda, dev_id};
                Allocation scratch(get_allocator(dev, true), static_cast<size_t>(chunks) * 512 * elem_sz);
                cuda_fast_multi_tensor_norm(
                    ptrs_data, numels_data, dtypes_data, static_cast<int>(n),
                    total_norm->mem_ptr, scratch.ptr, out_is_f64 ? 1 : 0, order == 2 ? 1 : 0, order);
            }
        }
        PyObjHolder norm_py(make_py_var_typed(
            reinterpret_cast<PyTypeObject*>(result_type), move(total_norm), false));
        if (!norm_py.obj) return nullptr;
        PyObjHolder kind_py(PyLong_FromLong(out_kind));
        if (!kind_py.obj) return nullptr;
        return PyTuple_Pack(2, norm_py.obj, kind_py.obj);
    }

    PyObjHolder grads_tuple(PyList_AsTuple(grads_obj));
    if (!grads_tuple.obj) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    // Phase 1: pre-validate and collect any pending contiguous CUDA grads so
    // they can be materialized in a single batch sync before the 2-kernel clip.
    vector<VarHolder*> pending_grads;
    bool pre_f32 = false, pre_f16 = false, pre_bf16 = false, pre_f64 = false;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj, true)) Py_RETURN_NONE;
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || gv->is_meta) Py_RETURN_NONE;
        if (!no_grad_mode
                && (gh->get_requires_grad()
                    || (!gv->is_stop_grad() && !gv->flag(VarFlags::_requires_grad_disabled))))
            Py_RETURN_NONE;
        if (gv->flag(VarFlags::_kept) || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous() || gv->capture_owners
                || (!gv->_outputs.empty() && var_outputs_block_inplace_write(gv)))
            Py_RETURN_NONE;
        const NanoString dt = gv->dtype();
        if (dt == ns_float32) pre_f32 = true;
        else if (dt == ns_float16) pre_f16 = true;
        else if (dt == ns_bfloat16) pre_bf16 = true;
        else if (dt == ns_float64) pre_f64 = true;
        else Py_RETURN_NONE;
        if (!gv->is_finished()) {
            if (gv->placement.explicit_backend && gv->placement.device.backend != BackendId::Cuda)
                Py_RETURN_NONE;
            pending_grads.push_back(gh);
        }
    }
    const int pre_out_kind = (!pre_f64 && !pre_f32 && pre_f16 && !pre_bf16) ? 1
        : ((!pre_f64 && !pre_f32 && !pre_f16 && pre_bf16) ? 2 : 0);
    if (order == 1 && pre_out_kind != 0) Py_RETURN_NONE;

    if (!pending_grads.empty()) {
        sync(pending_grads, false, false);
    }

    vector<VarHolder*> holders;
    holders.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n));
    vector<CudaWritableShareTarget> shared_targets;
    vector<StorageVersionPtr> peer_versions_to_invalidate;
    vector<const void*> const_ptrs;
    vector<void*> mut_ptrs;
    vector<int64_t> numels;
    vector<uint8_t> dtypes;
    const_ptrs.reserve(static_cast<size_t>(n));
    mut_ptrs.reserve(static_cast<size_t>(n));
    numels.reserve(static_cast<size_t>(n));
    dtypes.reserve(static_cast<size_t>(n));

    bool has_f32 = false, has_f16 = false, has_bf16 = false, has_f64 = false;
    int dev_id = -1;
    int active = 0;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || !holder_views_are_physical(gh)) Py_RETURN_NONE;
        if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous())
            Py_RETURN_NONE;
        if (!check_var_self_writable_fast(gv)) Py_RETURN_NONE;
        if (PREDICT_BRANCH_NOT_TAKEN(gv->share_next != nullptr)) {
            if (!gv->mem_ptr || !gv->allocator) Py_RETURN_NONE;
            const uintptr_t glo = reinterpret_cast<uintptr_t>(gv->mem_ptr);
            shared_targets.push_back({
                gv->allocator, gv->allocation, gv, glo, glo + static_cast<size_t>(gv->size)
            });
        }
        const NanoString dt = gv->dtype();
        uint8_t dt_id = 255;
        if (dt == ns_float32) { dt_id = 0; has_f32 = true; }
        else if (dt == ns_float16) { dt_id = 1; has_f16 = true; }
        else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
        else if (dt == ns_float64) { dt_id = 3; has_f64 = true; }
        else Py_RETURN_NONE;

        if (gv->num > 0) {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) Py_RETURN_NONE;
            const int d = gv->device_id < 0
                ? allocation_device(gv->allocator).index : gv->device_id;
            if (d < 0 || d >= 64) Py_RETURN_NONE;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) Py_RETURN_NONE;
            written_vars.push_back(gv);
            ++active;
        }
        holders.push_back(gh);
        const_ptrs.push_back(gv->mem_ptr);
        mut_ptrs.push_back(gv->mem_ptr);
        numels.push_back(gv->num);
        dtypes.push_back(dt_id);
    }

    if (dev_id < 0) Py_RETURN_NONE;
    if (active > 1) {
        struct ClipSpan { uintptr_t lo, hi; };
        vector<ClipSpan> spans;
        spans.reserve(static_cast<size_t>(active));
        for (size_t i = 0; i < mut_ptrs.size(); ++i) {
            if (numels[i] <= 0) continue;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(mut_ptrs[i]);
            const size_t elem_sz = (dtypes[i] == 3) ? 8 : ((dtypes[i] == 0) ? 4 : 2);
            spans.push_back({lo, lo + static_cast<size_t>(numels[i]) * elem_sz});
        }
        std::sort(spans.begin(), spans.end(),
                  [](const ClipSpan& a, const ClipSpan& b) { return a.lo < b.lo; });
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i - 1].hi > spans[i].lo) Py_RETURN_NONE;
        }
    }
    if (!validate_and_collect_cuda_share_rings(
            shared_targets, written_vars, peer_versions_to_invalidate))
        Py_RETURN_NONE;

    const bool out_is_f64 = has_f64;
    // out_kind: 0 = exact (f32 or f64), 1 = uniform f16, 2 = uniform bf16.
    const int out_kind = (!has_f64 && !has_f32 && has_f16 && !has_bf16) ? 1
        : ((!has_f64 && !has_f32 && !has_f16 && has_bf16) ? 2 : 0);

    // L1 can overflow when the accumulated sum is cast back to half.
    // Let the graph path scale with the same rounded scalar it returns.
    if (order == 1 && out_kind != 0) Py_RETURN_NONE;

    VarPtr total_norm;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            Py_RETURN_NONE;
        total_norm = alloc_cuda_var(NanoVector(), out_is_f64 ? ns_float64 : ns_float32, dev_id, true);
        const int chunks = std::max(1, (active + 63) / 64);
        const size_t elem_sz = out_is_f64 ? sizeof(double) : sizeof(float);
        Device dev{BackendId::Cuda, dev_id};
        Allocation scratch(get_allocator(dev, true), static_cast<size_t>(chunks) * 512 * elem_sz);
        cuda_fast_multi_tensor_norm(
            const_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(const_ptrs.size()),
            total_norm->mem_ptr, scratch.ptr, out_is_f64 ? 1 : 0, 1, order);
        cuda_fast_multi_tensor_clip_scale(
            mut_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(mut_ptrs.size()),
            total_norm->mem_ptr, out_is_f64 ? 3 : 0, max_norm, eps);
    }
    for (VarHolder* gh : holders) {
        gh->record_inplace_write();
    }
    invalidate_collected_peer_versions(peer_versions_to_invalidate);
    PyObjHolder norm_py(make_py_var_typed(
        reinterpret_cast<PyTypeObject*>(result_type), move(total_norm), false));
    if (!norm_py.obj) return nullptr;
    PyObjHolder kind_py(PyLong_FromLong(out_kind));
    if (!kind_py.obj) return nullptr;
    return PyTuple_Pack(2, norm_py.obj, kind_py.obj);
}

struct CudaEagerClipHooksRegistrar {
    CudaEagerClipHooksRegistrar() {
        register_cuda_eager_clip_grad_norm(try_cuda_eager_clip_grad_norm_impl);
    }
} g_cuda_eager_clip_hooks_registrar;

#endif  // defined(IS_CUDA) && !defined(IS_COREX)

} // namespace

namespace cuda_dispatch {
void register_optim_eager_clip() {}
} // namespace cuda_dispatch

} // namespace jittor
