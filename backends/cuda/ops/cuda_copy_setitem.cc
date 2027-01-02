// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "core/var_slices.h"
#include "ops/composite/getitem_op.h"

namespace jittor {
namespace cuda_decode_ops {
using namespace compat_fast_detail;

static bool try_cuda_lazy_setitem_basic(
    PyObject* self_obj, PyObject* slices_obj, VarHolder* src_holder
) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (!eager_tensor_type
            || Py_TYPE(self_obj) != reinterpret_cast<PyTypeObject*>(eager_tensor_type))
        return false;
    if (has_blocking_torch_wrapper_state(self_obj)) return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, self_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    // Skip when views exist so assign() never triggers O(N^2) view refreshes.
    if (dst_holder->view || dst_holder->views) return false;
    Var* dv = dst_holder->var;
    Var* sv = src_holder->var;
    if (!dv || !sv || dv == sv || sv->is_finished()
            || PREDICT_BRANCH_NOT_TAKEN(
                dv->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    if (dv->share_src || dv->capture_owners || dv->is_meta
            || dv->flag(VarFlags::_kept) || dv->flag(VarFlags::_execution_failed)
            || dv->num <= 0 || !dv->is_contiguous() || !var_targets_cuda(dv))
        return false;
    if (sv->num <= 0 || !sv->is_contiguous() || sv->is_meta
            || sv->flag(VarFlags::_kept) || sv->flag(VarFlags::_execution_failed)
            || sv->dtype() != dv->dtype())
        return false;
    if (sv->placement.explicit_backend && sv->placement.device.backend != BackendId::Cuda)
        return false;
    const NanoString dt = dv->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16
            && dt != ns_float64 && dt != ns_int32 && dt != ns_int64)
        return false;
    const int nd = static_cast<int>(dv->shape.size());
    if (nd <= 0 || nd > 8) return false;
    if (dv->holder != dst_holder || dst_holder->var_holder_prev != dst_holder
            || dst_holder->var_holder_next != dst_holder)
        return false;
    int dev_id = dv->device_id;
    if (dv->mem_ptr) {
        if (!dv->allocator || !dv->allocator->is_cuda()) return false;
        if (dev_id < 0) dev_id = allocation_device(dv->allocator).index;
        if (dev_id < 0) return false;
        if (dv->allocator != get_allocator(Device{BackendId::Cuda, dev_id}, false))
            return false;
    }
    if (dev_id >= 0 && sv->device_id >= 0 && sv->device_id != dev_id) return false;

    if (dv->input() && !dv->input()->saved_storage_versions.empty()) return false;
    for (Op* r : dv->_outputs) {
        if (!r->saved_storage_versions.empty()) return false;
    }

    auto ver = dv->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return false;

    std::unordered_set<Var*> accounted;
    accounted.reserve(32);
    accounted.insert(dv);
    Var* chain = dv;
    int chain_hops = 0;
    while (chain && !chain->is_finished() && ++chain_hops <= 64) {
        Op* in_op = chain->input();
        if (!in_op || in_op->_inputs.empty()) break;
        Var* prev = in_op->inputs().front();
        if (!prev || prev->holder != nullptr || prev->capture_owners) break;
        accounted.insert(prev);
        for (Op* r : prev->_outputs) {
            for (Var* out_v : r->outputs()) {
                if (out_v && out_v->holder == nullptr && !out_v->capture_owners) {
                    accounted.insert(out_v);
                }
            }
        }
        chain = prev;
    }
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (dv->share_next) {
            for (Var* m = dv->share_next; m != dv; m = m->share_next) {
                if (accounted.count(m)) continue;
                if (m->holder != nullptr || m->capture_owners) return false;
                accounted.insert(m);
            }
        }
    }
    for (Op* r : dv->_outputs) {
        for (Var* out_v : r->outputs()) {
            if (out_v && out_v->holder == nullptr && !out_v->capture_owners) {
                accounted.insert(out_v);
            }
        }
    }
    if (ver) {
        long expected_ver_refs = 1;
        for (Var* u : accounted) {
            if (u->peek_storage_version() == ver) ++expected_ver_refs;
        }
        if (ver.use_count() != expected_ver_refs) return false;
    }
    if (dv->autograd_alias && dv->autograd_alias->version) {
        const auto& aver = dv->autograd_alias->version;
        long expected_aver_refs = 0;
        for (Var* u : accounted) {
            if (u->autograd_alias && u->autograd_alias->version == aver)
                ++expected_aver_refs;
        }
        if (aver.use_count() != expected_aver_refs) return false;
    }

    PyObject* single_arr[1] = {slices_obj};
    PyObject* const* parts = single_arr;
    Py_ssize_t nparts = 1;
    if (PyTuple_CheckExact(slices_obj)) {
        nparts = PyTuple_GET_SIZE(slices_obj);
        parts = PySequence_Fast_ITEMS(slices_obj);
    }
    int ellipsis_pos = -1;
    int explicit_dims = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            if (ellipsis_pos >= 0) return false;
            ellipsis_pos = static_cast<int>(i);
        } else if (PySlice_Check(item)) {
            ++explicit_dims;
        } else if (PyLong_CheckExact(item) && !PyBool_Check(item)) {
            ++explicit_dims;
        } else {
            return false;
        }
    }
    if (explicit_dims > nd) return false;
    const int fill_dims = (ellipsis_pos >= 0) ? (nd - explicit_dims) : 0;

    int64_t starts[8], lens[8], steps[8];
    bool is_int_axis[8];
    NanoVector expected_shape;
    int axis = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            for (int k = 0; k < fill_dims; ++k) {
                starts[axis] = 0;
                lens[axis] = dv->shape[axis];
                steps[axis] = 1;
                is_int_axis[axis] = false;
                expected_shape.push_back(dv->shape[axis]);
                ++axis;
            }
            continue;
        }
        const int64_t dim_len = dv->shape[axis];
        if (PyLong_CheckExact(item)) {
            int64 idx = 0;
            if (!exact_int(item, idx)) { PyErr_Clear(); return false; }
            if (idx < 0) idx += dim_len;
            if (idx < 0 || idx >= dim_len) return false;
            starts[axis] = idx;
            lens[axis] = 1;
            steps[axis] = 1;
            is_int_axis[axis] = true;
            ++axis;
        } else {
            auto* sl = reinterpret_cast<PySliceObject*>(item);
            if ((sl->start != Py_None && (!PyLong_CheckExact(sl->start) || PyBool_Check(sl->start)))
                    || (sl->stop != Py_None && (!PyLong_CheckExact(sl->stop) || PyBool_Check(sl->stop)))
                    || (sl->step != Py_None && (!PyLong_CheckExact(sl->step) || PyBool_Check(sl->step))))
                return false;
            Py_ssize_t s_start = 0, s_stop = 0, s_step = 0, s_len = 0;
            if (PySlice_GetIndicesEx(item, static_cast<Py_ssize_t>(dim_len),
                                     &s_start, &s_stop, &s_step, &s_len) < 0) {
                PyErr_Clear();
                return false;
            }
            if (s_step <= 0 || s_len <= 0) return false;
            starts[axis] = static_cast<int64_t>(s_start);
            lens[axis] = static_cast<int64_t>(s_len);
            steps[axis] = static_cast<int64_t>(s_step);
            is_int_axis[axis] = false;
            expected_shape.push_back(static_cast<int64>(s_len));
            ++axis;
        }
    }
    while (axis < nd) {
        starts[axis] = 0;
        lens[axis] = dv->shape[axis];
        steps[axis] = 1;
        is_int_axis[axis] = false;
        expected_shape.push_back(dv->shape[axis]);
        ++axis;
    }
    if (sv->shape != expected_shape) return false;

    VarSlices vs(nd);
    for (int d = 0; d < nd; ++d) {
        if (is_int_axis[d]) {
            vs.slices[d].set_int(starts[d]);
        } else {
            const int64 stop = starts[d] + (lens[d] - 1) * steps[d] + 1;
            vs.slices[d].slice = Slice{starts[d], stop, steps[d], 0};
        }
    }
    static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
    VarHolder updated(make_setitem(dv, std::move(vs), sv, ns_void));
    if (runtime_flag_no_grad() || (dv->is_stop_grad() && sv->is_stop_grad())) {
        updated.var->set_stop_grad();
    }
    dst_holder->assign(&updated);
    PyObject** dict_ptr = _PyObject_GetDictPtr(self_obj);
    PyObject* dst_dict = dict_ptr ? *dict_ptr : nullptr;
    if (dst_dict && PyDict_CheckExact(dst_dict)) {
        static PyObject* k_widen = PyUnicode_InternFromString("_jt_widen_f64_src");
        if (PyDict_GetItem(dst_dict, k_widen) != nullptr) {
            PyDict_DelItem(dst_dict, k_widen);
            PyErr_Clear();
        }
    }
    return true;
}

bool cuda_fast_setitem_basic(PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj) {
    if (!is_plain_frontend_var(value_obj)) {
        if (PyBool_Check(value_obj) || PyLong_CheckExact(value_obj) || PyFloat_CheckExact(value_obj)) {
            return try_cuda_fast_setitem_scalar_fill(self_obj, slices_obj, value_obj);
        }
        return false;
    }
    if (has_blocking_torch_wrapper_state(value_obj))
        return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, value_obj);
    if (!var_holder_is_detached_or_no_grad(src_holder)) return false;

    if (src_holder->var && !src_holder->var->is_finished()) {
        if (try_cuda_eager_scalar_expr_setitem(self_obj, slices_obj, value_obj, src_holder))
            return true;
        if (!src_holder->var->is_finished()
                && try_cuda_lazy_setitem_basic(self_obj, slices_obj, src_holder))
            return true;
    }

    MutableCudaDst dst;
    if (!resolve_cuda_mutable_dst(self_obj, dst)) return false;
    Var* dv = dst.var;
    const int nd = static_cast<int>(dv->shape.size());
    const int eb = static_cast<int>(dv->dsize());
    if (nd <= 0 || nd > 8 || (eb != 1 && eb != 2 && eb != 4 && eb != 8))
        return false;

    Var* sv = src_holder->var;
    if (!sv || sv->dtype() != dv->dtype() || sv->num <= 0)
        return false;

    // Parse basic index spec: single int/slice/Ellipsis or tuple thereof (no None, no bool, step >= 1).
    PyObject* single_arr[1] = {slices_obj};
    PyObject* const* parts = single_arr;
    Py_ssize_t nparts = 1;
    if (PyTuple_CheckExact(slices_obj)) {
        nparts = PyTuple_GET_SIZE(slices_obj);
        parts = PySequence_Fast_ITEMS(slices_obj);
    }
    int ellipsis_pos = -1;
    int explicit_dims = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            if (ellipsis_pos >= 0) return false;
            ellipsis_pos = static_cast<int>(i);
        } else if (PySlice_Check(item)) {
            ++explicit_dims;
        } else if (PyLong_CheckExact(item) && !PyBool_Check(item)) {
            ++explicit_dims;
        } else {
            return false;
        }
    }
    if (explicit_dims > nd) return false;
    const int fill_dims = (ellipsis_pos >= 0) ? (nd - explicit_dims) : 0;

    int64_t starts[8], lens[8], steps[8], dst_strides[8];
    NanoVector expected_shape;
    int axis = 0;
    for (Py_ssize_t i = 0; i < nparts; ++i) {
        PyObject* item = parts[i];
        if (item == Py_Ellipsis) {
            for (int k = 0; k < fill_dims; ++k) {
                starts[axis] = 0;
                lens[axis] = dv->shape[axis];
                steps[axis] = 1;
                expected_shape.push_back(dv->shape[axis]);
                ++axis;
            }
            continue;
        }
        const int64_t dim_len = dv->shape[axis];
        if (PyLong_CheckExact(item)) {
            int64 idx = 0;
            if (!exact_int(item, idx)) { PyErr_Clear(); return false; }
            if (idx < 0) idx += dim_len;
            if (idx < 0 || idx >= dim_len) return false;
            starts[axis] = idx;
            lens[axis] = 1;
            steps[axis] = 1;
            ++axis;
        } else {
            auto* sl = reinterpret_cast<PySliceObject*>(item);
            if ((sl->start != Py_None && (!PyLong_CheckExact(sl->start) || PyBool_Check(sl->start)))
                    || (sl->stop != Py_None && (!PyLong_CheckExact(sl->stop) || PyBool_Check(sl->stop)))
                    || (sl->step != Py_None && (!PyLong_CheckExact(sl->step) || PyBool_Check(sl->step))))
                return false;
            Py_ssize_t s_start = 0, s_stop = 0, s_step = 0, s_len = 0;
            if (PySlice_GetIndicesEx(item, static_cast<Py_ssize_t>(dim_len),
                                     &s_start, &s_stop, &s_step, &s_len) < 0) {
                PyErr_Clear();
                return false;
            }
            if (s_step <= 0 || s_len <= 0) return false;
            starts[axis] = static_cast<int64_t>(s_start);
            lens[axis] = static_cast<int64_t>(s_len);
            steps[axis] = static_cast<int64_t>(s_step);
            expected_shape.push_back(static_cast<int64>(s_len));
            ++axis;
        }
    }
    while (axis < nd) {
        starts[axis] = 0;
        lens[axis] = dv->shape[axis];
        steps[axis] = 1;
        expected_shape.push_back(dv->shape[axis]);
        ++axis;
    }

    if (sv->shape != expected_shape) return false;

    ReadyCudaSrc rsrc;
    Var* pending_root = nullptr;
    if (!resolve_cuda_readable_src(sv, expected_shape, dst.dev_id, false, rsrc, &pending_root)) {
        if (!pending_root) return false;
        VarHolder root_holder(pending_root);
        root_holder.sync(false, false);
        if (!resolve_cuda_mutable_dst(self_obj, dst)) return false;
        dv = dst.var;
        if (!resolve_cuda_readable_src(sv, expected_shape, dst.dev_id, false, rsrc, nullptr))
            return false;
    }
    if (rsrc.dtype != dv->dtype()) return false;
    // Decline self-aliasing writes (e.g. x[1:] = x[:-1]) to preserve exact overlap semantics.
    if (dst.alloc == rsrc.alloc && dst.allocation == rsrc.allocation)
        return false;

    int64_t st = 1;
    for (int d = nd - 1; d >= 0; --d) {
        dst_strides[d] = st;
        int64_t next_st = 0;
        if (__builtin_mul_overflow(st, static_cast<int64_t>(dv->shape[d]), &next_st))
            return false;
        st = next_st;
    }

    FastEagerCudaScope scope(dst.dev_id, true);
    note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_slice_write_nd", dst.dev_id, sv->size);
    cuda_fast_slice_write_nd(dst.ptr, rsrc.ptr, dst_strides, starts, lens, steps, nd, eb);
    return true;
}

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
