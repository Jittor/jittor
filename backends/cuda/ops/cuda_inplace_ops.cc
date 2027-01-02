// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "core/var_slices.h"
#include "ops/binary_op.h"
#include "ops/unary_op.h"
#include "ops/composite/clone_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/getitem_op.h"
#include <limits>

namespace jittor {
namespace cuda_decode_ops {
using namespace compat_fast_detail;

bool cuda_fast_inplace_add(PyObject* dst_obj, PyObject* src_obj, double alpha) {
    if (!compat_fast_detail::f64_fits_f32(alpha)) return false;
    if (!is_plain_frontend_var(src_obj) || has_blocking_torch_wrapper_state(src_obj, true)) return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    if (!compat_fast_detail::var_holder_is_detached_or_no_grad(src_holder)) return false;
    compat_fast_detail::MutableCudaDst dst;
    if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
    const int dst_dt_id = compat_fast_detail::float_dtype_id(dst.var->dtype());
    if (dst_dt_id < 0) return false;
    Var* src = src_holder->var;
    if (!src) return false;
    const bool bool_src = (dst_dt_id == 0 && src->dtype() == ns_bool && alpha == 1.0
        && (src->shape == dst.var->shape
            || (dst.var->num == 1 && src->shape.size() == 0 && src->num == 1)));
    if (!bool_src) {
        if (src->shape != dst.var->shape || compat_fast_detail::float_dtype_id(src->dtype()) < 0)
            return false;
        if (dst_dt_id != 0 && src->dtype() != dst.var->dtype())
            return false;
    }
    const NanoVector expected_src_shape = bool_src ? src->shape : dst.var->shape;
    const bool allow_float_cast = (dst_dt_id == 0 && !bool_src);

    compat_fast_detail::ReadyCudaSrc rsrc;
    bool bool_invert = false;
    bool resolved_src = false;
    if (bool_src && !src->is_finished()) {
        if (auto* uop = dynamic_cast<UnaryOp*>(src->input())) {
            if (uop->ns == ns_logical_not && !uop->layout_value
                    && !op_has_control_deps(uop) && uop->_inputs.size() == 1
                    && uop->x && uop->x->dtype() == ns_bool
                    && uop->x->shape == expected_src_shape
                    && uop->x->is_finished()) {
                if (compat_fast_detail::resolve_cuda_readable_src(
                        uop->x, expected_src_shape, dst.dev_id, false, rsrc, nullptr)) {
                    bool_invert = true;
                    resolved_src = true;
                }
            }
        }
    }
    Var* pending_root = nullptr;
    if (!resolved_src && !compat_fast_detail::resolve_cuda_readable_src(
            src, expected_src_shape, dst.dev_id, allow_float_cast, rsrc, &pending_root)) {
        if (!pending_root) return false;
        // Materialize only the unwrapped source tensor (skipping redundant
        // cast/detach/view/add ops and temporary buffers) and re-validate dst.
        VarHolder root_holder(pending_root);
        root_holder.sync(false, false);
        if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
        src = src_holder->var;
        if (!src) return false;
        if (bool_src && (src->dtype() != ns_bool || src->shape != expected_src_shape))
            return false;
        if (!compat_fast_detail::resolve_cuda_readable_src(
                src, expected_src_shape, dst.dev_id, allow_float_cast, rsrc, nullptr))
            return false;
    }
    int src_dt_id = -1;
    if (bool_src) {
        if (rsrc.dtype != ns_bool) return false;
        src_dt_id = bool_invert ? 4 : 3;
    } else {
        src_dt_id = compat_fast_detail::float_dtype_id(rsrc.dtype);
        if (src_dt_id < 0) return false;
        if (dst_dt_id != 0 && src_dt_id != dst_dt_id) return false;
    }

    const size_t src_bytes = static_cast<size_t>(dst.var->num) * rsrc.dtype.dsize();
    if (dst.alloc == rsrc.alloc && dst.allocation == rsrc.allocation) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst.ptr);
        auto src_addr = reinterpret_cast<uintptr_t>(rsrc.ptr);
        const bool exact_same = (src_dt_id == dst_dt_id && dst.ptr == rsrc.ptr);
        if (!exact_same
                && !(dst_addr + static_cast<size_t>(dst.var->size) <= src_addr
                     || src_addr + src_bytes <= dst_addr))
            return false;
    }

    FastEagerCudaScope scope(dst.dev_id);
    compat_fast_detail::note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_inplace_add", dst.dev_id, dst.var->size);
    if (dst_dt_id == 0) {
        cuda_fast_inplace_add_f32(
            static_cast<float*>(dst.ptr), rsrc.ptr, src_dt_id,
            static_cast<float>(alpha), dst.var->num);
    } else {
        cuda_fast_inplace_add_same16(
            dst.ptr, rsrc.ptr, dst_dt_id,
            static_cast<float>(alpha), dst.var->num);
    }
    return true;
}

bool cuda_fast_inplace_mul_scalar(PyObject* dst_obj, PyObject* scale_obj) {
    if (is_plain_frontend_var(dst_obj)
            && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0) {
        auto* dh = GET_RAW_PTR(VarHolder, dst_obj);
        if (dh && dh->var && !dh->var->is_finished()
                && dh->var->_outputs.empty() && dh->var->num > 0
                && !dh->var->flag(VarFlags::_kept) && !dh->var->flag(VarFlags::_execution_failed)
                && var_targets_cuda(dh->var)
                && compat_fast_detail::float_dtype_id(dh->var->dtype()) >= 0
                && compat_fast_detail::var_holder_is_detached_or_no_grad(dh)) {
            bool can_materialize = !dh->var->share_src
                && !has_blocking_torch_wrapper_state(dst_obj, true);
            VarHolder* owner_to_sync = nullptr;
            if (!can_materialize) {
                PyObject** dict_ptr = _PyObject_GetDictPtr(dst_obj);
                if (dict_ptr && *dict_ptr) {
                    static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
                    static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
                    static PyObject* k_attr_data_path = PyUnicode_InternFromString("data_path");
                    static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
                    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
                    PyObject* d = *dict_ptr;
                    PyObject* meta = PyDict_GetItem(d, k_wrapper_meta);
                    PyObject* state = PyDict_GetItem(d, k_obj_state);
                    auto* cop = dynamic_cast<CloneOp*>(dh->var->input());
                    if ((!meta || meta == Py_None) && state && cop && !cop->_inputs.empty()) {
                        PyObjHolder owner(PyObject_GetAttr(state, k_attr_data_owner));
                        PyObjHolder path(PyObject_GetAttr(state, k_attr_data_path));
                        PyObjHolder force_cpu(PyObject_GetAttr(state, k_attr_force_cpu));
                        if (!owner.obj || !path.obj || !force_cpu.obj) {
                            PyErr_Clear();
                        } else if (owner.obj != Py_None && owner.obj != dst_obj
                                && is_plain_frontend_var(owner.obj)
                                && PyTuple_CheckExact(path.obj) && PyTuple_GET_SIZE(path.obj) == 0
                                && PyObject_IsTrue(force_cpu.obj) == 0) {
                            auto* oh = GET_RAW_PTR(VarHolder, owner.obj);
                            Var* ov = oh ? oh->var : nullptr;
                            if (ov && !ov->is_finished() && !oh->view && !oh->views
                                    && !ov->share_src && !ov->capture_owners
                                    && !ov->flag(VarFlags::_kept)
                                    && !ov->flag(VarFlags::_execution_failed)
                                    && ov->is_contiguous() && ov->num == dh->var->num
                                    && ov->shape == dh->var->shape
                                    && ov->dtype() == dh->var->dtype()
                                    && cop->inputs().front() == ov
                                    && (!dh->var->share_src || dh->var->share_src == ov)) {
                                can_materialize = true;
                                owner_to_sync = oh;
                            }
                        } else if (PyErr_Occurred()) {
                            PyErr_Clear();
                        }
                    }
                }
            }
            if (can_materialize) {
                VarHolder* pending_scale = nullptr;
                if (is_plain_frontend_var(scale_obj) && !has_blocking_torch_wrapper_state(scale_obj)) {
                    auto* sh0 = GET_RAW_PTR(VarHolder, scale_obj);
                    Var* sv0 = sh0 ? sh0->var : nullptr;
                    if (sv0 && !sv0->is_finished() && sv0->num == 1
                            && (sv0->dtype() == ns_float32 || sv0->dtype() == ns_float64)
                            && !sv0->flag(VarFlags::_execution_failed)
                            && (!sv0->placement.explicit_backend || sv0->placement.device.backend == BackendId::Cuda)
                            && compat_fast_detail::var_holder_is_detached_or_no_grad(sh0)) {
                        pending_scale = sh0;
                    }
                }
                if (pending_scale) {
                    if (try_cuda_eager_eval_scalar_dag(pending_scale)) {
                        pending_scale = nullptr;
                    }
                }
                if (try_cuda_eager_materialize_flat_cat(dh, owner_to_sync)) {
                    if (pending_scale && !pending_scale->var->is_finished()) {
                        pending_scale->sync(false, false);
                    }
                } else {
                vector<VarHolder*> to_sync;
                if (owner_to_sync) {
                    to_sync.push_back(owner_to_sync);
                    // Also finish any zero-copy CloneOp sibling aliases (such as
                    // `param.grad = flat_grad` detached clones) in the same batch
                    // so they share storage immediately without blocking inplace mul.
                    Var* ov = owner_to_sync->var;
                    for (Op* out_op : ov->_outputs) {
                        auto* sib_cop = dynamic_cast<CloneOp*>(out_op);
                        if (!sib_cop || sib_cop->_outputs.empty()) continue;
                        Var* cv = sib_cop->outputs().front();
                        if (cv && cv != dh->var && !cv->is_finished() && cv->holder
                                && cv->_outputs.empty() && !cv->capture_owners
                                && !cv->flag(VarFlags::_kept)) {
                            to_sync.push_back(cv->holder);
                        }
                    }
                }
                to_sync.push_back(dh);
                if (pending_scale) to_sync.push_back(pending_scale);
                sync(to_sync, false, false);
                }
            }
        }
    }
    compat_fast_detail::MutableCudaDst dst;
    if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
    const int dt_id = compat_fast_detail::float_dtype_id(dst.var->dtype());
    if (dt_id < 0) return false;
    if ((PyFloat_Check(scale_obj) || (PyLong_Check(scale_obj) && !PyBool_Check(scale_obj)))) {
        double scale = PyFloat_AsDouble(scale_obj);
        if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        if (!compat_fast_detail::f64_fits_f32(scale)) return false;
        if (scale == 1.0) {
            compat_fast_detail::note_cuda_mutable_dst_written(dst);
            return true;
        }
        FastEagerCudaScope scope(dst.dev_id);
        compat_fast_detail::note_cuda_mutable_dst_written(dst);
        StepTraceDirectOpScope trace("cuda_fast_inplace_mul_scalar", dst.dev_id, dst.var->size);
        ::jittor::cuda_fast_inplace_mul_scalar(dst.ptr, dt_id, static_cast<float>(scale), dst.var->num);
        return true;
    }
    if (!is_plain_frontend_var(scale_obj) || has_blocking_torch_wrapper_state(scale_obj)) return false;
    auto* sh = GET_RAW_PTR(VarHolder, scale_obj);
    if (!compat_fast_detail::var_holder_is_detached_or_no_grad(sh)) return false;
    Var* sv = sh->var;
    const bool is_f32 = sv && sv->dtype() == ns_float32;
    const bool is_f64 = sv && sv->dtype() == ns_float64;
    if (!sv || sv->num != 1 || sv->shape.size() > dst.var->shape.size()
            || (!is_f32 && !is_f64)
            || sv->flag(VarFlags::_execution_failed)) return false;
    if (sv->placement.explicit_backend && sv->placement.device.backend != BackendId::Cuda)
        return false;
    if (!sv->is_finished()) {
        if (try_cuda_eager_eval_scalar_dag(sh)) {
            sv = sh->var;
        } else {
            sh->sync(false, false);
            sv = sh->var;
            if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
        }
    }
    if (!sv->mem_ptr || !sv->is_finished() || !sv->allocator || !sv->allocator->is_cuda()
            || sv->flag(VarFlags::_execution_failed))
        return false;
    const int sdev = sv->device_id < 0 ? allocation_device(sv->allocator).index : sv->device_id;
    if (sdev != dst.dev_id) return false;
    if (dst.alloc == sv->allocator && dst.allocation == sv->allocation) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst.ptr);
        auto s_addr = reinterpret_cast<uintptr_t>(sv->mem_ptr);
        if (!(dst_addr + static_cast<size_t>(dst.var->size) <= s_addr
                || s_addr + static_cast<size_t>(sv->size) <= dst_addr))
            return false;
    }
    FastEagerCudaScope scope(dst.dev_id);
    compat_fast_detail::note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_inplace_mul_scalar", dst.dev_id, dst.var->size);
    if (is_f32) {
        cuda_fast_inplace_mul_scalar_ptr(
            dst.ptr, dt_id, static_cast<const float*>(sv->mem_ptr), dst.var->num);
    } else {
        cuda_fast_inplace_mul_scalar_ptr_f64(
            dst.ptr, dt_id, static_cast<const double*>(sv->mem_ptr), dst.var->num);
    }
    return true;
}

bool cuda_fast_inplace_div_scalar(PyObject* dst_obj, PyObject* divisor_obj) {
    if (!(PyFloat_Check(divisor_obj) || (PyLong_Check(divisor_obj) && !PyBool_Check(divisor_obj))))
        return false;
    double divisor = PyFloat_AsDouble(divisor_obj);
    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
    if (!compat_fast_detail::f64_fits_f32(divisor)) return false;
    if (is_plain_frontend_var(dst_obj) && !has_blocking_torch_wrapper_state(dst_obj, true)) {
        auto* dh = GET_RAW_PTR(VarHolder, dst_obj);
        if (dh && dh->var && !dh->var->is_finished() && !dh->var->mem_ptr
                && !dh->view && !dh->views && !dh->var->share_src && !dh->var->share_next
                && dh->var->holder == dh && dh->var->_outputs.empty()
                && dh->var->is_contiguous() && dh->var->is_stop_grad()
                && !dh->get_requires_grad()) {
            auto ver = dh->var->peek_storage_version();
            const bool unaliased_ver = !ver
                || (ver.use_count() == 2
                    && !ver->externally_visible.load(std::memory_order_relaxed));
            const bool unaliased_aa = !dh->var->autograd_alias
                || (dh->var->autograd_alias.use_count() == 1
                    && dh->var->autograd_alias->version.use_count() == 1);
            if (unaliased_ver && unaliased_aa) {
                // Defer fresh unaliased lazy intermediates (such as
                // `x.new_empty(shape).bernoulli_(p).div_(p)`) to the lazy graph
                // path instead of flushing the GPU pipeline mid-forward.
                return false;
            }
        }
        if (dh && dh->var && !dh->var->is_finished() && !dh->var->share_src
                && dh->var->_outputs.empty() && dh->var->num > 0
                && !dh->var->flag(VarFlags::_kept) && !dh->var->flag(VarFlags::_execution_failed)
                && !keep_graph && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && var_targets_cuda(dh->var)
                && compat_fast_detail::float_dtype_id(dh->var->dtype()) >= 0
                && compat_fast_detail::var_holder_is_detached_or_no_grad(dh)) {
            dh->sync(false, false);
        }
    }
    compat_fast_detail::MutableCudaDst dst;
    if (!compat_fast_detail::resolve_cuda_mutable_dst(dst_obj, dst)) return false;
    const int dt_id = compat_fast_detail::float_dtype_id(dst.var->dtype());
    if (dt_id < 0) return false;
    if (divisor == 1.0) {
        compat_fast_detail::note_cuda_mutable_dst_written(dst);
        return true;
    }
    FastEagerCudaScope scope(dst.dev_id);
    compat_fast_detail::note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_inplace_div_scalar", dst.dev_id, dst.var->size);
    ::jittor::cuda_fast_inplace_div_scalar(dst.ptr, dt_id, static_cast<float>(divisor), dst.var->num);
    return true;
}

bool cuda_fast_inplace_arith(
    PyObject* dst_obj, PyObject* other_obj,
    double alpha, bool alpha_is_int, int64_t alpha_i64, int op_code
) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || !is_plain_frontend_var(dst_obj)
            || has_blocking_torch_wrapper_state(dst_obj))
        return false;

    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    Var* dst = dst_holder->var;
    if (dst && PREDICT_BRANCH_NOT_TAKEN(
            dst->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    const bool no_grad_now = runtime_flag_no_grad();
    if (!no_grad_now && (dst_holder->get_requires_grad() || !dst->is_stop_grad()))
        return false;
    if (!dst->mem_ptr || !dst->is_finished() || !dst->allocator
            || !dst->allocator->is_cuda() || !dst->is_contiguous()
            || dst->num <= 0
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed))
        return false;
    if (dst->placement.explicit_backend && dst->placement.device.backend != BackendId::Cuda)
        return false;
    if (dst_holder->view || dst_holder->views || dst->share_src
            || dst->capture_owners || !dst->_outputs.empty())
        return false;

    const NanoString dt = dst->dtype();
    int dtype_id = -1;
    if (dt == ns_float32) dtype_id = 0;
    else if (dt == ns_float16) dtype_id = 1;
    else if (dt == ns_bfloat16) dtype_id = 2;
    else if (dt == ns_int32 && op_code != 3) dtype_id = 3;
    else if (dt == ns_int64 && op_code != 3) dtype_id = 4;
    else return false;

    auto ver = dst->peek_storage_version();
    if (ver && (ver.use_count() > 2
            || ver->externally_visible.load(std::memory_order_relaxed)))
        return false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (dst->share_next) return false;
    }

    const int dev_id = dst->device_id < 0
        ? allocation_device(dst->allocator).index : dst->device_id;
    if (dev_id < 0) return false;

    static const char* kScalarTraceNames[4] = {
        "cuda_fast_inplace_add_scalar", "cuda_fast_inplace_sub_scalar",
        "cuda_fast_inplace_mul_scalar", "cuda_fast_inplace_div_scalar"
    };
    static const char* kTensorTraceNames[4] = {
        "cuda_fast_inplace_add", "cuda_fast_inplace_sub",
        "cuda_fast_inplace_mul", "cuda_fast_inplace_div"
    };
    const FastInplaceOp fop = static_cast<FastInplaceOp>(op_code);

    // Case 1: Python scalar operand (int or float, excluding bool)
    if (!PyBool_Check(other_obj) && (PyLong_CheckExact(other_obj) || PyFloat_CheckExact(other_obj))) {
        double val_d = 0.0;
        int64_t val_i64 = 0;
        if (dtype_id >= 3) {
            if (!PyLong_CheckExact(other_obj) || !alpha_is_int) return false;
            int ovf = 0;
            long long ov = PyLong_AsLongLongAndOverflow(other_obj, &ovf);
            if (ovf != 0 || PyErr_Occurred()) { PyErr_Clear(); return false; }
            if (op_code == 0 || op_code == 1) {
                __int128 prod = static_cast<__int128>(ov) * static_cast<__int128>(alpha_i64);
                if (prod < INT64_MIN || prod > INT64_MAX) return false;
                val_i64 = static_cast<int64_t>(prod);
            } else {
                val_i64 = static_cast<int64_t>(ov);
            }
            if (dtype_id == 3 && (val_i64 < INT32_MIN || val_i64 > INT32_MAX)) return false;
            val_d = static_cast<double>(val_i64);
        } else {
            double raw = PyFloat_CheckExact(other_obj)
                ? PyFloat_AS_DOUBLE(other_obj)
                : PyLong_AsDouble(other_obj);
            if (PyErr_Occurred()) { PyErr_Clear(); return false; }
            val_d = (op_code == 0 || op_code == 1) ? (raw * alpha) : raw;
        }
        EagerCudaStreamScope stream_scope(dev_id);
        if (ver) dst->note_storage_mutation();
        ++*dst_holder->ensure_autograd_alias()->version;
        StepTraceDirectOpScope trace(kScalarTraceNames[op_code], dev_id, dst->size);
        cuda_fast_inplace_scalar(fop, dst->mem_ptr, val_d, val_i64, dst->num, dtype_id);
        return true;
    }

    // Case 2: Same-shape, same-dtype contiguous finished CUDA tensor operand
    if (is_plain_frontend_var(other_obj) && !has_blocking_torch_wrapper_state(other_obj, true)) {
        auto* src_holder = GET_RAW_PTR(VarHolder, other_obj);
        Var* src = src_holder->var;
        if (!no_grad_now && (src_holder->get_requires_grad() || !src->is_stop_grad()))
            return false;
        if (!src->mem_ptr || !src->is_finished() || !src->allocator
                || !src->allocator->is_cuda() || !src->is_contiguous()
                || src->dtype() != dt || src->shape != dst->shape
                || src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed))
            return false;
        if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
            return false;
        const int src_dev = src->device_id < 0
            ? allocation_device(src->allocator).index : src->device_id;
        if (src_dev != dev_id) return false;
        if (dtype_id >= 3 && !alpha_is_int) return false;
        if (dtype_id == 3 && (alpha_i64 < INT32_MIN || alpha_i64 > INT32_MAX)) return false;
        if (dst->mem_ptr != src->mem_ptr && dst->allocator == src->allocator
                && dst->allocation == src->allocation) {
            auto dst_addr = reinterpret_cast<uintptr_t>(dst->mem_ptr);
            auto src_addr = reinterpret_cast<uintptr_t>(src->mem_ptr);
            if (!(dst_addr + dst->size <= src_addr || src_addr + dst->size <= dst_addr))
                return false;
        }
        EagerCudaStreamScope stream_scope(dev_id);
        if (ver) dst->note_storage_mutation();
        ++*dst_holder->ensure_autograd_alias()->version;
        StepTraceDirectOpScope trace(kTensorTraceNames[op_code], dev_id, dst->size);
        cuda_fast_inplace_tensor(fop, dst->mem_ptr, src->mem_ptr, alpha, alpha_i64, dst->num, dtype_id);
        return true;
    }
    return false;
}

PyObject* cuda_fast_narrow(PyObject* self_obj, int64 dim, int64 start, int64 length) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || !is_plain_frontend_var(self_obj)
            || has_blocking_torch_wrapper_state(self_obj, true))
        return none();
    auto* self_holder = GET_RAW_PTR(VarHolder, self_obj);
    if (!var_holder_is_non_trainable_for_view(self_holder))
        return none();
    Var* src = self_holder->var;
    const int nd = src->shape.size();
    if (nd <= 0 || nd > 10 || !src->mem_ptr || !src->is_finished() || !src->allocator
            || !src->allocator->is_cuda() || !src->is_contiguous())
        return none();
    if (src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed)) return none();
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
        return none();
    if (dim < 0) dim += nd;
    if (dim != 0) return none();
    const int64 axis_len = src->shape[0];
    if (start < 0) start += axis_len;
    if (start < 0 || length <= 0 || start > axis_len || length > axis_len - start) return none();

    int64 row_elems = 1;
    for (int i = 1; i < nd; ++i) row_elems *= src->shape[i];
    if (row_elems <= 0) return none();
    const size_t elem_bytes = src->dsize();
    const size_t rel_bytes = static_cast<size_t>(start) * static_cast<size_t>(row_elems) * elem_bytes;
    NanoVector out_shape;
    out_shape.push_back(length);
    for (int i = 1; i < nd; ++i) out_shape.push_back(src->shape[i]);
    int64 stride_buf[10];
    int64 st = 1;
    for (int i = nd - 1; i >= 0; --i) {
        stride_buf[i] = st;
        st *= out_shape[i];
    }
    NanoVector out_strides;
    for (int i = 0; i < nd; ++i) out_strides.push_back(stride_buf[i]);

    VarPtr vp(out_shape, src->dtype());
    if (!materialize_shared_storage_alias(
            vp.ptr, src, static_cast<int64>(rel_bytes),
            /*share_version=*/true, /*inherit_placement=*/true))
        return none();
    PyTensorFrontendScope frontend_scope(self_obj, nullptr, 0, false);
    vp->set_flag(VarFlags::_stop_fuse, 1);
    if (autograd_policy.stop_outputs_when_inputs_stopped
            && (vp->dtype().is_float() || vp->dtype().is_complex())) {
        vp->flags.set(NodeFlags::_stop_grad, 0);
    } else {
        vp->set_stop_grad();
    }
    vp->finish_pending_liveness();

    PyTypeObject* wrap_type = Py_TYPE(self_obj);
    if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
    PyObjHolder result(make_py_var_typed(wrap_type, std::move(vp), false));
    if (!result.obj) return nullptr;
    auto* out_holder = GET_RAW_PTR(VarHolder, result.obj);
    out_holder->attach_view(
        self_holder,
        VarViewStep(NanoVector(out_shape), NanoVector(out_strides),
                    start * row_elems, src->dtype()));
    return result.release();
}

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
