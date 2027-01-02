// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_fast_eager_internal.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#endif
#ifdef IS_ACL
#include "bindings/pyjt/fast/py_acl_arith_decl.h"
#endif
#include "ops/backend_dispatch.h"
#include "ops/broadcast_to_op.h"
#include "ops/inplace_writeback.h"
#include "ops/rope_provenance.h"
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");

// Unified zero-Op direct storage alias materializer for contiguous reshape,
// strided reshape/expand/unsqueeze, and transpose/permute views on finished
// non-trainable tensors.
PyObject* try_make_direct_storage_alias(PyObject* self, VarHolder* holder,
                                        const NanoVector& out_shape,
                                        const NanoVector& out_strides,
                                        bool explicit_var_strides,
                                        const NanoVector* permute_axes = nullptr) {
    Var* src = holder->var;
    const bool allow_phys_data = !explicit_var_strides && src->allocator && src->allocator->is_cuda();
    const bool non_trainable = permute_axes
        ? (runtime_flag_no_grad()
            || (src->is_stop_grad()
                && (!holder->view || !holder->view->base || !holder->view->base->var
                    || holder->view->base->var->is_stop_grad())))
        : var_holder_is_non_trainable_for_view(holder);
    const bool check_strided_flags = explicit_var_strides && !permute_axes;
    if (!non_trainable || keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_plain_frontend_var(self)
            || has_blocking_torch_wrapper_state(self, allow_phys_data)
            || !src->mem_ptr || !src->is_finished() || !src->allocator
            || (check_strided_flags && (src->borrowed_storage || src->flag(VarFlags::_is_swapped)))
            || (!explicit_var_strides && !src->is_contiguous())
            || src->num <= 0 || out_shape.size() <= 0 || out_shape.size() > 10
            || out_shape.size() != out_strides.size()
            || src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed))
        return nullptr;
    if (check_strided_flags) {
        for (int i = 0; i < static_cast<int>(out_shape.size()); ++i)
            if (out_shape[i] <= 0 || out_strides[i] < 0) return nullptr;
    }
    VarPtr vp(out_shape, src->dtype());
    if (explicit_var_strides) {
        vp->set_storage_strides(out_strides);
        if (vp->storage_span_bytes() <= 0) return nullptr;
    }
    if (!materialize_shared_storage_alias(
            vp.ptr, src, /*rel_offset_bytes=*/0,
            /*share_version=*/true, /*inherit_placement=*/true))
        return nullptr;
    AutogradPolicyOverride policy_scope({true, true});
    vp->set_flag(VarFlags::_stop_fuse, 1);
    if (autograd_policy.stop_outputs_when_inputs_stopped
            && (vp->dtype().is_float() || vp->dtype().is_complex())) {
        vp->flags.set(NodeFlags::_stop_grad, 0);
    } else {
        vp->set_stop_grad();
    }
    vp->finish_pending_liveness();

    PyTypeObject* wrap_type = Py_TYPE(self);
#if PY_VERSION_HEX >= 0x03090000
    if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
#endif
    PyObject* raw_res = make_py_var_typed(wrap_type, std::move(vp), false);
    if (!raw_res) return nullptr;
    PyObjHolder result(raw_res);
    auto* out_holder = GET_RAW_PTR(VarHolder, result.obj);
    if (permute_axes) {
        out_holder->set_transpose_view_of(holder, *permute_axes);
    } else {
        out_holder->attach_view(
            holder,
            VarViewStep(NanoVector(out_shape), NanoVector(out_strides), 0, src->dtype()));
    }
    return result.release();
}

PyObject* storage_view(PyObject* self, const NanoVector& shape) {
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* src = holder->var;
    const int nd = shape.size();
    if (nd > 0 && nd <= 10 && src->num > 0) {
        int neg_idx = -1;
        int64 known = 1;
        bool ok = true;
        for (int i = 0; i < nd; ++i) {
            int64 d = shape[i];
            if (d == -1) {
                if (neg_idx >= 0) { ok = false; break; }
                neg_idx = i;
            } else if (d <= 0 || known > std::numeric_limits<int64>::max() / d) {
                ok = false; break;
            } else {
                known *= d;
            }
        }
        int64 inferred = 0;
        if (ok) {
            if (neg_idx >= 0) {
                if (known <= 0 || src->num % known != 0) ok = false;
                else inferred = src->num / known;
            } else if (known != src->num) {
                ok = false;
            }
        }
        if (ok) {
            NanoVector resolved;
            for (int i = 0; i < nd; ++i)
                resolved.push_back(i == neg_idx ? inferred : shape[i]);
            int64 stride_buf[10];
            int64 st = 1;
            for (int i = nd - 1; i >= 0; --i) {
                stride_buf[i] = st;
                st *= resolved[i];
            }
            NanoVector out_strides;
            for (int i = 0; i < nd; ++i) out_strides.push_back(stride_buf[i]);
            if (PyObject* res = try_make_direct_storage_alias(
                    self, holder, resolved, out_strides, /*explicit_var_strides=*/false))
                return res;
            if (PyErr_Occurred()) return nullptr;
        }
    }
    if (has_blocking_torch_wrapper_state(self, false)) return nullptr;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), shape)));
    out->set_storage_view_of(holder, false);
    return to_py_object<VarHolder*>(out.release());
}

PyObject* storage_permute_by(PyObject* self, VarHolder* holder, const NanoVector& axes) {
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    Var* src = holder->var;
    const int nd = static_cast<int>(src->shape.size());
    if (src->num > 0 && nd > 0 && nd <= 10
            && (static_cast<int>(src->storage_strides.size()) == nd || src->is_contiguous())) {
        int64 src_strides[10];
        if (static_cast<int>(src->storage_strides.size()) == nd) {
            for (int i = 0; i < nd; ++i) src_strides[i] = src->storage_strides[i];
        } else {
            int64 st = 1;
            for (int i = nd - 1; i >= 0; --i) {
                src_strides[i] = st;
                st *= src->shape[i];
            }
        }
        bool nonneg = true;
        NanoVector out_shape, out_strides;
        for (int i = 0; i < nd; ++i) {
            int ax = static_cast<int>(axes[i]);
            out_shape.push_back(src->shape[ax]);
            out_strides.push_back(src_strides[ax]);
            if (src_strides[ax] < 0) { nonneg = false; break; }
        }
        if (nonneg) {
            if (PyObject* res = try_make_direct_storage_alias(
                    self, holder, out_shape, out_strides, /*explicit_var_strides=*/true, &axes))
                return res;
            if (PyErr_Occurred()) return nullptr;
        }
    }
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(holder->storage_permute(axes));
    out->set_transpose_view_of(holder, axes);
    return to_py_object<VarHolder*>(out.release());
}

bool parse_view_target_args(PyObject* const* args, Py_ssize_t n, NanoVector& target,
                            int& inferred, bool clear_seq_err) {
    inferred = 0;
    if (n == 1 && Py_TYPE(args[0]) == &PyjtNanoVector) {
        const NanoVector& nv = *GET_RAW_PTR(NanoVector, args[0]);
        if (nv.size() <= 0 || nv.size() > 10) return false;
        for (int i = 0; i < nv.size(); ++i) {
            int64 size = nv[i];
            if (size < -1 || (size == -1 && inferred++)) return false;
            target.push_back(size);
        }
        return true;
    }
    PyObject* const* items = args;
    Py_ssize_t count = n;
    PyObjHolder seq_hold;
    if (n == 1) {
        PyObject* first = args[0];
        if (PyTuple_CheckExact(first) || PyList_CheckExact(first)
                || (PyTuple_Check(first) && Py_TYPE(first)->tp_iter == PyTuple_Type.tp_iter)) {
            seq_hold.assign(PySequence_Fast(first, "shape"));
            if (!seq_hold.obj) {
                if (clear_seq_err) PyErr_Clear();
                return false;
            }
            items = PySequence_Fast_ITEMS(seq_hold.obj);
            count = PySequence_Fast_GET_SIZE(seq_hold.obj);
        }
    }
    if (count <= 0 || count > 10) return false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        int64 size;
        if (!exact_int(items[i], size)) { PyErr_Clear(); return false; }
        if (size < -1 || (size == -1 && inferred++)) return false;
        target.push_back(size);
    }
    return true;
}

bool parse_perm_items(PyObject* const* items, Py_ssize_t count, int ndim,
                      NanoVector& order, bool allow_negative) {
    if (ndim <= 0 || ndim > 64 || count != ndim) return false;
    uint64 seen = 0;
    for (int i = 0; i < ndim; ++i) {
        int64 axis;
        if (!exact_int(items[i], axis)) { PyErr_Clear(); return false; }
        if (allow_negative && axis < 0) axis += ndim;
        if (axis < 0 || axis >= ndim || ((seen >> axis) & 1)) return false;
        seen |= uint64(1) << axis;
        order.push_back(axis);
    }
    return true;
}

bool build_swap_axes(int ndim, int64 d0, int64 d1, NanoVector& axes) {
    if (ndim <= 0 || d0 < -ndim || d0 >= ndim || d1 < -ndim || d1 >= ndim) return false;
    if (d0 < 0) d0 += ndim;
    if (d1 < 0) d1 += ndim;
    for (int i = 0; i < ndim; ++i)
        axes.push_back(i == d0 ? d1 : i == d1 ? d0 : i);
    return true;
}

PyObject* transpose_by(PyObject* self, VarHolder* holder, NanoVector axes) {
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    if (kernel_op_registered("tensor.transpose")) return none();
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    return to_py_object<VarHolder*>(compose_transpose_holder(holder, axes));
}

} // namespace

PyObject* fast_view(PyObject* self, PyObject* shape) {
    if (!is_var(self) || !PyTuple_Check(shape)) return none();
    if (PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view())) return none();
    PyObjHolder seq;
    PyObject* const* args = nullptr;
    Py_ssize_t n = PyTuple_GET_SIZE(shape);
    if (n == 0) return none();
    if (PyTuple_CheckExact(shape)) {
        args = &PyTuple_GET_ITEM(shape, 0);
    } else {
        seq.assign(PySequence_Fast(shape, "shape"));
        if (!seq.obj) return nullptr;
        args = PySequence_Fast_ITEMS(seq.obj);
        n = PySequence_Fast_GET_SIZE(seq.obj);
    }
    NanoVector target;
    int inferred = 0;
    if (!parse_view_target_args(args, n, target, inferred, /*clear_seq_err=*/false))
        return PyErr_Occurred() ? nullptr : none();
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    if (!var->is_contiguous() || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return none();
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (has_blocking_torch_wrapper_state(self, allow_phys_data)) return none();
    PyObject* res = storage_view(self, target);
    if (!res) return PyErr_Occurred() ? nullptr : none();
    return res;
}

PyObject* fast_contiguous(PyObject* self, PyObject* tensor_type) {
    if (!is_var(self) || !PyType_Check(tensor_type)) return none();
    auto* out_type = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!PyType_IsSubtype(out_type, &PyjtVarHolder.ht_type)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view())) return none();
    Var* v = holder->var;
#ifdef IS_ACL
    if (PyObject* acl_res = acl_arith::try_fast_contiguous(self, v, tensor_type))
        return acl_res;
    if (PyErr_Occurred()) return nullptr;
#endif
    TensorPlacement placement = v->placement;
    if (!placement.explicit_backend || (placement.device.backend != BackendId::Cpu
            && placement.device.backend != BackendId::Cuda))
        return none();
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope input_placement(placement);
    return to_py_object<VarHolder*>(new VarHolder(contiguous_storage(holder->grad_input())));
}

PyObject* fast_unsqueeze(PyObject* self, int64 dim) {
    if (!is_var(self)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    Var* var = holder->var;
    int ndim = var->shape.size();
    if (dim < 0) dim += ndim + 1;
    if (dim < 0 || dim > ndim || ndim >= 10 || var->has_dynamic_shape()
            || var->has_unresolved_storage_layout() || !var->is_contiguous())
        return none();
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (has_blocking_torch_wrapper_state(self, allow_phys_data)) return none();
    NanoVector target;
    for (int i = 0; i < ndim; i++) {
        if (i == dim) target.push_back(1);
        target.push_back(var->shape[i]);
    }
    if (dim == ndim) target.push_back(1);
    PyObject* res = storage_view(self, target);
    if (!res) return PyErr_Occurred() ? nullptr : none();
    return res;
}

PyObject* fast_storage_transpose(PyObject* self, PyObject* dims) {
    if (!is_var(self) || !PyTuple_Check(dims) || PyTuple_GET_SIZE(dims) != 2)
        return none();
    int64 first, second;
    if (!exact_int(PyTuple_GET_ITEM(dims, 0), first)
            || !exact_int(PyTuple_GET_ITEM(dims, 1), second)) {
        PyErr_Clear();
        return none();
    }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector axes;
    if (!build_swap_axes(holder->var->shape.size(), first, second, axes)) return none();
    return storage_permute_by(self, holder, axes);
}

PyObject* fast_storage_permute(PyObject* self, PyObject* axes) {
    if (!is_var(self) || !(PyTuple_CheckExact(axes) || PyList_CheckExact(axes))) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!parse_perm_items(PySequence_Fast_ITEMS(axes), PySequence_Fast_GET_SIZE(axes),
                          holder->var->shape.size(), order, /*allow_negative=*/false))
        return none();
    return storage_permute_by(self, holder, order);
}

PyObject* diagonal_view(VarHolder* input, int64 offset, int64 dim1, int64 dim2) {
    int64 start = 0;
    PyObjHolder result(to_py_object<VarHolder*>(
        diagonal_strided_holder(input, offset, dim1, dim2, start)));
    if (!result.obj) return nullptr;
    if (!input->var->num && start && Py_TYPE(result.obj) != &PyjtVarHolder.ht_type) {
        const int64 origin = input->storage_offset();
        USER_CHECK(start <= std::numeric_limits<int64>::max() - origin)
            << "diagonal storage offset overflow";
        auto* view = GET_RAW_PTR(VarHolder, result.obj);
        PyObjHolder stride_obj(to_py_object<NanoVector>(view->get_storage_strides()));
        PyObjHolder layout(Py_BuildValue("(OL)", stride_obj.obj, (long long)(origin + start)));
        if (PyObject_SetAttrString(result.obj, "_jittor_torch_meta_layout", layout.obj) < 0)
            return nullptr;
    }
    return result.release();
}

PyObject* fast_transpose(PyObject* self, int64 dim0, int64 dim1) {
    if (!is_var(self)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector axes;
    if (!build_swap_axes(holder->var->shape.size(), dim0, dim1, axes)) return none();
    return transpose_by(self, holder, axes);
}

PyObject* fast_permute(PyObject* self, PyObject* axes) {
    if (!is_var(self) || !(PyTuple_Check(axes) || PyList_Check(axes))) return none();
    PyObjHolder seq(PySequence_Fast(axes, "axes"));
    if (!seq.obj) { PyErr_Clear(); return none(); }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!parse_perm_items(PySequence_Fast_ITEMS(seq.obj), PySequence_Fast_GET_SIZE(seq.obj),
                          holder->var->shape.size(), order, /*allow_negative=*/false))
        return none();
    return transpose_by(self, holder, order);
}

namespace compat_fast_detail {

PyObject* eager_param_type = nullptr;

PyObject* fast_view_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n,
                             bool allow_copy, bool native_contig_ok) {
    if (!is_var(self) || n <= 0) return nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view())) return nullptr;
    NanoVector target;
    int inferred = 0;
    if (!parse_view_target_args(args, n, target, inferred, /*clear_seq_err=*/true))
        return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* var = holder->var;
    if (var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    int64 num = var->num;
    int64 known = 1;
    for (int i = 0; i < target.size(); ++i) {
        int64 d = target[i];
        if (d < 0) continue;
        if (d == 0) { known = 0; break; }
        if (known > std::numeric_limits<int64>::max() / d) return nullptr;
        known *= d;
    }
    if (inferred ? (known == 0 || (num % known) != 0) : (known != num))
        return nullptr;
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (has_blocking_torch_wrapper_state(self, allow_phys_data)) return nullptr;
    if (var->is_contiguous())
        return storage_view(self, target);
    if (num <= 0) return nullptr;
    NanoVector resolved;
    for (int i = 0; i < target.size(); ++i)
        resolved.push_back(target[i] < 0 ? (num / known) : target[i]);
    NanoVector out_strides;
    if (compute_strided_view_strides(var, resolved, out_strides)) {
        if (PyObject* res = try_make_direct_storage_alias(
                self, holder, resolved, out_strides, /*explicit_var_strides=*/true))
            return res;
        if (PyErr_Occurred()) return nullptr;
        if (!has_blocking_torch_wrapper_state(self, false)) {
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), resolved)));
            out->set_storage_view_of(holder, false);
            return to_py_object<VarHolder*>(out.release());
        }
        return nullptr;
    }
    if (!allow_copy) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (native_contig_ok) {
        if (PyObject* res = cuda_arith::try_strided_materialize(self, holder, resolved))
            return res;
        if (PyErr_Occurred()) return nullptr;
    }
#endif
    if (native_contig_ok && !has_blocking_torch_wrapper_state(self, false)
            && var->placement.explicit_backend
            && (var->placement.device.backend == BackendId::Cuda
                || var->placement.device.backend == BackendId::Cpu)) {
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        TensorPlacementScope place(var->placement);
        VarPtr dense = contiguous_storage(holder->grad_input());
        return to_py_object<VarHolder*>(new VarHolder(make_reshape(dense.ptr, resolved)));
    }
    return nullptr;
}

PyObject* fast_expand_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (!is_var(self) || n <= 0 || has_blocking_torch_wrapper_state(self)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (!var_holder_is_non_trainable_for_view(holder)) return nullptr;
    PyObject* const* items = args;
    Py_ssize_t count = n;
    PyObjHolder seq_hold;
    if (n == 1) {
        PyObject* first = args[0];
        if (PyTuple_CheckExact(first) || PyList_CheckExact(first)
                || (PyTuple_Check(first) && Py_TYPE(first)->tp_iter == PyTuple_Type.tp_iter)) {
            seq_hold.assign(PySequence_Fast(first, "sizes"));
            if (!seq_hold.obj) { PyErr_Clear(); return nullptr; }
            items = PySequence_Fast_ITEMS(seq_hold.obj);
            count = PySequence_Fast_GET_SIZE(seq_hold.obj);
        }
    }
    Var* var = holder->var;
    const int in_nd = static_cast<int>(var->shape.size());
    const int out_nd = static_cast<int>(count);
    if (out_nd < in_nd || out_nd <= 0 || out_nd > 10 || var->num <= 0
            || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    const int lead = out_nd - in_nd;
    int64 shape_buf[10], stride_buf[10], total_numel = 1;
    for (int i = out_nd - 1; i >= 0; --i) {
        int64 req = 0;
        if (!exact_int(items[i], req)) { PyErr_Clear(); return nullptr; }
        if (i >= lead) {
            int k = i - lead;
            int64 in_dim = var->shape[k];
            if (req == -1) req = in_dim;
            if (req <= 0) return nullptr;
            if (in_dim == req) {
                shape_buf[i] = req;
                stride_buf[i] = var->storage_stride(k);
            } else if (in_dim == 1) {
                shape_buf[i] = req;
                stride_buf[i] = 0;
            } else {
                return nullptr;
            }
        } else {
            if (req <= 0) return nullptr;
            shape_buf[i] = req;
            if (req == 1) {
                if (i + 1 < out_nd) {
                    int64 lead_st = 0;
                    if (__builtin_mul_overflow(shape_buf[i + 1], stride_buf[i + 1], &lead_st))
                        return nullptr;
                    stride_buf[i] = lead_st;
                } else {
                    stride_buf[i] = 1;
                }
            } else {
                stride_buf[i] = 0;
            }
        }
        if (__builtin_mul_overflow(total_numel, shape_buf[i], &total_numel))
            return nullptr;
    }
    NanoVector out_shape, out_strides;
    for (int i = 0; i < out_nd; ++i) {
        out_shape.push_back(shape_buf[i]);
        out_strides.push_back(stride_buf[i]);
    }
    if (PyObject* res = try_make_direct_storage_alias(
            self, holder, out_shape, out_strides, /*explicit_var_strides=*/true))
        return res;
    if (PyErr_Occurred()) return nullptr;
    if (var->num == 1 && total_numel > 1) return nullptr;
    if (!has_blocking_torch_wrapper_state(self, false)
            && var->placement.explicit_backend
            && (var->placement.device.backend == BackendId::Cuda
                || var->placement.device.backend == BackendId::Cpu)) {
        static auto make_bcast_expand = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        TensorPlacementScope place(var->placement);
        unique_ptr<VarHolder> out(new VarHolder(
            make_bcast_expand(holder->grad_input(), out_shape, NanoVector{})));
        out->set_storage_view_of(holder, false);
        return to_py_object<VarHolder*>(out.release());
    }
    return nullptr;
}

PyObject* fast_transpose_two_ints(PyObject* self, int64 first, int64 second) {
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector axes;
    if (!build_swap_axes(static_cast<int>(holder->var->shape.size()), first, second, axes))
        return nullptr;
    return storage_permute_by(self, holder, axes);
}

PyObject* fast_permute_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (!is_var(self) || n <= 0 || has_blocking_torch_wrapper_state(self)) return nullptr;
    PyObject* const* items = args;
    Py_ssize_t count = n;
    PyObjHolder seq_hold;
    if (n == 1 && (PyTuple_CheckExact(args[0]) || PyList_CheckExact(args[0]))) {
        seq_hold.assign(PySequence_Fast(args[0], "axes"));
        if (!seq_hold.obj) { PyErr_Clear(); return nullptr; }
        items = PySequence_Fast_ITEMS(seq_hold.obj);
        count = PySequence_Fast_GET_SIZE(seq_hold.obj);
    }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!parse_perm_items(items, count, static_cast<int>(holder->var->shape.size()),
                          order, /*allow_negative=*/true))
        return nullptr;
    return storage_permute_by(self, holder, order);
}

PyObject* fast_unsqueeze_int(PyObject* self, int64 dim) {
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* var = holder->var;
    int ndim = static_cast<int>(var->shape.size());
    if (dim < 0) dim += ndim + 1;
    if (dim < 0 || dim > ndim || ndim >= 10
            || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    NanoVector target;
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) target.push_back(1);
        target.push_back(var->shape[i]);
    }
    if (dim == ndim) target.push_back(1);
    if (var->is_contiguous())
        return storage_view(self, target);
    if (var->num <= 0) return nullptr;
    NanoVector out_strides;
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) {
            int64 ins_st = 0;
            if (__builtin_mul_overflow(var->storage_stride(i), var->shape[i], &ins_st))
                return nullptr;
            out_strides.push_back(ins_st);
        }
        out_strides.push_back(var->storage_stride(i));
    }
    if (dim == ndim) out_strides.push_back(1);
    if (PyObject* res = try_make_direct_storage_alias(
            self, holder, target, out_strides, /*explicit_var_strides=*/true))
        return res;
    if (PyErr_Occurred()) return nullptr;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), target)));
    out->set_storage_view_of(holder, false);
    return to_py_object<VarHolder*>(out.release());
}

PyObject* fast_squeeze_opt(PyObject* self, PyObject* dim_obj) {
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)) return nullptr;
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    int ndim = static_cast<int>(var->shape.size());
    if (ndim <= 0 || ndim > 10 || var->num <= 0
            || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    if (dim_obj && dim_obj != Py_None) {
        int64 d = 0;
        if (!exact_int(dim_obj, d)) { PyErr_Clear(); return nullptr; }
        if (d < -ndim || d >= ndim) return nullptr;
        if (d < 0) d += ndim;
        if (var->shape[d] != 1)
            return var->is_contiguous() ? storage_view(self, var->shape) : nullptr;
        if (ndim == 1 || !var->is_contiguous()) return nullptr;
        NanoVector target;
        for (int i = 0; i < ndim; ++i)
            if (i != d) target.push_back(var->shape[i]);
        return storage_view(self, target);
    }
    if (!var->is_contiguous()) return nullptr;
    NanoVector target;
    for (int i = 0; i < ndim; ++i)
        if (var->shape[i] != 1) target.push_back(var->shape[i]);
    return target.size() ? storage_view(self, target) : nullptr;
}

} // namespace compat_fast_detail
} // namespace jittor
