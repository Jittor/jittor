// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include <algorithm>
#include <climits>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
auto make_cat_cast = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");

// An index Var `_fast_getitem` hands to the native getitem as it is: one
// that is not a mask.
bool plain_index_var(PyObject* item) {
    if (!PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) return false;
    NanoString dtype = GET_RAW_PTR(VarHolder, item)->var->dtype();
    return dtype != ns_bool && dtype != ns_uint8;
}

PyObject* fast_getitem_impl(PyObject* self, PyObject* index, bool allow_fancy) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    Var* var = holder->var;
    if (PyTuple_CheckExact(index)) {
        Py_ssize_t n = PyTuple_GET_SIZE(index);
        bool all_basic = true;
        for (Py_ssize_t i = 0; i < n; i++) {
            if (!basic_item(PyTuple_GET_ITEM(index, i))) {
                all_basic = false;
                break;
            }
        }
        if (!all_basic) {
            if (allow_fancy && (n == 2 || n == 3)) {
                if (auto fn = indexing_rope_hooks().cat.try_fancy_getitem) {
                    PyObject* fancy = fn(self, index);
                    if (fancy) return fancy;
                    if (PyErr_Occurred()) return nullptr;
                }
            }
            return not_implemented();
        }
        if (n > var->shape.size() && n > 1 && PyLong_CheckExact(PyTuple_GET_ITEM(index, 0))) {
            // The frontend validates this spelling before consulting a provider.
            bool trailing_full_slices = true;
            for (Py_ssize_t i = 1; i < n; ++i) {
                PyObject* item = PyTuple_GET_ITEM(index, i);
                if (!PySlice_Check(item)) { trailing_full_slices = false; break; }
                auto* slice = reinterpret_cast<PySliceObject*>(item);
                if (slice->start != Py_None || slice->stop != Py_None || slice->step != Py_None) {
                    trailing_full_slices = false;
                    break;
                }
            }
            if (trailing_full_slices) return not_implemented();
        }
    } else if (!basic_item(index)) {
        if (allow_fancy) {
            if (auto fn = indexing_rope_hooks().cat.try_fancy_getitem) {
                PyObject* fancy = fn(self, index);
                if (fancy) return fancy;
                if (PyErr_Occurred()) return nullptr;
            }
        }
        return not_implemented();
    }
    const bool registered = kernel_op_registered("tensor.getitem");
    if ((registered || getitem_selector_state) && !getitem_selector_unchanged())
        return not_implemented();
    if (registered) {
        // A single integer is a cascade index. The indexing frontend calls
        // x.getitem directly for it even with a registered provider. Keep
        // that call (including custom methods and grad_input) and only skip
        // Python's advanced-index normalization for the ordinary ACL case.
        if (!runtime_flag_no_grad() &&
                (!PyLong_CheckExact(index) || !is_exact_canonical_frontend_var(self)
                 || !var->placement.explicit_backend || var->placement.device.backend != BackendId::Acl
                 || torch_dispatch_mode_active || has_blocking_torch_wrapper_state(self)
                 || keep_graph || graph_capture_active() || state_capture_active()))
            return not_implemented();
        if (PyTuple_CheckExact(index)) {
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(index); ++i) {
                int accepted = positive_basic_item(PyTuple_GET_ITEM(index, i));
                if (accepted < 0) return nullptr;
                if (!accepted) return not_implemented();
            }
        } else {
            int accepted = positive_basic_item(index);
            if (accepted < 0) return nullptr;
            if (!accepted) return not_implemented();
        }
    }
    // A registered provider keeps the Python path for explicit CPU tensors;
    // without one, PyTensorFrontendScope propagates explicit CPU placement
    // directly unless an outer placement context disagrees.
    if (var->placement.explicit_backend && var->placement.device.backend == BackendId::Cpu) {
        if (registered) return not_implemented();
        const auto ambient = frontend_placement_request();
        if (ambient.explicit_backend && ambient != var->placement)
            return not_implemented();
    }
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        static PyObject* k_data_owner = PyUnicode_InternFromString("_torch_data_owner");
        static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
        static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
        static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
        static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        PyObject* d = *dict_ptr;
        if (!(PyDict_GET_SIZE(d) == 1 && PyDict_GetItem(d, k_ext_mutable) != nullptr)) {
            PyObject* force_cpu = PyDict_GetItem(d, k_force_cpu);
            if (force_cpu && force_cpu != Py_False)
                return not_implemented();
            PyObject* data_owner = PyDict_GetItem(d, k_data_owner);
            if (data_owner && data_owner != Py_None)
                return not_implemented();
            // The independent Tensor type keeps the same two facts in its object
            // state (`tensor_object_state.py`) behind properties; a `.data` view
            // there looked like a plain tensor, and a write through its index
            // never reached the tensor it was taken of.
            PyObject* state = PyDict_GetItem(d, k_obj_state);
            if (state) {
                PyObject* owner = PyObject_GetAttr(state, k_attr_data_owner);
                if (!owner) { PyErr_Clear(); return not_implemented(); }
                bool viewed = owner != Py_None;
                Py_DECREF(owner);
                if (viewed) return not_implemented();
                PyObject* s_force_cpu = PyObject_GetAttr(state, k_attr_force_cpu);
                if (!s_force_cpu) { PyErr_Clear(); return not_implemented(); }
                int forced = PyObject_IsTrue(s_force_cpu);
                Py_DECREF(s_force_cpu);
                if (forced != 0) { PyErr_Clear(); return not_implemented(); }
            }
        }
    }
    if (registered && !runtime_flag_no_grad()) {
        PyObjHolder result(PyObject_CallMethod(self, "getitem", "O", index));
        if (!result.obj) return nullptr;
        if (PyObject_TypeCheck(result.obj, &PyjtVarHolder.ht_type)) {
            auto* out = GET_RAW_PTR(VarHolder, result.obj);
            if (!out->is_view()) {
                vector<unique_ptr<VarHolder>> holders;
                out->set_view_of(holder, from_py_object<VarSlices>(index, holders));
            }
        }
        return result.release();
    }
    // Zero-op shared-storage view fast path for basic static indexing on
    // finished Vars under no_grad/detached: avoids creating any graph node.
    {
        const bool detached_or_ng = runtime_flag_no_grad()
            || (var->is_stop_grad()
                && (!holder->view || !holder->view->base || !holder->view->base->var
                    || holder->view->base->var->is_stop_grad()));
        const int nd = static_cast<int>(var->shape.size());
        if (!registered && detached_or_ng && !keep_graph && !graph_capture_active()
                && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && is_plain_frontend_var(self)
                && !frontend_placement_request().explicit_backend
                && var->mem_ptr && var->is_finished() && var->allocator
                && var->num > 0 && nd > 0 && nd <= 10
                && !var->flag(VarFlags::_kept) && !var->flag(VarFlags::_execution_failed)
                && (static_cast<int>(var->storage_strides.size()) == nd || var->is_contiguous())) {
            int64 src_strides[10];
            bool nonneg_src = true;
            if (static_cast<int>(var->storage_strides.size()) == nd) {
                for (int i = 0; i < nd; ++i) {
                    src_strides[i] = var->storage_strides[i];
                    if (src_strides[i] < 0) { nonneg_src = false; break; }
                }
            } else {
                int64 st = 1;
                for (int i = nd - 1; i >= 0; --i) {
                    src_strides[i] = st;
                    st *= var->shape[i];
                }
            }
            if (nonneg_src) {
                PyObject* single_item[1] = {index};
                PyObject** items = single_item;
                Py_ssize_t nitems = 1;
                if (PyTuple_CheckExact(index)) {
                    items = PySequence_Fast_ITEMS(index);
                    nitems = PyTuple_GET_SIZE(index);
                }
                int ell_pos = -1;
                int consumed_dims = 0;
                bool ok = (nitems > 0 && nitems <= 12);
                for (Py_ssize_t i = 0; ok && i < nitems; ++i) {
                    if (items[i] == Py_Ellipsis) {
                        if (ell_pos >= 0) ok = false;
                        else ell_pos = static_cast<int>(i);
                    } else if (items[i] != Py_None) {
                        consumed_dims++;
                    }
                }
                if (ok && consumed_dims <= nd) {
                    const int ell_expand = (ell_pos >= 0) ? (nd - consumed_dims) : 0;
                    int64 out_shape_arr[12], out_strides_arr[12];
                    int out_nd = 0;
                    int64 elem_off = 0;
                    int cur_dim = 0;
                    VarSlices rec(static_cast<int>(nitems));
                    for (Py_ssize_t i = 0; ok && i < nitems; ++i) {
                        PyObject* it = items[i];
                        if (it == Py_Ellipsis) {
                            rec.slices[i].set_ellipsis();
                            for (int e = 0; e < ell_expand; ++e) {
                                if (out_nd >= 10) { ok = false; break; }
                                out_shape_arr[out_nd] = var->shape[cur_dim];
                                out_strides_arr[out_nd] = src_strides[cur_dim];
                                out_nd++;
                                cur_dim++;
                            }
                        } else if (it == Py_None) {
                            rec.slices[i].set_none();
                            if (out_nd >= 10) { ok = false; break; }
                            out_shape_arr[out_nd] = 1;
                            out_strides_arr[out_nd] = (cur_dim < nd)
                                ? (src_strides[cur_dim] * var->shape[cur_dim])
                                : 1;
                            out_nd++;
                        } else if (PyLong_CheckExact(it)) {
                            int overflow = 0;
                            int64 idx = PyLong_AsLongLongAndOverflow(it, &overflow);
                            if (overflow) { ok = false; break; }
                            int64 dim_sz = var->shape[cur_dim];
                            int64 norm = idx < 0 ? idx + dim_sz : idx;
                            if (norm < 0 || norm >= dim_sz) { ok = false; break; }
                            rec.slices[i].set_int(idx);
                            elem_off += norm * src_strides[cur_dim];
                            cur_dim++;
                        } else if (PySlice_Check(it)) {
                            Py_ssize_t raw_start = 0, raw_stop = 0, raw_step = 1;
                            if (PySlice_Unpack(it, &raw_start, &raw_stop, &raw_step) < 0) {
                                PyErr_Clear();
                                ok = false;
                                break;
                            }
                            if (raw_step <= 0) { ok = false; break; }
                            auto* s = reinterpret_cast<PySliceObject*>(it);
                            int mask = (s->start == Py_None)
                                | ((s->stop == Py_None) << 1)
                                | ((s->step == Py_None) << 2);
                            rec.slices[i].slice = {raw_start, raw_stop, raw_step, mask};
                            Py_ssize_t adj_start = raw_start, adj_stop = raw_stop;
                            Py_ssize_t slen = PySlice_AdjustIndices(
                                static_cast<Py_ssize_t>(var->shape[cur_dim]),
                                &adj_start, &adj_stop, raw_step);
                            if (slen <= 0 || out_nd >= 10) { ok = false; break; }
                            elem_off += static_cast<int64>(adj_start) * src_strides[cur_dim];
                            out_shape_arr[out_nd] = static_cast<int64>(slen);
                            out_strides_arr[out_nd] = src_strides[cur_dim] * static_cast<int64>(raw_step);
                            out_nd++;
                            cur_dim++;
                        } else {
                            ok = false;
                        }
                    }
                    while (ok && cur_dim < nd) {
                        if (out_nd >= 10) { ok = false; break; }
                        out_shape_arr[out_nd] = var->shape[cur_dim];
                        out_strides_arr[out_nd] = src_strides[cur_dim];
                        out_nd++;
                        cur_dim++;
                    }
                    if (ok && out_nd >= 0 && out_nd <= 10 && elem_off >= 0
                            && var->dsize() > 0
                            && elem_off <= (std::numeric_limits<int64>::max() / var->dsize())) {
                        const int64 dsz = var->dsize();
                        const int64 rel_bytes = elem_off * dsz;
                        NanoVector out_shape, out_strides;
                        for (int i = 0; i < out_nd; ++i) {
                            out_shape.push_back(out_shape_arr[i]);
                            out_strides.push_back(out_strides_arr[i]);
                        }
                        VarPtr vp(out_shape, var->dtype());
                        if (out_nd == 0) {
                            vp->set_flag(VarFlags::_is_scalar, 1);
                        } else {
                            vp->set_storage_strides(out_strides);
                        }
                        if (vp->storage_span_bytes() > 0
                                && materialize_shared_storage_alias(
                                    vp.ptr, var, rel_bytes,
                                    /*share_version=*/true, /*inherit_placement=*/true)) {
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
                            if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
                                    && eager_tensor_type) {
                                wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
                            }
                            PyObject* raw_obj = make_py_var_typed(wrap_type, std::move(vp), false);
                            if (!raw_obj) return nullptr;
                            PyObjHolder obj(raw_obj);
                            auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
                            out_holder->set_view_of(holder, std::move(rec));
                            return obj.release();
                        }
                    }
                }
            }
        }
    }
    if (!registered && runtime_flag_no_grad() && var->placement.explicit_backend
#if PY_VERSION_HEX >= 0x03090000
            && eager_tensor_type && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
#else
            && false
#endif
            && !frontend_placement_request().explicit_backend) {
        if (PyLong_CheckExact(index)) {
            int overflow = 0;
            int64 idx = PyLong_AsLongLongAndOverflow(index, &overflow);
            if (!overflow) {
                TensorPlacementScope placement_scope(var->placement);
                AutogradPolicyOverride policy_scope({true, true});
                VarSlices slices(1);
                slices.slices[0].set_int(idx);
                VarSlices recorded(slices);
                PyObjHolder obj(make_py_var_typed(
                    Py_TYPE(self), make_getitem(var, std::move(slices)), false));
                if (!obj.obj) return nullptr;
                auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
                out_holder->set_view_of(holder, std::move(recorded));
                schedule_pending_from_python(out_holder);
                return obj.release();
            }
        } else if (PySlice_Check(index)) {
            Py_ssize_t start = 0, stop = 0, step = 1;
            if (PySlice_Unpack(index, &start, &stop, &step) < 0) return nullptr;
            auto* s = reinterpret_cast<PySliceObject*>(index);
            int mask = (s->start == Py_None)
                | ((s->stop == Py_None) << 1)
                | ((s->step == Py_None) << 2);
            TensorPlacementScope placement_scope(var->placement);
            AutogradPolicyOverride policy_scope({true, true});
            VarSlices slices(1);
            slices.slices[0].slice = {start, stop, step, mask};
            VarSlices recorded(slices);
            PyObjHolder obj(make_py_var_typed(
                Py_TYPE(self), make_getitem(var, std::move(slices)), false));
            if (!obj.obj) return nullptr;
            auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
            out_holder->set_view_of(holder, std::move(recorded));
            schedule_pending_from_python(out_holder);
            return obj.release();
        }
    }
    vector<unique_ptr<VarHolder>> holders;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    const bool cascade_integer = PyLong_CheckExact(index)
        || (PyTuple_CheckExact(index) && PyTuple_GET_SIZE(index) == 1
            && PyLong_CheckExact(PyTuple_GET_ITEM(index, 0)));
    if (registered && !cascade_integer) {
        PyObjHolder normalized;
        if (PyTuple_CheckExact(index)) {
            normalized.assign(PyTuple_New(PyTuple_GET_SIZE(index)));
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(index); ++i) {
                PyObject* item = PyTuple_GET_ITEM(index, i);
                Py_INCREF(item);
                PyTuple_SET_ITEM(normalized.obj, i, item);
            }
        } else {
            Py_INCREF(index);
            normalized.assign(index);
        }
        PyObjHolder name(PyUnicode_FromString("tensor.getitem"));
        PyObjHolder call_args(PyTuple_Pack(3, self, normalized.obj, Py_None));
        PyObject* selected = kernel_select(name.obj, call_args.obj, nullptr);
        if (!selected) return nullptr;
        PyObjHolder kernel(selected);
        if (selected != Py_None) {
            PyObject* result = PyObject_CallObject(selected, call_args.obj);
            if (!result) return nullptr;
            PyObjHolder output(result);
            if (result != Py_None) {
                if (PyObject_TypeCheck(result, &PyjtVarHolder.ht_type)) {
                    auto* out = GET_RAW_PTR(VarHolder, result);
                    if (!out->is_view()) {
                        VarSlices recorded = from_py_object<VarSlices>(index, holders);
                        out->set_view_of(holder, std::move(recorded));
                    }
                }
                return output.release();
            }
        }
        // The old Python continuation reaches x.getitem(), which can retry
        // the same provider. This subset resumes at the native op instead,
        // giving a declining custom provider exactly one call.
        var = holder->var;
    }
    VarSlices slices = from_py_object<VarSlices>(index, holders);
    VarSlices recorded(slices);
    auto* out = new VarHolder(make_getitem(var, std::move(slices)));
    out->set_view_of(holder, std::move(recorded));
    return to_py_object<VarHolder*>(out);
}

// `x[index]` for index forms holding index Vars: a lone bool mask (`where()`
// coordinates), a lone index Var, or a tuple containing at least one index Var.
PyObject* var_index_getitem(PyObject* self, PyObject* index) {
    if (kernel_op_registered("tensor.getitem")) return not_implemented();
    auto* self_holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(self_holder->has_conj_in_view()))
        self_holder->refresh_conj_if_stale();
    Var* x = self_holder->var;
    if (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type)) {
        if (Py_TYPE(index) != &PyjtVarHolder.ht_type) return not_implemented();
        auto* idx_holder = GET_RAW_PTR(VarHolder, index);
        if (PREDICT_BRANCH_NOT_TAKEN(idx_holder->has_conj_in_view()))
            idx_holder->refresh_conj_if_stale();
        Var* cond = idx_holder->var;
        NanoString dtype = cond->dtype();
        if (dtype == ns_uint8) return not_implemented();
        if (dtype != ns_bool) {
            // `_maybe_constant_index_gather` answers a lone 1-d index whose
            // Var carries a constant value, set as an instance attribute.
            if (cond->shape.size() == 1 && x->shape.size() >= 1) {
                PyObject** dict_ptr = _PyObject_GetDictPtr(index);
                if (dict_ptr && *dict_ptr
                        && PyDict_GetItemString(*dict_ptr, "_jittor_constant_index_value"))
                    return not_implemented();
            }
            if (auto fn = indexing_rope_hooks().cat.try_fancy_getitem) {
                PyObject* fancy = fn(self, index);
                if (fancy) return fancy;
                if (PyErr_Occurred()) return nullptr;
            }
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            VarSlices slices(1);
            slices.slices[0].set_var(cond);
            return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, std::move(slices))));
        }
        if (cond->shape.size() == 0 || kernel_op_registered("tensor.where"))
            return not_implemented();
        cond = GET_RAW_PTR(VarHolder, index)->grad_input();
        vector<unique_ptr<VarHolder>> coords;
        {
            PyTensorFrontendScope scope(nullptr, &index, 1, false);
            for (auto& out : make_where(cond, ns_int64))
                coords.emplace_back(new VarHolder(std::move(out)));
        }
        for (auto& coord : coords) schedule_pending_from_python(coord.get());
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        VarSlices slices(coords.size());
        for (size_t i = 0; i < coords.size(); i++) slices.slices[i].set_var(coords[i]->var);
        return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, std::move(slices))));
    }
    if (!PyTuple_CheckExact(index)) return not_implemented();
    Py_ssize_t n = PyTuple_GET_SIZE(index);
    bool has_var = false;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* item = PyTuple_GET_ITEM(index, i);
        if (PySlice_Check(item)) {
            auto* sl = reinterpret_cast<PySliceObject*>(item);
            for (PyObject* part : {sl->start, sl->stop, sl->step})
                if (part != Py_None && !PyLong_CheckExact(part)) return not_implemented();
        } else if (plain_index_var(item)) {
            has_var = true;
        } else if (!(PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis)) {
            return not_implemented();
        }
    }
    if (!has_var) return not_implemented();
    if (n == 2 || n == 3) {
        if (auto fn = indexing_rope_hooks().cat.try_fancy_getitem) {
            PyObject* fancy = fn(self, index);
            if (fancy) return fancy;
            if (PyErr_Occurred()) return nullptr;
        }
    }
    vector<unique_ptr<VarHolder>> holders;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    VarSlices slices = from_py_object<VarSlices>(index, holders);
    return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, std::move(slices))));
}

} // namespace

PyObject* fast_cat(PyObject* tensors, int64 dim) {
    if (!tracing_fn || !(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors)))
        return not_implemented();
    // Take an owning immutable tuple snapshot so list-mutating finalizers
    // cannot invalidate `items` or `vars` during direct-exec preparation.
    PyObject* tuple_raw = PyTuple_CheckExact(tensors)
        ? (Py_INCREF(tensors), tensors)
        : PySequence_Tuple(tensors);
    if (!tuple_raw) return nullptr;
    PyObjHolder seq(tuple_raw);
    Py_ssize_t n = PyTuple_GET_SIZE(seq.obj);
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    if (n < 2 || n > INT_MAX) return not_implemented();
    vector<Var*> vars(n);
    for (Py_ssize_t i = 0; i < n; i++) {
        if (!PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type)) return not_implemented();
        auto* vh = GET_RAW_PTR(VarHolder, items[i]);
        if (PREDICT_BRANCH_NOT_TAKEN(vh->has_conj_in_view()))
            vh->refresh_conj_if_stale();
        vars[i] = vh->var;
    }
    Var* first = vars[0];
    if (first->placement.explicit_backend) {
        const auto ambient = frontend_placement_request();
        if (ambient.explicit_backend
                && (ambient.device.backend != first->placement.device.backend
                    || ambient.device.index != std::max(first->device_id, 0)))
            return not_implemented();
    }
    int ndim = first->shape.size();
    if (ndim == 0) return not_implemented();
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) return not_implemented();
    NanoString dtype = first->dtype();
    if (dtype.is_unsigned()) return not_implemented();
    if (ndim == 4 && dim == 1) {
        if (auto defer_nhwc = indexing_rope_hooks().cat.should_defer_nhwc_cat) {
            if (defer_nhwc(vars, dtype)) return not_implemented();
        }
    }
    NanoVector shape = first->shape;
    int64 total = 0;
    for (auto* v : vars) {
        if (v->dtype() != dtype || v->shape.size() != ndim || v->num <= 0)
            return not_implemented();
        for (int d = 0; d < ndim; d++)
            if (d != dim && v->shape[d] != shape[d]) return not_implemented();
        if (v->shape[dim] > std::numeric_limits<int64>::max() - total) return not_implemented();
        total += v->shape[dim];
    }
    // A tensor moved to another device keeps no placement to follow; there
    // `jittor.concat` switches devices for the allocation.
    int device = first->device_id;
    if (device >= 0 && device != current_device()) return not_implemented();
    // Preserve ambient-placement conflict guard previously checked in Python.
    if (first->placement.explicit_backend) {
        auto ambient = current_tensor_placement();
        if (ambient.explicit_backend) {
            int first_dev = first->device_id >= 0 ? first->device_id : 0;
            if (ambient.device.backend != first->placement.device.backend
                    || ambient.device.index != first_dev)
                return not_implemented();
        }
    }
    const bool registered = kernel_op_registered("tensor.concat");
    if ((registered || concat_selector_state) && !concat_selector_unchanged())
        return not_implemented();
    ConcatAmpScope amp_scope;
    // Even uniform inputs may need promotion under AMP. The Python path owns
    // those casts, including the cast back to torch.cat's common input dtype.
    if (binary_dtype_infer(ns_add, dtype, dtype) != dtype) return not_implemented();
    PyTensorFrontendScope scope(nullptr, items, n, false);
    bool direct = false;
    if (registered) {
        PyObject* rocm_result = try_rocm_join(items, n, vars, dim, dtype, direct);
        if (rocm_result || PyErr_Occurred()) return rocm_result;
    }
    if (direct) {
        shape = vars[0]->shape;
        total = 0;
        for (auto* v : vars) {
            if (v->shape[dim] > std::numeric_limits<int64>::max() - total) return not_implemented();
            total += v->shape[dim];
        }
    }
    if (registered && !direct) {
        PyObjHolder normalized(PySequence_List(seq.obj));
        PyObjHolder axis(PyLong_FromLongLong(dim));
        PyObjHolder select_args(PyTuple_Pack(2, normalized.obj, axis.obj));
        PyObjHolder name(PyUnicode_FromString("tensor.concat"));
        Py_INCREF(concat_fallback_fn);
        PyObjHolder continuation(concat_fallback_fn);
        PyObject* selected = kernel_select(name.obj, select_args.obj, nullptr);
        if (!selected) return nullptr;
        PyObjHolder kernel(selected);
        if (kernel.obj != Py_None) {
            PyObjHolder provider_inputs(PySequence_Tuple(normalized.obj));
            PyObjHolder provider_args(PyTuple_Pack(2, provider_inputs.obj, axis.obj));
            PyObject* result = PyObject_CallObject(kernel.obj, provider_args.obj);
            if (!result) return nullptr;
            PyObjHolder output(result);
            if (result != Py_None) {
                if (!PyObject_TypeCheck(result, &PyjtVarHolder.ht_type)) {
                    PyErr_SetString(PyExc_TypeError, "concat provider must return a Var or None");
                    return nullptr;
                }
                Var* value = GET_RAW_PTR(VarHolder, result)->var;
                if (value->dtype() != dtype)
                    return to_py_object<VarHolder*>(new VarHolder(make_cat_cast(value, dtype)));
                return output.release();
            }
        }
        PyObjHolder dtype_name(PyUnicode_FromString(dtype.to_cstring()));
        PyObjHolder fallback_args(PyTuple_Pack(3, normalized.obj, axis.obj, dtype_name.obj));
        return PyObject_CallObject(continuation.obj, fallback_args.obj);
    }
    bool has_meta = false;
    bool has_real = false;
    for (auto* v : vars) {
        if (v->is_meta) has_meta = true;
        else has_real = true;
    }
    if (has_meta && has_real) return not_implemented();

    NanoVector out_shape;
    for (int d = 0; d < ndim; d++) out_shape.push_back(d == dim ? total : shape[d]);

    if (!has_meta) {
        if (auto try_cuda_cat = indexing_rope_hooks().cat.try_fast_cat) {
            PyObject* cuda_res = try_cuda_cat(seq.obj, items, n, vars, ndim, dim, dtype);
            if (cuda_res || PyErr_Occurred()) return cuda_res;
        }
    }

    PyObjHolder capturing(PyObject_CallObject(tracing_fn, nullptr));
    if (!capturing.obj) return nullptr;
    int active = PyObject_IsTrue(capturing.obj);
    if (active < 0) return nullptr;
    if (active) return not_implemented();
    VarPtr out = has_meta
        ? make_meta_empty_var(out_shape.to_vector(), dtype)
        : make_empty(out_shape, dtype);
    // The scratch allocation is not a differentiable input to concatenation.
    // Only the tensors copied into it may contribute gradient edges.
    out->set_stop_grad();
    int64 offset = 0;
    for (auto* v : vars) {
        VarSlices slices(ndim);
        for (int d = 0; d < ndim; d++) {
            auto& s = slices.slices[d].slice;
            if (d == dim) {
                s.start = offset; s.stop = offset + v->shape[dim]; s.step = 1; s.mask = 4;
            } else {
                s.start = 0; s.stop = 0; s.step = 1; s.mask = 7;
            }
        }
        out = make_setitem(out, std::move(slices), v, ns_void);
        offset += v->shape[dim];
    }
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
}

PyObject* jt_concat(PyObject* tensors, int64 dim) {
    if (PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors)) {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(tensors);
        PyObject** items = PySequence_Fast_ITEMS(tensors);
        for (Py_ssize_t i = 0; i < n; i++)
            if (PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type))
                GET_RAW_PTR(VarHolder, items[i])->grad_input();
    }
    return fast_cat(tensors, dim);
}

PyObject* fast_getitem(PyObject* self, PyObject* index) {
    return fast_getitem_impl(self, index, true);
}

PyObject* jt_basic_getitem(PyObject* self, PyObject* index, bool gather) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    GET_RAW_PTR(VarHolder, self)->grad_input();
    if (gather && Py_TYPE(self) == &PyjtVarHolder.ht_type
            && (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type) || PyTuple_CheckExact(index))) {
        PyObject* result = var_index_getitem(self, index);
        if (result != Py_NotImplemented) return result;
        Py_DECREF(result);
    }
    return fast_getitem_impl(self, index, gather);
}

PyObject* fast_split_slices(PyObject* self, PyObject* sizes, int64 dim, int gopt_disable) {
    (void)gopt_disable;
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)
            || has_blocking_torch_wrapper_state(self)
            || !(PyList_CheckExact(sizes) || PyTuple_CheckExact(sizes))
            || kernel_op_registered("tensor.getitem")
            || kernel_op_registered("tensor.split"))
        Py_RETURN_NONE;
    auto** attributes = _PyObject_GetDictPtr(self);
    if (attributes && *attributes && PyDict_GetItemString(*attributes, "getitem"))
        Py_RETURN_NONE;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    auto* var = holder->var;
    if (dim < 0 || dim >= var->shape.size() || var->num < 0)
        Py_RETURN_NONE;
    const auto count = Py_SIZE(sizes);
    if (count <= 0 || count > 64) Py_RETURN_NONE;
    auto* items = PySequence_Fast_ITEMS(sizes);
    int64 extents[64];
    int64 remainder = var->shape[dim];
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!PyLong_CheckExact(items[i])) Py_RETURN_NONE;
        int overflow;
        auto extent = PyLong_AsLongLongAndOverflow(items[i], &overflow);
        if (overflow || extent <= 0 || extent > remainder) Py_RETURN_NONE;
        extents[i] = extent;
        remainder -= extent;
    }
    if (remainder) Py_RETURN_NONE;

    PyTensorFrontendScope scope(self);
    Var* input_var = holder->grad_input();
    PyObjHolder outputs(PyTuple_New(count));
    if (!outputs.obj) return nullptr;
    int64 offset = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        VarSlices slices(static_cast<int>(dim) + 1);
        for (int axis = 0; axis < dim; ++axis)
            slices.slices[axis].slice = {0, 0, 1, 7};
        auto end = offset + extents[i];
        slices.slices[dim].slice = {offset, end, 1, 4};
        VarSlices recorded(slices);
        auto* out = new VarHolder(make_getitem(input_var, std::move(slices)));
        out->set_view_of(holder, std::move(recorded));
        if (!runtime_flag_no_grad() && holder->get_requires_grad())
            out->mark_multi_output_view();
        auto* result = to_py_object<VarHolder*>(out);
        if (!result) return nullptr;
        PyTuple_SET_ITEM(outputs.obj, i, result);
        offset = end;
    }
    return outputs.release();
}

} // namespace jittor
