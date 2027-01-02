// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include <algorithm>
#include <cstring>

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_split_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
auto make_split_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");

// Like make_py_var_typed, but resolve the Python ownership policy before
// graph entry. Keep the VarPtr alive until tp_alloc succeeds, and transfer
// ownership to the Python object before attaching a view or scheduling it.
struct SplitViewWrapper {
    PyTypeObject* type;
    bool retain;

    explicit SplitViewWrapper(PyTypeObject* type)
        : type(type), retain(cached_retain_owner(type)) {}

    PyObject* operator()(VarPtr&& value) const {
        PyObjHolder obj(type->tp_alloc(type, 0));
        if (!obj.obj) return nullptr;
        auto* holder = GET_RAW_PTR(VarHolder, obj.obj);
        new (holder) VarHolder(std::move(value));
        GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
        holder->bind_python_owner(obj.obj, retain);
        return obj.release();
    }
};

bool acl_sole_builtin_getitem() {
    static uint64_t cached_epoch = 0;
    static bool cached_ok = false;
    uint64_t ep = kernel_registry_epoch();
    if (ep != cached_epoch) {
        cached_ok = kernel_backend_sole_named_candidate(
            "tensor.getitem", "acl", "jittor.backends.acl.kernels.tensor",
            "getitem_acl", nullptr, {});
        cached_epoch = ep;
    }
    return cached_ok;
}

// Unbind uses unit extents and integer indices, so its views lose one axis.
template <bool Unbind = false>
PyObject* build_split_views_by_extents(PyObject* self, int64 dim,
                                       const int64* extents, Py_ssize_t count,
                                       const SplitViewWrapper& wrap,
                                       bool mark_multi_output = false) {
    if (count <= 0 || count > 4096)
        return nullptr;
    bool acl_builtin_getitem_only = false;
    if (kernel_op_registered("tensor.getitem")) {
        auto* h0 = GET_RAW_PTR(VarHolder, self);
        if (PREDICT_BRANCH_NOT_TAKEN(h0->has_conj_in_view()))
            h0->refresh_conj_if_stale();
        Var* v0 = h0 ? h0->var : nullptr;
        const bool is_acl_var = v0 && (
            (v0->placement.explicit_backend && v0->placement.device.backend == BackendId::Acl)
            || (!v0->placement.explicit_backend
                && accelerator_backend_id() == BackendId::Acl && runtime_use_cuda()));
        if (!is_acl_var || !acl_sole_builtin_getitem())
            return nullptr;
        acl_builtin_getitem_only = true;
    }
    auto** attrs = _PyObject_GetDictPtr(self);
    if (attrs && *attrs && PyDict_GetItemString(*attrs, "getitem"))
        return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    Var* var = holder->var;
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (!Unbind && has_blocking_torch_wrapper_state(self, allow_phys_data))
        return nullptr;
    const int nd = static_cast<int>(var->shape.size());
    if (dim < 0 || dim >= nd || var->num <= 0) return nullptr;

    // Fast path 1: zero-op shared-storage views for finished non-trainable Vars
    const bool detached_or_ng = var_holder_is_non_trainable_for_view(holder);
    if (detached_or_ng && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && !frontend_placement_request().explicit_backend
            && var->mem_ptr && var->is_finished() && var->allocator
            && nd <= 10 && !var->flag(VarFlags::_kept) && !var->flag(VarFlags::_execution_failed)
            && (static_cast<int>(var->storage_strides.size()) == nd || var->is_contiguous())) {
        int64 src_strides[10];
        bool nonneg = true;
        if (static_cast<int>(var->storage_strides.size()) == nd) {
            for (int i = 0; i < nd; ++i) {
                src_strides[i] = var->storage_strides[i];
                if (src_strides[i] < 0) { nonneg = false; break; }
            }
        } else {
            int64 st = 1;
            for (int i = nd - 1; i >= 0; --i) {
                src_strides[i] = st;
                st *= var->shape[i];
            }
        }
        bool all_pos = nonneg;
        for (Py_ssize_t i = 0; all_pos && i < count; ++i) {
            if (!Unbind && extents[i] <= 0) all_pos = false;
        }
        if (all_pos) {
            AutogradPolicyOverride policy_scope({true, true});
            PyObject* raw_outputs = PyTuple_New(count);
            if (!raw_outputs) return nullptr;
            PyObjHolder outputs(raw_outputs);
            NanoVector out_strides_vec;
            for (int a = 0; a < nd; ++a)
                if (!Unbind || a != dim) out_strides_vec.push_back(src_strides[a]);
            const int64 dsz = var->dsize();
            const int64 axis_stride = src_strides[dim];
            int64 offset = 0;
            bool shared_ok = true;
            for (Py_ssize_t i = 0; i < count; ++i) {
                int64 ext = Unbind ? 1 : extents[i];
                NanoVector out_shape;
                for (int a = 0; a < nd; ++a)
                    if (!Unbind || a != dim) out_shape.push_back(a == dim ? ext : var->shape[a]);
                int64 rel_bytes = offset * axis_stride * dsz;
                VarPtr vp(out_shape, var->dtype());
                if (Unbind && nd == 1) vp->set_flag(VarFlags::_is_scalar, 1);
                vp->set_storage_strides(out_strides_vec);
                if (vp->storage_span_bytes() <= 0
                        || !materialize_shared_storage_alias(
                            vp.ptr, var, rel_bytes,
                            /*share_version=*/true, /*inherit_placement=*/true)) {
                    shared_ok = false;
                    break;
                }
                vp->set_flag(VarFlags::_stop_fuse, 1);
                if (autograd_policy.stop_outputs_when_inputs_stopped
                        && (vp->dtype().is_float() || vp->dtype().is_complex())) {
                    vp->flags.set(NodeFlags::_stop_grad, 0);
                } else {
                    vp->set_stop_grad();
                }
                vp->finish_pending_liveness();

                PyObject* raw_part = wrap(std::move(vp));
                if (!raw_part) return nullptr;
                PyObjHolder part(raw_part);
                VarSlices rec(static_cast<int>(dim) + 1);
                for (int a = 0; a < dim; ++a) rec.slices[a].slice = {0, 0, 1, 7};
                if (Unbind) rec.slices[dim].set_int(offset);
                else rec.slices[dim].slice = {offset, offset + ext, 1, 4};
                GET_RAW_PTR(VarHolder, part.obj)->set_view_of(holder, std::move(rec));
                PyTuple_SET_ITEM(outputs.obj, i, part.release());
                offset += ext;
            }
            if (shared_ok) return outputs.release();
        }
    }

    // When ACL's built-in tensor.getitem is active, only take the finished
    // non-trainable shared-storage fast path (matching getitem_acl's native
    // basic-view delegation) and leave training/pending tensors to ACL.
    if (acl_builtin_getitem_only) return nullptr;

    // Fast path 2: single-graph-entry VarSlices construction (handles grad & pending)
    if (!Unbind && has_blocking_torch_wrapper_state(self, false)) return nullptr;
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!Unbind && extents[i] <= 0) return nullptr;
    }
    auto pending_views = [&]() -> PyObject* {
        TensorPlacementScope place_scope(var->placement);
        Var* input_var = holder->grad_input();
        PyObjHolder outputs(PyTuple_New(count));
        if (!outputs.obj) return nullptr;
        int64 offset = 0;
        for (Py_ssize_t i = 0; i < count; ++i) {
            int64 ext = Unbind ? 1 : extents[i];
            VarSlices slices(static_cast<int>(dim) + 1);
            for (int a = 0; a < dim; ++a) slices.slices[a].slice = {0, 0, 1, 7};
            if (Unbind) slices.slices[dim].set_int(offset);
            else slices.slices[dim].slice = {offset, offset + ext, 1, 4};
            VarSlices recorded(slices);
            PyObjHolder part(wrap(make_split_getitem(input_var, std::move(slices))));
            if (!part.obj) return nullptr;
            auto* out = GET_RAW_PTR(VarHolder, part.obj);
            out->set_view_of(holder, std::move(recorded));
            if (mark_multi_output && !runtime_flag_no_grad() && holder->get_requires_grad())
                out->mark_multi_output_view();
            schedule_pending_from_python(out);
            PyTuple_SET_ITEM(outputs.obj, i, part.release());
            offset += ext;
        }
        return outputs.release();
    };
    // Unbind already selected the frontend outside the graph lock.
    if (Unbind) return pending_views();
    PyTensorFrontendScope scope(wrap.type);
    return pending_views();
}

PyObject* cs_kw_dim = nullptr;
PyObject* cs_kw_chunks = nullptr;
PyObject* cs_kw_split_size = nullptr;

inline void ensure_cs_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!cs_kw_dim)) {
        cs_kw_dim = PyUnicode_InternFromString("dim");
        cs_kw_chunks = PyUnicode_InternFromString("chunks");
        cs_kw_split_size = PyUnicode_InternFromString("split_size_or_sections");
    }
}

// A provider may yield one part at a time. Squeeze before requesting the
// next part, including when the first squeeze raises.
PyObject* squeeze_split_parts(PyObject* parts, PyObject* axis) {
    PyObjHolder it(PyObject_GetIter(parts));
    if (!it.obj) return nullptr;
    PyObjHolder result(PyList_New(0));
    if (!result.obj) return nullptr;
    while (PyObject* raw = PyIter_Next(it.obj)) {
        PyObjHolder part(raw);
        PyObject* value = PyObject_CallMethod(part.obj, "squeeze", "O", axis);
        if (!value) return nullptr;
        PyObjHolder item(value);
        if (PyList_Append(result.obj, item.obj) < 0) return nullptr;
    }
    if (PyErr_Occurred()) return nullptr;
    return PyList_AsTuple(result.obj);
}

bool plain_unbind_parts(PyObject* parts, PyTypeObject* type, int64 length) {
    if (!PyTuple_CheckExact(parts) || PyTuple_GET_SIZE(parts) != length) return false;
    // install_fast_tensor_views publishes this descriptor *after* unbind's
    // factory runs. A Python override or a descriptor borrowed from another
    // type/method must go through normal attribute lookup.
    static PyObject* squeeze = PyUnicode_InternFromString("squeeze");
    PyObject* method = _PyType_Lookup(type, squeeze);
    if (!method || Py_TYPE(method) != &PyMethodDescr_Type || PyDescr_TYPE(method) != type
            || strcmp(reinterpret_cast<PyMethodDescrObject*>(method)->d_method->ml_name, "squeeze"))
        return false;
    for (Py_ssize_t i = 0; i < length; ++i) {
        PyObject* part = PyTuple_GET_ITEM(parts, i);
        if (Py_TYPE(part) != type || has_blocking_torch_wrapper_state(part)) return false;
        auto** attrs = _PyObject_GetDictPtr(part);
        if (attrs && *attrs && PyDict_GetItem(*attrs, squeeze)) return false;
    }
    return true;
}

// Keep the public split call, including provider and autograd ownership.
PyObject* unbind_with_grad(PyObject* split, PyObject* self, PyTypeObject* type,
                           const NanoVector& shape, int dim) {
    if (split == Py_None) return nullptr;
    const int64 length = shape[dim];
    PyObjHolder axis(PyLong_FromLong(dim));
    PyObjHolder count(PyLong_FromLongLong(length));
    PyObject* raw = PyObject_CallFunctionObjArgs(split, self, count.obj, axis.obj, nullptr);
    if (!raw) return nullptr;
    PyObjHolder parts(raw);
    if (!plain_unbind_parts(parts.obj, type, length))
        return squeeze_split_parts(parts.obj, axis.obj);

    NanoVector expected, target;
    for (int a = 0; a < shape.size(); ++a) {
        expected.push_back(a == dim ? 1 : shape[a]);
        if (a != dim) target.push_back(shape[a]);
    }
    {
        PyTensorFrontendScope scope(type);
        SplitViewWrapper wrap(type);
        GraphEntryScope entry{true};
        bool plain = true;
        for (Py_ssize_t i = 0; plain && i < length; ++i) {
            Var* v = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(parts.obj, i))->var;
            plain = v && !v->borrowed_storage && !v->has_dynamic_shape()
                && !v->has_unresolved_storage_layout() && !v->is_meta
                && nano_vector_content_eq(v->shape, expected);
        }
        if (plain) {
            PyObjHolder outputs(PyTuple_New(length));
            if (!outputs.obj) return nullptr;
            for (Py_ssize_t i = 0; i < length; ++i) {
                auto* part = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(parts.obj, i));
                TensorPlacementScope place_scope(part->var->placement);
                PyObjHolder item(wrap(make_split_reshape(part->grad_input(), target)));
                if (!item.obj) return nullptr;
                auto* out = GET_RAW_PTR(VarHolder, item.obj);
                out->set_storage_view_of(part, false);
                schedule_pending_from_python(out);
                PyTuple_SET_ITEM(outputs.obj, i, item.release());
            }
            return outputs.release();
        }
    }
    return squeeze_split_parts(parts.obj, axis.obj);
}

PyObject* fast_unbind_impl(PyObject* state, PyObject* self, int64 dim) {
    PyObject* tensor_type = PyTuple_GET_ITEM(state, 1);
    // Parameter is published after the Tensor installer runs.
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(tensor_type)
            && Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_param_type))
        return nullptr;
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)
            || (getitem_selector_state && !getitem_selector_unchanged())) return nullptr;
    auto* type = reinterpret_cast<PyTypeObject*>(tensor_type);
    NanoVector shape;
    {
        PyTensorFrontendScope scope(type);
        SplitViewWrapper wrap(type);
        GraphEntryScope entry{true};
        auto* holder = GET_RAW_PTR(VarHolder, self);
        if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
            holder->refresh_conj_if_stale();
        Var* var = holder->var;
        if (!var || var->is_meta || var->borrowed_storage || var->has_dynamic_shape()
                || var->has_unresolved_storage_layout()) return nullptr;
        const int nd = static_cast<int>(var->shape.size());
        if (nd < 1 || nd > 10 || dim < -nd || dim >= nd) return nullptr;
        if (dim < 0) dim += nd;
        const int64 length = var->shape[dim];
        if (!length) return PyTuple_New(0);
        if (length < 0 || length > 4096 || var->num <= 0
                || (var->is_finished() && !var->mem_ptr)) return nullptr;
        if (runtime_flag_no_grad() || !holder->get_requires_grad())
            return build_split_views_by_extents<true>(self, dim, nullptr, length, wrap);
        if (nd == 1) return nullptr;  // squeeze also marks logical scalars
        shape = var->shape;
    }
    // Neither the split provider nor a fallback squeeze may run under the graph lock.
    return unbind_with_grad(PyTuple_GET_ITEM(state, 2), self, type, shape, static_cast<int>(dim));
}

PyObject* fast_unbind_cfunc(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    try {
        const Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
        if (nkw) ensure_cs_kw_interns();
        if ((n == 1 && (!nkw || (nkw == 1 && PyTuple_GET_ITEM(kwnames, 0) == cs_kw_dim)))
                || (n == 2 && !nkw)) {
            int64 dim = 0;
            if (n + nkw == 1 || exact_int(args[1], dim)) {
                PyObject* result = fast_unbind_impl(state, args[0], dim);
                if (result || PyErr_Occurred()) return result;
            }
        }
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in unbind");
        return nullptr;
    }
}

PyObject* fast_chunk_cfunc(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        if (n >= 1 && n <= 3) {
            PyObject* self = args[0];
            bool has_chunks = (n >= 2);
            bool has_dim = (n >= 3);
            PyObject* chunks_obj = has_chunks ? args[1] : nullptr;
            PyObject* dim_obj = has_dim ? args[2] : nullptr;
            bool ok = true;
            if (kwnames) {
                ensure_cs_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if (k == cs_kw_dim && !has_dim) { has_dim = true; dim_obj = v; }
                    else if (k == cs_kw_chunks && !has_chunks) { has_chunks = true; chunks_obj = v; }
                    else { ok = false; break; }
                }
            }
            if (ok && chunks_obj) {
                int64 chunks = 0, dim = 0;
                if (exact_int(chunks_obj, chunks) && (!dim_obj || exact_int(dim_obj, dim))) {
                    GraphEntryScope entry{true};
                    PyObject* res = compat_fast_detail::fast_chunk_impl(self, chunks, dim, ttype, ptype);
                    if (res || PyErr_Occurred()) return res;
                } else {
                    PyErr_Clear();
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in chunk");
        return nullptr;
    }
}

PyObject* fast_split_cfunc(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        if (n >= 1 && n <= 3) {
            PyObject* self = args[0];
            bool has_sz = (n >= 2);
            bool has_dim = (n >= 3);
            PyObject* sz_obj = has_sz ? args[1] : nullptr;
            PyObject* dim_obj = has_dim ? args[2] : nullptr;
            bool ok = true;
            if (kwnames) {
                ensure_cs_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if (k == cs_kw_dim && !has_dim) { has_dim = true; dim_obj = v; }
                    else if (k == cs_kw_split_size && !has_sz) { has_sz = true; sz_obj = v; }
                    else { ok = false; break; }
                }
            }
            if (ok && sz_obj) {
                int64 dim = 0;
                if (!dim_obj || exact_int(dim_obj, dim)) {
                    GraphEntryScope entry{true};
                    PyObject* res = compat_fast_detail::fast_split_impl(self, sz_obj, dim, ttype, ptype);
                    if (res || PyErr_Occurred()) return res;
                } else {
                    PyErr_Clear();
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in split");
        return nullptr;
    }
}

} // namespace

namespace compat_fast_detail {

PyObject* fast_chunk_impl(PyObject* self, int64 chunks, int64 dim,
                          PyObject* tensor_type, PyObject* param_type) {
    PyTypeObject* tp = Py_TYPE(self);
    if (tp != reinterpret_cast<PyTypeObject*>(tensor_type)
            && !(param_type && param_type != Py_None && tp == reinterpret_cast<PyTypeObject*>(param_type)))
        return nullptr;
    if (chunks <= 0) return nullptr;
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    int nd = static_cast<int>(var->shape.size());
    if (nd <= 0) return nullptr;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) return nullptr;
    int64 len = var->shape[dim];
    if (len <= 0) return nullptr;
    int64 extents[64];
    Py_ssize_t count = 0;
    if (len <= chunks) {
        if (len > 64) return nullptr;
        count = static_cast<Py_ssize_t>(len);
        for (Py_ssize_t i = 0; i < count; ++i) extents[i] = 1;
    } else {
        int64 step = (len - 1) / chunks + 1;
        for (int64 start = 0; start < len; start += step) {
            if (count >= 64) return nullptr;
            extents[count++] = std::min(step, len - start);
        }
    }
    return build_split_views_by_extents(self, dim, extents, count,
        SplitViewWrapper(reinterpret_cast<PyTypeObject*>(tensor_type)),
        /*mark_multi_output=*/true);
}

PyObject* fast_split_impl(PyObject* self, PyObject* split_size_or_sections, int64 dim,
                          PyObject* tensor_type, PyObject* param_type) {
    if (kernel_op_registered("tensor.split"))
        return nullptr;
    PyTypeObject* tp = Py_TYPE(self);
    if (tp != reinterpret_cast<PyTypeObject*>(tensor_type)
            && !(param_type && param_type != Py_None && tp == reinterpret_cast<PyTypeObject*>(param_type)))
        return nullptr;
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    int nd = static_cast<int>(var->shape.size());
    if (nd <= 0) return nullptr;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) return nullptr;
    int64 len = var->shape[dim];
    if (len <= 0) return nullptr;
    int64 stack_extents[64];
    vector<int64> heap_extents;
    const int64* extents_ptr = stack_extents;
    Py_ssize_t count = 0;
    int64 fixed_sz = 0;
    if (exact_int(split_size_or_sections, fixed_sz)) {
        if (fixed_sz <= 0) return nullptr;
        int64 nparts = 1 + (len - 1) / fixed_sz;
        if (nparts <= 0 || nparts > 4096) return nullptr;
        int64* dst = stack_extents;
        if (nparts > 64) {
            heap_extents.resize(static_cast<size_t>(nparts));
            dst = heap_extents.data();
            extents_ptr = dst;
        }
        int64 rem = len;
        for (int64 i = 0; i < nparts; ++i) {
            int64 ext = (rem < fixed_sz) ? rem : fixed_sz;
            dst[count++] = ext;
            rem -= ext;
        }
    } else {
        PyErr_Clear();
        if (!PyTuple_CheckExact(split_size_or_sections) && !PyList_CheckExact(split_size_or_sections))
            return nullptr;
        count = PySequence_Fast_GET_SIZE(split_size_or_sections);
        if (count <= 0 || count > 4096) return nullptr;
        int64* dst = stack_extents;
        if (count > 64) {
            heap_extents.resize(static_cast<size_t>(count));
            dst = heap_extents.data();
            extents_ptr = dst;
        }
        PyObject** items = PySequence_Fast_ITEMS(split_size_or_sections);
        int64 remaining = len;
        for (Py_ssize_t i = 0; i < count; ++i) {
            int64 ext = 0;
            if (!exact_int(items[i], ext) || ext <= 0 || ext > remaining) {
                PyErr_Clear();
                return nullptr;
            }
            dst[i] = ext;
            remaining -= ext;
        }
        if (remaining != 0) return nullptr;
    }
    return build_split_views_by_extents(self, dim, extents_ptr, count,
        SplitViewWrapper(reinterpret_cast<PyTypeObject*>(tensor_type)),
        /*mark_multi_output=*/true);
}

} // namespace compat_fast_detail

PyObject* make_fast_unbind(PyObject* fallback, PyObject* tensor_type, PyObject* split) {
    if (!PyCallable_Check(fallback) || !PyType_Check(tensor_type)
            || !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(tensor_type), &PyjtVarHolder.ht_type)
            || (split != Py_None && !PyCallable_Check(split))) {
        PyErr_SetString(PyExc_TypeError,
            "expected a callable fallback, a Var type and a callable split or None");
        return nullptr;
    }
    static PyMethodDef def = {"unbind",
        reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(fast_unbind_cfunc)),
        METH_FASTCALL | METH_KEYWORDS,
        "unbind($self, /, input, dim=0)\n--\n\nReturn views with one axis removed."};
    PyObjHolder state(PyTuple_Pack(3, fallback, tensor_type, split));
    if (!state.obj) return nullptr;
    PyObjHolder owner(PyObject_GetAttrString(fallback, "__module__"));
    if (!owner.obj) return nullptr;
    return PyCFunction_NewEx(&def, state.obj, owner.obj);
}

PyObject* make_fast_chunk(PyObject* fallback, PyObject* tensor_type, PyObject* param_type) {
    static PyMethodDef def = {"chunk",
        reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(fast_chunk_cfunc)),
        METH_FASTCALL | METH_KEYWORDS,
        "chunk($self, /, input, chunks, dim=0)\n--\n\nSplit a tensor into a specific number of chunks."};
    PyObjHolder state(PyTuple_Pack(3, fallback, tensor_type, param_type ? param_type : Py_None));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) { PyErr_Clear(); owner = Py_None; Py_INCREF(owner); }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(&def, state.obj, owner_hold.obj);
}

PyObject* make_fast_split(PyObject* fallback, PyObject* tensor_type, PyObject* param_type) {
    static PyMethodDef def = {"split",
        reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(fast_split_cfunc)),
        METH_FASTCALL | METH_KEYWORDS,
        "split($self, /, tensor, split_size_or_sections, dim=0)\n--\n\nSplit a tensor into chunks."};
    PyObjHolder state(PyTuple_Pack(3, fallback, tensor_type, param_type ? param_type : Py_None));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) { PyErr_Clear(); owner = Py_None; Py_INCREF(owner); }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(&def, state.obj, owner_hold.obj);
}

} // namespace jittor
