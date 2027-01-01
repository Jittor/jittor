#include <mutex>
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/backend_dispatch.h"
#include "ops/broadcast_to_op.h"
#include <cmath>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

namespace {
auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
auto make_cat_cast = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&, string&&,
    vector<string>&&, string&&, string&&, vector<string>&&, string&&, DataMap&&, string&&>("code");
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");
auto make_strided_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&, bool>("code");
#if defined(IS_CUDA) && !defined(IS_COREX)
auto make_native_cuda_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    NativeCudaCode>("code");
#endif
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
#if defined(IS_CUDA) && !defined(IS_COREX)
    // Defer 4-D dim=1 inference concat on CUDA when any input is a channels-last
    // (NHWC) view to `jittor.concat` -> `try_concat_nhwc_channels_cuda` so it
    // stays in NHWC instead of transposing every NHWC input to NCHW.
    if (ndim == 4 && dim == 1 && runtime_flag_no_grad() && var_targets_cuda(first)
            && (dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32)) {
        for (auto* v : vars) {
            if (!v->is_contiguous()
                    && v->storage_offset_bytes == 0
                    && v->storage_strides.size() == 4
                    && v->storage_strides[1] == 1) {
                return not_implemented();
            }
        }
    }
#endif
    NanoVector shape = first->shape;
    int64 total = 0;
    for (auto* v : vars) {
        if (v->dtype() != dtype || (int)v->shape.size() != ndim || v->num <= 0)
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
        // torch.cat normalizes to a list before selection; concat then passes
        // a tuple of the promoted inputs to its provider. Keep that observable
        // distinction for custom supports predicates and implementations.
        PyObjHolder normalized(PySequence_List(seq.obj));
        PyObjHolder axis(PyLong_FromLongLong(dim));
        PyObjHolder select_args(PyTuple_Pack(2, normalized.obj, axis.obj));
        PyObjHolder name(PyUnicode_FromString("tensor.concat"));
        // A provider can rebind the fast paths while it runs. Keep this call's
        // continuation alive independently of the binding's next value.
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

    // Single-path precompiled multi-input CUDA concatenation via
    // BackendOpSlot::Cat2 / CatN (direct-exec when materialized & no_grad,
    // FastCat2Op / FastCatNOp otherwise — zero duplicate eager side-paths).
    if (!has_meta
            && accelerator_backend_id() == BackendId::Cuda
            && (dtype.dsize() == 1 || dtype.dsize() == 2
                || dtype.dsize() == 4 || dtype.dsize() == 8)
            && query_dispatch_context(vars).backend == "cuda") {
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
                PyObject* call_args[2] = {seq.obj, dim_obj.obj};
                PyTensorFrontendScope frontend_scope(nullptr, items, n, true);
                PyObject* res = entry.py_fn(call_args, 2);
                if (res) return res;
                if (PyErr_Occurred()) return nullptr;
            }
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
        out = make_setitem(out, move(slices), v, ns_void);
        offset += v->shape[dim];
    }
    return to_py_object<VarHolder*>(new VarHolder(move(out)));
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline bool fancy_unicode_key_eq(PyObject* exact_u, PyObject* interned) {
    return exact_u == interned || PyUnicode_Compare(exact_u, interned) == 0;
}

// Callback-free wrapper inspection matching Stage-0 fast_direct_exec.h contract:
// never invokes __getattr__, __bool__, __hash__, __eq__, or Python descriptors.
static inline bool has_blocking_fancy_wrapper_state(PyObject* obj) {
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

static inline bool is_full_slice_obj(PyObject* obj) {
    if (!PySlice_Check(obj)) return false;
    auto* sl = reinterpret_cast<PySliceObject*>(obj);
    return sl->start == Py_None && sl->stop == Py_None && sl->step == Py_None;
}

// Single-path fancy 1D/2D CUDA indexing:
// handles x[idx], x[idx, :], x[None, idx], x[None, idx, :], x[idx0, idx1], x[idx0, idx1, None]
// via BackendOpSlot::Gather (direct-exec or FastGatherOp).
static PyObject* try_fast_fancy_getitem_cuda(PyObject* self, PyObject* index) {
    if (accelerator_backend_id() != BackendId::Cuda) return nullptr;
    if (kernel_op_registered("tensor.getitem")) return nullptr;
    if (getitem_selector_state && !getitem_selector_unchanged()) return nullptr;
    if (has_blocking_fancy_wrapper_state(self)) return nullptr;

    PyObject* idx_a = nullptr;
    PyObject* idx_b = nullptr;
    int shape_mode = 0; // 0=plain, 1=leading None, 2=trailing None on fancy2d
    size_t min_rank = 1;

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
#endif

static PyObject* fast_getitem_impl(PyObject* self, PyObject* index, bool allow_fancy) {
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
#if defined(IS_CUDA) && !defined(IS_COREX)
            if (allow_fancy && (n == 2 || n == 3)) {
                PyObject* fancy = try_fast_fancy_getitem_cuda(self, index);
                if (fancy) return fancy;
                if (PyErr_Occurred()) return nullptr;
            }
#endif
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
#if defined(IS_CUDA) && !defined(IS_COREX)
        if (allow_fancy) {
            PyObject* fancy = try_fast_fancy_getitem_cuda(self, index);
            if (fancy) return fancy;
            if (PyErr_Occurred()) return nullptr;
        }
#endif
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
                // An owner is a tensor, whose truth value is not a question to
                // ask: being there is the answer.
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
                            out_holder->set_view_of(holder, move(rec));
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
                    Py_TYPE(self), make_getitem(var, move(slices)), false));
                if (!obj.obj) return nullptr;
                auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
                out_holder->set_view_of(holder, move(recorded));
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
                Py_TYPE(self), make_getitem(var, move(slices)), false));
            if (!obj.obj) return nullptr;
            auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
            out_holder->set_view_of(holder, move(recorded));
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
        // _dispatch_slices creates a fresh tuple for tuple indices. The items
        // need no conversion in this subset, but supports sees that same form.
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
                        out->set_view_of(holder, move(recorded));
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
    auto* out = new VarHolder(make_getitem(var, move(slices)));
    out->set_view_of(holder, move(recorded));
    return to_py_object<VarHolder*>(out);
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
        VarSlices slices(dim + 1);
        for (int axis = 0; axis < dim; ++axis)
            slices.slices[axis].slice = {0, 0, 1, 7};
        auto end = offset + extents[i];
        slices.slices[dim].slice = {offset, end, 1, 4};
        VarSlices recorded(slices);
        auto* out = new VarHolder(make_getitem(input_var, move(slices)));
        out->set_view_of(holder, move(recorded));
        if (!runtime_flag_no_grad() && holder->get_requires_grad())
            out->mark_multi_output_view();
        auto* result = to_py_object<VarHolder*>(out);
        if (!result) return nullptr;
        PyTuple_SET_ITEM(outputs.obj, i, result);
        offset = end;
    }
    return outputs.release();
}

namespace {
Op* pending_producer(Var* var) {
    return var->is_finished() ? nullptr : var->input();
}

Var* without_clones(Var* var) {
    static const OpId clone = get_op_id("clone");
    static const OpId contiguous = get_op_id("contiguous");
    while (auto* op = pending_producer(var)) {
        if ((!op->is_op(clone) && !op->is_op(contiguous)) || op->_inputs.empty()) break;
        if (!runtime_flag_no_grad() && (op->is_stop_grad() || var->is_stop_grad())) break;
        Var* in = op->input(0);
        if (!in || in->shape != var->shape || in->dtype() != var->dtype()) break;
        var = in;
    }
    return var;
}

Var* rope_factor_source(Var* factor, Var* source) {
    static const OpId clone = get_op_id("clone");
    while (factor != source) {
        auto* op = pending_producer(factor);
        if (!op || op->_inputs.empty())
            break;
        if (op->is_op(clone)) {
            if (!runtime_flag_no_grad() && op->is_stop_grad()) break;
            factor = op->input(0);
            continue;
        }
        if (op->is_op(op_ids::broadcast_to())) {
            auto* bcast = static_cast<BroadcastToOp*>(op);
            Var* src = op->input(0);
            if (src->shape.size() > factor->shape.size())
                break;
            uint32 inserted = bcast->bcast_mask & ~bcast->keepdims_mask;
            uint32 pad = (uint32)(factor->shape.size() - src->shape.size());
            if ((inserted >> pad) != 0)
                break;
            factor = src;
            continue;
        }
        break;
    }
    return factor;
}

const NanoVector* transpose_axes(Op* op) {
    if (auto* transpose = dynamic_cast<TransposeOp*>(op)) return &transpose->axes;
    if (auto* transpose = dynamic_cast<FuseTransposeOp*>(op)) return &transpose->axes;
    return nullptr;
}

Var* before_matching_transpose(Var* value, const NanoVector& axes) {
    auto* op = pending_producer(value);
    const auto* inner_axes = transpose_axes(op);
    return inner_axes && nano_vector_content_eq(*inner_axes, axes) && !op->_inputs.empty()
        ? op->input(0) : nullptr;
}

// Phase 1 eager storage views materialize `Transpose(Broadcast(finished_factor))`
// into a finished strided Var (clearing its producer op). Given an involution
// `axes`, invert the permutation and collapse stride-0 broadcast dimensions via
// a zero-copy Phase 2 VarStorage alias to recover the un-transposed factor.
VarPtr recover_eager_transposed_factor(Var* transposed, const NanoVector& axes) {
    const int rank = static_cast<int>(axes.size());
    if (!transposed || !transposed->is_finished() || !transposed->mem_ptr
            || !transposed->allocator || transposed->borrowed_storage
            || transposed->flag(VarFlags::_is_swapped)
            || transposed->num <= 0 || rank <= 0 || rank > 10
            || static_cast<int>(transposed->shape.size()) != rank)
        return {};
    int64 out_shape_arr[10];
    int64 out_stride_arr[10];
    for (int i = 0; i < rank; ++i) {
        const int src_ax = static_cast<int>(axes[i]);
        int64 ext = transposed->shape[src_ax];
        int64 st = transposed->storage_stride(src_ax);
        if (ext <= 0 || st < 0) return {};
        if (ext > 1 && st == 0) ext = 1;
        out_shape_arr[i] = ext;
        out_stride_arr[i] = st;
    }
    // Canonicalize unit-extent strides so contiguous factors report is_contiguous().
    int64 running = 1;
    for (int i = rank - 1; i >= 0; --i) {
        if (out_shape_arr[i] == 1) {
            out_stride_arr[i] = running;
        } else {
            running = out_stride_arr[i] * out_shape_arr[i];
        }
    }
    NanoVector out_shape, out_strides;
    for (int i = 0; i < rank; ++i) {
        out_shape.push_back(out_shape_arr[i]);
        out_strides.push_back(out_stride_arr[i]);
    }
    VarPtr vp(out_shape, transposed->dtype());
    vp->set_storage_strides(out_strides);
    if (vp->storage_span_bytes() <= 0
            || !materialize_shared_storage_alias(
                vp.ptr, transposed, /*rel_offset_bytes=*/0,
                /*share_version=*/true, /*inherit_placement=*/true))
        return {};
    vp->set_flag(VarFlags::_stop_fuse, 1);
    if (transposed->is_stop_grad()) vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

// Compute the 4D-padded extents of a rotation factor, collapsing any
// finished stride-0 broadcast dimensions (created by Phase 1 eager storage
// views on `Broadcast(finished_cos)`) without allocating until CodeOp build.
bool compute_rope_factor_extents(Var* factor, const NanoVector& q_shape,
                                 int64 out_extents[4], bool& needs_collapse) {
    needs_collapse = false;
    if (!factor || q_shape.size() != 4) return false;
    const int rank = static_cast<int>(factor->shape.size());
    if (rank <= 0 || rank > 4) return false;
    const bool is_fin = factor->is_finished();
    const bool can_collapse = is_fin && factor->mem_ptr
        && factor->allocator && !factor->borrowed_storage
        && !factor->flag(VarFlags::_is_swapped) && factor->num > 0;
    for (int i = 0; i < 4; ++i) out_extents[i] = 1;
    const int pad = 4 - rank;
    for (int i = 0; i < rank; ++i) {
        int64 ext = factor->shape[i];
        if (ext <= 0) return false;
        // Validate broadcast compatibility of the factor's actual shape against
        // q_shape before collapsing any stride-0 broadcast dimension.
        if (ext != 1 && ext != q_shape[pad + i]) return false;
        if (is_fin) {
            const int64 st = factor->storage_stride(i);
            // Reject negative strides and expanded stride-0 last axes upfront
            // so recover_eager_transposed_factor can never shrink the head dim.
            if (st < 0) return false;
            if (pad + i == 3 && ext > 1 && st == 0) return false;
            if (pad + i < 3 && can_collapse && ext > 1 && st == 0) {
                ext = 1;
                needs_collapse = true;
            }
        }
        out_extents[pad + i] = ext;
    }
    return true;
}

bool matches_validated_rope_extents(Var* v, const int64 expected[4]) {
    if (!v) return false;
    const int r = static_cast<int>(v->shape.size());
    if (r <= 0 || r > 4) return false;
    const int pad = 4 - r;
    for (int i = 0; i < pad; ++i)
        if (expected[i] != 1) return false;
    for (int i = 0; i < r; ++i)
        if (v->shape[i] != expected[pad + i]) return false;
    return true;
}

VarPtr collapse_eager_broadcast_factor(Var* factor) {
    if (!factor) return {};
    const int rank = static_cast<int>(factor->shape.size());
    if (rank <= 0 || rank > 4) return {};
    NanoVector identity;
    for (int i = 0; i < rank; ++i) identity.push_back(i);
    return recover_eager_transposed_factor(factor, identity);
}

} // namespace

namespace compat_fast_detail {
VarPtr matching_rotate_half_slices_owned(Var* upper_raw, Var* lower_raw, int64 dim,
                                         Var* neg_outer, Op* neg_op) {
    constexpr int rank = 4;
    if (!upper_raw || !lower_raw || dim != rank - 1
            || upper_raw->shape.size() != rank || lower_raw->shape.size() != rank
            || upper_raw->shape != lower_raw->shape)
        return nullptr;
    const auto half = upper_raw->shape[dim];
    if (half <= 0 || lower_raw->shape[dim] != half) return nullptr;
    Var* upper = without_clones(upper_raw);
    Var* lower = without_clones(lower_raw);
    Op* upper_slice = pending_producer(upper);
    Op* lower_slice = pending_producer(lower);
    auto grad_chain_broken = [&](Var* src) -> bool {
        if (runtime_flag_no_grad() || src->is_stop_grad())
            return false;
        return (neg_outer && neg_outer->is_stop_grad())
            || upper_raw->is_stop_grad() || lower_raw->is_stop_grad()
            || (neg_op && neg_op->is_stop_grad())
            || upper->is_stop_grad() || lower->is_stop_grad()
            || (upper_slice && upper_slice->is_stop_grad())
            || (lower_slice && lower_slice->is_stop_grad());
    };
    // Physical share-ring recovery is strictly limited to no_grad when no async
    // executor batch is mutating rings, and holds share_ring_mutex() while
    // validating and acquiring an owning VarPtr to the recovered source.
    if (!upper_slice && !lower_slice
            && runtime_flag_no_grad()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && upper->is_finished() && lower->is_finished()
            && upper->mem_ptr && lower->mem_ptr
            && upper->dtype() == lower->dtype()) {
        const int64 elem_bytes = lower->dsize();
        const int64 half_bytes = half * elem_bytes;
        if (elem_bytes > 0
                && upper->storage_offset_bytes == lower->storage_offset_bytes + static_cast<size_t>(half_bytes)
                && static_cast<const char*>(upper->mem_ptr)
                    == static_cast<const char*>(lower->mem_ptr) + half_bytes) {
            std::lock_guard<std::mutex> ring_lock(share_ring_mutex());
            if (upper->allocator && upper->allocator == lower->allocator
                    && upper->allocation == lower->allocation
                    && lower->share_next) {
                int hops = 0;
                for (Var* cand = lower->share_next; cand && cand != lower && hops < 32;
                        cand = cand->share_next, ++hops) {
                    if (!cand->is_finished() || !cand->mem_ptr
                            || cand->flag(VarFlags::_execution_failed)
                            || cand->dtype() != lower->dtype()
                            || cand->shape.size() != rank
                            || cand->shape[dim] != 2 * half
                            || cand->storage_stride(dim) != 1
                            || cand->storage_offset_bytes != lower->storage_offset_bytes
                            || cand->mem_ptr != lower->mem_ptr)
                        continue;
                    bool match = true;
                    for (int axis = 0; axis < rank; ++axis) {
                        if (axis != dim
                                && (cand->shape[axis] != upper_raw->shape[axis]
                                    || cand->shape[axis] != lower_raw->shape[axis])) {
                            match = false;
                            break;
                        }
                        const auto stride = cand->storage_stride(axis);
                        if (lower->storage_stride(axis) != stride
                                || upper->storage_stride(axis) != stride) {
                            match = false;
                            break;
                        }
                    }
                    if (match)
                        return VarPtr(cand);
                }
            }
        }
        return nullptr;
    }
    if (!upper_slice || !lower_slice || upper_slice->_inputs.empty() || lower_slice->_inputs.empty())
        return nullptr;
    if (upper_slice->is_op(op_ids::getitem()) && lower_slice->is_op(op_ids::getitem())) {
        Var* source = lower_slice->input(0);
        if (source != upper_slice->input(0) || source->shape.size() != rank
                || source->shape[dim] != 2 * half || source->storage_stride(dim) != 1)
            return nullptr;
        if (grad_chain_broken(source))
            return nullptr;
        for (int axis = 0; axis < rank; ++axis) {
            if (axis != dim && source->shape[axis] != upper_raw->shape[axis]) return nullptr;
            const auto stride = source->storage_stride(axis);
            if (lower->storage_stride(axis) != stride || upper->storage_stride(axis) != stride)
                return nullptr;
        }
        const auto offset = source->storage_offset_bytes;
        if (lower->storage_offset_bytes != offset || upper->storage_offset_bytes != offset + half * source->dsize())
            return nullptr;
        return source;
    }
    if (upper_slice->is_op(op_ids::code()) && lower_slice->is_op(op_ids::code())) {
        auto* upper_code = static_cast<CodeOp*>(upper_slice);
        auto* lower_code = static_cast<CodeOp*>(lower_slice);
        if (upper_code->backend != "acl" || lower_code->backend != "acl")
            return nullptr;
        static const OpId clone_id = get_op_id("clone");
        static const OpId contiguous_id = get_op_id("contiguous");
        auto unwrap_copy = [&](Var* v) -> Var* {
            while (auto* op = pending_producer(v)) {
                if ((!op->is_op(clone_id) && !op->is_op(contiguous_id)) || op->_inputs.empty())
                    break;
                if (!runtime_flag_no_grad() && op->is_stop_grad())
                    break;
                v = op->input(0);
            }
            return v;
        };
        Var* source = unwrap_copy(lower_code->input(0));
        if (source != unwrap_copy(upper_code->input(0)) || source->shape.size() != rank
                || source->shape[dim] != 2 * half)
            return nullptr;
        if (grad_chain_broken(source))
            return nullptr;
        if (!runtime_flag_no_grad() && !source->is_stop_grad()
                && (lower_code->input(0)->is_stop_grad() || upper_code->input(0)->is_stop_grad()))
            return nullptr;
        for (int axis = 0; axis < rank - 1; ++axis) {
            if (source->shape[axis] != upper_raw->shape[axis]) return nullptr;
        }
        auto check_acl_slice = [&](const DataMap& d, int64 last_begin, int64 last_end) -> bool {
            auto eq = [&](const char* k, double expected) -> bool {
                auto it = d.find(k);
                return it != d.end() && it->second == expected;
            };
            if (!eq("acl_payload.SliceV2_op.op.536c6963655632", 1.0)
                    || !eq("acl_payload.SliceV2_op.fields", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.0.name.61786573", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.0.length", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.1.name.626567696e73", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.1.length", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.2.name.656e6473", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.2.length", 4.0)
                    || !eq("acl_payload.SliceV2_op.field.3.name.7374657073", 3.0)
                    || !eq("acl_payload.SliceV2_op.field.3.length", 4.0))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.0.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.0.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.1.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.2.lo", 2.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.0.item.3.lo", 3.0))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.1.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.0.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.1.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.2.lo", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.1.item.3.lo", double(last_begin)))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.2.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.0.lo", double(source->shape[0]))
                    || !eq("acl_payload.SliceV2_op.field.2.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.1.lo", double(source->shape[1]))
                    || !eq("acl_payload.SliceV2_op.field.2.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.2.lo", double(source->shape[2]))
                    || !eq("acl_payload.SliceV2_op.field.2.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.2.item.3.lo", double(last_end)))
                return false;
            if (!eq("acl_payload.SliceV2_op.field.3.item.0.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.0.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.1.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.1.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.2.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.2.lo", 1.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.3.hi", 0.0)
                    || !eq("acl_payload.SliceV2_op.field.3.item.3.lo", 1.0))
                return false;
            return true;
        };
        if (check_acl_slice(lower_code->effective_data(), 0, half)
                && check_acl_slice(upper_code->effective_data(), half, 2 * half))
            return source;
    }
    return nullptr;
}

VarPtr matching_rotate_half_source_owned(Var* negative, Var* positive, int64 dim) {
    constexpr int rank = 4;
    if (!negative || !positive || dim != rank - 1
            || negative->shape.size() != rank || positive->shape.size() != rank
            || negative->shape != positive->shape)
        return nullptr;
    Var* neg_var = without_clones(negative);
    Op* negation = pending_producer(neg_var);
    if (!negation || !negation->is_op(op_ids::unary()) || negation->ns != ns_negative
            || negation->inputs().size() != 1 || negation->input(0)->shape != negative->shape)
        return nullptr;
    return matching_rotate_half_slices_owned(negation->input(0), positive, dim, negative, negation);
}
} // namespace compat_fast_detail

PyObject* rotate_half_source(PyObject* negative, PyObject* positive, int64 dim) {
    if (PyObject_TypeCheck(negative, &PyjtVarHolder.ht_type)
            && PyObject_TypeCheck(positive, &PyjtVarHolder.ht_type)) {
        VarPtr source = matching_rotate_half_source_owned(
            GET_RAW_PTR(VarHolder, negative)->var,
            GET_RAW_PTR(VarHolder, positive)->var, dim);
        if (source) {
            PyTensorFrontendScope scope(positive);
            return to_py_object<VarHolder*>(new VarHolder(std::move(source)));
        }
    }
    Py_RETURN_NONE;
}

PyObject* neox_rope_cosine(PyObject* product, PyObject* source) {
    if (!PyObject_TypeCheck(product, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* original = GET_RAW_PTR(VarHolder, source)->var;
    auto* prod_var = GET_RAW_PTR(VarHolder, product)->var;
    if (!runtime_flag_no_grad() && !original->is_stop_grad() && prod_var->is_stop_grad())
        Py_RETURN_NONE;
    auto* multiply = pending_producer(prod_var);
    const auto* outer_axes = transpose_axes(multiply);
    if (outer_axes) {
        const auto& axes = *outer_axes;
        const int rank = axes.size();
        if (!rank || multiply->_inputs.empty()) Py_RETURN_NONE;
        for (int i = 0; i < rank; ++i) {
            const auto axis = axes[i];
            if (axis < 0 || axis >= rank || axes[axis] != i) Py_RETURN_NONE;
        }
        multiply = pending_producer(multiply->input(0));
    }
    if (!multiply || !multiply->is_op(op_ids::binary()) || multiply->ns != ns_multiply
            || multiply->inputs().size() < 2)
        Py_RETURN_NONE;
    Var* left = multiply->input(0);
    Var* right = multiply->input(1);
    VarPtr recovered_other;
    if (outer_axes) {
        Var* l_src = before_matching_transpose(left, *outer_axes);
        Var* r_src = before_matching_transpose(right, *outer_axes);
        if (l_src && r_src) {
            left = l_src;
            right = r_src;
        } else if (l_src && right->is_finished()) {
            if (rope_factor_source(l_src, original) != original) Py_RETURN_NONE;
            recovered_other = recover_eager_transposed_factor(right, *outer_axes);
            if (!recovered_other) Py_RETURN_NONE;
            left = l_src;
            right = recovered_other.ptr;
        } else if (r_src && left->is_finished()) {
            if (rope_factor_source(r_src, original) != original) Py_RETURN_NONE;
            recovered_other = recover_eager_transposed_factor(left, *outer_axes);
            if (!recovered_other) Py_RETURN_NONE;
            left = recovered_other.ptr;
            right = r_src;
        } else {
            Py_RETURN_NONE;
        }
    }
    left = rope_factor_source(left, original);
    right = rope_factor_source(right, original);
    if (!runtime_flag_no_grad() && !original->is_stop_grad() && multiply->is_stop_grad())
        Py_RETURN_NONE;
    Var* other = left == original ? right : right == original ? left : nullptr;
    if (other) {
        if (!runtime_flag_no_grad() && !other->is_stop_grad()
                && (prod_var->is_stop_grad() || multiply->is_stop_grad()))
            Py_RETURN_NONE;
        PyTensorFrontendScope scope(product);
        return to_py_object<VarHolder*>(new VarHolder(other));
    }
    Py_RETURN_NONE;
}

PyObject* neox_rope(PyObject* x, PyObject* cos, PyObject* sin, PyObject* source_fn) {
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(cos, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(sin, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    auto* cosine = GET_RAW_PTR(VarHolder, cos);
    auto* sine = GET_RAW_PTR(VarHolder, sin);
    if (!runtime_flag_no_grad() && (holder->get_requires_grad() || cosine->get_requires_grad()
                    || sine->get_requires_grad()))
        Py_RETURN_NONE;

    Var* value = holder->var;
    const auto shape = value->shape;
    const auto dtype = value->dtype();
    if (shape.size() != 4 || (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32))
        Py_RETURN_NONE;
    for (int axis = 0; axis < 4; ++axis)
        if (shape[axis] <= 0) Py_RETURN_NONE;
    const auto width = shape[3];
    if (width % 2) Py_RETURN_NONE;
    // There is no matching source to stop at: walk through all identity
    // clones and broadcasts to get the original, smaller rotation factors.
    auto* c = rope_factor_source(cosine->var, nullptr);
    auto* s = rope_factor_source(sine->var, nullptr);
    if (c->dtype() != dtype || s->dtype() != dtype
            || c->shape.size() == 0 || c->shape.size() > 4
            || s->shape.size() == 0 || s->shape.size() > 4)
        Py_RETURN_NONE;
    int64 c_ext[4] = {1, 1, 1, 1};
    int64 s_ext[4] = {1, 1, 1, 1};
    bool collapse_c = false;
    bool collapse_s = false;
    if (!compute_rope_factor_extents(c, shape, c_ext, collapse_c)
            || !compute_rope_factor_extents(s, shape, s_ext, collapse_s))
        Py_RETURN_NONE;
    int64 factors[4] = {1, 1, 1, 1};
    bool collapsed_match = true;
    for (int axis = 0; axis < 4; ++axis) {
        if (c_ext[axis] != s_ext[axis]
                || (c_ext[axis] != 1 && c_ext[axis] != shape[axis])) {
            collapsed_match = false;
            break;
        }
        factors[axis] = c_ext[axis];
    }
    if (!collapsed_match) {
        // Fall back to exact uncollapsed shapes when only one factor has
        // stride-0 dims while the other is materialized at full shape.
        if (c->shape.size() != s->shape.size()) Py_RETURN_NONE;
        collapse_c = false;
        collapse_s = false;
        for (int axis = 0; axis < 4; ++axis) factors[axis] = 1;
        const auto padding = 4 - c->shape.size();
        for (uint axis = 0; axis < c->shape.size(); ++axis) {
            const auto extent = c->shape[axis];
            if (extent != s->shape[axis] || (extent != 1 && extent != shape[padding + axis]))
                Py_RETURN_NONE;
            factors[padding + axis] = extent;
        }
    }
    if (factors[3] != width) Py_RETURN_NONE;

    const NanoVector swap_heads_sequence{0, 2, 1, 3};
    auto matching_axes = [](const NanoVector& axes) {
        return axes.size() == 4 && axes[0] == 0 && axes[1] == 2 && axes[2] == 1 && axes[3] == 3;
    };
    Var* producer_source = nullptr;
    bool transpose_view = false;
    bool permute_storage = false;
    if (!value->is_contiguous()) {
        auto* op = pending_producer(value);
        const auto* axes = transpose_axes(op);
        transpose_view = matching_axes(holder->transpose_view_axes());
        if (axes && matching_axes(*axes) && op->input(0)->shape.size() == 4)
            producer_source = op->input(0);
        const auto heads = shape[1], length = shape[2];
        permute_storage = !value->storage_offset_bytes && value->storage_stride(3) == 1
            && (heads == 1 || value->storage_stride(1) == width)
            && (length == 1 || value->storage_stride(2) == heads * width)
            && (shape[0] == 1 || value->storage_stride(0) == length * heads * width);
        if (!transpose_view && !producer_source && !permute_storage
                && (value->is_finished() || axes || (op && op->is_op(op_ids::reindex()))))
            Py_RETURN_NONE;
    }
    if (!source_fn || source_fn == Py_None) Py_RETURN_TRUE;

    // The view construction may submit a batch, so keep the live sources
    // while constructing the kernel rather than creating Python wrappers.
    VarPtr c_owner;
    if (collapse_c) {
        c_owner = collapse_eager_broadcast_factor(c);
        if (!c_owner || !matches_validated_rope_extents(c_owner.ptr, factors)) Py_RETURN_NONE;
        c = c_owner.ptr;
    } else if (c != cosine->var) {
        c_owner = VarPtr(c);
    }
    VarPtr s_owner;
    if (collapse_s) {
        s_owner = collapse_eager_broadcast_factor(s);
        if (!s_owner || !matches_validated_rope_extents(s_owner.ptr, factors)) Py_RETURN_NONE;
        s = s_owner.ptr;
    } else if (s != sine->var) {
        s_owner = VarPtr(s);
    }
    PyTensorFrontendScope scope(x);
    unique_ptr<VarHolder> dense;
    if (transpose_view)
        dense.reset(holder->transpose_view_source());
    else if (!producer_source && permute_storage)
        dense.reset(holder->storage_permute(swap_heads_sequence));
    VarPtr source(dense ? dense->var : producer_source ? producer_source : value);
    const bool seq_major = dense != nullptr || producer_source != nullptr;
    using SourceKey = std::tuple<int64, bool, bool, bool, bool, bool>;
    const SourceKey key{width, dtype == ns_float32, seq_major,
                        factors[0] > 1, factors[1] > 1, factors[2] > 1};
    // The registered provider formats source from this specialization only.
    // A different callable still supplies its own text on every invocation.
    static PyObject* source_owner = nullptr;
    static std::map<SourceKey, const string*> sources;
    if (!source_owner) {
        Py_INCREF(source_fn);
        source_owner = source_fn;
    }
    const bool cacheable = source_fn == source_owner;
    auto found = cacheable ? sources.find(key) : sources.end();
    const string* code;
    if (found != sources.end()) {
        code = found->second;
    } else {
        // A source callback can run Python, so the inputs must outlive it.
        if (!c_owner.ptr) c_owner = VarPtr(c);
        if (!s_owner.ptr) s_owner = VarPtr(s);
        PyObjHolder text(PyObject_CallFunction(source_fn, "Liiiii", static_cast<long long>(width),
            dtype == ns_float32, seq_major, factors[0] > 1, factors[1] > 1, factors[2] > 1));
        if (!text.obj) return nullptr;
        Py_ssize_t size;
        const char* bytes = PyUnicode_AsUTF8AndSize(text.obj, &size);
        if (!bytes) return nullptr;
        code = &code_source_token("", string(bytes, size));
        if (cacheable) {
            if (sources.size() >= 256) sources.clear();
            sources.emplace(key, code);
        }
    }
    VarPtr result;
#ifdef IS_ROCM
    // CodeOp's generated ABI depends on source, ranks and dtypes, not on
    // extents. The RoPE source reads live dimensions every launch. Include
    // both factor ranks and the narrow dtype (FP16/BF16 share source text).
    if (source->placement.explicit_backend && source->placement.device.backend == BackendId::Rocm
            && cacheable) {
        using EntryKey = std::tuple<const string*, uint32, int, int, int>;
        static std::map<EntryKey, std::shared_ptr<CodeEntrySlot>> entries;
        static auto make_cached_code = op_constructor<VarPtr, NanoVector, NanoString,
            vector<Var*>&&, const string*, const string*, CodeScalars&&, DataMap&&,
            string&&, std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&,
            vector<string>&&, string&&, std::shared_ptr<CodeGradCache>,
            std::shared_ptr<const DataMap>>("code");
        EntryKey abi{code, uint32(dtype), int(source->shape.size()),
                     int(c->shape.size()), int(s->shape.size())};
        auto entry = entries.find(abi);
        if (entry == entries.end()) {
            if (entries.size() >= 256) entries.clear();
            entry = entries.emplace(abi, std::make_shared<CodeEntrySlot>()).first;
        }
        result = make_cached_code(shape, dtype, {source.ptr, c, s}, nullptr, code,
            {}, {}, "", entry->second, {}, "", {}, "", nullptr, nullptr);
    } else
#endif
    result = make_prepared_code(shape, dtype, {source.ptr, c, s}, code, {}, "");
    unique_ptr<VarHolder> out(new VarHolder(move(result)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

namespace {
const string* masked_softmax_code = nullptr;
const string* masked_value_code = nullptr;

Var* unbroadcast(Var* value) {
    while (auto* op = pending_producer(value)) {
        if (!op->is_op(op_ids::broadcast_to()) || op->_inputs.size() != 1) break;
        value = op->input(0);
    }
    return value;
}

bool read_scalar(Var* value, float& scalar) {
    value = unbroadcast(value);
    auto* op = pending_producer(value);
    if (!op || !op->is_op(op_ids::array()) || value->num != 1 || value->dtype() != ns_float32
            || !can_read_original_storage(value))
        return false;
    auto* array = static_cast<ArrayOp*>(op);
    if (!array->host_value_known()) return false;
    scalar = *array->ptr<float>();
    return std::isfinite(scalar);
}

bool accepts_score_operand(Var* operand, Var* scores) {
    const int rank = operand->shape.size();
    if (rank > 4 || !operand->is_contiguous() || !can_read_original_storage(operand)
            || !operand->placement.explicit_backend || operand->placement != scores->placement)
        return false;
    for (int i = 0; i < rank; ++i)
        if (operand->shape[i] != 1 && operand->shape[i] != scores->shape[4 - rank + i])
            return false;
    return true;
}

// A bool comparison against a host zero commonly masks a slice of a
// precomputed attention bias. Read that slice directly, with its strides,
// instead of materializing a dense inverted copy.
Var* inverted_mask_source(Var* mask, Var* scores) {
    if (!can_read_original_storage(mask)) return nullptr;
    auto* comparison = pending_producer(mask);
    if (!comparison || !comparison->is_op(op_ids::binary()) || comparison->ns != ns_equal
            || comparison->_inputs.size() != 2) return nullptr;
    Var* source = comparison->input(0);
    Var* zero = unbroadcast(comparison->input(1));
    if (source->dtype() != ns_bool || source->shape != mask->shape
            || source->shape.size() > 4 || source->placement != scores->placement
            || !can_read_original_storage(source)
            || !(zero->dtype().is_int() || zero->dtype() == ns_bool)
            || zero->num != 1 || !can_read_original_storage(zero)) return nullptr;
    auto* producer = pending_producer(zero);
    if (!producer || !producer->is_op(op_ids::array())) return nullptr;
    auto* literal = static_cast<ArrayOp*>(producer);
    if (!literal->host_value_known()) return nullptr;
    const auto* bytes = literal->ptr<unsigned char>();
    for (size_t i = 0; i < size_t(zero->dsize()); ++i)
        if (bytes[i]) return nullptr;
    return source;
}

VarPtr try_masked_row_softmax(Var* scores) {
    if (!masked_softmax_code || scores->dtype() != ns_float32
            || !scores->placement.explicit_backend || scores->placement.device.backend != BackendId::Cuda
            || scores->shape.size() != 4 || scores->shape[2] > 4 || scores->shape[3] > 2048
            || scores->num <= 0 || scores->num > std::numeric_limits<int>::max()
            || !can_read_original_storage(scores))
        return {};
    auto* addition = pending_producer(scores);
    if (!addition || !addition->is_op(op_ids::binary()) || addition->ns != ns_add
            || addition->_inputs.size() != 2)
        return {};
    Var* masked = addition->input(0);
    Var* bias = unbroadcast(addition->input(1));
    auto* selection = pending_producer(masked);
    static const OpId ternary = get_op_id("ternary");
    if (!selection || !selection->is_op(ternary) || selection->_inputs.size() != 3
            || !can_read_original_storage(masked) || bias->dtype() != ns_float32
            || !accepts_score_operand(bias, scores))
        return {};
    Var* mask = unbroadcast(selection->input(0));
    Var* scaled = selection->input(2);
    float fill;
    if (mask->dtype() != ns_bool || !accepts_score_operand(mask, scores)
            || !read_scalar(selection->input(1), fill) || !can_read_original_storage(scaled))
        return {};
    auto* multiplication = pending_producer(scaled);
    if (!multiplication || !multiplication->is_op(op_ids::binary())
            || multiplication->ns != ns_multiply || multiplication->_inputs.size() != 2)
        return {};
    Var* unscaled = multiplication->input(0);
    float scale;
    if (unscaled->dtype() != ns_float32 || unscaled->shape != scores->shape
            || !accepts_score_operand(unscaled, scores) || !read_scalar(multiplication->input(1), scale))
        return {};
    Var* inverted = inverted_mask_source(mask, scores);
    return make_strided_code(scores->shape, ns_float32, {unscaled, inverted ? inverted : mask, bias},
        masked_softmax_code, DataMap{{"scale", scale}, {"fill", fill}, {"invert_mask", bool(inverted)}},
        "cuda", true);
}
} // namespace

void bind_masked_row_softmax(const string& header, const string& source, const string& project) {
    masked_softmax_code = &code_source_token(header, source);
    masked_value_code = &code_source_token(header, project);
}

VarPtr try_masked_attention_value(Var* probabilities, Var* value) {
    if (!masked_value_code || probabilities->shape.size() != 4 || value->shape.size() != 4
            || probabilities->shape[2] > 4 || probabilities->shape[3] > 512
            || value->shape[3] < 32 || value->shape[3] > 256 || value->storage_stride(3) != 1
            || float32_matmul_tier() != F32_HIGHEST || !can_read_original_storage(probabilities))
        return {};
    auto* op = pending_producer(probabilities);
    static const auto code = get_op_id("code");
    if (!op || !op->is_op(code)) return {};
    auto* softmax = static_cast<CodeOp*>(op);
    if (softmax->prepared_cuda_source != masked_softmax_code || softmax->_inputs.size() != 3)
        return {};
    auto shape = probabilities->shape;
    return make_strided_code({shape[0], shape[1], shape[2], value->shape[3]}, ns_float32,
        {softmax->input(0), softmax->input(1), softmax->input(2), value}, masked_value_code,
        DataMap(softmax->data), "cuda", true);
}

namespace {
const string* inference_code_source(PyObject* source, PyObject* header) {
    USER_CHECK(PyUnicode_CheckExact(source) && PyUnicode_CheckExact(header))
        << "inference code sources and headers must be strings";
    struct Entry {
        PyObject* source = nullptr;
        PyObject* header = nullptr;
        const string* token = nullptr;
    };
    // The Python source owners are immutable strings. The actual token
    // remains valid while a queued operator owns it after this entry is reused.
    static Entry recent[16]{};
    static unsigned next = 0;
    const string* token = nullptr;
    for (const auto& entry : recent)
        if (entry.source == source && entry.header == header) {
            token = entry.token;
            break;
        }
    if (!token) {
        Py_ssize_t source_size, header_size;
        const char* source_text = PyUnicode_AsUTF8AndSize(source, &source_size);
        if (!source_text) throw std::invalid_argument("invalid CUDA source text");
        USER_CHECK(source_size) << "inference code requires a CUDA source";
        const char* header_text = PyUnicode_AsUTF8AndSize(header, &header_size);
        if (!header_text) throw std::invalid_argument("invalid CUDA header text");
        token = &code_source_token(string(header_text, header_size), string(source_text, source_size));
        auto& entry = recent[next];
        Py_XDECREF(entry.source);
        Py_XDECREF(entry.header);
        Py_INCREF(source);
        Py_INCREF(header);
        entry = {source, header, token};
        next = (next + 1) % 16;
    }
    return token;
}
} // namespace

VarHolder* cuda_inference_unary_code(VarHolder* input, PyObject* source, PyObject* header,
                                    bool plain_row_softmax, PyObject* scaled_source) {
    USER_CHECK(runtime_flag_no_grad()) << "unary inference code requires no_grad";
    auto* value = input->grad_input();
    if (plain_row_softmax && !graph_capture_active()) {
        if (auto fused = try_masked_row_softmax(value))
            return new VarHolder(move(fused));
        // The scalar multiply rounds at the same FP32 boundary in the
        // softmax kernel. Preserve the original multiply for any other
        // readers, and exclude storage that could have been overwritten.
        auto* multiply = pending_producer(value);
        if (scaled_source && scaled_source != Py_None && value->dtype() == ns_float32
                && !amp_reg && runtime_flag_cuda_kernel_math() == "strict"
                && value->is_contiguous() && can_read_original_storage(value)
                && multiply && multiply->is_op(op_ids::binary())
                && multiply->ns == ns_multiply && multiply->_inputs.size() == 2) {
            Var* scores = multiply->input(0);
            float scale;
            if (scores->dtype() == ns_float32 && scores->shape == value->shape
                    && scores->is_contiguous() && scores->placement == value->placement
                    && !((scores->storage_offset_bytes
                          | reinterpret_cast<uintptr_t>(scores->mem_ptr)) & 15)
                    && read_scalar(multiply->input(1), scale)) {
                const auto* token = inference_code_source(scaled_source, header);
                return new VarHolder(make_prepared_code(value->shape, ns_float32,
                    {scores}, token, {{"scale", scale}}, ""));
            }
        }
    }
    const auto* token = inference_code_source(source, header);
    return new VarHolder(make_prepared_code(value->shape, value->dtype(), {value}, token, {}, ""));
}

PyObject* cuda_inference_gelu(PyObject* input, bool tanh) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (runtime_flag_no_grad() && !amp_reg && !keep_graph && accelerator_backend_id() == BackendId::Cuda
            && PyObject_TypeCheck(input, &PyjtVarHolder.ht_type)
            && runtime_flag_cuda_kernel_math() == "strict") {
        auto* value = GET_RAW_PTR(VarHolder, input)->grad_input();
        const NanoString dt = value->dtype();
        if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                && value->num > 0 && value->is_contiguous()
                && value->storage_offset_bytes == 0
                && value->placement.explicit_backend
                && value->placement.device.backend == BackendId::Cuda) {
            const auto op = tanh ? FastUnaryOp::GeluTanh : FastUnaryOp::Gelu;
            NativeCudaCode kernel{run_eager_gelu, static_cast<int>(op)};
            PyTensorFrontendScope scope(input);
            auto output = try_eager_cuda_code(value->shape, dt, &value, 1, kernel,
                                              "cuda_eager_gelu");
            if (!output)
                output = make_native_cuda_code(value->shape, dt, {value}, kernel);
            return to_py_object<VarHolder*>(new VarHolder(move(output)));
        }
    }
#else
    (void)input; (void)tanh;
#endif
    Py_RETURN_NONE;
}

PyObject* cuda_inference_layer_norm(PyObject* like, Var* input, Var* weight, Var* bias,
                                    int64 width, double eps) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!runtime_flag_no_grad() || keep_graph || width < 128 || width > 4096 || width % 4
            || input->num <= 0 || input->num / width >= 1024
            || ((input->storage_offset_bytes | reinterpret_cast<uintptr_t>(input->mem_ptr)) & 15)
            || !input->placement.explicit_backend
            || input->placement.device.backend != BackendId::Cuda
            || accelerator_backend_id() != BackendId::Cuda
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;
    Var* inputs[] = {input, weight, bias};
    const size_t count = bias ? 3 : 2;
    for (size_t i = 0; i != count; ++i)
        if (inputs[i]->dtype() != ns_float32 || !inputs[i]->is_contiguous()
                || inputs[i]->placement != input->placement)
            return nullptr;
    NativeCudaCode kernel{run_eager_layer_norm, width, (int64)count - 2, eps};
    PyTensorFrontendScope scope(like);
    auto output = try_eager_cuda_code(input->shape, ns_float32, inputs, count, kernel,
                                      "cuda_eager_layer_norm");
    if (!output)
        output = make_native_cuda_code(input->shape, ns_float32, {inputs, inputs + count}, kernel);
    return to_py_object<VarHolder*>(new VarHolder(move(output)));
#else
    (void)like; (void)input; (void)weight; (void)bias; (void)width; (void)eps;
    return nullptr;
#endif
}

VarPtr cuda_inference_row_linear(Var* input, Var* weight) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!runtime_flag_no_grad() || amp_reg || keep_graph || !weight->is_finished() || !weight->mem_ptr)
        return {};
    Var* in_ready = input;
#if !defined(_WIN32)
    if (!in_ready->is_finished()) in_ready = unwrap_ready_cuda_view(input);
#endif
    if (!in_ready || !in_ready->is_finished() || !in_ready->mem_ptr) return {};
    const auto dtype = input->dtype();
    const int64 width = weight->shape[1], columns = weight->shape[0];
    if (dtype == ns_float32) {
        if (float32_matmul_tier() != F32_HIGHEST) return {};
        if (input->num == width
                && cuda_fast_row_product_f32_supports(static_cast<const float*>(in_ready->mem_ptr),
                    static_cast<const float*>(weight->mem_ptr), width, columns)) {
            const auto rank = input->shape.size();
            NanoVector shape;
            for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
            shape.push_back_check_overflow(columns);
            Var* inputs[] = {in_ready, weight};
            return try_eager_cuda_code(shape, ns_float32, inputs, 2,
                {run_eager_row_product, width, columns}, "cuda_eager_linear");
        }
#if !defined(_WIN32)
        if (weight->dtype() == ns_float32 && width >= 32 && columns >= 1
                && input->num > width && input->num % width == 0
                && in_ready->is_contiguous() && weight->is_contiguous()) {
            const int64 rows = input->num / width;
            if (rows >= 2 && rows <= 1024 && fast_cublas_eager_can_launch(in_ready->device_id)) {
                const auto rank = input->shape.size();
                NanoVector shape;
                for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
                shape.push_back_check_overflow(columns);
                Var* inputs[] = {in_ready, weight};
                return try_eager_cuda_code(shape, ns_float32, inputs, 2,
                    {run_eager_sgemm_nt, rows, columns}, "cuda_eager_sgemm");
            }
        }
#endif
        return {};
    }
    if ((dtype == ns_bfloat16 || dtype == ns_float16) && weight->dtype() == dtype
            && width >= 64 && (width & 7) == 0 && columns >= 64
            && input->num > 0 && input->num % width == 0) {
        const int64 rows = input->num / width;
        if (rows >= 1 && rows <= 4
                && ((reinterpret_cast<uintptr_t>(in_ready->mem_ptr) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(weight->mem_ptr) & 15u) == 0)) {
            const auto rank = input->shape.size();
            NanoVector shape;
            for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
            shape.push_back_check_overflow(columns);
            Var* inputs[] = {in_ready, weight};
            return try_eager_cuda_code(shape, dtype, inputs, 2,
                {run_eager_gemv_16f, rows, columns}, "cuda_eager_gemv_16f");
        }
    }
    return {};
#else
    (void)input; (void)weight;
    return {};
#endif
}

VarPtr cuda_inference_row_linear_bias(Var* input, Var* weight, Var* bias) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!runtime_flag_no_grad() || amp_reg || keep_graph
            || !input->is_finished() || !weight->is_finished() || !bias->is_finished()
            || !input->mem_ptr || !weight->mem_ptr || !bias->mem_ptr)
        return {};
    const auto dtype = input->dtype();
    if ((dtype != ns_bfloat16 && dtype != ns_float16)
            || weight->dtype() != dtype || bias->dtype() != dtype)
        return {};
    const int64 width = weight->shape[1], columns = weight->shape[0];
    if (width < 64 || (width & 7) != 0 || columns < 64
            || input->num <= 0 || input->num % width != 0)
        return {};
    const int64 rows = input->num / width;
    if (rows < 1 || rows > 4
            || ((reinterpret_cast<uintptr_t>(input->mem_ptr) & 15u) != 0)
            || ((reinterpret_cast<uintptr_t>(weight->mem_ptr) & 15u) != 0))
        return {};
    const auto rank = input->shape.size();
    NanoVector shape;
    for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
    shape.push_back_check_overflow(columns);
    Var* inputs[] = {input, weight, bias};
    return try_eager_cuda_code(shape, dtype, inputs, 3,
        {run_eager_gemv_16f_bias, rows, columns}, "cuda_eager_gemv_16f_bias");
#else
    (void)input; (void)weight; (void)bias;
    return {};
#endif
}

VarHolder* cuda_inference_code(NanoVector shape, NanoString dtype,
                              vector<VarHolder*>&& inputs, PyObject* source, PyObject* header) {
    USER_CHECK(runtime_flag_no_grad()) << "inference code requires no_grad";
    vector<Var*> values;
    values.reserve(inputs.size());
    for (auto* input : inputs) values.push_back(input->grad_input());
    const auto* token = inference_code_source(source, header);
    return new VarHolder(make_prepared_code(shape, dtype, move(values), token, {}, ""));
}

PyObject* cuda_dense_attention_code(PyObject* query, PyObject* key, PyObject* value,
                                    PyObject* scale, bool grouped, PyObject* prepare) {
    if (!runtime_flag_no_grad() || amp_reg || keep_graph || graph_capture_active()
            || (scale != Py_None && !PyFloat_CheckExact(scale) && !PyLong_CheckExact(scale)))
        Py_RETURN_NONE;
    PyObject* operands[] = {query, key, value};
    Var* inputs[3];
    for (int i = 0; i < 3; ++i) {
        if (!PyObject_TypeCheck(operands[i], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
        auto* holder = GET_RAW_PTR(VarHolder, operands[i]);
        Var* input = inputs[i] = holder->var;
        if (!input->placement.explicit_backend || input->placement.device.backend != BackendId::Cuda
                || input->shape.size() != 4 || input->num <= 0 || !input->is_contiguous())
            Py_RETURN_NONE;
        if (holder->transpose_view_axes().size() || transpose_axes(pending_producer(input)))
            Py_RETURN_NONE;
        if (i && (input->placement != inputs[0]->placement || input->dtype() != inputs[0]->dtype()))
            Py_RETURN_NONE;
    }
    const auto q = inputs[0]->shape;
    const auto k = inputs[1]->shape;
    const auto dtype = inputs[0]->dtype();
    if (q == k || k != inputs[2]->shape || q[0] != k[0] || q[3] != k[3]
            || (q[1] != k[1] && (!grouped || q[1] % k[1]))
            || (q[2] <= 32 && k[2] >= 256) || std::min(q[2], k[2]) >= 256)
        Py_RETURN_NONE;
    if (dtype != ns_float16 && (dtype != ns_bfloat16 || q[3] < 32)) Py_RETURN_NONE;
    const double factor = scale == Py_None ? std::pow(double(q[3]), -0.5) : PyFloat_AsDouble(scale);
    if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
    if (!std::isfinite(factor)) Py_RETURN_NONE;
    using Key = std::tuple<int, int, int64, int64, int64, int64, int64, int64, double>;
    static PyObject* owner = nullptr;
    static std::map<Key, const string*> sources;
    if (prepare != owner) {
        Py_INCREF(prepare);
        Py_XDECREF(owner);
        owner = prepare;
        sources.clear();
    }
    const int device = inputs[0]->placement.device.index;
    const int dtype_code = dtype == ns_bfloat16;
    const Key signature{device, dtype_code, q[0], q[1], k[1], q[2], k[2], q[3], factor};
    const auto found = sources.find(signature);
    const string* token;
    if (found != sources.end()) {
        token = found->second;
    } else {
        // The preparation callback may release the GIL.
        VarPtr held[] = {VarPtr(inputs[0]), VarPtr(inputs[1]), VarPtr(inputs[2])};
        PyObjHolder compiled(PyObject_CallFunction(prepare, "iiLLLLLLd", device, dtype_code,
            (long long)q[0], (long long)q[1], (long long)k[1], (long long)q[2],
            (long long)k[2], (long long)q[3], factor));
        if (compiled.obj == Py_None) Py_RETURN_NONE;
        if (GET_RAW_PTR(VarHolder, query)->var != inputs[0]
                || GET_RAW_PTR(VarHolder, key)->var != inputs[1]
                || GET_RAW_PTR(VarHolder, value)->var != inputs[2])
            Py_RETURN_NONE;
        USER_CHECK(PyTuple_CheckExact(compiled.obj) && PyTuple_GET_SIZE(compiled.obj) == 2)
            << "attention preparation requires a source and a header";
        token = inference_code_source(
            PyTuple_GET_ITEM(compiled.obj, 0), PyTuple_GET_ITEM(compiled.obj, 1));
        if (owner == prepare) {
            if (sources.size() >= 512) sources.clear();
            sources.emplace(signature, token);
        }
    }
    PyTensorFrontendScope scope(query);
    return to_py_object<VarHolder*>(new VarHolder(
        make_prepared_code(q, dtype, {inputs[0], inputs[1], inputs[2]}, token, {}, "")));
}

namespace {
auto make_clamp_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_clamp_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_clamp_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto make_clamp_clone = op_constructor<VarPtr, Var*>("clone");

bool clamp_float_dtype(NanoString dtype) {
    return dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32
        || dtype == ns_float64;
}

bool clamp_int_dtype(NanoString dtype) {
    return dtype == ns_int8 || dtype == ns_int16 || dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint8 || dtype == ns_uint16 || dtype == ns_uint32 || dtype == ns_uint64;
}

// A Python number as the generated bindings receive one for a Var argument
// (`from_py_object<VarHolder*>(obj, holder)`): the scalar array, marked as a
// Python number.
VarPtr clamp_number(PyObject* value) {
    unique_ptr<VarHolder> holder(jit_op_maker::array__(value));
    mark_python_number(holder.get());
    return VarPtr(holder->var);
}

// `VarHolder::stop_grad`, on a Var no holder owns yet.
void clamp_stop_grad(Var* var) {
    if (var->autograd_alias) var->autograd_alias->own_requires_grad = false;
    var->set_stop_grad();
    var->set_flag(VarFlags::_requires_grad_disabled, 0);
    var->set_flag(VarFlags::_first_order_only, 0);
}

// `jt.unary(bound, dtype).stop_grad()`.
VarPtr clamp_bound(PyObject* bound, NanoString dtype) {
    VarPtr number = clamp_number(bound);
    VarPtr result = make_clamp_unary(number.ptr, dtype);
    clamp_stop_grad(result.ptr);
    return result;
}

// `prepare_bound` in `_clamp_cpu`, for a Python int or float bound.
VarPtr clamp_prepare(VarPtr& value, PyObject* bound) {
    if (clamp_float_dtype(value->dtype()))
        return clamp_bound(bound, value->dtype());
    if (PyFloat_CheckExact(bound)) {
        value = make_clamp_unary(value.ptr, ns_float32);
        return clamp_bound(bound, ns_float32);
    }
    return clamp_bound(bound, value->dtype());
}

// `select_bound` in `_clamp_cpu`.
VarPtr clamp_select(Var* value, Var* bound, bool lower, bool tensor_frontend = false) {
    VarPtr keep = make_clamp_binary(value, bound, lower ? ns_greater_equal : ns_less_equal);
    VarPtr result = make_clamp_ternary(keep.ptr, value, bound);
    if (clamp_float_dtype(value->dtype())) {
        VarPtr nan_value = make_clamp_clone(value);
        clamp_stop_grad(nan_value.ptr);
        VarPtr is_nan = tensor_frontend ? make_clamp_unary(value, ns_isnan)
                                        : make_clamp_binary(value, value, ns_not_equal);
        result = make_clamp_ternary(is_nan.ptr, nan_value.ptr, result.ptr);
    }
    return result;
}

bool clamp_scalar(PyObject* value) {
    if (value == Py_None || PyFloat_CheckExact(value)) return true;
    if (!PyLong_CheckExact(value)) return false;
    // The bindings read an int into an int32 (`ArrayOp(PyObject*)`); one that
    // does not fit is the Python path's to convert and report.
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
    return v >= std::numeric_limits<int32>::min() && v <= std::numeric_limits<int32>::max();
}
} // namespace

namespace {
auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");

// An index Var `_fast_getitem` hands to the native getitem as it is: one
// that is not a mask.
bool plain_index_var(PyObject* item) {
    if (!PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) return false;
    NanoString dtype = GET_RAW_PTR(VarHolder, item)->var->dtype();
    return dtype != ns_bool && dtype != ns_uint8;
}

// `x[index]` for the index forms `_fast_getitem` (ops/indexing.py) passes to
// the native getitem because they hold index Vars: a lone bool mask, as its
// `where()` coordinates; a lone index Var; a tuple of ints, slices, None,
// Ellipsis and index Vars, at least one of them a Var. Each is a gather, so
// no view is recorded. The ops are the ones that path builds -- `where`, its
// coordinates submitted as their conversion to Python submits them, then
// `getitem` -- without the four Python frames, the dtype-name lookups and the
// coordinate tuple in between: a mask-driven loop indexes by a mask
// thousands of times per second.
//
// NotImplemented, and the Python path decides, for anything else: a uint8
// mask, a mask inside a tuple, a 0-d mask, a lone index of a Var subclass
// (whose `_jittor_constant_index_value` the Python path reads), or with a
// getitem -- or, for a mask, a where -- kernel registered.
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
#if defined(IS_CUDA) && !defined(IS_COREX)
            {
                PyObject* fancy = try_fast_fancy_getitem_cuda(self, index);
                if (fancy) return fancy;
                if (PyErr_Occurred()) return nullptr;
            }
#endif
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            VarSlices slices(1);
            slices.slices[0].set_var(cond);
            return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, move(slices))));
        }
        if (cond->shape.size() == 0 || kernel_op_registered("tensor.where"))
            return not_implemented();
        // `cond.where()`, as `jittor_core.ops.where(cond)` builds and returns
        // it: the binding reads its Var argument through `grad_input`.
        cond = GET_RAW_PTR(VarHolder, index)->grad_input();
        vector<unique_ptr<VarHolder>> coords;
        {
            PyTensorFrontendScope scope(nullptr, &index, 1, false);
            for (auto& out : make_where(cond, ns_int64))
                coords.emplace_back(new VarHolder(move(out)));
        }
        for (auto& coord : coords) schedule_pending_from_python(coord.get());
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        VarSlices slices(coords.size());
        for (size_t i = 0; i < coords.size(); i++) slices.slices[i].set_var(coords[i]->var);
        return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, move(slices))));
    }
    if (!PyTuple_CheckExact(index)) return not_implemented();
    Py_ssize_t n = PyTuple_GET_SIZE(index);
    bool has_var = false;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* item = PyTuple_GET_ITEM(index, i);
        if (PySlice_Check(item)) {
            // `_plain_slice`: exact ints or None, nothing the full path
            // would convert first.
            auto* sl = (PySliceObject*)item;
            for (PyObject* part : {sl->start, sl->stop, sl->step})
                if (part != Py_None && !PyLong_CheckExact(part)) return not_implemented();
        } else if (plain_index_var(item)) {
            has_var = true;
        } else if (!(PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis)) {
            return not_implemented();
        }
    }
    if (!has_var) return not_implemented();
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (n == 2 || n == 3) {
        PyObject* fancy = try_fast_fancy_getitem_cuda(self, index);
        if (fancy) return fancy;
        if (PyErr_Occurred()) return nullptr;
    }
#endif
    vector<unique_ptr<VarHolder>> holders;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    VarSlices slices = from_py_object<VarSlices>(index, holders);
    return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, move(slices))));
}
} // namespace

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

namespace {
auto make_setitem_op = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_ternary_op = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto make_broadcast_to_op = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");

// An index `var_index_getitem` or the basic path would take as it is:
// ints, plain slices, None, Ellipsis and index Vars, alone or in a tuple.
bool settable_item(PyObject* item) {
    if (PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis) return true;
    if (PySlice_Check(item)) {
        auto* sl = (PySliceObject*)item;
        for (PyObject* part : {sl->start, sl->stop, sl->step})
            if (part != Py_None && !PyLong_CheckExact(part)) return false;
        return true;
    }
    return plain_index_var(item);
}

bool exact_number(PyObject* value) {
    return PyLong_CheckExact(value) || PyFloat_CheckExact(value) || PyBool_Check(value);
}

// `x.assign(result)`, and `x` back to Python as the assignment returns it.
PyObject* assign_result(PyObject* self, VarPtr&& result) {
    unique_ptr<VarHolder> holder(new VarHolder(move(result)));
    // What returning the result to Python would have done with it.
    schedule_pending_from_python(holder.get());
    GET_RAW_PTR(VarHolder, self)->assign(holder.get());
    Py_INCREF(self);
    return self;
}
} // namespace

PyObject* jt_setitem(PyObject* self, PyObject* index, PyObject* value) {
    if (Py_TYPE(self) != &PyjtVarHolder.ht_type) return not_implemented();
    // Exact Vars only, for the value and a lone index: the bindings this
    // stands in for take their frontend type from a frontend tensor among
    // their direct arguments.
    bool value_var = Py_TYPE(value) == &PyjtVarHolder.ht_type;
    if (!value_var && !exact_number(value)) return not_implemented();
    if (kernel_op_registered("tensor.setitem")) return not_implemented();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    if (value_var) {
        auto* vh = GET_RAW_PTR(VarHolder, value);
        if (PREDICT_BRANCH_NOT_TAKEN(vh->has_conj_in_view()))
            vh->refresh_conj_if_stale();
    }
    if (holder->var->dtype() == ns_complex64) return not_implemented();
    // `_acl_assignment_value` converts the value for an ACL target.
    {
        auto backend = query_dispatch_context({holder->var}).backend;
        if (backend == "acl" || backend == "acl_legacy") return not_implemented();
    }
    bool mask = false;
    if (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type)) {
        NanoString dtype = GET_RAW_PTR(VarHolder, index)->var->dtype();
        if (dtype == ns_uint8 || Py_TYPE(index) != &PyjtVarHolder.ht_type) return not_implemented();
        mask = dtype == ns_bool;
        if (mask && (GET_RAW_PTR(VarHolder, index)->var->shape.size() == 0
                     || kernel_op_registered("tensor.where")))
            return not_implemented();
    } else if (PyTuple_CheckExact(index)) {
        Py_ssize_t n = PyTuple_GET_SIZE(index);
        for (Py_ssize_t i = 0; i < n; i++)
            if (!settable_item(PyTuple_GET_ITEM(index, i))) return not_implemented();
    } else if (!settable_item(index)) {
        return not_implemented();
    }

    PyTensorFrontendScope scope(self, nullptr, 0, false);
    if (mask) {
        Var* x = holder->var;
        Var* cond = GET_RAW_PTR(VarHolder, index)->var;
        if (cond->shape == x->shape) {
            // `x.assign(mask.ternary(jt.array(value).broadcast(x.shape), x))`,
            // and for a one-element Var value `jt.broadcast(value, x.shape)`.
            VarPtr filled;
            if (!value_var) {
                unique_ptr<VarHolder> number(jit_op_maker::array__(value));
                // Torch casts the assigned scalar to the destination dtype;
                // `ternary` would instead promote the whole tensor (int32 x
                // with 0.25 became float32). The Python path performs that
                // cast, so decline here and let it own the assignment.
                if (number->var->dtype() != x->dtype()) return not_implemented();
                filled = make_broadcast_to_op(number->var, x->shape, NanoVector());
            } else {
                auto* v = GET_RAW_PTR(VarHolder, value);
                if (v->var->shape.size() == 1 && v->var->shape[0] == 1)
                    filled = make_broadcast_to_op(v->grad_input(), x->shape, NanoVector());
            }
            if (filled) {
                Var* c = GET_RAW_PTR(VarHolder, index)->grad_input();
                return assign_result(self, make_ternary_op(c, filled.ptr, holder->grad_input()));
            }
        }
    }
    // `x.setitem(slices, value)` -- `var_setitem`, with a mask as its
    // `where()` coordinates -- through the generated binding.
    vector<unique_ptr<VarHolder>> holders;
    VarSlices slices;
    if (mask) {
        Var* cond = GET_RAW_PTR(VarHolder, index)->grad_input();
        {
            PyTensorFrontendScope where_scope(nullptr, &index, 1, false);
            for (auto& out : make_where(cond, ns_int64))
                holders.emplace_back(new VarHolder(move(out)));
        }
        for (auto& coord : holders) schedule_pending_from_python(coord.get());
        slices = VarSlices(holders.size());
        for (size_t i = 0; i < holders.size(); i++) slices.slices[i].set_var(holders[i]->var);
    } else {
        slices = from_py_object<VarSlices>(index, holders);
    }
    unique_ptr<VarHolder> number;
    VarHolder* y = from_py_object<VarHolder*>(value, number);
    return assign_result(self,
        make_setitem_op(holder->grad_input(), move(slices), y->grad_input(), ns_void));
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

PyObject* fast_clamp(PyObject* self, PyObject* min_v, PyObject* max_v) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    PyTypeObject* self_type = Py_TYPE(self);
    if (self_type != &PyjtVarHolder.ht_type
            && (!self_type->tp_dict
                || PyDict_GetItemString(self_type->tp_dict, "_frontend_backend") == nullptr))
        return not_implemented();
    if (!clamp_scalar(min_v) || !clamp_scalar(max_v)) return not_implemented();
    if (min_v == Py_None && max_v == Py_None) return not_implemented();
    // Read as the bindings `_clamp_cpu` calls would read it.
    Var* x = GET_RAW_PTR(VarHolder, self)->grad_input();
    if (x->num <= 0) return not_implemented();
    NanoString dtype = x->dtype();
    bool is_float = clamp_float_dtype(dtype);
    if (!is_float && !clamp_int_dtype(dtype)) return not_implemented();
#ifdef IS_ACL
    if ((dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16)
            && !amp_reg && accelerator_backend_id() == BackendId::Acl
            && (runtime_flag_no_grad() || x->is_stop_grad()) && !graph_capture_active()
            && !keep_graph && x->mem_ptr && x->is_finished()
            && x->allocator && x->allocator->is_cuda()
            && x->is_contiguous() && x->device_id >= 0) {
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
        if (ok && !std::isnan(lo) && !std::isnan(hi) && (!(cflags == 3) || lo <= hi)) {
            PyObject* eager = cuda_eager_unary(self, (int)FastUnaryOp::Clamp, lo, hi, cflags);
            if (!eager) return nullptr;
            if (eager != Py_None) return eager;
            Py_DECREF(eager);
        }
    }
#endif
    if (kernel_op_registered("clamp.scalar")) return not_implemented();

#if defined(IS_CUDA) && !defined(IS_COREX)
    // Precompiled zero-JIT CUDA clamp for float32/float16/bfloat16 (both no_grad & grad)
    if ((dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16)
            && !amp_reg && accelerator_backend_id() == BackendId::Cuda
            && construction_target_backend(x) == BackendId::Cuda) {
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
        if (ok && !std::isnan(lo) && !std::isnan(hi)) {
            if ((runtime_flag_no_grad() || x->is_stop_grad()) && !graph_capture_active()
                    && !keep_graph && x->mem_ptr && x->is_finished()
                    && x->allocator && x->allocator->is_cuda()
                    && x->is_contiguous() && x->device_id >= 0) {
                PyObject* eager = cuda_eager_unary(self, (int)FastUnaryOp::Clamp, lo, hi, cflags);
                if (!eager) return nullptr;
                if (eager != Py_None) return eager;
                Py_DECREF(eager);
            }
            if (has_op("fast_unary_ext")
                    && (!min_v || min_v == Py_None || std::isfinite(lo))
                    && (!max_v || max_v == Py_None || std::isfinite(hi))) {
                static auto make_fast_unary_ext = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
                PyTensorFrontendScope scope(self, nullptr, 0, false);
                VarPtr res = make_fast_unary_ext(x, static_cast<int>(FastUnaryOp::Clamp), lo, hi, cflags);
                return to_py_object<VarHolder*>(new VarHolder(std::move(res)));
            }
        }
    }
#endif
    // Preserve the original subclass dispatch unless the finite CUDA scalar
    // lowering below or plain frontend tensor CPU lowering can implement the call.
    auto finite_bound = [](PyObject* bound) {
        return bound == Py_None || PyLong_CheckExact(bound)
            || std::isfinite(PyFloat_AS_DOUBLE(bound));
    };
    const bool finite_cuda = is_float && runtime_flag_no_grad() && !amp_reg
        && construction_target_backend(x) == BackendId::Cuda
        && binary_dtype_infer(ns_maximum, dtype, dtype) == dtype
        && finite_bound(min_v) && finite_bound(max_v);
    bool rocm_tensor_frontend = false;
    const bool plain_frontend = (
#if PY_VERSION_HEX >= 0x03090000
        (eager_tensor_type && self_type == reinterpret_cast<PyTypeObject*>(eager_tensor_type)) ||
#endif
        (eager_param_type && self_type == reinterpret_cast<PyTypeObject*>(eager_param_type)));
    if (!finite_cuda && self_type != &PyjtVarHolder.ht_type) {
        if (accelerator_backend_id() == BackendId::Rocm) {
            int admitted = rocm_clamp_tensor_admitted(self, x);
            if (admitted < 0) return nullptr;
            if (!admitted) return not_implemented();
            rocm_tensor_frontend = true;
        } else if (!plain_frontend) {
            return not_implemented();
        }
    }

    PyTensorFrontendScope scope(self, nullptr, 0, false);
    if (!is_float && PyLong_CheckExact(min_v) && PyLong_CheckExact(max_v)) {
        int ordered = PyObject_RichCompareBool(min_v, max_v, Py_LE);
        if (ordered < 0) { PyErr_Clear(); return not_implemented(); }
        if (ordered) {
            // The integer fast path: maximum then minimum at x's dtype.
            VarPtr low = clamp_bound(min_v, dtype);
            VarPtr high = clamp_bound(max_v, dtype);
            VarPtr result = make_clamp_binary(x, low.ptr, ns_maximum);
            result = make_clamp_binary(result.ptr, high.ptr, ns_minimum);
            return to_py_object<VarHolder*>(new VarHolder(move(result)));
        }
    }
    VarPtr value(x);
    VarPtr low, high;
    // Keep a finite scalar clamp in the elementwise CUDA group. The value
    // is the second argument so equality, including signed zero, keeps it.
    // A finite bound also lets minimum/maximum propagate a NaN from x.
    if (finite_cuda) {
        if (min_v != Py_None) {
            low = clamp_bound(min_v, dtype);
            value = make_clamp_binary(low.ptr, value.ptr, ns_maximum);
        }
        if (max_v != Py_None) {
            high = clamp_bound(max_v, dtype);
            value = make_clamp_binary(high.ptr, value.ptr, ns_minimum);
        }
        return to_py_object<VarHolder*>(new VarHolder(move(value)));
    }
    if (min_v != Py_None) low = clamp_prepare(value, min_v);
    if (max_v != Py_None) high = clamp_prepare(value, max_v);
    if (low) value = clamp_select(value.ptr, low.ptr, true, rocm_tensor_frontend);
    if (high) value = clamp_select(value.ptr, high.ptr, false, rocm_tensor_frontend);
    return to_py_object<VarHolder*>(new VarHolder(move(value)));
}

namespace {
// The (dims_mask, keepdims_mask) constructor: unlike `reduce(x, op, dims,
// keepdims)` it keeps a bool input's dtype for the logical reductions.
auto make_reduce_mask = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");
} // namespace

PyObject* logical_reduce(PyObject* self, PyObject* dims_obj, bool keepdims, bool is_and) {
    // Frontend tensors share the native payload. Infer their result type in
    // the same scope as the general reduction binding below.
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    // Read as the generated `any_` binding would read it.
    Var* x = GET_RAW_PTR(VarHolder, self)->grad_input();
    if (x->dtype() != ns_bool) return not_implemented();
    // The placement and precision the generated binding would build under.
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    // ROCm has no narrow atomics (cuda_atomic.h), and the other backends
    // have not been asked to reduce into a bool.
    BackendId backend = construction_target_backend(x);
    if (backend != BackendId::Cpu && backend != BackendId::Cuda) return not_implemented();
    // `any_` takes one int or a sequence of them; anything else is left to its
    // overload resolution, and an out-of-range dim to its error.
    NanoVector dims;
    if (PyLong_CheckExact(dims_obj)) {
        int overflow = 0;
        long long dim = PyLong_AsLongLongAndOverflow(dims_obj, &overflow);
        if (overflow || (dim == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            return not_implemented();
        }
        dims.push_back(dim);
    } else if (Py_TYPE(dims_obj) == &PyjtNanoVector) {
        dims = from_py_object<NanoVector>(dims_obj);
    } else if (PyTuple_CheckExact(dims_obj) || PyList_CheckExact(dims_obj)) {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(dims_obj);
        PyObject** items = PySequence_Fast_ITEMS(dims_obj);
        for (Py_ssize_t i = 0; i < n; i++)
            if (!PyLong_CheckExact(items[i])) return not_implemented();
        dims = from_py_object<NanoVector>(dims_obj);
    } else {
        return not_implemented();
    }
    // The mask `ReduceOp(x, op, dims, keepdims)` derives.
    int64 xdim = x->shape.size();
    uint reduce_mask = 0;
    if (!dims.size()) {
        reduce_mask = xdim >= 32 ? ~0u : (1u << xdim) - 1;
    } else {
        for (auto dim : dims) {
            if (dim < 0) dim += xdim;
            if (dim < 0 || dim >= xdim) return not_implemented();
            reduce_mask |= 1u << dim;
        }
    }
    VarPtr y = make_reduce_mask(x, is_and ? ns_logical_and : ns_logical_or,
                                reduce_mask, keepdims ? ~0u : 0u);
    return to_py_object<VarHolder*>(new VarHolder(move(y)));
}

// ============================================================================
// Direct C++ fast_chunk / fast_split (zero-op shared-storage views under
// no_grad on finished Vars + single-graph-entry VarSlices under grad/pending)
// ============================================================================
namespace {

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
        auto* holder = GET_RAW_PTR(VarHolder, obj.obj);
        new (holder) VarHolder(move(value));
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

#ifdef IS_ACL
bool acl_sole_builtin_var_std() {
    static uint64_t cached_epoch = 0;
    static bool cached_ok = false;
    uint64_t ep = kernel_registry_epoch();
    if (ep != cached_epoch) {
        cached_ok = !kernel_op_registered("math.var_std")
            || kernel_backend_sole_named_candidate(
                "math.var_std", "acl", "jittor.backends.acl.kernels.tensor",
                "var_std_acl", nullptr, {});
        cached_epoch = ep;
    }
    return cached_ok;
}
#endif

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

                PyObject* raw_part = wrap(move(vp));
                if (!raw_part) return nullptr;
                PyObjHolder part(raw_part);
                VarSlices rec(static_cast<int>(dim) + 1);
                for (int a = 0; a < dim; ++a) rec.slices[a].slice = {0, 0, 1, 7};
                if (Unbind) rec.slices[dim].set_int(offset);
                else rec.slices[dim].slice = {offset, offset + ext, 1, 4};
                GET_RAW_PTR(VarHolder, part.obj)->set_view_of(holder, move(rec));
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
            PyObjHolder part(wrap(make_getitem(input_var, move(slices))));
            auto* out = GET_RAW_PTR(VarHolder, part.obj);
            out->set_view_of(holder, move(recorded));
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

static PyObject* cs_kw_dim = nullptr;
static PyObject* cs_kw_chunks = nullptr;
static PyObject* cs_kw_split_size = nullptr;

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
    PyObjHolder result(PyList_New(0));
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
            for (Py_ssize_t i = 0; i < length; ++i) {
                auto* part = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(parts.obj, i));
                TensorPlacementScope place_scope(part->var->placement);
                PyObjHolder item(wrap(make_reshape(part->grad_input(), target)));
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
    return unbind_with_grad(PyTuple_GET_ITEM(state, 2), self, type, shape, dim);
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
    static PyMethodDef def = {"unbind", reinterpret_cast<PyCFunction>(fast_unbind_cfunc),
        METH_FASTCALL | METH_KEYWORDS,
        "unbind($self, /, input, dim=0)\n--\n\nReturn views with one axis removed."};
    PyObjHolder state(PyTuple_Pack(3, fallback, tensor_type, split));
    if (!state.obj) return nullptr;
    PyObjHolder owner(PyObject_GetAttrString(fallback, "__module__"));
    if (!owner.obj) return nullptr;
    return PyCFunction_NewEx(&def, state.obj, owner.obj);
}

PyObject* make_fast_chunk(PyObject* fallback, PyObject* tensor_type, PyObject* param_type) {
    static PyMethodDef def = {"chunk", reinterpret_cast<PyCFunction>(fast_chunk_cfunc),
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
    static PyMethodDef def = {"split", reinterpret_cast<PyCFunction>(fast_split_cfunc),
        METH_FASTCALL | METH_KEYWORDS,
        "split($self, /, tensor, split_size_or_sections, dim=0)\n--\n\nSplit a tensor into chunks."};
    PyObjHolder state(PyTuple_Pack(3, fallback, tensor_type, param_type ? param_type : Py_None));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) { PyErr_Clear(); owner = Py_None; Py_INCREF(owner); }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(&def, state.obj, owner_hold.obj);
}

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {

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

} // namespace
#endif

namespace compat_fast_detail {

PyObject* cuda_eager_stack_views(PyObject* tensors, int dim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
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
#else
    (void)tensors;
    (void)dim;
    return none();
#endif
}

} // namespace compat_fast_detail

#ifdef IS_ACL
bool acl_try_var_std_ascendc(
    const void *x_ptr, void *out_ptr, int64 rows, int64 width,
    double correction, bool take_sqrt, NanoString dtype);
#endif

PyObject* cuda_eager_var_std_fast(
    PyObject* x, PyObject* dim_obj, double correction, bool keepdim, bool take_sqrt
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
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
#elif defined(IS_ACL)
    if (keep_graph || save_mem || profiler_enable || amp_reg
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Acl)
        return none();
    if (!acl_sole_builtin_var_std())
        return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id, true))
        return none();
    if (xv->placement.explicit_backend) {
        if (xv->placement.device.backend != BackendId::Acl) return none();
    } else if (!runtime_use_cuda()) {
        return none();
    }
    if (dev_id != current_device()) return none();
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend
            && (ambient.device.backend != BackendId::Acl
                || (ambient.device.index >= 0 && ambient.device.index != dev_id)))
        return none();
    const NanoString dt = xv->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
        return none();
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

    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(out_shape, dt, dev_id, out_shape.size() == 0);
        StepTraceDirectOpScope trace(
            take_sqrt ? "acl_eager_std_fast" : "acl_eager_var_fast", dev_id, out->size);
        if (!acl_try_var_std_ascendc(
                xv->mem_ptr, out->mem_ptr, rows, width, correction, take_sqrt, dt))
            return none();
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)dim_obj; (void)correction; (void)keepdim; (void)take_sqrt;
    return none();
#endif
}

PyObject* cuda_eager_sum_lastdim(PyObject* x, int64 dim, bool keepdim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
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
#else
    (void)x; (void)dim; (void)keepdim;
    return none();
#endif
}

} // namespace jittor
