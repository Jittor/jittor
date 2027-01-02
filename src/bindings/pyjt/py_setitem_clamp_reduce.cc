// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include <cmath>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_setitem_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
auto make_setitem_op = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_ternary_op = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto make_broadcast_to_op = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");

auto make_clamp_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_clamp_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_clamp_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto make_clamp_clone = op_constructor<VarPtr, Var*>("clone");

// The (dims_mask, keepdims_mask) constructor: unlike `reduce(x, op, dims,
// keepdims)` it keeps a bool input's dtype for the logical reductions.
auto make_reduce_mask = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");

bool plain_index_var_for_setitem(PyObject* item) {
    if (!PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) return false;
    NanoString dtype = GET_RAW_PTR(VarHolder, item)->var->dtype();
    return dtype != ns_bool && dtype != ns_uint8;
}

// An index `var_index_getitem` or the basic path would take as it is:
// ints, plain slices, None, Ellipsis and index Vars, alone or in a tuple.
bool settable_item(PyObject* item) {
    if (PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis) return true;
    if (PySlice_Check(item)) {
        auto* sl = reinterpret_cast<PySliceObject*>(item);
        for (PyObject* part : {sl->start, sl->stop, sl->step})
            if (part != Py_None && !PyLong_CheckExact(part)) return false;
        return true;
    }
    return plain_index_var_for_setitem(item);
}

bool exact_number(PyObject* value) {
    return PyLong_CheckExact(value) || PyFloat_CheckExact(value) || PyBool_Check(value);
}

// `x.assign(result)`, and `x` back to Python as the assignment returns it.
PyObject* assign_result(PyObject* self, VarPtr&& result) {
    unique_ptr<VarHolder> holder(new VarHolder(std::move(result)));
    // What returning the result to Python would have done with it.
    schedule_pending_from_python(holder.get());
    GET_RAW_PTR(VarHolder, self)->assign(holder.get());
    Py_INCREF(self);
    return self;
}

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
            for (auto& out : make_setitem_where(cond, ns_int64))
                holders.emplace_back(new VarHolder(std::move(out)));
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
        make_setitem_op(holder->grad_input(), std::move(slices), y->grad_input(), ns_void));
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
    // Preserve full IEEE-754 float64 precision for scalar bounds in Python
    // (`jit_op_maker::array__(PyFloat)` narrows Python floats to float32).
    if (dtype == ns_float64) return not_implemented();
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
            PyObject* eager = cuda_eager_unary(self, static_cast<int>(FastUnaryOp::Clamp), lo, hi, cflags);
            if (!eager) return nullptr;
            if (eager != Py_None) return eager;
            Py_DECREF(eager);
        }
    }
#endif
    if (kernel_op_registered("clamp.scalar")) return not_implemented();

    if (auto try_cuda_clamp = indexing_rope_hooks().cat.try_fast_clamp) {
        PyObject* cuda_out = nullptr;
        if (try_cuda_clamp(self, x, dtype, min_v, max_v, cuda_out))
            return cuda_out;
    }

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
            return to_py_object<VarHolder*>(new VarHolder(std::move(result)));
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
        return to_py_object<VarHolder*>(new VarHolder(std::move(value)));
    }
    if (min_v != Py_None) low = clamp_prepare(value, min_v);
    if (max_v != Py_None) high = clamp_prepare(value, max_v);
    if (low) value = clamp_select(value.ptr, low.ptr, true, rocm_tensor_frontend);
    if (high) value = clamp_select(value.ptr, high.ptr, false, rocm_tensor_frontend);
    return to_py_object<VarHolder*>(new VarHolder(std::move(value)));
}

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
    return to_py_object<VarHolder*>(new VarHolder(std::move(y)));
}

} // namespace jittor
