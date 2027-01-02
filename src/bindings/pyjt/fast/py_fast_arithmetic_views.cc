// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_fast_eager_internal.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#endif
#include "ops/backend_dispatch.h"
#include "ops/binary_op.h"
#include "ops/composite/array_op.h"
#include "ops/inplace_writeback.h"
#include "ops/rope_provenance.h"
#include "ops/unary_op.h"
#include <cmath>
#include <cstring>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

thread_local bool torch_dispatch_mode_active = false;

void set_torch_dispatch_mode_active(bool active) {
    torch_dispatch_mode_active = active;
}

namespace {

binaryfunc binary_slots[B_COUNT] = {};
bool binary_reflected[B_COUNT] = {};
PyObject* mark_cpu_like_fn = nullptr;
bool widen_division = false;

auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");

PyObject* mark_like(PyObject* out, PyObject* a, PyObject* b) {
    if (!is_var(out) || GET_RAW_PTR(VarHolder, out)->var->placement.explicit_backend)
        return out;
    PyObjHolder owned(out);
    return PyObject_CallFunctionObjArgs(mark_cpu_like_fn, out, a, b, nullptr);
}

template <typename T>
PyObject* reflected_recip_division(PyObject* self, T val, NanoString dt) {
    T one_val = static_cast<T>(1);
    PyObjHolder one(wrap_like(self, new VarHolder(make_array(static_cast<const void*>(&one_val), {}, dt))));
    if (!one.obj) return nullptr;
    GET_RAW_PTR(VarHolder, one.obj)->stop_grad();
    PyObjHolder inv(binary_slots[B_TRUEDIV](one.obj, self));
    if (!inv.obj || inv.obj == Py_NotImplemented || !is_var(inv.obj) || val == one_val)
        return inv.release();
    PyObjHolder b(wrap_like(self, new VarHolder(make_array(static_cast<const void*>(&val), {}, dt))));
    if (!b.obj) return nullptr;
    GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
    return binary_slots[B_MUL](b.obj, inv.obj);
}

PyObject* scalar_division(PyObject* self, PyObject* other, NanoString own, bool reflected = false) {
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* x = holder->var;
    TensorPlacementScope placement_scope(
        x->placement.explicit_backend ? x->placement : current_tensor_placement());
    PyObject* out = nullptr;
    if (reflected) {
        double value = PyFloat_AS_DOUBLE(other);
        if (own == ns_float64) {
            out = reflected_recip_division<double>(self, value, ns_float64);
        } else if (own == ns_float32) {
            out = reflected_recip_division<float>(self, static_cast<float>(value), ns_float32);
        } else {
            float narrow = static_cast<float>(value);
            PyObjHolder a(wrap_like(self, new VarHolder(make_unary(holder->grad_input(), ns_float32))));
            if (!a.obj) return nullptr;
            PyObjHolder b(wrap_like(self, new VarHolder(make_array(static_cast<const void*>(&narrow), {}, ns_float32))));
            if (!b.obj) return nullptr;
            GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
            out = binary_slots[B_TRUEDIV](b.obj, a.obj);
        }
    } else if (own == ns_float64) {
        out = binary_slots[B_TRUEDIV](self, other);
    } else {
        const bool widen = own != ns_float32;
        float narrow = static_cast<float>(PyFloat_AS_DOUBLE(other));
        PyObjHolder a;
        PyObject* left = self;
        if (widen) {
            a.assign(wrap_like(self, new VarHolder(make_unary(holder->grad_input(), ns_float32))));
            left = a.obj;
        }
        PyObjHolder b(wrap_like(self, new VarHolder(make_array(static_cast<const void*>(&narrow), {}, ns_float32))));
        GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
        out = binary_slots[B_TRUEDIV](left, b.obj);
    }
    if (!out || out == Py_NotImplemented || !is_var(out)) return out;
    auto* res_holder = GET_RAW_PTR(VarHolder, out);
    if (res_holder->var->dtype() != own) {
        PyObjHolder uncast(out);
        out = wrap_like(self, new VarHolder(make_unary(res_holder->grad_input(), own)));
    }
    return mark_like(out, self, other);
}

} // namespace

void compat_fast_bind_binary(PyObject* natives, PyObject* mark_cpu_like, bool widen_scalar_division) {
    widen_division = widen_scalar_division;
    if (!PyTuple_Check(natives) || PyTuple_GET_SIZE(natives) != B_COUNT)
        throw std::runtime_error("_compat_fast_bind_binary needs one native per operator");
    for (int i = 0; i < B_COUNT; i++) {
        PyObject* native = PyTuple_GET_ITEM(natives, i);
        binary_slots[i] = nullptr;
        if (Py_TYPE(native) != &PyWrapperDescr_Type) continue;
        auto* descr = reinterpret_cast<PyWrapperDescrObject*>(native);
        const char* name = descr->d_base->name;
        binary_slots[i] = reinterpret_cast<binaryfunc>(descr->d_wrapped);
        binary_reflected[i] = name[0] == '_' && name[1] == '_' && name[2] == 'r';
    }
    assign_py_ref(mark_cpu_like_fn, mark_cpu_like);
}

PyObject* cuda_half_scalar_product(PyObject* self, PyObject* scalar) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_arith::half_scalar_product(self, scalar, binary_slots[B_MUL]);
#else
    (void)self; (void)scalar;
    return none();
#endif
}

PyObject* autocast_tensor_binary(PyObject* self, PyObject* other, int code) {
    if (code < B_ADD || code > B_RMUL || !is_var(self) || !is_var(other))
        return none();
    auto* ah = GET_RAW_PTR(VarHolder, self);
    auto* bh = GET_RAW_PTR(VarHolder, other);
    if (PREDICT_BRANCH_NOT_TAKEN(ah->has_conj_in_view())) ah->refresh_conj_if_stale();
    if (PREDICT_BRANCH_NOT_TAKEN(bh->has_conj_in_view())) bh->refresh_conj_if_stale();
    Var* a = ah->var;
    Var* b = bh->var;
    if (a->is_meta || b->is_meta || !is_floating(a->dtype()) || a->dtype() != b->dtype()
            || construction_target_backend(a) != construction_target_backend(b)
            || !a->shape.size() || !b->shape.size())
        return none();
    struct ArithmeticScope {
        int saved = amp_reg;
        ArithmeticScope() {
            if ((saved & (amp_prefer16 | amp_prefer_bfloat16)) && !(saved & amp_keep_reduce))
                amp_reg = 0;
        }
        ~ArithmeticScope() { amp_reg = saved; }
    } scope;
    return fast_binary(self, other, code);
}

PyObject* fast_binary(PyObject* self, PyObject* other, int code) {
    if (code < 0 || code >= B_COUNT || !binary_slots[code] || !mark_cpu_like_fn || !is_var(self))
        return none();
    auto* self_holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(self_holder->has_conj_in_view()))
        self_holder->refresh_conj_if_stale();
    Var* self_var = self_holder->var;
    if (self_var->is_meta) return none();
    NanoString own = self_var->dtype();
    bool division = (code == B_TRUEDIV || code == B_RTRUEDIV);
    bool is_mod = (code == B_MOD);
    if (is_mod && construction_target_backend(self_var) != BackendId::Acl)
        return none();
    bool scalar = false;
    if (is_var(other)) {
        auto* other_holder = GET_RAW_PTR(VarHolder, other);
        if (PREDICT_BRANCH_NOT_TAKEN(other_holder->has_conj_in_view()))
            other_holder->refresh_conj_if_stale();
        Var* sv = self_var;
        Var* ov = other_holder->var;
        if (ov->is_meta || ov->dtype() != own) return none();
        if (is_mod) {
            if (is_uint(own) || own == ns_bool || own.is_complex()) return none();
        } else if (division ? !(is_floating(own) || own.is_complex()) : is_uint(own)) {
            return none();
        }
        if (!is_mod && is_floating(own) && own == ns_float32
                && !keep_graph && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && sv->shape.size() > 0 && ov->shape.size() == 0 && ov->is_stop_grad()
                && sv->placement.explicit_backend && sv->placement.device.backend != BackendId::Cpu
                && construction_target_backend(ov) == BackendId::Cpu) {
            double sval = 0.0;
            if (try_eval_host_const_scalar(ov, sval) && std::isfinite(sval)) {
                float f32 = static_cast<float>(sval);
                PyTensorFrontendScope scope(self, nullptr, 0, false);
                TensorPlacementScope placement_scope(sv->placement);
                PyObjHolder b(wrap_like(self, new VarHolder(make_array(static_cast<const void*>(&f32), {}, ns_float32))));
                if (!b.obj) return nullptr;
                GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
                PyObject* out = binary_reflected[code]
                    ? binary_slots[code](b.obj, self) : binary_slots[code](self, b.obj);
                if (!out || out == Py_NotImplemented || !is_var(out)) return out;
                return mark_like(out, self, other);
            }
        }
        if ((code == B_ADD || code == B_RADD) && runtime_flag_no_grad()
                && own.is_int() && own != ns_bool
                && sv->shape.size() == 1 && sv->num == 1
                && ov->shape.size() == 1 && ov->num == 1
                && construction_target_backend(sv) == construction_target_backend(ov)) {
            auto is_zero_index1 = [](Var* v) {
                if (v->is_finished()) return false;
                Op* p = v->input();
                return p && p->is_op(op_ids::index());
            };
            Var* keep = is_zero_index1(sv) ? ov : (is_zero_index1(ov) ? sv : nullptr);
            if (keep) {
                static auto make_copy_op = op_constructor<VarPtr, Var*>("copy");
                VarPtr copied = make_copy_op(keep);
                copied->set_stop_grad();
                PyObject* out = wrap_like(self, new VarHolder(copied.ptr));
                return mark_like(out, self, other);
            }
        }
    } else if (division) {
        if ((code != B_TRUEDIV && code != B_RTRUEDIV)
                || (!widen_division && own == ns_float64)
                || !PyFloat_CheckExact(other) || !is_floating(own)
                || !binary_slots[B_TRUEDIV]
                || (code == B_RTRUEDIV && !binary_slots[B_MUL]))
            return none();
        return scalar_division(self, other, own, code == B_RTRUEDIV);
    } else if (PyFloat_CheckExact(other)) {
        if (is_mod || !is_floating(own)) return none();
        scalar = true;
    } else if (PyLong_CheckExact(other)) {
        if (is_mod) {
            if (own != ns_int64 && own != ns_int32) return none();
        } else if (!is_floating(own) && !(own.is_int() && !is_uint(own) && own != ns_bool)
                && own != ns_uint8) {
            return none();
        }
        if (own == ns_int64) {
            int overflow = 0;
            long long val = PyLong_AsLongLongAndOverflow(other, &overflow);
            if (PyErr_Occurred()) { PyErr_Clear(); return none(); }
            if (overflow || (is_mod && val == 0)) return none();
            int64_t v64 = static_cast<int64_t>(val);
            Var* sv = GET_RAW_PTR(VarHolder, self)->var;
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            TensorPlacementScope placement_scope(
                sv->placement.explicit_backend ? sv->placement : current_tensor_placement());
            PyObjHolder b(wrap_like(self, new VarHolder(make_array(static_cast<const void*>(&v64), {}, ns_int64))));
            if (!b.obj) return nullptr;
            GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
            PyObject* out = binary_reflected[code]
                ? binary_slots[code](b.obj, self) : binary_slots[code](self, b.obj);
            if (!out || out == Py_NotImplemented || !is_var(out)) return out;
            return mark_like(out, self, other);
        }
        if (is_mod) {
            int overflow = 0;
            long long val = PyLong_AsLongLongAndOverflow(other, &overflow);
            if (PyErr_Occurred()) { PyErr_Clear(); return none(); }
            if (overflow || val == 0
                    || val < static_cast<long long>(std::numeric_limits<int32_t>::min())
                    || val > static_cast<long long>(std::numeric_limits<int32_t>::max()))
                return none();
        }
        scalar = true;
    } else {
        return none();
    }
    PyObject* out = binary_reflected[code]
        ? binary_slots[code](other, self) : binary_slots[code](self, other);
    if (!out || out == Py_NotImplemented || !is_var(out)) return out;
    if (scalar) {
        Var* result = GET_RAW_PTR(VarHolder, out)->var;
        if (result->dtype() != own) {
            PyObjHolder uncast(out);
            out = wrap_like(self, new VarHolder(make_unary(result, own)));
        }
    }
    return mark_like(out, self, other);
}

PyObject* fast_gelu(PyObject* x) {
    if (!is_var(x) || !binary_slots[B_MUL] || !binary_slots[B_RMUL] || !binary_slots[B_RADD]
            || !mark_cpu_like_fn || kernel_op_registered("nn.gelu"))
        return none();
    auto* xh = GET_RAW_PTR(VarHolder, x);
    if (PREDICT_BRANCH_NOT_TAKEN(xh->has_conj_in_view()))
        xh->refresh_conj_if_stale();
    Var* var = xh->var;
    NanoString own = var->dtype();
    if (!is_floating(own)) return none();
    bool low = own == ns_float16 || own == ns_bfloat16;
    if (PyObject* rocm_gelu = try_rocm_fast_gelu(x, var, own, low))
        return rocm_gelu;
    if (PyErr_Occurred()) return nullptr;
    if (!is_var(x)) return none();
    var = GET_RAW_PTR(VarHolder, x)->var;
    if (var->dtype() != own) return none();
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (PyObject* cuda_gelu = cuda_arith::try_fast_gelu_producer(x, var, own))
        return cuda_gelu;
    if (PyErr_Occurred()) return nullptr;
#endif
    static PyObject* half = PyFloat_FromDouble(0.5);
    static PyObject* one = PyFloat_FromDouble(1.0);
    static PyObject* inv_sqrt2 = PyFloat_FromDouble(0.7071067811865476);
    struct Ref {
        PyObject* obj = nullptr;
        ~Ref() { Py_XDECREF(obj); }
        bool take(PyObject* out) {
            obj = out;
            if (out && out != Py_None && is_var(out)) return true;
            Py_XDECREF(out);
            obj = nullptr;
            return false;
        }
    } compute, scaled, inner, erf, shifted, out;
    auto bail = []() { return PyErr_Occurred() ? nullptr : none(); };
    PyTensorFrontendScope frontend_scope(x, nullptr, 0, false);
    if (low) {
        compute.obj = wrap_like(x, new VarHolder(
            make_unary(GET_RAW_PTR(VarHolder, x)->var, ns_float32)));
    } else {
        Py_INCREF(x);
        compute.obj = x;
    }
    if (!compute.obj) return nullptr;
    if (!scaled.take(fast_binary(compute.obj, half, B_RMUL))) return bail();
    if (!inner.take(fast_binary(compute.obj, inv_sqrt2, B_MUL))) return bail();
    erf.obj = wrap_like(inner.obj, new VarHolder(
        make_unary(GET_RAW_PTR(VarHolder, inner.obj)->var, ns_erf)));
    if (!erf.obj) return nullptr;
    if (!shifted.take(fast_binary(erf.obj, one, B_RADD))) return bail();
    if (!out.take(fast_binary(scaled.obj, shifted.obj, B_MUL))) return bail();
    if (!low) {
        PyObject* result = out.obj;
        out.obj = nullptr;
        return result;
    }
    return wrap_like(out.obj, new VarHolder(
        make_unary(GET_RAW_PTR(VarHolder, out.obj)->var, own)));
}

PyObject* fast_silu(PyObject* x) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_arith::try_fast_half_silu(x);
#else
    (void)x;
    return none();
#endif
}

bool try_ordered_unaliased_inplace(PyObject* self, PyObject* value) {
    const BackendId accel = accelerator_backend_id();
    if (graph_capture_active()
            || (accel != BackendId::Cuda && accel != BackendId::Acl)
            || !is_var(self) || !is_var(value)
            || has_blocking_torch_wrapper_state(self)
            || has_blocking_torch_wrapper_state(value))
        return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    return try_ordered_unaliased_var_writeback(
        GET_RAW_PTR(VarHolder, self), GET_RAW_PTR(VarHolder, value), accel);
}

bool try_defer_unaliased_inplace(PyObject* self, PyObject* value, bool fresh_result,
                                 bool fresh_basic_result) {
    const BackendId accel = accelerator_backend_id();
    if (accel == BackendId::Rocm)
        return fresh_basic_result && try_defer_rocm_basic_setitem(self, value);
    if (graph_capture_active()
            || (accel != BackendId::Cuda && accel != BackendId::Acl)
            || !is_var(self) || !is_var(value)
            || has_blocking_torch_wrapper_state(self)
            || has_blocking_torch_wrapper_state(value))
        return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    return try_defer_unaliased_var_inplace(
        GET_RAW_PTR(VarHolder, self), GET_RAW_PTR(VarHolder, value), accel, fresh_result);
}

} // namespace jittor
