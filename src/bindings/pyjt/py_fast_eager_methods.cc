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
#include "bindings/pyjt/py_rope_provenance.h"
#include "ops/backend_dispatch.h"
#include "ops/binary_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

namespace {

RocmArithHooks g_rocm_arith_hooks;

auto make_strided_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&, bool>("code");

PyObject* eager_rope_provider = nullptr;
PyObject* eager_rope_supports = nullptr;
PyObject* eager_rope_source = nullptr;

} // namespace

void register_rocm_arith_hooks(const RocmArithHooks& hooks) noexcept {
    g_rocm_arith_hooks = hooks;
}

const RocmArithHooks& rocm_arith_hooks() noexcept {
    return g_rocm_arith_hooks;
}

namespace compat_fast_detail {

bool type_has_no_class_fusion_offers(PyTypeObject* type, unsigned int& cached_version,
                                     PyObject* const* add_offers, PyObject* const* mul_offers,
                                     PyObject* rotate_half_key) {
    if (cached_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && cached_version == type->tp_version_tag)
        return true;
    for (size_t i = 0; i < 2; ++i)
        if (_PyType_Lookup(type, add_offers[i])) return false;
    for (size_t i = 0; i < 5; ++i)
        if (_PyType_Lookup(type, mul_offers[i])) return false;
    static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
    if (_PyType_Lookup(type, rotate_half_key) || _PyType_Lookup(type, nhwc_key))
        return false;
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        cached_version = type->tp_version_tag;
    return true;
}

PyObject* eager_rotate_half(PyObject* like, Var* source) {
    const auto dtype = source->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
        return not_implemented();
    if (source->num <= 0 || source->num > std::numeric_limits<int>::max()
            || !can_read_original_storage(source) || !concat_selector_unchanged())
        return not_implemented();
    const auto ambient = frontend_placement_request();
    if ((ambient.explicit_backend && ambient != source->placement)
            || (source->device_id >= 0 && source->device_id != current_device()))
        return not_implemented();
    const auto& code = rotate_half_code_token();
    PyTensorFrontendScope scope(like);
    PyObjHolder original(to_py_object<VarHolder*>(new VarHolder(source)));
    PyObjHolder rotated(to_py_object<VarHolder*>(new VarHolder(
        make_strided_code(source->shape, dtype, {source}, &code, {},
            accelerator_backend_id() == BackendId::Rocm ? "rocm" : "cuda", true))));
    if (!set_rotate_half_tags(rotated.obj, original.obj, /*mark_no_grad=*/false))
        return nullptr;
    return rotated.release();
}

} // namespace compat_fast_detail

namespace {

#if PY_VERSION_HEX >= 0x03090000
PyObject* eager_autocast_order = nullptr;
uint64 eager_binding_thread = 0;
PyObject* eager_binary_fallback[6] = {};
PyObject* ext_mutable_key = nullptr;
PyObject* cat_dim_key = nullptr;
PyObject* rotate_half_key = nullptr;
PyObject* rope_sin_key = nullptr;
PyObject* add_offers[2] = {};
PyObject* mul_offers[5] = {};
auto make_eager_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

PyObject* eager_rope_add(PyObject* product, PyObject* sin_term_obj, PyObject* tag, const Var* like) {
    if (!eager_rope_provider || !PyTuple_CheckExact(tag) || PyTuple_GET_SIZE(tag) != 2)
        return none();
    Py_INCREF(tag);
    PyObjHolder hold_tag(tag);
    PyObject* source = PyTuple_GET_ITEM(tag, 0);
    PyObject* sine = PyTuple_GET_ITEM(tag, 1);
    if (!is_var(source) || !is_var(sine) || !is_var(sin_term_obj) || !is_var(product))
        return none();
    if (accelerator_backend_id() == BackendId::Rocm) {
        if (!rocm_rope_owners_match() || !kernel_is_sole_provider("nn.neox_rope.inference", "rocm",
                eager_rope_provider, Py_None, like->dtype()))
            return none();
    } else {
#if defined(IS_CUDA) && !defined(IS_COREX)
        int ready = cuda_arith::check_rope_provider_ready(
            product, sin_term_obj, source, sine, tag, like,
            eager_rope_provider, eager_rope_supports, k_rope_sin());
        if (ready < 0) return nullptr;
        if (ready == 0) return none();
#else
        return none();
#endif
    }
    Var* src_v = GET_RAW_PTR(VarHolder, source)->var;
    Var* sin_v = GET_RAW_PTR(VarHolder, sine)->var;
    if (!src_v || !sin_v || like->shape != src_v->shape
            || !same_accelerator_placement(like, src_v)
            || !same_accelerator_placement(like, sin_v))
        return none();
    if (!validate_rope_sin_term(sin_term_obj, source, sine,
                                /*require_stamp=*/true,
                                /*allow_python_opaque_producers=*/false))
        return none();
    PyObject* cosine = neox_rope_cosine(product, source);
    if (!cosine || cosine == Py_None) return cosine;
    PyObjHolder factor(cosine);
    if (!same_accelerator_placement(like, GET_RAW_PTR(VarHolder, cosine)->var)) return none();
    return neox_rope(source, cosine, sine, eager_rope_source);
}

template <int Code>
PyObject* eager_binary_method(PyObject* self, PyObject* other) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_reduce_methods_ready))
        maybe_install_eager_mean();
#ifdef IS_ROCM
    if (auto fn = rocm_arith_hooks().try_plain_binary) {
        try {
            if (PyObject* res = fn(
                    self, other, Code, eager_autocast_order, eager_binding_thread,
                    ext_mutable_key, rotate_half_key, add_offers, mul_offers))
                return res;
            if (PyErr_Occurred()) return nullptr;
        } catch (const std::exception& error) {
            return set_py_exception(error);
        }
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* res = acl_arith::try_eager_binary(
                self, other, Code, eager_autocast_order, eager_binding_thread,
                ext_mutable_key, rotate_half_key, rope_sin_key, add_offers, mul_offers))
            return res;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        return set_py_exception(error);
    }
#endif
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
            && (eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
                || (rocm_arith_hooks().eager_binary_ready
                    && rocm_arith_hooks().eager_binary_ready(
                        self, other, eager_autocast_order, eager_binding_thread)))) {
        if (Py_TYPE(other) == Py_TYPE(self)) {
            try {
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (Code == B_ADD || Code == B_RADD || Code == B_SUB || Code == B_RSUB)
                    cuda_arith::maybe_flush_pending_scalar_reduction(self, other);
#endif
                GraphEntryScope entry{true};
                auto* sh0 = GET_RAW_PTR(VarHolder, self);
                auto* oh0 = GET_RAW_PTR(VarHolder, other);
                if (PREDICT_BRANCH_NOT_TAKEN(sh0->has_conj_in_view())) sh0->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(oh0->has_conj_in_view())) oh0->refresh_conj_if_stale();
                Var* a = sh0->var;
                Var* b = oh0->var;
                const auto dtype = a->dtype();
                bool plain = dtype == b->dtype() && is_floating(dtype)
                    && same_accelerator_placement(a, b);
                if (PREDICT_BRANCH_NOT_TAKEN(accelerator_backend_id() == BackendId::Rocm)) {
                    auto fn = rocm_arith_hooks().check_binary_offers_admitted;
                    if (!fn || !fn(self, other, rotate_half_key, rope_sin_key, add_offers, mul_offers))
                        plain = false;
                }
                bool self_has_dict = false, other_has_dict = false;
                if (Code == B_ADD || Code == B_RADD || Code == B_MUL || Code == B_RMUL) {
                    PyObject** self_dp = _PyObject_GetDictPtr(self);
                    PyObject** other_dp = _PyObject_GetDictPtr(other);
                    self_has_dict = self_dp && *self_dp && PyDict_GET_SIZE(*self_dp) > 0;
                    other_has_dict = other_dp && *other_dp && PyDict_GET_SIZE(*other_dp) > 0;
                    if (Code == B_ADD || Code == B_RADD) {
                        if (PREDICT_BRANCH_NOT_TAKEN(self_has_dict || other_has_dict)) {
                            PyObject* left = self_has_dict ? PyDict_GetItem(*self_dp, rope_sin_key) : nullptr;
                            PyObject* right = other_has_dict ? PyDict_GetItem(*other_dp, rope_sin_key) : nullptr;
                            if (plain && a->shape == b->shape && bool(left) != bool(right)) {
                                PyObject* fused = left ? eager_rope_add(other, self, left, a)
                                                       : eager_rope_add(self, other, right, a);
                                if (!fused || fused != Py_None) return fused;
                                Py_DECREF(fused);
                                plain = false;
                            }
                            if (plain && self_has_dict && has_any_offer(self, add_offers, 2, ext_mutable_key))
                                plain = false;
                            if (plain && other_has_dict && has_any_offer(other, add_offers, 2, ext_mutable_key))
                                plain = false;
                        }
                    }
                    if (Code == B_MUL || Code == B_RMUL) {
                        if (dtype == ns_float32 && ((a->shape.size() == 3 && !a->is_contiguous())
                                || (b->shape.size() == 3 && !b->is_contiguous())))
                            plain = false;
                        if (PREDICT_BRANCH_NOT_TAKEN(plain && self_has_dict)
                                && has_any_offer(self, mul_offers, 5, ext_mutable_key))
                            plain = false;
                        if (PREDICT_BRANCH_NOT_TAKEN(plain && other_has_dict)
                                && has_any_offer(other, mul_offers, 5, ext_mutable_key))
                            plain = false;
                    }
                }
                if (plain) {
                    const NanoString op = Code < B_SUB ? ns_add : Code < B_MUL ? ns_subtract : ns_multiply;
                    if (Code % 2) std::swap(a, b);
                    const bool no_outer_placement = !frontend_placement_request().explicit_backend;
#if defined(IS_CUDA) && !defined(IS_COREX)
                    if (PyObject* cuda_res = cuda_arith::try_eager_plain_binary(
                            self, other, a, b, Code, no_outer_placement, rotate_half_key))
                        return cuda_res;
                    if (PyErr_Occurred()) return nullptr;
#endif
                    PyObjHolder result;
                    if (accelerator_backend_id() == BackendId::Rocm) {
                        result.assign(fast_binary(self, other, Code));
                        if (!result.obj) return nullptr;
                        if (!is_var(result.obj))
                            return PyObject_CallFunctionObjArgs(eager_binary_fallback[Code], self, other, nullptr);
                    } else if (no_outer_placement) {
                        TensorPlacementScope placement_scope(a->placement);
                        FrontendPrecisionGuard precision_scope(Py_TYPE(self));
                        result.assign(make_py_var_typed(Py_TYPE(self), make_eager_binary(a, b, op), true));
                    } else {
                        PyObject* operands[] = {self, other};
                        PyTensorFrontendScope scope(nullptr, operands, 2, false);
                        result.assign(to_py_object<VarHolder*>(new VarHolder(make_eager_binary(a, b, op))));
                    }
                    if (!result.obj) return nullptr;
                    if ((Code == B_MUL || Code == B_RMUL)
                            && PREDICT_BRANCH_NOT_TAKEN(self_has_dict || other_has_dict)) {
                        PyObject* first = Code % 2 ? other : self;
                        PyObject* second = Code % 2 ? self : other;
                        PyObject* rot_obj = first, *sin_obj = second;
                        PyObject* src = arithmetic_offer(first, rotate_half_key);
                        if (!src) {
                            src = arithmetic_offer(second, rotate_half_key);
                            rot_obj = second;
                            sin_obj = first;
                        }
                        if (src && is_var(src) && is_var(rot_obj) && is_var(sin_obj)
                                && validate_rotate_half_producer(
                                    GET_RAW_PTR(VarHolder, rot_obj)->var,
                                    GET_RAW_PTR(VarHolder, src)->var,
                                    rot_obj, src, true, false)) {
                            if (!set_rope_sin_tags(result.obj, src, sin_obj, rot_obj))
                                return nullptr;
                        }
                    }
                    return result.release();
                }
            } catch (const std::exception& error) {
                return set_py_exception(error);
            }
        } else if (PyFloat_CheckExact(other) || PyLong_CheckExact(other)) {
#if defined(IS_CUDA) && !defined(IS_COREX)
            try {
                if (PyObject* res = cuda_arith::try_eager_scalar_binary(
                        self, other, Code, add_offers, mul_offers, ext_mutable_key))
                    return res;
                if (PyErr_Occurred()) return nullptr;
            } catch (const std::exception& error) {
                return set_py_exception(error);
            }
#endif
        }
    } else if (!amp_reg
            && PyThreadState_GetID(PyThreadState_Get()) == eager_binding_thread
            && eager_autocast_order && PyList_GET_SIZE(eager_autocast_order) == 0
            && is_plain_frontend_obj(self, eager_tensor_type, eager_param_type)
            && is_plain_frontend_obj(other, eager_tensor_type, eager_param_type)) {
        try {
            GraphEntryScope entry{true};
            auto* sh = GET_RAW_PTR(VarHolder, self);
            auto* oh = GET_RAW_PTR(VarHolder, other);
            if (PREDICT_BRANCH_NOT_TAKEN(sh->has_conj_in_view())) sh->refresh_conj_if_stale();
            if (PREDICT_BRANCH_NOT_TAKEN(oh->has_conj_in_view())) oh->refresh_conj_if_stale();
            Var* a = sh->var;
            Var* b = oh->var;
            const auto dtype = a->dtype();
            const bool same_place = a->placement.explicit_backend && b->placement.explicit_backend
                && a->placement == b->placement && a->device_id == b->device_id
                && (a->placement.device.backend == BackendId::Cuda
                    || a->placement.device.backend == BackendId::Cpu);
            bool plain = same_place && dtype == b->dtype()
                && (is_floating(dtype) || (dtype.is_int() && !is_uint(dtype)))
                && !has_blocking_torch_wrapper_state(self)
                && !has_blocking_torch_wrapper_state(other);
            if (plain && (Code == B_ADD || Code == B_RADD))
                plain = !has_any_offer(self, add_offers, 2, ext_mutable_key)
                    && !has_any_offer(other, add_offers, 2, ext_mutable_key);
            if (plain && (Code == B_MUL || Code == B_RMUL)) {
                if (dtype == ns_float32 && a->placement.device.backend == BackendId::Cuda
                        && ((a->shape.size() == 3 && !a->is_contiguous())
                            || (b->shape.size() == 3 && !b->is_contiguous())))
                    plain = false;
                plain = plain && !has_any_offer(self, mul_offers, 5, ext_mutable_key)
                    && !has_any_offer(other, mul_offers, 5, ext_mutable_key)
                    && !arithmetic_offer(self, rotate_half_key)
                    && !arithmetic_offer(other, rotate_half_key);
            }
            if (plain) {
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (PyObject* eager = cuda_arith::try_grad_eager_binary(self, other, a, b, Code))
                    return eager;
                if (PyErr_Occurred()) return nullptr;
#endif
                const NanoString op = Code < B_SUB ? ns_add : Code < B_MUL ? ns_subtract : ns_multiply;
                VarHolder* lh = (Code % 2) ? oh : sh;
                VarHolder* rh = (Code % 2) ? sh : oh;
                PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(eager_tensor_type));
                TensorPlacementScope place_scope(a->placement);
                Var* av = lh->grad_input();
                Var* bv = rh->grad_input();
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (op == ns_multiply) {
                    if (VarPtr fused = cuda_arith::try_training_swiglu_mul(av, bv, self, other, (Code % 2) != 0))
                        return to_py_object<VarHolder*>(new VarHolder(std::move(fused)));
                }
#endif
                return to_py_object<VarHolder*>(new VarHolder(make_eager_binary(av, bv, op)));
            }
        } catch (const std::exception& error) {
            return set_py_exception(error);
        }
    }
    return PyObject_CallFunctionObjArgs(eager_binary_fallback[Code], self, other, nullptr);
}

template <int Code>
PyObject* eager_binary_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (n == 1 && !keywords && !torch_dispatch_mode_active)
        return eager_binary_method<Code>(self, args[0]);
    try {
        PyObjHolder method(PyMethod_New(eager_binary_fallback[Code], self));
        return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
    } catch (const std::exception& error) {
        return set_py_exception(error);
    }
}

PyObject* eager_cat(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 2), args, size_t(n), keywords);
    PyObject* fallback = PyTuple_GET_ITEM(state, 2);
    PyObject* dim = nullptr;
    if (!keywords && n == 2) dim = args[1];
    if (n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1
            && PyTuple_GET_ITEM(keywords, 0) == cat_dim_key)
        dim = args[1];
#ifdef IS_ACL
    try {
        if (PyObject* res = acl_arith::try_eager_cat(state, args, n, keywords, dim, rotate_half_key))
            return res;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        return set_py_exception(error);
    }
#endif
    if ((n == 1 && !keywords) || (dim && PyLong_CheckExact(dim))) {
        PyObject* tensors = args[0];
        if (PyTuple_CheckExact(tensors) || PyList_CheckExact(tensors)) {
            auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 0));
            int overflow = 0;
            int64 axis = dim ? PyLong_AsLongLongAndOverflow(dim, &overflow) : 0;
            if (!overflow) {
                if (eager_cuda_arithmetic(PyTuple_GET_ITEM(state, 1),
                                          PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 3)))) {
                    try {
                        GraphEntryScope entry{true};
                        const Py_ssize_t count = PySequence_Fast_GET_SIZE(tensors);
                        auto** items = PySequence_Fast_ITEMS(tensors);
                        bool plain = count >= 2 && count <= 64 && !kernel_op_registered("tensor.concat");
                        for (Py_ssize_t i = 0; plain && i < count; ++i) {
                            if (Py_TYPE(items[i]) != type || !GET_INITED_FLAG(VarHolder, 1, items[i])) {
                                plain = false;
                                break;
                            }
                            plain = same_accelerator_placement(GET_RAW_PTR(VarHolder, items[0])->var,
                                                               GET_RAW_PTR(VarHolder, items[i])->var);
                        }
                        if (plain) {
                            VarPtr source;
                            if (count == 2 && (axis == -1 || axis == 3)) {
                                Var* negative = GET_RAW_PTR(VarHolder, items[0])->var;
                                Var* positive = GET_RAW_PTR(VarHolder, items[1])->var;
                                if (can_read_original_storage(negative) && can_read_original_storage(positive))
                                    source = matching_rotate_half_source_owned(negative, positive, 3);
                                if (source && (source->dtype() != negative->dtype()
                                        || source->dtype() != positive->dtype()
                                        || !same_accelerator_placement(source.ptr, positive)))
                                    source = nullptr;
                            }
                            PyObjHolder out(source ? eager_rotate_half(items[1], source.ptr)
                                                   : fast_cat(tensors, axis));
                            if (!out.obj || out.obj != Py_NotImplemented) return out.release();
                        }
                    } catch (const std::exception& error) {
                        return set_py_exception(error);
                    }
                } else if (auto fn = rocm_arith_hooks().try_eager_cat) {
                    try {
                        PyObjHolder out(fn(tensors, type, axis, eager_autocast_order, eager_binding_thread));
                        if (!out.obj || out.obj != Py_NotImplemented) return out.release();
                    } catch (const std::exception& error) {
                        return set_py_exception(error);
                    }
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}
#endif // PY_VERSION_HEX >= 0x03090000

} // namespace

namespace compat_fast_detail {

PyObject* fast_binary_plain_op(PyObject* a_obj, PyObject* b_obj, int op_kind,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id) {
#if PY_VERSION_HEX >= 0x03090000
    if (amp_reg || !autocast_order || !eager_binary_fallback[0]
            || PyThreadState_GetID(PyThreadState_Get()) != thread_id
            || PyList_GET_SIZE(autocast_order) != 0)
        return nullptr;
    if (!is_plain_frontend_obj(a_obj, tensor_type, param_type)) return nullptr;
    if (is_plain_frontend_obj(b_obj, tensor_type, param_type)) {
        switch (op_kind) {
            case 0: return eager_binary_method<B_ADD>(a_obj, b_obj);
            case 1: return eager_binary_method<B_SUB>(a_obj, b_obj);
            case 2: return eager_binary_method<B_MUL>(a_obj, b_obj);
            default: return nullptr;
        }
    }
#else
    (void)a_obj; (void)b_obj; (void)op_kind; (void)tensor_type;
    (void)param_type; (void)autocast_order; (void)thread_id;
#endif
    return nullptr;
}

} // namespace compat_fast_detail

void bind_eager_neox_rope(PyObject* provider, PyObject* supports, PyObject* source) {
    assign_py_ref(eager_rope_provider, provider);
    assign_py_ref(eager_rope_supports, supports);
    assign_py_ref(eager_rope_source, source);
#if PY_VERSION_HEX >= 0x03090000
    if (supports == Py_None && PyTuple_CheckExact(source) && PyTuple_GET_SIZE(source) == 6) {
        if (auto fn = rocm_arith_hooks().bind_neox_rope_cat)
            fn(source);
        assign_py_ref(eager_rope_source, PyTuple_GET_ITEM(source, 0));
    }
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_reduce_methods_ready))
        maybe_install_eager_mean();
#endif
}

PyObject* compat_eager_arithmetic(PyObject* tensor_type, PyObject* operators,
                                  PyObject* autocast_order, PyObject* cat) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type) && PyTuple_CheckExact(operators)
        && PyTuple_GET_SIZE(operators) == 6 && PyList_CheckExact(autocast_order))
        << "invalid eager arithmetic binding";
    static PyMethodDef methods[] = {
        {"__add__",  as_pycfunc(eager_binary_call<B_ADD>),  METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__radd__", as_pycfunc(eager_binary_call<B_RADD>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__sub__",  as_pycfunc(eager_binary_call<B_SUB>),  METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rsub__", as_pycfunc(eager_binary_call<B_RSUB>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__mul__",  as_pycfunc(eager_binary_call<B_MUL>),  METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rmul__", as_pycfunc(eager_binary_call<B_RMUL>), METH_FASTCALL | METH_KEYWORDS, nullptr},
    };
    const char* addition_keys[] = {"_jt_rope_sin", "_jt_mod_ln_mul"};
    const char* multiply_keys[] = {"_jt_silu_operand", "_jt_gelu_operand",
        "_jt_pointwise_sigmoid_mul", "_jt_plain_ln", "_jt_interleaved_rope"};
    if (!cat_dim_key) {
        cat_dim_key = PyUnicode_InternFromString("dim");
        ext_mutable_key = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        rope_sin_key = PyUnicode_InternFromString(addition_keys[0]);
        rotate_half_key = PyUnicode_InternFromString("_jt_rotate_half_src");
        for (size_t i = 0; i < 2; ++i) add_offers[i] = PyUnicode_InternFromString(addition_keys[i]);
        for (size_t i = 0; i < 5; ++i) mul_offers[i] = PyUnicode_InternFromString(multiply_keys[i]);
    }
    assign_py_ref(eager_tensor_type, tensor_type);
    assign_py_ref(eager_autocast_order, autocast_order);
    eager_binding_thread = PyThreadState_GetID(PyThreadState_Get());
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    for (size_t i = 0; i < 6; ++i) {
        assign_py_ref(eager_binary_fallback[i], PyTuple_GET_ITEM(operators, i));
        PyObjHolder method(PyDescr_NewMethod(ttype, &methods[i]));
        if (PyObject_SetAttrString(tensor_type, methods[i].ml_name, method.obj) < 0)
            return nullptr;
    }
    if (!install_eager_tensor_extra_methods(tensor_type, autocast_order, eager_binding_thread))
        return nullptr;
    static PyMethodDef cat_method = {"cat", as_pycfunc(eager_cat), METH_FASTCALL | METH_KEYWORDS,
        "cat($self, /, tensors, dim=0, out=None, axis=None)\n--\n\nConcatenate tensors along a dimension."};
    PyObjHolder thread(PyLong_FromUnsignedLongLong(eager_binding_thread));
    PyObjHolder state(PyTuple_Pack(4, tensor_type, autocast_order, cat, thread.obj));
    PyObjHolder owner(PyObject_GetAttrString(cat, "__module__"));
    return PyCFunction_NewEx(&cat_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)operators; (void)autocast_order;
    Py_INCREF(cat);
    return cat;
#endif
}

} // namespace jittor
