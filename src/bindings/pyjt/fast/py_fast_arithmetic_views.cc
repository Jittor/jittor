// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#endif
#ifdef IS_ACL
#include "bindings/pyjt/fast/py_acl_arith_decl.h"
#endif
#include "ops/backend_dispatch.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/rope_code_token.h"
#include "bindings/pyjt/py_rope_provenance.h"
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

template <typename Fn>
constexpr PyCFunction as_pycfunc(Fn fn) noexcept {
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn));
}

auto make_strided_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&, bool>("code");

enum BinaryCode { B_ADD, B_RADD, B_SUB, B_RSUB, B_MUL, B_RMUL, B_TRUEDIV, B_RTRUEDIV, B_MOD, B_COUNT };
binaryfunc binary_slots[B_COUNT] = {};
bool binary_reflected[B_COUNT] = {};
PyObject* mark_cpu_like_fn = nullptr;
bool widen_division = false;

auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");

// Mirror PyTensorFrontendScope's float32 precision policy on `no_outer_placement`
// fast binary shortcuts so ops carry matching Float32PrecisionPolicy in `count_fuse`.
struct FrontendPrecisionGuard {
    Float32PrecisionPolicy previous;
    bool active = false;
    explicit FrontendPrecisionGuard(PyTypeObject* type) {
        previous = current_float32_precision_policy();
        if (previous.matmul >= 0) return;
        int matmul = 0, cudnn = 0;
        if (frontend_precision_tiers(reinterpret_cast<PyObject*>(type), matmul, cudnn)) {
            set_float32_precision_policy({matmul, cudnn});
            active = true;
        }
    }
    ~FrontendPrecisionGuard() {
        if (active) set_float32_precision_policy(previous);
    }
    FrontendPrecisionGuard(const FrontendPrecisionGuard&) = delete;
    FrontendPrecisionGuard& operator=(const FrontendPrecisionGuard&) = delete;
};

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
    Py_XINCREF(mark_cpu_like);
    Py_XDECREF(mark_cpu_like_fn);
    mark_cpu_like_fn = mark_cpu_like;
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

namespace {

PyObject* eager_rope_provider = nullptr;
PyObject* eager_rope_supports = nullptr;
PyObject* eager_rope_source = nullptr;

#if PY_VERSION_HEX >= 0x03090000
inline PyObject* call_method_fallback(PyObject* fn, PyObject* self,
                                      PyObject* const* args, Py_ssize_t n, PyObject* kwnames);

PyObject* eager_autocast_order = nullptr;
uint64 eager_binding_thread = 0;
PyObject* eager_binary_fallback[6] = {};
PyObject* eager_copy_fallback = nullptr;
PyObject* eager_inplace_fallback[9] = {};
PyObject* eager_getitem_fallback = nullptr;
PyObject* eager_mean_fallback = nullptr;
bool eager_mean_checked = false;
PyObject* eager_sum_fallback = nullptr;
bool eager_sum_checked = false;
PyObject* eager_graph_replay_state = nullptr;
PyObject* eager_core_dict = nullptr;
PyObject* eager_orig_fast_getitem = nullptr;
PyObject* stack_attr_key = nullptr;
PyObject* fast_getitem_key = nullptr;
PyObject* ext_mutable_key = nullptr;
PyObject* cat_dim_key = nullptr;
PyObject* alpha_kw_key = nullptr;
PyObject* rotate_half_key = nullptr;
PyObject* rope_sin_key = nullptr;
PyObject* add_offers[2] = {};
PyObject* mul_offers[5] = {};
auto make_eager_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

inline void install_eager_mean_if_ready();

inline void replace_reference(PyObject*& slot, PyObject* value) {
    Py_INCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

inline bool eager_cuda_arithmetic(PyObject* autocast_order, uint64 thread) {
    return runtime_flag_no_grad() && !keep_graph && !amp_reg
        && PyThreadState_GetID(PyThreadState_Get()) == thread
        && !PyList_GET_SIZE(autocast_order)
        && accelerator_backend_id() == BackendId::Cuda;
}

inline bool has_any_offer(PyObject* tensor, PyObject* const* keys, size_t count) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    if (!dict || !*dict) return false;
    PyObject* d = *dict;
    Py_ssize_t sz = PyDict_GET_SIZE(d);
    if (sz == 0) return false;
    if (sz == 1 && ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) != nullptr)
        return false;
    for (size_t i = 0; i < count; ++i)
        if (PyDict_GetItem(d, keys[i]) != nullptr) return true;
    return false;
}

inline bool same_accelerator_placement(const Var* a, const Var* b) {
    const auto backend = accelerator_backend_id();
    return a->placement.explicit_backend && b->placement.explicit_backend
        && a->placement.device.backend == backend
        && b->placement.device.backend == backend
        && a->device_id == b->device_id;
}

inline bool eager_rocm_arithmetic() {
#ifdef IS_ROCM
    return runtime_flag_no_grad() && !keep_graph && !amp_reg && runtime_use_cuda()
        && accelerator_backend_id() == BackendId::Rocm
        && PyThreadState_GetID(PyThreadState_Get()) == eager_binding_thread
        && !PyList_GET_SIZE(eager_autocast_order)
        && !graph_capture_active() && !state_capture_active() && !step_trace_active();
#else
    return false;
#endif
}

PyObject* rocm_cat_checks = nullptr;
PyObject* rocm_cat_provider = nullptr;
PyObject* rocm_cat_supports = nullptr;
PyObject* rocm_cat_slots = nullptr;
unsigned int rocm_cat_type_version = 0;

bool rocm_cat_type_match(PyObject* obj) {
    auto* type = Py_TYPE(obj);
    auto** dict = _PyObject_GetDictPtr(obj);
    bool empty = !dict || !*dict || !PyDict_GET_SIZE(*dict);
    if (empty && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && rocm_cat_type_version == type->tp_version_tag)
        return true;
    if (!rocm_cat_slots) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rocm_cat_slots); ++i) {
        auto* slot = PyTuple_GET_ITEM(rocm_cat_slots, i);
        auto* name = PyTuple_GET_ITEM(slot, 0);
        auto* expected = PyTuple_GET_ITEM(slot, 1);
        if (!empty && PyDict_GetItem(*dict, name)) return false;
        auto* actual = _PyType_Lookup(type, name);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
    }
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        rocm_cat_type_version = type->tp_version_tag;
    return true;
}

inline bool type_has_no_class_fusion_offers(PyTypeObject* type, unsigned int& cached_version) {
    if (cached_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && cached_version == type->tp_version_tag)
        return true;
    for (auto* key : add_offers)
        if (_PyType_Lookup(type, key)) return false;
    for (auto* key : mul_offers)
        if (_PyType_Lookup(type, key)) return false;
    static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
    if (_PyType_Lookup(type, rotate_half_key) || _PyType_Lookup(type, nhwc_key))
        return false;
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        cached_version = type->tp_version_tag;
    return true;
}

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

#ifdef IS_ROCM
template <int Code>
PyObject* rocm_plain_binary(PyObject* self, PyObject* other) {
    if (accelerator_backend_id() != BackendId::Rocm || !runtime_use_cuda()
            || !runtime_flag_no_grad() || keep_graph || amp_reg
            || PyList_GET_SIZE(eager_autocast_order)
            || PyThreadState_GetID(PyThreadState_Get()) != eager_binding_thread
            || Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, other))
        return none();
    for (auto* obj : {self, other}) {
        auto** dict = _PyObject_GetDictPtr(obj);
        if (dict && *dict && PyDict_GET_SIZE(*dict)
                && !(PyDict_GET_SIZE(*dict) == 1
                    && PyDict_GetItem(*dict, ext_mutable_key) == Py_True))
            return none();
    }
    static unsigned int clean_version = 0;
    if (!type_has_no_class_fusion_offers(Py_TYPE(self), clean_version))
        return none();
    GraphEntryScope entry{true};
    auto* a = GET_RAW_PTR(VarHolder, self)->var;
    auto* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!is_floating(a->dtype()) || a->dtype() != b->dtype()
            || !a->placement.explicit_backend || a->placement != b->placement
            || a->placement.device.backend != BackendId::Rocm)
        return none();
    return fast_binary(self, other, Code);
}
#endif


template <int Code>
PyObject* eager_binary_method(PyObject* self, PyObject* other) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked || !eager_sum_checked))
        install_eager_mean_if_ready();
#ifdef IS_ROCM
    try {
        PyObjHolder result(rocm_plain_binary<Code>(self, other));
        if (!result.obj || result.obj != Py_None) return result.release();
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* res = acl_arith::try_eager_binary(
                self, other, Code, eager_autocast_order, eager_binding_thread,
                ext_mutable_key, rotate_half_key, rope_sin_key, add_offers, mul_offers))
            return res;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
            && (eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
                || (eager_rocm_arithmetic() && rocm_rope_owners_match()
                    && Py_TYPE(other) == Py_TYPE(self)
                    && GET_INITED_FLAG(VarHolder, 1, self)
                    && GET_INITED_FLAG(VarHolder, 1, other)))) {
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
                if (accelerator_backend_id() == BackendId::Rocm) {
                    static PyObject* k_rot_stamp = PyUnicode_InternFromString("_jt_rotate_half_stamp");
                    static PyObject* k_sin_stamp = PyUnicode_InternFromString("_jt_rope_sin_stamp");
                    auto admitted = [](PyObject* obj) {
                        auto** dict = _PyObject_GetDictPtr(obj);
                        if (!dict || !*dict) return true;
                        PyObject* d = *dict;
                        const Py_ssize_t sz = PyDict_GET_SIZE(d);
                        if (sz == 0) return true;
                        Py_ssize_t allowed = 0;
                        if (PyDict_GetItem(d, rotate_half_key)) {
                            ++allowed;
                            if (k_rot_stamp && PyDict_GetItem(d, k_rot_stamp)) ++allowed;
                        }
                        if (PyDict_GetItem(d, rope_sin_key)) {
                            ++allowed;
                            if (k_sin_stamp && PyDict_GetItem(d, k_sin_stamp)) ++allowed;
                        }
                        return allowed == sz;
                    };
                    if (!admitted(self) || !admitted(other)) plain = false;
                    static unsigned int rocm_clean_ver = 0;
                    if (plain && !type_has_no_class_fusion_offers(Py_TYPE(self), rocm_clean_ver))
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
                            if (plain && self_has_dict && has_any_offer(self, add_offers, 2)) plain = false;
                            if (plain && other_has_dict && has_any_offer(other, add_offers, 2)) plain = false;
                        }
                    }
                    if (Code == B_MUL || Code == B_RMUL) {
                        if (dtype == ns_float32 && ((a->shape.size() == 3 && !a->is_contiguous())
                                || (b->shape.size() == 3 && !b->is_contiguous())))
                            plain = false;
                        if (PREDICT_BRANCH_NOT_TAKEN(plain && self_has_dict)
                                && has_any_offer(self, mul_offers, 5))
                            plain = false;
                        if (PREDICT_BRANCH_NOT_TAKEN(plain && other_has_dict)
                                && has_any_offer(other, mul_offers, 5))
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
                        PyObject* rot_obj = first;
                        PyObject* sin_obj = second;
                        PyObject* src = arithmetic_offer(first, rotate_half_key);
                        if (!src) {
                            src = arithmetic_offer(second, rotate_half_key);
                            rot_obj = second;
                            sin_obj = first;
                        }
                        if (src && is_var(src) && is_var(rot_obj) && is_var(sin_obj)) {
                            if (validate_rotate_half_producer(
                                    GET_RAW_PTR(VarHolder, rot_obj)->var,
                                    GET_RAW_PTR(VarHolder, src)->var,
                                    rot_obj, src, true, false)) {
                                if (!set_rope_sin_tags(result.obj, src, sin_obj, rot_obj))
                                    return nullptr;
                            }
                        }
                    }
                    return result.release();
                }
            } catch (const std::exception& error) {
                if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                return nullptr;
            }
        } else if (PyFloat_CheckExact(other) || PyLong_CheckExact(other)) {
#if defined(IS_CUDA) && !defined(IS_COREX)
            try {
                if (PyObject* res = cuda_arith::try_eager_scalar_binary(
                        self, other, Code, add_offers, mul_offers, ext_mutable_key))
                    return res;
                if (PyErr_Occurred()) return nullptr;
            } catch (const std::exception& error) {
                if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                return nullptr;
            }
#endif
        }
    } else if (!amp_reg
            && PyThreadState_GetID(PyThreadState_Get()) == eager_binding_thread
            && eager_autocast_order && PyList_GET_SIZE(eager_autocast_order) == 0
            && (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                || (eager_param_type && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_param_type)))
            && (Py_TYPE(other) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                || (eager_param_type && Py_TYPE(other) == reinterpret_cast<PyTypeObject*>(eager_param_type)))) {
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
                plain = !has_any_offer(self, add_offers, 2) && !has_any_offer(other, add_offers, 2);
            if (plain && (Code == B_MUL || Code == B_RMUL)) {
                if (dtype == ns_float32 && a->placement.device.backend == BackendId::Cuda
                        && ((a->shape.size() == 3 && !a->is_contiguous())
                            || (b->shape.size() == 3 && !b->is_contiguous())))
                    plain = false;
                plain = plain && !has_any_offer(self, mul_offers, 5)
                    && !has_any_offer(other, mul_offers, 5)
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
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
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
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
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
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    if (((n == 1 && !keywords) || (dim && PyLong_CheckExact(dim)))
            && (eager_cuda_arithmetic(PyTuple_GET_ITEM(state, 1),
                                      PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 3)))
                || (eager_rocm_arithmetic() && rocm_rope_owners_match()))) {
        PyObject* tensors = args[0];
        if (PyTuple_CheckExact(tensors) || PyList_CheckExact(tensors)) {
            auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 0));
            int overflow = 0;
            int64 axis = dim ? PyLong_AsLongLongAndOverflow(dim, &overflow) : 0;
            if (!overflow) {
                try {
                    GraphEntryScope entry{true};
                    const Py_ssize_t count = PySequence_Fast_GET_SIZE(tensors);
                    auto** items = PySequence_Fast_ITEMS(tensors);
                    const bool rocm = accelerator_backend_id() == BackendId::Rocm;
                    bool plain = count >= 2 && count <= 64
                        && (rocm ? (count == 2
                            && kernel_backend_has_no_candidates("tensor.cat_exclusive_cumprod", "rocm")
                            && !kernel_op_registered("tensor.setitem"))
                            : !kernel_op_registered("tensor.concat"));
                    for (Py_ssize_t i = 0; plain && i < count; ++i) {
                        if (Py_TYPE(items[i]) != type || !GET_INITED_FLAG(VarHolder, 1, items[i])
                                || (rocm && (type->tp_getattro != PyObject_GenericGetAttr
                                    || !rocm_cat_type_match(items[i])))) {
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
                        if (!rocm) {
                            PyObjHolder out(source ? eager_rotate_half(items[1], source.ptr)
                                                   : fast_cat(tensors, axis));
                            if (!out.obj || out.obj != Py_NotImplemented) return out.release();
                        } else if (owners_match(rocm_cat_checks) && concat_selector_unchanged()) {
                            auto* a = GET_RAW_PTR(VarHolder, items[0])->var;
                            auto* b = GET_RAW_PTR(VarHolder, items[1])->var;
                            if ((!a->is_finished() || !b->is_finished())
                                    && kernel_is_sole_provider("tensor.concat", "rocm",
                                        rocm_cat_provider, rocm_cat_supports, a->dtype())) {
                                PyObjHolder out;
                                if (source) {
                                    out.assign(eager_rotate_half(items[1], source.ptr));
                                    if (!out.obj) return nullptr;
                                    if (out.obj != Py_NotImplemented) return out.release();
                                }
                                out.assign(fast_cat(tensors, axis));
                                if (!out.obj) return nullptr;
                                if (out.obj != Py_NotImplemented && is_var(out.obj)) {
                                    if (!GET_RAW_PTR(VarHolder, out.obj)->var->is_stop_grad())
                                        GET_RAW_PTR(VarHolder, out.obj)->stop_grad();
                                    if ((axis == -1 || axis == 3)
                                            && GET_RAW_PTR(VarHolder, out.obj)->var->shape.size() == 4) {
                                        PyObjHolder original(rotate_half_source(items[0], items[1], 3));
                                        if (!original.obj) return nullptr;
                                        if (original.obj != Py_None
                                                && !set_rotate_half_tags(out.obj, original.obj, false))
                                            return nullptr;
                                    }
                                    return out.release();
                                }
                                if (out.obj != Py_NotImplemented) return out.release();
                            }
                        }
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}

bool graph_replay_stack_active() {
    if (!eager_graph_replay_state) return false;
    PyObject* stack = PyObject_GetAttr(eager_graph_replay_state, stack_attr_key);
    if (!stack) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            PyObjHolder empty_tuple(PyTuple_New(0));
            if (empty_tuple.obj) {
                if (PyObject_SetAttr(eager_graph_replay_state, stack_attr_key, empty_tuple.obj) < 0)
                    PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            return false;
        }
        PyErr_Clear();
        return true;
    }
    bool active = PyTuple_Check(stack) ? (PyTuple_GET_SIZE(stack) > 0) : (PyObject_IsTrue(stack) != 0);
    Py_DECREF(stack);
    return active;
}

PyObject* eager_copy_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    bool copy_args_ok = (n == 1 && !keywords) || (n == 2 && !keywords && PyBool_Check(args[1]));
    if (!copy_args_ok && n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1) {
        PyObject* kw = PyTuple_GET_ITEM(keywords, 0);
        if (PyUnicode_CheckExact(kw) && PyUnicode_CompareWithASCIIString(kw, "non_blocking") == 0
                && PyBool_Check(args[1]))
            copy_args_ok = true;
    }
#if !(defined(IS_ROCM) && !defined(IS_COREX))
    bool non_blocking = false;
#endif
    if (copy_args_ok && (n == 2 || (n == 1 && keywords))) {
        if (!PyBool_Check(args[1])) copy_args_ok = false;
#if !(defined(IS_ROCM) && !defined(IS_COREX))
        else non_blocking = (args[1] == Py_True);
#endif
    }
    if (copy_args_ok
            && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        try {
            GraphEntryScope entry{true};
#if defined(IS_ROCM) && !defined(IS_COREX)
            if (try_rocm_fresh_copy(self, args[0])) {
#else
            if (cuda_fast_copy_impl(self, args[0], non_blocking)) {
#endif
                Py_INCREF(self);
                return self;
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    PyObjHolder method(PyMethod_New(eager_copy_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

template <int OpCode, int FallbackSlot>
PyObject* eager_inplace_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        PyObject *other_obj = nullptr, *alpha_obj = nullptr;
        bool args_ok = false;
        if (n == 1 && !keywords) {
            other_obj = args[0];
            args_ok = true;
        } else if (OpCode == 0 || OpCode == 1) {
            if (n == 2 && !keywords) {
                other_obj = args[0]; alpha_obj = args[1]; args_ok = true;
            } else if (n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1
                    && PyTuple_GET_ITEM(keywords, 0) == alpha_kw_key) {
                other_obj = args[0]; alpha_obj = args[1]; args_ok = true;
            }
        }
        if (args_ok) {
            double alpha = 1.0;
            bool alpha_is_int = true, alpha_ok = true;
            int64_t alpha_i64 = 1;
            if (alpha_obj) {
                if (!PyBool_Check(alpha_obj) && PyLong_CheckExact(alpha_obj)) {
                    int ovf = 0;
                    long long v = PyLong_AsLongLongAndOverflow(alpha_obj, &ovf);
                    if (ovf != 0 || PyErr_Occurred()) { PyErr_Clear(); alpha_ok = false; }
                    else { alpha_i64 = static_cast<int64_t>(v); alpha = static_cast<double>(v); }
                } else if (PyFloat_CheckExact(alpha_obj)) {
                    alpha = PyFloat_AS_DOUBLE(alpha_obj);
                    alpha_is_int = false;
                } else {
                    alpha_ok = false;
                }
            }
            if (alpha_ok) {
                try {
                    GraphEntryScope entry{true};
                    if (cuda_fast_inplace_arith_impl(
                            self, other_obj, alpha, alpha_is_int, alpha_i64, OpCode)) {
                        Py_INCREF(self);
                        return self;
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
    PyObjHolder method(PyMethod_New(eager_inplace_fallback[FallbackSlot], self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_mean_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return call_method_fallback(eager_mean_fallback, self, args, n, keywords);
#if defined(IS_CUDA) && !defined(IS_COREX)
    try {
        if (PyObject* direct = cuda_arith::try_direct_reduce_method(
                self, args, n, keywords, true, eager_autocast_order, eager_binding_thread))
            return direct;
        if (PyErr_Occurred()) return nullptr;
        if (n == 0 && !keywords) {
            if (PyObject* affine = cuda_arith::try_pending_affine_mean(
                    self, eager_autocast_order, eager_binding_thread))
                return affine;
            if (PyErr_Occurred()) return nullptr;
        }
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* direct = acl_arith::try_direct_reduce_method(self, args, n, keywords, true, eager_autocast_order, eager_binding_thread))
            return direct;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    PyObjHolder method(PyMethod_New(eager_mean_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_sum_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return call_method_fallback(eager_sum_fallback, self, args, n, keywords);
#if defined(IS_CUDA) && !defined(IS_COREX)
    try {
        if (PyObject* direct = cuda_arith::try_direct_reduce_method(
                self, args, n, keywords, false, eager_autocast_order, eager_binding_thread))
            return direct;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* direct = acl_arith::try_direct_reduce_method(self, args, n, keywords, false, eager_autocast_order, eager_binding_thread))
            return direct;
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    PyObjHolder method(PyMethod_New(eager_sum_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

inline void try_install_named_reduce_descr(PyTypeObject* ttype, const char* attr,
                                           const char* expected_py_name,
                                           PyMethodDef* method_def,
                                           PyObject*& fallback_slot, bool& checked_flag) {
    if (checked_flag) return;
    PyObject* existing = PyDict_GetItemString(ttype->tp_dict, attr);
    if (!existing) return;
    if (Py_TYPE(existing) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == method_def) {
        checked_flag = true;
        return;
    }
    if (PyFunction_Check(existing)) {
        PyObject* fname = PyObject_GetAttrString(existing, "__name__");
        bool matches = fname && PyUnicode_CheckExact(fname)
            && strcmp(PyUnicode_AsUTF8(fname), expected_py_name) == 0;
        Py_XDECREF(fname);
        if (matches) {
            replace_reference(fallback_slot, existing);
            PyObjHolder descr(PyDescr_NewMethod(ttype, method_def));
            if (descr.obj && PyObject_SetAttrString(eager_tensor_type, attr, descr.obj) == 0)
                checked_flag = true;
            else
                PyErr_Clear();
        }
    }
}

inline void install_eager_mean_if_ready() {
    if (!eager_tensor_type) return;
    auto* ttype = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    if (!ttype->tp_dict) return;
    static PyMethodDef mean_method = {"mean", as_pycfunc(eager_mean_call), METH_FASTCALL | METH_KEYWORDS, nullptr};
    static PyMethodDef sum_method = {"sum", as_pycfunc(eager_sum_call), METH_FASTCALL | METH_KEYWORDS, nullptr};
    try_install_named_reduce_descr(ttype, "mean", "_method_mean", &mean_method, eager_mean_fallback, eager_mean_checked);
    try_install_named_reduce_descr(ttype, "sum", "_torch_var_sum", &sum_method, eager_sum_fallback, eager_sum_checked);
}

PyObject* eager_getitem_call(PyObject* self, PyObject* index) {
    if (!torch_dispatch_mode_active && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && eager_core_dict
            && PyDict_GetItem(eager_core_dict, fast_getitem_key) == eager_orig_fast_getitem) {
        try {
            GraphEntryScope entry{true};
            PyObject* fast = fast_getitem(self, index);
            if (fast != Py_NotImplemented) return fast;
            Py_DECREF(fast);
        } catch (const UserIndexError& error) {
            if (!PyErr_Occurred()) {
                string message = error.what();
                auto location = message.rfind(" (getitem_op.cc:");
                if (location != string::npos) message.resize(location);
                PyErr_SetString(PyExc_IndexError, message.c_str());
            }
            return nullptr;
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_CallFunctionObjArgs(eager_getitem_fallback, self, index, nullptr);
}

PyObject* eager_truediv_fallback[2] = {};

template <bool Reflected>
PyObject* eager_truediv_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!torch_dispatch_mode_active && n == 1 && !keywords) {
        try {
            if (PyObject* res = cuda_arith::try_eager_truediv(
                    self, args[0], Reflected, eager_autocast_order, eager_binding_thread))
                return res;
            if (PyErr_Occurred()) return nullptr;
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
#endif
    PyObject* fb = eager_truediv_fallback[Reflected ? 1 : 0];
    if (n == 1 && !keywords)
        return PyObject_CallFunctionObjArgs(fb, self, args[0], nullptr);
    PyObjHolder method(PyMethod_New(fb, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_setitem_fallback = nullptr;

PyObject* eager_setitem_call(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (n == 2 && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        try {
            if (!keep_graph && !graph_capture_active() && !state_capture_active()
                    && is_plain_frontend_var(args[1])) {
                async_exec_wait();
            }
            GraphEntryScope entry{true};
            if (cuda_fast_setitem_basic_impl(self, args[0], args[1]))
                Py_RETURN_NONE;
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    if (n == 2)
        return PyObject_CallFunctionObjArgs(eager_setitem_fallback, self, args[0], args[1], nullptr);
    PyObjHolder method(PyMethod_New(eager_setitem_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, static_cast<size_t>(n), nullptr);
}
#endif // PY_VERSION_HEX >= 0x03090000

} // namespace

#if PY_VERSION_HEX >= 0x03090000
namespace compat_fast_detail {
void maybe_install_eager_mean() {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked || !eager_sum_checked))
        install_eager_mean_if_ready();
}
} // namespace compat_fast_detail
#endif

void bind_eager_neox_rope(PyObject* provider, PyObject* supports, PyObject* source) {
    Py_INCREF(provider);
    Py_INCREF(supports);
    Py_INCREF(source);
    Py_XDECREF(eager_rope_provider);
    Py_XDECREF(eager_rope_supports);
    Py_XDECREF(eager_rope_source);
    eager_rope_provider = provider;
    eager_rope_supports = supports;
    eager_rope_source = source;
#if PY_VERSION_HEX >= 0x03090000
    if (supports == Py_None && PyTuple_CheckExact(source) && PyTuple_GET_SIZE(source) == 6) {
        for (int i : {1, 2}) {
            auto* checks = PyTuple_GET_ITEM(source, i);
            USER_CHECK(PyTuple_CheckExact(checks)) << "invalid RoPE owner checks";
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(checks); ++j) {
                auto* row = PyTuple_GET_ITEM(checks, j);
                USER_CHECK(PyTuple_CheckExact(row) && PyTuple_GET_SIZE(row) == 3
                    && PyDict_CheckExact(PyTuple_GET_ITEM(row, 0))) << "invalid RoPE owner";
            }
        }
        set_rocm_rope_checks(PyTuple_GET_ITEM(source, 1));
        replace_reference(rocm_cat_checks, PyTuple_GET_ITEM(source, 2));
        replace_reference(rocm_cat_provider, PyTuple_GET_ITEM(source, 3));
        replace_reference(rocm_cat_supports, PyTuple_GET_ITEM(source, 4));
        auto* slots = PyTuple_GET_ITEM(source, 5);
        USER_CHECK(PyTuple_CheckExact(slots)) << "invalid concat slots";
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(slots); ++i) {
            auto* slot = PyTuple_GET_ITEM(slots, i);
            USER_CHECK(PyTuple_CheckExact(slot) && PyTuple_GET_SIZE(slot) == 2
                && PyUnicode_CheckExact(PyTuple_GET_ITEM(slot, 0))) << "invalid concat slot";
        }
        replace_reference(rocm_cat_slots, slots);
        rocm_cat_type_version = 0;
        eager_rope_source = PyTuple_GET_ITEM(source, 0);
        Py_INCREF(eager_rope_source);
        Py_DECREF(source);
    }
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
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
        alpha_kw_key = PyUnicode_InternFromString("alpha");
        stack_attr_key = PyUnicode_InternFromString("stack");
        fast_getitem_key = PyUnicode_InternFromString("_fast_getitem");
        ext_mutable_key = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        rope_sin_key = PyUnicode_InternFromString(addition_keys[0]);
        rotate_half_key = PyUnicode_InternFromString("_jt_rotate_half_src");
        for (size_t i = 0; i < 2; ++i) add_offers[i] = PyUnicode_InternFromString(addition_keys[i]);
        for (size_t i = 0; i < 5; ++i) mul_offers[i] = PyUnicode_InternFromString(multiply_keys[i]);
    }
    eager_mean_checked = false;
    eager_sum_checked = false;
    replace_reference(eager_tensor_type, tensor_type);
    replace_reference(eager_autocast_order, autocast_order);
    eager_binding_thread = PyThreadState_GetID(PyThreadState_Get());
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    for (size_t i = 0; i < 6; ++i) {
        replace_reference(eager_binary_fallback[i], PyTuple_GET_ITEM(operators, i));
        PyObjHolder method(PyDescr_NewMethod(ttype, &methods[i]));
        if (PyObject_SetAttrString(tensor_type, methods[i].ml_name, method.obj) < 0)
            return nullptr;
    }
    auto install_slot_if_new = [&](PyMethodDef* def, PyObject*& fb_slot) -> bool {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, def->ml_name);
        if (!existing || (Py_TYPE(existing) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == def))
            return true;
        replace_reference(fb_slot, existing);
        PyObjHolder descr(PyDescr_NewMethod(ttype, def));
        return descr.obj && PyObject_SetAttrString(tensor_type, def->ml_name, descr.obj) >= 0;
    };
    if (ttype->tp_dict) {
        static PyMethodDef copy_method = {"copy_", as_pycfunc(eager_copy_call), METH_FASTCALL | METH_KEYWORDS, nullptr};
        PyObject* existing_copy = PyDict_GetItemString(ttype->tp_dict, "copy_");
        if (existing_copy && !(Py_TYPE(existing_copy) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_copy)->d_method == &copy_method)) {
            PyObjHolder gr_mod(PyImport_ImportModule("jittor._runtime.graph_replay"));
            if (gr_mod.obj) {
                PyObjHolder st(PyObject_GetAttrString(gr_mod.obj, "_capture_state"));
                if (st.obj) replace_reference(eager_graph_replay_state, st.obj);
                else PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            if (!install_slot_if_new(&copy_method, eager_copy_fallback)) return nullptr;
        }
        static PyMethodDef inplace_methods[9] = {
            {"add_",         as_pycfunc(eager_inplace_call<0, 0>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__iadd__",     as_pycfunc(eager_inplace_call<0, 1>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"sub_",         as_pycfunc(eager_inplace_call<1, 2>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__isub__",     as_pycfunc(eager_inplace_call<1, 3>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"mul_",         as_pycfunc(eager_inplace_call<2, 4>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"multiply_",    as_pycfunc(eager_inplace_call<2, 5>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__imul__",     as_pycfunc(eager_inplace_call<2, 6>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"div_",         as_pycfunc(eager_inplace_call<3, 7>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__itruediv__", as_pycfunc(eager_inplace_call<3, 8>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        };
        for (int i = 0; i < 9; ++i)
            if (!install_slot_if_new(&inplace_methods[i], eager_inplace_fallback[i])) return nullptr;

        static PyMethodDef getitem_method = {"__getitem__", as_pycfunc(eager_getitem_call), METH_O, nullptr};
        PyObject* existing_getitem = PyDict_GetItemString(ttype->tp_dict, "__getitem__");
        if (existing_getitem && !(Py_TYPE(existing_getitem) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_getitem)->d_method == &getitem_method)) {
            PyObjHolder core_mod(PyImport_ImportModule("jittor_core"));
            if (core_mod.obj) {
                PyObject* cdict = PyModule_GetDict(core_mod.obj);
                PyObject* orig_fg = cdict ? PyDict_GetItem(cdict, fast_getitem_key) : nullptr;
                if (cdict && orig_fg) {
                    replace_reference(eager_core_dict, cdict);
                    replace_reference(eager_orig_fast_getitem, orig_fg);
                    if (!install_slot_if_new(&getitem_method, eager_getitem_fallback)) return nullptr;
                }
            } else {
                PyErr_Clear();
            }
        }
        static PyMethodDef truediv_methods[2] = {
            {"__truediv__",  as_pycfunc(eager_truediv_call<false>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__rtruediv__", as_pycfunc(eager_truediv_call<true>),  METH_FASTCALL | METH_KEYWORDS, nullptr},
        };
        for (int i = 0; i < 2; ++i)
            if (!install_slot_if_new(&truediv_methods[i], eager_truediv_fallback[i])) return nullptr;

        static PyMethodDef setitem_method = {"__setitem__", as_pycfunc(eager_setitem_call), METH_FASTCALL, nullptr};
        if (!install_slot_if_new(&setitem_method, eager_setitem_fallback)) return nullptr;
    }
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

namespace {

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

inline bool is_plain_frontend_obj(PyObject* obj, PyObject* tensor_type, PyObject* param_type) {
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == reinterpret_cast<PyTypeObject*>(tensor_type)
        || (param_type && param_type != Py_None && tp == reinterpret_cast<PyTypeObject*>(param_type));
}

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

namespace {

enum FastViewSlot {
    FV_VIEW = 0, FV_RESHAPE = 1, FV_TRANSPOSE = 2, FV_PERMUTE = 3,
    FV_UNSQUEEZE = 4, FV_SQUEEZE = 5, FV_CONTIGUOUS = 6, FV_EXPAND = 7, FV_COUNT = 8
};

PyObject* fast_view_fallbacks[FV_COUNT] = {};
PyObject* fast_view_tensor_type = nullptr;
PyObject* fast_view_param_type = nullptr;
PyObject* fast_view_jt_dict = nullptr;
PyObject* fast_view_native_contiguous = nullptr;

inline bool native_contiguous_active() {
    static PyObject* key = PyUnicode_InternFromString("contiguous");
    return key && PyDict_GetItem(fast_view_jt_dict, key) == fast_view_native_contiguous;
}

inline PyObject* call_method_fallback(PyObject* fn, PyObject* self,
                                      PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
    PyObject* stack_buf[10];
    vector<PyObject*> heap_buf;
    PyObject** argv = stack_buf;
    if (total + 1 > 10) {
        heap_buf.resize(total + 1);
        argv = heap_buf.data();
    }
    argv[0] = self;
    for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
    return PyObject_Vectorcall(fn, argv, static_cast<size_t>(n + 1), kwnames);
}

inline bool is_fast_view_self(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    return tp == reinterpret_cast<PyTypeObject*>(fast_view_tensor_type)
        || (fast_view_param_type && tp == reinterpret_cast<PyTypeObject*>(fast_view_param_type));
}

template <int Slot>
PyObject* fast_tensor_view_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    try {
        if (!torch_dispatch_mode_active && !kwnames && is_fast_view_self(self)
                && !PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view())) {
            PyObject* out = nullptr;
            if (Slot == FV_VIEW || Slot == FV_RESHAPE) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_view_from_vec(
                        self, args, n, Slot == FV_RESHAPE,
                        Slot == FV_RESHAPE && native_contiguous_active());
                }
            } else if (Slot == FV_EXPAND) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_expand_from_vec(self, args, n);
                }
            } else if (Slot == FV_TRANSPOSE) {
                if (n == 2) {
                    int64 d0, d1;
                    if (exact_int(args[0], d0) && exact_int(args[1], d1)) {
                        GraphEntryScope entry{true};
                        out = compat_fast_detail::fast_transpose_two_ints(self, d0, d1);
                    } else {
                        PyErr_Clear();
                    }
                }
            } else if (Slot == FV_PERMUTE) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_permute_from_vec(self, args, n);
                }
            } else if (Slot == FV_UNSQUEEZE) {
                if (n == 1) {
                    int64 d;
                    if (exact_int(args[0], d)) {
                        GraphEntryScope entry{true};
                        out = compat_fast_detail::fast_unsqueeze_int(self, d);
                    } else {
                        PyErr_Clear();
                    }
                }
            } else if (Slot == FV_SQUEEZE) {
                if (n == 0 || n == 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_squeeze_opt(self, n == 1 ? args[0] : Py_None);
                }
            } else if (Slot == FV_CONTIGUOUS) {
                if (n == 0 && !has_blocking_torch_wrapper_state(self)) {
                    Var* v = GET_RAW_PTR(VarHolder, self)->var;
                    if (!v->has_dynamic_shape() && !v->has_unresolved_storage_layout()) {
                        if (v->is_contiguous()) {
                            Py_INCREF(self);
                            return self;
                        }
                        if (v->placement.explicit_backend
                                && (v->placement.device.backend == BackendId::Cpu
                                    || v->placement.device.backend == BackendId::Cuda)
                                && native_contiguous_active()) {
                            GraphEntryScope entry{true};
#if defined(IS_CUDA) && !defined(IS_COREX)
                            if (v->placement.device.backend == BackendId::Cuda) {
                                out = cuda_arith::try_strided_materialize(
                                    self, GET_RAW_PTR(VarHolder, self), v->shape);
                            }
#endif
                            if (!out && !PyErr_Occurred()) {
                                PyTensorFrontendScope frontend(
                                    reinterpret_cast<PyTypeObject*>(fast_view_tensor_type));
                                TensorPlacementScope place(v->placement);
                                out = to_py_object<VarHolder*>(
                                    new VarHolder(contiguous_storage(GET_RAW_PTR(VarHolder, self)->grad_input())));
                            }
                        }
                    }
                }
            }
            if (out || PyErr_Occurred()) return out;
        }
        return call_method_fallback(fast_view_fallbacks[Slot], self, args, n, kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in tensor view");
        return nullptr;
    }
}

static PyObject* kw_out = nullptr;
static PyObject* kw_min = nullptr;
static PyObject* kw_max = nullptr;
static PyObject* kw_min_v = nullptr;
static PyObject* kw_max_v = nullptr;
static PyObject* kw_dim = nullptr;
static PyObject* kw_axis = nullptr;

inline void ensure_op_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!kw_out)) {
        kw_out = PyUnicode_InternFromString("out");
        kw_min = PyUnicode_InternFromString("min");
        kw_max = PyUnicode_InternFromString("max");
        kw_min_v = PyUnicode_InternFromString("min_v");
        kw_max_v = PyUnicode_InternFromString("max_v");
        kw_dim = PyUnicode_InternFromString("dim");
        kw_axis = PyUnicode_InternFromString("axis");
    }
}

PyObject* fast_add_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        if (n == 2 && !kwnames) {
            PyObject* ttype = PyTuple_GET_ITEM(state, 1);
            PyObject* ptype = PyTuple_GET_ITEM(state, 2);
            PyObject* ac = PyTuple_GET_ITEM(state, 3);
            uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
            PyObject* res = compat_fast_detail::fast_binary_plain_op(
                args[0], args[1], 0, ttype, ptype, ac, tid);
            if (res || PyErr_Occurred()) return res;
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in add");
        return nullptr;
    }
}

PyObject* fast_clamp_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        PyObject* ac = PyTuple_GET_ITEM(state, 3);
        uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));

        if (n >= 1 && n <= 3
                && compat_fast_detail::is_plain_frontend_obj(args[0], ttype, ptype)
                && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                && PyList_GET_SIZE(ac) == 0) {
            PyObject* x_obj = args[0];
            bool has_min = (n >= 2), has_max = (n >= 3), kw_ok = true;
            PyObject* min_v = has_min ? args[1] : Py_None;
            PyObject* max_v = has_max ? args[2] : Py_None;
            if (kwnames) {
                ensure_op_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if (k == kw_min || k == kw_min_v) {
                        if (has_min) { kw_ok = false; break; }
                        has_min = true; min_v = v;
                    } else if (k == kw_max || k == kw_max_v) {
                        if (has_max) { kw_ok = false; break; }
                        has_max = true; max_v = v;
                    } else {
                        kw_ok = false; break;
                    }
                }
            }
            auto scalar_bound_ok = [](PyObject* obj, bool x_is_float) -> bool {
                if (obj == Py_None || PyLong_CheckExact(obj)) return true;
                return PyFloat_CheckExact(obj) && x_is_float;
            };
            if (kw_ok && (min_v != Py_None || max_v != Py_None)
                    && !has_blocking_torch_wrapper_state(x_obj)) {
                Var* xv = GET_RAW_PTR(VarHolder, x_obj)->var;
                NanoString dt = xv->dtype();
                bool is_fl = is_floating(dt);
                bool is_si = dt == ns_int8 || dt == ns_int16 || dt == ns_int32 || dt == ns_int64;
                if ((is_fl || is_si) && scalar_bound_ok(min_v, is_fl) && scalar_bound_ok(max_v, is_fl)) {
                    if (GET_RAW_PTR(VarHolder, x_obj)->get_requires_grad())
                        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
                    GraphEntryScope entry{true};
                    PyObject* res = fast_clamp(x_obj, min_v, max_v);
                    if (!res) return nullptr;
                    if (res != Py_NotImplemented) return res;
                    Py_DECREF(res);
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in clamp");
        return nullptr;
    }
}

PyObject* fast_where_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        if (n == 3 && !kwnames) {
            PyObject* ttype = PyTuple_GET_ITEM(state, 1);
            PyObject* ptype = PyTuple_GET_ITEM(state, 2);
            PyObject* ac = PyTuple_GET_ITEM(state, 3);
            uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
            PyObject *c_obj = args[0], *a_obj = args[1], *b_obj = args[2];
            if (!amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                    && PyList_GET_SIZE(ac) == 0
                    && compat_fast_detail::is_plain_frontend_obj(c_obj, ttype, ptype)
                    && compat_fast_detail::is_plain_frontend_obj(a_obj, ttype, ptype)
                    && compat_fast_detail::is_plain_frontend_obj(b_obj, ttype, ptype)
                    && !has_blocking_torch_wrapper_state(c_obj)
                    && !has_blocking_torch_wrapper_state(a_obj)
                    && !has_blocking_torch_wrapper_state(b_obj)) {
                if (runtime_flag_no_grad()
                        && (accelerator_backend_id() == BackendId::Cuda
                            || (runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl))) {
                    PyObject* eager = cuda_eager_where(c_obj, a_obj, b_obj);
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
                GraphEntryScope entry{true};
                auto* ch = GET_RAW_PTR(VarHolder, c_obj);
                auto* ah = GET_RAW_PTR(VarHolder, a_obj);
                auto* bh = GET_RAW_PTR(VarHolder, b_obj);
                if (PREDICT_BRANCH_NOT_TAKEN(ch->has_conj_in_view())) ch->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(ah->has_conj_in_view())) ah->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(bh->has_conj_in_view())) bh->refresh_conj_if_stale();
                Var *cv = ch->var, *av = ah->var, *bv = bh->var;
                if (cv->dtype() == ns_bool && av->dtype() == bv->dtype()
                        && cv->placement.explicit_backend && av->placement.explicit_backend
                        && bv->placement.explicit_backend
                        && cv->placement == av->placement && av->placement == bv->placement
                        && cv->device_id == av->device_id && av->device_id == bv->device_id
                        && (av->placement.device.backend == BackendId::Cuda
                            || av->placement.device.backend == BackendId::Cpu)) {
                    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
                    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(ttype));
                    TensorPlacementScope place(av->placement);
                    VarPtr out = make_ternary(ch->grad_input(), ah->grad_input(), bh->grad_input());
                    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in where");
        return nullptr;
    }
}

PyObject* fast_stack_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        PyObject* ac = PyTuple_GET_ITEM(state, 3);
        uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
        if (n >= 1 && n <= 2 && !amp_reg && !graph_capture_active()
                && PyThreadState_GetID(PyThreadState_Get()) == tid
                && PyList_GET_SIZE(ac) == 0) {
            PyObject* seq_obj = args[0];
            int64 dim = 0;
            bool has_dim = (n >= 2), has_out = false;
            bool ok = (PyTuple_CheckExact(seq_obj) || PyList_CheckExact(seq_obj));
            if (ok && n == 2 && !exact_int(args[1], dim)) { PyErr_Clear(); ok = false; }
            if (ok && kwnames) {
                ensure_op_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if ((k == kw_dim || k == kw_axis) && !has_dim) {
                        has_dim = true;
                        if (!exact_int(v, dim)) { PyErr_Clear(); ok = false; break; }
                    } else if (k == kw_out && !has_out && v == Py_None) {
                        has_out = true;
                    } else {
                        ok = false; break;
                    }
                }
            }
            if (ok) {
                Py_ssize_t count = PySequence_Fast_GET_SIZE(seq_obj);
                if (count >= 2 && count <= 32) {
                    PyObject** items = PySequence_Fast_ITEMS(seq_obj);
                    bool all_plain = true;
                    for (Py_ssize_t i = 0; i < count; ++i) {
                        if (!compat_fast_detail::is_plain_frontend_obj(items[i], ttype, ptype)
                                || has_blocking_torch_wrapper_state(items[i])) {
                            all_plain = false; break;
                        }
                    }
                    if (all_plain) {
                        for (Py_ssize_t i = 0; i < count; ++i) {
                            auto* ih = GET_RAW_PTR(VarHolder, items[i]);
                            if (PREDICT_BRANCH_NOT_TAKEN(ih->has_conj_in_view()))
                                ih->refresh_conj_if_stale();
                        }
                        Var* v0 = GET_RAW_PTR(VarHolder, items[0])->var;
                        int nd = static_cast<int>(v0->shape.size());
                        int64 d = dim < 0 ? dim + nd + 1 : dim;
#ifdef IS_ACL
                        if (d >= 0 && d <= nd && v0->num > 0
                                && !v0->has_dynamic_shape() && !v0->has_unresolved_storage_layout()
                                && runtime_flag_no_grad()
                                && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl) {
                            PyObject* eager = cuda_eager_stack(seq_obj, static_cast<int>(d));
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
#endif
#if defined(IS_CUDA) && !defined(IS_COREX)
                        if (d >= 0 && d <= nd && v0->num > 0
                                && !v0->has_dynamic_shape() && !v0->has_unresolved_storage_layout()
                                && v0->placement.explicit_backend
                                && v0->placement.device.backend == BackendId::Cuda) {
                            bool maybe_rope_tag = (count == 2 && d == nd && runtime_flag_no_grad()
                                && !v0->is_finished());
                            bool maybe_ssm = (count >= 4 && runtime_flag_no_grad()
                                && nd == 2 && !GET_RAW_PTR(VarHolder, items[count - 1])->var->is_finished());
                            if (!maybe_rope_tag && !maybe_ssm) {
                                bool compat = true;
                                for (Py_ssize_t i = 1; i < count; ++i) {
                                    Var* vi = GET_RAW_PTR(VarHolder, items[i])->var;
                                    if (vi->dtype() != v0->dtype() || vi->shape != v0->shape
                                            || vi->has_dynamic_shape() || vi->has_unresolved_storage_layout()
                                            || !vi->placement.explicit_backend
                                            || vi->placement != v0->placement
                                            || vi->device_id != v0->device_id) {
                                        compat = false; break;
                                    }
                                }
                                if (compat) {
                                    if (PyObject* res = cuda_arith::try_fast_stack_cuda(
                                            seq_obj, items, count, static_cast<int>(d), nd, ttype))
                                        return res;
                                    if (PyErr_Occurred()) return nullptr;
                                }
                            }
                        }
#endif
                    }
                }
            }
        }
#endif
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in stack");
        return nullptr;
    }
}

PyObject* make_op_cfunc(PyMethodDef* def, PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order) {
    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObjHolder tid_obj(PyLong_FromUnsignedLongLong(tid));
    PyObjHolder state(PyTuple_Pack(5, fallback, tensor_type,
        param_type ? param_type : Py_None, autocast_order, tid_obj.obj));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) {
        PyErr_Clear();
        owner = Py_None;
        Py_INCREF(owner);
    }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(def, state.obj, owner_hold.obj);
}

} // namespace

void install_fast_tensor_views(PyObject* tensor_type, PyObject* param_type,
                               PyObject* jt_dict, PyObject* native_contiguous) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type)) << "tensor_type must be a type";
    USER_CHECK(PyDict_Check(jt_dict)) << "jt_dict must be a dict";
    replace_reference(fast_view_jt_dict, jt_dict);
    replace_reference(fast_view_native_contiguous, native_contiguous);
    replace_reference(fast_view_tensor_type, tensor_type);
    replace_reference(fast_view_param_type, param_type == Py_None ? nullptr : param_type);
    replace_reference(eager_param_type, param_type == Py_None ? nullptr : param_type);
    static PyMethodDef view_defs[FV_COUNT] = {
        {"view",       as_pycfunc(fast_tensor_view_call<FV_VIEW>),       METH_FASTCALL | METH_KEYWORDS,
         "view($self, /, *shape)\n--\n\nReturns a new tensor with the same data as the self tensor but of a different shape."},
        {"reshape",    as_pycfunc(fast_tensor_view_call<FV_RESHAPE>),    METH_FASTCALL | METH_KEYWORDS,
         "reshape($self, /, *shape)\n--\n\nReturns a tensor with the same data and number of elements as self, with the specified shape."},
        {"transpose",  as_pycfunc(fast_tensor_view_call<FV_TRANSPOSE>),  METH_FASTCALL | METH_KEYWORDS,
         "transpose($self, /, dim0, dim1)\n--\n\nReturns a tensor that is a transposed version of self."},
        {"permute",    as_pycfunc(fast_tensor_view_call<FV_PERMUTE>),    METH_FASTCALL | METH_KEYWORDS,
         "permute($self, /, *dims)\n--\n\nReturns a view of the original tensor with its dimensions permuted."},
        {"unsqueeze",  as_pycfunc(fast_tensor_view_call<FV_UNSQUEEZE>),  METH_FASTCALL | METH_KEYWORDS,
         "unsqueeze($self, /, dim)\n--\n\nReturns a new tensor with a dimension of size one inserted at the specified position."},
        {"squeeze",    as_pycfunc(fast_tensor_view_call<FV_SQUEEZE>),    METH_FASTCALL | METH_KEYWORDS,
         "squeeze($self, /, dim=None)\n--\n\nReturns a tensor with all specified dimensions of input of size 1 removed."},
        {"contiguous", as_pycfunc(fast_tensor_view_call<FV_CONTIGUOUS>), METH_FASTCALL | METH_KEYWORDS,
         "contiguous($self, /, memory_format=None)\n--\n\nReturns a contiguous in memory tensor containing the same data as self tensor."},
        {"expand",     as_pycfunc(fast_tensor_view_call<FV_EXPAND>),     METH_FASTCALL | METH_KEYWORDS,
         "expand($self, /, *sizes)\n--\n\nReturns a new view of the self tensor with singleton dimensions expanded to a larger size."},
    };
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!ttype->tp_dict) return;
    for (int i = 0; i < FV_COUNT; ++i) {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, view_defs[i].ml_name);
        if (!existing) {
            PyObjHolder name_key(PyUnicode_FromString(view_defs[i].ml_name));
            if (name_key.obj) existing = _PyType_Lookup(ttype, name_key.obj);
        }
        if (existing && !(Py_TYPE(existing) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &view_defs[i])) {
            replace_reference(fast_view_fallbacks[i], existing);
            PyObjHolder descr(PyDescr_NewMethod(ttype, &view_defs[i]));
            if (!descr.obj || PyObject_SetAttrString(tensor_type, view_defs[i].ml_name, descr.obj) < 0)
                return;
        }
    }
#else
    (void)tensor_type; (void)param_type; (void)jt_dict; (void)native_contiguous;
#endif
}

PyObject* make_fast_add(PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"add", as_pycfunc(fast_add_call), METH_FASTCALL | METH_KEYWORDS,
        "add($self, /, input, other, *, alpha=1, out=None)\n--\n\nElementwise addition."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_clamp(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"clamp", as_pycfunc(fast_clamp_call), METH_FASTCALL | METH_KEYWORDS,
        "clamp($self, /, input, min=None, max=None, min_v=None, max_v=None)\n--\n\nClamp elements into [min, max]."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_where(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"where", as_pycfunc(fast_where_call), METH_FASTCALL | METH_KEYWORDS,
        "where($self, /, condition, input=None, other=None, *, out=None)\n--\n\nSelect elements by condition."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_stack(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"stack", as_pycfunc(fast_stack_call), METH_FASTCALL | METH_KEYWORDS,
        "stack($self, /, tensors, dim=0, *, axis=None, out=None)\n--\n\nConcatenate tensors along a new dimension."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

} // namespace jittor
