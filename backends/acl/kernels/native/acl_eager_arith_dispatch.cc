// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_acl_arith_decl.h"

#ifdef IS_ACL
#include "../../include/acl_runtime.h"
#include "bindings/pyjt/py_rope_provenance.h"

namespace jittor {
namespace acl_arith {

using namespace compat_fast_detail;

#if PY_VERSION_HEX >= 0x03090000
namespace {

enum BinaryCode { B_ADD = 0, B_RADD = 1, B_SUB = 2, B_RSUB = 3, B_MUL = 4, B_RMUL = 5 };

auto make_eager_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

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

inline bool type_has_no_class_offers(PyTypeObject* type, unsigned int& cached_version,
                                     PyObject* const* add_offers,
                                     PyObject* const* mul_offers,
                                     PyObject* rotate_half_key) {
    if (cached_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && cached_version == type->tp_version_tag)
        return true;
    for (int i = 0; i < 2; ++i)
        if (_PyType_Lookup(type, add_offers[i])) return false;
    for (int i = 0; i < 5; ++i)
        if (_PyType_Lookup(type, mul_offers[i])) return false;
    static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
    if (_PyType_Lookup(type, rotate_half_key) || _PyType_Lookup(type, nhwc_key))
        return false;
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        cached_version = type->tp_version_tag;
    return true;
}

bool acl_eager_rope_sole_ok() {
    if (!acl_dispatch_owners_unchanged()) return false;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "nn.neox_rope.inference", "acl",
            "jittor.backends.acl.kernels.neural", "neox_rope_acl");
        cached_epoch = cur_epoch;
    }
    return cached_sole;
}

bool acl_eager_concat_sole_ok() {
    if (!acl_dispatch_owners_unchanged()) return false;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "tensor.concat", "acl",
            "jittor.backends.acl.kernels.tensor", "concat")
            && kernel_backend_has_no_candidates("tensor.cat_exclusive_cumprod", "acl");
        cached_epoch = cur_epoch;
    }
    return cached_sole;
}

bool acl_pending_or_ready_placement_ok(const Var* v) {
    if (!v || v->is_meta || v->flag(VarFlags::_execution_failed)) return false;
    if (v->is_finished()) return acl_eager_var_placement_ok(v);
    if (v->placement.explicit_backend) {
        if (v->placement.device.backend != BackendId::Acl) return false;
        if (v->device_id >= 0 && v->placement.device.index >= 0
                && v->device_id != v->placement.device.index)
            return false;
        return true;
    }
    return runtime_use_cuda() && !frontend_placement_request().explicit_backend;
}

bool acl_shapes_broadcastable(const NanoVector& a, const NanoVector& b) {
    const int na = static_cast<int>(a.size()), nb = static_cast<int>(b.size());
    const int n = na < nb ? na : nb;
    for (int i = 1; i <= n; ++i) {
        const int64 da = a[na - i], db = b[nb - i];
        if (da != db && da != 1 && db != 1) return false;
    }
    return true;
}

bool can_eager_acl_rope_table_var(PyObject* obj, Var*& out_var, int& dev_id) {
    if (!is_plain_frontend_var(obj) || has_blocking_torch_wrapper_state(obj)) return false;
    Var* v = GET_RAW_PTR(VarHolder, obj)->var;
    if (!v || !v->is_finished() || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
            || v->storage_offset_bytes != 0 || v->num <= 0 || v->flag(VarFlags::_execution_failed))
        return false;
    const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
    if (d < 0 || d >= 64) return false;
    out_var = v;
    dev_id = d;
    return true;
}

PyObject* acl_plain_binary(PyObject* self, PyObject* other, int code,
                           PyObject* autocast_order, uint64 binding_thread,
                           PyObject* ext_mutable_key, PyObject* rotate_half_key,
                           PyObject* const* add_offers, PyObject* const* mul_offers) {
    if (accelerator_backend_id() != BackendId::Acl
            || !runtime_flag_no_grad() || keep_graph || amp_reg || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !autocast_order || PyList_GET_SIZE(autocast_order) != 0
            || PyThreadState_GetID(PyThreadState_Get()) != binding_thread
            || Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, other))
        return nullptr;
    for (auto* obj : {self, other}) {
        auto** dict = _PyObject_GetDictPtr(obj);
        if (dict && *dict && PyDict_GET_SIZE(*dict)
                && !(PyDict_GET_SIZE(*dict) == 1
                    && PyDict_GetItem(*dict, ext_mutable_key) == Py_True))
            return nullptr;
        if (has_blocking_torch_wrapper_state(obj)) return nullptr;
    }
    static unsigned int clean_version = 0;
    auto* type = Py_TYPE(self);
    if (!type_has_no_class_offers(type, clean_version, add_offers, mul_offers, rotate_half_key))
        return nullptr;
    GraphEntryScope entry{true};
    if (frontend_placement_request().explicit_backend) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, self)->var;
    Var* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!a || !b || !a->is_finished() || !b->is_finished()
            || !a->mem_ptr || !b->mem_ptr || a->is_meta || b->is_meta
            || a->flag(VarFlags::_execution_failed) || b->flag(VarFlags::_execution_failed)
            || !a->is_contiguous() || !b->is_contiguous()
            || a->num <= 0 || b->num <= 0 || a->shape.size() > 8 || b->shape.size() > 8)
        return nullptr;
    const auto eager_op = code < B_SUB ? FastBinaryOp::Add
        : code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;
    const bool paired = acl_eager_complex_binary(a->dtype(), b->dtype(), static_cast<int>(eager_op));
    const NanoString dt = paired ? ns_complex64 : a->dtype();
    if (!paired && (b->dtype() != dt
            || (dt != ns_float32 && dt != ns_float16
                && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16()))))
        return nullptr;
    if (!(a->shape == b->shape || (a->num == 1 && b->num == 1)))
        return nullptr;
    if (!acl_eager_var_placement_ok(a) || !acl_eager_var_placement_ok(b))
        return nullptr;
    const Device da = allocation_device(a->allocator);
    const Device db = allocation_device(b->allocator);
    if (da.index != db.index) return nullptr;
    const bool keep_implicit = !a->placement.explicit_backend && !b->placement.explicit_backend;
    if (code % 2) std::swap(a, b);
    const NanoVector& out_shape = (a->shape.size() >= b->shape.size()) ? a->shape : b->shape;
    VarPtr out;
    {
        FastEagerCudaScope scope(da.index, true);
        if (!scope.try_entry.owns) return nullptr;
        out = alloc_cuda_var(out_shape, dt, da.index, out_shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_binary", da.index, out->size);
        if (!acl_eager_binary(a, b, static_cast<int>(eager_op), out.ptr))
            return nullptr;
    }
    return make_py_var_typed(type, std::move(out), false);
}

PyObject* try_acl_eager_rope_add_pair(PyObject* product_obj, PyObject* sin_term_obj, PyObject* tag) {
    if (!PyTuple_CheckExact(tag) || PyTuple_GET_SIZE(tag) != 2) return nullptr;
    PyObject* src_obj = PyTuple_GET_ITEM(tag, 0);
    PyObject* sin_obj = PyTuple_GET_ITEM(tag, 1);
    Py_INCREF(src_obj); PyObjHolder hold_src(src_obj);
    Py_INCREF(sin_obj); PyObjHolder hold_sin(sin_obj);
    if (!is_exact_canonical_frontend_var(product_obj)
            || !is_exact_canonical_frontend_var(sin_term_obj)
            || !is_exact_canonical_frontend_var(src_obj)
            || !is_exact_canonical_frontend_var(sin_obj)
            || has_blocking_torch_wrapper_state(product_obj)
            || has_blocking_torch_wrapper_state(sin_term_obj)
            || !acl_eager_rope_sole_ok())
        return nullptr;
    PyObject* cos_raw = neox_rope_cosine(product_obj, src_obj);
    if (!cos_raw) return nullptr;
    PyObjHolder cos_hold(cos_raw);
    if (cos_raw == Py_None || !is_exact_canonical_frontend_var(cos_raw))
        return nullptr;
    Var *src_v = nullptr, *sin_v = nullptr, *cos_v = nullptr;
    int src_dev = -1, sin_dev = -1, cos_dev = -1;
    if (!can_eager_cuda_var(src_obj, src_v, src_dev, true)
            || !can_eager_acl_rope_table_var(sin_obj, sin_v, sin_dev)
            || !can_eager_acl_rope_table_var(cos_raw, cos_v, cos_dev)
            || src_dev != sin_dev || cos_dev != src_dev || src_dev < 0 || src_dev >= 64)
        return nullptr;
    Var* prod_v = GET_RAW_PTR(VarHolder, product_obj)->var;
    Var* st_v = GET_RAW_PTR(VarHolder, sin_term_obj)->var;
    if (!prod_v || !st_v || prod_v->is_finished() || st_v->is_finished()
            || prod_v->shape != src_v->shape || st_v->shape != src_v->shape)
        return nullptr;
    if (!validate_rope_sin_term(sin_term_obj, src_obj, sin_obj, true, false)
            || !acl_eager_var_placement_ok(src_v)
            || !acl_eager_var_placement_ok(cos_v)
            || !acl_eager_var_placement_ok(sin_v))
        return nullptr;
    const bool keep_implicit = !src_v->placement.explicit_backend
        && !cos_v->placement.explicit_backend && !sin_v->placement.explicit_backend;
    VarPtr out;
    {
        FastEagerCudaScope scope(src_dev, true);
        if (!scope.try_entry.owns) return nullptr;
        out = alloc_cuda_var(src_v->shape, src_v->dtype(), src_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_rope", src_dev, out->size);
        if (!acl_eager_rope(src_v, cos_v, sin_v, out.ptr))
            return nullptr;
    }
    return wrap_like(src_obj, new VarHolder(std::move(out)));
}

PyObject* acl_eager_rope_binary(PyObject* self, PyObject* other, PyObject* rope_sin_key) {
    if (accelerator_backend_id() != BackendId::Acl
            || !runtime_flag_no_grad() || !acl_eager_autocast_clear()
            || keep_graph || amp_reg || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0 || !rope_sin_key)
        return nullptr;
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, other))
        return nullptr;
    if (PyObject* raw_tag = arithmetic_offer(other, rope_sin_key)) {
        Py_INCREF(raw_tag); PyObjHolder hold_tag(raw_tag);
        if (PyObject* res = try_acl_eager_rope_add_pair(self, other, hold_tag.obj))
            return res;
        if (PyErr_Occurred()) return nullptr;
    }
    if (PyObject* raw_tag = arithmetic_offer(self, rope_sin_key)) {
        Py_INCREF(raw_tag); PyObjHolder hold_tag(raw_tag);
        if (PyObject* res = try_acl_eager_rope_add_pair(other, self, hold_tag.obj))
            return res;
        if (PyErr_Occurred()) return nullptr;
    }
    return nullptr;
}

PyObject* acl_lazy_rope_mul(PyObject* self, PyObject* other, int code,
                            PyObject* ext_mutable_key, PyObject* rotate_half_key,
                            PyObject* rope_sin_key,
                            PyObject* const* add_offers, PyObject* const* mul_offers) {
    if (accelerator_backend_id() != BackendId::Acl || !runtime_use_cuda()
            || !runtime_flag_no_grad() || !acl_eager_autocast_clear()
            || keep_graph || amp_reg || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !rotate_half_key || !rope_sin_key)
        return nullptr;
    auto* type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    if (Py_TYPE(self) != type || Py_TYPE(other) != type
            || type->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, other)
            || has_blocking_torch_wrapper_state(self) || has_blocking_torch_wrapper_state(other))
        return nullptr;
    static unsigned int clean_version = 0;
    if (!type_has_no_class_offers(type, clean_version, add_offers, mul_offers, rotate_half_key))
        return nullptr;
    PyObject* rotate_half_stamp_key = k_rotate_half_stamp();
    auto dict_allowed = [&](PyObject* obj, PyObject*& rot_src) -> bool {
        rot_src = nullptr;
        auto** dp = _PyObject_GetDictPtr(obj);
        if (!dp || !*dp) return true;
        PyObject* d = *dp;
        const Py_ssize_t sz = PyDict_GET_SIZE(d);
        if (sz == 0) return true;
        Py_ssize_t allowed = 0;
        if (ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) == Py_True) ++allowed;
        if (PyObject* rs = PyDict_GetItem(d, rotate_half_key)) {
            rot_src = rs;
            ++allowed;
            if (rotate_half_stamp_key && PyDict_GetItem(d, rotate_half_stamp_key)) ++allowed;
        }
        return allowed == sz;
    };
    PyObject *rot_self = nullptr, *rot_other = nullptr;
    if (!dict_allowed(self, rot_self) || !dict_allowed(other, rot_other) || (rot_self && rot_other))
        return nullptr;
    const bool has_rot = (rot_self != nullptr || rot_other != nullptr);
    PyObjHolder hold_rot_src;
    if (has_rot) {
        PyObject* raw_src = rot_self ? rot_self : rot_other;
        Py_INCREF(raw_src);
        hold_rot_src.assign(raw_src);
    }
    GraphEntryScope entry{true};
    if (frontend_placement_request().explicit_backend) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, self)->var;
    Var* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!a || !b || a->num <= 0 || b->num <= 0) return nullptr;
    const NanoString dt = a->dtype();
    if (b->dtype() != dt
            || (dt != ns_float32 && dt != ns_float16
                && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16())))
        return nullptr;
    const size_t na = a->shape.size(), nb = b->shape.size();
    if (na < 1 || na > 4 || nb < 1 || nb > 4 || (na != 4 && nb != 4)) return nullptr;
    if (!has_rot && (!a->is_finished() || !b->is_finished() || a->shape == b->shape)) return nullptr;
    if (dt == ns_float32 && ((na == 3 && !a->is_contiguous()) || (nb == 3 && !b->is_contiguous())))
        return nullptr;
    if (!acl_pending_or_ready_placement_ok(a) || !acl_pending_or_ready_placement_ok(b)
            || a->placement != b->placement)
        return nullptr;
    auto eff_dev = [](const Var* v) -> int {
        if (v->is_finished() && v->allocator) return allocation_device(v->allocator).index;
        if (v->placement.explicit_backend && v->placement.device.index >= 0)
            return v->placement.device.index;
        return v->device_id >= 0 ? v->device_id : current_device();
    };
    if (eff_dev(a) != eff_dev(b) || !acl_shapes_broadcastable(a->shape, b->shape))
        return nullptr;
    Var* lhs = (code % 2) ? b : a;
    Var* rhs = (code % 2) ? a : b;
    TensorPlacementScope placement_scope(a->placement);
    FrontendPrecisionGuard precision_scope(type);
    PyObjHolder result(make_py_var_typed(type, make_eager_binary(lhs, rhs, ns_multiply), true));
    if (!result.obj) return nullptr;
    if (has_rot) {
        PyObject* rot_obj = rot_self ? self : other;
        PyObject* factor = rot_self ? other : self;
        Var* rot_v = rot_self ? a : b;
        if (is_exact_canonical_frontend_var(hold_rot_src.obj)
                && validate_rotate_half_producer(
                    rot_v, GET_RAW_PTR(VarHolder, hold_rot_src.obj)->var,
                    rot_obj, hold_rot_src.obj, true, false)) {
            if (!set_rope_sin_tags(result.obj, hold_rot_src.obj, factor, rot_obj))
                return nullptr;
        }
    }
    return result.release();
}

bool parse_acl_reduce_args(PyObject* const* args, Py_ssize_t n, PyObject* keywords,
                           bool& has_dim, int64& dim_val, bool& keepdim) {
    has_dim = false; dim_val = 0; keepdim = false;
    bool has_keepdim = false;
    if (n > 2) return false;
    if (n >= 1 && args[0] != Py_None) {
        if (!PyLong_CheckExact(args[0]) || PyBool_Check(args[0])) return false;
        int overflow = 0;
        dim_val = PyLong_AsLongLongAndOverflow(args[0], &overflow);
        if (overflow || (dim_val == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
        has_dim = true;
    }
    if (n == 2) {
        if (!PyBool_Check(args[1])) return false;
        keepdim = (args[1] == Py_True);
        has_keepdim = true;
    }
    if (keywords) {
        static PyObject* k_dim = PyUnicode_InternFromString("dim");
        static PyObject* k_keepdim = PyUnicode_InternFromString("keepdim");
        for (Py_ssize_t i = 0, nkw = PyTuple_GET_SIZE(keywords); i < nkw; ++i) {
            PyObject* k = PyTuple_GET_ITEM(keywords, i);
            PyObject* v = args[n + i];
            if (k == k_dim) {
                if (n >= 1) return false;
                if (v != Py_None) {
                    if (!PyLong_CheckExact(v) || PyBool_Check(v)) return false;
                    int overflow = 0;
                    dim_val = PyLong_AsLongLongAndOverflow(v, &overflow);
                    if (overflow || (dim_val == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
                    has_dim = true;
                }
            } else if (k == k_keepdim) {
                if (has_keepdim || !PyBool_Check(v)) return false;
                keepdim = (v == Py_True);
                has_keepdim = true;
            } else {
                return false;
            }
        }
    }
    return true;
}

} // namespace

PyObject* try_eager_binary(PyObject* self, PyObject* other, int code,
                           PyObject* autocast_order, uint64 binding_thread,
                           PyObject* ext_mutable_key, PyObject* rotate_half_key,
                           PyObject* rope_sin_key,
                           PyObject* const* add_offers, PyObject* const* mul_offers) {
    if (PyObject* res = acl_plain_binary(self, other, code, autocast_order, binding_thread,
                                         ext_mutable_key, rotate_half_key, add_offers, mul_offers))
        return res;
    if (PyErr_Occurred()) return nullptr;
    if (code == B_ADD || code == B_RADD) {
        if (PyObject* res = acl_eager_rope_binary(self, other, rope_sin_key))
            return res;
        if (PyErr_Occurred()) return nullptr;
    }
    if (code == B_MUL || code == B_RMUL) {
        if (PyObject* res = acl_lazy_rope_mul(self, other, code, ext_mutable_key,
                                              rotate_half_key, rope_sin_key, add_offers, mul_offers))
            return res;
        if (PyErr_Occurred()) return nullptr;
    }
    return nullptr;
}

PyObject* try_direct_reduce_method(PyObject* self, PyObject* const* args, Py_ssize_t n,
                                   PyObject* keywords, bool is_mean,
                                   PyObject* autocast_order, uint64 binding_thread) {
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || PyThreadState_GetID(PyThreadState_Get()) != binding_thread
            || !autocast_order || PyList_GET_SIZE(autocast_order) != 0
            || !runtime_flag_no_grad() || amp_reg || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Acl)
        return nullptr;
    bool has_dim = false, keepdim = false;
    int64 dim_val = 0;
    if (!parse_acl_reduce_args(args, n, keywords, has_dim, dim_val, keepdim)) return nullptr;
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        static PyObject* k_disp = PyUnicode_InternFromString("_jt_op_dispatch");
        PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
        if ((fc && fc != Py_False) || PyDict_GetItem(*dict_ptr, k_disp) != nullptr)
            return nullptr;
    }
    if (has_blocking_torch_wrapper_state(self)) return nullptr;
    GraphEntryScope graph_entry{true};
    VarHolder* vh = GET_RAW_PTR(VarHolder, self);
    Var* v = vh ? vh->var : nullptr;
    if (!v || !v->is_finished() || !v->mem_ptr || v->num <= 0 || v->is_meta
            || v->flag(VarFlags::_execution_failed) || !acl_eager_var_placement_ok(v))
        return nullptr;
    const Device dev = allocation_device(v->allocator);
    const bool keep_implicit = !v->placement.explicit_backend;
    const NanoString dt = v->dtype();
    if (dt != ns_float32 && dt != ns_float16
            && !(dt == ns_complex64 && !is_mean)
            && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
        return nullptr;
    const int nd = static_cast<int>(v->shape.size());
    if (nd < 1 || nd > 8) return nullptr;
    if (!v->is_contiguous()) {
        if (v->storage_span_bytes() <= 0) return nullptr;
        for (int i = 0; i < nd; ++i)
            if (v->storage_stride(i) < 0) return nullptr;
    }
    std::vector<int64_t> dims;
    NanoVector out_shape;
    if (has_dim) {
        int64 d = dim_val < 0 ? dim_val + nd : dim_val;
        if (d < 0 || d >= nd) return nullptr;
        dims.push_back(static_cast<int64_t>(d));
        for (int i = 0; i < nd; ++i) {
            if (i == d) { if (keepdim) out_shape.push_back(1); }
            else out_shape.push_back(v->shape[i]);
        }
    } else {
        dims.reserve(static_cast<size_t>(nd));
        for (int i = 0; i < nd; ++i) {
            dims.push_back(static_cast<int64_t>(i));
            if (keepdim) out_shape.push_back(1);
        }
    }
    VarPtr out;
    {
        FastEagerCudaScope scope(dev.index, true);
        if (!scope.try_entry.owns) return nullptr;
        out = alloc_cuda_var(out_shape, dt, dev.index, out_shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace(is_mean ? "acl_eager_mean" : "acl_eager_sum", dev.index, out->size);
        if (!acl_eager_reduce(v, dims, keepdim, is_mean, out.ptr))
            return nullptr;
    }
    return wrap_like(self, new VarHolder(std::move(out)));
}

PyObject* try_eager_cat(PyObject* state, PyObject* const* args, Py_ssize_t n,
                        PyObject* keywords, PyObject* dim, PyObject* rotate_half_key) {
    if (!(((n == 1 && !keywords) || (dim && PyLong_CheckExact(dim)))
            && runtime_flag_no_grad() && !amp_reg && !save_mem && !profiler_enable
            && !step_trace_active() && runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Acl
            && PyThreadState_GetID(PyThreadState_Get()) == PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 3))
            && PyList_GET_SIZE(PyTuple_GET_ITEM(state, 1)) == 0))
        return nullptr;
    PyObject* tensors = args[0];
    if (!PyTuple_CheckExact(tensors) && !PyList_CheckExact(tensors)) return nullptr;
    int overflow = 0;
    int64 axis = dim ? PyLong_AsLongLongAndOverflow(dim, &overflow) : 0;
    const Py_ssize_t count = !overflow ? PySequence_Fast_GET_SIZE(tensors) : 0;
    if (count < 2 || count > 32) return nullptr;
    PyObject** items = PySequence_Fast_ITEMS(tensors);
    Var* v0 = nullptr;
    int dev_id = -1;
    if (can_eager_cuda_var(items[0], v0, dev_id)
            && acl_eager_var_placement_ok(v0)
            && (!v0->dtype().is_complex() || (v0->dtype() == ns_complex64 && acl_eager_concat_sole_ok()))) {
        int nd = static_cast<int>(v0->shape.size());
        int64 d = axis < 0 ? axis + nd : axis;
        if (nd >= 1 && nd <= 8 && d >= 0 && d < nd) {
            std::vector<Var*> vars;
            vars.reserve(static_cast<size_t>(count));
            vars.push_back(v0);
            int64 cat_dim_sum = v0->shape[d];
            int64 total_bytes = v0->size;
            bool all_ok = true;
            for (Py_ssize_t i = 1; i < count && all_ok; ++i) {
                Var* vi = nullptr;
                int dev_i = -1;
                if (!can_eager_cuda_var(items[i], vi, dev_i) || dev_i != dev_id
                        || vi->dtype() != v0->dtype()
                        || static_cast<int>(vi->shape.size()) != nd
                        || !acl_eager_var_placement_ok(vi)
                        || vi->size > INT64_MAX - total_bytes) {
                    all_ok = false;
                    break;
                }
                for (int k = 0; k < nd; ++k)
                    if (k != d && vi->shape[k] != v0->shape[k]) { all_ok = false; break; }
                if (all_ok) {
                    cat_dim_sum += vi->shape[d];
                    total_bytes += vi->size;
                    vars.push_back(vi);
                }
            }
            if (all_ok) {
                NanoVector out_shape;
                for (int k = 0; k < nd; ++k)
                    out_shape.push_back_check_overflow(k == d ? cat_dim_sum : v0->shape[k]);
                VarPtr out;
                bool launched = false;
                {
                    FastEagerCudaScope scope(dev_id, true);
                    if (scope.try_entry.owns) {
                        out = alloc_cuda_var(out_shape, v0->dtype(), dev_id, false);
                        launched = acl_eager_cat(vars, static_cast<int>(d), out.ptr);
                    }
                }
                if (launched) return wrap_like(items[0], new VarHolder(std::move(out)));
            }
        }
    } else if (count == 2 && (axis == -1 || axis == 3)
            && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && acl_eager_autocast_clear()
            && !frontend_placement_request().explicit_backend
            && rotate_half_key && concat_selector_unchanged()
            && acl_eager_concat_sole_ok() && acl_eager_rope_sole_ok()) {
        auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 0));
        if (Py_TYPE(items[0]) == type && Py_TYPE(items[1]) == type
                && type->tp_getattro == PyObject_GenericGetAttr
                && GET_INITED_FLAG(VarHolder, 1, items[0])
                && GET_INITED_FLAG(VarHolder, 1, items[1])
                && !has_blocking_torch_wrapper_state(items[0])
                && !has_blocking_torch_wrapper_state(items[1])) {
            GraphEntryScope entry{true};
            Var* neg_v = GET_RAW_PTR(VarHolder, items[0])->var;
            Var* pos_v = GET_RAW_PTR(VarHolder, items[1])->var;
            if (neg_v && pos_v && !neg_v->is_finished()
                    && neg_v->shape.size() == 4 && pos_v->shape.size() == 4
                    && neg_v->shape == pos_v->shape && neg_v->num > 0
                    && neg_v->dtype() == pos_v->dtype()
                    && (neg_v->dtype() == ns_float32 || neg_v->dtype() == ns_float16
                        || (neg_v->dtype() == ns_bfloat16 && acl_soc_supports_bfloat16()))
                    && acl_pending_or_ready_placement_ok(neg_v)
                    && acl_pending_or_ready_placement_ok(pos_v)
                    && neg_v->placement == pos_v->placement
                    && can_read_original_storage(neg_v)
                    && can_read_original_storage(pos_v)) {
                VarPtr source = matching_rotate_half_source_owned(neg_v, pos_v, 3);
                if (source && source->dtype() == neg_v->dtype()
                        && acl_pending_or_ready_placement_ok(source.ptr)
                        && source->placement == pos_v->placement) {
                    PyObjHolder original;
                    {
                        PyTensorFrontendScope scope(items[1]);
                        original.assign(to_py_object<VarHolder*>(new VarHolder(std::move(source))));
                    }
                    if (!original.obj) return nullptr;
                    static auto make_mapped_concat =
                        op_constructor<VarPtr, vector<Var*>&&, int>("mapped_concat");
                    TensorPlacementScope placement_scope(pos_v->placement);
                    FrontendPrecisionGuard precision_scope(type);
                    PyObjHolder out(make_py_var_typed(type, make_mapped_concat({neg_v, pos_v}, 3), true));
                    if (!out.obj || !set_rotate_half_tags(out.obj, original.obj, false))
                        return nullptr;
                    return out.release();
                }
            }
        }
    }
    return nullptr;
}
#endif // PY_VERSION_HEX >= 0x03090000

PyObject* try_fast_contiguous(PyObject* self, Var* v, PyObject* tensor_type) {
    auto* out_type = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!v || accelerator_backend_id() != BackendId::Acl
#if PY_VERSION_HEX >= 0x03090000
            || (out_type != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                && out_type != &PyjtVarHolder.ht_type)
#else
            || out_type != &PyjtVarHolder.ht_type
#endif
            || v->is_contiguous()
            || !runtime_flag_no_grad() || keep_graph || amp_reg || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_exact_canonical_frontend_var(self)
            || has_blocking_torch_wrapper_state(self)
            || !v->is_finished() || v->is_meta || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
            || v->num <= 0 || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
            || (v->dtype().is_complex() && (v->dtype() != ns_complex64
                || v->shape.size() > 8 || v->has_unresolved_storage_layout()))
            || !acl_eager_var_placement_ok(v))
        return nullptr;
    const int dev_id = allocation_device(v->allocator).index;
    if (dev_id < 0 || dev_id >= 64) return nullptr;
    const bool keep_implicit = !v->placement.explicit_backend;
    VarPtr out;
    bool launched = false;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (scope.try_entry.owns) {
            out = alloc_cuda_var(v->shape, v->dtype(), dev_id, v->shape.size() == 0);
            if (keep_implicit) out->placement = TensorPlacement{};
            StepTraceDirectOpScope trace("acl_eager_contiguous", dev_id, out->size);
            launched = acl_eager_contiguous(v, out.ptr);
        }
    }
    if (!launched) return nullptr;
    return make_py_var_typed(out_type, std::move(out), false);
}

} // namespace acl_arith
} // namespace jittor

#endif // IS_ACL
