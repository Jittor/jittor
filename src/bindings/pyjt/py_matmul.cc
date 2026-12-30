#include "bindings/pyjt/py_matmul.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/var_holder.h"
#include "ops/op_register.h"
#include "ops/backend_dispatch.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "type/nano_string.h"

namespace jittor {

DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
auto make_cublas_batched_matmul =
    op_constructor<VarPtr, Var*, Var*, bool, bool, float>("cublas_batched_matmul");

struct MatmulPrecisionScope {
    int saved = amp_reg;
    explicit MatmulPrecisionScope(bool half_operands) {
        // Half operands keep their result dtype while the generic reduction
        // accumulates in float32, as in matrix._contraction_scope.
        if (half_operands) amp_reg &= ~(amp_prefer16 | amp_prefer_bfloat16);
        amp_reg |= amp_keep_reduce;
    }
    ~MatmulPrecisionScope() { amp_reg = saved; }
};
} // namespace

PyObject* matmul_contraction_call(PyObject* body, PyObject* fallback,
                                PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)) {
        return PyObject_CallFunctionObjArgs(fallback, a, b, nullptr);
    }
    Var* av = GET_RAW_PTR(VarHolder, a)->var;
    Var* bv = GET_RAW_PTR(VarHolder, b)->var;
    const auto& as = av->shape;
    const auto& bs = bv->shape;
    bool valid = as.size() >= 2 && as.size() == bs.size()
        && as[as.size()-1] == bs[bs.size()-2];
    if (valid) for (uint i = 0; i + 2 < as.size(); ++i) {
        if (as[i] != bs[i] && as[i] != 1 && bs[i] != 1) {
            valid = false;
            break;
        }
    }
    if (!valid)
        return PyObject_CallFunctionObjArgs(fallback, a, b, nullptr);
    auto ad = av->dtype(), bd = bv->dtype();
    MatmulPrecisionScope scope((ad == ns_float16 || ad == ns_bfloat16)
                               && (bd == ns_float16 || bd == ns_bfloat16));
    // RAII also restores the caller's flags when a provider raises or makes
    // a nested matrix product. No result or execution graph is retained.
    return PyObject_CallFunctionObjArgs(body, a, b, nullptr);
}

PyObject* cublas_matmul_matching_batch(PyObject* a, PyObject* b,
                                      bool trans_a, bool trans_b, float alpha) {
    if (!runtime_flag_no_grad() || accelerator_backend_id() != BackendId::Cuda
            || !has_op("cublas_batched_matmul")
            || !PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    const auto& as = left->var->shape;
    const auto& bs = right->var->shape;
    if (as.size() < 3 || as.size() != bs.size() || left->var->num < 0 || right->var->num < 0)
        Py_RETURN_NONE;
    for (uint i = 0; i + 2 < as.size(); ++i)
        if (as[i] != bs[i]) Py_RETURN_NONE;
    PyObject* values[] = {a, b};
    PyTensorFrontendScope scope(nullptr, values, 2);
    auto* av = left->grad_input();
    auto* bv = right->grad_input();
    return to_py_object<VarHolder*>(
        new VarHolder(make_cublas_batched_matmul(av, bv, trans_a, trans_b, alpha)));
}

PyObject* cublas_matmul_frontend(PyObject* a, PyObject* b,
                                PyObject* tensor_type, PyObject* provider) {
    if (!runtime_flag_no_grad() || amp_reg || graph_capture_active()
            || reinterpret_cast<PyObject*>(Py_TYPE(a)) != tensor_type
            || reinterpret_cast<PyObject*>(Py_TYPE(b)) != tensor_type
            || !PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || accelerator_backend_id() != BackendId::Cuda
            || !has_op("cublas_batched_matmul"))
        Py_RETURN_NONE;
    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    Var* av = left->var;
    Var* bv = right->var;
    if (av->dtype() != ns_float32 || bv->dtype() != ns_float32
            || !av->placement.explicit_backend || av->placement.device.backend != BackendId::Cuda
            || av->placement != bv->placement || av->num <= 0 || bv->num <= 0)
        Py_RETURN_NONE;
    const auto& as = av->shape;
    const auto& bs = bv->shape;
    const auto rank = as.size();
    if (rank < 3 || rank != bs.size() || as[rank - 1] != bs[rank - 2]) Py_RETURN_NONE;
    for (int i = 0; i + 2 < rank; ++i)
        if (as[i] != bs[i]) Py_RETURN_NONE;
    if (!kernel_selects_cublas("batched_matmul", provider, ns_float32)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }

    // Preserve the standard relay's interpretation of last-two-axis views
    // and the frontend's precision and result type.
    PyTensorFrontendScope frontend(Py_TYPE(a));
    MatmulPrecisionScope precision(false);
    if (auto product = try_masked_attention_value(av, bv))
        return to_py_object<VarHolder*>(new VarHolder(move(product)));
    unique_ptr<VarHolder> a_base, b_base;
    if (left->is_last2_transpose_view()) a_base.reset(left->transpose_view_base());
    if (right->is_last2_transpose_view()) b_base.reset(right->transpose_view_base());
    av = (a_base ? a_base.get() : left)->grad_input();
    bv = (b_base ? b_base.get() : right)->grad_input();
    return to_py_object<VarHolder*>(new VarHolder(
        make_cublas_batched_matmul(av, bv, bool(a_base), bool(b_base), 1.0f)));
}

// ============================================================================
// Unified C++ fast dispatch for torch.matmul, torch.bmm, Tensor.__matmul__,
// and F.linear (2D/3D/4D+, fp32/fp16/bf16, BOTH no_grad & grad).
// ============================================================================
namespace compat_fast_detail {

static auto make_cublas_mm =
    op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
static auto make_mm_binary =
    op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_mm_unary =
    op_constructor<VarPtr, Var*, NanoString>("unary");

thread_local int g_tf_disabled_depth = 0;

enum class ParamClass : uint8_t {
    NotParamSubclass = 0, // Not a subtype of param_type
    PlainDisabled = 1,    // Statically verified: no __torch_dispatch__, __torch_function__ disabled (or exact param_type)
    ActiveTFOnly = 2,     // Statically verified: no __torch_dispatch__, active static __torch_function__ (tp != param_type)
    NeedsPython = 3,      // Has __torch_dispatch__, dynamic descriptor, or custom metaclass -> defer without __get__ in C++
};

struct ParamSubclassCacheEntry {
    PyTypeObject* tp = nullptr;
    PyTypeObject* meta = nullptr;
    unsigned int version_tag = 0;
    unsigned int meta_version_tag = 0;
    ParamClass cls = ParamClass::NotParamSubclass;
    bool tf_is_wrapped = false;
    bool td_is_wrapped = false;
};

inline bool valid_type_version(PyTypeObject* tp, unsigned int& tag_out) {
    if (!tp || !PyType_HasFeature(tp, Py_TPFLAGS_VALID_VERSION_TAG)) return false;
    unsigned int ver = tp->tp_version_tag;
    if (ver == 0) return false;
    tag_out = ver;
    return true;
}

// Resolve the canonical torch._C._disabled_torch_function_impl sentinel by
// identity once so later mutations to nn.Parameter.__torch_function__ never
// fool the classifier into treating an inherited custom hook as disabled.
static PyObject* resolve_canonical_disabled_tf(PyTypeObject* param_type) {
    static PyObject* cached_sentinel = nullptr;
    if (cached_sentinel) return cached_sentinel;
    static PyObject* k_mod = PyUnicode_InternFromString("jittor.compat.torch.installers.cuda.api");
    static PyObject* k_attr = PyUnicode_InternFromString("_api_c_mod__disabled_torch_function_impl");
    PyObject* mods = PyImport_GetModuleDict();
    if (mods && k_mod && k_attr) {
        PyObject* mod = PyDict_GetItem(mods, k_mod);
        if (mod) {
            PyObject* fn = PyObject_GetAttr(mod, k_attr);
            if (fn) {
                cached_sentinel = fn; // process-lifetime sentinel reference
                return cached_sentinel;
            }
            PyErr_Clear();
        }
    }
    if (param_type) {
        static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
        PyObject* fn = PyObject_GetAttr(reinterpret_cast<PyObject*>(param_type), k_tf);
        if (fn) {
            if (fn != Py_None) {
                cached_sentinel = fn;
                return cached_sentinel;
            }
            Py_DECREF(fn);
        } else {
            PyErr_Clear();
        }
    }
    return nullptr;
}

static PyObject* resolve_dispatch_linear_fallback() {
    static PyObject* cached = nullptr;
    if (cached) return cached;
    static PyObject* k_mod = PyUnicode_InternFromString("jittor.compat.torch.wrapper_subclass");
    static PyObject* k_attr = PyUnicode_InternFromString("dispatch_linear_fallback");
    PyObject* mods = PyImport_GetModuleDict();
    if (mods && k_mod && k_attr) {
        PyObject* mod = PyDict_GetItem(mods, k_mod);
        if (!mod) {
            mod = PyImport_Import(k_mod);
            if (!mod) {
                PyErr_Clear();
                return nullptr;
            }
            PyObject* fn = PyObject_GetAttr(mod, k_attr);
            Py_DECREF(mod);
            if (fn) {
                cached = fn;
                return cached;
            }
            PyErr_Clear();
            return nullptr;
        }
        PyObject* fn = PyObject_GetAttr(mod, k_attr);
        if (fn) {
            cached = fn;
            return cached;
        }
        PyErr_Clear();
    }
    return nullptr;
}

static bool has_standard_type_lookup(PyTypeObject* tp, PyObject* k_tf, PyObject* k_td) {
    PyTypeObject* meta = Py_TYPE(tp);
    if (!meta || meta->tp_getattro != PyType_Type.tp_getattro) return false;
    static PyObject* k_getattr = PyUnicode_InternFromString("__getattr__");
    if (_PyType_Lookup(meta, k_getattr) != nullptr) return false;
    if (_PyType_Lookup(meta, k_tf) != nullptr) return false;
    if (_PyType_Lookup(meta, k_td) != nullptr) return false;
    return true;
}

// Inspect a raw MRO attribute entry (`_PyType_Lookup`, borrowed, NEVER invoking
// user `__get__`). Returns false for any dynamic/unknown descriptor so C++
// immediately defers to Python without speculative evaluation.
static bool inspect_static_raw_attr(PyObject* raw, PyObject* disabled_tf,
                                    bool is_tf, bool& is_disabled_out,
                                    bool& is_wrapped_out) {
    is_wrapped_out = false;
    if (!raw || raw == Py_None) {
        is_disabled_out = true;
        return true;
    }
    if (Py_IS_TYPE(raw, &PyFunction_Type) || Py_IS_TYPE(raw, &PyCFunction_Type)) {
        is_disabled_out = is_tf ? (disabled_tf != nullptr && raw == disabled_tf) : false;
        return true;
    }
    bool is_sm = Py_IS_TYPE(raw, &PyStaticMethod_Type);
    bool is_cm = !is_sm && Py_IS_TYPE(raw, &PyClassMethod_Type);
    if (is_sm || is_cm) {
        static PyObject* k_func = PyUnicode_InternFromString("__func__");
        PyObject* wrapped = PyObject_GetAttr(raw, k_func);
        if (!wrapped) {
            PyErr_Clear();
            return false;
        }
        bool ok = (wrapped == Py_None && is_sm)
            || Py_IS_TYPE(wrapped, &PyFunction_Type)
            || Py_IS_TYPE(wrapped, &PyCFunction_Type);
        if (ok) {
            is_wrapped_out = true;
            if (is_tf) {
                is_disabled_out = is_sm && (wrapped == Py_None
                    || (disabled_tf != nullptr && wrapped == disabled_tf));
            } else {
                is_disabled_out = is_sm && (wrapped == Py_None);
            }
        }
        Py_DECREF(wrapped);
        return ok;
    }
    return false;
}

// Revalidate a cached staticmethod/classmethod wrapper whose `__func__` may
// have been mutated in-place via `slot.__init__(...)` without bumping
// `tp->tp_version_tag`.
static bool revalidate_wrapped_attr(PyTypeObject* tp, PyObject* k_attr,
                                    PyObject* disabled_tf, bool is_tf,
                                    bool expected_disabled) {
    PyObject* raw = _PyType_Lookup(tp, k_attr);
    if (!raw) return false;
    bool is_disabled_now = false;
    bool is_wrapped_now = false;
    if (!inspect_static_raw_attr(raw, disabled_tf, is_tf, is_disabled_now, is_wrapped_now)) {
        return false;
    }
    return is_wrapped_now && (is_disabled_now == expected_disabled);
}

// Classify `tp` (exact `param_type` or a subclass) purely via raw MRO
// inspection (`_PyType_Lookup`), NEVER invoking arbitrary user `__get__` or
// custom metaclass `__getattribute__`.
static ParamClass classify_param_subclass(PyTypeObject* tp, PyTypeObject* param_type,
                                          PyObject* disabled_tf) {
    if (!param_type || !PyType_IsSubtype(tp, param_type)) {
        return ParamClass::NotParamSubclass;
    }
    static PyObject* k_td = PyUnicode_InternFromString("__torch_dispatch__");
    static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
    static constexpr size_t kCacheSize = 32;
    thread_local ParamSubclassCacheEntry cache[kCacheSize];
    PyTypeObject* meta = Py_TYPE(tp);
    unsigned int ver = 0;
    unsigned int mver = 0;
    size_t slot = ((reinterpret_cast<uintptr_t>(tp) >> 4)
        ^ (reinterpret_cast<uintptr_t>(tp) >> 10)) & (kCacheSize - 1);
    if (valid_type_version(tp, ver) && valid_type_version(meta, mver)
            && cache[slot].tp == tp && cache[slot].version_tag == ver
            && cache[slot].meta == meta && cache[slot].meta_version_tag == mver) {
        const auto& entry = cache[slot];
        bool still_valid = true;
        if (entry.td_is_wrapped) {
            bool expected_td_disabled = (entry.cls != ParamClass::NeedsPython);
            if (!revalidate_wrapped_attr(tp, k_td, disabled_tf, false, expected_td_disabled)) {
                still_valid = false;
            }
        }
        if (still_valid && entry.tf_is_wrapped && tp != param_type) {
            bool expected_tf_disabled = (entry.cls == ParamClass::PlainDisabled);
            if (!revalidate_wrapped_attr(tp, k_tf, disabled_tf, true, expected_tf_disabled)) {
                still_valid = false;
            }
        }
        if (still_valid) {
            return entry.cls;
        }
    }

    if (!has_standard_type_lookup(tp, k_tf, k_td)) {
        return ParamClass::NeedsPython;
    }

    PyObject* raw_td = _PyType_Lookup(tp, k_td);
    bool td_disabled = true;
    bool td_wrapped = false;
    if (!inspect_static_raw_attr(raw_td, disabled_tf, false, td_disabled, td_wrapped)) {
        return ParamClass::NeedsPython;
    }

    ParamClass result = ParamClass::PlainDisabled;
    bool tf_wrapped = false;
    if (!td_disabled) {
        result = ParamClass::NeedsPython;
    } else if (tp == param_type) {
        // Exact nn.Parameter never participates in __torch_function__
        // (matching PyTorch 2.11), even if nn.Parameter.__torch_function__
        // is mutated; inheriting subclasses still inspect raw_tf below.
        result = ParamClass::PlainDisabled;
    } else {
        PyObject* raw_tf = _PyType_Lookup(tp, k_tf);
        bool tf_disabled = true;
        if (!inspect_static_raw_attr(raw_tf, disabled_tf, true, tf_disabled, tf_wrapped)) {
            return ParamClass::NeedsPython;
        }
        result = tf_disabled ? ParamClass::PlainDisabled : ParamClass::ActiveTFOnly;
    }

    unsigned int ver_after = 0;
    unsigned int mver_after = 0;
    if (valid_type_version(tp, ver_after) && valid_type_version(meta, mver_after)) {
        cache[slot] = {tp, meta, ver_after, mver_after, result, tf_wrapped, td_wrapped};
    }
    return result;
}

inline bool is_plain_mm_var(PyObject* obj, PyObject* tensor_type, PyObject* param_type,
                            PyObject* disabled_tf, bool allow_disabled_tf = false) {
    PyTypeObject* tp = Py_TYPE(obj);
    if (tp == reinterpret_cast<PyTypeObject*>(tensor_type)) return true;
    if (param_type && param_type != Py_None) {
        auto* pt = reinterpret_cast<PyTypeObject*>(param_type);
        ParamClass cls = classify_param_subclass(tp, pt, disabled_tf);
        if (cls == ParamClass::PlainDisabled) return true;
        if (cls == ParamClass::ActiveTFOnly) {
            return allow_disabled_tf && g_tf_disabled_depth > 0;
        }
    }
    return false;
}

inline bool is_gemm_dtype(NanoString dt) {
    return dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16;
}

static bool has_custom_op_dispatch(PyObject* obj) {
    static PyObject* k_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_batched_slice = PyUnicode_InternFromString("_jt_batched_slice");
    PyObject** dict = _PyObject_GetDictPtr(obj);
    if (!dict || !*dict || PyDict_GET_SIZE(*dict) == 0) return false;
    return PyDict_GetItem(*dict, k_dispatch) != nullptr
        || PyDict_GetItem(*dict, k_batched_slice) != nullptr;
}

PyObject* fast_matmul_dispatch(PyObject* a, PyObject* b, bool is_bmm,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id,
                               PyObject* cublas_matmul_provider,
                               PyObject* cublas_bmm_provider) {
    const BackendId accel_backend = accelerator_backend_id();
    if (amp_reg || graph_capture_active() || keep_graph == 2
            || (accel_backend != BackendId::Cuda && accel_backend != BackendId::Acl)
            || (accel_backend == BackendId::Acl && !runtime_use_cuda())
            || !autocast_order
            || PyThreadState_GetID(PyThreadState_Get()) != thread_id
            || PyList_GET_SIZE(autocast_order) != 0
            || !is_plain_mm_var(a, tensor_type, param_type,
                resolve_canonical_disabled_tf(
                    param_type && param_type != Py_None
                        ? reinterpret_cast<PyTypeObject*>(param_type) : nullptr))
            || !is_plain_mm_var(b, tensor_type, param_type,
                resolve_canonical_disabled_tf(
                    param_type && param_type != Py_None
                        ? reinterpret_cast<PyTypeObject*>(param_type) : nullptr))
            || has_blocking_torch_wrapper_state(a)
            || has_blocking_torch_wrapper_state(b))
        return nullptr;

    if (accel_backend == BackendId::Acl) {
        return acl_eager_matmul_fast(a, b, is_bmm, tensor_type);
    }

    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    Var* av = left->var;
    Var* bv = right->var;
    const NanoString dt = av->dtype();
    if (!is_gemm_dtype(dt) || bv->dtype() != dt
            || !av->placement.explicit_backend || av->placement.device.backend != BackendId::Cuda
            || av->placement != bv->placement || av->device_id != bv->device_id
            || av->num <= 0 || bv->num <= 0)
        return nullptr;

    const auto& as = av->shape;
    const auto& bs = bv->shape;
    const int rank = static_cast<int>(as.size());
    if (rank != static_cast<int>(bs.size())) return nullptr;
    if (is_bmm) {
        if (rank != 3) return nullptr;
    } else {
        if (rank < 2) return nullptr;
    }
    if (as[rank - 1] != bs[rank - 2]) return nullptr;

    if (rank == 2) {
        if (!has_op("cublas_matmul") || !cublas_matmul_provider || cublas_matmul_provider == Py_None)
            return nullptr;
        // Preserve batched slice matmul grouping for large 2D slices
        if (as[0] >= 64 && as[1] >= 128 && bs[1] >= 128) {
            if (has_custom_op_dispatch(b)) return nullptr;
            if (!bv->is_finished() && bv->input() && bv->input()->is_op(op_ids::getitem()))
                return nullptr;
        }
        if (!kernel_selects_cublas("matmul", cublas_matmul_provider, dt)) {
            if (PyErr_Occurred()) return nullptr;
            return nullptr;
        }
        const bool ng = runtime_flag_no_grad();
        bool ta = false, tb = false;
        unique_ptr<VarHolder> a_base, b_base;
        if (left->is_last2_transpose_view()) {
            if (!ng) return nullptr;
            a_base.reset(left->transpose_view_base());
            ta = true;
        }
        if (right->is_last2_transpose_view()) {
            if (!ng) return nullptr;
            b_base.reset(right->transpose_view_base());
            tb = true;
        }
        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
        TensorPlacementScope place(av->placement);
        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
        Var* lhs = (a_base ? a_base.get() : left)->grad_input();
        Var* rhs = (b_base ? b_base.get() : right)->grad_input();
        return to_py_object<VarHolder*>(new VarHolder(make_cublas_mm(lhs, rhs, ta, tb, false)));
    }

    // rank >= 3: matching batch dimensions
    for (int i = 0; i + 2 < rank; ++i) {
        if (as[i] != bs[i]) return nullptr;
    }
    if (!has_op("cublas_batched_matmul") || !cublas_bmm_provider || cublas_bmm_provider == Py_None)
        return nullptr;
    if (!kernel_selects_cublas("batched_matmul", cublas_bmm_provider, dt)) {
        if (PyErr_Occurred()) return nullptr;
        return nullptr;
    }
    const bool ng = runtime_flag_no_grad();
    if (ng && rank == 3 && !left->is_last2_transpose_view() && !right->is_last2_transpose_view()
            && av->is_finished() && bv->is_finished()) {
        if (auto direct_bmm = lookup_cuda_bmm_direct_dispatch()) {
            PyObject* direct = direct_bmm(a, b, tensor_type);
            if (direct || PyErr_Occurred()) return direct;
            // direct_bmm drains deferred Python releases; re-fetch and revalidate
            // Var pointers and shapes before falling back to lazy cuBLAS BMM.
            if (has_blocking_torch_wrapper_state(a) || has_blocking_torch_wrapper_state(b))
                return nullptr;
            av = left->var;
            bv = right->var;
            if (!av || !bv || av->dtype() != dt || bv->dtype() != dt
                    || !av->placement.explicit_backend
                    || av->placement.device.backend != BackendId::Cuda
                    || av->placement != bv->placement || av->device_id != bv->device_id
                    || av->num <= 0 || bv->num <= 0
                    || av->shape.size() != 3 || bv->shape.size() != 3
                    || av->shape[0] != bv->shape[0] || av->shape[2] != bv->shape[1])
                return nullptr;
        }
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(av->placement);
    MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
    if (ng && dt == ns_float32) {
        if (auto product = try_masked_attention_value(av, bv))
            return to_py_object<VarHolder*>(new VarHolder(move(product)));
    }
    unique_ptr<VarHolder> a_base, b_base;
    bool ta = false, tb = false;
    if (left->is_last2_transpose_view()) {
        if (!ng) return nullptr;
        a_base.reset(left->transpose_view_base());
        ta = true;
    }
    if (right->is_last2_transpose_view()) {
        if (!ng) return nullptr;
        b_base.reset(right->transpose_view_base());
        tb = true;
    }
    Var* lhs = (a_base ? a_base.get() : left)->grad_input();
    Var* rhs = (b_base ? b_base.get() : right)->grad_input();
    return to_py_object<VarHolder*>(new VarHolder(
        make_cublas_batched_matmul(lhs, rhs, ta, tb, 1.0f)));
}

} // namespace compat_fast_detail

namespace {

struct NullablePyRef {
    PyObject* obj = nullptr;
    explicit NullablePyRef(PyObject* p = nullptr) : obj(p) {}
    ~NullablePyRef() { Py_XDECREF(obj); }
    NullablePyRef(const NullablePyRef&) = delete;
    NullablePyRef& operator=(const NullablePyRef&) = delete;
    PyObject* release() { PyObject* p = obj; obj = nullptr; return p; }
};

static PyObject* lin_kw_bias = nullptr;
static PyObject* tmm_fallback = nullptr;
static PyObject* tmm_tensor_type = nullptr;
static PyObject* tmm_param_type = nullptr;
static PyObject* tmm_autocast_order = nullptr;
static PyObject* tmm_mm_prov = nullptr;
static PyObject* tmm_bmm_prov = nullptr;
static uint64 tmm_thread_id = 0;

inline void tmm_replace_ref(PyObject*& slot, PyObject* val) {
    Py_XINCREF(val);
    Py_XDECREF(slot);
    slot = val;
}

PyObject* fast_tensor_matmul_method(PyObject* self, PyObject* const* args,
                                    Py_ssize_t n, PyObject* kwnames) {
    try {
        if (n == 1 && !kwnames) {
            GraphEntryScope entry{true};
            PyObject* out = compat_fast_detail::fast_matmul_dispatch(
                self, args[0], false, tmm_tensor_type, tmm_param_type,
                tmm_autocast_order, tmm_thread_id, tmm_mm_prov, tmm_bmm_prov);
            if (out || PyErr_Occurred()) return out;
        }
        Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
        PyObject* stack_buf[8];
        vector<PyObject*> heap_buf;
        PyObject** argv = stack_buf;
        if (total + 1 > 8) {
            heap_buf.resize(total + 1);
            argv = heap_buf.data();
        }
        argv[0] = self;
        for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
        return PyObject_Vectorcall(tmm_fallback, argv, static_cast<size_t>(n + 1), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in __matmul__");
        return nullptr;
    }
}

PyObject* fast_linear_call(PyObject* state, PyObject* const* args,
                           Py_ssize_t n, PyObject* kwnames) {
    try {
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
    PyObject* ttype = PyTuple_GET_ITEM(state, 1);
    PyObject* ptype = PyTuple_GET_ITEM(state, 2);
    PyObject* ac = PyTuple_GET_ITEM(state, 3);
    uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
    PyObject* mm_prov = PyTuple_GET_ITEM(state, 5);
    PyObject* lt_header = PyTuple_GET_ITEM(state, 6);
    PyObject* lt_source = PyTuple_GET_ITEM(state, 7);

    PyObject* x_obj = nullptr;
    PyObject* w_obj = nullptr;
    PyObject* b_obj = Py_None;
    bool args_ok = false;
    if ((!kwnames)) {
        if (n == 2) { x_obj = args[0]; w_obj = args[1]; args_ok = true; }
        else if (n == 3) { x_obj = args[0]; w_obj = args[1]; b_obj = args[2]; args_ok = true; }
    } else if (n == 2 && PyTuple_GET_SIZE(kwnames) == 1) {
        if (!lin_kw_bias) lin_kw_bias = PyUnicode_InternFromString("bias");
        if (PyTuple_GET_ITEM(kwnames, 0) == lin_kw_bias) {
            x_obj = args[0]; w_obj = args[1]; b_obj = args[2]; args_ok = true;
        }
    }

    PyTypeObject* t_tp = reinterpret_cast<PyTypeObject*>(ttype);
    PyTypeObject* p_tp = (ptype && ptype != Py_None)
        ? reinterpret_cast<PyTypeObject*>(ptype) : nullptr;
    PyObject* disabled_tf = p_tp ? compat_fast_detail::resolve_canonical_disabled_tf(p_tp) : nullptr;

    auto get_self_fn = [&]() -> PyObject* {
        PyObject* weak_slot = PyTuple_GET_SIZE(state) > 8 ? PyTuple_GET_ITEM(state, 8) : Py_None;
        PyObject* weak_self = (PyList_CheckExact(weak_slot) && PyList_GET_SIZE(weak_slot) == 1)
            ? PyList_GET_ITEM(weak_slot, 0) : Py_None;
        return (weak_self != Py_None && PyWeakref_CheckRef(weak_self))
            ? PyWeakref_GetObject(weak_self) : Py_None;
    };

    // Path 1: Fast C++ single-handler __torch_function__ trampoline for static
    // Parameter subclasses (e.g. vLLM BasevLLMParameter) when x is plain Tensor,
    // b is non-participating or same subclass, and dispatch is active.
    if (args_ok && !kwnames && compat_fast_detail::g_tf_disabled_depth == 0
            && p_tp
            && Py_TYPE(x_obj) == t_tp
            && Py_TYPE(w_obj) != t_tp
            && Py_TYPE(w_obj) != p_tp
            && !compat_fast_detail::has_blocking_torch_wrapper_state(x_obj)
            && !compat_fast_detail::has_blocking_torch_wrapper_state(w_obj)
            && !compat_fast_detail::has_custom_op_dispatch(x_obj)
            && !compat_fast_detail::has_custom_op_dispatch(w_obj)) {
        auto* w_tp = Py_TYPE(w_obj);
        auto w_cls = compat_fast_detail::classify_param_subclass(w_tp, p_tp, disabled_tf);
        bool b_single_participant = (b_obj == Py_None
            || Py_TYPE(b_obj) == t_tp
            || Py_TYPE(b_obj) == w_tp
            || compat_fast_detail::classify_param_subclass(Py_TYPE(b_obj), p_tp, disabled_tf)
                == compat_fast_detail::ParamClass::PlainDisabled);
        if (w_cls == compat_fast_detail::ParamClass::ActiveTFOnly
                && b_single_participant
                && (b_obj == Py_None
                    || (!compat_fast_detail::has_blocking_torch_wrapper_state(b_obj)
                        && !compat_fast_detail::has_custom_op_dispatch(b_obj)))) {
            PyObject* self_fn = get_self_fn();
            if (self_fn != Py_None) {
                Py_INCREF(self_fn);
                PyObjHolder self_hold(self_fn);
                static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
                NullablePyRef tf_fn(PyObject_GetAttr(reinterpret_cast<PyObject*>(w_tp), k_tf));
                if (!tf_fn.obj) {
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                        PyErr_Clear();
                    } else {
                        return nullptr;
                    }
                } else if (tf_fn.obj != Py_None) {
                    // PyTorch 2.11 passes only participating override types.
                    NullablePyRef types_tup(PyTuple_Pack(1, reinterpret_cast<PyObject*>(w_tp)));
                    NullablePyRef call_args(
                        (n == 2)
                            ? PyTuple_Pack(2, x_obj, w_obj)
                            : PyTuple_Pack(3, x_obj, w_obj, b_obj));
                    NullablePyRef empty_kw(PyDict_New());
                    if (!types_tup.obj || !call_args.obj || !empty_kw.obj) {
                        return nullptr;
                    }
                    PyObject* vargs[4] = {self_hold.obj, types_tup.obj, call_args.obj, empty_kw.obj};
                    PyObject* res = PyObject_Vectorcall(tf_fn.obj, vargs, 4, nullptr);
                    if (!res) return nullptr;
                    if (res != Py_NotImplemented) return res;
                    Py_DECREF(res);
                    NullablePyRef types_list(PySequence_List(types_tup.obj));
                    if (types_list.obj) {
                        PyErr_Format(
                            PyExc_TypeError,
                            "no implementation found for '%S' on types that implement __torch_function__: %R",
                            self_hold.obj,
                            types_list.obj);
                    }
                    return nullptr;
                }
            }
        }
    }

    // Path 2: Fast C++ CUDA GEMM for plain Tensor, exact Parameter, PlainDisabled
    // subclasses, and re-entrant ActiveTFOnly subclasses when TF is disabled.
    if (args_ok && !amp_reg && !graph_capture_active() && keep_graph == 0
            && !is_parallel_linear_scope_active()
            && accelerator_backend_id() == BackendId::Cuda
            && PyThreadState_GetID(PyThreadState_Get()) == tid
            && PyList_GET_SIZE(ac) == 0
            && compat_fast_detail::is_plain_mm_var(x_obj, ttype, ptype, disabled_tf, true)
            && compat_fast_detail::is_plain_mm_var(w_obj, ttype, ptype, disabled_tf, true)
            && (b_obj == Py_None
                || compat_fast_detail::is_plain_mm_var(b_obj, ttype, ptype, disabled_tf, true))
            && !compat_fast_detail::has_blocking_torch_wrapper_state(x_obj)
            && !compat_fast_detail::has_blocking_torch_wrapper_state(w_obj)
            && !compat_fast_detail::has_custom_op_dispatch(x_obj)
            && !compat_fast_detail::has_custom_op_dispatch(w_obj)
            && (b_obj == Py_None
                || (!compat_fast_detail::has_blocking_torch_wrapper_state(b_obj)
                    && !compat_fast_detail::has_custom_op_dispatch(b_obj)))) {
        try {
            GraphEntryScope entry{true};
            auto* xh = GET_RAW_PTR(VarHolder, x_obj);
            auto* wh = GET_RAW_PTR(VarHolder, w_obj);
            Var* xv = xh->var;
            Var* wv = wh->var;
            const NanoString dt = xv->dtype();
            const int xrank = static_cast<int>(xv->shape.size());
            const bool has_bias = (b_obj != Py_None);
            VarHolder* bh = has_bias ? GET_RAW_PTR(VarHolder, b_obj) : nullptr;
            Var* bv = bh ? bh->var : nullptr;
            if (compat_fast_detail::is_gemm_dtype(dt) && wv->dtype() == dt
                    && (!has_bias || bv->dtype() == dt)
                    && xrank >= 2 && wv->shape.size() == 2
                    && xv->shape[xrank - 1] == wv->shape[1]
                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))
                    && xv->num > 0 && wv->num > 0
                    && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                    && xv->placement == wv->placement && xv->device_id == wv->device_id
                    && (!has_bias || (bv->placement == xv->placement && bv->device_id == xv->device_id))
                    && has_op("cublas_matmul")
                    && mm_prov != Py_None
                    && kernel_selects_cublas("matmul", mm_prov, dt)) {
                const bool ng = runtime_flag_no_grad();
                const int64 cin = wv->shape[1];
                const int64 cout = wv->shape[0];
                const int64 rows = xv->num / cin;
                if (!has_bias) {
                    // Decode GEMV fast path for rows<=4 FP16/BF16 inference
                    if (ng && (dt == ns_float16 || dt == ns_bfloat16)
                            && xv->is_contiguous() && wv->is_contiguous()) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        if (auto out = cuda_inference_row_linear(xv, wv))
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                    }
                    // Large training products defer to lt_linear_train_cuda tuning
                    if (ng || rows < 1024 || double(rows) * cout * cin < double(int64(1) << 28)) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
                        Var* xg = xh->grad_input();
                        Var* wg = wh->grad_input();
                        return to_py_object<VarHolder*>(new VarHolder(
                            compat_fast_detail::make_cublas_mm(xg, wg, false, true, false)));
                    }
                } else {
                    // Bias linear
                    if (ng && xv->is_contiguous() && wv->is_contiguous() && bv->is_contiguous()) {
                        PyObject* out = compat_fast_detail::build_lt_linear_inference_shared(
                            x_obj, w_obj, b_obj, lt_header, lt_source);
                        if (out || PyErr_Occurred()) return out;
                        if (dt == ns_bfloat16) {
                            // Path 2 has already checked both subclass protocols and
                            // the matrix shapes. Let the native owner select the live
                            // bias provider without re-entering Torch dispatch.
                            PyObject* native_linear = PyTuple_GET_ITEM(state, 9);
                            if (native_linear != Py_None)
                                return PyObject_CallFunctionObjArgs(native_linear, x_obj, w_obj, b_obj, nullptr);
                            return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
                        }
                    }
                    // General bias linear (fp32/fp16/bf16, both no_grad & grad, preserving 1-rounding bf16 accumulator!)
                    if ((ng || rows < 1024 || double(rows) * cout * cin < double(int64(1) << 28))
                            && xv->is_contiguous() && wv->is_contiguous() && bv->is_contiguous()) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
                        Var* xg = xh->grad_input();
                        Var* wg = wh->grad_input();
                        Var* bg = bh->grad_input();
                        if (dt == ns_bfloat16) {
                            // Exact 1-rounding BF16 accumulator matching _linear_bias_accumulator:
                            // (cublas_matmul(x, w, False, True, fp32_output=True) + bias.float32()).cast(bf16)
                            VarPtr prod = compat_fast_detail::make_cublas_mm(xg, wg, false, true, true);
                            VarPtr bf32 = compat_fast_detail::make_mm_unary(bg, ns_float32);
                            VarPtr sum = compat_fast_detail::make_mm_binary(prod.ptr, bf32.ptr, ns_add);
                            VarPtr out = compat_fast_detail::make_mm_unary(sum.ptr, ns_bfloat16);
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                        if (!ng && use_cublas_training_bias(dt, rows, cin, cout)) {
                            static auto make_biased_mm = op_constructor<VarPtr, Var*, Var*, bool, bool, bool, Var*>("cublas_matmul");
                            return to_py_object<VarHolder*>(new VarHolder(
                                make_biased_mm(xg, wg, false, true, false, bg)));
                        }
                        VarPtr prod = compat_fast_detail::make_cublas_mm(xg, wg, false, true, false);
                        VarPtr out = compat_fast_detail::make_mm_binary(prod.ptr, bg, ns_add);
                        return to_py_object<VarHolder*>(new VarHolder(move(out)));
                    }
                }
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }

    // Path 3: When __torch_function__ is active and any positional or keyword
    // arg may override it (kwargs calls, bias/input-only subclasses, distinct
    // subclasses, dynamic descriptors, custom metaclasses, Buffer/Tensor
    // subclasses), dispatch Layer-1 ONCE with raw (args, kwargs) before
    // falling back to Python `_linear` so original kwargs/arity and single
    // descriptor evaluation are preserved on both CPU and CUDA.
    if (compat_fast_detail::g_tf_disabled_depth == 0) {
        Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
        Py_ssize_t total = n + nkw;
        bool may_have_tf = false;
        for (Py_ssize_t i = 0; i < total; ++i) {
            PyObject* a = args[i];
            if (a == Py_None || PyBool_Check(a) || PyLong_CheckExact(a)
                    || PyFloat_CheckExact(a) || PyUnicode_CheckExact(a)) {
                continue;
            }
            PyTypeObject* a_tp = Py_TYPE(a);
            if (a_tp == t_tp) continue;
            if (p_tp && compat_fast_detail::classify_param_subclass(a_tp, p_tp, disabled_tf)
                    == compat_fast_detail::ParamClass::PlainDisabled) {
                continue;
            }
            may_have_tf = true;
            break;
        }
        if (may_have_tf) {
            PyObject* self_fn = get_self_fn();
            PyObject* dispatch_fn = compat_fast_detail::resolve_dispatch_linear_fallback();
            if (self_fn != Py_None && dispatch_fn) {
                Py_INCREF(self_fn);
                PyObjHolder self_hold(self_fn);
                NullablePyRef raw_args(PyTuple_New(n));
                NullablePyRef raw_kwargs(PyDict_New());
                if (!raw_args.obj || !raw_kwargs.obj) return nullptr;
                for (Py_ssize_t i = 0; i < n; ++i) {
                    Py_INCREF(args[i]);
                    PyTuple_SET_ITEM(raw_args.obj, i, args[i]);
                }
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    if (PyDict_SetItem(raw_kwargs.obj, PyTuple_GET_ITEM(kwnames, i), args[n + i]) < 0) {
                        return nullptr;
                    }
                }
                PyObject* dargs[4] = {self_hold.obj, fallback, raw_args.obj, raw_kwargs.obj};
                return PyObject_Vectorcall(dispatch_fn, dargs, 4, nullptr);
            }
        }
    }

    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in linear");
        return nullptr;
    }
}

} // namespace

PyObject* make_fast_tensor_matmul(PyObject* fallback, PyObject* tensor_type,
                                  PyObject* param_type, PyObject* autocast_order,
                                  PyObject* cublas_matmul_provider,
                                  PyObject* cublas_bmm_provider) {
    USER_CHECK(PyType_Check(tensor_type)) << "tensor_type must be a type";
    tmm_replace_ref(tmm_fallback, fallback);
    tmm_replace_ref(tmm_tensor_type, tensor_type);
    tmm_replace_ref(tmm_param_type, param_type == Py_None ? nullptr : param_type);
    if (param_type && param_type != Py_None) {
        compat_fast_detail::resolve_canonical_disabled_tf(
            reinterpret_cast<PyTypeObject*>(param_type));
    }
    tmm_replace_ref(tmm_autocast_order, autocast_order);
    tmm_replace_ref(tmm_mm_prov, cublas_matmul_provider == Py_None ? nullptr : cublas_matmul_provider);
    tmm_replace_ref(tmm_bmm_prov, cublas_bmm_provider == Py_None ? nullptr : cublas_bmm_provider);
    tmm_thread_id = PyThreadState_GetID(PyThreadState_Get());
    static PyMethodDef def = {"__matmul__", reinterpret_cast<PyCFunction>(fast_tensor_matmul_method),
        METH_FASTCALL | METH_KEYWORDS,
        "__matmul__($self, /, other)\n--\n\nReturn self@other."};
    return PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(tensor_type), &def);
}

void set_torch_function_disabled_depth(int depth) {
    compat_fast_detail::g_tf_disabled_depth = depth > 0 ? depth : 0;
}

PyObject* make_fast_linear(PyObject* fallback, PyObject* tensor_type,
                           PyObject* param_type, PyObject* autocast_order,
                           PyObject* cublas_matmul_provider,
                           PyObject* lt_linear_header,
                           PyObject* lt_linear_source, PyObject* native_linear) {
    static PyMethodDef def = {"linear", reinterpret_cast<PyCFunction>(compat_fast_detail::PublicDispatch::invoke<fast_linear_call>),
        METH_FASTCALL | METH_KEYWORDS,
        "linear($self, /, input, weight, bias=None)\n--\n\nApplies a linear transformation."};
    if (param_type && param_type != Py_None) {
        compat_fast_detail::resolve_canonical_disabled_tf(
            reinterpret_cast<PyTypeObject*>(param_type));
    }
    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObjHolder tid_obj(PyLong_FromUnsignedLongLong(tid));
    PyObjHolder weak_slot(PyList_New(1));
    if (!tid_obj.obj || !weak_slot.obj) return nullptr;
    Py_INCREF(Py_None);
    PyList_SET_ITEM(weak_slot.obj, 0, Py_None);
    PyObjHolder state(PyTuple_Pack(10, fallback, tensor_type,
        param_type ? param_type : Py_None, autocast_order, tid_obj.obj,
        cublas_matmul_provider ? cublas_matmul_provider : Py_None,
        lt_linear_header ? lt_linear_header : Py_None,
        lt_linear_source ? lt_linear_source : Py_None,
        weak_slot.obj, native_linear ? native_linear : Py_None));
    PyObject* fn = compat_fast_detail::PublicDispatch::bind(&def, state.obj, "torch.nn.functional");
    if (!fn) return nullptr;
    // Store a weak reference to the CFunction itself inside the 1-item list
    // slot (zero ref-cycle and no post-publish PyTuple mutation) so the fast
    // __torch_function__ trampoline passes the exact public F.linear.
    PyObject* weak = PyWeakref_NewRef(fn, nullptr);
    if (weak) {
        PyList_SetItem(weak_slot.obj, 0, weak);
    } else {
        PyErr_Clear();
    }
    return fn;
}

} // namespace jittor
