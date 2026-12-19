#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_module_call_rocm.h"
#include "bindings/pyjt/py_type_lifetime.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "ops/backend_dispatch.h"
#include "ops/op_register.h"
#include "ops/binary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "type/fp16_compute.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "core/grad.h"
#include "core/var_holder.h"
#include "runtime/float32_precision.h"
#include "bindings/pyjt/py_compat_fast.h"
#include <stdexcept>
#include <tuple>
#include "runtime/device_state.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "ops/layout_propagation.h"
#include "runtime/async_exec.h"
#include "core/executor.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, auto_graph_replay);
DECLARE_FLAG(int, auto_mixed_precision_level);
DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, acl_allow_hf32);


namespace {

PyObject* module_cls = nullptr;
PyObject* dispatch_call = nullptr;
PyObject* dispatch_module_call = nullptr;
PyObject* published = nullptr;
PyObject* pipeline = nullptr;
PyObject* device_context = nullptr;
PyObject* slow = nullptr;
// What `_dispatch_module_call` consults, for the native version of it below.
PyObject* prefer_forward_fn = nullptr;
PyObject* standard_rms_norm = nullptr;
PyObject* rms_selector_state = nullptr;
thread_local bool parallel_linear_scope = false;
PyObject* rms_getattr_state = nullptr;
PyObject* linear_execute = nullptr;
PyObject* linear_training_state = nullptr;
#if PY_VERSION_HEX < 0x030C0000
// These epochs describe code owners, never operands, graph nodes or results.
// CPython 3.12+ keeps the per-call owner checks below until its dictionary
// watcher API is used here; do not depend on its deprecated dict layout.
struct LinearOwnerEpochs {
    vector<std::pair<PyDictObject*, uint64_t>> dictionaries;
    vector<std::pair<PyTypeObject*, unsigned int>> types;
    bool valid = false;

    void clear() {
        valid = false;
        dictionaries.clear();
        types.clear();
    }

    bool unchanged() const {
        if (!valid) return false;
        for (const auto& item : dictionaries)
            if (item.first->ma_version_tag != item.second) return false;
        for (const auto& item : types)
            if (!PyType_HasFeature(item.first, Py_TPFLAGS_VALID_VERSION_TAG)
                    || item.first->tp_version_tag != item.second) return false;
        return true;
    }

    static bool inert_key(PyObject* key) {
        if (PyUnicode_CheckExact(key)) return true;
        if (!PyTuple_CheckExact(key)) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(key); ++i)
            if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(key, i))) return false;
        return true;
    }

    static bool inert_dictionary(PyDictObject* scope) {
        // An exact-string lookup can still compare against a colliding key
        // already stored in the dictionary. Its equality may execute Python.
        Py_ssize_t position = 0;
        PyObject* key;
        while (PyDict_Next((PyObject*)scope, &position, &key, nullptr))
            if (!inert_key(key)) return false;
        return true;
    }

    void remember(PyObject* checks, PyObject* type_checks) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(checks, i);
            // User-defined hashes can run Python and mutate an earlier owner
            // while the full check runs. Such bindings keep those full checks.
            if (!inert_key(PyTuple_GET_ITEM(item, 1))) return;
            auto* scope = (PyDictObject*)PyTuple_GET_ITEM(item, 0);
            if (!scope->ma_version_tag) return;
            if (std::none_of(dictionaries.begin(), dictionaries.end(),
                    [&](const auto& entry) { return entry.first == scope; })) {
                if (!inert_dictionary(scope)) return;
                dictionaries.emplace_back(scope, scope->ma_version_tag);
            }
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(type_checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(type_checks, i);
            if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(item, 1))) return;
            auto* type = (PyTypeObject*)PyTuple_GET_ITEM(item, 0);
            if (!PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
                    || !type->tp_version_tag) return;
            if (std::none_of(types.begin(), types.end(),
                    [&](const auto& entry) { return entry.first == type; }))
                types.emplace_back(type, type->tp_version_tag);
        }
        valid = true;
    }
} linear_owner_epochs;
#endif
PyObject* matmul_kernel = nullptr;
PyObject* empty_kwargs = nullptr;
PyObject* matmul_name = nullptr;
auto make_cublas_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
auto make_linear_bias_add = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_fast_layer_norm_0 = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
auto make_fast_layer_norm_1 = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
auto make_fast_layer_norm_2 = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
auto make_fast_rms_norm = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
auto make_fast_silu = op_constructor<VarPtr, Var*>("fast_silu");

struct CudaSoleCache {
    uint64_t epoch = 0;
    PyObject* impl = nullptr;
    bool ok = false;
    bool check(const char* op, PyObject* expected) {
        uint64_t cur = kernel_registry_epoch();
        if (epoch != cur || impl != expected) {
            epoch = cur;
            impl = expected;
            ok = kernel_cuda_sole_candidate(op, expected);
        }
        return ok;
    }
};
CudaSoleCache matmul_sole_cache;
CudaSoleCache rms_inf_sole_cache;
CudaSoleCache ln_inf_sole_cache;
uint64_t rms_train_epoch = 0;
bool rms_train_declines_no_grad = false;
uint64_t silu_empty_epoch = 0;
bool silu_fast_cuda_ok = false;
uint64_t gelu_check_epoch = 0;
bool gelu_inf_fast_ok = false;
bool gelu_no_override_ok = false;
PyObject* gelu_function_cached = nullptr;
PyObject* ordered_dict_type = nullptr;

struct CublasSelectCache {
    uint64_t epoch = 0;
    PyObject* impl = nullptr;
    uint32_t valid_mask = 0;
    uint32_t ok_mask = 0;

    static int slot(NanoString dt) {
        if (dt == ns_float32) return 0;
        if (dt == ns_float16) return 1;
        if (dt == ns_bfloat16) return 2;
        if (dt == ns_float64) return 3;
        return -1;
    }

    bool check(PyObject* expected, NanoString dt) {
        int s = slot(dt);
        if (s < 0) return kernel_selects_cublas("matmul", expected, dt);
        uint64_t cur = kernel_registry_epoch();
        if (epoch != cur || impl != expected) {
            epoch = cur;
            impl = expected;
            valid_mask = 0;
            ok_mask = 0;
        }
        uint32_t bit = 1u << s;
        if (!(valid_mask & bit)) {
            bool ok = kernel_selects_cublas("matmul", expected, dt);
            valid_mask |= bit;
            if (ok) ok_mask |= bit;
        }
        return (ok_mask & bit) != 0;
    }
} cublas_select_cache;

PyObject* lookup_module_attr_wrapped(const char* mod_name, const char* attr_name) {
    PyObject* modules = PyImport_GetModuleDict();
    if (!modules) return nullptr;
    PyObject* mod = PyDict_GetItemString(modules, mod_name);
    if (!mod) return nullptr;
    PyObject* raw_fn = PyObject_GetAttrString(mod, attr_name);
    if (!raw_fn) { PyErr_Clear(); return nullptr; }
    PyObjHolder fn(raw_fn);
    PyObject* raw_wrapped = PyObject_GetAttrString(fn.obj, "__wrapped__");
    if (!raw_wrapped) { PyErr_Clear(); return nullptr; }
    return raw_wrapped;
}

bool has_gelu_input_boundary(Var* v) {
    static const int reshape_id = get_op_id("reshape");
    static const int clone_id = get_op_id("clone");
    while (v && !v->is_finished() && !v->flag(VarFlags::_stop_fuse)) {
        Op* op = v->input();
        if (!op || !((reshape_id >= 0 && op->is_op(reshape_id))
                     || (clone_id >= 0 && op->is_op(clone_id)))
                || op->_inputs.empty())
            break;
        v = op->input(0);
    }
    if (!v) return false;
    if (v->is_finished() || v->flag(VarFlags::_stop_fuse)) return true;
    Op* op = v->input();
    if (!op) return true;
    static const int code_id = op_ids::code();
    static const int mm_id = get_op_id("cublas_matmul");
    static const int bmm_id = get_op_id("cublas_batched_matmul");
    static const int amm_id = get_op_id("cublas_acc_matmul");
    return op->is_op(code_id) || (mm_id >= 0 && op->is_op(mm_id))
        || (bmm_id >= 0 && op->is_op(bmm_id)) || (amm_id >= 0 && op->is_op(amm_id));
}

inline bool var_on_cuda_or_ambient(const Var* v) {
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Cuda;
    auto ambient = current_tensor_placement();
    return !ambient.explicit_backend || ambient.device.backend == BackendId::Cuda;
}
inline bool var_on_acl_or_ambient(const Var* v) {
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Acl;
    auto ambient = current_tensor_placement();
    return !ambient.explicit_backend || ambient.device.backend == BackendId::Acl;
}
inline bool is_fast_norm_dtype(NanoString dt) {
    return dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16;
}

struct AclSoleCache {
    uint64_t epoch = 0;
    PyObject* impl = nullptr;
    bool ok = false;
    bool check(const char* op, PyObject* expected) {
        if (!expected) return false;
        uint64_t cur = kernel_registry_epoch();
        if (epoch != cur || impl != expected) {
            epoch = cur;
            impl = expected;
            ok = kernel_acl_sole_candidate(op, expected);
        }
        return ok;
    }
};

struct AclNoCandidatesCache {
    uint64_t epoch = 0;
    bool ok = false;
    bool check(const char* op) {
        uint64_t cur = kernel_registry_epoch();
        if (epoch != cur) {
            epoch = cur;
            ok = kernel_acl_has_no_candidates(op);
        }
        return ok;
    }
};

struct NullablePyObj {
    PyObject* obj = nullptr;
    explicit NullablePyObj(PyObject* p = nullptr) noexcept : obj(p) {}
    ~NullablePyObj() { Py_XDECREF(obj); }
    NullablePyObj(const NullablePyObj&) = delete;
    NullablePyObj& operator=(const NullablePyObj&) = delete;
    PyObject* release() noexcept {
        PyObject* out = obj;
        obj = nullptr;
        return out;
    }
};

struct AclSocCaps {
    bool initialized = false;
    bool is_310 = false;
    bool is_310p = false;
};

inline const AclSocCaps& acl_soc_caps() {
    static AclSocCaps caps;
    if (!caps.initialized) {
        string soc = backend_device_name("acl");
        if (!soc.empty()) {
            caps.is_310 = (soc.compare(0, 9, "Ascend310") == 0);
            caps.is_310p = (soc.compare(0, 10, "Ascend310P") == 0);
            caps.initialized = true;
        }
    }
    return caps;
}

inline PyObject* sys_module_dict(PyObject*& key_cache, const char* name) {
    PyObject* modules = PyImport_GetModuleDict();
    if (!modules) return nullptr;
    if (!key_cache) key_cache = PyUnicode_InternFromString(name);
    PyObject* mod = PyDict_GetItem(modules, key_cache);
    return (mod && PyModule_Check(mod)) ? PyModule_GetDict(mod) : nullptr;
}

inline bool acl_live_allow_hf32() {
    if (acl_allow_hf32 != 0) return true;
    static PyObject* k_jt_mod = nullptr;
    static PyObject* k_hf32 = nullptr;
    PyObject* jt_dict = sys_module_dict(k_jt_mod, "jittor");
    if (!jt_dict) return false;
    if (!k_hf32) k_hf32 = PyUnicode_InternFromString("acl_allow_hf32");
    PyObject* v = PyDict_GetItem(jt_dict, k_hf32);
    if (!v || v == Py_False || v == Py_None) return false;
    int t = PyObject_IsTrue(v);
    if (t < 0) { PyErr_Clear(); return false; }
    return t != 0;
}

inline bool acl_dtype_allowed(NanoString dt, bool is_cube, bool arp) {
    const auto& caps = acl_soc_caps();
    if (dt == ns_float16) return true;
    if (dt == ns_bfloat16) return !caps.is_310p;
    if (dt == ns_float32) return !is_cube || !caps.is_310 || arp;
    return false;
}

inline bool has_truthy_dict_attr(PyObject* obj, PyObject*& key_cache, const char* name) {
    PyObject** dp = _PyObject_GetDictPtr(obj);
    if (!dp || !*dp || PyDict_GET_SIZE(*dp) == 0) return false;
    if (!key_cache) key_cache = PyUnicode_InternFromString(name);
    PyObject* v = PyDict_GetItem(*dp, key_cache);
    if (!v || v == Py_None || v == Py_False) return false;
    int t = PyObject_IsTrue(v);
    if (t < 0) { PyErr_Clear(); return true; }
    return t != 0;
}

inline bool has_any_dict_attr(PyObject* obj, PyObject*& key_cache, const char* name) {
    PyObject** dp = _PyObject_GetDictPtr(obj);
    if (!dp || !*dp || PyDict_GET_SIZE(*dp) == 0) return false;
    if (!key_cache) key_cache = PyUnicode_InternFromString(name);
    PyObject* v = PyDict_GetItem(*dp, key_cache);
    return v != nullptr && v != Py_None;
}

inline bool has_op_dispatch_attr(PyObject* obj) {
    if (!obj || obj == Py_None) return false;
    static PyObject* k_op_dispatch = nullptr;
    return has_any_dict_attr(obj, k_op_dispatch, "_jt_op_dispatch");
}

inline bool acl_has_autograd_alias(const Var* v) {
    return !runtime_flag_no_grad() && v && v->autograd_alias != nullptr;
}

inline bool acl_var_has_retained_or_hook(PyObject* x) {
    if (GET_RAW_PTR(VarHolder, x)->var->grad_hook)
        return true;
    static PyObject* k_bh = nullptr;
    static PyObject* k_jgh = nullptr;
    static PyObject* k_rg1 = nullptr;
    static PyObject* k_rg2 = nullptr;
    static PyObject* k_rg3 = nullptr;
    PyObject** dp = _PyObject_GetDictPtr(x);
    if (dp && *dp && PyDict_GET_SIZE(*dp) > 0) {
        if (has_truthy_dict_attr(x, k_bh, "_backward_hooks")
                || has_truthy_dict_attr(x, k_jgh, "_jittor_gradient_hooks")
                || has_truthy_dict_attr(x, k_rg1, "_retains_grad")
                || has_truthy_dict_attr(x, k_rg2, "retains_grad")
                || has_truthy_dict_attr(x, k_rg3, "_torch_retains_grad"))
            return true;
    }
    // Under Torch shim, torch.Tensor IS jt.Var (PyjtVarHolder), and
    // tensor.retain_grad() stores the tensor in tensor_state.retained.
    static PyObject* k_ts_mod = nullptr;
    static PyObject* k_get_ts = nullptr;
    static PyObject* k_jt_mod = nullptr;
    static PyObject* k_retained = nullptr;
    PyObject* ts_dict = sys_module_dict(k_ts_mod, "jittor.compat.torch.tensor_state");
    if (ts_dict) {
        if (!k_get_ts) k_get_ts = PyUnicode_InternFromString("get_tensor_state");
        if (!k_jt_mod) k_jt_mod = PyUnicode_InternFromString("jittor");
        if (!k_retained) k_retained = PyUnicode_InternFromString("retained");
        PyObject* fn = PyDict_GetItem(ts_dict, k_get_ts);
        PyObject* jt_mod = PyDict_GetItem(PyImport_GetModuleDict(), k_jt_mod);
        if (fn && jt_mod) {
            NullablePyObj st(PyObject_CallFunctionObjArgs(fn, jt_mod, nullptr));
            if (!st.obj) { PyErr_Clear(); return true; }
            NullablePyObj ret(PyObject_GetAttr(st.obj, k_retained));
            if (!ret.obj) { PyErr_Clear(); return false; }
            if (PyDict_Check(ret.obj) && PyDict_GET_SIZE(ret.obj) > 0) {
                Var* xv = GET_RAW_PTR(VarHolder, x)->var;
                Py_ssize_t pos = 0;
                PyObject *rk = nullptr, *rv = nullptr;
                while (PyDict_Next(ret.obj, &pos, &rk, &rv)) {
                    if (rv && PyObject_TypeCheck(rv, &PyjtVarHolder.ht_type)
                            && GET_RAW_PTR(VarHolder, rv)->var == xv)
                        return true;
                }
            }
        }
    }
    return false;
}

inline bool acl_residual_offers_empty() {
    static PyObject* k_act_mod = nullptr;
    static PyObject* k_offers = nullptr;
    PyObject* act_dict = sys_module_dict(k_act_mod, "jittor.nn.functional.activation");
    if (!act_dict) return true;
    if (!k_offers) k_offers = PyUnicode_InternFromString("_RESIDUAL_OFFERS");
    PyObject* d = PyDict_GetItem(act_dict, k_offers);
    return !d || !PyDict_Check(d) || PyDict_GET_SIZE(d) == 0;
}

inline bool acl_op_emit_unchanged(PyObject*& mod_key, const char* mod_name) {
    static PyObject* k_emit = nullptr;
    static PyObject* k_orig = nullptr;
    PyObject* d = sys_module_dict(mod_key, mod_name);
    if (!d) return false;
    if (!k_emit) k_emit = PyUnicode_InternFromString("acl_emit");
    if (!k_orig) k_orig = PyUnicode_InternFromString("_ORIG_ACL_EMIT");
    PyObject* cur = PyDict_GetItem(d, k_emit);
    PyObject* orig = PyDict_GetItem(d, k_orig);
    return cur && orig && cur == orig;
}

inline bool acl_runner_unchanged(PyObject* mod_dict, PyObject*& k_cur, const char* cur_name,
                                 PyObject*& k_orig, const char* orig_name) {
    if (!mod_dict) return false;
    if (!k_cur) k_cur = PyUnicode_InternFromString(cur_name);
    if (!k_orig) k_orig = PyUnicode_InternFromString(orig_name);
    PyObject* cur = PyDict_GetItem(mod_dict, k_cur);
    PyObject* orig = PyDict_GetItem(mod_dict, k_orig);
    return cur && orig && orig != Py_None && cur == orig;
}

inline bool acl_parse_pair_or_int(PyObject* obj, int& a, int& b) {
    if (!obj) return false;
    if (PyLong_CheckExact(obj) && !PyBool_Check(obj)) {
        long v = PyLong_AsLong(obj);
        if (PyErr_Occurred() || v < INT_MIN || v > INT_MAX) { PyErr_Clear(); return false; }
        a = b = static_cast<int>(v);
        return true;
    }
    if (PyTuple_Check(obj) && PyTuple_GET_SIZE(obj) == 2) {
        PyObject* o0 = PyTuple_GET_ITEM(obj, 0);
        PyObject* o1 = PyTuple_GET_ITEM(obj, 1);
        if (!PyLong_CheckExact(o0) || PyBool_Check(o0) || !PyLong_CheckExact(o1) || PyBool_Check(o1))
            return false;
        long v0 = PyLong_AsLong(o0), v1 = PyLong_AsLong(o1);
        if (PyErr_Occurred() || v0 < INT_MIN || v0 > INT_MAX || v1 < INT_MIN || v1 > INT_MAX) {
            PyErr_Clear();
            return false;
        }
        a = static_cast<int>(v0);
        b = static_cast<int>(v1);
        return true;
    }
    if (PyList_Check(obj) && PyList_GET_SIZE(obj) == 2) {
        PyObject* o0 = PyList_GET_ITEM(obj, 0);
        PyObject* o1 = PyList_GET_ITEM(obj, 1);
        if (!PyLong_CheckExact(o0) || PyBool_Check(o0) || !PyLong_CheckExact(o1) || PyBool_Check(o1))
            return false;
        long v0 = PyLong_AsLong(o0), v1 = PyLong_AsLong(o1);
        if (PyErr_Occurred() || v0 < INT_MIN || v0 > INT_MAX || v1 < INT_MIN || v1 > INT_MAX) {
            PyErr_Clear();
            return false;
        }
        a = static_cast<int>(v0);
        b = static_cast<int>(v1);
        return true;
    }
    return false;
}

AclSoleCache acl_linear_bias_sole_cache;
AclSoleCache acl_matmul_sole_cache;
AclSoleCache acl_conv2d_sole_cache;
AclSoleCache acl_ln_train_sole_cache;
AclSoleCache acl_ln_infer_sole_cache;
AclSoleCache acl_relu_sole_cache;
AclSoleCache acl_gelu_sole_cache;
AclNoCandidatesCache acl_gelu_train_empty_cache;
AclNoCandidatesCache acl_gelu_infer_empty_cache;
AclSoleCache acl_pool2d_sole_cache;

inline NanoVector acl_nv1(int64 a) {
    NanoVector v;
    v.push_back(a);
    return v;
}

inline NanoVector acl_nv2(int64 a, int64 b) {
    NanoVector v;
    v.push_back(a);
    v.push_back(b);
    return v;
}

PyObject* acl_fast_linear_impl(PyObject* x, PyObject* weight, PyObject* bias) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || amp_reg || parallel_linear_scope || !x || !weight)
        return nullptr;
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type))
        return nullptr;
    const bool has_bias = (bias != nullptr && bias != Py_None);
    if (has_bias && !PyObject_TypeCheck(bias, &PyjtVarHolder.ht_type))
        return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)
            || (has_bias && has_op_dispatch_attr(bias)))
        return nullptr;

    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    Var* wv = GET_RAW_PTR(VarHolder, weight)->var;
    Var* bv = has_bias ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
    if (acl_has_autograd_alias(xv) || acl_has_autograd_alias(wv) || acl_has_autograd_alias(bv))
        return nullptr;
    if (!var_on_acl_or_ambient(xv) || wv->placement != xv->placement
            || (bv && bv->placement != xv->placement))
        return nullptr;
    if (!xv->is_contiguous() || !wv->is_contiguous() || (bv && !bv->is_contiguous()))
        return nullptr;
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt || (bv && bv->dtype() != dt))
        return nullptr;
    const bool arp = acl_live_allow_hf32();
    if (!acl_dtype_allowed(dt, /*is_cube=*/true, arp))
        return nullptr;
    const int xdim = static_cast<int>(xv->shape.size());
    if (xdim < 1 || wv->shape.size() != 2)
        return nullptr;
    const int64 out_f = wv->shape[0];
    const int64 in_f = wv->shape[1];
    if (out_f <= 0 || in_f <= 0 || xv->shape[xdim - 1] != in_f || xv->num <= 0)
        return nullptr;
    if (bv && (bv->shape.size() != 1 || bv->shape[0] != out_f))
        return nullptr;

    static PyObject* k_neural_mod = nullptr;
    PyObject* neural_dict = sys_module_dict(k_neural_mod, "jittor.backends.acl.kernels.neural");
    if (!neural_dict) return nullptr;
    if (has_bias) {
        static PyObject* k_impl = nullptr;
        static PyObject* k_cls = nullptr;
        static PyObject* k_orig = nullptr;
        if (!k_impl) k_impl = PyUnicode_InternFromString("linear_bias_acl");
        PyObject* impl = PyDict_GetItem(neural_dict, k_impl);
        if (!acl_linear_bias_sole_cache.check("linear_bias_accumulator", impl))
            return nullptr;
        if (!acl_runner_unchanged(neural_dict, k_cls, "LinearBiasACL", k_orig, "_ORIG_LINEAR_BIAS_ACL"))
            return nullptr;
    } else {
        static PyObject* k_impl = nullptr;
        static PyObject* k_cls = nullptr;
        static PyObject* k_orig = nullptr;
        if (!k_impl) k_impl = PyUnicode_InternFromString("matmul_acl");
        PyObject* impl = PyDict_GetItem(neural_dict, k_impl);
        if (!acl_matmul_sole_cache.check("matmul", impl))
            return nullptr;
        if (!acl_runner_unchanged(neural_dict, k_cls, "MatmulACL", k_orig, "_ORIG_MATMUL_ACL"))
            return nullptr;
    }

    static auto make_mapped_matmul =
        op_constructor<VarPtr, Var*, Var*, bool, bool, bool, vector<Var*>&&>("mapped_matmul");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");

    PyTensorFrontendScope frontend(Py_TYPE(x));
    vector<Var*> bias_vec;
    if (bv) bias_vec.push_back(bv);
    VarPtr out;
    if (xdim == 2) {
        out = make_mapped_matmul(xv, wv, false, true, arp, move(bias_vec));
    } else if (xdim == 1) {
        auto flat = make_reshape(xv, acl_nv2(1, in_f));
        auto mm = make_mapped_matmul(flat.ptr, wv, false, true, arp, move(bias_vec));
        out = make_reshape(mm.ptr, acl_nv1(out_f));
    } else {
        int64 rows = 1;
        NanoVector out_shape;
        for (int i = 0; i < xdim - 1; ++i) {
            rows *= xv->shape[i];
            out_shape.push_back(xv->shape[i]);
        }
        out_shape.push_back(out_f);
        auto flat = make_reshape(xv, acl_nv2(rows, in_f));
        auto mm = make_mapped_matmul(flat.ptr, wv, false, true, arp, move(bias_vec));
        out = make_reshape(mm.ptr, out_shape);
    }
    return to_py_object<VarHolder*>(new VarHolder(move(out)));
}

PyObject* acl_fast_conv2d_impl(PyObject* x, PyObject* weight, PyObject* bias,
                               int sh, int sw, int ph, int pw, int dh, int dw, int groups) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || amp_reg || !x || !weight)
        return nullptr;
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type))
        return nullptr;
    const bool has_bias = (bias != nullptr && bias != Py_None);
    if (has_bias && !PyObject_TypeCheck(bias, &PyjtVarHolder.ht_type))
        return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)
            || (has_bias && has_op_dispatch_attr(bias)))
        return nullptr;
    if (sh <= 0 || sw <= 0 || ph < 0 || pw < 0 || dh <= 0 || dw <= 0 || groups <= 0)
        return nullptr;

    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    Var* wv = GET_RAW_PTR(VarHolder, weight)->var;
    Var* bv = has_bias ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
    if (acl_has_autograd_alias(xv) || acl_has_autograd_alias(wv) || acl_has_autograd_alias(bv))
        return nullptr;
    if (!var_on_acl_or_ambient(xv) || wv->placement != xv->placement
            || (bv && bv->placement != xv->placement))
        return nullptr;
    if (!xv->is_contiguous() || !wv->is_contiguous() || (bv && !bv->is_contiguous()))
        return nullptr;
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt || (bv && bv->dtype() != dt))
        return nullptr;
    const bool arp = acl_live_allow_hf32();
    if (!acl_dtype_allowed(dt, /*is_cube=*/true, arp))
        return nullptr;
    if (xv->shape.size() != 4 || wv->shape.size() != 4)
        return nullptr;
    const int64 out_c = wv->shape[0];
    if (xv->shape[0] <= 0 || out_c <= 0 || (out_c % groups) != 0
            || xv->shape[1] != wv->shape[1] * groups)
        return nullptr;
    if (wv->shape[2] <= 0 || wv->shape[3] <= 0 || xv->shape[2] <= 0 || xv->shape[3] <= 0)
        return nullptr;
    if (bv && (bv->shape.size() != 1 || bv->shape[0] != out_c))
        return nullptr;
    const int64 num_h = xv->shape[2] + 2 * ph - dh * (wv->shape[2] - 1) - 1;
    const int64 num_w = xv->shape[3] + 2 * pw - dw * (wv->shape[3] - 1) - 1;
    if (num_h < 0 || num_w < 0)
        return nullptr;
    const int64 oh = num_h / sh + 1;
    const int64 ow = num_w / sw + 1;
    if (oh <= 0 || ow <= 0)
        return nullptr;

    static PyObject* k_neural_mod = nullptr;
    static PyObject* k_conv_mod = nullptr;
    static PyObject* k_impl = nullptr;
    static PyObject* k_cls = nullptr;
    static PyObject* k_orig = nullptr;
    PyObject* neural_dict = sys_module_dict(k_neural_mod, "jittor.backends.acl.kernels.neural");
    if (!neural_dict) return nullptr;
    if (!k_impl) k_impl = PyUnicode_InternFromString("conv_acl");
    if (!acl_conv2d_sole_cache.check("conv2d", PyDict_GetItem(neural_dict, k_impl)))
        return nullptr;
    if (!acl_runner_unchanged(neural_dict, k_cls, "ConvACL", k_orig, "_ORIG_CONV_ACL"))
        return nullptr;
    if (!acl_op_emit_unchanged(k_conv_mod, "jittor.backends.acl.kernels.ops.conv_op"))
        return nullptr;

    static auto make_mapped_conv2d =
        op_constructor<VarPtr, Var*, Var*, vector<Var*>&&, NanoVector, NanoVector,
                       NanoVector, int, bool>("mapped_conv2d");
    PyTensorFrontendScope frontend(Py_TYPE(x));
    vector<Var*> bias_vec;
    if (bv) bias_vec.push_back(bv);
    auto out = make_mapped_conv2d(
        xv, wv, move(bias_vec),
        acl_nv2(sh, sw), acl_nv2(ph, pw), acl_nv2(dh, dw),
        groups, arp);
    return to_py_object<VarHolder*>(new VarHolder(move(out)));
}

PyObject* acl_fast_layer_norm_impl(PyObject* x, int64 hidden,
                                   PyObject* weight, PyObject* bias, double eps) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || amp_reg || !x || !weight || !bias || hidden <= 0
            || !std::isfinite(eps) || eps < 0.0)
        return nullptr;
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(bias, &PyjtVarHolder.ht_type))
        return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight) || has_op_dispatch_attr(bias))
        return nullptr;

    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    Var* wv = GET_RAW_PTR(VarHolder, weight)->var;
    Var* bv = GET_RAW_PTR(VarHolder, bias)->var;
    if (acl_has_autograd_alias(xv) || acl_has_autograd_alias(wv) || acl_has_autograd_alias(bv))
        return nullptr;
    if (!var_on_acl_or_ambient(xv) || wv->placement != xv->placement
            || bv->placement != xv->placement)
        return nullptr;
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt || bv->dtype() != dt)
        return nullptr;
    if (!acl_dtype_allowed(dt, /*is_cube=*/false, /*arp=*/false))
        return nullptr;
    const int rank = static_cast<int>(xv->shape.size());
    if (rank < 1 || xv->num <= 0 || xv->shape[rank - 1] != hidden
            || wv->shape.size() != 1 || wv->shape[0] != hidden
            || bv->shape.size() != 1 || bv->shape[0] != hidden)
        return nullptr;

    static PyObject* k_norm_mod = nullptr;
    static PyObject* k_norms_op = nullptr;
    static PyObject* k_impl = nullptr;
    static PyObject* k_cls = nullptr;
    static PyObject* k_orig = nullptr;
    PyObject* norm_dict = sys_module_dict(k_norm_mod, "jittor.backends.acl.kernels.normalization");
    if (!norm_dict) return nullptr;
    if (!k_impl) k_impl = PyUnicode_InternFromString("layer_norm_acl");
    PyObject* impl = PyDict_GetItem(norm_dict, k_impl);
    const bool need_grad = !runtime_flag_no_grad()
        && (GET_RAW_PTR(VarHolder, x)->get_requires_grad()
            || GET_RAW_PTR(VarHolder, weight)->get_requires_grad()
            || GET_RAW_PTR(VarHolder, bias)->get_requires_grad());
    if (need_grad) {
        if (!acl_ln_train_sole_cache.check("nn.layer_norm.training", impl))
            return nullptr;
    } else {
        if (!acl_ln_infer_sole_cache.check("nn.layer_norm.inference", impl))
            return nullptr;
    }
    if (!acl_runner_unchanged(norm_dict, k_cls, "LayerNormACL", k_orig, "_ORIG_LAYER_NORM_ACL"))
        return nullptr;
    if (!acl_op_emit_unchanged(k_norms_op, "jittor.backends.acl.kernels.ops.norms_op"))
        return nullptr;

    PyTensorFrontendScope frontend(Py_TYPE(x));
    const NanoVector norm_shape = acl_nv1(hidden);

    // Fused Residual Add + LayerNorm (mirrors norms_op.py:_try_fused_add_layer_norm_acl).
    PyObject* norms_dict = sys_module_dict(k_norms_op, "jittor.backends.acl.kernels.ops.norms_op");
    static PyObject* k_fused_en = nullptr;
    if (!k_fused_en) k_fused_en = PyUnicode_InternFromString("_FUSED_ADD_LN_ENABLED");
    PyObject* fused_en = norms_dict ? PyDict_GetItem(norms_dict, k_fused_en) : nullptr;
    int fused_truth = 0;
    if (fused_en && fused_en != Py_False && fused_en != Py_None) {
        fused_truth = PyObject_IsTrue(fused_en);
        if (fused_truth < 0) { PyErr_Clear(); fused_truth = 0; }
    }
    if (fused_truth == 1
            && !xv->is_finished() && xv->input()
            && wv->is_contiguous() && bv->is_contiguous()) {
        auto* bop = dynamic_cast<BinaryOp*>(xv->input());
        if (bop && bop->ns == ns_add && bop->x && bop->y) {
            const bool no_grad_flag = runtime_flag_no_grad();
            const bool replaceable = no_grad_flag
                ? can_replace_pending_var(x, nullptr)
                : (!xv->is_stop_grad() && !acl_var_has_retained_or_hook(x)
                   && can_replace_pending_var_training(x));
            if (replaceable
                    && (no_grad_flag || !(bop->x->is_stop_grad() && bop->y->is_stop_grad()))
                    && bop->x->shape == xv->shape && bop->y->shape == xv->shape
                    && bop->x->dtype() == dt && bop->y->dtype() == dt
                    && bop->x->is_contiguous() && bop->y->is_contiguous()
                    && bop->x->placement == xv->placement
                    && bop->y->placement == xv->placement) {
                static auto make_mapped_add_ln =
                    op_constructor<vector<VarPtr>, Var*, Var*, Var*, Var*, NanoVector, double>(
                        "mapped_add_layer_norm");
                auto res = make_mapped_add_ln(bop->x, bop->y, wv, bv, norm_shape, eps);
                if (res.size() >= 2) {
                    NullablePyObj x_out_obj(to_py_object<VarHolder*>(new VarHolder(move(res[1]))));
                    if (!x_out_obj.obj) return nullptr;
                    const bool swapped = no_grad_flag
                        ? replace_pending_var(x, x_out_obj.obj, nullptr)
                        : replace_pending_var_training(x, x_out_obj.obj);
                    if (swapped)
                        return to_py_object<VarHolder*>(new VarHolder(move(res[0])));
                }
            }
        }
    }

    static auto make_mapped_ln =
        op_constructor<vector<VarPtr>, Var*, Var*, Var*, NanoVector, double>("mapped_layer_norm");
    auto res = make_mapped_ln(xv, wv, bv, norm_shape, eps);
    return to_py_object<VarHolder*>(new VarHolder(move(res[0])));
}

PyObject* acl_fast_relu_impl(PyObject* x) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || amp_reg || !x || !PyObject_TypeCheck(x, &PyjtVarHolder.ht_type))
        return nullptr;
    if (has_op_dispatch_attr(x))
        return nullptr;
    static PyObject* k_fuse_act = nullptr;
    if (!acl_residual_offers_empty() || has_any_dict_attr(x, k_fuse_act, "_fuse_activation"))
        return nullptr;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (acl_has_autograd_alias(xv) || !var_on_acl_or_ambient(xv)
            || !acl_dtype_allowed(xv->dtype(), false, false))
        return nullptr;

    static PyObject* k_neural_mod = nullptr;
    static PyObject* k_relu_mod = nullptr;
    static PyObject* k_impl = nullptr;
    static PyObject* k_cls = nullptr;
    static PyObject* k_orig = nullptr;
    PyObject* neural_dict = sys_module_dict(k_neural_mod, "jittor.backends.acl.kernels.neural");
    if (!neural_dict) return nullptr;
    if (!k_impl) k_impl = PyUnicode_InternFromString("relu");
    if (!acl_relu_sole_cache.check("nn.relu", PyDict_GetItem(neural_dict, k_impl)))
        return nullptr;
    if (!acl_runner_unchanged(neural_dict, k_cls, "ReLUACL", k_orig, "_ORIG_RELU_ACL"))
        return nullptr;
    if (!acl_op_emit_unchanged(k_relu_mod, "jittor.backends.acl.kernels.ops.relu_op"))
        return nullptr;

    static auto make_mapped_relu = op_constructor<VarPtr, Var*>("mapped_relu");
    PyTensorFrontendScope frontend(Py_TYPE(x));
    return to_py_object<VarHolder*>(new VarHolder(make_mapped_relu(xv)));
}

PyObject* acl_fast_gelu_impl(PyObject* x, bool is_tanh) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || amp_reg || !x || !PyObject_TypeCheck(x, &PyjtVarHolder.ht_type))
        return nullptr;
    if (has_op_dispatch_attr(x))
        return nullptr;
    static PyObject* k_fuse_act = nullptr;
    if (!acl_residual_offers_empty() || has_any_dict_attr(x, k_fuse_act, "_fuse_activation"))
        return nullptr;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (acl_has_autograd_alias(xv) || !var_on_acl_or_ambient(xv)
            || !acl_dtype_allowed(xv->dtype(), false, false))
        return nullptr;
    if (is_tanh && xv->dtype() == ns_bfloat16)
        return nullptr;

    static PyObject* k_neural_mod = nullptr;
    static PyObject* k_gelu_mod = nullptr;
    static PyObject* k_impl = nullptr;
    static PyObject* k_cls = nullptr;
    static PyObject* k_orig = nullptr;
    PyObject* neural_dict = sys_module_dict(k_neural_mod, "jittor.backends.acl.kernels.neural");
    if (!neural_dict) return nullptr;
    if (!k_impl) k_impl = PyUnicode_InternFromString("gelu_acl");
    if (!acl_gelu_sole_cache.check("nn.gelu", PyDict_GetItem(neural_dict, k_impl)))
        return nullptr;
    if (!acl_gelu_train_empty_cache.check("nn.gelu.training")
            || !acl_gelu_infer_empty_cache.check("nn.gelu.inference"))
        return nullptr;
    if (!acl_runner_unchanged(neural_dict, k_cls, "GeluACL", k_orig, "_ORIG_GELU_ACL"))
        return nullptr;
    if (!acl_op_emit_unchanged(k_gelu_mod, "jittor.backends.acl.kernels.ops.gelu_op"))
        return nullptr;

    static auto make_mapped_gelu = op_constructor<VarPtr, Var*, bool>("mapped_gelu");
    PyTensorFrontendScope frontend(Py_TYPE(x));
    return to_py_object<VarHolder*>(new VarHolder(make_mapped_gelu(xv, is_tanh)));
}

PyObject* acl_fast_max_pool2d_impl(PyObject* x, int kh, int kw, int sh, int sw,
                                   int ph, int pw, bool ceil_mode, bool return_indices) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || amp_reg || !x || !PyObject_TypeCheck(x, &PyjtVarHolder.ht_type))
        return nullptr;
    if (return_indices || ceil_mode)
        return nullptr;
    if (has_op_dispatch_attr(x))
        return nullptr;
    if (acl_soc_caps().is_310p)
        return nullptr;
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0
            || ph * 2 > kh || pw * 2 > kw)
        return nullptr;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (acl_has_autograd_alias(xv) || !var_on_acl_or_ambient(xv) || xv->shape.size() != 4
            || !acl_dtype_allowed(xv->dtype(), false, false))
        return nullptr;
    if (xv->shape[0] <= 0 || xv->shape[1] <= 0 || xv->shape[2] <= 0 || xv->shape[3] <= 0
            || xv->shape[2] + 2 * ph < kh || xv->shape[3] + 2 * pw < kw)
        return nullptr;

    static PyObject* k_neural_mod = nullptr;
    static PyObject* k_pool_mod = nullptr;
    static PyObject* k_impl = nullptr;
    static PyObject* k_cls = nullptr;
    static PyObject* k_orig = nullptr;
    PyObject* neural_dict = sys_module_dict(k_neural_mod, "jittor.backends.acl.kernels.neural");
    if (!neural_dict) return nullptr;
    if (!k_impl) k_impl = PyUnicode_InternFromString("pool_acl");
    if (!acl_pool2d_sole_cache.check("nn.pool2d", PyDict_GetItem(neural_dict, k_impl)))
        return nullptr;
    if (!acl_runner_unchanged(neural_dict, k_cls, "PoolACL", k_orig, "_ORIG_POOL_ACL"))
        return nullptr;
    if (!acl_op_emit_unchanged(k_pool_mod, "jittor.backends.acl.kernels.ops.pool_op"))
        return nullptr;
    // Also honor tests that monkeypatch jt.Function or pool_op._pool_fast_call / PoolACL.
    PyObject* pool_dict = sys_module_dict(k_pool_mod, "jittor.backends.acl.kernels.ops.pool_op");
    static PyObject* k_orig_fn = nullptr;
    static PyObject* k_jt_mod = nullptr;
    static PyObject* k_fn = nullptr;
    if (!k_orig_fn) k_orig_fn = PyUnicode_InternFromString("_ORIG_FUNCTION");
    if (!k_fn) k_fn = PyUnicode_InternFromString("Function");
    PyObject* jt_dict = sys_module_dict(k_jt_mod, "jittor");
    if (!pool_dict || !jt_dict
            || PyDict_GetItem(pool_dict, k_orig_fn) != PyDict_GetItem(jt_dict, k_fn))
        return nullptr;

    static auto make_mapped_max_pool2d =
        op_constructor<vector<VarPtr>, Var*, NanoVector, NanoVector,
                       NanoVector, NanoVector, bool, bool>("mapped_max_pool2d");
    PyTensorFrontendScope frontend(Py_TYPE(x));
    auto res = make_mapped_max_pool2d(
        xv, acl_nv2(kh, kw), acl_nv2(sh, sw),
        acl_nv2(ph, pw), acl_nv2(1, 1), false, false);
    return to_py_object<VarHolder*>(new VarHolder(move(res[0])));
}
// The fused RMS norm `_standard_rms_norm` reaches on an inference call.
PyObject* rms_inference_impl = nullptr;
PyObject* rms_source_fn = nullptr;
PyObject* add_rms_source_fn = nullptr;
PyObject* sandwich_rms_source_fn = nullptr;
PyObject* rms_add_source_fn = nullptr;
bool sandwich_rms_lookup_tried = false;
std::map<std::tuple<int64, uint32, bool, bool>, const string*> add_rms_sources;
std::map<std::tuple<int64, uint32, bool, bool, bool>, const string*> sandwich_rms_sources;
std::map<std::tuple<int64, uint32, bool>, const string*> rms_add_sources;
PyObject* gated_mlp_verify_fn = nullptr;
PyObject* gated_mlp_cuda_fn = nullptr;
PyObject* gated_mlp_record_fn = nullptr;
bool gated_mlp_lookup_tried = false;
bool acl_possible = true;
PyObject* rms_training_name = nullptr;
PyObject* rms_inference_name = nullptr;
// `lt_linear_cuda`'s header and its (cached) source function, and the sources
// it gave, per (rows, cin, cout, half precision).
// `jittor.nn.Conv.execute` and what `select_kernel("conv2d")` answers with
// cuDNN (`_try_cudnn_conv2d`); the cuDNN backend module, for its
// `channels_last_activations` switch; and the key a weight keeps its OHWI
// filter under. See `conv2d_inference`.
PyObject* conv_execute = nullptr;
PyObject* conv1d_execute = nullptr;
PyObject* conv_cudnn_kernel = nullptr;
PyObject* conv2d_allowed_kernels = nullptr;
PyObject* conv1d_width_kernel = nullptr;
uint64_t conv2d_subset_epoch = 0;
bool conv2d_subset_ok = false;
uint64_t conv1d_width_epoch = 0;
bool conv1d_width_ok = false;

bool conv2d_builtin_kernels_ok() {
    if (!conv_cudnn_kernel || !conv2d_allowed_kernels) return false;
    uint64_t cur = kernel_registry_epoch();
    if (conv2d_subset_epoch != cur) {
        conv2d_subset_epoch = cur;
        conv2d_subset_ok = kernel_cuda_candidates_subset(
            "conv2d", conv_cudnn_kernel, conv2d_allowed_kernels);
    }
    return conv2d_subset_ok;
}

bool conv1d_width_kernels_ok() {
    uint64_t cur = kernel_registry_epoch();
    if (conv1d_width_epoch != cur) {
        conv1d_width_epoch = cur;
        conv1d_width_ok = kernel_cuda_has_no_candidates("conv1d_width")
            || (conv1d_width_kernel
                && kernel_cuda_sole_candidate("conv1d_width", conv1d_width_kernel));
    }
    return conv1d_width_ok;
}
PyObject* cudnn_backend = nullptr;
PyObject* conv_filter_key = nullptr;
PyObject* conv2d_name = nullptr;
PyObject* depthwise_kwargs = nullptr;
// `jittor.nn.BatchNorm.execute` and the key the tracked variance keeps the
// inference scale and shift under. See `batch_norm_eval_channels_last`.
PyObject* batch_norm_execute = nullptr;
PyObject* bn_coefficients_key = nullptr;
// `jittor.nn.Dropout.execute`, which hands its input back when it is not
// training (or p is 0): see `dropout_passthrough`.
PyObject* dropout_execute = nullptr;
// `_FunctionModule.execute`, which `nn.ReLU` runs; `jittor.nn` and the
// `relu` it is expected to find there; the activation offers a pass that
// makes the input may have left (`_RESIDUAL_OFFERS`); and the warnings
// `_arg_policy` has given. See `relu_module`.
PyObject* function_module_execute = nullptr;
PyObject* nn_namespace = nullptr;
PyObject* relu_function = nullptr;
PyObject* silu_function = nullptr;
PyObject* residual_offers = nullptr;
PyObject* arg_policy_warned = nullptr;
PyObject* function_name_key = nullptr;
PyObject* fuse_activation_key = nullptr;
// `jittor.nn.GroupNorm.execute`, `jittor.nn.group_norm` as bound, the kernel
// `select_kernel("nn.group_norm")` answers with by default (the backend hook
// `group_norm` calls first is that same selection), `_group_norm_nhwc_source`,
// the activations it can fuse, and `functools.partial`. See
// `group_norm_inference`.
PyObject* group_norm_execute = nullptr;
PyObject* group_norm_function = nullptr;
PyObject* group_norm_kernel = nullptr;
PyObject* group_norm_source_fn = nullptr;
PyObject* group_norm_activations = nullptr;
PyObject* group_norm_build_fn = nullptr;
PyObject* partial_type = nullptr;
PyObject* group_norm_name = nullptr;
PyObject* lt_linear_header = nullptr;
PyObject* lt_linear_source_fn = nullptr;
PyObject* lt_linear_act_build_fn = nullptr;
std::map<std::tuple<int64, int64, int64, bool, bool, string>, const string*> lt_linear_sources;
string lt_linear_header_text;
auto make_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&, string&&,
    vector<string>&&, string&&, string&&, vector<string>&&, string&&, DataMap&&, string&&>("code");
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");
// Source per hidden size, as `_rms_norm_source` formats it (eps passed via DataMap).
std::map<int64, const string*> rms_sources;
// `jittor.nn.LayerNorm.execute`, the implementation registered for
// "nn.layer_norm.inference" and `layer_norm_cuda._affine_source`; see
// `layer_norm_inference`.
PyObject* layer_norm_execute = nullptr;
PyObject* layer_norm_impl = nullptr;
PyObject* layer_norm_source_fn = nullptr;
PyObject* layer_norm_weight_only_source_fn = nullptr;
PyObject* residual_layer_norm_source_fn = nullptr;
PyObject* layer_norm_name = nullptr;
std::map<std::tuple<int64, bool, bool>, const string*> layer_norm_sources;
// Map of (hidden, clipped, narrow, has_bias, const_bounds, has_rscale) -> compiled source token.
std::map<std::tuple<int64, bool, bool, bool, bool, bool>, const string*> residual_layer_norm_sources;

// Keep fixed dictionary keys, never the values: hooks and module attributes
// may change between calls and must be read from the live dictionary.
PyObject* hook_keys[5] = {};
PyObject* fsdp_state_key = nullptr;
PyObject* threshold_key = nullptr;
PyObject* call_depth_key = nullptr;
PyObject* call_depth_state_cached = nullptr;
unsigned int module_cls_depth_version = 0;
PyObject* call_depth_slot_key = nullptr;
PyObject* weight_key = nullptr;
PyObject* bias_key = nullptr;
PyObject* getattribute_key = nullptr;
PyObject* getattr_key = nullptr;
PyObject* linear_input_keys[6] = {};

PyObject* interned(PyObject*& slot, const char* text) {
    if (!slot) slot = PyUnicode_InternFromString(text);
    return slot;
}

PyObject* name_weight() { return interned(weight_key, "weight"); }
PyObject* name_bias() { return interned(bias_key, "bias"); }

enum class FastExecuteKind : uint8_t {
    None = 0,
    Linear,
    Conv,
    Conv1d,
    BatchNorm,
    LayerNorm,
    Dropout,
    FunctionModule,
    GroupNorm,
};

enum class FastActKind : uint8_t {
    None = 0,
    ReLU,
    SiLU,
    GELU,
};

struct TypeInfo {
    PyObject* tensor_type = nullptr;
    PyObject* native_call = nullptr;
    bool frontend_dispatch = false;
    unsigned int dispatch_version = 0;
    // `_prefer_forward(type)`: the class's own forward wins over an
    // inherited execute. Asked once, as the Python side caches it per class.
    bool prefer_forward = false;
    // The class is named like an RMS norm `_standard_rms_norm` may take.
    bool rms_named = false;
    // Cached class-level dispatch targets, valid while tp_version_tag == dispatch_version.
    FastExecuteKind fast_execute = FastExecuteKind::None;
    FastActKind fast_act = FastActKind::None;
    PyObject* cached_forward = nullptr;  // borrowed from type dict while dispatch_version holds
    PyObject* act_name = nullptr;        // borrowed from type dict while dispatch_version holds
    // Cached RMSNorm attribute-lookup state, invalidated on tp_version_tag change.
    bool rms_plain_lookup = false;
    bool rms_no_class_options = false;
    unsigned int rms_lookup_version = 0;
    // Cached structural gated-MLP classification (0=unknown, 1=no, 2=yes).
    uint8_t gated_mlp_kind = 0;
    // Cached tanh-GELU activation module classification (0=unknown, 1=no, 2=tanh GELU).
    uint8_t gelu_module_kind = 0;
    // Cached GlobalResponseNorm module classification (0=unknown, 1=no, 2=GRN).
    uint8_t grn_module_kind = 0;
};
// Dropped when the type is collected.
std::unordered_map<PyTypeObject*, TypeInfo> type_info;
PyTypeObject* last_type_key = nullptr;
TypeInfo* last_type_info = nullptr;

void release(TypeInfo& info) {
    Py_XDECREF(info.tensor_type);
    Py_XDECREF(info.native_call);
    info.tensor_type = info.native_call = nullptr;
}

void forget_type_info(PyObject* type) {
    if (last_type_key == (PyTypeObject*)type) {
        last_type_key = nullptr;
        last_type_info = nullptr;
    }
    auto found = type_info.find((PyTypeObject*)type);
    if (found == type_info.end()) return;
    TypeInfo info = found->second;
    type_info.erase(found);
    release(info);
}

void assign_ref(PyObject*& slot, PyObject* value) {
    Py_XINCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

PyObject* forward_key = nullptr;
PyObject* execute_key = nullptr;
PyObject* name_forward() { return interned(forward_key, "forward"); }
PyObject* name_execute() { return interned(execute_key, "execute"); }

void refresh_frontend_dispatch(PyTypeObject* type, TypeInfo& info) {
    if (info.dispatch_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && info.dispatch_version == type->tp_version_tag) return;
    // FX installs a temporary _dispatch_call on the frontend classes. A
    // previously warmed model must still reach that tracing hook.
    PyObject* raw_dispatch = PyObject_GetAttrString((PyObject*)type, "_dispatch_call");
    if (!raw_dispatch) PyErr_Clear();
    PyObjHolder own_dispatch;
    own_dispatch.obj = raw_dispatch;
    info.frontend_dispatch = own_dispatch.obj && own_dispatch.obj == dispatch_call;
    info.cached_forward = info.prefer_forward ? _PyType_Lookup(type, name_forward()) : nullptr;
    PyObject* execute = _PyType_Lookup(type, name_execute());
    info.fast_execute = FastExecuteKind::None;
    info.fast_act = FastActKind::None;
    info.act_name = nullptr;
    info.gated_mlp_kind = 0;
    info.gelu_module_kind = 0;
    info.grn_module_kind = 0;
    if (execute) {
        if (execute == linear_execute) info.fast_execute = FastExecuteKind::Linear;
        else if (execute == conv_execute) info.fast_execute = FastExecuteKind::Conv;
        else if (conv1d_execute && execute == conv1d_execute) info.fast_execute = FastExecuteKind::Conv1d;
        else if (execute == batch_norm_execute) info.fast_execute = FastExecuteKind::BatchNorm;
        else if (execute == layer_norm_execute) info.fast_execute = FastExecuteKind::LayerNorm;
        else if (execute == dropout_execute) info.fast_execute = FastExecuteKind::Dropout;
        else if (execute == function_module_execute) {
            info.fast_execute = FastExecuteKind::FunctionModule;
            if (!function_name_key) function_name_key = PyUnicode_InternFromString("_function_name");
            PyObject* aname = _PyType_Lookup(type, function_name_key);
            if (aname && PyUnicode_Check(aname)) {
                info.act_name = aname;
                if (PyUnicode_CompareWithASCIIString(aname, "relu") == 0)
                    info.fast_act = FastActKind::ReLU;
                else if (PyUnicode_CompareWithASCIIString(aname, "silu") == 0)
                    info.fast_act = FastActKind::SiLU;
                else if (PyUnicode_CompareWithASCIIString(aname, "gelu") == 0)
                    info.fast_act = FastActKind::GELU;
            } else {
                PyErr_Clear();
            }
        } else if (execute == group_norm_execute) {
            info.fast_execute = FastExecuteKind::GroupNorm;
        }
    }
    info.dispatch_version = PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
        ? type->tp_version_tag : 0;
}

TypeInfo& info_of(PyTypeObject* type) {
    if (type == last_type_key && last_type_info) {
        refresh_frontend_dispatch(type, *last_type_info);
        return *last_type_info;
    }
    auto found = type_info.find(type);
    if (found != type_info.end()) {
        refresh_frontend_dispatch(type, found->second);
        last_type_key = type;
        last_type_info = &found->second;
        return found->second;
    }
    TypeInfo info;
    PyObjHolder owner(PyObject_GetAttrString((PyObject*)type, "_nn_frontend_owner"));
    info.tensor_type = PyObject_GetAttrString(owner.obj, "tensor_type");
    PyObjHolder native(PyObject_GetAttrString(owner.obj, "native_module"));
    info.native_call = PyObject_GetAttrString(native.obj, "__call__");
    if (!info.tensor_type || !info.native_call)
        throw std::runtime_error("torch frontend module type without its owner");
    if (prefer_forward_fn) {
        PyObjHolder prefer(PyObject_CallFunctionObjArgs(prefer_forward_fn, (PyObject*)type, nullptr));
        info.prefer_forward = PyObject_IsTrue(prefer.obj) == 1;
    }
    refresh_frontend_dispatch(type, info);
    string name = type->tp_name;
    auto ends_with = [&](const string& suffix) {
        return name.size() >= suffix.size()
            && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    info.rms_named = (ends_with("RMSNorm") && !ends_with("RMSNormGated"))
        || (info.prefer_forward && ends_with("LayerNorm"));
    try {
        on_type_collected((PyObject*)type, forget_type_info);
    } catch (...) {
        release(info);
        throw;
    }
    auto& ref = type_info.emplace(type, info).first->second;
    last_type_key = type;
    last_type_info = &ref;
    return ref;
}

PyObject* first_var(PyObject* args, PyObject* kwargs) {
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* value = PyTuple_GET_ITEM(args, i);
        if (PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)) return value;
    }
    if (kwargs) {
        PyObject *key, *value;
        Py_ssize_t pos = 0;
        while (PyDict_Next(kwargs, &pos, &key, &value))
            if (PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)) return value;
    }
    return nullptr;
}

// Whether `module` takes the frontend's own dispatch with nothing to do on
// the way there.
bool shortcut(PyObject* module, const TypeInfo& info) {
    if (!info.frontend_dispatch) return false;
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (!dict) return false;
    const char* hooks[] = {"_forward_pre_hooks", "_forward_hooks",
                          "_input_backward_hooks", "_output_backward_hooks",
                          "_full_backward_hooks"};
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); ++i) {
        PyObject* table = PyDict_GetItem(dict, interned(hook_keys[i], hooks[i]));
        if (!table) continue;
        if (PyDict_CheckExact(table)
                || (ordered_dict_type && (PyObject*)Py_TYPE(table) == ordered_dict_type)) {
            if (PyDict_GET_SIZE(table) != 0) return false;
        } else {
            Py_INCREF(dict);
            PyObjHolder dict_holder(dict);
            if (PyObject_IsTrue(table)) return false;
        }
    }
    if (PyDict_GetItem(dict, interned(fsdp_state_key, "_fsdp_state"))) return false;
    PyObject* depth_borrowed = nullptr;
    if (call_depth_state_cached && module_cls_depth_version && PyType_Check(module_cls)
            && PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG)
            && ((PyTypeObject*)module_cls)->tp_version_tag == module_cls_depth_version) {
        depth_borrowed = call_depth_state_cached;
    } else if (PyType_Check(module_cls)) {
        depth_borrowed = _PyType_Lookup(
            (PyTypeObject*)module_cls, interned(call_depth_key, "_call_depth"));
        if (depth_borrowed && depth_borrowed == call_depth_state_cached
                && PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG)) {
            module_cls_depth_version = ((PyTypeObject*)module_cls)->tp_version_tag;
        }
    }
    if (depth_borrowed && depth_borrowed == call_depth_state_cached) {
        PyObject* raw_d = PyObject_GetAttr(
            depth_borrowed, interned(call_depth_slot_key, "depth"));
        if (!raw_d) { PyErr_Clear(); return false; }
        PyObjHolder d(raw_d);
        if (!PyObject_IsTrue(d.obj)) return false;
    } else {
        PyObject* raw_depth = PyObject_GetAttr(
            module_cls, interned(call_depth_key, "_call_depth"));
        if (!raw_depth) { PyErr_Clear(); return false; }
        PyObjHolder depth(raw_depth);
        if (!PyObject_IsTrue(depth.obj)) return false;
    }
    PyObjHolder id(PyLong_FromVoidPtr(module));
    int done = PySet_Contains(published, id.obj);
    if (done <= 0) { PyErr_Clear(); return false; }
    PyObject* threshold = PyDict_GetItem(pipeline, interned(threshold_key, "threshold"));
    if (!threshold || !PyLong_Check(threshold) || PyLong_AsLong(threshold) > 0) return false;
    return true;
}

PyObject* call_with(PyObject* fn, PyObject* module, PyObject* args, PyObject* kwargs) {
    Py_ssize_t n = PyTuple_GET_SIZE(args);
#if PY_VERSION_HEX >= 0x03090000
    // The caller owns module and args throughout this call. Borrow their
    // references instead of allocating a tuple and refcounting every argument
    // again at each nested module boundary. VectorcallDict also supports
    // arbitrary callables through CPython's ordinary call fallback.
    PyObject* local[8];
    vector<PyObject*> large;
    PyObject** values = local;
    if (n + 1 > 8) {
        large.resize(n + 1);
        values = large.data();
    }
    values[0] = module;
    for (Py_ssize_t i = 0; i < n; ++i)
        values[i + 1] = PyTuple_GET_ITEM(args, i);
    GraphLockSuspend python_call;
    return PyObject_VectorcallDict(fn, values, size_t(n + 1), kwargs);
#else
    PyObjHolder full(PyTuple_New(n + 1));
    Py_INCREF(module);
    PyTuple_SET_ITEM(full.obj, 0, module);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* value = PyTuple_GET_ITEM(args, i);
        Py_INCREF(value);
        PyTuple_SET_ITEM(full.obj, i + 1, value);
    }
    // A module's forward is Python, and the bulk of a model's: the batch on
    // the worker thread, if any, may take the graph lock meanwhile.
    GraphLockSuspend python_call;
    return PyObject_Call(fn, full.obj, kwargs);
#endif
}

bool is_var(PyObject* value) {
    return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

// The first Var this module owns that carries an explicit placement, or
// nullptr. The placement reference for a forward whose first tensor argument
// has none: the choice is open then, and the module's own parameters are the
// operands that cannot follow the input.
Var* first_placed_module_var(PyObject* module) {
    PyObject** dictptr = _PyObject_GetDictPtr(module);
    if (!dictptr || !*dictptr) return nullptr;
    PyObject *key, *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(*dictptr, &pos, &key, &value)) {
        if (!is_var(value)) continue;
        Var* var = GET_RAW_PTR(VarHolder, value)->var;
        if (var->placement.explicit_backend) return var;
    }
    return nullptr;
}

// `nn.Linear` without a bias, as `jittor.nn.Linear.execute` computes it --
void maybe_fuse_post_norm_residual(PyObject* x);

// `matmul_transpose` straight into the cuBLAS relay -- when the dispatcher
// would pick that relay. nullptr when anything else would happen.
PyObject* linear_without_bias(PyObject* module, PyObject* dict, PyObject* x) {
    if (!matmul_kernel || !dict || !is_var(x)) return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!weight || !is_var(weight) || (bias && bias != Py_None)) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    int rank = a->shape.size();
    if (w->shape.size() != 2 || rank < 2 || a->shape[rank - 1] != w->shape[1]) return nullptr;
    if (a->dtype() != w->dtype() || !a->dtype().is_float()) return nullptr;
    // A large product that records gradients goes to `nn.Linear.execute`,
    // whose training route may time cuBLASLt's candidates for its three GEMMs
    // (`lt_linear_train_cuda` applies its own, possibly larger size floor): for a Qwen3 MLP's
    // weight gradient the heuristic pick taken here ran 219 us, the best
    // candidate 172. That route makes its own checks and falls back to this
    // same product.
    if (runtime_flag_use_cuda() && !amp_reg) {
        int64 cin = w->shape[1], cout = w->shape[0];
        int64 rows = cin ? a->num / cin : 0;
        if (!runtime_flag_no_grad() && !w->is_stop_grad()) {
            int64 min_product = int64(1) << (a->dtype() == ns_float32 ? 30 : 28);
            if (rows >= 1024 && rows * cout * cin >= min_product) return nullptr;
            if (keep_graph == 2 && rows >= 64
                    && (rows * cout * cin >= (int64(1) << 26)
                        || ((a->dtype() == ns_bfloat16 || a->dtype() == ns_float16)
                            && std::min(cin, cout) >= 8
                            && rows * cout * cin >= (int64(1) << 23))))
                return nullptr;
        } else if (runtime_flag_no_grad() && keep_graph == 2
                && (a->dtype() == ns_float16 || a->dtype() == ns_bfloat16)
                && ((rows >= 16 && std::min(cin, cout) >= 128
                     && rows * cout * cin >= (int64(1) << 25))
                    || (rows == 1 && cout >= 16384 && cin >= 512 && cin <= 4096
                        && (cin % 8) == 0))) {
            return nullptr;
        }
    }
    // `matmul_transpose` hands a batched input over flattened in place only
    // when its buffer is dense.
    if (rank > 2 && !a->is_contiguous()) return nullptr;
    const bool native_provider = runtime_flag_no_grad() && a->placement.explicit_backend
        && a->placement.device.backend == BackendId::Cuda && a->placement == w->placement
        && cublas_select_cache.check(matmul_kernel, a->dtype());
    if (PyErr_Occurred()) return nullptr;
    bool fast_cuda_ok = native_provider || (runtime_flag_use_cuda()
        && accelerator_backend_id() == BackendId::Cuda
        && var_on_cuda_or_ambient(a) && var_on_cuda_or_ambient(w)
        && !(a->dtype() == ns_float32 && (amp_reg & (amp_prefer16 | amp_prefer_bfloat16)))
        && has_op("cublas_matmul")
        && matmul_sole_cache.check("matmul", matmul_kernel));
    if (!fast_cuda_ok) {
        PyObjHolder zero(PyLong_FromLong(0)), one(PyLong_FromLong(1));
        PyObjHolder call_args(PyTuple_Pack(4, x, weight, zero.obj, one.obj));
        PyObjHolder kernel(kernel_select(matmul_name, call_args.obj, nullptr));
        if (kernel.obj != matmul_kernel) return nullptr;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    if (native_provider) {
        if (auto output = cuda_inference_row_linear(a, w))
            return to_py_object<VarHolder*>(new VarHolder(move(output)));
    }
    return to_py_object<VarHolder*>(new VarHolder(make_cublas_matmul(a, w, false, true, false)));
}

// The ordinary FP32 training path is the same cuBLAS product and bias add
// that linear() builds. Its Python eligibility/shape/dispatch frames cost more
// than these small products. Only code and immutable registration identities
// are remembered; every call reads live operands and creates fresh operators.
PyObject* linear_with_bias_training(PyObject* module, PyObject* dict, PyObject* x) {
    if (!linear_training_state || runtime_flag_no_grad() || amp_reg || keep_graph
            || graph_capture_active() || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !dict || !is_var(x))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!weight || !bias || !is_var(weight) || !is_var(bias)) return nullptr;
    PyObject* checks = PyTuple_GET_ITEM(linear_training_state, 0);
    PyObject* type_checks = PyTuple_GET_ITEM(linear_training_state, 1);
    PyObject* types = PyTuple_GET_ITEM(linear_training_state, 2);
    PyObject* missing = PyTuple_GET_ITEM(linear_training_state, 4);
    PyTypeObject* module_type = Py_TYPE(module);
    if (_PyType_Lookup(module_type, interned(getattribute_key, "__getattribute__"))
                != PyTuple_GET_ITEM(linear_training_state, 3)
            || _PyType_Lookup(module_type, name_weight())
            || _PyType_Lookup(module_type, name_bias()))
        return nullptr;
    for (PyObject* operand : {x, weight, bias}) {
        bool canonical = false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i)
            canonical |= (PyObject*)Py_TYPE(operand) == PyTuple_GET_ITEM(types, i);
        if (!canonical) return nullptr;
        PyObject** attributes = _PyObject_GetDictPtr(operand);
        if (attributes && *attributes) {
            const char* names[] = {"_storage_is_contiguous", "dtype", "shape",
                                   "requires_grad", "placement_backend",
                                   "_jittor_fsdp2_entry"};
            for (int i = 0; i < 6; ++i)
                if (PyDict_GetItem(*attributes, interned(linear_input_keys[i], names[i])))
                    return nullptr;
        }
    }
    // A changed selector or registration takes the Python owner before any
    // predicate is called, so rejecting/raising providers are not evaluated twice.
    auto same_binding = [](PyObject* value, PyObject* expected) {
        if (value == expected) return true;
        // unregister_kernel rebuilds its immutable tuple around the same
        // registrations. Restoring those owners must re-enable the shortcut.
        if (!value || !PyTuple_CheckExact(value) || !PyTuple_CheckExact(expected)
                || PyTuple_GET_SIZE(value) != PyTuple_GET_SIZE(expected)) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i)
            if (PyTuple_GET_ITEM(value, i) != PyTuple_GET_ITEM(expected, i)) return false;
        return true;
    };
    bool owners_current = false;
#if PY_VERSION_HEX < 0x030C0000
    owners_current = linear_owner_epochs.unchanged();
#endif
    if (!owners_current) {
#if PY_VERSION_HEX < 0x030C0000
        linear_owner_epochs.clear();
#endif
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(checks, i);
            PyObject* value = PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1));
            PyObject* expected = PyTuple_GET_ITEM(item, 2);
            if (expected == missing ? value != nullptr : !same_binding(value, expected)) return nullptr;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(type_checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(type_checks, i);
            PyObject* value = _PyType_Lookup((PyTypeObject*)PyTuple_GET_ITEM(item, 0),
                                            PyTuple_GET_ITEM(item, 1));
            PyObject* expected = PyTuple_GET_ITEM(item, 2);
            if (expected == missing ? value != nullptr : value != expected) return nullptr;
        }
#if PY_VERSION_HEX < 0x030C0000
        linear_owner_epochs.remember(checks, type_checks);
#endif
    }
    if (!has_op("cublas_matmul")) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = GET_RAW_PTR(VarHolder, bias);
    auto eligible = [&]() {
        // A dense input view uses the same matmul/VJP as its Python owner.
        // Its live alias history is observed below before building the Ops.
        // Parameter views retain the Python owner's more general handling.
        if (wh->view || bh->view) return false;
        NanoString dt = xh->var->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return false;
        for (auto* holder : {xh, wh, bh}) {
            Var* value = holder->var;
            if (value->storage_offset_bytes || !value->is_contiguous()
                    || value->dtype() != dt
                    || (value->placement.explicit_backend
                        && value->placement.device.backend != BackendId::Cuda))
                return false;
        }
        Var* a = xh->var; Var* w = wh->var; Var* b = bh->var;
        int rank = a->shape.size();
        if (rank < 2 || w->shape.size() != 2 || b->shape.size() != 1
                || a->num <= 0 || w->shape[0] <= 0 || w->shape[1] <= 0
                || a->shape[rank - 1] != w->shape[1] || b->shape[0] != w->shape[0]
                || a->placement != w->placement || a->placement != b->placement
                || a->device_id != w->device_id || a->device_id != b->device_id
                || !wh->get_requires_grad())
            return false;
        int64 rows = a->num / w->shape[1];
        // Leave potentially tunable products to the live Python owner. Its
        // own size floor may keep more of them on the ordinary matmul/VJP.
        return rows < 1024
            || double(rows) * w->shape[0] * w->shape[1] < double(int64(1) << 28);
    };
    if (!eligible()) return nullptr;
    // The constructor may release the GIL. Keep this call's old operands alive
    // even if another thread replaces the module's parameters meanwhile.
    PyObjHolder owners(PyTuple_Pack(3, x, weight, bias));
    for (auto* holder : {xh, wh, bh}) holder->observe_alias_history();
    if (!eligible()) return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    NanoString dt = xh->var->dtype();
    const int64 rows = xh->var->num / wh->var->shape[1];
    if (dt == ns_bfloat16) {
        // Match _linear_bias_accumulator: single rounding via FP32 matmul accumulator + FP32 bias.
        static auto make_cast_lt = op_constructor<VarPtr, Var*, NanoString>("unary");
        auto product32 = make_cublas_matmul(xh->var, wh->var, false, true, true);
        auto bias32 = make_cast_lt(bh->var, ns_float32);
        auto sum32 = make_linear_bias_add(product32.ptr, bias32.ptr, ns_add);
        return to_py_object<VarHolder*>(new VarHolder(make_cast_lt(sum32.ptr, ns_bfloat16)));
    }
    if (dt == ns_float32 && rows >= 64 && rows <= 512 && wh->var->shape[0] >= 512 && wh->var->shape[1] >= 512) {
        static auto make_biased = op_constructor<VarPtr, Var*, Var*, bool, bool, bool, Var*>(
            "cublas_matmul");
        return to_py_object<VarHolder*>(new VarHolder(
            make_biased(xh->var, wh->var, false, true, false, bh->var)));
    }
    auto product = make_cublas_matmul(xh->var, wh->var, false, true, false);
    return to_py_object<VarHolder*>(new VarHolder(
        make_linear_bias_add(product, bh->var, ns_add)));
}

bool pair_of_ints(PyObject* value, int& a, int& b) {
    if (PyLong_Check(value)) {
        a = b = (int)PyLong_AsLong(value);
        return !PyErr_Occurred();
    }
    if (!(PyTuple_Check(value) || PyList_Check(value)) || PySequence_Size(value) != 2) return false;
    PyObjHolder first(PySequence_GetItem(value, 0)), second(PySequence_GetItem(value, 1));
    if (!PyLong_Check(first.obj) || !PyLong_Check(second.obj)) return false;
    a = (int)PyLong_AsLong(first.obj);
    b = (int)PyLong_AsLong(second.obj);
    return !PyErr_Occurred();
}

// `channels_last_source`: the dense NHWC tensor `v` is an NCHW view of, or null.
VarPtr channels_last_source(Var* v) {
    if (v->shape.size() != 4 || v->is_contiguous() || v->storage_offset_bytes) return nullptr;
    int64 c = v->shape[1], h = v->shape[2], w = v->shape[3];
    if (std::min(c, std::min(h, w)) <= 1) return nullptr;
    const auto& st = v->storage_strides;
    if (st.size() != 4 || st[0] != h * w * c || st[1] != 1 || st[2] != w * c || st[3] != c)
        return nullptr;
    return storage_view_transpose(v, {0, 2, 3, 1});
}

PyObject* wrap_like_input(PyObject* x, VarPtr&& value) {
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    return to_py_object<VarHolder*>(new VarHolder(move(value)));
}

inline bool conv_attrs_canonical(PyObject* module, bool is_conv1d) {
    PyTypeObject* module_type = Py_TYPE(module);
    PyObject* ga_key = interned(getattribute_key, "__getattribute__");
    static PyObject* base_ga = nullptr;
    if (!base_ga) base_ga = _PyType_Lookup(&PyBaseObject_Type, ga_key);
    if (_PyType_Lookup(module_type, ga_key) != base_ga)
        return false;
    static PyObject* k_groups = nullptr;
    static PyObject* k_padding_mode = nullptr;
    static PyObject* k_stride = nullptr;
    static PyObject* k_padding = nullptr;
    static PyObject* k_dilation = nullptr;
    static PyObject* k_conv = nullptr;
    static PyObject* k_in_channels = nullptr;
    if (!k_groups) {
        k_groups = PyUnicode_InternFromString("groups");
        k_padding_mode = PyUnicode_InternFromString("padding_mode");
        k_stride = PyUnicode_InternFromString("stride");
        k_padding = PyUnicode_InternFromString("padding");
        k_dilation = PyUnicode_InternFromString("dilation");
        k_conv = PyUnicode_InternFromString("_conv");
        k_in_channels = PyUnicode_InternFromString("in_channels");
    }
    if (_PyType_Lookup(module_type, name_weight())
            || _PyType_Lookup(module_type, name_bias())
            || _PyType_Lookup(module_type, k_groups)
            || _PyType_Lookup(module_type, k_stride)
            || _PyType_Lookup(module_type, k_padding)
            || _PyType_Lookup(module_type, k_dilation))
        return false;
    PyObject* pm_attr = _PyType_Lookup(module_type, k_padding_mode);
    if (pm_attr && !(PyUnicode_CheckExact(pm_attr)
            && PyUnicode_CompareWithASCIIString(pm_attr, "zeros") == 0))
        return false;
    if (is_conv1d) {
        if (_PyType_Lookup(module_type, k_conv)
                || _PyType_Lookup(module_type, k_in_channels))
            return false;
    }
    return true;
}

inline bool conv_cuda_operands_ok(const Var* a, const Var* w, const Var* b,
                                  bool require_explicit_cuda) {
    if (!runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda)
        return false;
    auto on_cuda = [&](const Var* v) {
        if (require_explicit_cuda)
            return v->placement.explicit_backend && v->placement.device.backend == BackendId::Cuda;
        return !v->placement.explicit_backend || v->placement.device.backend == BackendId::Cuda;
    };
    if (!on_cuda(a) || !on_cuda(w) || (b && !on_cuda(b)))
        return false;
    if (a->placement != w->placement || a->device_id != w->device_id)
        return false;
    if (b && (b->placement != a->placement || b->device_id != a->device_id))
        return false;
    return true;
}

// A half-precision `nn.Conv2d` on an inference call, as `_try_cudnn_conv2d`
// builds it with channels-last activations: its filter already moved to OHWI
// (or a 1x1 one relabelled), the input read as NHWC where it lies so, one
// `cudnn_conv` writing NHWC, its bias added, and the result handed out as an
// NCHW view. 12.6 us of host time in Python a call, 53 of them a ResNet-50
// forward. nullptr for anything else -- the first call, which moves the
// filter, among it.
PyObject* conv2d_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if (!conv_cudnn_kernel || !cudnn_backend || !conv_filter_key || !runtime_flag_no_grad() || amp_reg
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x) || !conv_attrs_canonical(module, false))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* groups = PyDict_GetItemString(dict, "groups");
    PyObject* mode = PyDict_GetItemString(dict, "padding_mode");
    if (!weight || !is_var(weight) || !bias || !groups || !PyLong_Check(groups)
            || PyLong_AsLong(groups) != 1)
        return nullptr;
    if (mode && !(PyUnicode_Check(mode) && PyUnicode_CompareWithASCIIString(mode, "zeros") == 0))
        return nullptr;
    bool has_bias = bias != Py_None;
    if (has_bias && !is_var(bias)) return nullptr;
    int sh, sw, ph, pw, dh, dw;
    PyObject* stride = PyDict_GetItemString(dict, "stride");
    PyObject* padding = PyDict_GetItemString(dict, "padding");
    PyObject* dilation = PyDict_GetItemString(dict, "dilation");
    if (!stride || !padding || !dilation || !pair_of_ints(stride, sh, sw)
            || !pair_of_ints(padding, ph, pw) || !pair_of_ints(dilation, dh, dw)) {
        PyErr_Clear();
        return nullptr;
    }
    if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || ph < 0 || pw < 0) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* bv_opt = has_bias ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
    NanoString dtype = a->dtype();
    if (dtype == ns_float32 && w->dtype() == ns_float32
            && (!has_bias || bv_opt->dtype() == ns_float32)
            && conv_cuda_operands_ok(a, w, bv_opt, /*require_explicit_cuda=*/true)
            && a->is_contiguous() && w->is_contiguous() && (!has_bias || bv_opt->is_contiguous())
            && !has_op_dispatch_attr(x) && !has_op_dispatch_attr(weight)
            && (!has_bias || !has_op_dispatch_attr(bias))
            && a->shape.size() == 4 && w->shape.size() == 4 && a->shape[1] == w->shape[1]
            && a->num > 0 && w->num > 0
            && (!has_bias || (bv_opt->shape.size() == 1 && bv_opt->shape[0] == w->shape[0]))) {
        int64 oh = (a->shape[2] + 2 * ph - dh * (w->shape[2] - 1) - 1) / sh + 1;
        int64 ow = (a->shape[3] + 2 * pw - dw * (w->shape[3] - 1) - 1) / sw + 1;
        // Skip 1x1 N=1 dense FP32 (handled by SGEMM in convolution.py) and
        // channels-last FP32 chains (handled by _try_cudnn_conv2d).
        bool is_1x1_n1 = (w->shape[2] == 1 && w->shape[3] == 1 && sh == 1 && sw == 1
                          && ph == 0 && pw == 0 && a->shape[0] == 1 && oh * ow > 1);
        if (oh > 0 && ow > 0 && !is_1x1_n1 && keep_graph != 2
                && !channels_last_source(a) && has_op("cudnn_conv")) {
            bool sel_ok = conv2d_builtin_kernels_ok();
            if (!sel_ok) {
                PyObjHolder st(Py_BuildValue("(ii)", sh, sw)), pd(Py_BuildValue("(ii)", ph, pw)),
                    dl(Py_BuildValue("(ii)", dh, dw));
                PyObjHolder call_args(PyTuple_Pack(7, x, weight, bias, st.obj, pd.obj, dl.obj, groups));
                PyObjHolder kernel(kernel_select(conv2d_name, call_args.obj, depthwise_kwargs));
                if (kernel.obj == conv_cudnn_kernel) sel_ok = true;
                else PyErr_Clear();
            }
            if (sel_ok) {
                static auto make_cudnn_conv_f32 = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                                 string, string, string>("cudnn_conv");
                TensorPlacementScope place(a->placement);
                VarPtr y = make_cudnn_conv_f32(a, w, sh, sw, ph, pw, dh, dw, 1, "abcd", "oihw", "abcd");
                if (has_bias) {
                    static auto make_bcast_b = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
                    NanoVector ysh = {a->shape[0], w->shape[0], oh, ow};
                    VarPtr bb = make_bcast_b(bv_opt, ysh, NanoVector{0, 2, 3});
                    y = make_linear_bias_add(y.ptr, bb.ptr, ns_add);
                }
                return wrap_like_input(x, move(y));
            }
        }
        return nullptr;
    }
    if ((dtype != ns_float16 && dtype != ns_bfloat16) || w->dtype() != dtype) return nullptr;
    if (has_bias && bv_opt->dtype() != dtype) return nullptr;
    if (!conv_cuda_operands_ok(a, w, bv_opt, /*require_explicit_cuda=*/false)) return nullptr;
    if (a->shape.size() != 4 || w->shape.size() != 4 || a->shape[1] != w->shape[1]) return nullptr;
    int64 oh = (a->shape[2] + 2 * ph - dh * (w->shape[2] - 1) - 1) / sh + 1;
    int64 ow = (a->shape[3] + 2 * pw - dw * (w->shape[3] - 1) - 1) / sw + 1;
    if (oh <= 0 || ow <= 0) return nullptr;
    // Defer to Python `_try_cudnn_conv2d` during CUDA graph capture (zero
    // steady-state host cost) or on large outputs so cuDNN Frontend can fuse
    // Conv + BN + Residual + Act into a single Tensor Core kernel.
    if (keep_graph == 2 || a->shape[0] * oh * ow * w->shape[0] >= (int64(1) << 19))
        return nullptr;
    {
        PyObjHolder on(PyObject_GetAttrString(cudnn_backend, "channels_last_activations"));
        if (!on.obj || PyObject_IsTrue(on.obj) != 1) { PyErr_Clear(); return nullptr; }
    }
    // The dispatcher's answer, as `conv2d` asks for it.
    bool is_pointwise_half = (w->shape[2] == 1 && w->shape[3] == 1
                              && sh == 1 && sw == 1 && ph == 0 && pw == 0);
    if (is_pointwise_half || !conv2d_builtin_kernels_ok()) {
        PyObjHolder st(Py_BuildValue("(ii)", sh, sw)), pd(Py_BuildValue("(ii)", ph, pw)),
            dl(Py_BuildValue("(ii)", dh, dw));
        PyObjHolder call_args(PyTuple_Pack(7, x, weight, bias, st.obj, pd.obj, dl.obj, groups));
        PyObjHolder kernel(kernel_select(conv2d_name, call_args.obj, depthwise_kwargs));
        if (kernel.obj != conv_cudnn_kernel) { PyErr_Clear(); return nullptr; }
    }
    // The filter `_inference_filter` gives.
    VarPtr filter;
    int64 out_c = w->shape[0], in_c = w->shape[1];
    if (w->shape[2] == 1 && w->shape[3] == 1 && w->is_contiguous()) {
        static auto make_reshape_mc = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        filter = make_reshape_mc(w, {out_c, 1, 1, in_c});
    } else {
        PyObject** wdict = _PyObject_GetDictPtr(weight);
        PyObject* moved = (wdict && *wdict) ? PyDict_GetItem(*wdict, conv_filter_key) : nullptr;
        if (!moved || !PyTuple_Check(moved) || PyTuple_GET_SIZE(moved) != 2) return nullptr;
        PyObject* ptr = PyTuple_GET_ITEM(moved, 0);
        PyObject* dense = PyTuple_GET_ITEM(moved, 1);
        if (!PyLong_Check(ptr) || (Var*)PyLong_AsVoidPtr(ptr) != w || !is_var(dense)) {
            PyErr_Clear();
            return nullptr;
        }
        filter = VarPtr(GET_RAW_PTR(VarHolder, dense)->var);
    }
    VarPtr source = channels_last_source(a);
    if (!source && !a->is_finished()) {
        Op* op = a->input();
        if (op && op->is_op(op_ids::contiguous()) && op->inputs().size() == 1)
            source = channels_last_source(op->inputs().front());
    }
    static auto make_cudnn_conv = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                 string, string, string>("cudnn_conv");
    VarPtr y = make_cudnn_conv(source ? source.ptr : a, filter.ptr, sh, sw, ph, pw, dh, dw, 1,
                               source ? "acdb" : "abcd", "ohwi", "acdb");
    PyObject* out = wrap_like_input(x, move(y));
    if (has_bias) {
        PyObject* sum = PyNumber_Add(out, bias);
        Py_DECREF(out);
        if (!sum) return nullptr;
        out = sum;
    }
    Var* nhwc = GET_RAW_PTR(VarHolder, out)->var;
    PyObject* view = wrap_like_input(x, storage_view_transpose(nhwc, {0, 3, 1, 2}));
    Py_DECREF(out);
    return view;
}

// An inference `nn.BatchNorm2d` over a channels-last view, as `_batch_norm_eval`
// computes it there -- the CUDA kernel takes dense NCHW only -- from the scale
// and shift it keeps on the tracked variance: x * scale + shift, broadcast over
// (0, 2, 3). nullptr when the kept pair is not for these parameters, or for a
// dense input.
PyObject* conv2d_training(PyObject* module, PyObject* dict, PyObject* x) {
    if (runtime_flag_no_grad() || amp_reg || keep_graph || graph_capture_active()
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x) || !has_op("cudnn_conv")
            || !conv2d_builtin_kernels_ok() || !conv_attrs_canonical(module, false))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* groups = PyDict_GetItemString(dict, "groups");
    PyObject* mode = PyDict_GetItemString(dict, "padding_mode");
    if (!weight || !is_var(weight) || !bias || !groups || !PyLong_Check(groups)
            || PyLong_AsLong(groups) != 1)
        return nullptr;
    if (mode && !(PyUnicode_Check(mode) && PyUnicode_CompareWithASCIIString(mode, "zeros") == 0))
        return nullptr;
    bool has_bias = (bias != Py_None);
    if (has_bias && !is_var(bias)) return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)
            || (has_bias && has_op_dispatch_attr(bias)))
        return nullptr;
    int sh, sw, ph, pw, dh, dw;
    PyObject* stride = PyDict_GetItemString(dict, "stride");
    PyObject* padding = PyDict_GetItemString(dict, "padding");
    PyObject* dilation = PyDict_GetItemString(dict, "dilation");
    if (!stride || !padding || !dilation || !pair_of_ints(stride, sh, sw)
            || !pair_of_ints(padding, ph, pw) || !pair_of_ints(dilation, dh, dw)) {
        PyErr_Clear();
        return nullptr;
    }
    if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || ph < 0 || pw < 0) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = has_bias ? GET_RAW_PTR(VarHolder, bias) : nullptr;
    Var* a = xh->var; Var* w = wh->var; Var* b = bh ? bh->var : nullptr;
    NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || w->dtype() != dt || (b && b->dtype() != dt))
        return nullptr;
    if (!a->is_contiguous() || !w->is_contiguous() || (b && !b->is_contiguous()))
        return nullptr;
    if (!conv_cuda_operands_ok(a, w, b, /*require_explicit_cuda=*/true))
        return nullptr;
    if (a->shape.size() != 4 || w->shape.size() != 4 || a->shape[1] != w->shape[1]
            || a->num <= 0 || w->num <= 0)
        return nullptr;
    if (b && (b->shape.size() != 1 || b->shape[0] != w->shape[0]))
        return nullptr;
    if (dt != ns_float32 && w->shape[2] == 1 && w->shape[3] == 1
            && sh == 1 && sw == 1 && ph == 0 && pw == 0)
        return nullptr;
    int64 oh = (a->shape[2] + 2 * ph - dh * (w->shape[2] - 1) - 1) / sh + 1;
    int64 ow = (a->shape[3] + 2 * pw - dw * (w->shape[3] - 1) - 1) / sw + 1;
    if (oh <= 0 || ow <= 0) return nullptr;
    static auto make_cudnn_conv_tr = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                    string, string, string>("cudnn_conv");
    static auto make_bcast_tr = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    TensorPlacementScope place(a->placement);
    VarPtr y = make_cudnn_conv_tr(xh->grad_input(), wh->grad_input(),
        sh, sw, ph, pw, dh, dw, 1, "abcd", "oihw", "abcd");
    if (has_bias) {
        NanoVector ysh = {a->shape[0], w->shape[0], oh, ow};
        VarPtr bb = make_bcast_tr(bh->grad_input(), ysh, NanoVector{0, 2, 3});
        y = make_linear_bias_add(y.ptr, bb.ptr, ns_add);
    }
    return wrap_like_input(x, move(y));
}

PyObject* conv1d_dispatch(PyObject* module, PyObject* dict, PyObject* x) {
    if (amp_reg || keep_graph || graph_capture_active()
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x) || !has_op("cudnn_conv")
            || !conv2d_builtin_kernels_ok() || !conv1d_width_kernels_ok()
            || !conv_attrs_canonical(module, true))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* inner_list = PyDict_GetItemString(dict, "_conv");
    PyObject* in_ch_obj = PyDict_GetItemString(dict, "in_channels");
    if (!weight || !is_var(weight) || !bias || !inner_list || !PyList_Check(inner_list)
            || PyList_GET_SIZE(inner_list) != 1 || !in_ch_obj || !PyLong_Check(in_ch_obj))
        return nullptr;
    bool has_bias = (bias != Py_None);
    if (has_bias && !is_var(bias)) return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)
            || (has_bias && has_op_dispatch_attr(bias)))
        return nullptr;
    PyObject* inner = PyList_GET_ITEM(inner_list, 0);
    if (!conv_attrs_canonical(inner, false)) return nullptr;
    PyObject** inner_dptr = _PyObject_GetDictPtr(inner);
    if (!inner_dptr || !*inner_dptr) return nullptr;
    PyObject* idict = *inner_dptr;
    PyObject* groups = PyDict_GetItemString(idict, "groups");
    PyObject* mode = PyDict_GetItemString(idict, "padding_mode");
    if (!groups || !PyLong_Check(groups) || PyLong_AsLong(groups) != 1) return nullptr;
    if (!mode || !PyUnicode_Check(mode) || PyUnicode_CompareWithASCIIString(mode, "zeros") != 0)
        return nullptr;
    int s, dummy_s, p, dummy_p, d, dummy_d;
    PyObject* stride = PyDict_GetItemString(idict, "stride");
    PyObject* padding = PyDict_GetItemString(idict, "padding");
    PyObject* dilation = PyDict_GetItemString(idict, "dilation");
    if (!stride || !padding || !dilation || PyUnicode_Check(padding)
            || !pair_of_ints(stride, s, dummy_s)
            || !pair_of_ints(padding, p, dummy_p)
            || !pair_of_ints(dilation, d, dummy_d)) {
        PyErr_Clear();
        return nullptr;
    }
    if (s <= 0 || d <= 0 || p < 0) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = has_bias ? GET_RAW_PTR(VarHolder, bias) : nullptr;
    Var* a = xh->var; Var* w = wh->var; Var* b = bh ? bh->var : nullptr;
    NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || w->dtype() != dt || (b && b->dtype() != dt))
        return nullptr;
    if (!a->is_contiguous() || !w->is_contiguous() || (b && !b->is_contiguous()))
        return nullptr;
    if (!conv_cuda_operands_ok(a, w, b, /*require_explicit_cuda=*/true))
        return nullptr;
    int64 in_c = PyLong_AsLongLong(in_ch_obj);
    if (a->shape.size() != 3 || w->shape.size() != 3 || a->shape[1] != in_c
            || w->shape[1] != in_c || a->num <= 0 || w->num <= 0)
        return nullptr;
    if (b && (b->shape.size() != 1 || b->shape[0] != w->shape[0]))
        return nullptr;
    if (dt != ns_float32 && w->shape[2] == 1 && s == 1 && p == 0)
        return nullptr;
    int64 ol = (a->shape[2] + 2 * p - d * (w->shape[2] - 1) - 1) / s + 1;
    if (ol <= 0) return nullptr;
    if (runtime_flag_no_grad() && dt != ns_float32
            && a->shape[0] * w->shape[0] * ol >= (int64(1) << 19))
        return nullptr;
    static auto make_reshape_c1 = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_cudnn_conv_c1 = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                    string, string, string>("cudnn_conv");
    static auto make_bcast_c1 = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    TensorPlacementScope place(a->placement);
    VarPtr x4 = make_reshape_c1(xh->grad_input(), NanoVector{a->shape[0], a->shape[1], 1, a->shape[2]});
    VarPtr w4 = make_reshape_c1(wh->grad_input(), NanoVector{w->shape[0], w->shape[1], 1, w->shape[2]});
    VarPtr y4 = make_cudnn_conv_c1(x4.ptr, w4.ptr, 1, s, 0, p, 1, d, 1, "abcd", "oihw", "abcd");
    if (has_bias) {
        NanoVector y4_sh = {a->shape[0], w->shape[0], 1, ol};
        VarPtr bb = make_bcast_c1(bh->grad_input(), y4_sh, NanoVector{0, 2, 3});
        y4 = make_linear_bias_add(y4.ptr, bb.ptr, ns_add);
    }
    VarPtr y3 = make_reshape_c1(y4.ptr, NanoVector{a->shape[0], w->shape[0], ol});
    return wrap_like_input(x, move(y3));
}

PyObject* batch_norm_eval_channels_last(PyObject* dict, PyObject* x) {
    if (!bn_coefficients_key || !dict || !is_var(x) || acl_possible) return nullptr;
    PyObject* train = PyDict_GetItemString(dict, "is_train");
    if (!train || PyObject_IsTrue(train) != 0) { PyErr_Clear(); return nullptr; }
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    if (a->shape.size() != 4 || a->is_contiguous()) return nullptr;
    static PyObject* conv_affine_key = PyUnicode_InternFromString("_jt_conv_affine");
    PyObject** xdict = _PyObject_GetDictPtr(x);
    if (xdict && *xdict && PyDict_GetItem(*xdict, conv_affine_key)) return nullptr;
    PyObject* names[4] = {PyDict_GetItem(dict, name_weight()), PyDict_GetItem(dict, name_bias()),
                          PyDict_GetItemString(dict, "running_mean"),
                          PyDict_GetItemString(dict, "running_var")};
    for (auto* v : names) if (!v || !is_var(v)) return nullptr;
    // As `_batch_norm_eval_coefficients` keeps them: only where no gradient
    // flows through them.
    if (!runtime_flag_no_grad())
        for (auto* v : names)
            if (!GET_RAW_PTR(VarHolder, v)->var->is_stop_grad()) return nullptr;
    PyObject* eps = PyDict_GetItemString(dict, "eps");
    if (!eps || !(PyFloat_Check(eps) || PyLong_Check(eps))) return nullptr;
    PyObject** vdict = _PyObject_GetDictPtr(names[3]);
    PyObject* kept = (vdict && *vdict) ? PyDict_GetItem(*vdict, bn_coefficients_key) : nullptr;
    if (!kept || !PyTuple_Check(kept) || PyTuple_GET_SIZE(kept) != 3) return nullptr;
    PyObject* key = PyTuple_GET_ITEM(kept, 0);
    if (!PyTuple_Check(key) || PyTuple_GET_SIZE(key) != 5) return nullptr;
    for (int i = 0; i < 4; i++) {
        PyObject* ptr = PyTuple_GET_ITEM(key, i);
        if (!PyLong_Check(ptr) || (Var*)PyLong_AsVoidPtr(ptr) != GET_RAW_PTR(VarHolder, names[i])->var) {
            PyErr_Clear();
            return nullptr;
        }
    }
    double e = PyFloat_AsDouble(eps);
    PyObject* kept_eps = PyTuple_GET_ITEM(key, 4);
    if (PyErr_Occurred() || !PyFloat_Check(kept_eps) || PyFloat_AS_DOUBLE(kept_eps) != e) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* scale = PyTuple_GET_ITEM(kept, 1);
    PyObject* shift = PyTuple_GET_ITEM(kept, 2);
    if (!is_var(scale) || !is_var(shift)) return nullptr;
    // `scale.broadcast(x, [0, 2, 3])` and the frontend's `*` and `+`, built
    // here rather than through two method calls and two Python operators:
    // the same broadcasts, and the same native binary path `_tensor_mul` and
    // `_tensor_add` take first -- channels-last propagation and all -- with
    // the Python operators still behind it for what that path declines.
    static auto make_broadcast_to = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
    PyObjHolder s(wrap_like_input(x, make_broadcast_to(GET_RAW_PTR(VarHolder, scale)->var, a, {0, 2, 3})));
    PyObjHolder b(wrap_like_input(x, make_broadcast_to(GET_RAW_PTR(VarHolder, shift)->var, a, {0, 2, 3})));
    auto apply = [](PyObject* lhs, PyObject* rhs, int code, binaryfunc op) -> PyObject* {
        PyObject* out = fast_binary(lhs, rhs, code);
        if (out != Py_None) return out;
        Py_DECREF(out);
        return op(lhs, rhs);
    };
    PyObjHolder product(apply(x, s.obj, 4, PyNumber_Multiply));
    if (!product.obj) return nullptr;
    return apply(product.obj, b.obj, 0, PyNumber_Add);
}

// A Dropout that is not training, or drops nothing, hands its input back --
// `jittor.nn.dropout` returns `x` itself, as PyTorch does -- and a BERT-base
// forward makes 37 such calls at 5.9 us each through Python. nullptr when it
// would do anything else.
PyObject* dropout_passthrough(PyObject* dict, PyObject* x) {
    if (!dict || !is_var(x)) return nullptr;
    static PyObject* is_train_key = nullptr;
    static PyObject* p_key = nullptr;
    PyObject* train = PyDict_GetItem(dict, interned(is_train_key, "is_train"));
    PyObject* p = PyDict_GetItem(dict, interned(p_key, "p"));
    if (!train || !p) return nullptr;
    int training = PyObject_IsTrue(train);
    if (training < 0) { PyErr_Clear(); return nullptr; }
    if (training) {
        if (!(PyFloat_Check(p) || PyLong_Check(p))) return nullptr;
        double rate = PyFloat_AsDouble(p);
        if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
        if (rate != 0.0) return nullptr;
    }
    Py_INCREF(x);
    return x;
}

// `nn.ReLU` and `nn.SiLU`, as `jittor.nn.relu` and `jittor.nn.silu` build
// them: from the offer of the pass that makes the input, when it made one
// (`_fused_activation`: a group norm applying the activation in its own last
// pass), and otherwise one `unary` relu, or `x * x.sigmoid()`. Through Python
// a ReLU was 3.9 us of host time a call -- the function looked up by name, the
// `inplace` policy, the offers, the dispatcher -- and a ResNet-50 forward makes
// 49; a SiLU 7.8 us, 21 of them a SD1.5 UNet step. nullptr for anything else:
// a residual offer anywhere (those are found through the add), a kernel
// registered for the activation, the `jittor.nn` function replaced, arguments
// beyond `inplace`, or an `inplace=True` not warned about yet.
PyObject* activation_module(const TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!nn_namespace || !residual_offers || !arg_policy_warned || !dict || !is_var(x))
        return nullptr;
    if (info.fast_act == FastActKind::None || !info.act_name) return nullptr;
    PyObject* name = info.act_name;
    bool relu = info.fast_act == FastActKind::ReLU;
    bool silu = info.fast_act == FastActKind::SiLU;
    bool gelu = info.fast_act == FastActKind::GELU;
    static PyObject* args_key = nullptr;
    static PyObject* kw_key = nullptr;
    static PyObject* inplace_key = nullptr;
    static PyObject* approx_key = nullptr;
    static PyObject* gelu_tanh_str = nullptr;
    PyObject* extra = PyDict_GetItem(dict, interned(args_key, "args"));
    PyObject* kw = PyDict_GetItem(dict, interned(kw_key, "kw"));
    if (!extra || !PyTuple_Check(extra) || PyTuple_GET_SIZE(extra) || !kw || !PyDict_Check(kw))
        return nullptr;

    if (gelu) {
        if (!gelu_function_cached) {
            PyObject* modules = PyImport_GetModuleDict();
            PyObject* act_mod = modules
                ? PyDict_GetItemString(modules, "jittor.nn.functional.activation") : nullptr;
            if (act_mod) {
                PyObject* fn = PyObject_GetAttrString(act_mod, "gelu");
                if (fn) gelu_function_cached = fn;
                else PyErr_Clear();
            }
        }
        if (!gelu_function_cached) return nullptr;
        bool is_tanh = false;
        Py_ssize_t nkw = PyDict_GET_SIZE(kw);
        if (nkw == 1) {
            PyObject* approx = PyDict_GetItem(kw, interned(approx_key, "approximate"));
            if (!approx || !PyUnicode_Check(approx)) return nullptr;
            if (PyUnicode_CompareWithASCIIString(approx, "tanh") == 0) is_tanh = true;
            else if (PyUnicode_CompareWithASCIIString(approx, "none") != 0) return nullptr;
        } else if (nkw != 0) {
            return nullptr;
        }
        PyObject* current = PyObject_GetAttr(nn_namespace, name);
        Py_XDECREF(current);
        if (current != gelu_function_cached) { PyErr_Clear(); return nullptr; }
        if (PyDict_GET_SIZE(residual_offers)) return nullptr;
        if (!runtime_flag_no_grad() || amp_reg || keep_graph == 1 || !runtime_flag_use_cuda()
                || accelerator_backend_id() != BackendId::Cuda)
            return nullptr;
        Var* v = GET_RAW_PTR(VarHolder, x)->var;
        if (is_tanh) {
            if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
            PyObject** xdict = _PyObject_GetDictPtr(x);
            PyObject* entry = xdict && *xdict ? PyDict_GetItem(*xdict, fuse_activation_key) : nullptr;
            if (entry) {
                if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 2
                        || !PyLong_Check(PyTuple_GET_ITEM(entry, 0)))
                    return nullptr;
                long long id = PyLong_AsLongLong(PyTuple_GET_ITEM(entry, 0));
                if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
                if (id == (long long)v->id && !v->is_finished()) {
                    PyObjHolder build(PyTuple_GET_ITEM(entry, 1));
                    Py_INCREF(build.obj);
                    PyObject* fused = PyObject_CallOneArg(
                        build.obj, interned(gelu_tanh_str, "gelu_tanh"));
                    if (!fused || fused != Py_None) return fused;
                    Py_DECREF(fused);
                }
            }
        }
        if (keep_graph) return nullptr;
        uint64_t cur = kernel_registry_epoch();
        if (gelu_check_epoch != cur) {
            gelu_check_epoch = cur;
            PyObjHolder tr_impl;
            tr_impl.obj = lookup_module_attr_wrapped(
                "jittor.backends.cuda.kernels.nn.gelu_training_cuda", "_gelu_training_cuda");
            bool train_ok = kernel_cuda_has_no_candidates("nn.gelu.training")
                || (tr_impl.obj && kernel_cuda_sole_candidate("nn.gelu.training", tr_impl.obj));
            gelu_no_override_ok = train_ok && kernel_cuda_has_no_candidates("nn.gelu");
            PyObject* modules = PyImport_GetModuleDict();
            PyObject* gmod = modules
                ? PyDict_GetItemString(modules, "jittor.backends.cuda.kernels.nn.gelu_training_cuda")
                : nullptr;
            bool inf_sole = false;
            if (train_ok && gmod) {
                PyObject* dispatch_mod = PyDict_GetItemString(modules, "jittor._runtime.dispatch");
                if (dispatch_mod) {
                    PyObject* raw_cands = PyObject_CallMethod(
                        dispatch_mod, "candidates", "ss", "nn.gelu.inference", "cuda");
                    if (raw_cands) {
                        PyObjHolder cands(raw_cands);
                        if (PySequence_Check(cands.obj) && PySequence_Size(cands.obj) == 1) {
                            PyObject* raw_first = PySequence_GetItem(cands.obj, 0);
                            if (raw_first) {
                                PyObjHolder first(raw_first);
                                PyObject* raw_impl = PyObject_GetAttrString(first.obj, "implementation");
                                if (raw_impl) {
                                    PyObjHolder impl(raw_impl);
                                    PyObject* raw_mod = PyObject_GetAttrString(impl.obj, "__module__");
                                    PyObject* raw_name = PyObject_GetAttrString(impl.obj, "__name__");
                                    PyObjHolder mod_attr, name_attr;
                                    mod_attr.obj = raw_mod;
                                    name_attr.obj = raw_name;
                                    if (mod_attr.obj && PyUnicode_Check(mod_attr.obj)
                                            && name_attr.obj && PyUnicode_Check(name_attr.obj)
                                            && PyUnicode_CompareWithASCIIString(
                                                mod_attr.obj,
                                                "jittor.backends.cuda.kernels.nn.gelu_training_cuda") == 0
                                            && PyUnicode_CompareWithASCIIString(
                                                name_attr.obj, "gelu_inference_cuda") == 0) {
                                        inf_sole = true;
                                    }
                                }
                            }
                        }
                    }
                    PyErr_Clear();
                }
            }
            gelu_inf_fast_ok = inf_sole;
        }
        if (gelu_inf_fast_ok && v->dtype() == ns_float32 && v->is_contiguous()
                && v->num >= 1024 && has_gelu_input_boundary(v)) {
            PyObject* out = cuda_inference_gelu(x, is_tanh);
            if (!out) return nullptr;
            if (out != Py_None) return out;
            Py_DECREF(out);
        }
        if (!is_tanh && gelu_no_override_ok && !gelu_inf_fast_ok) {
            PyObject* out = fast_gelu(x);
            if (!out) return nullptr;
            if (out != Py_None) return out;
            Py_DECREF(out);
        }
        return nullptr;
    }

    PyObject* function = relu ? relu_function : silu_function;
    if (!function) return nullptr;
    PyObject* inplace = PyDict_GetItem(kw, interned(inplace_key, "inplace"));
    if (PyDict_GET_SIZE(kw) != (inplace ? 1 : 0)) return nullptr;
    if (inplace) {
        int on = PyObject_IsTrue(inplace);
        if (on < 0) { PyErr_Clear(); return nullptr; }
        if (on) {
            static PyObject* relu_key = Py_BuildValue("(ss)", "jittor.nn.relu", "inplace");
            static PyObject* silu_key = Py_BuildValue("(ss)", "jittor.nn.silu", "inplace");
            if (PySet_Contains(arg_policy_warned, relu ? relu_key : silu_key) != 1) {
                PyErr_Clear();
                return nullptr;
            }
        }
    }
    PyObject* current = PyObject_GetAttr(nn_namespace, name);
    Py_XDECREF(current);
    if (current != function) { PyErr_Clear(); return nullptr; }
    if (PyDict_GET_SIZE(residual_offers)) return nullptr;
    Var* v = GET_RAW_PTR(VarHolder, x)->var;
    if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
    PyObject** xdict = _PyObject_GetDictPtr(x);
    PyObject* entry = xdict && *xdict ? PyDict_GetItem(*xdict, fuse_activation_key) : nullptr;
    if (entry) {
        if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 2
                || !PyLong_Check(PyTuple_GET_ITEM(entry, 0)))
            return nullptr;
        long long id = PyLong_AsLongLong(PyTuple_GET_ITEM(entry, 0));
        if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
        if (id == (long long)v->id && !v->is_finished()) {
            PyObjHolder build(PyTuple_GET_ITEM(entry, 1));
            Py_INCREF(build.obj);
            PyObject* fused = PyObject_CallOneArg(build.obj, name);
            if (!fused || fused != Py_None) return fused;
            Py_DECREF(fused);
        }
    }
    if (relu) {
        if (kernel_op_registered("nn.relu")) return nullptr;
        static auto make_unary_mc = op_constructor<VarPtr, Var*, NanoString>("unary");
        return wrap_like_input(x, make_unary_mc(v, ns_relu));
    }
    // Precompiled CUDA SiLU (FP32 opmath for f32/f16/bf16, zero JIT, CUDA-Graph safe).
    if (runtime_flag_use_cuda() && accelerator_backend_id() == BackendId::Cuda
            && !amp_reg && !state_capture_active()
            && var_on_cuda_or_ambient(v) && is_fast_norm_dtype(v->dtype())
            && has_op("fast_silu")) {
        uint64_t cur = kernel_registry_epoch();
        if (silu_empty_epoch != cur) {
            silu_empty_epoch = cur;
            PyObjHolder silu_impl;
            silu_impl.obj = lookup_module_attr_wrapped(
                "jittor.backends.cuda.kernels.nn.silu_cuda", "_silu_no_grad_cuda");
            silu_fast_cuda_ok = kernel_cuda_has_no_candidates("nn.silu")
                || (silu_impl.obj && kernel_cuda_sole_candidate("nn.silu", silu_impl.obj));
        }
        if (silu_fast_cuda_ok) {
            // Hold GraphEntryScope across both the fusion eligibility check and
            // op creation so an in-flight async batch cannot detach `v->input()`.
            GraphEntryScope graph_entry{true};
            if ((runtime_flag_no_grad() || v->is_stop_grad())
                    && v->num > 0 && v->is_contiguous()
                    && !can_fuse_lazy_unary_input(v, silu_decomposed_ops(v->dtype()))) {
                return wrap_like_input(x, make_fast_silu(v));
            }
        }
    }
    if (kernel_op_registered("nn.silu")) return nullptr;
    static auto make_unary_mc = op_constructor<VarPtr, Var*, NanoString>("unary");
    // Preserve the functional owner's FP32 intermediates on warmed calls.
    if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) return nullptr;
    // `x.sigmoid()` is the native unary unless a kernel is registered for it.
    if (!v->dtype().is_float() || kernel_op_registered("tensor.sigmoid")) return nullptr;
    PyObjHolder gate(wrap_like_input(x, make_unary_mc(v, ns_sigmoid)));
    PyObject* out = fast_binary(x, gate.obj, 4);
    if (out != Py_None) return out;
    Py_DECREF(out);
    return PyNumber_Multiply(x, gate.obj);
}

// The group norm of a dense [N, H, W, C] `source` with the activation `act`
// ("" for none) in its last pass, handed out as the NCHW view of its storage,
// as `group_norm_cuda._group_norm_nhwc` builds it -- source, launch and all.
// None for an activation it has no pass for.
struct GroupNormSource { string header, source; int64 rows, parts; };
std::map<std::tuple<int64, int64, int64, int64, int64, double, string>, GroupNormSource> group_norm_sources;

PyObject* build_group_norm_nhwc(PyObject* like, Var* source, Var* weight, Var* bias,
                                int64 groups, double eps, const string& act) {
    if (!group_norm_source_fn) return nullptr;
    if (source->shape.size() != 4) return nullptr;
    int64 n = source->shape[0], h = source->shape[1], w = source->shape[2], c = source->shape[3];
    auto key = std::make_tuple(n, h, w, c, groups, eps, act);
    auto found = group_norm_sources.find(key);
    if (found == group_norm_sources.end()) {
        PyObjHolder shape(Py_BuildValue("(LLLL)", (long long)n, (long long)h, (long long)w, (long long)c));
        PyObjHolder made(PyObject_CallFunction(group_norm_source_fn, "OLds", shape.obj,
                                               (long long)groups, eps, act.c_str()));
        if (!PyTuple_Check(made.obj) || PyTuple_GET_SIZE(made.obj) != 4) return nullptr;
        GroupNormSource text;
        Py_ssize_t size;
        const char* header = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(made.obj, 0), &size);
        if (!header) return nullptr;
        text.header.assign(header, size);
        const char* source_text = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(made.obj, 1), &size);
        if (!source_text) return nullptr;
        text.source.assign(source_text, size);
        text.rows = PyLong_AsLongLong(PyTuple_GET_ITEM(made.obj, 2));
        text.parts = PyLong_AsLongLong(PyTuple_GET_ITEM(made.obj, 3));
        if (PyErr_Occurred()) return nullptr;
        found = group_norm_sources.emplace(key, std::move(text)).first;
    }
    static auto make_code_multi = op_constructor<vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&,
        vector<Var*>&&, string&&, vector<string>&&, string&&, string&&, vector<string>&&, string&&,
        DataMap&&, string&&>("code");
    auto outs = make_code_multi(
        {source->shape, {found->second.rows}, {found->second.rows}, {found->second.parts}},
        {source->dtype(), ns_float32, ns_float32, ns_float32}, {source, weight, bias},
        "", {}, "", string(found->second.source), {}, string(found->second.header), {}, "");
    return wrap_like_input(like, storage_view_transpose(outs[0].ptr, {0, 3, 1, 2}));
}

// An inference `nn.GroupNorm` over a channels-last view, as `jittor.nn.group_norm`
// reaches `_group_norm_nhwc` for it, with the same offer to take a following
// activation into its pass -- through the native build, so that the SiLU taking
// it is native too. 17 us of host time a call through Python, 61 a SD1.5 UNet
// step. nullptr for anything else.
PyObject* group_norm_inference(PyObject* dict, PyObject* x) {
    if (!group_norm_function || !group_norm_kernel || !group_norm_source_fn
            || !group_norm_build_fn || !partial_type || !group_norm_activations
            || !runtime_flag_no_grad() || amp_reg || auto_mixed_precision_level || !dict || !is_var(x))
        return nullptr;
    PyObject* groups_obj = PyDict_GetItemString(dict, "num_groups");
    PyObject* channels_obj = PyDict_GetItemString(dict, "num_channels");
    PyObject* eps_obj = PyDict_GetItemString(dict, "eps");
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!groups_obj || !channels_obj || !eps_obj || !weight || !bias || !is_var(weight) || !is_var(bias)
            || !PyLong_CheckExact(groups_obj) || !PyLong_CheckExact(channels_obj)
            || !(PyFloat_CheckExact(eps_obj) || PyLong_CheckExact(eps_obj)))
        return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    if (a->shape.size() != 4 || a->shape[1] != PyLong_AsLongLong(channels_obj)) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* current = PyObject_GetAttrString(nn_namespace, "group_norm");
    Py_XDECREF(current);
    if (current != group_norm_function) { PyErr_Clear(); return nullptr; }
    VarPtr source = channels_last_source(a);
    if (!source) return nullptr;
    {
        PyObjHolder call_args(PyTuple_Pack(5, x, groups_obj, weight, bias, eps_obj));
        PyObjHolder kernel(kernel_select(group_norm_name, call_args.obj, nullptr));
        if (kernel.obj != group_norm_kernel) { PyErr_Clear(); return nullptr; }
    }
    int64 groups = PyLong_AsLongLong(groups_obj);
    double eps = PyFloat_AsDouble(eps_obj);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* b = GET_RAW_PTR(VarHolder, bias)->var;
    PyObject* y = build_group_norm_nhwc(x, source.ptr, w, b, groups, eps, "");
    if (!y) return nullptr;
    // `offer_activation(y, build)`, the build being the native one above.
    PyObjHolder holder(y);
    PyObjHolder source_obj(wrap_like_input(x, move(source)));
    PyObjHolder build(PyObject_CallFunction(partial_type, "OOOOLd", group_norm_build_fn,
                                            source_obj.obj, weight, bias, (long long)groups, eps));
    if (!build.obj) return nullptr;
    if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
    PyObjHolder id(PyLong_FromLongLong(GET_RAW_PTR(VarHolder, y)->var->id));
    PyObjHolder entry(PyTuple_Pack(2, id.obj, build.obj));
    PyObject** ydict = _PyObject_GetDictPtr(y);
    if (!ydict) return nullptr;
    if (!*ydict) *ydict = PyDict_New();
    if (!*ydict || PyDict_SetItem(*ydict, fuse_activation_key, entry.obj) < 0) return nullptr;
    Py_INCREF(y);
    return y;
}

// `nn.Linear` with a bias on an inference call, as `lt_linear_cuda` builds it:
// one cuBLASLt GEMM with the bias in its epilogue, from `_source`. Taken only
// where that function would take it with no cast to make -- under `no_grad`,
// outside autocast, all three operands one dtype it serves, dense, and a
// product large enough for it -- so the operator is the one the Python path
// builds. 8.6 us of host time to build in Python, 74 times a BERT-base forward.
PyObject* build_lt_linear_inference(PyObject* x, PyObject* weight, PyObject* bias,
                                    int64 rows, int64 cin, int64 cout,
                                    bool half, bool capture, const string& act) {
    if (!lt_linear_source_fn || lt_linear_header_text.empty()) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* b = GET_RAW_PTR(VarHolder, bias)->var;
    int rank = a->shape.size();
    NanoString dtype = half ? ns_float16 : ns_float32;
    auto key = std::make_tuple(rows, cin, cout, half, capture, act);
    auto found = lt_linear_sources.find(key);
    if (found == lt_linear_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(lt_linear_source_fn, "LLLsOs",
            (long long)rows, (long long)cin, (long long)cout, half ? "float16" : "float32",
            capture ? Py_True : Py_False, act.c_str()));
        if (!src.obj) return nullptr;
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(src.obj, &size);
        if (!text) return nullptr;
        const auto& source = code_source_token(lt_linear_header_text, string(text, size));
        found = lt_linear_sources.emplace(key, &source).first;
    }
    NanoVector shape;
    for (int i = 0; i < rank - 1; i++) shape.push_back(a->shape[i]);
    shape.push_back(cout);
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(shape, dtype, {a, w, b},
        found->second, {}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

PyObject* linear_with_bias_inference(PyObject* dict, PyObject* x) {
    // A cuBLASLt kernel: CUDA only. `use_cuda` is also set on ACL.
    if (!lt_linear_source_fn || lt_linear_header_text.empty() || !runtime_flag_no_grad() || amp_reg
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!weight || !is_var(weight) || !bias || !is_var(bias)) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* b = GET_RAW_PTR(VarHolder, bias)->var;
    // `use_cuda` says where a new tensor would go, not where these live, and
    // this op carries no cpu_src. The Torch frontend keeps a `torch.tensor(...)`
    // on the host -- with an explicit placement of its own -- until the caller
    // moves it: ConvNeXt's channel-last linears built this operator for a host
    // operand and then failed in codegen ("code requires source for the
    // selected backend") on the forward after the first. Same rule as
    // `lt_linear_cuda._on_the_device`: an explicit placement other than CUDA
    // declines, and no placement defers to the ambient one, CUDA.
    for (Var* operand : {a, w, b})
        if (operand->placement.explicit_backend
                && operand->placement.device.backend != BackendId::Cuda)
            return nullptr;
    NanoString dtype = a->dtype();
    if ((dtype == ns_float16 || dtype == ns_bfloat16) && w->dtype() == dtype && b->dtype() == dtype
            && a->is_contiguous() && w->is_contiguous() && b->is_contiguous()
            && w->shape.size() == 2 && b->shape.size() == 1 && a->shape.size() >= 2) {
        int64 cin = w->shape[1], cout = w->shape[0];
        if (a->shape[a->shape.size() - 1] == cin && b->shape[0] == cout && a->num > 0 && cin > 0) {
            PyTensorFrontendScope scope(x, nullptr, 0, false);
            if (auto output = cuda_inference_row_linear_bias(a, w, b))
                return to_py_object<VarHolder*>(new VarHolder(move(output)));
        }
    }
    if ((dtype != ns_float32 && dtype != ns_float16) || w->dtype() != dtype || b->dtype() != dtype)
        return nullptr;
    if (!a->is_contiguous() || !w->is_contiguous() || !b->is_contiguous()) return nullptr;
    int rank = a->shape.size();
    if (w->shape.size() != 2 || b->shape.size() != 1 || rank < 2) return nullptr;
    int64 cin = w->shape[1], cout = w->shape[0];
    if (a->shape[rank - 1] != cin || b->shape[0] != cout || a->num < 0) return nullptr;
    int64 rows = cin ? a->num / cin : 0;
    if (rows * cout * cin < (int64(1) << 18)) return nullptr;
    bool half = dtype == ns_float16;
    bool capture = half && keep_graph == 2;
    PyObject* y = build_lt_linear_inference(x, weight, bias, rows, cin, cout, half, capture, "");
    if (!y) return nullptr;
    if (rows >= 16 && lt_linear_act_build_fn && partial_type) {
        PyObjHolder holder(y);
        PyObjHolder build(PyObject_CallFunction(
            partial_type, "OOOOLLLOO", lt_linear_act_build_fn, x, weight, bias,
            (long long)rows, (long long)cin, (long long)cout,
            half ? Py_True : Py_False, capture ? Py_True : Py_False));
        if (!build.obj) return nullptr;
        if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
        PyObjHolder id(PyLong_FromLongLong(GET_RAW_PTR(VarHolder, y)->var->id));
        PyObjHolder entry(PyTuple_Pack(2, id.obj, build.obj));
        PyObject** ydict = _PyObject_GetDictPtr(y);
        if (!ydict) return nullptr;
        if (!*ydict) *ydict = PyDict_New();
        if (!*ydict || PyDict_SetItem(*ydict, fuse_activation_key, entry.obj) < 0) return nullptr;
        Py_INCREF(y);
        return y;
    }
    return y;
}

// The Python owners remain authoritative. A registry override is handled by
// kernel_select itself; replacing a Python selector/helper takes its old path.
#if PY_VERSION_HEX < 0x030C0000
PyDictObject* rms_sel_owner_dict = nullptr;
PyDictObject* rms_sel_dispatch_dict = nullptr;
uint64_t rms_sel_owner_ver = 0;
uint64_t rms_sel_dispatch_ver = 0;
bool rms_sel_cached_ok = false;
#endif

bool rms_selector_unchanged() {
    if (!rms_selector_state) return false;
    PyObject* owner = PyTuple_GET_ITEM(rms_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(rms_selector_state, 5);
#if PY_VERSION_HEX < 0x030C0000
    auto* od = (PyDictObject*)owner;
    auto* dd = (PyDictObject*)dispatch;
    if (rms_sel_cached_ok && od == rms_sel_owner_dict && dd == rms_sel_dispatch_dict
            && od->ma_version_tag && od->ma_version_tag == rms_sel_owner_ver
            && dd->ma_version_tag && dd->ma_version_tag == rms_sel_dispatch_ver)
        return true;
#endif
    static PyObject* k_std = nullptr;
    static PyObject* k_acl = nullptr;
    static PyObject* k_hooks = nullptr;
    static PyObject* k_tr = nullptr;
    static PyObject* k_inf = nullptr;
    static PyObject* k_sel = nullptr;
    static PyObject* k_ctx = nullptr;
    static PyObject* k_nat = nullptr;
    bool ok = PyDict_GetItem(owner, interned(k_std, "_standard_rms_norm")) == standard_rms_norm
        && PyDict_GetItem(owner, interned(k_acl, "_acl_bfloat16_rms_norm")) == PyTuple_GET_ITEM(rms_selector_state, 1)
        && PyDict_GetItem(owner, interned(k_hooks, "_backend_hooks")) == PyTuple_GET_ITEM(rms_selector_state, 2)
        && PyDict_GetItem(owner, interned(k_tr, "_rms_norm_training_cuda")) == PyTuple_GET_ITEM(rms_selector_state, 3)
        && PyDict_GetItem(owner, interned(k_inf, "_rms_norm_cuda")) == PyTuple_GET_ITEM(rms_selector_state, 4)
        && PyDict_GetItem(dispatch, interned(k_sel, "select_kernel")) == PyTuple_GET_ITEM(rms_selector_state, 6)
        && PyDict_GetItem(dispatch, interned(k_ctx, "dispatch_context")) == PyTuple_GET_ITEM(rms_selector_state, 7)
        && PyDict_GetItem(dispatch, interned(k_nat, "_NATIVE_SELECT")) == PyTuple_GET_ITEM(rms_selector_state, 8);
#if PY_VERSION_HEX < 0x030C0000
    rms_sel_owner_dict = od;
    rms_sel_dispatch_dict = dd;
    rms_sel_owner_ver = od->ma_version_tag;
    rms_sel_dispatch_ver = dd->ma_version_tag;
    rms_sel_cached_ok = ok && rms_sel_owner_ver != 0 && rms_sel_dispatch_ver != 0;
#endif
    return ok;
}

// A registered backend already owns RMSNorm's arithmetic and validation.
// Avoid the Python module/hook wrappers around that same provider. None means
// both providers declined and dispatch_native must continue to the module's
// forward, without calling either provider a second time.
PyObject* rms_norm_registered_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if ((!acl_possible && runtime_flag_use_cuda()
             && accelerator_backend_id() != BackendId::Rocm)
            || !runtime_flag_no_grad() || !dict || !is_var(x)
            || !rms_selector_unchanged()) return nullptr;
    // A property can present a different weight/epsilon from the instance's
    // stored values. Preserve Python attribute resolution for those modules.
    PyObjHolder weight_name(PyUnicode_FromString("weight"));
    PyObjHolder epsilon_name(PyUnicode_FromString("variance_epsilon"));
    if (_PyType_Lookup(Py_TYPE(module), weight_name.obj)
            || _PyType_Lookup(Py_TYPE(module), epsilon_name.obj)) return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* eps = PyDict_GetItemString(dict, "variance_epsilon");
    if (!weight || !is_var(weight) || !eps || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    NanoString input_dtype = GET_RAW_PTR(VarHolder, x)->var->dtype();
    NanoString weight_dtype = GET_RAW_PTR(VarHolder, weight)->var->dtype();
    if (input_dtype != weight_dtype) return nullptr;
    // Gradient-enabled calls stay with the Python owner; inference with
    // matching FP16/BF16/FP32 weight reaches the registered RMSNorm kernel directly.
    if ((input_dtype != ns_float16 && input_dtype != ns_bfloat16 && input_dtype != ns_float32)
            || (weight_dtype != ns_float16 && weight_dtype != ns_bfloat16 && weight_dtype != ns_float32))
        return nullptr;
    PyObjHolder call_args(PyTuple_Pack(3, x, weight, eps));
    for (PyObject* name : {rms_training_name, rms_inference_name}) {
        PyObject* selected = kernel_select(name, call_args.obj, nullptr);
        if (!selected) return nullptr;
        PyObjHolder kernel(selected);
        if (selected == Py_None) continue;
        PyObject* result;
        {
            GraphLockSuspend python_call;
            result = PyObject_CallObject(selected, call_args.obj);
        }
        if (!result || result != Py_None) return result;
        Py_DECREF(result);
    }
    Py_INCREF(Py_None);
    return Py_None;
}


Op* pending_binary(Var* value, NanoString operation);
Var* scalar_bound(Var* bound);

bool ensure_sandwich_rms_helpers() {
    if (sandwich_rms_lookup_tried) return sandwich_rms_source_fn && rms_add_source_fn;
    sandwich_rms_lookup_tried = true;
    PyObjHolder mod(PyImport_ImportModule("jittor.backends.cuda.kernels.nn.rms_norm_cuda"));
    if (!mod.obj) { PyErr_Clear(); return false; }
    PyObject* sand = PyObject_GetAttrString(mod.obj, "_sandwich_rms_norm_source");
    PyObject* radd = PyObject_GetAttrString(mod.obj, "_rms_norm_add_source");
    if (!sand || !radd) {
        Py_XDECREF(sand);
        Py_XDECREF(radd);
        PyErr_Clear();
        return false;
    }
    sandwich_rms_source_fn = sand;
    rms_add_source_fn = radd;
    return true;
}

bool match_pending_rms_norm(Var* v, Var*& raw_x, Var*& w_post, double& eps_post, bool& post_rbw) {
    if (!v || v->holder || v->is_finished() || v->mem_ptr || v->share_src
            || v->share_next || v->_outputs.size() != 1)
        return false;
    auto* op = v->input();
    if (!op || !op->is_op(op_ids::code()) || op->_inputs.size() != 2 || op->_outputs.size() != 1)
        return false;
    auto* code = static_cast<CodeOp*>(op);
    auto rbw_it = code->data.find("_jt_rms_norm_rbw");
    auto eps_it = code->data.find("eps");
    if (rbw_it == code->data.end() || eps_it == code->data.end())
        return false;
    Var* rx = code->_inputs[0];
    Var* wp = code->_inputs[1];
    if (!rx || !wp || rx->shape != v->shape || rx->dtype() != v->dtype()
            || wp->dtype() != v->dtype() || !rx->is_contiguous() || !wp->is_contiguous()
            || rx->placement != v->placement || wp->placement != v->placement)
        return false;
    raw_x = rx;
    w_post = wp;
    eps_post = eps_it->second;
    post_rbw = (rbw_it->second != 0.0);
    return true;
}

void maybe_fuse_post_norm_residual(PyObject* x) {
    if (!runtime_flag_no_grad() || keep_graph == 1 || amp_reg || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda)
        return;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* v = holder->var;
    if (v->is_finished() || v->mem_ptr) return;
    const auto dtype = v->dtype();
    if (dtype != ns_bfloat16 && dtype != ns_float16) return;
    if ((v->holder && v->holder != holder) || holder->view || holder->views || holder->capture_record
            || v->share_src || v->share_next || !v->_outputs.empty()
            || v->liveness.backward.count() != 1 || v->num <= 0
            || !v->placement.explicit_backend
            || v->placement.device.backend != BackendId::Cuda)
        return;
    int rank = (int)v->shape.size();
    if (rank < 1) return;
    int64 hidden = v->shape[rank - 1];
    if (hidden <= 0 || (hidden % 8) != 0 || hidden > 16384) return;
    auto version = v->peek_storage_version();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return;
    auto* addition = pending_binary(v, ns_add);
    if (!addition) return;
    Var* left = addition->input(0);
    Var* right = addition->input(1);
    Var* raw_x = nullptr;
    Var* w_post = nullptr;
    Var* other = nullptr;
    double eps_post = 0.0;
    bool post_rbw = false;
    if (match_pending_rms_norm(right, raw_x, w_post, eps_post, post_rbw)) {
        other = left;
    } else if (match_pending_rms_norm(left, raw_x, w_post, eps_post, post_rbw)) {
        other = right;
    } else {
        return;
    }
    if (!other || other->dtype() != dtype || !other->is_contiguous()
            || other->shape != v->shape || other->placement != v->placement)
        return;
    if (!ensure_sandwich_rms_helpers()) return;
    const auto key = std::make_tuple(hidden, uint32(dtype), post_rbw);
    auto found = rms_add_sources.find(key);
    if (found == rms_add_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(
            rms_add_source_fn, "LsO",
            (long long)hidden, dtype.to_cstring(),
            post_rbw ? Py_True : Py_False));
        if (!src.obj) { PyErr_Clear(); return; }
        const char* source = PyUnicode_AsUTF8(src.obj);
        if (!source) { PyErr_Clear(); return; }
        found = rms_add_sources.emplace(key, &code_source_token("", source)).first;
    }
    static auto make_code = op_constructor<vector<VarPtr>, vector<NanoVector>&&,
        vector<NanoString>&&, vector<Var*>&&, const string*, DataMap&&, string&&>("code");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    auto outputs = make_code({v->shape}, {dtype},
                             vector<Var*>{raw_x, w_post, other},
                             found->second, {{"eps", eps_post}}, "cuda");
    VarHolder replacement(move(outputs[0]));
    replacement.stop_grad();
    replacement.var->set_storage_version(move(version));
    holder->swap(&replacement);
}

PyObject* residual_rms_norm(PyObject* x, Var* gamma, int64 hidden, int64 threads, double eps,
                            bool round_before_weight = true) {
    if (!add_rms_source_fn || !runtime_flag_no_grad() || keep_graph == 1 || amp_reg || hidden % 8
            || accelerator_backend_id() != BackendId::Cuda) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    const auto dtype = residual->dtype();
    // After an in-place op (`x *= scale`), the temporary RHS VarHolder's
    // destructor clears `residual->holder` to nullptr even though `holder` is
    // still the sole live owner (`liveness.backward.count() == 1`).
    if ((residual->holder && residual->holder != holder) || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || !residual->_outputs.empty()
            || residual->liveness.backward.count() != 1 || residual->num <= 0
            || !residual->placement.explicit_backend
            || residual->placement.device.backend != BackendId::Cuda
            || (dtype != ns_bfloat16 && dtype != ns_float16 && dtype != ns_float32))
        return nullptr;
    auto version = residual->peek_storage_version();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return nullptr;
    Var* left = nullptr;
    Var* right = nullptr;
    Var* scale_var = nullptr;
    auto peel_single_cast = [](Var* v) -> Var* {
        if (!v || v->is_finished()) return v;
        auto* op = v->input();
        if (op && op->is_op(op_ids::unary()) && op->ns == ns_cast && op->_inputs.size() == 1) {
            Var* inner = op->input(0);
            if (inner && !inner->holder && !inner->is_finished()
                    && !inner->mem_ptr && !inner->share_src && !inner->share_next
                    && inner->_outputs.size() == 1)
                return inner;
        }
        return v;
    };
    if (auto* addition = pending_binary(residual, ns_add)) {
        left = addition->input(0);
        right = addition->input(1);
    } else {
        Var* mul_node = peel_single_cast(residual);
        if (auto* mul = pending_binary(mul_node, ns_multiply)) {
            Var* m0 = mul->input(0);
            Var* m1 = mul->input(1);
            Var* add_var = nullptr;
            Var* s_cand = nullptr;
            if (Var* sb = scalar_bound(m1)) { add_var = m0; s_cand = sb; }
            else if (Var* sb = scalar_bound(m0)) { add_var = m1; s_cand = sb; }
            if (add_var && s_cand) {
                add_var = peel_single_cast(add_var);
                if (auto* sop = s_cand->is_finished() ? nullptr : s_cand->input()) {
                    if (sop->is_op(op_ids::unary()) && sop->ns == ns_cast
                            && sop->_inputs.size() == 1 && sop->input(0)->num == 1) {
                        Var* s_orig = sop->input(0);
                        if (s_orig->dtype() == dtype || s_orig->dtype() == ns_float32)
                            s_cand = s_orig;
                    }
                }
                if (add_var && !add_var->holder && !add_var->is_finished()
                        && !add_var->mem_ptr && !add_var->share_src && !add_var->share_next
                        && add_var->_outputs.size() == 1
                        && (s_cand->dtype() == dtype || s_cand->dtype() == ns_float32)
                        && s_cand->is_contiguous() && var_on_cuda_or_ambient(s_cand)) {
                    if (auto* addition = pending_binary(add_var, ns_add)) {
                        left = addition->input(0);
                        right = addition->input(1);
                        scale_var = s_cand;
                    }
                }
            }
        }
    }
    if (!left || !right) return nullptr;
    for (const Var* value : {left, right, gamma})
        if (value->dtype() != dtype || !value->is_contiguous()
                || value->placement != residual->placement) return nullptr;
    if (left->shape != residual->shape || right->shape != residual->shape) return nullptr;
    const bool has_res_scale = (scale_var != nullptr);
    static auto make_code = op_constructor<vector<VarPtr>, vector<NanoVector>&&,
        vector<NanoString>&&, vector<Var*>&&, const string*, DataMap&&, string&&>("code");
    if ((dtype == ns_bfloat16 || dtype == ns_float16) && ensure_sandwich_rms_helpers()) {
        Var* raw_x = nullptr;
        Var* w_post = nullptr;
        Var* other = nullptr;
        double eps_post = 0.0;
        bool post_rbw = false;
        if (match_pending_rms_norm(right, raw_x, w_post, eps_post, post_rbw))
            other = left;
        else if (match_pending_rms_norm(left, raw_x, w_post, eps_post, post_rbw))
            other = right;
        if (other && raw_x && w_post) {
            const auto skey = std::make_tuple(hidden, uint32(dtype), post_rbw, round_before_weight, has_res_scale);
            auto sfound = sandwich_rms_sources.find(skey);
            if (sfound == sandwich_rms_sources.end()) {
                PyObjHolder src(PyObject_CallFunction(
                    sandwich_rms_source_fn, "LsOOO",
                    (long long)hidden, dtype.to_cstring(),
                    post_rbw ? Py_True : Py_False,
                    round_before_weight ? Py_True : Py_False,
                    has_res_scale ? Py_True : Py_False));
                if (!src.obj) return nullptr;
                const char* source = PyUnicode_AsUTF8(src.obj);
                if (!source) return nullptr;
                sfound = sandwich_rms_sources.emplace(skey, &code_source_token("", source)).first;
            }
            PyTensorFrontendScope scope(x, nullptr, 0, false);
            vector<Var*> sand_inputs = has_res_scale
                ? vector<Var*>{raw_x, w_post, other, gamma, scale_var}
                : vector<Var*>{raw_x, w_post, other, gamma};
            auto outputs = make_code({residual->shape, residual->shape}, {dtype, dtype},
                                     move(sand_inputs), sfound->second,
                                     {{"eps_post", eps_post}, {"eps_pre", eps}}, "cuda");
            unique_ptr<VarHolder> normalized(new VarHolder(move(outputs[0])));
            normalized->stop_grad();
            PyObject* result = to_py_object<VarHolder*>(normalized.release());
            if (!result) return nullptr;
            VarHolder replacement(move(outputs[1]));
            replacement.var->set_storage_version(move(version));
            holder->swap(&replacement);
            return result;
        }
    }
    const auto key = std::make_tuple(hidden, uint32(dtype), round_before_weight, has_res_scale);
    auto found = add_rms_sources.find(key);
    if (found == add_rms_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(
            add_rms_source_fn, "LLsOOdO",
            (long long)hidden, (long long)threads, dtype.to_cstring(),
            round_before_weight ? Py_True : Py_False,
            Py_False, 0.0,
            has_res_scale ? Py_True : Py_False));
        if (!src.obj) return nullptr;
        const char* source = PyUnicode_AsUTF8(src.obj);
        if (!source) return nullptr;
        found = add_rms_sources.emplace(key, &code_source_token("", source)).first;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    vector<Var*> code_inputs = has_res_scale
        ? vector<Var*>{left, right, gamma, scale_var}
        : vector<Var*>{left, right, gamma};
    auto outputs = make_code({residual->shape, residual->shape}, {dtype, dtype},
                             move(code_inputs), found->second, {{"eps", eps}}, "cuda");
    unique_ptr<VarHolder> normalized(new VarHolder(move(outputs[0])));
    normalized->stop_grad();
    PyObject* result = to_py_object<VarHolder*>(normalized.release());
    if (!result) return nullptr;
    VarHolder replacement(move(outputs[1]));
    replacement.var->set_storage_version(move(version));
    holder->swap(&replacement);
    return result;
}

// `_standard_rms_norm` on an inference call, natively: no training kernel
// takes it, the dispatcher picks `_rms_norm_cuda` for it, and that builds its
// code operator from `_rms_norm_source`. nullptr for anything else.
PyObject* rms_norm_inference(PyObject* module, TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!dict || !is_var(x)) return nullptr;
    static PyObject* option_keys[4]{};
    const char* names[] = {"has_weight", "pass_weight", "variance_size_override", "forward_native"};
    PyTypeObject* type = Py_TYPE(module);
    bool plain_lookup = false;
    bool no_class_options = false;
    if (info.rms_lookup_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && info.rms_lookup_version == type->tp_version_tag) {
        plain_lookup = info.rms_plain_lookup;
        no_class_options = info.rms_no_class_options;
    } else {
        if (rms_getattr_state) {
            auto* owner = PyTuple_GET_ITEM(rms_getattr_state, 0);
            auto* shim_getattr = PyTuple_GET_ITEM(rms_getattr_state, 1);
            auto* native_getattr = PyTuple_GET_ITEM(rms_getattr_state, 3);
            auto* getattribute = interned(getattribute_key, "__getattribute__");
            static PyObject* k_obj = nullptr;
            static PyObject* k_orig_ga = nullptr;
            static PyObject* k_hook_tbl = nullptr;
            plain_lookup = _PyType_Lookup(type, getattribute) == _PyType_Lookup(&PyBaseObject_Type, getattribute)
                && _PyType_Lookup(type, interned(getattr_key, "__getattr__")) == shim_getattr
                && PyFunction_GET_CODE(shim_getattr) == PyTuple_GET_ITEM(rms_getattr_state, 2)
                && PyFunction_GET_CODE(native_getattr) == PyTuple_GET_ITEM(rms_getattr_state, 4)
                && !PyDict_GetItem(PyFunction_GET_GLOBALS(native_getattr), interned(k_obj, "object"))
                && PyDict_GetItem(owner, interned(k_orig_ga, "_ORIG_MODULE_GETATTR")) == native_getattr
                && PyDict_GetItem(owner, interned(k_hook_tbl, "_TORCH_HOOK_TABLES")) == PyTuple_GET_ITEM(rms_getattr_state, 5);
        }
        no_class_options = plain_lookup;
        if (no_class_options) {
            for (int i = 0; i < 4; ++i) {
                auto* key = interned(option_keys[i], names[i]);
                if (!key || _PyType_Lookup(type, key)) { no_class_options = false; break; }
            }
        }
        info.rms_plain_lookup = plain_lookup;
        info.rms_no_class_options = no_class_options;
        info.rms_lookup_version = PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            ? type->tp_version_tag : 0;
    }
    // Match the public contract guard in `_standard_rms_norm` before
    // kernel selection sees even an intentionally unused affine tensor.
    if (no_class_options) {
        for (int i = 0; i < 4; ++i) {
            auto* key = interned(option_keys[i], names[i]);
            PyObject* opt = PyDict_GetItem(dict, key);
            if (!opt) continue;
            if ((i < 2 && opt == Py_False)
                    || (i == 2 && opt != Py_None)
                    || (i == 3 && PyCallable_Check(opt)))
                return nullptr;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            auto* key = interned(option_keys[i], names[i]);
            if (!key) return nullptr;
            PyObjHolder option;
            if (plain_lookup && !_PyType_Lookup(type, key)) {
                option.obj = PyDict_GetItemWithError(dict, key);
                Py_XINCREF(option.obj);
            } else {
                option.obj = PyObject_GetAttr(module, key);
                if (!option.obj && PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
            }
            if (!option.obj) {
                if (PyErr_Occurred()) return nullptr;
                continue;
            }
            if ((i < 2 && option.obj == Py_False)
                    || (i == 2 && option.obj != Py_None)
                    || (i == 3 && PyCallable_Check(option.obj)))
                return nullptr;
        }
    }
    // These public contract guards apply to backend providers too, before
    // selection can inspect a weight the module has explicitly disabled.
    if (accelerator_backend_id() == BackendId::Rocm
            && GET_RAW_PTR(VarHolder, x)->var->dtype() == ns_bfloat16) {
        if (!rms_selector_unchanged()) return nullptr;
        return rocm_bfloat16_rms_inference(module, dict, x, rms_selector_state, acl_possible);
    }
    PyObject* registered = rms_norm_registered_inference(module, dict, x);
    if (registered || PyErr_Occurred()) return registered;
    if (!rms_inference_impl || !rms_source_fn || acl_possible) return nullptr;
    static PyObject* k_var_eps = nullptr;
    static PyObject* k_eps = nullptr;
    static PyObject* k_with_scale = nullptr;
    static PyObject* k_norm_shape = nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* eps = PyDict_GetItem(dict, interned(k_var_eps, "variance_epsilon"));
    // Single-round eps-based RMSNorm (with_scale=True): attempt fused
    // residual+RMSNorm or (residual*scalar)+RMSNorm directly when eligible,
    // otherwise fall through to Python `_standard_rms_norm` -> `_rms_norm_single_round_cuda`.
    if (!eps) {
        PyObject* eps_attr = PyDict_GetItem(dict, interned(k_eps, "eps"));
        PyObject* with_scale = PyDict_GetItem(dict, interned(k_with_scale, "with_scale"));
        if (eps_attr && with_scale == Py_True && weight && is_var(weight)
                && (PyFloat_Check(eps_attr) || PyLong_Check(eps_attr))
                && PyDict_GetItem(dict, name_bias()) == nullptr
                && PyDict_GetItem(dict, interned(k_norm_shape, "normalized_shape")) == nullptr) {
            double epsilon = PyFloat_AsDouble(eps_attr);
            if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
            Var* a = GET_RAW_PTR(VarHolder, x)->var;
            Var* gamma = GET_RAW_PTR(VarHolder, weight)->var;
            int rank = (int)a->shape.size();
            if (rank >= 1 && a->dtype() == gamma->dtype() && is_fast_norm_dtype(a->dtype())
                    && std::isfinite(epsilon) && epsilon > 0.0
                    && gamma->shape.size() == 1 && gamma->shape[0] == a->shape[rank - 1]
                    && a->shape[rank - 1] <= 16384) {
                int64 hidden = a->shape[rank - 1];
                int64 threads = 32;
                while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
                if (PyObject* fused = residual_rms_norm(x, gamma, hidden, threads, epsilon, false))
                    return fused;
                if (PyErr_Occurred()) return nullptr;
            }
        }
        return nullptr;
    }
    if (!weight || !is_var(weight) || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    if (PyDict_GetItem(dict, name_bias()) != nullptr
            || PyDict_GetItem(dict, interned(k_norm_shape, "normalized_shape")) != nullptr)
        return nullptr;
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* gamma = GET_RAW_PTR(VarHolder, weight)->var;
    if (a->dtype() != gamma->dtype()) return nullptr;
    // Zero-JIT precompiled CUDA FastRmsNormOp when the default CUDA RMSNorm
    // inference kernel is sole candidate and training declines under no_grad.
    if (runtime_flag_use_cuda() && accelerator_backend_id() == BackendId::Cuda
            && runtime_flag_no_grad() && !amp_reg && is_fast_norm_dtype(a->dtype())
            && var_on_cuda_or_ambient(a) && var_on_cuda_or_ambient(gamma)
            && (!rms_selector_state || rms_selector_unchanged())
            && std::isfinite(epsilon) && epsilon > 0.0
            && has_op("fast_rms_norm")) {
        int rank = (int)a->shape.size();
        bool dims_ok = rank >= 1;
        for (int i = 0; i < rank && dims_ok; ++i)
            if (a->shape[i] <= 0) dims_ok = false;
        if (dims_ok && a->shape[rank - 1] <= 16384
                && gamma->shape.size() == 1 && gamma->shape[0] == a->shape[rank - 1]) {
            uint64_t cur = kernel_registry_epoch();
            if (rms_train_epoch != cur) {
                rms_train_epoch = cur;
                rms_train_declines_no_grad =
                    kernel_cuda_declines_no_grad_rms_training("nn.rms_norm.training");
            }
            if (rms_train_declines_no_grad
                    && rms_inf_sole_cache.check("nn.rms_norm.inference", rms_inference_impl)) {
                int64 hidden = a->shape[rank - 1];
                int64 threads = 32;
                while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
                if (PyObject* fused = residual_rms_norm(x, gamma, hidden, threads, epsilon, true))
                    return fused;
                if (PyErr_Occurred()) return nullptr;
                // For small-hidden high-row half-precision RMSNorms (e.g. QK-norm
                // H=128/256, rows>=1024) during graph capture, prefer the subwarp
                // vectorized JIT kernel (~1.9 us vs ~4.0 us full-warp eager kernel).
                if (!(keep_graph == 2 && hidden <= 256 && (hidden % 8) == 0
                        && (a->dtype() == ns_bfloat16 || a->dtype() == ns_float16)
                        && (a->num / hidden) >= 1024)) {
                    PyTensorFrontendScope scope(x, nullptr, 0, false);
                    return to_py_object<VarHolder*>(
                        new VarHolder(make_fast_rms_norm(a, gamma, epsilon)));
                }
            }
        }
    }
    PyObjHolder call_args(PyTuple_Pack(3, x, weight, eps));
    PyObjHolder training(kernel_select(rms_training_name, call_args.obj, nullptr));
    if (!training.obj || training.obj != Py_None) return nullptr;
    PyObjHolder inference(kernel_select(rms_inference_name, call_args.obj, nullptr));
    if (!inference.obj || inference.obj != rms_inference_impl) return nullptr;
    int64 hidden = a->shape[a->shape.size() - 1];
    int64 threads = 32;
    while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
    if (PyObject* fused = residual_rms_norm(x, gamma, hidden, threads, epsilon))
        return fused;
    if (PyErr_Occurred()) return nullptr;
    auto found = rms_sources.find(hidden);
    if (found == rms_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(rms_source_fn, "LLLd",
            (long long)hidden, (long long)threads, (long long)(threads / 32), epsilon));
        if (!src.obj) return nullptr;
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(src.obj, &size);
        if (!text) return nullptr;
        const auto& source = code_source_token("", string(text, size));
        found = rms_sources.emplace(hidden, &source).first;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(a->shape, a->dtype(), {a, gamma},
        found->second, DataMap{{"eps", epsilon}, {"_jt_rms_norm_rbw", 1.0}}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

Op* pending_binary(Var* value, NanoString operation) {
    auto* op = value->is_finished() ? nullptr : value->input();
    return op && op->is_op(op_ids::binary()) && op->ns == operation
        && op->_inputs.size() == 2 ? op : nullptr;
}

Var* scalar_bound(Var* bound) {
    while (auto* op = bound->is_finished() ? nullptr : bound->input()) {
        if (!op->is_op(op_ids::broadcast_to()) || op->_inputs.size() != 1) break;
        bound = op->input(0);
    }
    return bound->num == 1 ? bound : nullptr;
}

bool host_float_bound(Var* var, float& out) {
    if (!var || var->num != 1 || var->is_finished()) return false;
    Op* producer = var->input();
    if (!producer || !producer->is_op(op_ids::array())) return false;
    auto* array = static_cast<ArrayOp*>(producer);
    if (!array->host_value_known()) return false;
    if (var->dtype() == ns_float32) { out = *array->ptr<float32>(); return true; }
    if (var->dtype() == ns_float16) { out = float(*array->ptr<float16>()); return true; }
    if (var->dtype() == ns_bfloat16) { out = float(*array->ptr<bfloat16>()); return true; }
    if (var->dtype() == ns_float64) { out = static_cast<float>(*array->ptr<float64>()); return true; }
    return false;
}

Var* channel_scale_1d(Var* v, int64 hidden, NanoString dtype) {
    if (!v || v->dtype() != dtype) return nullptr;
    for (int depth = 0; depth < 4 && !v->is_finished(); ++depth) {
        Op* op = v->input();
        if (op && op->is_op(op_ids::broadcast_to()) && op->_inputs.size() == 1) {
            v = op->input(0);
            continue;
        }
        break;
    }
    if (v->is_contiguous() && v->num == hidden
            && v->shape.size() > 0 && v->shape[v->shape.size() - 1] == hidden) {
        return v;
    }
    if (v->shape.size() > 0 && v->shape[v->shape.size() - 1] == hidden
            && v->storage_strides.size() == v->shape.size()
            && v->storage_strides[v->storage_strides.size() - 1] == 1
            && v->storage_offset_bytes == 0) {
        bool all_zero_outer = true;
        for (uint i = 0; i + 1 < v->shape.size(); ++i) {
            if (v->shape[i] > 1 && v->storage_strides[i] != 0) {
                all_zero_outer = false;
                break;
            }
        }
        if (all_zero_outer) {
            if (v->share_src && v->share_offset == 0
                    && v->share_src->dtype() == dtype
                    && v->share_src->is_contiguous()
                    && v->share_src->num == hidden) {
                return v->share_src;
            }
            if (v->mem_ptr && v->share_next) {
                Var* cur = v->share_next;
                for (int hops = 0; cur && cur != v && hops < 8; ++hops, cur = cur->share_next) {
                    if (cur->mem_ptr == v->mem_ptr && cur->dtype() == dtype
                            && cur->is_contiguous() && cur->num == hidden) {
                        return cur;
                    }
                }
            }
        }
    }
    return nullptr;
}

PyObject* residual_layer_norm(PyObject* x, Var* gamma, Var* beta, int64 hidden, double eps) {
    if (!residual_layer_norm_source_fn || !runtime_flag_no_grad() || keep_graph == 1
            || accelerator_backend_id() != BackendId::Cuda || hidden < 128
            || hidden > 4096 || hidden % 8)
        return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    // The fused op supplies the residual for subsequent readers. Keep every
    // existing reader and visible storage alias on the original graph.
    // After an in-place op (`x *= scale`), the temporary RHS VarHolder's
    // destructor clears `residual->holder` to nullptr even though `holder` is
    // still the sole live owner (`liveness.backward.count() == 1`).
    if ((residual->holder && residual->holder != holder) || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || !residual->_outputs.empty()
            || residual->liveness.backward.count() != 1 || residual->num <= 0)
        return nullptr;
    auto version = residual->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return nullptr;

    auto dtype = residual->dtype();
    Var* sum = residual;
    Var* lower = nullptr;
    Var* upper = nullptr;
    if (auto* minimum = pending_binary(residual, ns_minimum)) {
        auto* maximum = pending_binary(minimum->input(1), ns_maximum);
        if (!maximum) return nullptr;
        lower = scalar_bound(maximum->input(0));
        upper = scalar_bound(minimum->input(0));
        if (!lower || !upper || lower->dtype() != dtype || upper->dtype() != dtype)
            return nullptr;
        sum = maximum->input(1);
    }
    auto* addition = pending_binary(sum, ns_add);
    if (!addition || sum->dtype() != dtype || sum->shape != residual->shape)
        return nullptr;
    Var* left = addition->input(0);
    Var* right = addition->input(1);
    Var* rscale = nullptr;
    if (!lower) {
        auto try_extract_rscale = [&](Var*& scaled_branch, Var* other_branch) -> bool {
            if (!other_branch || other_branch->dtype() != dtype
                    || !other_branch->is_contiguous() || other_branch->shape != residual->shape)
                return false;
            Op* mul = pending_binary(scaled_branch, ns_multiply);
            if (!mul || scaled_branch->dtype() != dtype || scaled_branch->shape != residual->shape)
                return false;
            Var* m0 = mul->input(0);
            Var* m1 = mul->input(1);
            if (Var* s = channel_scale_1d(m1, hidden, dtype)) {
                if (m0->dtype() == dtype && m0->is_contiguous() && m0->shape == residual->shape) {
                    scaled_branch = m0;
                    rscale = s;
                    return true;
                }
            }
            if (Var* s = channel_scale_1d(m0, hidden, dtype)) {
                if (m1->dtype() == dtype && m1->is_contiguous() && m1->shape == residual->shape) {
                    scaled_branch = m1;
                    rscale = s;
                    return true;
                }
            }
            return false;
        };
        if (try_extract_rscale(right, left)) {
            // left + right * rscale
        } else if (try_extract_rscale(left, right)) {
            std::swap(left, right);
        }
    }
    for (Var* value : {left, right, gamma, beta, rscale})
        if (value && (value->dtype() != dtype || !value->is_contiguous())) return nullptr;
    if (left->shape != residual->shape || right->shape != residual->shape)
        return nullptr;

    bool narrow = dtype != ns_float32;
    float lower_val = 0.0f, upper_val = 0.0f;
    bool const_bounds = lower && upper
        && host_float_bound(lower, lower_val) && host_float_bound(upper, upper_val);
    auto key = std::make_tuple(
        hidden, lower != nullptr, narrow, beta != nullptr, const_bounds, rscale != nullptr);
    auto found = residual_layer_norm_sources.find(key);
    if (found == residual_layer_norm_sources.end()) {
        PyObjHolder source(PyObject_CallFunction(residual_layer_norm_source_fn, "LOOOOO",
            static_cast<long long>(hidden), lower ? Py_True : Py_False,
            narrow ? Py_True : Py_False, beta ? Py_True : Py_False,
            const_bounds ? Py_True : Py_False, rscale ? Py_True : Py_False));
        if (!source.obj || !PyTuple_Check(source.obj) || PyTuple_GET_SIZE(source.obj) != 2)
            return nullptr;
        const char* header = PyUnicode_AsUTF8(PyTuple_GET_ITEM(source.obj, 0));
        const char* launch = PyUnicode_AsUTF8(PyTuple_GET_ITEM(source.obj, 1));
        if (!header || !launch) return nullptr;
        const auto& token = code_source_token(header, launch);
        found = residual_layer_norm_sources.emplace(key, &token).first;
    }

    static auto make_code_multi = op_constructor<vector<VarPtr>, vector<NanoVector>&&,
        vector<NanoString>&&, vector<Var*>&&, const string*, DataMap&&, string&&>("code");
    vector<Var*> inputs{left, right, gamma};
    if (beta) inputs.push_back(beta);
    if (rscale) inputs.push_back(rscale);
    DataMap data{{"eps", eps}};
    if (lower) {
        if (const_bounds) {
            data["lower"] = static_cast<double>(lower_val);
            data["upper"] = static_cast<double>(upper_val);
        } else {
            inputs.push_back(lower);
            inputs.push_back(upper);
        }
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    auto outputs = make_code_multi({residual->shape, residual->shape}, {dtype, dtype},
        move(inputs), found->second, move(data), "cuda");
    unique_ptr<VarHolder> normalized(new VarHolder(move(outputs[0])));
    normalized->stop_grad();
    PyObject* result = to_py_object<VarHolder*>(normalized.release());
    if (!result) return nullptr;
    VarHolder replacement(move(outputs[1]));
    replacement.var->set_storage_version(move(version));
    holder->swap(&replacement);
    return result;
}

// `nn.LayerNorm` on an inference call: supports affine (weight + bias),
// weight-only (`bias=None`, e.g. Bark's `LayerNorm(bias=False)`), and
// non-affine (`elementwise_affine=False`) for float32/float16/bfloat16 via
// precompiled `FastLayerNormOp` on CUDA (zero JIT, CUDA-Graph safe).
PyObject* layer_norm_inference(PyObject* dict, PyObject* x) {
    if (!layer_norm_impl || !layer_norm_source_fn || amp_reg || !runtime_flag_use_cuda()
            || !dict || !is_var(x))
        return nullptr;
    static PyObject* k_ln_shape = nullptr;
    static PyObject* k_ln_eps = nullptr;
    static PyObject* k_ln_affine = nullptr;
    PyObject* shape = PyDict_GetItem(dict, interned(k_ln_shape, "normalized_shape"));
    PyObject* eps = PyDict_GetItem(dict, interned(k_ln_eps, "eps"));
    PyObject* affine = PyDict_GetItem(dict, interned(k_ln_affine, "elementwise_affine"));
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!shape || !PyTuple_Check(shape) || PyTuple_GET_SIZE(shape) != 1
            || !eps || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    bool w_is_var = weight && is_var(weight);
    bool b_is_var = bias && is_var(bias);
    bool w_is_none = !weight || weight == Py_None;
    bool b_is_none = !bias || bias == Py_None;
    if (affine == Py_True) {
        if (!w_is_var || (!b_is_var && !b_is_none)) return nullptr;
    } else if (affine == Py_False) {
        if (!w_is_none || !b_is_none) return nullptr;
    } else {
        return nullptr;
    }
    PyObject* size = PyTuple_GET_ITEM(shape, 0);
    if (!PyLong_CheckExact(size)) return nullptr;
    int64 hidden = PyLong_AsLongLong(size);
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    const bool has_bias = b_is_var;
    Var* gamma = w_is_var ? GET_RAW_PTR(VarHolder, weight)->var : nullptr;
    Var* beta = b_is_var ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
    int rank = a->shape.size();
    if (!rank || hidden <= 0 || a->shape[rank - 1] != hidden || a->num < 0) return nullptr;
    if (gamma && (gamma->shape.size() != 1 || gamma->shape[0] != hidden)) return nullptr;
    if (beta && (beta->shape.size() != 1 || beta->shape[0] != hidden)) return nullptr;
    if (!runtime_flag_no_grad() && (!a->is_stop_grad()
            || (gamma && !gamma->is_stop_grad())
            || (beta && !beta->is_stop_grad())))
        return nullptr;
    // Zero-JIT precompiled CUDA FastLayerNormOp when dtypes match and CUDA is active.
    if (accelerator_backend_id() == BackendId::Cuda
            && is_fast_norm_dtype(a->dtype())
            && (!gamma || gamma->dtype() == a->dtype())
            && (!beta || beta->dtype() == a->dtype())
            && var_on_cuda_or_ambient(a)
            && (!gamma || var_on_cuda_or_ambient(gamma))
            && (!beta || var_on_cuda_or_ambient(beta))
            && has_op("fast_layer_norm")
            && ln_inf_sole_cache.check("nn.layer_norm.inference", layer_norm_impl)) {
        if (gamma) {
            PyObject* fused = residual_layer_norm(x, gamma, beta, hidden, epsilon);
            if (fused || PyErr_Occurred()) return fused;
        }
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        VarPtr res;
        if (gamma && beta)      res = make_fast_layer_norm_2(a, gamma, beta, epsilon);
        else if (gamma)         res = make_fast_layer_norm_1(a, gamma, epsilon);
        else                    res = make_fast_layer_norm_0(a, epsilon);
        return to_py_object<VarHolder*>(new VarHolder(move(res)));
    }
    if (!gamma) return nullptr;
    PyObjHolder zero_bias;
    if (!has_bias) {
        zero_bias.obj = PyFloat_FromDouble(0.0);
        if (!zero_bias.obj) return nullptr;
    }
    PyObjHolder call_args(PyTuple_Pack(5, x, shape, weight, has_bias ? bias : zero_bias.obj, eps));
    if (!call_args.obj) return nullptr;
    PyObjHolder chosen(kernel_select(layer_norm_name, call_args.obj, nullptr));
    if (!chosen.obj || chosen.obj != layer_norm_impl) {
        if (!chosen.obj) PyErr_Clear();
        return nullptr;
    }
    PyObject* fused = residual_layer_norm(x, gamma, beta, hidden, epsilon);
    if (fused || PyErr_Occurred()) return fused;
    if (auto* eager = cuda_inference_layer_norm(x, a, gamma, beta, hidden, epsilon))
        return eager;
    if (PyErr_Occurred()) return nullptr;
    bool warp = hidden <= 1024 && a->num / hidden >= 1024;
    auto key = std::make_tuple(hidden, warp, has_bias);
    auto found = layer_norm_sources.find(key);
    if (found == layer_norm_sources.end()) {
        PyObject* source_fn = has_bias ? layer_norm_source_fn : layer_norm_weight_only_source_fn;
        if (!source_fn) return nullptr;
        PyObjHolder src(PyObject_CallFunction(source_fn, "LO",
            (long long)hidden, warp ? Py_True : Py_False));
        if (!src.obj) return nullptr;
        Py_ssize_t length;
        const char* text = PyUnicode_AsUTF8AndSize(src.obj, &length);
        if (!text) return nullptr;
        const auto& source = code_source_token("", string(text, length));
        found = layer_norm_sources.emplace(key, &source).first;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    auto inputs = beta ? vector<Var*>{a, gamma, beta} : vector<Var*>{a, gamma};
    unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(a->shape, a->dtype(), move(inputs),
        found->second, DataMap{{"eps", epsilon}}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

bool dict_has_hooks_or_fsdp(PyObject* dict) {
    if (!dict) return true;
    const char* hooks[] = {"_forward_pre_hooks", "_forward_hooks",
                          "_input_backward_hooks", "_output_backward_hooks",
                          "_full_backward_hooks"};
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); ++i) {
        PyObject* table = PyDict_GetItem(dict, interned(hook_keys[i], hooks[i]));
        if (!table) continue;
        if (PyDict_CheckExact(table)
                || (ordered_dict_type && (PyObject*)Py_TYPE(table) == ordered_dict_type)) {
            if (PyDict_GET_SIZE(table) != 0) return true;
        } else {
            Py_INCREF(dict);
            PyObjHolder dict_holder(dict);
            if (PyObject_IsTrue(table)) return true;
        }
    }
    if (PyDict_GetItem(dict, interned(fsdp_state_key, "_fsdp_state"))) return true;
    return false;
}

bool ensure_gated_mlp_helpers() {
    if (gated_mlp_lookup_tried) return gated_mlp_verify_fn && gated_mlp_cuda_fn;
    gated_mlp_lookup_tried = true;
    PyObjHolder mod(PyImport_ImportModule("jittor.backends.cuda.kernels.cublas.lt_linear_cuda"));
    if (!mod.obj) { PyErr_Clear(); return false; }
    PyObject* verify = PyObject_GetAttrString(mod.obj, "is_standard_gated_mlp_class");
    PyObject* kernel = PyObject_GetAttrString(mod.obj, "lt_gated_mlp_cuda");
    PyObject* record = PyObject_GetAttrString(mod.obj, "record_gated_mlp_discovery");
    if (!verify || !kernel) {
        Py_XDECREF(verify);
        Py_XDECREF(kernel);
        Py_XDECREF(record);
        PyErr_Clear();
        return false;
    }
    if (!record) PyErr_Clear();
    gated_mlp_verify_fn = verify;
    gated_mlp_cuda_fn = kernel;
    gated_mlp_record_fn = record;
    return true;
}

PyObject* plain_biasless_linear_weight(PyObject* mod) {
    if (!mod) return nullptr;
    TypeInfo& sub_info = info_of(Py_TYPE(mod));
    refresh_frontend_dispatch(Py_TYPE(mod), sub_info);
    if (!sub_info.frontend_dispatch || sub_info.fast_execute != FastExecuteKind::Linear
            || sub_info.prefer_forward)
        return nullptr;
    PyObject** dptr = _PyObject_GetDictPtr(mod);
    PyObject* d = dptr ? *dptr : nullptr;
    if (!d || dict_has_hooks_or_fsdp(d)) return nullptr;
    if (PyDict_GetItem(d, name_forward()) || PyDict_GetItem(d, name_execute())) return nullptr;
    PyObject* bias = PyDict_GetItem(d, name_bias());
    if (bias && bias != Py_None) return nullptr;
    PyObject* w = PyDict_GetItem(d, name_weight());
    return (w && is_var(w)) ? w : nullptr;
}

const char* recognize_gated_mlp_act(PyObject* act_obj) {
    if (!act_obj) return nullptr;
    if (act_obj == silu_function) return "silu";
    PyTypeObject* atype = Py_TYPE(act_obj);
    PyObject** adptr = _PyObject_GetDictPtr(act_obj);
    PyObject* adict = adptr ? *adptr : nullptr;
    if (adict && dict_has_hooks_or_fsdp(adict)) return nullptr;
    if (adict && PyDict_GetItem(adict, name_forward())) return nullptr;
    const char* tname = atype->tp_name;
    if (!tname) return nullptr;
    const char* dot = std::strrchr(tname, '.');
    const char* short_name = dot ? dot + 1 : tname;
    if (std::strcmp(short_name, "SiLU") == 0 || std::strcmp(short_name, "SiLUActivation") == 0)
        return "silu";
    if (std::strcmp(short_name, "GELUTanh") == 0
            || std::strcmp(short_name, "PytorchGELUTanh") == 0
            || std::strcmp(short_name, "NewGELUActivation") == 0)
        return "gelu_tanh";
    if (std::strcmp(short_name, "GELU") == 0 && adict) {
        static PyObject* k_kw = nullptr;
        static PyObject* k_approx = nullptr;
        PyObject* kw = PyDict_GetItem(adict, interned(k_kw, "kw"));
        PyObject* approx = (kw && PyDict_Check(kw))
            ? PyDict_GetItem(kw, interned(k_approx, "approximate"))
            : PyDict_GetItem(adict, interned(k_approx, "approximate"));
        if (approx && PyUnicode_Check(approx) && PyUnicode_CompareWithASCIIString(approx, "tanh") == 0)
            return "gelu_tanh";
    }
    return nullptr;
}

PyObject* gated_mlp_inference(PyObject* module, TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!dict || !runtime_flag_no_grad() || amp_reg || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return nullptr;
    if (info.gated_mlp_kind == 1) return nullptr;
    static PyObject* k_gate = nullptr;
    static PyObject* k_up = nullptr;
    static PyObject* k_down = nullptr;
    static PyObject* k_act = nullptr;
    PyObject* gate_mod = PyDict_GetItem(dict, interned(k_gate, "gate_proj"));
    PyObject* up_mod = PyDict_GetItem(dict, interned(k_up, "up_proj"));
    PyObject* down_mod = PyDict_GetItem(dict, interned(k_down, "down_proj"));
    PyObject* act_obj = PyDict_GetItem(dict, interned(k_act, "act_fn"));
    if (!gate_mod || !up_mod || !down_mod || !act_obj) return nullptr;
    if (!ensure_gated_mlp_helpers()) return nullptr;
    if (info.gated_mlp_kind == 0) {
        PyObject* res = nullptr;
        {
            GraphLockSuspend python_call;
            res = PyObject_CallOneArg(gated_mlp_verify_fn, (PyObject*)Py_TYPE(module));
        }
        if (!res) { PyErr_Clear(); info.gated_mlp_kind = 1; return nullptr; }
        bool ok = (res == Py_True);
        Py_DECREF(res);
        info.gated_mlp_kind = ok ? 2 : 1;
        if (!ok) return nullptr;
    }
    const char* act_name = recognize_gated_mlp_act(act_obj);
    if (!act_name) return nullptr;
    PyObject* w_gate = plain_biasless_linear_weight(gate_mod);
    PyObject* w_up = plain_biasless_linear_weight(up_mod);
    PyObject* w_down = plain_biasless_linear_weight(down_mod);
    if (!w_gate || !w_up || !w_down) return nullptr;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->dtype() != ns_bfloat16 && xv->dtype() != ns_float16) return nullptr;
    static PyObject* k_silu_str = nullptr;
    static PyObject* k_gelu_tanh_str = nullptr;
    PyObject* act_py = (act_name[0] == 's')
        ? interned(k_silu_str, "silu")
        : interned(k_gelu_tanh_str, "gelu_tanh");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    PyObject* out = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* call_vals[5] = {x, w_gate, w_up, w_down, act_py};
        out = PyObject_Vectorcall(gated_mlp_cuda_fn, call_vals, 5, nullptr);
    }
    if (!out) return nullptr;
    if (out == Py_None) {
        Py_DECREF(out);
        return nullptr;
    }
    return out;
}

void maybe_record_gated_mlp_discovery(PyObject* module, PyObject* x) {
    if (!parallel_linear_scope || !runtime_flag_no_grad() || amp_reg || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return;
    TypeInfo& info = info_of(Py_TYPE(module));
    if (!info.prefer_forward || info.gated_mlp_kind == 1) return;
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (!dict || dict_has_hooks_or_fsdp(dict) || PyDict_GetItem(dict, name_forward())) return;
    static PyObject* k_gate = nullptr;
    static PyObject* k_up = nullptr;
    static PyObject* k_down = nullptr;
    static PyObject* k_act = nullptr;
    PyObject* gate_mod = PyDict_GetItem(dict, interned(k_gate, "gate_proj"));
    PyObject* up_mod = PyDict_GetItem(dict, interned(k_up, "up_proj"));
    PyObject* down_mod = PyDict_GetItem(dict, interned(k_down, "down_proj"));
    PyObject* act_obj = PyDict_GetItem(dict, interned(k_act, "act_fn"));
    if (!gate_mod || !up_mod || !down_mod || !act_obj) return;
    if (!ensure_gated_mlp_helpers() || !gated_mlp_record_fn) return;
    if (info.gated_mlp_kind == 0) {
        PyObject* res = nullptr;
        {
            GraphLockSuspend python_call;
            res = PyObject_CallOneArg(gated_mlp_verify_fn, (PyObject*)Py_TYPE(module));
        }
        if (!res) { PyErr_Clear(); info.gated_mlp_kind = 1; return; }
        bool ok = (res == Py_True);
        Py_DECREF(res);
        info.gated_mlp_kind = ok ? 2 : 1;
        if (!ok) return;
    }
    if (!recognize_gated_mlp_act(act_obj)) return;
    PyObject* w_gate = plain_biasless_linear_weight(gate_mod);
    PyObject* w_up = plain_biasless_linear_weight(up_mod);
    PyObject* w_down = plain_biasless_linear_weight(down_mod);
    if (!w_gate || !w_up || !w_down) return;
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->dtype() != ns_bfloat16 && xv->dtype() != ns_float16) return;
    PyObject* rec = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* call_vals[4] = {x, w_gate, w_up, w_down};
        rec = PyObject_Vectorcall(gated_mlp_record_fn, call_vals, 4, nullptr);
    }
    if (!rec) PyErr_Clear();
    else Py_DECREF(rec);
}

PyObject* fused_gelu_module_inference(PyObject* module, TypeInfo& info, PyObject* dict, PyObject* x) {
    if (amp_reg || keep_graph == 1 || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return nullptr;
    if (info.gelu_module_kind == 1) return nullptr;
    if (info.gelu_module_kind == 0) {
        PyTypeObject* type = Py_TYPE(module);
        const char* tname = type->tp_name;
        uint8_t kind = 1;
        if (tname) {
            const char* dot = std::strrchr(tname, '.');
            const char* sname = dot ? dot + 1 : tname;
            PyObject* mod_name = PyObject_GetAttrString((PyObject*)type, "__module__");
            bool is_hf_act = mod_name && PyUnicode_Check(mod_name)
                && std::strstr(PyUnicode_AsUTF8(mod_name), "transformers.activations") != nullptr;
            Py_XDECREF(mod_name);
            PyErr_Clear();
            if (is_hf_act
                    && (std::strcmp(sname, "NewGELUActivation") == 0
                        || std::strcmp(sname, "PytorchGELUTanh") == 0
                        || std::strcmp(sname, "FastGELUActivation") == 0)) {
                kind = 2;
            }
        }
        info.gelu_module_kind = kind;
        if (kind == 1) return nullptr;
    }
    if (!dict || dict_has_hooks_or_fsdp(dict) || PyDict_GetItem(dict, name_forward()))
        return nullptr;
    Var* v = GET_RAW_PTR(VarHolder, x)->var;
    if (!runtime_flag_no_grad()) {
        // Training fast path: route tanh-GELU activation modules directly to
        // jittor.nn.gelu(..., approximate="tanh") so they execute the vectorized
        // CUDA GeluTanhTrainingCUDA forward/backward (and bias-grad folding)
        // instead of scalar powf/tanh NVRTC graphs.
        if (v->num <= 0 || !v->is_contiguous() || !var_on_cuda_or_ambient(v)) return nullptr;
        NanoString dt = v->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return nullptr;
        if (!gelu_function_cached) {
            PyObject* modules = PyImport_GetModuleDict();
            PyObject* act_mod = modules
                ? PyDict_GetItemString(modules, "jittor.nn.functional.activation") : nullptr;
            if (act_mod) {
                PyObject* fn = PyObject_GetAttrString(act_mod, "gelu");
                if (fn) gelu_function_cached = fn;
                else PyErr_Clear();
            }
        }
        if (!gelu_function_cached) return nullptr;
        static PyObject* k_tanh_str = nullptr;
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        PyObject* out = nullptr;
        {
            GraphLockSuspend python_call;
            PyObject* call_vals[2] = {x, interned(k_tanh_str, "tanh")};
            out = PyObject_Vectorcall(gelu_function_cached, call_vals, 2, nullptr);
        }
        return out;
    }
    if (!residual_offers || PyDict_GET_SIZE(residual_offers))
        return nullptr;
    // Explicit tanh-GELU modules: fuse into upstream cuBLASLt linear via _fuse_activation.
    if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
    PyObject** xdict = _PyObject_GetDictPtr(x);
    PyObject* entry = xdict && *xdict ? PyDict_GetItem(*xdict, fuse_activation_key) : nullptr;
    if (!entry) return nullptr;
    if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 2
            || !PyLong_Check(PyTuple_GET_ITEM(entry, 0)))
        return nullptr;
    long long id = PyLong_AsLongLong(PyTuple_GET_ITEM(entry, 0));
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    if (id != (long long)v->id || v->is_finished()) return nullptr;
    static PyObject* k_gelu_tanh_str = nullptr;
    PyObjHolder build(PyTuple_GET_ITEM(entry, 1));
    Py_INCREF(build.obj);
    PyObject* fused = nullptr;
    {
        GraphLockSuspend python_call;
        fused = PyObject_CallOneArg(build.obj, interned(k_gelu_tanh_str, "gelu_tanh"));
    }
    if (!fused || fused != Py_None) return fused;
    Py_DECREF(fused);
    return nullptr;
}

PyObject* grn_module_inference(PyObject* module, TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!runtime_flag_no_grad() || amp_reg || keep_graph == 1 || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda || !is_var(x))
        return nullptr;
    if (info.grn_module_kind == 1) return nullptr;
    if (info.grn_module_kind == 0) {
        PyTypeObject* type = Py_TYPE(module);
        const char* tname = type->tp_name;
        uint8_t kind = 1;
        if (tname) {
            const char* dot = std::strrchr(tname, '.');
            const char* sname = dot ? dot + 1 : tname;
            if (std::strcmp(sname, "GlobalResponseNorm") == 0) {
                PyObject* mod_name = PyObject_GetAttrString((PyObject*)type, "__module__");
                bool is_timm_grn = mod_name && PyUnicode_Check(mod_name)
                    && std::strstr(PyUnicode_AsUTF8(mod_name), "timm.layers.grn") != nullptr;
                Py_XDECREF(mod_name);
                PyErr_Clear();
                if (is_timm_grn) kind = 2;
            }
        }
        info.grn_module_kind = kind;
        if (kind == 1) return nullptr;
    }
    if (!dict || dict_has_hooks_or_fsdp(dict) || PyDict_GetItem(dict, name_forward()))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* eps_obj = PyDict_GetItemString(dict, "eps");
    PyObject* sdim = PyDict_GetItemString(dict, "spatial_dim");
    PyObject* cdim = PyDict_GetItemString(dict, "channel_dim");
    if (!weight || !bias || !is_var(weight) || !is_var(bias) || !eps_obj
            || !(PyFloat_Check(eps_obj) || PyLong_Check(eps_obj)))
        return nullptr;
    if (!sdim || !PyTuple_Check(sdim) || PyTuple_GET_SIZE(sdim) != 2
            || !PyLong_Check(PyTuple_GET_ITEM(sdim, 0)) || !PyLong_Check(PyTuple_GET_ITEM(sdim, 1))
            || PyLong_AsLong(PyTuple_GET_ITEM(sdim, 0)) != 1
            || PyLong_AsLong(PyTuple_GET_ITEM(sdim, 1)) != 2)
        return nullptr;
    if (!cdim || !PyLong_Check(cdim)) return nullptr;
    long cdim_val = PyLong_AsLong(cdim);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    if (cdim_val != -1 && cdim_val != 3) return nullptr;

    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->shape.size() != 4 || !xv->is_contiguous()) return nullptr;
    NanoString dt = xv->dtype();
    if (dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float32) return nullptr;

    static PyObject* grn_nhwc_fn = nullptr;
    static bool grn_import_tried = false;
    if (!grn_import_tried) {
        grn_import_tried = true;
        GraphLockSuspend python_call;
        PyObjHolder mod(PyImport_ImportModule("jittor.backends.cuda.kernels.math.vector_norm_cuda"));
        if (mod.obj) {
            grn_nhwc_fn = PyObject_GetAttrString(mod.obj, "grn_nhwc_cuda");
        }
        if (!grn_nhwc_fn) PyErr_Clear();
    }
    if (!grn_nhwc_fn) return nullptr;

    PyTensorFrontendScope scope(x, nullptr, 0, false);
    PyObject* out = nullptr;
    {
        GraphLockSuspend python_call;
        PyObject* call_vals[4] = {x, weight, bias, eps_obj};
        out = PyObject_Vectorcall(grn_nhwc_fn, call_vals, 4, nullptr);
    }
    if (!out || out != Py_None) return out;
    Py_DECREF(out);
    return nullptr;
}

PyObject* acl_linear_module_fast(PyObject* dict, PyObject* x) {
    if (!dict || accelerator_backend_id() != BackendId::Acl) return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    return acl_fast_linear_impl(x, weight, bias);
}

PyObject* acl_conv2d_module_fast(PyObject* dict, PyObject* x) {
    if (!dict || accelerator_backend_id() != BackendId::Acl) return nullptr;
    static PyObject* k_groups = nullptr;
    static PyObject* k_mode = nullptr;
    static PyObject* k_stride = nullptr;
    static PyObject* k_padding = nullptr;
    static PyObject* k_dilation = nullptr;
    PyObject* mode = PyDict_GetItem(dict, interned(k_mode, "padding_mode"));
    if (mode && !(PyUnicode_Check(mode) && PyUnicode_CompareWithASCIIString(mode, "zeros") == 0))
        return nullptr;
    PyObject* groups = PyDict_GetItem(dict, interned(k_groups, "groups"));
    if (!groups || !PyLong_CheckExact(groups) || PyBool_Check(groups)) return nullptr;
    long g = PyLong_AsLong(groups);
    if (PyErr_Occurred() || g <= 0 || g > INT_MAX) { PyErr_Clear(); return nullptr; }
    int sh, sw, ph, pw, dh, dw;
    if (!acl_parse_pair_or_int(PyDict_GetItem(dict, interned(k_stride, "stride")), sh, sw)
            || !acl_parse_pair_or_int(PyDict_GetItem(dict, interned(k_padding, "padding")), ph, pw)
            || !acl_parse_pair_or_int(PyDict_GetItem(dict, interned(k_dilation, "dilation")), dh, dw))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    return acl_fast_conv2d_impl(x, weight, bias, sh, sw, ph, pw, dh, dw, static_cast<int>(g));
}

PyObject* acl_layer_norm_module_fast(PyObject* dict, PyObject* x) {
    if (!dict || accelerator_backend_id() != BackendId::Acl) return nullptr;
    static PyObject* k_shape = nullptr;
    static PyObject* k_eps = nullptr;
    static PyObject* k_affine = nullptr;
    PyObject* shape = PyDict_GetItem(dict, interned(k_shape, "normalized_shape"));
    PyObject* eps = PyDict_GetItem(dict, interned(k_eps, "eps"));
    PyObject* affine = PyDict_GetItem(dict, interned(k_affine, "elementwise_affine"));
    if (affine != Py_True || !shape || !PyTuple_Check(shape) || PyTuple_GET_SIZE(shape) != 1
            || !eps || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    PyObject* size = PyTuple_GET_ITEM(shape, 0);
    if (!PyLong_CheckExact(size) || PyBool_Check(size)) return nullptr;
    int64 hidden = PyLong_AsLongLong(size);
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    return acl_fast_layer_norm_impl(x, hidden, weight, bias, epsilon);
}

PyObject* acl_activation_module_fast(const TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!dict || accelerator_backend_id() != BackendId::Acl || !nn_namespace) return nullptr;
    if (info.fast_act != FastActKind::ReLU && info.fast_act != FastActKind::GELU)
        return nullptr;
    static PyObject* k_args = nullptr;
    static PyObject* k_kw = nullptr;
    static PyObject* k_inplace = nullptr;
    static PyObject* k_approx = nullptr;
    PyObject* extra = PyDict_GetItem(dict, interned(k_args, "args"));
    PyObject* kw = PyDict_GetItem(dict, interned(k_kw, "kw"));
    if (!extra || !PyTuple_Check(extra) || PyTuple_GET_SIZE(extra) || !kw || !PyDict_Check(kw))
        return nullptr;
    // Verify nn.relu / nn.gelu has not been monkeypatched on jittor.nn.
    static PyObject* k_act_mod = nullptr;
    PyObject* act_dict = sys_module_dict(k_act_mod, "jittor.nn.functional.activation");
    if (!act_dict || !info.act_name) return nullptr;
    PyObject* orig_fn = PyDict_GetItem(act_dict, info.act_name);
    PyObject* cur_fn = PyObject_GetAttr(nn_namespace, info.act_name);
    Py_XDECREF(cur_fn);
    if (!orig_fn || cur_fn != orig_fn) { PyErr_Clear(); return nullptr; }
    static PyObject* k_td = nullptr;
    static PyObject* k_orig_td = nullptr;
    if (!k_td) k_td = PyUnicode_InternFromString("try_dispatch");
    if (!k_orig_td) k_orig_td = PyUnicode_InternFromString("_ORIG_TRY_DISPATCH");
    PyObject* cur_td = PyDict_GetItem(act_dict, k_td);
    PyObject* orig_td = PyDict_GetItem(act_dict, k_orig_td);
    if (!cur_td || !orig_td || cur_td != orig_td) return nullptr;
    if (info.fast_act == FastActKind::ReLU) {
        Py_ssize_t nkw = PyDict_GET_SIZE(kw);
        if (nkw == 1) {
            PyObject* inp = PyDict_GetItem(kw, interned(k_inplace, "inplace"));
            if (inp != Py_False) return nullptr;
        } else if (nkw != 0) {
            return nullptr;
        }
        return acl_fast_relu_impl(x);
    }
    bool is_tanh = false;
    Py_ssize_t nkw = PyDict_GET_SIZE(kw);
    if (nkw == 1) {
        PyObject* approx = PyDict_GetItem(kw, interned(k_approx, "approximate"));
        if (!approx || !PyUnicode_Check(approx)) return nullptr;
        if (PyUnicode_CompareWithASCIIString(approx, "tanh") == 0) is_tanh = true;
        else if (PyUnicode_CompareWithASCIIString(approx, "none") != 0) return nullptr;
    } else if (nkw != 0) {
        return nullptr;
    }
    return acl_fast_gelu_impl(x, is_tanh);
}

// `_dispatch_module_call`, for a call `shortcut` cleared: an instance-level
// forward, a standard RMS norm, the class's forward, or `execute`.
PyObject* dispatch_native(PyObject* module, TypeInfo& info, PyObject* args, PyObject* kwargs) {
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (dict) {
        PyObject* own = PyDict_GetItem(dict, name_forward());
        if (own && PyCallable_Check(own)) {
            GraphLockSuspend python_call;
            return PyObject_Call(own, args, kwargs);
        }
    }
    const bool rocm_rms_contract = rocm_rms_contract_match(module, dict, args, kwargs, info.rms_named);
    if (info.rms_named || rocm_rms_contract) {
        bool providers_declined = false;
        if (info.rms_named && !rocm_rms_contract && !kwargs && PyTuple_GET_SIZE(args) == 1) {
            PyObject* fast = rms_norm_inference(module, info, dict, PyTuple_GET_ITEM(args, 0));
            if (fast == Py_None) {
                Py_DECREF(fast);
                providers_declined = true;
            } else if (fast || PyErr_Occurred()) return fast;
        }
        if (!providers_declined) {
            PyObject* standard = standard_rms_norm;
            if (rms_selector_state) {
                PyObject* current = PyDict_GetItemString(
                    PyTuple_GET_ITEM(rms_selector_state, 0), "_standard_rms_norm");
                if (current) standard = current;
            }
            PyObject* fused = PyObject_CallFunctionObjArgs(standard, module, args,
                                                           kwargs ? kwargs : empty_kwargs, nullptr);
            if (!fused || fused != Py_None) return fused;
            Py_DECREF(fused);
        }
    }
    if (!kwargs && PyTuple_GET_SIZE(args) == 1) {
        PyObject* fast = rocm_torch_conv2d_inference(module, dict, PyTuple_GET_ITEM(args, 0));
        if (fast || PyErr_Occurred()) return fast;
    }
    if (info.prefer_forward) {
        if (!kwargs && PyTuple_GET_SIZE(args) == 1) {
            PyObject* x0 = PyTuple_GET_ITEM(args, 0);
            PyObject* gelu_out = fused_gelu_module_inference(module, info, dict, x0);
            if (gelu_out || PyErr_Occurred()) return gelu_out;
            PyObject* grn_out = grn_module_inference(module, info, dict, x0);
            if (grn_out || PyErr_Occurred()) return grn_out;
            PyObject* mlp_out = gated_mlp_inference(module, info, dict, x0);
            if (mlp_out || PyErr_Occurred()) return mlp_out;
        }
        PyObject* forward = info.cached_forward;
        if (forward) {
            Py_INCREF(forward);
            PyObjHolder hold(forward);
            return call_with(forward, module, args, kwargs);
        }
    }
    if (!kwargs && PyTuple_GET_SIZE(args) == 1
            && info.fast_execute != FastExecuteKind::None
            && !(dict && PyDict_GetItem(dict, name_execute()))) {
        PyObject* x = PyTuple_GET_ITEM(args, 0);
        PyObject* fast = nullptr;
        switch (info.fast_execute) {
            case FastExecuteKind::Linear:
                if (is_var(x)) {
                    maybe_fuse_post_norm_residual(x);
                    if (PyErr_Occurred()) return nullptr;
                }
                if (!parallel_linear_scope) {
                    fast = acl_linear_module_fast(dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = rocm_linear_module_inference(module, dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = linear_without_bias(module, dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = linear_with_bias_inference(dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = linear_with_bias_training(module, dict, x);
                }
                break;
            case FastExecuteKind::Conv:
                fast = acl_conv2d_module_fast(dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = rocm_conv_module_inference(module, dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = conv2d_inference(module, dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = conv2d_training(module, dict, x);
                break;
            case FastExecuteKind::Conv1d:
                fast = conv1d_dispatch(module, dict, x);
                break;
            case FastExecuteKind::BatchNorm:
                fast = batch_norm_eval_channels_last(dict, x);
                break;
            case FastExecuteKind::LayerNorm:
                fast = acl_layer_norm_module_fast(dict, x);
                if (fast || PyErr_Occurred()) return fast;
                fast = rocm_norm_module_inference(module, dict, x, false);
                if (fast || PyErr_Occurred()) return fast;
                fast = layer_norm_inference(dict, x);
                break;
            case FastExecuteKind::Dropout:
                fast = dropout_passthrough(dict, x);
                break;
            case FastExecuteKind::FunctionModule:
                fast = acl_activation_module_fast(info, dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = activation_module(info, dict, x);
                break;
            case FastExecuteKind::GroupNorm:
                fast = rocm_norm_module_inference(module, dict, x, true);
                if (fast || PyErr_Occurred()) return fast;
                fast = group_norm_inference(dict, x);
                break;
            case FastExecuteKind::None:
                break;
        }
        if (fast || PyErr_Occurred()) return fast;
    }
    PyObjHolder execute(PyObject_GetAttr(module, name_execute()));
    GraphLockSuspend python_call;
    return PyObject_Call(execute.obj, args, kwargs);
}

} // namespace

bool set_parallel_linear_scope(bool enabled) {
    const bool previous = parallel_linear_scope;
    parallel_linear_scope = enabled;
    return previous;
}

bool is_parallel_linear_scope_active() {
    return parallel_linear_scope;
}

namespace compat_fast_detail {
PyObject* build_lt_linear_inference_shared(PyObject* x, PyObject* weight, PyObject* bias,
                                           PyObject* header, PyObject* source_fn) {
    if (!lt_linear_source_fn && source_fn && source_fn != Py_None) {
        assign_ref(lt_linear_source_fn, source_fn);
    }
    if (lt_linear_header_text.empty() && header && PyUnicode_Check(header)) {
        Py_ssize_t sz = 0;
        const char* ptr = PyUnicode_AsUTF8AndSize(header, &sz);
        if (ptr) lt_linear_header_text.assign(ptr, sz);
    }
    if (!lt_linear_source_fn || lt_linear_header_text.empty()) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    int64 cin = w->shape[1], cout = w->shape[0];
    int64 rows = cin ? a->num / cin : 0;
    if (rows * cout * cin < (int64(1) << 18)) return nullptr;
    bool half = (a->dtype() == ns_float16);
    bool capture = half && keep_graph == 2;
    return build_lt_linear_inference(x, weight, bias, rows, cin, cout, half, capture, "");
}
} // namespace compat_fast_detail

void module_call_bind(PyObject* module_cls_, PyObject* dispatch_call_,
                      PyObject* dispatch_module_call_, PyObject* published_,
                      PyObject* pipeline_, PyObject* device_context_, PyObject* slow_,
                      PyObject* dispatch_parts) {
    assign_ref(module_cls, module_cls_);
    assign_ref(dispatch_call, dispatch_call_);
    assign_ref(dispatch_module_call, dispatch_module_call_);
    assign_ref(published, published_);
    assign_ref(pipeline, pipeline_);
    assign_ref(device_context, device_context_);
    assign_ref(slow, slow_);
    auto part = [&](PyObject*& slot, const char* key) {
        PyObject* value = dispatch_parts && PyDict_Check(dispatch_parts)
            ? PyDict_GetItemString(dispatch_parts, key) : nullptr;
        assign_ref(slot, value == Py_None ? nullptr : value);
    };
    part(prefer_forward_fn, "prefer_forward");
    part(standard_rms_norm, "standard_rms_norm");
    part(rms_getattr_state, "rms_getattr_state");
    if (rms_getattr_state && (!PyTuple_CheckExact(rms_getattr_state)
            || PyTuple_GET_SIZE(rms_getattr_state) != 6
            || !PyDict_Check(PyTuple_GET_ITEM(rms_getattr_state, 0))
            || !PyFunction_Check(PyTuple_GET_ITEM(rms_getattr_state, 1))
            || !PyFunction_Check(PyTuple_GET_ITEM(rms_getattr_state, 3))))
        throw std::invalid_argument("invalid module attribute lookup state");
    part(rms_selector_state, "rms_selector_state");
    if (rms_selector_state && (!PyTuple_CheckExact(rms_selector_state)
            || PyTuple_GET_SIZE(rms_selector_state) != 9
            || !PyDict_Check(PyTuple_GET_ITEM(rms_selector_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(rms_selector_state, 5))))
        throw std::invalid_argument("invalid RMSNorm selector state");
    part(linear_execute, "linear_execute");
#if PY_VERSION_HEX < 0x030C0000
    // The state owns every borrowed dictionary/type pointer in the epochs.
    // Forget them before replacing even a byte-identical set of bindings.
    linear_owner_epochs.clear();
#endif
    part(linear_training_state, "linear_training_state");
    if (linear_training_state) {
        if (!PyTuple_CheckExact(linear_training_state)
                || PyTuple_GET_SIZE(linear_training_state) != 5)
            throw std::invalid_argument("invalid Linear training dispatch state");
        for (int group : {0, 1, 2})
            if (!PyTuple_CheckExact(PyTuple_GET_ITEM(linear_training_state, group)))
                throw std::invalid_argument("invalid Linear training dispatch entries");
        for (int group : {0, 1}) {
            PyObject* entries = PyTuple_GET_ITEM(linear_training_state, group);
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries); ++i) {
                PyObject* item = PyTuple_GET_ITEM(entries, i);
                if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3
                        || (group == 0 && !PyDict_CheckExact(PyTuple_GET_ITEM(item, 0)))
                        || (group == 1 && (!PyType_Check(PyTuple_GET_ITEM(item, 0))
                            || !PyUnicode_Check(PyTuple_GET_ITEM(item, 1)))))
                    throw std::invalid_argument("invalid Linear training owner binding");
            }
        }
    }
    part(matmul_kernel, "matmul_kernel");
    part(rms_inference_impl, "rms_norm_inference");
    part(rms_source_fn, "rms_norm_source");
    part(add_rms_source_fn, "add_rms_norm_source");
    add_rms_sources.clear();
    Py_XDECREF(sandwich_rms_source_fn);
    Py_XDECREF(rms_add_source_fn);
    sandwich_rms_source_fn = nullptr;
    rms_add_source_fn = nullptr;
    sandwich_rms_lookup_tried = false;
    sandwich_rms_sources.clear();
    rms_add_sources.clear();
    Py_XDECREF(gated_mlp_verify_fn);
    Py_XDECREF(gated_mlp_cuda_fn);
    Py_XDECREF(gated_mlp_record_fn);
    gated_mlp_verify_fn = nullptr;
    gated_mlp_cuda_fn = nullptr;
    gated_mlp_record_fn = nullptr;
    gated_mlp_lookup_tried = false;
    part(dropout_execute, "dropout_execute");
    part(function_module_execute, "function_module_execute");
    part(nn_namespace, "nn_namespace");
    part(relu_function, "relu_function");
    part(silu_function, "silu_function");
    part(group_norm_execute, "group_norm_execute");
    part(group_norm_function, "group_norm_function");
    part(group_norm_kernel, "group_norm_kernel");
    part(group_norm_source_fn, "group_norm_nhwc_source");
    part(group_norm_activations, "group_norm_activations");
    part(group_norm_build_fn, "group_norm_nhwc_build");
    part(partial_type, "partial");
    if (!group_norm_name) group_norm_name = PyUnicode_InternFromString("nn.group_norm");
    group_norm_sources.clear();
    part(residual_offers, "residual_offers");
    part(arg_policy_warned, "arg_policy_warned");
    rocm_module_call_bind(dispatch_parts);
    part(conv_execute, "conv_execute");
    part(conv_cudnn_kernel, "conv_cudnn_kernel");
    part(cudnn_backend, "cudnn_backend");
    part(conv_filter_key, "conv_filter_key");
    part(batch_norm_execute, "batch_norm_execute");
    part(layer_norm_execute, "layer_norm_execute");
    part(layer_norm_impl, "layer_norm_inference");
    part(layer_norm_source_fn, "layer_norm_source");
    part(layer_norm_weight_only_source_fn, "layer_norm_weight_only_source");
    part(residual_layer_norm_source_fn, "residual_layer_norm_source");
    if (!layer_norm_name) layer_norm_name = PyUnicode_InternFromString("nn.layer_norm.inference");
    layer_norm_sources.clear();
    residual_layer_norm_sources.clear();
    part(bn_coefficients_key, "bn_coefficients_key");
    if (!conv2d_name) conv2d_name = PyUnicode_InternFromString("conv2d");
    if (!depthwise_kwargs) {
        depthwise_kwargs = PyDict_New();
        PyDict_SetItemString(depthwise_kwargs, "_depthwise_fast_path", Py_True);
    }
    part(lt_linear_header, "lt_linear_header");
    part(lt_linear_source_fn, "lt_linear_source");
    part(lt_linear_act_build_fn, "lt_linear_act_build");
    lt_linear_header_text.clear();
    if (lt_linear_header && PyUnicode_Check(lt_linear_header)) {
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(lt_linear_header, &size);
        if (text) lt_linear_header_text.assign(text, size);
        else PyErr_Clear();
    }
    lt_linear_sources.clear();
    PyObject* acl = dispatch_parts && PyDict_Check(dispatch_parts)
        ? PyDict_GetItemString(dispatch_parts, "acl_possible") : nullptr;
    acl_possible = !acl || PyObject_IsTrue(acl) != 0;
    if (!rms_training_name) rms_training_name = PyUnicode_InternFromString("nn.rms_norm.training");
    if (!rms_inference_name) rms_inference_name = PyUnicode_InternFromString("nn.rms_norm.inference");
    rms_sources.clear();
    if (!empty_kwargs) empty_kwargs = PyDict_New();
    if (!matmul_name) matmul_name = PyUnicode_InternFromString("matmul");
    if (!ordered_dict_type) {
        PyObjHolder coll(PyImport_ImportModule("collections"));
        if (coll.obj) {
            ordered_dict_type = PyObject_GetAttrString(coll.obj, "OrderedDict");
            if (!ordered_dict_type) PyErr_Clear();
        } else {
            PyErr_Clear();
        }
    }
#if PY_VERSION_HEX < 0x030C0000
    rms_sel_cached_ok = false;
    rms_sel_owner_dict = nullptr;
    rms_sel_dispatch_dict = nullptr;
#endif
    silu_empty_epoch = 0;
    gelu_check_epoch = 0;
    Py_XDECREF(gelu_function_cached);
    gelu_function_cached = nullptr;
    Py_XDECREF(call_depth_state_cached);
    call_depth_state_cached = nullptr;
    module_cls_depth_version = 0;
    if (module_cls && PyType_Check(module_cls)) {
        PyObject* desc = _PyType_Lookup(
            (PyTypeObject*)module_cls, interned(call_depth_key, "_call_depth"));
        if (desc && strcmp(Py_TYPE(desc)->tp_name, "_ModuleCallState") == 0) {
            Py_INCREF(desc);
            call_depth_state_cached = desc;
            if (PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG))
                module_cls_depth_version = ((PyTypeObject*)module_cls)->tp_version_tag;
        }
    }
    cublas_select_cache.epoch = 0;
    last_type_key = nullptr;
    last_type_info = nullptr;
    for (auto& entry : type_info) release(entry.second);
    type_info.clear();
}

PyObject* group_norm_nhwc_build(PyObject* source, PyObject* weight, PyObject* bias,
                                int64 groups, double eps, const string& act) {
    if (!is_var(source) || !is_var(weight) || !is_var(bias) || !group_norm_activations)
        throw std::runtime_error("_group_norm_nhwc_build needs three tensors and a bound module call");
    PyObjHolder name(PyUnicode_FromStringAndSize(act.data(), act.size()));
    int known = PySequence_Contains(group_norm_activations, name.obj);
    if (known < 0) return nullptr;
    if (!known) { Py_INCREF(Py_None); return Py_None; }
    PyObject* out = build_group_norm_nhwc(source, GET_RAW_PTR(VarHolder, source)->var,
                                          GET_RAW_PTR(VarHolder, weight)->var,
                                          GET_RAW_PTR(VarHolder, bias)->var, groups, eps, act);
    if (!out && !PyErr_Occurred())
        throw std::runtime_error("_group_norm_nhwc_build could not build the group norm");
    return out;
}

PyObject* lt_linear_act_build(PyObject* x, PyObject* weight, PyObject* bias,
                              int64 rows, int64 cin, int64 cout,
                              bool half, bool capture, const string& act) {
    if (act != "relu" && act != "gelu_tanh") {
        Py_INCREF(Py_None);
        return Py_None;
    }
    if (!is_var(x) || !is_var(weight) || !is_var(bias))
        throw std::runtime_error("_lt_linear_act_build needs three tensors");
    if (!lt_linear_source_fn || lt_linear_header_text.empty()) {
        Py_INCREF(Py_None);
        return Py_None;
    }
    return build_lt_linear_inference(x, weight, bias, rows, cin, cout, half, capture, act);
}

PyObject* module_call_native(PyObject* module, PyObject* args, PyObject* kwargs) {
    if (!slow) throw std::runtime_error("the native module call is not bound");
    if (kwargs == Py_None || (kwargs && !PyDict_GET_SIZE(kwargs))) kwargs = nullptr;
    TypeInfo& info = info_of(Py_TYPE(module));
    // Placement follows the first tensor argument. Without one that has an
    // explicit placement, an active `with torch.device(...)` is resolved in
    // Python; otherwise the module's own placed parameters decide -- see
    // `first_placed_module_var`.
    PyObject* like = first_var(args, kwargs);
    Var* like_var = like ? GET_RAW_PTR(VarHolder, like)->var : nullptr;
    if (!like_var || !like_var->placement.explicit_backend) {
        PyObjHolder active(PyObject_CallObject(device_context, nullptr));
        if (active.obj != Py_None) return call_with(slow, module, args, kwargs);
        // No input placement to follow: the module's own explicitly placed
        // parameters decide, so the forward runs where its operands live.
        // Leaving it to the runtime put a default-CPU module's intermediates
        // on the accelerator, and the first two-operand op refused the mix
        // (the portable convolution under autocast).
        if (Var* placed = first_placed_module_var(module)) like_var = placed;
    }
    PyObject* type_token = enter_module_tensor_type(info.tensor_type);
    PyObject* placement_token = nullptr;
    auto previous_precision = current_float32_precision_policy();
    bool precision_changed = false;
    int previous_policy = -1;
    PyObject* result = nullptr;
    try {
        int matmul, cudnn;
        if (!frontend_precision_tiers(info.tensor_type, matmul, cudnn)) {
            PyObjHolder tiers(PyObject_CallMethod(info.tensor_type, "_frontend_precision_policy", nullptr));
            matmul = int(PyLong_AsLong(PyTuple_GET_ITEM(tiers.obj, 0)));
            cudnn = int(PyLong_AsLong(PyTuple_GET_ITEM(tiers.obj, 1)));
        }
        if (previous_precision.matmul != matmul || previous_precision.cudnn != cudnn) {
            set_float32_precision_policy({matmul, cudnn});
            precision_changed = true;
        }
        if (like_var && like_var->placement.explicit_backend)
            placement_token = enter_module_tensor_placement(
                int(like_var->placement.device.backend), std::max(like_var->device_id, 0));
        int cur_policy = get_autograd_policy();
        if (cur_policy != 3) {
            previous_policy = cur_policy;
            set_autograd_policy(true, true);
        }
        if (!shortcut(module, info)) {
            result = call_with(info.native_call, module, args, kwargs);
            if (result && parallel_linear_scope && !kwargs && PyTuple_GET_SIZE(args) == 1)
                maybe_record_gated_mlp_discovery(module, PyTuple_GET_ITEM(args, 0));
        } else if (prefer_forward_fn && standard_rms_norm)
            result = dispatch_native(module, info, args, kwargs);
        else
            result = call_with(dispatch_module_call, module, args, kwargs);
    } catch (...) {
        if (previous_policy >= 0) set_autograd_policy(previous_policy & 1, previous_policy & 2);
        if (precision_changed) set_float32_precision_policy(previous_precision);
        if (placement_token) { leave_module_tensor_placement(placement_token); Py_DECREF(placement_token); }
        leave_module_tensor_type(type_token);
        Py_DECREF(type_token);
        throw;
    }
    PyObject *error_type, *error_value, *error_tb;
    PyErr_Fetch(&error_type, &error_value, &error_tb);
    if (previous_policy >= 0) set_autograd_policy(previous_policy & 1, previous_policy & 2);
    // A module boundary: where a batch is cut for the worker thread.
    if (result && !error_type) runtime_executor().flush_at_module_boundary();
    if (precision_changed) set_float32_precision_policy(previous_precision);
    if (placement_token) { leave_module_tensor_placement(placement_token); Py_DECREF(placement_token); }
    leave_module_tensor_type(type_token);
    Py_DECREF(type_token);
    PyErr_Restore(error_type, error_value, error_tb);
    return result;
}

namespace {

bool fast_module_call_bypass = false;
PyObject* fast_module_call_fallback = nullptr;
PyObject* py_int_zero = nullptr;
PyObject* py_int_one = nullptr;

inline bool auto_graph_replay_is_off() {
    return !auto_graph_replay
        || !runtime_flag_no_grad()
        || (!runtime_flag_use_cuda() && accelerator_backend_id() != BackendId::Acl);
}

// Fast check of module shortcut prerequisites; sets `is_depth_zero` when the
// call is outermost so the caller can manage depth=1 without Python frames.
inline bool shortcut_vec(PyObject* module, const TypeInfo& info,
                         bool& is_depth_zero, PyObject*& depth_holder_out) {
    is_depth_zero = false;
    depth_holder_out = nullptr;
    if (!info.frontend_dispatch) return false;
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (!dict) return false;
    const char* hooks[] = {"_forward_pre_hooks", "_forward_hooks",
                           "_input_backward_hooks", "_output_backward_hooks",
                           "_full_backward_hooks"};
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); ++i) {
        PyObject* table = PyDict_GetItem(dict, interned(hook_keys[i], hooks[i]));
        if (!table) continue;
        if (PyDict_CheckExact(table)
                || (ordered_dict_type && (PyObject*)Py_TYPE(table) == ordered_dict_type)) {
            if (PyDict_GET_SIZE(table) != 0) return false;
        } else {
            Py_INCREF(dict);
            PyObjHolder dict_holder(dict);
            if (PyObject_IsTrue(table)) return false;
        }
    }
    if (PyDict_GetItem(dict, interned(fsdp_state_key, "_fsdp_state"))) return false;
    PyObject* depth_borrowed = nullptr;
    if (call_depth_state_cached && module_cls_depth_version && PyType_Check(module_cls)
            && PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG)
            && ((PyTypeObject*)module_cls)->tp_version_tag == module_cls_depth_version) {
        depth_borrowed = call_depth_state_cached;
    } else if (PyType_Check(module_cls)) {
        depth_borrowed = _PyType_Lookup(
            (PyTypeObject*)module_cls, interned(call_depth_key, "_call_depth"));
        if (depth_borrowed && depth_borrowed == call_depth_state_cached
                && PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG)) {
            module_cls_depth_version = ((PyTypeObject*)module_cls)->tp_version_tag;
        }
    }
    if (depth_borrowed && depth_borrowed == call_depth_state_cached) {
        PyObject* raw_d = PyObject_GetAttr(
            depth_borrowed, interned(call_depth_slot_key, "depth"));
        if (!raw_d) { PyErr_Clear(); return false; }
        int nz = PyObject_IsTrue(raw_d);
        Py_DECREF(raw_d);
        if (nz < 0) { PyErr_Clear(); return false; }
        if (nz == 0) {
            if (!auto_graph_replay_is_off()) return false;
            is_depth_zero = true;
            depth_holder_out = depth_borrowed;
        }
    } else {
        PyObject* raw_depth = PyObject_GetAttr(
            module_cls, interned(call_depth_key, "_call_depth"));
        if (!raw_depth) { PyErr_Clear(); return false; }
        int nz = PyObject_IsTrue(raw_depth);
        Py_DECREF(raw_depth);
        if (nz <= 0) { PyErr_Clear(); return false; }
    }
    PyObjHolder id(PyLong_FromVoidPtr(module));
    int done = PySet_Contains(published, id.obj);
    if (done <= 0) { PyErr_Clear(); return false; }
    PyObject* threshold = PyDict_GetItem(pipeline, interned(threshold_key, "threshold"));
    if (!threshold || !PyLong_Check(threshold) || PyLong_AsLong(threshold) > 0) return false;
    return true;
}

inline PyObject* call_with_vec(PyObject* fn, PyObject* module,
                               PyObject* const* args, Py_ssize_t n) {
    PyObject* local[9];
    vector<PyObject*> large;
    PyObject** values = local;
    if (n + 1 > 9) {
        large.resize(n + 1);
        values = large.data();
    }
    values[0] = module;
    for (Py_ssize_t i = 0; i < n; ++i) values[i + 1] = args[i];
    GraphLockSuspend python_call;
    return PyObject_Vectorcall(fn, values, static_cast<size_t>(n + 1), nullptr);
}

inline PyObject* first_var_vec(PyObject* const* args, Py_ssize_t n) {
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (is_var(args[i])) return args[i];
    }
    return nullptr;
}

PyObject* dispatch_native_vec(PyObject* module, TypeInfo& info,
                              PyObject* const* args, Py_ssize_t n) {
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (dict) {
        PyObject* own = PyDict_GetItem(dict, name_forward());
        if (own && PyCallable_Check(own)) {
            GraphLockSuspend python_call;
            return PyObject_Vectorcall(own, args, static_cast<size_t>(n), nullptr);
        }
    }
    const bool rocm_rms_contract = rocm_rms_contract_match_vec(module, dict, n, info.rms_named);
    if (info.rms_named || rocm_rms_contract) {
        bool providers_declined = false;
        if (info.rms_named && !rocm_rms_contract && n == 1) {
            PyObject* fast = rms_norm_inference(module, info, dict, args[0]);
            if (fast == Py_None) {
                Py_DECREF(fast);
                providers_declined = true;
            } else if (fast || PyErr_Occurred()) return fast;
        }
        if (!providers_declined) {
            PyObjHolder args_tup(PyTuple_New(n));
            if (!args_tup.obj) return nullptr;
            for (Py_ssize_t i = 0; i < n; ++i) {
                Py_INCREF(args[i]);
                PyTuple_SET_ITEM(args_tup.obj, i, args[i]);
            }
            PyObject* standard = standard_rms_norm;
            if (rms_selector_state) {
                PyObject* current = PyDict_GetItemString(
                    PyTuple_GET_ITEM(rms_selector_state, 0), "_standard_rms_norm");
                if (current) standard = current;
            }
            PyObject* fused = PyObject_CallFunctionObjArgs(standard, module, args_tup.obj,
                                                           empty_kwargs, nullptr);
            if (!fused || fused != Py_None) return fused;
            Py_DECREF(fused);
        }
    }
    if (n == 1) {
        PyObject* fast = rocm_torch_conv2d_inference(module, dict, args[0]);
        if (fast || PyErr_Occurred()) return fast;
    }
    if (info.prefer_forward) {
        if (n == 1) {
            PyObject* x0 = args[0];
            PyObject* gelu_out = fused_gelu_module_inference(module, info, dict, x0);
            if (gelu_out || PyErr_Occurred()) return gelu_out;
            PyObject* grn_out = grn_module_inference(module, info, dict, x0);
            if (grn_out || PyErr_Occurred()) return grn_out;
            PyObject* mlp_out = gated_mlp_inference(module, info, dict, x0);
            if (mlp_out || PyErr_Occurred()) return mlp_out;
        }
        PyObject* forward = info.cached_forward;
        if (forward) {
            Py_INCREF(forward);
            PyObjHolder hold(forward);
            return call_with_vec(forward, module, args, n);
        }
    }
    if (n == 1 && info.fast_execute != FastExecuteKind::None
            && !(dict && PyDict_GetItem(dict, name_execute()))) {
        PyObject* x = args[0];
        PyObject* fast = nullptr;
        switch (info.fast_execute) {
            case FastExecuteKind::Linear:
                if (is_var(x)) {
                    maybe_fuse_post_norm_residual(x);
                    if (PyErr_Occurred()) return nullptr;
                }
                if (!parallel_linear_scope) {
                    fast = acl_linear_module_fast(dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = rocm_linear_module_inference(module, dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = linear_without_bias(module, dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = linear_with_bias_inference(dict, x);
                    if (fast || PyErr_Occurred()) return fast;
                    fast = linear_with_bias_training(module, dict, x);
                }
                break;
            case FastExecuteKind::Conv:
                fast = acl_conv2d_module_fast(dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = rocm_conv_module_inference(module, dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = conv2d_inference(module, dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = conv2d_training(module, dict, x);
                break;
            case FastExecuteKind::Conv1d:
                fast = conv1d_dispatch(module, dict, x);
                break;
            case FastExecuteKind::BatchNorm:
                fast = batch_norm_eval_channels_last(dict, x);
                break;
            case FastExecuteKind::LayerNorm:
                fast = acl_layer_norm_module_fast(dict, x);
                if (fast || PyErr_Occurred()) return fast;
                fast = rocm_norm_module_inference(module, dict, x, false);
                if (fast || PyErr_Occurred()) return fast;
                fast = layer_norm_inference(dict, x);
                break;
            case FastExecuteKind::Dropout:
                fast = dropout_passthrough(dict, x);
                break;
            case FastExecuteKind::FunctionModule:
                fast = acl_activation_module_fast(info, dict, x);
                if (!fast && !PyErr_Occurred())
                    fast = activation_module(info, dict, x);
                break;
            case FastExecuteKind::GroupNorm:
                fast = rocm_norm_module_inference(module, dict, x, true);
                if (fast || PyErr_Occurred()) return fast;
                fast = group_norm_inference(dict, x);
                break;
            case FastExecuteKind::None:
                break;
        }
        if (fast || PyErr_Occurred()) return fast;
    }
    PyObjHolder execute(PyObject_GetAttr(module, name_execute()));
    if (!execute.obj) return nullptr;
    GraphLockSuspend python_call;
    return PyObject_Vectorcall(execute.obj, args, static_cast<size_t>(n), nullptr);
}

struct FastModuleCallScopeGuard {
    PyObject* type_token = nullptr;
    PyObject* placement_token = nullptr;
    Float32PrecisionPolicy previous_precision{};
    bool precision_changed = false;
    int previous_policy = -1;
    bool depth_bumped = false;
    PyObject* depth_holder = nullptr;

    ~FastModuleCallScopeGuard() {
        PyObject *et = nullptr, *ev = nullptr, *etb = nullptr;
        PyErr_Fetch(&et, &ev, &etb);
        if (depth_bumped && depth_holder && py_int_zero) {
            if (PyObject_SetAttr(depth_holder, interned(call_depth_slot_key, "depth"), py_int_zero) < 0)
                PyErr_Clear();
        }
        if (previous_policy >= 0) set_autograd_policy(previous_policy & 1, previous_policy & 2);
        if (precision_changed) set_float32_precision_policy(previous_precision);
        if (placement_token) {
            leave_module_tensor_placement(placement_token);
            Py_DECREF(placement_token);
        }
        if (type_token) {
            leave_module_tensor_type(type_token);
            Py_DECREF(type_token);
        }
        PyErr_Restore(et, ev, etb);
    }
};

PyObject* fast_module_call_method(PyObject* module, PyObject* const* args,
                                  Py_ssize_t n, PyObject* kwnames) {
    try {
        if (PREDICT_BRANCH_NOT_TAKEN(fast_module_call_bypass || !slow)) {
            Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
            PyObject* stack_buf[10];
            vector<PyObject*> heap_buf;
            PyObject** argv = stack_buf;
            if (total + 1 > 10) {
                heap_buf.resize(total + 1);
                argv = heap_buf.data();
            }
            argv[0] = module;
            for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
            return PyObject_Vectorcall(fast_module_call_fallback, argv,
                                       static_cast<size_t>(n + 1), kwnames);
        }
        if (PREDICT_BRANCH_NOT_TAKEN(kwnames != nullptr && PyTuple_GET_SIZE(kwnames) > 0)) {
            // Pack args + kwargs and run standard module_call_native
            PyObject* raw_tup = PyTuple_New(n);
            if (!raw_tup) return nullptr;
            PyObjHolder args_tup(raw_tup);
            for (Py_ssize_t i = 0; i < n; ++i) {
                Py_INCREF(args[i]);
                PyTuple_SET_ITEM(args_tup.obj, i, args[i]);
            }
            Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
            PyObject* raw_kw = PyDict_New();
            if (!raw_kw) return nullptr;
            PyObjHolder kw_dict(raw_kw);
            for (Py_ssize_t i = 0; i < nkw; ++i) {
                if (PyDict_SetItem(kw_dict.obj, PyTuple_GET_ITEM(kwnames, i), args[n + i]) < 0)
                    return nullptr;
            }
            return module_call_native(module, args_tup.obj, kw_dict.obj);
        }

        // Zero-allocation positional fast path
        TypeInfo& info = info_of(Py_TYPE(module));
        PyObject* like = first_var_vec(args, n);
        Var* like_var = like ? GET_RAW_PTR(VarHolder, like)->var : nullptr;
        if (!like_var || !like_var->placement.explicit_backend) {
            PyObject* raw_active = PyObject_CallObject(device_context, nullptr);
            if (!raw_active) return nullptr;
            PyObjHolder active(raw_active);
            if (active.obj != Py_None) {
                return call_with_vec(slow, module, args, n);
            }
            if (Var* placed = first_placed_module_var(module)) like_var = placed;
        }

        FastModuleCallScopeGuard scope;
        scope.previous_precision = current_float32_precision_policy();
        scope.type_token = enter_module_tensor_type(info.tensor_type);
        if (!scope.type_token) return nullptr;

        int matmul, cudnn;
        if (!frontend_precision_tiers(info.tensor_type, matmul, cudnn)) {
            PyObject* raw_tiers = PyObject_CallMethod(info.tensor_type, "_frontend_precision_policy", nullptr);
            if (!raw_tiers) return nullptr;
            PyObjHolder tiers(raw_tiers);
            matmul = int(PyLong_AsLong(PyTuple_GET_ITEM(tiers.obj, 0)));
            cudnn = int(PyLong_AsLong(PyTuple_GET_ITEM(tiers.obj, 1)));
            if (PyErr_Occurred()) return nullptr;
        }
        if (scope.previous_precision.matmul != matmul || scope.previous_precision.cudnn != cudnn) {
            set_float32_precision_policy({matmul, cudnn});
            scope.precision_changed = true;
        }
        if (like_var && like_var->placement.explicit_backend) {
            scope.placement_token = enter_module_tensor_placement(
                int(like_var->placement.device.backend), std::max(like_var->device_id, 0));
            if (!scope.placement_token) return nullptr;
        }
        int cur_policy = get_autograd_policy();
        if (cur_policy != 3) {
            scope.previous_policy = cur_policy;
            set_autograd_policy(true, true);
        }
        PyObject* result = nullptr;
        bool is_d0 = false;
        if (!shortcut_vec(module, info, is_d0, scope.depth_holder)) {
            result = call_with_vec(info.native_call, module, args, n);
            if (result && parallel_linear_scope && n == 1)
                maybe_record_gated_mlp_discovery(module, args[0]);
        } else {
            if (is_d0 && scope.depth_holder) {
                if (!py_int_one) { py_int_one = PyLong_FromLong(1); py_int_zero = PyLong_FromLong(0); }
                if (PyObject_SetAttr(scope.depth_holder, interned(call_depth_slot_key, "depth"), py_int_one) == 0) {
                    scope.depth_bumped = true;
                } else {
                    PyErr_Clear();
                }
            }
            if (prefer_forward_fn && standard_rms_norm)
                result = dispatch_native_vec(module, info, args, n);
            else
                result = call_with_vec(dispatch_module_call, module, args, n);
        }
        if (result && !PyErr_Occurred()) {
            // Restore depth & autograd policy before flushing at module boundary,
            // matching module_call_native ordering while keeping precision/placement/type active.
            if (scope.depth_bumped && scope.depth_holder && py_int_zero) {
                if (PyObject_SetAttr(scope.depth_holder, interned(call_depth_slot_key, "depth"), py_int_zero) < 0)
                    PyErr_Clear();
                scope.depth_bumped = false;
            }
            if (scope.previous_policy >= 0) {
                set_autograd_policy(scope.previous_policy & 1, scope.previous_policy & 2);
                scope.previous_policy = -1;
            }
            try {
                runtime_executor().flush_at_module_boundary();
            } catch (...) {
                Py_CLEAR(result);
                throw;
            }
        }
        return result;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in module call");
        return nullptr;
    }
}

} // namespace

void configure_compat_conv_fast(PyObject* conv1d_exec, PyObject* conv2d_allowed,
                                PyObject* conv1d_width_impl) {
    assign_ref(conv1d_execute, conv1d_exec == Py_None ? nullptr : conv1d_exec);
    assign_ref(conv2d_allowed_kernels, conv2d_allowed == Py_None ? nullptr : conv2d_allowed);
    assign_ref(conv1d_width_kernel, conv1d_width_impl == Py_None ? nullptr : conv1d_width_impl);
    conv2d_subset_epoch = 0;
    conv1d_width_epoch = 0;
    for (auto& kv : type_info) kv.second.dispatch_version = 0;
    last_type_key = nullptr;
    last_type_info = nullptr;
}

PyObject* make_fast_module_call(PyObject* module_cls_, PyObject* fallback) {
    USER_CHECK(PyType_Check(module_cls_)) << "module_cls must be a type";
    assign_ref(fast_module_call_fallback, fallback);
    static PyMethodDef def = {
        "__call__",
        reinterpret_cast<PyCFunction>(fast_module_call_method),
        METH_FASTCALL | METH_KEYWORDS,
        "__call__($self, /, *args, **kwargs)\n--\n\nCall self as a function."
    };
    return PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(module_cls_), &def);
}

void set_module_call_bypass(bool bypass) {
    fast_module_call_bypass = bypass;
}

PyObject* acl_fast_linear(PyObject* x, PyObject* weight, PyObject* bias) {
    PyObject* out = acl_fast_linear_impl(x, weight, bias);
    if (out || PyErr_Occurred()) return out;
    Py_RETURN_NONE;
}

PyObject* acl_fast_conv2d(PyObject* x, PyObject* weight, PyObject* bias,
                          PyObject* stride, PyObject* padding,
                          PyObject* dilation, int64 groups) {
    if (groups <= 0 || groups > 0x7fffffffLL) Py_RETURN_NONE;
    int sh, sw, ph, pw, dh, dw;
    if (!acl_parse_pair_or_int(stride, sh, sw)
            || !acl_parse_pair_or_int(padding, ph, pw)
            || !acl_parse_pair_or_int(dilation, dh, dw))
        Py_RETURN_NONE;
    PyObject* out = acl_fast_conv2d_impl(
        x, weight, bias, sh, sw, ph, pw, dh, dw, static_cast<int>(groups));
    if (out || PyErr_Occurred()) return out;
    Py_RETURN_NONE;
}

PyObject* acl_fast_layer_norm(PyObject* x, PyObject* normalized_shape,
                              PyObject* weight, PyObject* bias, double eps) {
    int64 hidden = -1;
    if (PyTuple_Check(normalized_shape) && PyTuple_GET_SIZE(normalized_shape) == 1) {
        PyObject* item = PyTuple_GET_ITEM(normalized_shape, 0);
        if (PyLong_CheckExact(item) && !PyBool_Check(item))
            hidden = PyLong_AsLongLong(item);
    } else if (PyList_Check(normalized_shape) && PyList_GET_SIZE(normalized_shape) == 1) {
        PyObject* item = PyList_GET_ITEM(normalized_shape, 0);
        if (PyLong_CheckExact(item) && !PyBool_Check(item))
            hidden = PyLong_AsLongLong(item);
    }
    if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
    if (hidden <= 0) Py_RETURN_NONE;
    PyObject* out = acl_fast_layer_norm_impl(x, hidden, weight, bias, eps);
    if (out || PyErr_Occurred()) return out;
    Py_RETURN_NONE;
}

PyObject* acl_fast_relu(PyObject* x) {
    PyObject* out = acl_fast_relu_impl(x);
    if (out || PyErr_Occurred()) return out;
    Py_RETURN_NONE;
}

PyObject* acl_fast_gelu(PyObject* x, PyObject* approximate) {
    bool is_tanh = false;
    if (approximate && approximate != Py_None) {
        if (!PyUnicode_Check(approximate)) Py_RETURN_NONE;
        if (PyUnicode_CompareWithASCIIString(approximate, "tanh") == 0) is_tanh = true;
        else if (PyUnicode_CompareWithASCIIString(approximate, "none") != 0) Py_RETURN_NONE;
    }
    PyObject* out = acl_fast_gelu_impl(x, is_tanh);
    if (out || PyErr_Occurred()) return out;
    Py_RETURN_NONE;
}

PyObject* acl_fast_max_pool2d(PyObject* x, PyObject* kernel_size,
                              PyObject* stride, PyObject* padding,
                              bool ceil_mode, bool return_indices) {
    int kh, kw, sh, sw, ph, pw;
    if (!acl_parse_pair_or_int(kernel_size, kh, kw)
            || !acl_parse_pair_or_int(padding, ph, pw))
        Py_RETURN_NONE;
    if (!stride || stride == Py_None) {
        sh = kh;
        sw = kw;
    } else if (!acl_parse_pair_or_int(stride, sh, sw)) {
        Py_RETURN_NONE;
    }
    PyObject* out = acl_fast_max_pool2d_impl(
        x, kh, kw, sh, sw, ph, pw, ceil_mode, return_indices);
    if (out || PyErr_Occurred()) return out;
    Py_RETURN_NONE;
}

} // namespace jittor
