#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_type_lifetime.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "ops/backend_dispatch.h"
#include "ops/op_register.h"
#include "ops/binary_op.h"
#include "core/grad.h"
#include "core/var_holder.h"
#include "runtime/backend.h"
#include "runtime/device_state.h"
#include "runtime/float32_precision.h"
#include "runtime/tensor_placement.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, acl_allow_hf32);

namespace {

inline PyObject* interned(PyObject*& cache, const char* name) {
    if (!cache) cache = PyUnicode_InternFromString(name);
    return cache;
}

inline PyObject* name_weight() {
    static PyObject* k = nullptr;
    return interned(k, "weight");
}

inline PyObject* name_bias() {
    static PyObject* k = nullptr;
    return interned(k, "bias");
}

inline bool var_on_acl_or_ambient(const Var* v) {
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Acl;
    auto ambient = current_tensor_placement();
    return !ambient.explicit_backend || ambient.device.backend == BackendId::Acl;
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
            || amp_reg || module_call_in_parallel_linear_scope() || !x || !weight)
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


} // namespace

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


} // namespace jittor
