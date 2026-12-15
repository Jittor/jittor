// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_module_call_rocm.h"
#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/gil.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/var_holder.h"
#include "ops/op_register.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/device_state.h"
#include "runtime/float32_precision.h"
#include "runtime/graph_capture.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <tuple>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, auto_mixed_precision_level);

namespace {

inline void assign_ref(PyObject*& slot, PyObject* value) {
    Py_XINCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

inline PyObject* interned(PyObject*& slot, const char* name) {
    if (!slot) slot = PyUnicode_InternFromString(name);
    return slot;
}

inline bool is_var(PyObject* value) {
    return value && PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)
        && GET_INITED_FLAG(VarHolder, 1, value);
}

PyObject* nn_namespace = nullptr;
PyObject* partial_type = nullptr;
PyObject* group_norm_function = nullptr;
PyObject* layer_norm_function = nullptr;
PyObject* conv_function = nullptr;
PyObject* conv_forward = nullptr;
PyObject* rocm_bfloat16_rms_state = nullptr;
#ifdef IS_ROCM
using EagerRms = PyObject* (*)(PyObject*, Var*, Var*, double);
EagerRms eager_rms = nullptr;
PyObject* torch_functional = nullptr;
PyObject* torch_linear = nullptr;
PyObject* torch_wrapped_linear = nullptr;
PyObject* torch_linear_type = nullptr;
#endif
PyObject* rocm_linear_kernel = nullptr;
PyObject* rocm_matmul_kernel = nullptr;
PyObject* rocm_int8_kernel = nullptr;
PyObject* rocm_int8_bindings = nullptr;
PyObject* rocm_linear_bindings = nullptr;
PyObject* rocm_conv_kernel = nullptr;
PyObject* torch_conv2d_state = nullptr;
PyObject* rocm_group_kernel = nullptr;
PyObject* rocm_layer_kernel = nullptr;
PyObject* rocm_norm_source = nullptr;
PyObject* rocm_norm_header = nullptr;
PyObject* rocm_layer_header = nullptr;
PyObject* rocm_group_build = nullptr;
PyObject* depthwise_kwargs = nullptr;

PyObject* k_forward = nullptr;
PyObject* k_execute = nullptr;
PyObject* k_weight = nullptr;
PyObject* k_bias = nullptr;
PyObject* k_conv2d = nullptr;
PyObject* k_matmul = nullptr;
PyObject* k_int8_matmul = nullptr;
PyObject* k_linear_bias = nullptr;
PyObject* k_group_norm = nullptr;
PyObject* k_layer_norm = nullptr;
PyObject* k_fuse_activation = nullptr;
PyObject* k_rms_eps = nullptr;
PyObject* k_rms_norm = nullptr;
PyObject* k_rms_activation = nullptr;
PyObject* k_rms_variance = nullptr;
PyObject* k_frontend_backend = nullptr;
PyObject* k_frontend_result_type = nullptr;
PyObject* k_torch_base_param = nullptr;
PyObject* k_torch_is_buffer = nullptr;
PyObject* k_torch_function = nullptr;
PyObject* k_torch_dispatch = nullptr;
PyObject* k_wrapper_meta = nullptr;
PyObject* k_jt_op_dispatch = nullptr;
PyObject* k_scalar_0d = nullptr;
PyObject* k_data_owner = nullptr;
PyObject* k_force_cpu = nullptr;
PyObject* k_object_state = nullptr;

string rocm_norm_header_text;
string rocm_layer_header_text;
std::map<std::tuple<string, int64, double, string>, string> rocm_norm_sources;
struct RmsSource {
    const string* token;
    std::shared_ptr<CodeEntrySlot> entry;
};
std::map<std::tuple<int64, double, uint64, int>, RmsSource> rocm_rms_sources;
auto make_rocm_rms_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");

auto make_rocm_bias_add = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_rocm_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&, string&&,
    vector<string>&&, string&&, string&&, vector<string>&&, string&&, DataMap&&, string&&>("code");

bool default_attribute_lookup(PyObject* module) {
    static auto* getter = PyUnicode_InternFromString("__getattribute__");
    return getter && _PyType_Lookup(Py_TYPE(module), getter)
            == _PyType_Lookup(&PyBaseObject_Type, getter);
}

bool is_ordinary_rocm_var(PyObject* value) {
    if (!is_var(value)) return false;
    PyTypeObject* type = Py_TYPE(value);
    if (type->tp_getattro != PyObject_GenericGetAttr
            || type->tp_setattro != PyObject_GenericSetAttr
            || !default_attribute_lookup(value))
        return false;
    auto* fb_key = interned(k_frontend_backend, "_frontend_backend");
    auto* fr_key = interned(k_frontend_result_type, "_frontend_result_type");
    auto* bp_key = interned(k_torch_base_param, "_torch_is_base_parameter");
    auto* buf_key = interned(k_torch_is_buffer, "_torch_is_buffer");
    auto* tf_key = interned(k_torch_function, "__torch_function__");
    auto* td_key = interned(k_torch_dispatch, "__torch_dispatch__");
    auto* wm_key = interned(k_wrapper_meta, "_torch_wrapper_meta");
    auto* jtd_key = interned(k_jt_op_dispatch, "_jt_op_dispatch");
    auto* s0d_key = interned(k_scalar_0d, "_torch_0d");
    auto* own_key = interned(k_data_owner, "_torch_data_owner");
    auto* cpu_key = interned(k_force_cpu, "_jittor_torch_force_cpu");
    auto* st_key = interned(k_object_state, "_torch_object_state");
    if (!fb_key || !fr_key || !bp_key || !buf_key || !tf_key || !td_key
            || !wm_key || !jtd_key || !s0d_key || !own_key || !cpu_key || !st_key)
        return false;
    int standard_kind = -1;
    if (type == &PyjtVarHolder.ht_type) {
        standard_kind = 0;
    } else if (type->tp_base == &PyjtVarHolder.ht_type && type->tp_dict) {
        if (PyDict_GetItem(type->tp_dict, fb_key)) {
            standard_kind = 1;
        } else if (PyDict_GetItem(type->tp_dict, fr_key)
                == reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type)) {
            standard_kind = 0;
        }
    } else if (type->tp_base && type->tp_base->tp_base == &PyjtVarHolder.ht_type
            && type->tp_base->tp_dict && PyDict_GetItem(type->tp_base->tp_dict, fb_key)
            && type->tp_dict
            && (PyDict_GetItem(type->tp_dict, bp_key) == Py_True
                || PyDict_GetItem(type->tp_dict, buf_key) == Py_True)) {
        standard_kind = 2;
    }
    if (standard_kind < 0) return false;
    auto* tf = _PyType_Lookup(type, tf_key);
    if (tf && tf != Py_None) {
        bool bound_param_hook = standard_kind == 2 && torch_conv2d_state
            && reinterpret_cast<PyObject*>(type)
                == PyTuple_GET_ITEM(PyTuple_GET_ITEM(torch_conv2d_state, 2), 1)
            && tf == PyTuple_GET_ITEM(PyTuple_GET_ITEM(torch_conv2d_state, 3), 1);
        if (!bound_param_hook) return false;
    }
    for (PyObject* hook_key : {td_key, wm_key, jtd_key}) {
        auto* hook = _PyType_Lookup(type, hook_key);
        if (hook && hook != Py_None) return false;
    }
    auto** dict = _PyObject_GetDictPtr(value);
    if (dict && *dict) {
        for (PyObject* marker : {wm_key, s0d_key, own_key, cpu_key, jtd_key, tf_key, td_key}) {
            auto* attr = PyDict_GetItem(*dict, marker);
            if (attr && attr != Py_None && attr != Py_False) return false;
        }
        if (auto* raw_state = PyDict_GetItem(*dict, st_key); raw_state && raw_state != Py_None) {
            Py_INCREF(value);
            PyObjHolder value_ref;
            value_ref.obj = value;
            Py_INCREF(raw_state);
            PyObjHolder state_ref;
            state_ref.obj = raw_state;
            for (const char* field : {"scalar_marker", "data_owner", "force_cpu"}) {
                PyObjHolder attr;
                attr.obj = PyObject_GetAttrString(state_ref.obj, field);
                if (!attr.obj) {
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
                    return false;
                }
                if (attr.obj != Py_None && attr.obj != Py_False) return false;
            }
            if (!is_var(value)) return false;
            dict = _PyObject_GetDictPtr(value);
            if (dict && *dict) {
                for (PyObject* marker : {wm_key, s0d_key, own_key, cpu_key, jtd_key, tf_key, td_key}) {
                    auto* attr = PyDict_GetItem(*dict, marker);
                    if (attr && attr != Py_None && attr != Py_False) return false;
                }
            }
        }
    }
    return true;
}

// Get a stored field once. A live data descriptor must still win over it.
PyObject* stored_field(PyObject* module, PyObject* dict, PyObject* name) {
    auto* value = PyDict_GetItem(dict, name);
    if (!value) return nullptr;
    auto* inherited = _PyType_Lookup(Py_TYPE(module), name);
    return inherited && PyDescr_IsData(inherited) ? nullptr : value;
}

bool stored_attributes(PyObject* module, PyObject* dict,
                       std::initializer_list<const char*> fields) {
    if (!dict || !default_attribute_lookup(module)) return false;
    for (const char* field : fields) {
        // All fields are fixed string literals supplied by the shortcuts.
        // Retain interned keys, not the mutable attribute lookup results.
        static std::map<string, PyObject*> names;
        auto it = names.find(field);
        if (it == names.end()) {
            auto* name = PyUnicode_InternFromString(field);
            if (!name) return false;
            it = names.emplace(field, name).first;
        }
        if (!stored_field(module, dict, it->second)) return false;
    }
    return true;
}

bool current_function(const char* name, PyObject* expected) {
    if (!nn_namespace || !expected) return false;
    PyObjHolder current;
    current.obj = PyObject_GetAttrString(nn_namespace, name);
    if (!current.obj) {
        PyErr_Clear();
        return false;
    }
    return current.obj == expected;
}

bool small_pair(PyObject* value, int& a, int& b) {
    auto integer = [](PyObject* item, int& out) {
        if (!PyLong_CheckExact(item)) return false;
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        if (overflow || v < INT_MIN || v > INT_MAX) return false;
        out = int(v);
        return true;
    };
    if (PyLong_CheckExact(value)) return integer(value, a) && (b = a, true);
    if (!PyTuple_CheckExact(value) || PyTuple_GET_SIZE(value) != 2) return false;
    return integer(PyTuple_GET_ITEM(value, 0), a) && integer(PyTuple_GET_ITEM(value, 1), b);
}

// A successful owner check may be reused only until one of its live
// dictionaries changes. Watch dictionaries rather than caching tensor or
// module values; this also sees direct monkeypatches outside the registry.
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED)
uint64_t owner_epoch = 1;
int owner_watcher = -1;
vector<PyObject*> watched_owners;
struct OwnerCheck {
    PyObject* bindings = nullptr;
    uint64_t epoch = 0;
};
OwnerCheck linear_owner_check, int8_owner_check, rms_owner_check, conv2d_owner_check;

int owner_changed(PyDict_WatchEvent, PyObject*, PyObject*, PyObject*) {
    ++owner_epoch;
    return 0;
}

bool inert_key(PyObject* key) {
    if (PyUnicode_CheckExact(key)) return true;
    if (!PyTuple_CheckExact(key)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(key); ++i)
        if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(key, i))) return false;
    return true;
}

bool watch_owners(PyObject* bindings) {
    if (owner_watcher < 0) {
        owner_watcher = PyDict_AddWatcher(owner_changed);
        if (owner_watcher < 0) { PyErr_Clear(); return false; }
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        auto* entry = PyTuple_GET_ITEM(bindings, i);
        auto* dict = PyTuple_GET_ITEM(entry, 0);
        if (!PyDict_CheckExact(dict) || !inert_key(PyTuple_GET_ITEM(entry, 1))) return false;
        // A colliding user key could execute Python during the check. Never
        // memoize a lookup in such a dictionary, even if it is watched.
        Py_ssize_t pos = 0;
        PyObject* key;
        while (PyDict_Next(dict, &pos, &key, nullptr))
            if (!inert_key(key)) return false;
        if (std::find(watched_owners.begin(), watched_owners.end(), dict) != watched_owners.end()) continue;
        if (PyDict_Watch(owner_watcher, dict) < 0) { PyErr_Clear(); return false; }
        Py_INCREF(dict);
        watched_owners.push_back(dict);
    }
    return true;
}

void reset_owner_checks() {
    ++owner_epoch;
    for (auto* dict : watched_owners) {
        if (PyDict_Unwatch(owner_watcher, dict) < 0) PyErr_Clear();
        Py_DECREF(dict);
    }
    watched_owners.clear();
    linear_owner_check = {};
    int8_owner_check = {};
    rms_owner_check = {};
    conv2d_owner_check = {};
}
#endif

bool rocm_dispatch_bindings_match_uncached(PyObject* bindings) {
    if (!bindings) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        PyObject* item = PyTuple_GET_ITEM(bindings, i);
        PyObject* actual = PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1));
        PyObject* expected = PyTuple_GET_ITEM(item, 2);
        if (actual == expected || (!actual && expected == Py_None)) continue;
        if (!actual || !PyTuple_CheckExact(actual) || !PyTuple_CheckExact(expected)
                || PyTuple_GET_SIZE(actual) != PyTuple_GET_SIZE(expected)) return false;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(actual); ++j)
            if (PyTuple_GET_ITEM(actual, j) != PyTuple_GET_ITEM(expected, j)) return false;
    }
    return true;
}

bool rocm_dispatch_bindings_match(PyObject* bindings) {
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED)
    if (!bindings) return false;
    auto& cache = bindings == rocm_linear_bindings ? linear_owner_check
        : bindings == rocm_int8_bindings ? int8_owner_check
        : (torch_conv2d_state && bindings == PyTuple_GET_ITEM(torch_conv2d_state, 7))
            ? conv2d_owner_check : rms_owner_check;
    if (cache.bindings == bindings && cache.epoch == owner_epoch) return true;
    // Watch first, then check: a mutation during validation cannot publish a
    // cached success. A failed watch leaves the existing full check intact.
    bool watched = watch_owners(bindings);
    auto epoch = owner_epoch;
    bool match = rocm_dispatch_bindings_match_uncached(bindings);
    if (match && watched && epoch == owner_epoch) cache = {bindings, epoch};
    return match;
#else
    return rocm_dispatch_bindings_match_uncached(bindings);
#endif
}

PyObject* rocm_linear_inference(PyObject* x, PyObject* weight, PyObject* bias) {
    if (!rocm_linear_kernel || !rocm_linear_bindings || !runtime_flag_no_grad() || amp_reg
            || auto_mixed_precision_level || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Rocm
            || !x || !weight || !bias)
        return nullptr;
    Py_INCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    Py_INCREF(bias);
    PyObjHolder bias_ref;
    bias_ref.obj = bias;
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)
            || (bias != Py_None && !is_ordinary_rocm_var(bias)))
        return nullptr;
    if (!rocm_dispatch_bindings_match(rocm_linear_bindings)) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = bias == Py_None ? nullptr : GET_RAW_PTR(VarHolder, bias);
    NanoString dtype = xh->var->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return nullptr;
    auto eligible = [&]() {
        if (wh->view || (bh && bh->view)) return false;
        for (auto* holder : {xh, wh, bh}) {
            if (!holder) continue;
            Var* value = holder->var;
            if (value->storage_offset_bytes || !value->is_contiguous()
                    || value->dtype() != dtype
                    || (value->placement.explicit_backend
                        && value->placement.device.backend != BackendId::Rocm))
                return false;
        }
        Var* a = xh->var;
        Var* w = wh->var;
        Var* b = bh ? bh->var : nullptr;
        int rank = a->shape.size();
        return rank >= 2 && w->shape.size() == 2
            && a->num > 0 && w->num > 0 && a->shape[rank - 1] == w->shape[1]
            && a->device_id == w->device_id
            && (!b || (b->shape.size() == 1 && b->shape[0] == w->shape[0]
                && a->device_id == b->device_id));
    };
    if (!eligible() || !has_op("hipblas_matmul")) return nullptr;
    if (bh) {
        PyObjHolder owners;
        owners.obj = PyTuple_Pack(3, x, weight, bias);
        if (!owners.obj) return nullptr;
        PyObjHolder kernel;
        kernel.obj = kernel_select(interned(k_linear_bias, "linear_bias_accumulator"), owners.obj, nullptr);
        if (!kernel.obj || kernel.obj != rocm_linear_kernel) return nullptr;
        if (dtype != ns_float32 && !has_op("hipblas_linear_bias")) return nullptr;
    } else {
        if (!rocm_matmul_kernel) return nullptr;
        PyObjHolder call_args;
        call_args.obj = PyTuple_Pack(4, x, weight, Py_False, Py_True);
        if (!call_args.obj) return nullptr;
        PyObjHolder kernel;
        kernel.obj = kernel_select(interned(k_matmul, "matmul"), call_args.obj, nullptr);
        if (!kernel.obj || kernel.obj != rocm_matmul_kernel) return nullptr;
    }
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)
            || (bias != Py_None && !is_ordinary_rocm_var(bias)))
        return nullptr;
    xh = GET_RAW_PTR(VarHolder, x);
    wh = GET_RAW_PTR(VarHolder, weight);
    bh = bias == Py_None ? nullptr : GET_RAW_PTR(VarHolder, bias);
    for (auto* holder : {xh, wh, bh}) if (holder) holder->observe_alias_history();
    if (!eligible()) return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    const int64 k = wh->var->shape[1], n = wh->var->shape[0];
    const int64 rows = xh->var->num / k;
    const bool fp32_expansion = dtype == ns_float32 && bh && has_op("hipblas_linear_bias")
        && float32_matmul_tier() == F32_HIGHEST && k <= INT_MAX && n <= INT_MAX
        && rows <= INT_MAX && n >= 2 * k && rows * n >= (1LL << 20)
        && double(rows) * n * k >= (1LL << 27);
    if (bh && (dtype != ns_float32 || fp32_expansion)) {
        static auto make_linear = op_constructor<VarPtr, Var*, Var*, Var*>("hipblas_linear_bias");
        unique_ptr<VarHolder> out(new VarHolder(make_linear(xh->var, wh->var, bh->var)));
        out->stop_grad();
        return to_py_object<VarHolder*>(out.release());
    }
    static auto make_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool>("hipblas_matmul");
    auto product = make_matmul(xh->var, wh->var, false, true);
    unique_ptr<VarHolder> out(new VarHolder(bh ? make_rocm_bias_add(product, bh->var, ns_add)
                                               : std::move(product)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

PyObject* rocm_int8_matmul_inference(PyObject* x, PyObject* weight) {
    if (!rocm_int8_kernel || !rocm_dispatch_bindings_match(rocm_int8_bindings)
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
            || !x || !weight) return nullptr;
    Py_INCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto eligible = [&]() {
        Var* a = xh->var;
        Var* w = wh->var;
        for (auto* operand : {a, w})
            if (operand->dtype() != ns_int8 || operand->shape.size() != 2
                    || operand->storage_offset_bytes || !operand->is_contiguous()
                    || (operand->placement.explicit_backend
                        && operand->placement.device.backend != BackendId::Rocm))
                return false;
        return a->shape[1] == w->shape[0] && a->device_id == w->device_id;
    };
    if (!eligible() || !has_op("hipblas_matmul")) return nullptr;
    PyObjHolder args;
    args.obj = PyTuple_Pack(4, x, weight, Py_False, Py_False);
    if (!args.obj) return nullptr;
    PyObjHolder selected;
    selected.obj = kernel_select(interned(k_int8_matmul, "int8_matmul"), args.obj, nullptr);
    if (!selected.obj || selected.obj != rocm_int8_kernel) return nullptr;
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)) return nullptr;
    xh = GET_RAW_PTR(VarHolder, x);
    wh = GET_RAW_PTR(VarHolder, weight);
    xh->observe_alias_history();
    wh->observe_alias_history();
    if (!eligible()) return nullptr;
    static auto make_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool>("hipblas_matmul");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_matmul(xh->var, wh->var, false, false)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

bool torch_conv2d_bindings_match(PyObject* module, PyObject* dict, PyObject* x) {
    auto* state = torch_conv2d_state;
    if (!state || (PyObject*)Py_TYPE(module) != PyTuple_GET_ITEM(state, 0) || !dict)
        return false;
    auto* forward = PyTuple_GET_ITEM(state, 4);
    if (_PyType_Lookup(Py_TYPE(module), interned(k_forward, "forward")) != forward
            || _PyType_Lookup(Py_TYPE(module), interned(k_execute, "execute")) != forward
            || PyDict_GetItem(dict, interned(k_forward, "forward"))
            || PyDict_GetItem(dict, interned(k_execute, "execute"))) return false;
    auto* types = PyTuple_GET_ITEM(state, 2);
    auto* hooks = PyTuple_GET_ITEM(state, 3);
    static auto* hook_name = PyUnicode_InternFromString("__torch_function__");
    if (!hook_name) return false;
    auto ordinary = [&](PyObject* arg) {
        if (!arg) return false;
        if (arg == Py_None) return true;
        for (int i = 0; i < 2; ++i) {
            if ((PyObject*)Py_TYPE(arg) != PyTuple_GET_ITEM(types, i)) continue;
            auto* current = _PyType_Lookup(Py_TYPE(arg), hook_name);
            return (current ? current : Py_None) == PyTuple_GET_ITEM(hooks, i);
        }
        return false;
    };
    if (x == Py_None || !ordinary(x)
            || !ordinary(PyDict_GetItem(dict, interned(k_weight, "weight")))
            || !ordinary(PyDict_GetItem(dict, interned(k_bias, "bias")))) return false;
    static auto* function = PyUnicode_InternFromString("_torch_conv_name");
    static auto* scope = PyUnicode_InternFromString("_torch_conv_namespace");
    if (!function || !scope) return false;
    auto* name = _PyType_Lookup(Py_TYPE(module), function);
    auto* ns = PyTuple_GET_ITEM(state, 1);
    return name && PyUnicode_CheckExact(name) && !PyUnicode_CompareWithASCIIString(name, "conv2d")
        && !PyDict_GetItem(dict, function) && !PyDict_GetItem(dict, scope)
        && _PyType_Lookup(Py_TYPE(module), scope) == ns
        && PyDict_GetItem(PyModule_GetDict(ns), interned(k_conv2d, "conv2d")) == PyTuple_GET_ITEM(state, 6)
        && rocm_dispatch_bindings_match(PyTuple_GET_ITEM(state, 7));
}

PyObject* rocm_conv_inference(PyObject* module, PyObject* dict, PyObject* x, bool torch_adapter) {
    if (!rocm_conv_kernel || !runtime_flag_no_grad() || amp_reg || auto_mixed_precision_level
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
            || !x || !has_op("hipblas_conv_inference")
            || !stored_attributes(module, dict,
                {"weight", "bias", "groups", "stride", "padding", "dilation", "padding_mode"})
            || !current_function("conv2d", conv_function)) return nullptr;
    Py_INCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    if (!is_ordinary_rocm_var(x)) return nullptr;
    if (torch_adapter && !torch_conv2d_state) return nullptr;
    PyObjHolder method;
    method.obj = PyUnicode_InternFromString("_conv_forward");
    if (!method.obj) return nullptr;
    auto* expected_forward = torch_adapter ? PyTuple_GET_ITEM(torch_conv2d_state, 5) : conv_forward;
    if (PyDict_GetItem(dict, method.obj)
            || _PyType_Lookup(Py_TYPE(module), method.obj) != expected_forward) return nullptr;
    PyObject* weight = PyDict_GetItemString(dict, "weight");
    PyObject* bias = PyDict_GetItemString(dict, "bias");
    PyObject* groups = PyDict_GetItemString(dict, "groups");
    PyObject* mode = PyDict_GetItemString(dict, "padding_mode");
    PyObject* stride = PyDict_GetItemString(dict, "stride");
    PyObject* padding = PyDict_GetItemString(dict, "padding");
    PyObject* dilation = PyDict_GetItemString(dict, "dilation");
    if (!weight || !bias || !groups || !mode || !stride || !padding || !dilation) return nullptr;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    Py_INCREF(bias);
    PyObjHolder bias_ref;
    bias_ref.obj = bias;
    Py_INCREF(groups);
    PyObjHolder groups_ref;
    groups_ref.obj = groups;
    Py_INCREF(mode);
    PyObjHolder mode_ref;
    mode_ref.obj = mode;
    Py_INCREF(stride);
    PyObjHolder stride_ref;
    stride_ref.obj = stride;
    Py_INCREF(padding);
    PyObjHolder padding_ref;
    padding_ref.obj = padding;
    Py_INCREF(dilation);
    PyObjHolder dilation_ref;
    dilation_ref.obj = dilation;
    if (!is_ordinary_rocm_var(weight) || (bias != Py_None && !is_ordinary_rocm_var(bias))
            || PyDict_GetItemString(dict, "weight") != weight
            || PyDict_GetItemString(dict, "bias") != bias
            || PyDict_GetItemString(dict, "groups") != groups
            || PyDict_GetItemString(dict, "padding_mode") != mode
            || PyDict_GetItemString(dict, "stride") != stride
            || PyDict_GetItemString(dict, "padding") != padding
            || PyDict_GetItemString(dict, "dilation") != dilation
            || !PyLong_CheckExact(groups)
            || !PyUnicode_CheckExact(mode) || PyUnicode_CompareWithASCIIString(mode, "zeros"))
        return nullptr;
    int overflow = 0;
    long long group_count = PyLong_AsLongLongAndOverflow(groups, &overflow);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    if (overflow || group_count != 1) return nullptr;
    int sh, sw, ph, pw, dh, dw;
    if (!small_pair(stride, sh, sw) || !small_pair(padding, ph, pw)
            || !small_pair(dilation, dh, dw)
            || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || ph < 0 || pw < 0) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = bias == Py_None ? nullptr : GET_RAW_PTR(VarHolder, bias);
    auto eligible = [&]() {
        for (auto* holder : {xh, wh, bh}) {
            if (holder) holder->observe_alias_history();
        }
        Var* a = xh->var;
        Var* w = wh->var;
        if (a->num <= 0 || w->num <= 0 || a->num > INT_MAX || w->num > INT_MAX
                || (bh && bh->var->num < 0))
            return false;
        auto dtype = a->dtype();
        const bool narrow = dtype == ns_float16 || dtype == ns_bfloat16;
        if ((dtype != ns_float32 && !narrow) || (narrow && bh)
                || w->dtype() != dtype || a->shape.size() != 4 || w->shape.size() != 4
                || a->shape[1] != w->shape[1] || w->shape[0] <= 0 || !w->is_contiguous())
            return false;
        if (bh && (bh->var->dtype() != dtype || bh->var->shape != NanoVector{w->shape[0]}
                || !bh->var->is_contiguous()))
            return false;
        for (int i = 0; i < 4; ++i)
            if (a->shape[i] <= 0 || w->shape[i] <= 0
                    || a->shape[i] > INT_MAX || w->shape[i] > INT_MAX)
                return false;
        const int64 height = a->shape[2] + 2LL * ph - dh * (w->shape[2] - 1) - 1;
        const int64 width = a->shape[3] + 2LL * pw - dw * (w->shape[3] - 1) - 1;
        if (height < 0 || width < 0) return false;
        const int64 oh = height / sh + 1, ow = width / sw + 1;
        if (oh > INT_MAX || ow > INT_MAX || oh > INT_MAX / ow
                || a->shape[0] > INT_MAX / (oh * ow)
                || w->shape[0] > INT_MAX / (a->shape[0] * oh * ow))
            return false;
        return true;
    };
    if (!eligible()) return nullptr;
    PyObjHolder args;
    args.obj = PyTuple_Pack(7, x, weight, bias, stride, padding, dilation, groups);
    if (!args.obj) return nullptr;
    PyObjHolder selected;
    selected.obj = kernel_select(interned(k_conv2d, "conv2d"), args.obj, depthwise_kwargs);
    if (!selected.obj || selected.obj != rocm_conv_kernel) return nullptr;
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)
            || (bias != Py_None && !is_ordinary_rocm_var(bias))
            || !has_op("hipblas_conv_inference"))
        return nullptr;
    xh = GET_RAW_PTR(VarHolder, x);
    wh = GET_RAW_PTR(VarHolder, weight);
    bh = bias == Py_None ? nullptr : GET_RAW_PTR(VarHolder, bias);
    if (!eligible()) return nullptr;
    Var* a = xh->var;
    Var* w = wh->var;
    vector<Var*> biases;
    if (bh) biases.push_back(bh->var);
    static auto make_conv = op_constructor<VarPtr, Var*, Var*, vector<Var*>,
        NanoVector, NanoVector, NanoVector>("hipblas_conv_inference");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    VarPtr a_dense = a->is_contiguous() ? VarPtr() : contiguous_storage(a);
    Var* a_eff = a_dense ? a_dense.ptr : a;
    unique_ptr<VarHolder> out(new VarHolder(make_conv(a_eff, w, biases, {sh, sw}, {ph, pw}, {dh, dw})));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

PyObject* build_rocm_norm(PyObject* x, PyObject* weight, PyObject* bias,
                          const char* kind, int64 extent, double eps, const string& act) {
    const string& header = (kind[0] == 'l' && !rocm_layer_header_text.empty())
        ? rocm_layer_header_text : rocm_norm_header_text;
    if (!rocm_norm_source || header.empty() || !x || !weight || !bias) return nullptr;
    Py_INCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    Py_INCREF(bias);
    PyObjHolder bias_ref;
    bias_ref.obj = bias;
    if (!is_var(x) || !is_var(weight) || !is_var(bias)) return nullptr;
    Var* orig_a = GET_RAW_PTR(VarHolder, x)->var;
    Var* orig_w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* orig_b = GET_RAW_PTR(VarHolder, bias)->var;
    const NanoVector orig_a_shape = orig_a->shape;
    const NanoVector orig_w_shape = orig_w->shape;
    const NanoVector orig_b_shape = orig_b->shape;
    const NanoString orig_a_dtype = orig_a->dtype();
    const NanoString orig_w_dtype = orig_w->dtype();
    const NanoString orig_b_dtype = orig_b->dtype();
    auto key = std::make_tuple(string(kind), extent, eps, act);
    auto found = rocm_norm_sources.find(key);
    if (found == rocm_norm_sources.end()) {
        PyObjHolder text;
        text.obj = PyObject_CallFunction(rocm_norm_source, "sLdsss", kind,
            (long long)extent, eps, "tensor", "tensor", act.c_str());
        if (!text.obj) return nullptr;
        Py_ssize_t size;
        const char* source = PyUnicode_AsUTF8AndSize(text.obj, &size);
        if (!source) return nullptr;
        found = rocm_norm_sources.emplace(key, string(source, size)).first;
        if (!is_var(x) || !is_var(weight) || !is_var(bias)) return nullptr;
    }
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* b = GET_RAW_PTR(VarHolder, bias)->var;
    if (a->num < 0 || w->num < 0 || b->num < 0
            || a->shape != orig_a_shape || w->shape != orig_w_shape || b->shape != orig_b_shape
            || a->dtype() != orig_a_dtype || w->dtype() != orig_w_dtype || b->dtype() != orig_b_dtype)
        return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_rocm_code(a->shape, a->dtype(), {a, w, b},
        "", {}, "", string(found->second), {}, string(header), {}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

} // namespace

void bind_rocm_decode_rms(PyObject* launcher) {
#ifdef IS_ROCM
    if (launcher == Py_None) return;
    auto* ptr = PyCapsule_GetPointer(launcher, "jittor.rocm_decode.rms");
    if (!ptr) throw std::invalid_argument("invalid ROCm decode RMS launcher");
    eager_rms = reinterpret_cast<EagerRms>(ptr);
#else
    (void)launcher;
#endif
}

void bind_rocm_decode_linear(PyObject* functional, PyObject* linear, PyObject* wrapped, PyObject* module_type) {
#ifdef IS_ROCM
    assign_ref(torch_functional, functional);
    assign_ref(torch_linear, linear);
    assign_ref(torch_wrapped_linear, wrapped);
    assign_ref(torch_linear_type, module_type);
#else
    (void)functional; (void)linear; (void)wrapped; (void)module_type;
#endif
}

void rocm_module_call_bind(PyObject* dispatch_parts) {
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED)
    reset_owner_checks();
#endif
    auto part = [&](PyObject*& slot, const char* key) {
        PyObject* value = dispatch_parts && PyDict_Check(dispatch_parts)
            ? PyDict_GetItemString(dispatch_parts, key) : nullptr;
        assign_ref(slot, value == Py_None ? nullptr : value);
    };
    part(nn_namespace, "nn_namespace");
    part(partial_type, "partial");
    part(group_norm_function, "group_norm_function");
    part(layer_norm_function, "layer_norm_function");
    part(conv_function, "conv_function");
    part(conv_forward, "conv_forward");
    auto validate_dispatch_bindings = [](PyObject* bindings, const char* msg) {
        if (!PyTuple_CheckExact(bindings))
            throw std::invalid_argument(msg);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
            PyObject* entry = PyTuple_GET_ITEM(bindings, i);
            if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 3
                    || !PyDict_CheckExact(PyTuple_GET_ITEM(entry, 0)))
                throw std::invalid_argument(msg);
        }
    };
    part(rocm_bfloat16_rms_state, "rocm_bfloat16_rms_state");
    if (rocm_bfloat16_rms_state) {
        bool valid = PyTuple_CheckExact(rocm_bfloat16_rms_state)
            && PyTuple_GET_SIZE(rocm_bfloat16_rms_state) == 11
            && PyType_Check(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 2))
            && PyType_Check(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 3))
            && PyTuple_CheckExact(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 4))
            && PyTuple_GET_SIZE(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 4)) == 2
            && PyTuple_CheckExact(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 5))
            && PyTuple_GET_SIZE(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 5)) == 2
            && PyType_Check(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 6))
            && PyType_Check(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 7))
            && PyTuple_CheckExact(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 9))
            && PyCallable_Check(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 10));
        if (valid) {
            PyObject* entries = PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 9);
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries); ++i) {
                PyObject* entry = PyTuple_GET_ITEM(entries, i);
                if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 3) {
                    valid = false;
                    break;
                }
            }
        }
        if (!valid) {
            assign_ref(rocm_bfloat16_rms_state, nullptr);
            throw std::invalid_argument("invalid ROCm bfloat16 RMSNorm state");
        }
        try {
            validate_dispatch_bindings(PyTuple_GET_ITEM(rocm_bfloat16_rms_state, 0),
                                       "invalid ROCm bfloat16 RMSNorm state");
        } catch (...) {
            assign_ref(rocm_bfloat16_rms_state, nullptr);
            throw;
        }
    }
    part(rocm_linear_kernel, "rocm_linear_kernel");
    part(rocm_matmul_kernel, "rocm_matmul_kernel");
    part(rocm_int8_kernel, "rocm_int8_kernel");
    {
        auto fetch_part = [&](const char* key) -> PyObject* {
            PyObject* value = dispatch_parts && PyDict_Check(dispatch_parts)
                ? PyDict_GetItemString(dispatch_parts, key) : nullptr;
            return value == Py_None ? nullptr : value;
        };
        PyObjHolder next_int8, next_linear;
        if (PyObject* raw_int8 = fetch_part("rocm_int8_bindings")) {
            Py_INCREF(raw_int8);
            next_int8.obj = raw_int8;
            validate_dispatch_bindings(next_int8.obj, "invalid ROCm dispatch bindings");
        }
        if (PyObject* raw_linear = fetch_part("rocm_linear_bindings")) {
            Py_INCREF(raw_linear);
            next_linear.obj = raw_linear;
            validate_dispatch_bindings(next_linear.obj, "invalid ROCm dispatch bindings");
        }
        assign_ref(rocm_int8_bindings, next_int8.obj);
        assign_ref(rocm_linear_bindings, next_linear.obj);
    }
    part(rocm_conv_kernel, "rocm_conv_kernel");
    part(torch_conv2d_state, "torch_conv2d_state");
    if (torch_conv2d_state) {
        bool valid = PyTuple_CheckExact(torch_conv2d_state)
            && PyTuple_GET_SIZE(torch_conv2d_state) == 8
            && PyType_Check(PyTuple_GET_ITEM(torch_conv2d_state, 0))
            && PyModule_Check(PyTuple_GET_ITEM(torch_conv2d_state, 1))
            && PyModule_GetDict(PyTuple_GET_ITEM(torch_conv2d_state, 1)) != nullptr
            && PyTuple_CheckExact(PyTuple_GET_ITEM(torch_conv2d_state, 2))
            && PyTuple_GET_SIZE(PyTuple_GET_ITEM(torch_conv2d_state, 2)) == 2
            && PyType_Check(PyTuple_GET_ITEM(PyTuple_GET_ITEM(torch_conv2d_state, 2), 0))
            && PyType_Check(PyTuple_GET_ITEM(PyTuple_GET_ITEM(torch_conv2d_state, 2), 1))
            && PyTuple_CheckExact(PyTuple_GET_ITEM(torch_conv2d_state, 3))
            && PyTuple_GET_SIZE(PyTuple_GET_ITEM(torch_conv2d_state, 3)) == 2;
        if (!valid) {
            assign_ref(torch_conv2d_state, nullptr);
            throw std::invalid_argument("invalid ROCm Conv2d state");
        }
        try {
            validate_dispatch_bindings(PyTuple_GET_ITEM(torch_conv2d_state, 7),
                                       "invalid ROCm Conv2d state");
        } catch (...) {
            assign_ref(torch_conv2d_state, nullptr);
            throw;
        }
    }
    part(rocm_group_kernel, "rocm_group_kernel");
    part(rocm_layer_kernel, "rocm_layer_kernel");
    part(rocm_norm_source, "rocm_norm_source");
    part(rocm_norm_header, "rocm_norm_header");
    part(rocm_layer_header, "rocm_layer_header");
    part(rocm_group_build, "rocm_group_build");
    rocm_norm_sources.clear();
    rocm_rms_sources.clear();
    rocm_norm_header_text.clear();
    if (rocm_norm_header && PyUnicode_Check(rocm_norm_header)) {
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(rocm_norm_header, &size);
        if (text) rocm_norm_header_text.assign(text, size);
    }
    rocm_layer_header_text.clear();
    if (rocm_layer_header && PyUnicode_Check(rocm_layer_header)) {
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(rocm_layer_header, &size);
        if (text) rocm_layer_header_text.assign(text, size);
    }
    if (!depthwise_kwargs) {
        depthwise_kwargs = PyDict_New();
        PyDict_SetItemString(depthwise_kwargs, "_depthwise_fast_path", Py_True);
    }
}

bool rocm_rms_contract_match(PyObject* module, PyObject* dict, PyObject* args,
                             PyObject* kwargs, bool rms_named) {
    if (accelerator_backend_id() != BackendId::Rocm
            || !dict || (kwargs && PyDict_Size(kwargs))) return false;
    Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    bool rms_contract =
        (nargs == 1 && PyDict_GetItem(dict, interned(k_rms_eps, "eps"))
         && PyDict_GetItem(Py_TYPE(module)->tp_dict, interned(k_rms_norm, "_norm")))
        || (nargs == 2 && PyDict_GetItem(dict, interned(k_rms_activation, "activation"))
            && PyDict_GetItem(dict, interned(k_rms_variance, "variance_epsilon")));
    if (rms_contract) return true;
    return !rms_named && nargs == 1 && runtime_flag_no_grad() && !amp_reg
        && PyDict_GetItem(dict, interned(k_rms_variance, "variance_epsilon"))
        && PyDict_GetItem(dict, interned(k_weight, "weight"));
}

PyObject* rocm_bfloat16_rms_inference(PyObject* module, PyObject* dict, PyObject* x,
                                      PyObject* rms_selector_state, bool acl_possible) {
    auto* state = rocm_bfloat16_rms_state;
    if (!state || acl_possible || !runtime_flag_no_grad() || amp_reg || auto_mixed_precision_level
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
            || !rms_selector_state || !dict || !x
            || !default_attribute_lookup(module)) return nullptr;
    auto* weight = stored_field(module, dict, interned(k_weight, "weight"));
    auto* eps = stored_field(module, dict, interned(k_rms_variance, "variance_epsilon"));
    if (!weight || !eps) return nullptr;
    Py_INCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    Py_INCREF(eps);
    PyObjHolder eps_ref;
    eps_ref.obj = eps;
    auto* tensor = PyTuple_GET_ITEM(state, 2);
    auto* parameter = PyTuple_GET_ITEM(state, 3);
    bool parameter_weight = (PyObject*)Py_TYPE(weight) == parameter;
    if ((PyObject*)Py_TYPE(x) != tensor
            || (!parameter_weight && (PyObject*)Py_TYPE(weight) != tensor)
            || !(PyFloat_CheckExact(eps) || PyLong_CheckExact(eps))
            || !is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight))
        return nullptr;
    static auto* dtype_key = PyUnicode_InternFromString("dtype");
    static auto* shape_key = PyUnicode_InternFromString("shape");
    static auto* getattr_key = PyUnicode_InternFromString("__getattribute__");
    auto ordinary = [&](PyObject* value, PyObject* slots) {
        auto* type = Py_TYPE(value);
        return _PyType_Lookup(type, dtype_key) == PyTuple_GET_ITEM(slots, 0)
            && _PyType_Lookup(type, shape_key) == PyTuple_GET_ITEM(slots, 1)
            && _PyType_Lookup(type, getattr_key) == _PyType_Lookup(&PyBaseObject_Type, getattr_key);
    };
    if (!ordinary(x, PyTuple_GET_ITEM(state, 4))
            || !ordinary(weight, PyTuple_GET_ITEM(state, parameter_weight ? 5 : 4))) return nullptr;
    auto* a = GET_RAW_PTR(VarHolder, x)->var;
    auto* w = GET_RAW_PTR(VarHolder, weight)->var;
    if (w->dtype() != ns_bfloat16 || !a->placement.explicit_backend || !w->placement.explicit_backend
            || a->placement.device.backend != BackendId::Rocm || w->placement.device.backend != BackendId::Rocm
            || a->device_id != w->device_id) return nullptr;
    auto* hooks = PyDict_GetItemString(PyTuple_GET_ITEM(rms_selector_state, 0), "_backend_hooks");
    static auto* call_key = PyUnicode_InternFromString("__call__");
    if (!hooks || (PyObject*)Py_TYPE(hooks) != PyTuple_GET_ITEM(state, 6)
            || Py_TYPE(hooks)->tp_getattro != PyModule_Type.tp_getattro
            || _PyType_Lookup(reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 7)), call_key)
                != PyTuple_GET_ITEM(state, 8)
            || !rocm_dispatch_bindings_match(PyTuple_GET_ITEM(state, 0))) return nullptr;
    auto* entries = PyTuple_GET_ITEM(state, 9);
    for (Py_ssize_t index = 0; index < PyTuple_GET_SIZE(entries); ++index) {
        auto* entry = PyTuple_GET_ITEM(entries, index);
        auto* owner = PyTuple_GET_ITEM(entry, 0);
        auto* key = PyTuple_GET_ITEM(entry, 1);
        auto* expected = PyTuple_GET_ITEM(entry, 2);
        if (PyDict_CheckExact(owner)) {
            if (PyDict_GetItem(owner, key) != expected) return nullptr;
        } else {
            PyObjHolder actual;
            actual.obj = PyObject_GetItem(owner, key);
            if (!actual.obj && PyErr_ExceptionMatches(PyExc_KeyError)) PyErr_Clear();
            if (actual.obj != expected) return nullptr;
        }
    }
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)
            || a != GET_RAW_PTR(VarHolder, x)->var
            || w != GET_RAW_PTR(VarHolder, weight)->var)
        return nullptr;
    // The live registry and hook owners still select the stock provider.
    // Reuse that provider's source but validate the plain, explicitly placed
    // BF16 operands natively; neither its Python predicate nor its wrapper
    // needs to inspect the same operands again.
    auto request = frontend_placement_request();
    if (request.explicit_backend && (request.device.backend != BackendId::Rocm
            || request.device.index != a->device_id)) return nullptr;
    const int rank = a->shape.size();
    const int64 width = rank ? a->shape[rank - 1] : 0;
    if (a->dtype() != ns_bfloat16 || width <= 0 || width > 8192 || a->num <= 0
            || a->num / width > INT_MAX || w->shape.size() != 1 || w->shape[0] != width
            || !a->is_contiguous() || !w->is_contiguous()) return nullptr;
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) return nullptr;
    if (!std::isfinite(epsilon) || epsilon <= 0) return nullptr;
#ifdef IS_ROCM
    if (eager_rms && a->mem_ptr && w->mem_ptr) {
        PyObjHolder direct;
        direct.obj = eager_rms(x, a, w, epsilon);
        if (!direct.obj || direct.obj != Py_None) return direct.release();
        if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)
                || a != GET_RAW_PTR(VarHolder, x)->var
                || w != GET_RAW_PTR(VarHolder, weight)->var)
            return nullptr;
    }
#endif
    auto key = std::make_tuple(width, epsilon, a->dtype().data, rank);
    auto it = rocm_rms_sources.find(key);
    if (it == rocm_rms_sources.end()) {
        int threads = 1;
        while (threads < std::min<int64>(width, 256)) threads *= 2;
        PyObjHolder text;
        text.obj = PyObject_CallFunction(PyTuple_GET_ITEM(state, 10), "LidOdO",
            (long long)width, threads, epsilon, Py_False, 0.0, Py_False);
        if (!text.obj) return nullptr;
        Py_ssize_t size;
        const char* source = PyUnicode_AsUTF8AndSize(text.obj, &size);
        if (!source) return nullptr;
        if (rocm_rms_sources.size() >= 128) rocm_rms_sources.clear();
        it = rocm_rms_sources.emplace(key, RmsSource{
            &code_source_token("#include <hip/hip_runtime.h>", string(source, size)),
            std::make_shared<CodeEntrySlot>()}).first;
        // Python source generation can re-enter the frontend. Do not retain
        // borrowed input Vars across it or use a kernel for changed operands.
        if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight)
                || a != GET_RAW_PTR(VarHolder, x)->var
                || w != GET_RAW_PTR(VarHolder, weight)->var
                || a->dtype() != ns_bfloat16 || w->dtype() != ns_bfloat16
                || a->shape.size() != rank || (rank ? a->shape[rank - 1] : 0) != width
                || w->shape.size() != 1 || w->shape[0] != width
                || !a->is_contiguous() || !w->is_contiguous())
            return nullptr;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_rocm_rms_code(a->shape, a->dtype(), {a, w},
        nullptr, it->second.token, {}, {}, "", it->second.entry, {}, "", {}, "", nullptr, nullptr)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

PyObject* rocm_torch_conv2d_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if (!rocm_conv_kernel || !runtime_flag_no_grad() || amp_reg
            || accelerator_backend_id() != BackendId::Rocm || !torch_conv2d_state
            || (PyObject*)Py_TYPE(module) != PyTuple_GET_ITEM(torch_conv2d_state, 0)
            || !torch_conv2d_bindings_match(module, dict, x))
        return nullptr;
    return rocm_conv_inference(module, dict, x, true);
}

PyObject* rocm_linear_module_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if (!rocm_linear_kernel || accelerator_backend_id() != BackendId::Rocm
            || !dict || !default_attribute_lookup(module)) return nullptr;
    auto* weight = stored_field(module, dict, interned(k_weight, "weight"));
    auto* bias = stored_field(module, dict, interned(k_bias, "bias"));
    if (!weight || !bias) return nullptr;
    Py_XINCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    Py_INCREF(bias);
    PyObjHolder bias_ref;
    bias_ref.obj = bias;
#ifdef IS_ROCM
    if (torch_functional && reinterpret_cast<PyObject*>(Py_TYPE(module)) == torch_linear_type) {
        static auto* name = PyUnicode_InternFromString("linear");
        // The ordinary module namespace stores a plain function. Re-read
        // that dictionary, not a cached answer, so monkeypatches are visible.
        auto* current = PyModule_CheckExact(torch_functional)
            ? PyDict_GetItem(PyModule_GetDict(torch_functional), name) : nullptr;
        if (current != torch_linear && current != torch_wrapped_linear) {
            GraphLockSuspend python_call;
            PyObjHolder callable;
            callable.obj = PyObject_GetAttr(torch_functional, name);
            return callable.obj ? PyObject_CallFunctionObjArgs(callable.obj, x, weight, bias, nullptr) : nullptr;
        }
    }
#endif
    return rocm_linear_inference(x, weight, bias);
}

PyObject* rocm_conv_module_inference(PyObject* module, PyObject* dict, PyObject* x) {
    return rocm_conv_inference(module, dict, x, false);
}

PyObject* rocm_norm_module_inference(PyObject* module, PyObject* dict, PyObject* x, bool group) {
    PyObject* provider = group ? rocm_group_kernel : rocm_layer_kernel;
    if (!provider || !runtime_flag_no_grad() || amp_reg || auto_mixed_precision_level
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
            || !x || !stored_attributes(module, dict, {"weight", "bias", "eps"})
            || !current_function(group ? "group_norm" : "layer_norm",
                                 group ? group_norm_function : layer_norm_function)) return nullptr;
    Py_INCREF(x);
    PyObjHolder x_ref;
    x_ref.obj = x;
    if (!is_ordinary_rocm_var(x)) return nullptr;
    PyObject* weight = PyDict_GetItemString(dict, "weight");
    PyObject* bias = PyDict_GetItemString(dict, "bias");
    PyObject* eps = PyDict_GetItemString(dict, "eps");
    if (!weight || !bias || !eps) return nullptr;
    Py_INCREF(weight);
    PyObjHolder weight_ref;
    weight_ref.obj = weight;
    Py_INCREF(bias);
    PyObjHolder bias_ref;
    bias_ref.obj = bias;
    Py_INCREF(eps);
    PyObjHolder eps_ref;
    eps_ref.obj = eps;
    if (!is_ordinary_rocm_var(weight) || !is_ordinary_rocm_var(bias) || !PyFloat_CheckExact(eps))
        return nullptr;
    if (GET_RAW_PTR(VarHolder, x)->var->num < 0
            || GET_RAW_PTR(VarHolder, weight)->var->num < 0
            || GET_RAW_PTR(VarHolder, bias)->var->num < 0) return nullptr;
    PyObject* extent;
    int64 size;
    if (group) {
        if (!rocm_group_build || !stored_attributes(module, dict, {"num_groups", "num_channels"}))
            return nullptr;
        extent = PyDict_GetItemString(dict, "num_groups");
        PyObject* channels = PyDict_GetItemString(dict, "num_channels");
        Var* a = GET_RAW_PTR(VarHolder, x)->var;
        if (!extent || !channels || !PyLong_CheckExact(extent) || !PyLong_CheckExact(channels)
                || a->shape.size() < 2 || a->shape[1] != PyLong_AsLongLong(channels)) return nullptr;
        size = PyLong_AsLongLong(extent);
    } else {
        if (!stored_attributes(module, dict, {"normalized_shape", "elementwise_affine"})
                || PyDict_GetItemString(dict, "elementwise_affine") != Py_True) return nullptr;
        extent = PyDict_GetItemString(dict, "normalized_shape");
        if (!extent || !PyTuple_CheckExact(extent) || PyTuple_GET_SIZE(extent) != 1) return nullptr;
        size = 1;
    }
    if (PyErr_Occurred()) return nullptr;
    PyObjHolder args;
    args.obj = PyTuple_Pack(5, x, extent, weight, bias, eps);
    if (!args.obj) return nullptr;
    PyObjHolder selected;
    selected.obj = kernel_select(
        group ? interned(k_group_norm, "nn.group_norm")
              : interned(k_layer_norm, "nn.layer_norm.inference"),
        args.obj, nullptr);
    if (!selected.obj || selected.obj != provider) return nullptr;
    if (!is_ordinary_rocm_var(x) || !is_ordinary_rocm_var(weight) || !is_ordinary_rocm_var(bias))
        return nullptr;
    double epsilon = PyFloat_AS_DOUBLE(eps);
    PyObject* result = build_rocm_norm(x, weight, bias, group ? "group" : "layer", size, epsilon, "");
    if (!result || !group) return result;
    PyObjHolder out;
    out.obj = result;
    if (!is_var(result) || !is_var(x) || !is_var(weight) || !is_var(bias)) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = GET_RAW_PTR(VarHolder, bias);
    const auto x_ver = xh->saved_storage_version();
    const auto w_ver = wh->saved_storage_version();
    const auto b_ver = bh->saved_storage_version();
    PyObjHolder stamped;
    stamped.obj = PyTuple_New(13);
    if (!stamped.obj) return nullptr;
    Py_INCREF(x);
    PyTuple_SET_ITEM(stamped.obj, 0, x);
    auto set_u64 = [&](Py_ssize_t idx, uint64 val) {
        PyObject* item = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(val));
        if (!item) return false;
        PyTuple_SET_ITEM(stamped.obj, idx, item);
        return true;
    };
    auto set_i64 = [&](Py_ssize_t idx, int64 val) {
        PyObject* item = PyLong_FromLongLong(static_cast<long long>(val));
        if (!item) return false;
        PyTuple_SET_ITEM(stamped.obj, idx, item);
        return true;
    };
    if (!set_i64(1, xh->var_ptr()) || !set_u64(2, x_ver[0]) || !set_u64(3, x_ver[1]) || !set_u64(4, x_ver[2])
            || !set_i64(5, wh->var_ptr()) || !set_u64(6, w_ver[0]) || !set_u64(7, w_ver[1]) || !set_u64(8, w_ver[2])
            || !set_i64(9, bh->var_ptr()) || !set_u64(10, b_ver[0]) || !set_u64(11, b_ver[1]) || !set_u64(12, b_ver[2]))
        return nullptr;
    PyObjHolder build;
    build.obj = PyObject_CallFunction(partial_type, "OOOOLd", rocm_group_build,
        stamped.obj, weight, bias, (long long)size, epsilon);
    if (!build.obj || !is_var(result)) return nullptr;
    PyObjHolder id;
    id.obj = PyLong_FromLongLong(GET_RAW_PTR(VarHolder, result)->var->id);
    if (!id.obj) return nullptr;
    PyObjHolder entry;
    entry.obj = PyTuple_Pack(2, id.obj, build.obj);
    if (!entry.obj || PyObject_SetAttr(result, interned(k_fuse_activation, "_fuse_activation"), entry.obj))
        return nullptr;
    Py_INCREF(result);
    return result;
}

PyObject* group_norm_rocm_build(PyObject* source, PyObject* weight, PyObject* bias,
                                int64 groups, double eps, const string& act) {
    if (act != "" && act != "silu") { Py_INCREF(Py_None); return Py_None; }
    const bool stamped_call = source && PyTuple_CheckExact(source) && PyTuple_GET_SIZE(source) == 13;
    PyObject* raw_source = stamped_call ? PyTuple_GET_ITEM(source, 0) : source;
    if (stamped_call) {
        if (amp_reg || auto_mixed_precision_level || !runtime_flag_no_grad()
                || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm
                || !rocm_norm_source || !raw_source || !weight || !bias) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        Py_INCREF(raw_source);
        PyObjHolder x_ref;
        x_ref.obj = raw_source;
        Py_INCREF(weight);
        PyObjHolder w_ref;
        w_ref.obj = weight;
        Py_INCREF(bias);
        PyObjHolder b_ref;
        b_ref.obj = bias;
        if (!is_ordinary_rocm_var(raw_source) || !is_ordinary_rocm_var(weight)
                || !is_ordinary_rocm_var(bias)) {
            if (PyErr_Occurred()) return nullptr;
            Py_INCREF(Py_None);
            return Py_None;
        }
        auto read_i64 = [&](Py_ssize_t idx, int64& out) {
            PyObject* item = PyTuple_GET_ITEM(source, idx);
            if (!PyLong_CheckExact(item)) return false;
            out = PyLong_AsLongLong(item);
            if (PyErr_Occurred()) { PyErr_Clear(); return false; }
            return true;
        };
        auto read_u64 = [&](Py_ssize_t idx, uint64& out) {
            PyObject* item = PyTuple_GET_ITEM(source, idx);
            if (!PyLong_CheckExact(item)) return false;
            out = PyLong_AsUnsignedLongLong(item);
            if (PyErr_Occurred()) { PyErr_Clear(); return false; }
            return true;
        };
        int64 x_ptr = 0, w_ptr = 0, b_ptr = 0;
        vector<uint64> x_exp(3), w_exp(3), b_exp(3);
        if (!read_i64(1, x_ptr) || !read_u64(2, x_exp[0]) || !read_u64(3, x_exp[1]) || !read_u64(4, x_exp[2])
                || !read_i64(5, w_ptr) || !read_u64(6, w_exp[0]) || !read_u64(7, w_exp[1]) || !read_u64(8, w_exp[2])
                || !read_i64(9, b_ptr) || !read_u64(10, b_exp[0]) || !read_u64(11, b_exp[1]) || !read_u64(12, b_exp[2])) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        auto stamps_match = [&]() {
            if (!is_var(raw_source) || !is_var(weight) || !is_var(bias)) return false;
            auto* xh = GET_RAW_PTR(VarHolder, raw_source);
            auto* wh = GET_RAW_PTR(VarHolder, weight);
            auto* bh = GET_RAW_PTR(VarHolder, bias);
            if (xh->var_ptr() != x_ptr || wh->var_ptr() != w_ptr || bh->var_ptr() != b_ptr)
                return false;
            return xh->saved_storage_version() == x_exp
                && wh->saved_storage_version() == w_exp
                && bh->saved_storage_version() == b_exp;
        };
        if (!stamps_match()) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        Var* x = GET_RAW_PTR(VarHolder, raw_source)->var;
        Var* w = GET_RAW_PTR(VarHolder, weight)->var;
        Var* b = GET_RAW_PTR(VarHolder, bias)->var;
        if ((x->dtype() != ns_float32 && x->dtype() != ns_float16 && x->dtype() != ns_bfloat16)
                || w->dtype() != x->dtype() || b->dtype() != x->dtype()
                || x->shape.size() < 2 || groups <= 0 || x->shape[1] <= 0 || x->shape[1] % groups
                || w->shape != NanoVector{x->shape[1]} || b->shape != NanoVector{x->shape[1]}
                || !x->is_contiguous() || !w->is_contiguous() || !b->is_contiguous()
                || x->device_id != w->device_id || x->device_id != b->device_id
                || !std::isfinite(eps) || eps <= 0) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        int64 width = x->shape[1] / groups;
        for (size_t i = 2; i < x->shape.size(); ++i) {
            if (x->shape[i] <= 0 || width > 1048576 / x->shape[i]) {
                Py_INCREF(Py_None);
                return Py_None;
            }
            width *= x->shape[i];
        }
        if (width > 1048576 || x->shape[0] <= 0 || x->shape[0] > INT_MAX / groups) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        PyObjHolder built;
        built.obj = build_rocm_norm(raw_source, weight, bias, "group", groups, eps, act);
        if (!built.obj) return nullptr;
        if (!stamps_match() || amp_reg || auto_mixed_precision_level || !runtime_flag_no_grad()) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        return built.release();
    }
    if (!is_var(raw_source) || !is_var(weight) || !is_var(bias) || !rocm_norm_source)
        throw std::invalid_argument("_group_norm_rocm_build needs three tensors and a bound ROCm provider");
    auto* xh = GET_RAW_PTR(VarHolder, raw_source);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = GET_RAW_PTR(VarHolder, bias);
    Var* x = xh->var;
    Var* w = wh->var;
    Var* b = bh->var;
    if ((x->dtype() != ns_float32 && x->dtype() != ns_float16 && x->dtype() != ns_bfloat16)
            || w->dtype() != x->dtype() || b->dtype() != x->dtype()
            || x->shape.size() < 2 || groups <= 0 || x->shape[1] <= 0 || x->shape[1] % groups
            || w->shape != NanoVector{x->shape[1]} || b->shape != NanoVector{x->shape[1]}
            || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("invalid ROCm group normalization inputs");
    int64 width = x->shape[1] / groups;
    for (size_t i = 2; i < x->shape.size(); ++i) {
        if (x->shape[i] <= 0 || width > 1048576 / x->shape[i])
            throw std::invalid_argument("unsupported ROCm group normalization width");
        width *= x->shape[i];
    }
    if (width > 1048576 || x->shape[0] > INT_MAX / groups)
        throw std::invalid_argument("unsupported ROCm group normalization shape");
    if (amp_reg || auto_mixed_precision_level || !runtime_flag_no_grad()
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Rocm) {
        Py_INCREF(Py_None);
        return Py_None;
    }
    return build_rocm_norm(raw_source, weight, bias, "group", groups, eps, act);
}

PyObject* rocm_linear_inference_forward(PyObject* x, PyObject* weight, PyObject* bias) {
    PyObject* out = rocm_linear_inference(x, weight, bias);
    if (out || PyErr_Occurred()) return out;
    Py_INCREF(Py_None);
    return Py_None;
}

PyObject* rocm_int8_matmul_forward(PyObject* x, PyObject* weight) {
    PyObject* out = rocm_int8_matmul_inference(x, weight);
    if (out || PyErr_Occurred()) return out;
    Py_INCREF(Py_None);
    return Py_None;
}

} // namespace jittor
