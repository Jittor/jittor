#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_module_call_hooks.h"
#include "bindings/pyjt/py_module_call_rocm.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_type_lifetime.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "ops/op_register.h"
#include "ops/composite/clone_op.h"
#include "core/var_holder.h"
#include "core/executor.h"
#include "runtime/float32_precision.h"
#include "runtime/device_state.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "runtime/async_exec.h"
#include "runtime/cuda_fast_ops.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, auto_graph_replay);
DECLARE_FLAG(int64, auto_graph_replay_bytes);
DECLARE_FLAG(int, keep_graph);

namespace {

PyObject* module_cls = nullptr;
PyObject* dispatch_call = nullptr;
PyObject* dispatch_module_call = nullptr;
PyObject* published = nullptr;
PyObject* pipeline = nullptr;
PyObject* device_context = nullptr;
PyObject* slow = nullptr;
PyObject* prefer_forward_fn = nullptr;
PyObject* standard_rms_norm = nullptr;
PyObject* rms_selector_state = nullptr;
thread_local bool parallel_linear_scope = false;
PyObject* rms_getattr_state = nullptr;
PyObject* linear_execute = nullptr;
PyObject* conv_execute = nullptr;
PyObject* conv1d_execute = nullptr;
PyObject* ct2d_forward_fn = nullptr;
PyObject* batch_norm_execute = nullptr;
PyObject* layer_norm_execute = nullptr;
PyObject* dropout_execute = nullptr;
PyObject* function_module_execute = nullptr;
PyObject* torch_activation_execute = nullptr;
PyObject* group_norm_execute = nullptr;
PyObject* bn_coefficients_key = nullptr;
PyObject* expected_input_ranks_key = nullptr;
PyObject* nn_namespace = nullptr;
PyObject* relu_function = nullptr;
PyObject* silu_function = nullptr;
PyObject* hardswish_function = nullptr;
PyObject* hardsigmoid_function = nullptr;
PyObject* residual_offers = nullptr;
PyObject* arg_policy_warned = nullptr;
PyObject* function_name_key = nullptr;
PyObject* fuse_activation_key = nullptr;
PyObject* empty_kwargs = nullptr;
PyObject* ordered_dict_type = nullptr;
PyObject* rms_training_name = nullptr;
PyObject* rms_inference_name = nullptr;
bool acl_possible = true;

// Keep fixed dictionary keys, never the values: hooks and module attributes
// may change between calls and must be read from the live dictionary.
PyObject* hook_keys[5] = {};
PyObject* fsdp_state_key = nullptr;
PyObject* auto_replay_key = nullptr;
PyObject* threshold_key = nullptr;
PyObject* call_depth_key = nullptr;
PyObject* call_depth_state_cached = nullptr;
unsigned int module_cls_depth_version = 0;
PyObject* call_depth_slot_key = nullptr;
PyObject* weight_key = nullptr;
PyObject* bias_key = nullptr;
PyObject* getattribute_key = nullptr;
PyObject* getattr_key = nullptr;
PyObject* forward_key = nullptr;
PyObject* execute_key = nullptr;

bool fast_module_call_bypass = false;
PyObject* fast_module_call_fallback = nullptr;
PyObject* py_int_zero = nullptr;
PyObject* py_int_one = nullptr;

PyObject* interned(PyObject*& slot, const char* text) {
    if (!slot) slot = PyUnicode_InternFromString(text);
    return slot;
}

PyObject* name_weight() { return interned(weight_key, "weight"); }
PyObject* name_bias() { return interned(bias_key, "bias"); }
PyObject* name_forward() { return interned(forward_key, "forward"); }
PyObject* name_execute() { return interned(execute_key, "execute"); }

enum class FastExecuteKind : uint8_t {
    None = 0, Linear, Conv, Conv1d, ConvTranspose2d,
    BatchNorm, LayerNorm, Dropout, FunctionModule, GroupNorm,
};

enum class FastActKind : uint8_t { None = 0, ReLU, SiLU, GELU, Hardswish, Hardsigmoid };

struct TypeInfo {
    PyObject* tensor_type = nullptr;
    PyObject* native_call = nullptr;
    bool frontend_dispatch = false;
    unsigned int dispatch_version = 0;
    bool prefer_forward = false;
    bool rms_named = false;
    FastExecuteKind fast_execute = FastExecuteKind::None;
    FastActKind fast_act = FastActKind::None;
    uint8_t bn_rank_mask = 0;
    bool torch_act = false;
    PyObject* cached_forward = nullptr;
    PyObject* act_name = nullptr;
    bool rms_plain_lookup = false;
    bool rms_no_class_options = false;
    unsigned int rms_lookup_version = 0;
    uint8_t gated_mlp_kind = 0;
    uint8_t gelu_module_kind = 0;
    uint8_t grn_module_kind = 0;
};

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

bool batch_norm_ranks(PyTypeObject* type, uint8_t& mask) {
    PyObject* key = interned(expected_input_ranks_key, "_expected_input_ranks");
    if (!key) { PyErr_Clear(); return false; }
    PyObject* ranks = _PyType_Lookup(type, key);
    if (!ranks || ranks == Py_None) return true;
    if (!PyTuple_CheckExact(ranks) || !PyTuple_GET_SIZE(ranks)) return false;
    uint8_t bits = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ranks); ++i) {
        PyObject* value = PyTuple_GET_ITEM(ranks, i);
        if (!PyLong_CheckExact(value)) return false;
        int overflow = 0;
        long rank = PyLong_AsLongAndOverflow(value, &overflow);
        if (overflow || rank < 0 || rank >= 8) return false;
        bits |= 1u << rank;
    }
    mask = bits;
    return true;
}

void refresh_frontend_dispatch(PyTypeObject* type, TypeInfo& info) {
    if (info.dispatch_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && info.dispatch_version == type->tp_version_tag) return;
    PyObject* raw_dispatch = PyObject_GetAttrString((PyObject*)type, "_dispatch_call");
    if (!raw_dispatch) PyErr_Clear();
    PyObjHolder own_dispatch;
    own_dispatch.obj = raw_dispatch;
    info.frontend_dispatch = own_dispatch.obj && own_dispatch.obj == dispatch_call;
    info.cached_forward = info.prefer_forward ? _PyType_Lookup(type, name_forward()) : nullptr;
    PyObject* execute = _PyType_Lookup(type, name_execute());
    info.fast_execute = FastExecuteKind::None;
    info.bn_rank_mask = 0;
    info.fast_act = FastActKind::None;
    info.torch_act = execute && execute == torch_activation_execute;
    info.act_name = nullptr;
    info.gated_mlp_kind = 0;
    info.gelu_module_kind = 0;
    info.grn_module_kind = 0;
    if (execute) {
        if (execute == linear_execute) info.fast_execute = FastExecuteKind::Linear;
        else if (execute == conv_execute) info.fast_execute = FastExecuteKind::Conv;
        else if (conv1d_execute && execute == conv1d_execute) info.fast_execute = FastExecuteKind::Conv1d;
        else if (ct2d_forward_fn && execute == ct2d_forward_fn) info.fast_execute = FastExecuteKind::ConvTranspose2d;
        else if (execute == batch_norm_execute) {
            if (batch_norm_ranks(type, info.bn_rank_mask))
                info.fast_execute = FastExecuteKind::BatchNorm;
        }
        else if (execute == layer_norm_execute) info.fast_execute = FastExecuteKind::LayerNorm;
        else if (execute == dropout_execute) info.fast_execute = FastExecuteKind::Dropout;
        else if (execute == function_module_execute || info.torch_act) {
            info.fast_execute = FastExecuteKind::FunctionModule;
            if (!function_name_key) function_name_key = PyUnicode_InternFromString("_function_name");
            PyObject* aname = _PyType_Lookup(type, function_name_key);
            if (aname && PyUnicode_Check(aname)) {
                info.act_name = aname;
                if (PyUnicode_CompareWithASCIIString(aname, "relu") == 0) info.fast_act = FastActKind::ReLU;
                else if (PyUnicode_CompareWithASCIIString(aname, "silu") == 0) info.fast_act = FastActKind::SiLU;
                else if (PyUnicode_CompareWithASCIIString(aname, "gelu") == 0) info.fast_act = FastActKind::GELU;
                else if (PyUnicode_CompareWithASCIIString(aname, "hardswish") == 0) info.fast_act = FastActKind::Hardswish;
                else if (PyUnicode_CompareWithASCIIString(aname, "hardsigmoid") == 0) info.fast_act = FastActKind::Hardsigmoid;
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

inline bool is_var(PyObject* value) {
    return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

PyObject* wrap_like_input(PyObject* x, VarPtr&& value) {
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    return to_py_object<VarHolder*>(new VarHolder(move(value)));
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
    return PyDict_GetItem(dict, interned(fsdp_state_key, "_fsdp_state")) != nullptr;
}

inline PyObject* lookup_cached_depth_state() {
    if (call_depth_state_cached && module_cls_depth_version && PyType_Check(module_cls)
            && PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG)
            && ((PyTypeObject*)module_cls)->tp_version_tag == module_cls_depth_version)
        return call_depth_state_cached;
    if (!PyType_Check(module_cls)) return nullptr;
    PyObject* depth_borrowed = _PyType_Lookup(
        (PyTypeObject*)module_cls, interned(call_depth_key, "_call_depth"));
    if (depth_borrowed && depth_borrowed == call_depth_state_cached
            && PyType_HasFeature((PyTypeObject*)module_cls, Py_TPFLAGS_VALID_VERSION_TAG))
        module_cls_depth_version = ((PyTypeObject*)module_cls)->tp_version_tag;
    return depth_borrowed;
}

PyObject* first_var(PyObject* args, PyObject* kwargs) {
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* value = PyTuple_GET_ITEM(args, i);
        if (is_var(value)) return value;
    }
    if (kwargs) {
        PyObject *key, *value;
        Py_ssize_t pos = 0;
        while (PyDict_Next(kwargs, &pos, &key, &value))
            if (is_var(value)) return value;
    }
    return nullptr;
}

inline PyObject* first_var_vec(PyObject* const* args, Py_ssize_t n) {
    for (Py_ssize_t i = 0; i < n; ++i)
        if (is_var(args[i])) return args[i];
    return nullptr;
}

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

inline bool shortcut_impl(PyObject* module, const TypeInfo& info,
                          PyObject* const* args, Py_ssize_t n,
                          bool allow_depth_zero,
                          bool& is_depth_zero, PyObject*& depth_holder_out) {
    is_depth_zero = false;
    depth_holder_out = nullptr;
    if (!info.frontend_dispatch) return false;
    PyObject** dict_ptr = _PyObject_GetDictPtr(module);
    PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
    if (!dict || dict_has_hooks_or_fsdp(dict)) return false;
    PyObject* depth_borrowed = lookup_cached_depth_state();
    if (depth_borrowed && depth_borrowed == call_depth_state_cached) {
        PyObject* raw_d = PyObject_GetAttr(
            depth_borrowed, interned(call_depth_slot_key, "depth"));
        if (!raw_d) { PyErr_Clear(); return false; }
        int nz = PyObject_IsTrue(raw_d);
        Py_DECREF(raw_d);
        if (nz < 0) { PyErr_Clear(); return false; }
        if (nz == 0) {
            if (!allow_depth_zero) return false;
            if (auto_graph_replay) {
                if (PyDict_GetItem(dict, interned(auto_replay_key, "_auto_graph_replay")))
                    return false;
                if (runtime_flag_no_grad()) {
                    const int64 limit = auto_graph_replay_bytes;
                    bool exceeds_limit = (n > 0 && limit >= 0);
                    int64 total_bytes = 0;
                    for (Py_ssize_t i = 0; i < n && exceeds_limit; ++i) {
                        if (!is_var(args[i])) { exceeds_limit = false; break; }
                        Var* av = GET_RAW_PTR(VarHolder, args[i])->var;
                        if (!av || av->is_meta || av->size < 0) { exceeds_limit = false; break; }
                        if (av->size > limit - total_bytes) { total_bytes = limit + 1; break; }
                        total_bytes += av->size;
                    }
                    if (!(exceeds_limit && total_bytes > limit)) return false;
                }
            }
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
    if (PySet_Contains(published, id.obj) <= 0) { PyErr_Clear(); return false; }
    PyObject* threshold = PyDict_GetItem(pipeline, interned(threshold_key, "threshold"));
    return threshold && PyLong_Check(threshold) && PyLong_AsLong(threshold) <= 0;
}

PyObject* call_with(PyObject* fn, PyObject* module, PyObject* args, PyObject* kwargs) {
    Py_ssize_t n = PyTuple_GET_SIZE(args);
#if PY_VERSION_HEX >= 0x03090000
    PyObject* local[8];
    vector<PyObject*> large;
    PyObject** values = local;
    if (n + 1 > 8) { large.resize(n + 1); values = large.data(); }
    values[0] = module;
    for (Py_ssize_t i = 0; i < n; ++i) values[i + 1] = PyTuple_GET_ITEM(args, i);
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
    GraphLockSuspend python_call;
    return PyObject_Call(fn, full.obj, kwargs);
#endif
}

inline PyObject* call_with_vec(PyObject* fn, PyObject* module,
                               PyObject* const* args, Py_ssize_t n) {
    PyObject* local[9];
    vector<PyObject*> large;
    PyObject** values = local;
    if (n + 1 > 9) { large.resize(n + 1); values = large.data(); }
    values[0] = module;
    for (Py_ssize_t i = 0; i < n; ++i) values[i + 1] = args[i];
    GraphLockSuspend python_call;
    return PyObject_Vectorcall(fn, values, static_cast<size_t>(n + 1), nullptr);
}

// An inference `nn.BatchNorm2d` over a channels-last view using cached scale/shift.
PyObject* batch_norm_eval_channels_last(PyObject* dict, PyObject* x, uint8_t rank_mask) {
    if (!bn_coefficients_key || !dict || !is_var(x) || acl_possible) return nullptr;
    static PyObject* train_key = nullptr;
    PyObject* key_train = interned(train_key, "is_train");
    if (!key_train || PyDict_GetItem(dict, key_train) != Py_False) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    const auto ndim = a->shape.size();
    if ((rank_mask && (ndim >= 8 || !(rank_mask & (1u << ndim)))) || ndim != 4 || a->is_contiguous())
        return nullptr;
    static PyObject* conv_affine_key = nullptr;
    PyObject* affine = interned(conv_affine_key, "_jt_conv_affine");
    if (!affine) return nullptr;
    PyObject** xdict = _PyObject_GetDictPtr(x);
    if (xdict && *xdict && PyDict_GetItem(*xdict, affine)) return nullptr;
    PyObject* weight = name_weight();
    PyObject* bias = name_bias();
    if (!weight || !bias) return nullptr;
    PyObject* names[4] = {PyDict_GetItem(dict, weight), PyDict_GetItem(dict, bias),
                          PyDict_GetItemString(dict, "running_mean"),
                          PyDict_GetItemString(dict, "running_var")};
    for (auto* v : names) if (!v || !is_var(v)) return nullptr;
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

// Try a direct `_fuse_activation` offer on `x`.
// Returns:
//   - new reference to the fused result when the offer accepted `name`,
//   - borrowed-style new ref to `Py_None` when no offer exists or it declined,
//   - `nullptr` on a Python exception or malformed offer entry (bail to Python).
PyObject* try_direct_fuse_activation(PyObject* x, Var* v, PyObject* name, PyObject* function) {
    if (!nn_namespace || !function) return nullptr;
    PyObject* current = PyObject_GetAttr(nn_namespace, name);
    Py_XDECREF(current);
    if (current != function) { PyErr_Clear(); return nullptr; }
    if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
    PyObject** xdict = _PyObject_GetDictPtr(x);
    PyObject* entry = xdict && *xdict ? PyDict_GetItem(*xdict, fuse_activation_key) : nullptr;
    if (!entry) {
        Py_RETURN_NONE;
    }
    if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 2
            || !PyLong_Check(PyTuple_GET_ITEM(entry, 0)))
        return nullptr;
    PyObjHolder id_hold(PyTuple_GET_ITEM(entry, 0));
    Py_INCREF(id_hold.obj);
    long long id = PyLong_AsLongLong(id_hold.obj);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    if (id != (long long)v->id || v->is_finished()) {
        Py_RETURN_NONE;
    }
    PyObjHolder build(PyTuple_GET_ITEM(entry, 1));
    Py_INCREF(build.obj);
    PyObject* fused = PyObject_CallOneArg(build.obj, name);
    if (!fused) return nullptr;
    if (fused != Py_None && residual_offers) {
        if (PyDict_DelItem(residual_offers, id_hold.obj) < 0)
            PyErr_Clear();
    }
    return fused;
}

PyObject* build_activation(FastActKind kind, PyObject* name, PyObject* dict, PyObject* x) {
    if (!nn_namespace || !residual_offers || !arg_policy_warned || !is_var(x)
            || kind == FastActKind::None || !name) return nullptr;
    const bool relu = kind == FastActKind::ReLU;
    const bool gelu = kind == FastActKind::GELU;
    static PyObject* args_key = nullptr;
    static PyObject* kw_key = nullptr;
    static PyObject* inplace_key = nullptr;
    PyObject* extra = dict ? PyDict_GetItem(dict, interned(args_key, "args")) : nullptr;
    PyObject* kw = dict ? PyDict_GetItem(dict, interned(kw_key, "kw")) : nullptr;
    if (dict && (!extra || !PyTuple_Check(extra) || PyTuple_GET_SIZE(extra)
            || !kw || !PyDict_Check(kw))) return nullptr;
    if (gelu) {
        const auto& hooks = cuda_module_call_hooks();
        return hooks.build_gelu_activation ? hooks.build_gelu_activation(name, kw, x) : nullptr;
    }
    PyObject* function = nullptr;
    switch (kind) {
        case FastActKind::ReLU: function = relu_function; break;
        case FastActKind::SiLU: function = silu_function; break;
        case FastActKind::Hardswish: function = hardswish_function; break;
        case FastActKind::Hardsigmoid: function = hardsigmoid_function; break;
        default: break;
    }
    if (!function) return nullptr;
    PyObject* inplace = kw ? PyDict_GetItem(kw, interned(inplace_key, "inplace")) : nullptr;
    if (kw && PyDict_GET_SIZE(kw) != (inplace ? 1 : 0)) return nullptr;
    bool inplace_on = false;
    if (inplace) {
        int on = PyObject_IsTrue(inplace);
        if (on < 0) { PyErr_Clear(); return nullptr; }
        inplace_on = (on != 0);
        if (on) {
            static PyObject* relu_key = Py_BuildValue("(ss)", "jittor.nn.relu", "inplace");
            static PyObject* silu_key = Py_BuildValue("(ss)", "jittor.nn.silu", "inplace");
            static PyObject* hardswish_key = Py_BuildValue("(ss)", "jittor.nn.hardswish", "inplace");
            static PyObject* hardsigmoid_key = Py_BuildValue("(ss)", "jittor.nn.hardsigmoid", "inplace");
            PyObject* warn_key = nullptr;
            switch (kind) {
                case FastActKind::ReLU: warn_key = relu_key; break;
                case FastActKind::SiLU: warn_key = silu_key; break;
                case FastActKind::Hardswish: warn_key = hardswish_key; break;
                case FastActKind::Hardsigmoid: warn_key = hardsigmoid_key; break;
                default: break;
            }
            if (!warn_key || PySet_Contains(arg_policy_warned, warn_key) != 1) {
                PyErr_Clear();
                return nullptr;
            }
        }
    }
    Var* v = GET_RAW_PTR(VarHolder, x)->var;
    PyObject* direct = try_direct_fuse_activation(x, v, name, function);
    if (!direct || direct != Py_None) return direct;
    Py_DECREF(direct);
    if (PyDict_GET_SIZE(residual_offers))
        return dict ? nullptr : PyObject_CallOneArg(function, x);
    if (relu) {
        if (kernel_op_registered("nn.relu"))
            return dict ? nullptr : PyObject_CallOneArg(function, x);
        if (!inplace_on && runtime_flag_no_grad() && !amp_reg && !keep_graph && !v->is_finished()) {
            PyObject* epilogue = compat_fast_detail::try_build_lt_linear_epilogue_consumer(
                x, "relu", static_cast<int>(FastUnaryOp::Relu), nullptr);
            if (epilogue || PyErr_Occurred()) return epilogue;
        }
        static auto make_unary_mc = op_constructor<VarPtr, Var*, NanoString>("unary");
        return wrap_like_input(x, make_unary_mc(v, ns_relu));
    }
    const auto& hooks = cuda_module_call_hooks();
    if (kind == FastActKind::Hardswish || kind == FastActKind::Hardsigmoid) {
        if (hooks.try_fast_hard_act) {
            PyObject* fast = hooks.try_fast_hard_act(x, kind == FastActKind::Hardswish);
            if (fast || PyErr_Occurred()) return fast;
        }
        return dict ? nullptr : PyObject_CallOneArg(function, x);
    }
    if (hooks.try_fast_silu) {
        PyObject* fast = hooks.try_fast_silu(x);
        if (fast || PyErr_Occurred()) return fast;
    }
    if (!dict) return PyObject_CallOneArg(function, x);
    if (kernel_op_registered("nn.silu")) return nullptr;
    static auto make_unary_mc = op_constructor<VarPtr, Var*, NanoString>("unary");
    if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) return nullptr;
    if (!v->dtype().is_float() || kernel_op_registered("tensor.sigmoid")) return nullptr;
    PyObjHolder gate(wrap_like_input(x, make_unary_mc(v, ns_sigmoid)));
    PyObject* out = fast_binary(x, gate.obj, 4);
    if (out != Py_None) return out;
    Py_DECREF(out);
    return PyNumber_Multiply(x, gate.obj);
}

bool private_activation_input(VarHolder* target) {
    Var* v = target->var;
    if (target->view || target->views || v->holder != target
            || target->var_holder_next != target || target->var_holder_prev != target
            || !v->_outputs.empty() || v->grad_hook || graph_capture_active()
            || state_capture_active() || (runtime_flag_no_grad() && target->get_requires_grad()))
        return false;
    if (v->autograd_alias) {
        if (v->autograd_alias->version.use_count() != 1 || v->autograd_alias->source)
            return false;
        long alias_owners = 1;
        // Prior in-place ops on this same private holder (e.g. `x += shortcut;
        // x = relu_(x)`) transfer `autograd_alias` from an unheld, single-
        // consumer input Var to the replacement Var. Count those private chain
        // predecessors so residual `+=` + `relu_` stays on the fast path and
        // preserves producer fusion offers (such as BN + Add + ReLU).
        for (Var* cur = v; cur && alias_owners < v->autograd_alias.use_count(); ) {
            Op* cur_op = cur->input();
            if (!cur_op || !(cur_op->is_op(op_ids::binary()) || cur_op->is_op(op_ids::unary())))
                break;
            Var* prev = nullptr;
            for (Var* in : cur_op->inputs()) {
                if (in && in->autograd_alias == v->autograd_alias) {
                    if (prev || in->holder || in->mem_ptr || in->is_finished()
                            || in->grad_hook || in->_outputs.size() != 1
                            || in->outputs().front() != cur_op)
                        return false;
                    auto prev_tok = in->peek_storage_version();
                    if (prev_tok) {
                        if (prev_tok->externally_visible.load(std::memory_order_relaxed))
                            return false;
                        uint32_t tok_owners = 1;
                        for (const auto& saved : cur_op->saved_storage_versions)
                            if (saved.token == prev_tok) ++tok_owners;
                        for (Var* p = in; p; p = p->share_src) {
                            if (p->peek_storage_version() == prev_tok) ++tok_owners;
                            if (Op* p_op = p->input()) {
                                for (const auto& saved : p_op->saved_storage_versions)
                                    if (saved.token == prev_tok) ++tok_owners;
                            }
                        }
                        if (prev_tok.use_count() != tok_owners)
                            return false;
                    }
                    prev = in;
                }
            }
            if (!prev) break;
            ++alias_owners;
            cur = prev;
        }
        if (v->autograd_alias.use_count() != alias_owners)
            return false;
    }
    if (!v->input() || v->liveness.forward.count() !=
            1 + (!v->input()->is_stop_grad() && v->input()->liveness.forward.active()))
        return false;
    auto token = v->peek_storage_version();
    if (token && token->externally_visible.load(std::memory_order_relaxed)) return false;
    uint32_t owners = 1;
    if (!v->is_contiguous()) {
        const auto& st = v->storage_strides;
        if (v->shape.size() != 4 || st.size() != 4 || st[1] != 1 || st[3] != v->shape[1]
                || st[2] != st[3] * v->shape[3] || st[0] != st[2] * v->shape[2]) return false;
    }
    for (Var* a = v; ; a = a->share_src) {
        Op* op = a->input();
        if (!op || a->mem_ptr || a->is_finished() || a->share_next || a->capture_owners
                || a->storage_offset_bytes || a->flag(VarFlags::_kept)
                || a->flag(VarFlags::_execution_failed)) return false;
        if (token) {
            if (a != v && a->peek_storage_version() != token) return false;
            ++owners;
            for (const auto& saved : op->saved_storage_versions)
                if (saved.token == token) ++owners;
        }
        Var* base = a->share_src;
        if (!base) return a->is_contiguous() && !op->is_storage_view()
            && (!token || token.use_count() == owners);
        if (!token || !(op->is_op(op_ids::transpose()) || op->is_op(op_ids::binary())
                || op->is_op(op_ids::unary()) || dynamic_cast<TapeOp*>(op))) return false;
        if (base->holder || base->num != a->num || base->_outputs.size() != 1
                || base->outputs().front() != op) return false;
    }
}

PyObject* torch_activation_result(FastActKind kind, PyObject* name, PyObject* x, bool inplace) {
    if (!is_var(x) || torch_dispatch_mode_active
            || !compat_fast_detail::is_plain_frontend_var(x)
            || compat_fast_detail::has_blocking_torch_wrapper_state(x)
            || saved_tensors_hooks_active_count.load(std::memory_order_relaxed)) return nullptr;
    const bool relu = kind == FastActKind::ReLU;
    const bool hard_act = kind == FastActKind::Hardswish || kind == FastActKind::Hardsigmoid;
    if (!relu && kind != FastActKind::SiLU && !hard_act) return nullptr;
    PyTensorFrontendScope frontend(x, nullptr, 0, false);
    GraphEntryScope entry{true};
    auto* target = GET_RAW_PTR(VarHolder, x);
    auto* v = target->var;
    auto dtype = v->dtype();
    if (v->is_meta || target->has_conj_in_view() || dtype.is_bool()
            || !(dtype.is_float() || (relu && dtype.is_int()))) return nullptr;
    if (inplace && kind == FastActKind::Hardsigmoid
            && !runtime_flag_no_grad() && target->get_requires_grad())
        return nullptr;
    if (inplace) {
        PyObject** attrs = _PyObject_GetDictPtr(x);
        if (attrs && *attrs && (PyDict_GetItemString(*attrs, "_torch_unsafe_view_owner")
                || PyDict_GetItemString(*attrs, "_jt_widen_f64_src"))) return nullptr;
        if (!private_activation_input(target)) return nullptr;
        target->check_inplace_autograd();
    }
    static auto make_clone = op_constructor<VarPtr, Var*>("clone");
    PyObjHolder out;
    const bool need_input_clone = inplace && target->get_requires_grad()
        && (!relu || kernel_op_registered("nn.relu"));
    if (need_input_clone && (relu || kind == FastActKind::Hardswish)) {
        // A producer (such as training BatchNormCUDA or an explicit
        // `offer_activation` hook) may advertise a fused activation offer on
        // `x`. Try it before cloning `x` for the unfused/custom inplace
        // backward path; offers key on `v->id` and fused ops recompute from
        // the producer's inputs rather than saving `v`.
        PyObject* direct = try_direct_fuse_activation(
            x, v, name, relu ? relu_function : hardswish_function);
        if (!direct) return nullptr;
        if (direct != Py_None) {
            out.obj = direct;
        } else {
            Py_DECREF(direct);
        }
    }
    PyObjHolder original;
    if (!out.obj) {
        if (need_input_clone) {
            auto alias = make_clone(v);
            auto* clone = dynamic_cast<CloneOp*>(alias->input());
            if (!clone) return nullptr;
            clone->preserve_storage_version = true;
            alias->set_storage_version(StorageVersionPtr::make(alias->id));
            original.obj = wrap_like_input(x, move(alias));
            if (!original.obj) return nullptr;
        }
        out.obj = build_activation(kind, name, nullptr, original.obj ? original.obj : x);
    }
    if (!out.obj || !is_var(out.obj)) return nullptr;
    auto* result = GET_RAW_PTR(VarHolder, out.obj);
    if (result->var == v || target->var != v || result->var->dtype() != dtype
            || result->var->shape != v->shape) return nullptr;
    PyObjHolder guarded;
    if (relu && !runtime_flag_no_grad() && target->get_requires_grad()
            && result->var->input() && !result->var->input()->is_op(op_ids::unary())
            && strcmp(result->var->input()->name(), "mapped_relu") != 0) {
        auto alias = make_clone(result->var);
        auto* clone = dynamic_cast<CloneOp*>(alias->input());
        if (!clone) return nullptr;
        clone->guard_output_version = true;
        guarded.obj = wrap_like_input(x, move(alias));
        if (!guarded.obj) return nullptr;
        result = GET_RAW_PTR(VarHolder, guarded.obj);
    }
    if (inplace) target->_update(result);
    PyObject* ret = inplace ? x : (guarded.obj ? guarded.obj : out.obj);
    Py_INCREF(ret);
    return ret;
}

PyObject* activation_module(const TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!dict) return nullptr;
    if (!info.torch_act) return build_activation(info.fast_act, info.act_name, dict, x);
    static PyObject* key = nullptr;
    PyObject* flag = PyDict_GetItem(dict, interned(key, "inplace"));
    if (!flag || !PyBool_Check(flag) || PyDict_GetItem(dict, function_name_key)) return nullptr;
    return torch_activation_result(info.fast_act, info.act_name, x, flag == Py_True);
}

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
    static PyObject *k_std = nullptr, *k_acl = nullptr, *k_hooks = nullptr, *k_tr = nullptr;
    static PyObject *k_inf = nullptr, *k_sel = nullptr, *k_ctx = nullptr, *k_nat = nullptr;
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

PyObject* rms_norm_registered_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if ((!acl_possible && runtime_flag_use_cuda()
             && accelerator_backend_id() != BackendId::Rocm)
            || !runtime_flag_no_grad() || !dict || !is_var(x)
            || !rms_selector_unchanged()) return nullptr;
    PyObjHolder weight_name(PyUnicode_FromString("weight"));
    PyObjHolder epsilon_name(PyUnicode_FromString("variance_epsilon"));
    if (_PyType_Lookup(Py_TYPE(module), weight_name.obj)
            || _PyType_Lookup(Py_TYPE(module), epsilon_name.obj)) return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* eps = PyDict_GetItemString(dict, "variance_epsilon");
    if (!weight || !is_var(weight) || !eps || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    NanoString dt = GET_RAW_PTR(VarHolder, x)->var->dtype();
    if (dt != GET_RAW_PTR(VarHolder, weight)->var->dtype()
            || (dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float32))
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

PyObject* rms_norm_inference(PyObject* module, TypeInfo& info, PyObject* dict, PyObject* x) {
    if (!dict || !is_var(x)) return nullptr;
    static PyObject* option_keys[4]{};
    const char* names[] = {"has_weight", "pass_weight", "variance_size_override", "forward_native"};
    PyTypeObject* type = Py_TYPE(module);
    if (!(info.rms_lookup_version && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && info.rms_lookup_version == type->tp_version_tag)) {
        bool plain_lookup = false;
        if (rms_getattr_state) {
            auto* owner = PyTuple_GET_ITEM(rms_getattr_state, 0);
            auto* shim_getattr = PyTuple_GET_ITEM(rms_getattr_state, 1);
            auto* native_getattr = PyTuple_GET_ITEM(rms_getattr_state, 3);
            auto* getattribute = interned(getattribute_key, "__getattribute__");
            static PyObject *k_obj = nullptr, *k_orig_ga = nullptr, *k_hook_tbl = nullptr;
            plain_lookup = _PyType_Lookup(type, getattribute) == _PyType_Lookup(&PyBaseObject_Type, getattribute)
                && _PyType_Lookup(type, interned(getattr_key, "__getattr__")) == shim_getattr
                && PyFunction_GET_CODE(shim_getattr) == PyTuple_GET_ITEM(rms_getattr_state, 2)
                && PyFunction_GET_CODE(native_getattr) == PyTuple_GET_ITEM(rms_getattr_state, 4)
                && !PyDict_GetItem(PyFunction_GET_GLOBALS(native_getattr), interned(k_obj, "object"))
                && PyDict_GetItem(owner, interned(k_orig_ga, "_ORIG_MODULE_GETATTR")) == native_getattr
                && PyDict_GetItem(owner, interned(k_hook_tbl, "_TORCH_HOOK_TABLES")) == PyTuple_GET_ITEM(rms_getattr_state, 5);
        }
        bool no_class_options = plain_lookup;
        for (int i = 0; i < 4 && no_class_options; ++i) {
            auto* key = interned(option_keys[i], names[i]);
            if (!key || _PyType_Lookup(type, key)) no_class_options = false;
        }
        info.rms_plain_lookup = plain_lookup;
        info.rms_no_class_options = no_class_options;
        info.rms_lookup_version = PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            ? type->tp_version_tag : 0;
    }
    auto option_blocks = [](int i, PyObject* opt) {
        return (i < 2 && opt == Py_False)
            || (i == 2 && opt != Py_None)
            || (i == 3 && PyCallable_Check(opt));
    };
    for (int i = 0; i < 4; ++i) {
        auto* key = interned(option_keys[i], names[i]);
        if (!key) return nullptr;
        if (info.rms_no_class_options) {
            PyObject* opt = PyDict_GetItem(dict, key);
            if (opt && option_blocks(i, opt)) return nullptr;
        } else {
            PyObjHolder option;
            if (info.rms_plain_lookup && !_PyType_Lookup(type, key)) {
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
            if (option_blocks(i, option.obj)) return nullptr;
        }
    }
    if (accelerator_backend_id() == BackendId::Rocm
            && GET_RAW_PTR(VarHolder, x)->var->dtype() == ns_bfloat16) {
        if (!rms_selector_unchanged()) return nullptr;
        return rocm_bfloat16_rms_inference(module, dict, x, rms_selector_state, acl_possible);
    }
    PyObject* registered = rms_norm_registered_inference(module, dict, x);
    if (registered || PyErr_Occurred()) return registered;
    if (acl_possible) return nullptr;
    const auto& hooks = cuda_module_call_hooks();
    return hooks.rms_norm_inference ? hooks.rms_norm_inference(dict, x) : nullptr;
}

inline PyObject* current_standard_rms_norm() {
    PyObject* standard = standard_rms_norm;
    if (rms_selector_state) {
        PyObject* current = PyDict_GetItemString(
            PyTuple_GET_ITEM(rms_selector_state, 0), "_standard_rms_norm");
        if (current) standard = current;
    }
    return standard;
}

inline void maybe_record_gated_mlp_discovery_if_needed(PyObject* module, PyObject* x) {
    const auto& hooks = cuda_module_call_hooks();
    if (!hooks.maybe_record_gated_mlp_discovery || !parallel_linear_scope) return;
    TypeInfo& info = info_of(Py_TYPE(module));
    if (!info.prefer_forward || info.gated_mlp_kind == 1) return;
    hooks.maybe_record_gated_mlp_discovery(module, x, &info.gated_mlp_kind);
}

inline PyObject* dispatch_single_arg_fast(PyObject* module, TypeInfo& info,
                                          PyObject*& dict, PyObject* x,
                                          bool& handled, bool& need_dispatch_module_call) {
    handled = false;
    need_dispatch_module_call = false;
    const auto& hooks = cuda_module_call_hooks();
    PyObject* fast = rocm_torch_conv2d_inference(module, dict, x);
    if (fast || PyErr_Occurred()) { handled = true; return fast; }
    if (info.fast_execute == FastExecuteKind::ConvTranspose2d
            && (!info.prefer_forward || info.cached_forward == ct2d_forward_fn)
            && !(dict && (PyDict_GetItem(dict, name_execute()) || PyDict_GetItem(dict, name_forward())))) {
        if (hooks.conv_transpose2d_inference) {
            PyObject* ct2d_out = hooks.conv_transpose2d_inference(module, dict, x);
            if (ct2d_out || PyErr_Occurred()) { handled = true; return ct2d_out; }
        }
        PyObject** dict_ptr = _PyObject_GetDictPtr(module);
        dict = dict_ptr ? *dict_ptr : nullptr;
    }
    if (info.prefer_forward) {
        if (hooks.fused_gelu_module_inference) {
            PyObject* gelu_out = hooks.fused_gelu_module_inference(module, dict, x, &info.gelu_module_kind);
            if (gelu_out || PyErr_Occurred()) { handled = true; return gelu_out; }
        }
        if (hooks.grn_module_inference) {
            PyObject* grn_out = hooks.grn_module_inference(module, dict, x, &info.grn_module_kind);
            if (grn_out || PyErr_Occurred()) { handled = true; return grn_out; }
        }
        if (hooks.gated_mlp_inference) {
            PyObject* mlp_out = hooks.gated_mlp_inference(module, dict, x, &info.gated_mlp_kind);
            if (mlp_out || PyErr_Occurred()) { handled = true; return mlp_out; }
        }
        if (info.cached_forward) return nullptr;
    }
    if (info.fast_execute == FastExecuteKind::None || (dict && PyDict_GetItem(dict, name_execute())))
        return nullptr;
    switch (info.fast_execute) {
        case FastExecuteKind::Linear:
            if (torch_dispatch_mode_active) { need_dispatch_module_call = true; return nullptr; }
            if (is_var(x) && hooks.maybe_fuse_post_norm_residual) {
                hooks.maybe_fuse_post_norm_residual(x);
                if (PyErr_Occurred()) { handled = true; return nullptr; }
            }
            if (!parallel_linear_scope) {
                fast = acl_linear_module_fast(dict, x);
                if (fast || PyErr_Occurred()) { handled = true; return fast; }
                fast = rocm_linear_module_inference(module, dict, x);
                if (fast || PyErr_Occurred()) { handled = true; return fast; }
                if (hooks.linear_module_product)
                    fast = hooks.linear_module_product(module, x);
                if (!fast && !PyErr_Occurred() && torch_dispatch_mode_active) {
                    need_dispatch_module_call = true;
                    return nullptr;
                }
            }
            break;
        case FastExecuteKind::Conv:
            fast = acl_conv2d_module_fast(dict, x);
            if (!fast && !PyErr_Occurred()) fast = rocm_conv_module_inference(module, dict, x);
            if (!fast && !PyErr_Occurred() && hooks.conv2d_inference)
                fast = hooks.conv2d_inference(module, dict, x);
            if (!fast && !PyErr_Occurred() && hooks.conv2d_training)
                fast = hooks.conv2d_training(module, dict, x);
            break;
        case FastExecuteKind::Conv1d:
            if (hooks.conv1d_dispatch) fast = hooks.conv1d_dispatch(module, dict, x);
            break;
        case FastExecuteKind::BatchNorm:
            fast = batch_norm_eval_channels_last(dict, x, info.bn_rank_mask);
            break;
        case FastExecuteKind::LayerNorm:
            fast = acl_layer_norm_module_fast(dict, x);
            if (fast || PyErr_Occurred()) { handled = true; return fast; }
            fast = rocm_norm_module_inference(module, dict, x, false);
            if (fast || PyErr_Occurred()) { handled = true; return fast; }
            if (hooks.layer_norm_inference) fast = hooks.layer_norm_inference(dict, x);
            break;
        case FastExecuteKind::Dropout:
            fast = dropout_passthrough(dict, x);
            break;
        case FastExecuteKind::FunctionModule:
            fast = activation_module(info, dict, x);
            break;
        case FastExecuteKind::GroupNorm:
            fast = rocm_norm_module_inference(module, dict, x, true);
            if (fast || PyErr_Occurred()) { handled = true; return fast; }
            if (hooks.group_norm_inference) fast = hooks.group_norm_inference(dict, x);
            break;
        case FastExecuteKind::ConvTranspose2d:
        case FastExecuteKind::None:
            break;
    }
    if (fast || PyErr_Occurred()) { handled = true; return fast; }
    return nullptr;
}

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
    const bool single_pos = !kwargs && PyTuple_GET_SIZE(args) == 1;
    const bool rocm_rms_contract = rocm_rms_contract_match(module, dict, args, kwargs, info.rms_named);
    if (info.rms_named || rocm_rms_contract) {
        bool providers_declined = false;
        if (info.rms_named && !rocm_rms_contract && single_pos) {
            PyObject* fast = rms_norm_inference(module, info, dict, PyTuple_GET_ITEM(args, 0));
            if (fast == Py_None) { Py_DECREF(fast); providers_declined = true; }
            else if (fast || PyErr_Occurred()) return fast;
        }
        if (!providers_declined) {
            PyObject* fused = PyObject_CallFunctionObjArgs(
                current_standard_rms_norm(), module, args, kwargs ? kwargs : empty_kwargs, nullptr);
            if (!fused || fused != Py_None) return fused;
            Py_DECREF(fused);
        }
    }
    if (single_pos) {
        bool handled = false, need_dispatch = false;
        PyObject* out = dispatch_single_arg_fast(
            module, info, dict, PyTuple_GET_ITEM(args, 0), handled, need_dispatch);
        if (handled) return out;
        if (need_dispatch) return call_with(dispatch_module_call, module, args, kwargs);
    }
    if (info.prefer_forward && info.cached_forward) {
        Py_INCREF(info.cached_forward);
        PyObjHolder hold(info.cached_forward);
        return call_with(info.cached_forward, module, args, kwargs);
    }
    PyObjHolder execute(PyObject_GetAttr(module, name_execute()));
    GraphLockSuspend python_call;
    return PyObject_Call(execute.obj, args, kwargs);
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
            if (fast == Py_None) { Py_DECREF(fast); providers_declined = true; }
            else if (fast || PyErr_Occurred()) return fast;
        }
        if (!providers_declined) {
            PyObjHolder args_tup(PyTuple_New(n));
            if (!args_tup.obj) return nullptr;
            for (Py_ssize_t i = 0; i < n; ++i) {
                Py_INCREF(args[i]);
                PyTuple_SET_ITEM(args_tup.obj, i, args[i]);
            }
            PyObject* fused = PyObject_CallFunctionObjArgs(
                current_standard_rms_norm(), module, args_tup.obj, empty_kwargs, nullptr);
            if (!fused || fused != Py_None) return fused;
            Py_DECREF(fused);
        }
    }
    if (n == 1) {
        bool handled = false, need_dispatch = false;
        PyObject* out = dispatch_single_arg_fast(module, info, dict, args[0], handled, need_dispatch);
        if (handled) return out;
        if (need_dispatch) return call_with_vec(dispatch_module_call, module, args, n);
    }
    if (info.prefer_forward && info.cached_forward) {
        Py_INCREF(info.cached_forward);
        PyObjHolder hold(info.cached_forward);
        return call_with_vec(info.cached_forward, module, args, n);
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

    bool enter(const TypeInfo& info, Var* like_var) {
        previous_precision = current_float32_precision_policy();
        type_token = enter_module_tensor_type(info.tensor_type);
        if (!type_token) return false;
        int matmul, cudnn;
        if (!frontend_precision_tiers(info.tensor_type, matmul, cudnn)) {
            PyObject* raw_tiers = PyObject_CallMethod(info.tensor_type, "_frontend_precision_policy", nullptr);
            if (!raw_tiers) return false;
            PyObjHolder tiers(raw_tiers);
            matmul = int(PyLong_AsLong(PyTuple_GET_ITEM(tiers.obj, 0)));
            cudnn = int(PyLong_AsLong(PyTuple_GET_ITEM(tiers.obj, 1)));
            if (PyErr_Occurred()) return false;
        }
        if (previous_precision.matmul != matmul || previous_precision.cudnn != cudnn) {
            set_float32_precision_policy({matmul, cudnn});
            precision_changed = true;
        }
        if (like_var && like_var->placement.explicit_backend) {
            placement_token = enter_module_tensor_placement(
                int(like_var->placement.device.backend), std::max(like_var->device_id, 0));
            if (!placement_token) return false;
        }
        int cur_policy = get_autograd_policy();
        if (cur_policy != 3) {
            previous_policy = cur_policy;
            set_autograd_policy(true, true);
        }
        return true;
    }

    void flush_if_ok(PyObject*& result) {
        if (!result || PyErr_Occurred()) return;
        if (depth_bumped && depth_holder && py_int_zero) {
            if (PyObject_SetAttr(depth_holder, interned(call_depth_slot_key, "depth"), py_int_zero) < 0)
                PyErr_Clear();
            depth_bumped = false;
        }
        if (previous_policy >= 0) {
            set_autograd_policy(previous_policy & 1, previous_policy & 2);
            previous_policy = -1;
        }
        try {
            runtime_executor().flush_at_module_boundary();
        } catch (...) {
            Py_CLEAR(result);
            throw;
        }
    }

    ~FastModuleCallScopeGuard() {
        PyObject *et = nullptr, *ev = nullptr, *etb = nullptr;
        PyErr_Fetch(&et, &ev, &etb);
        if (depth_bumped && depth_holder && py_int_zero) {
            if (PyObject_SetAttr(depth_holder, interned(call_depth_slot_key, "depth"), py_int_zero) < 0)
                PyErr_Clear();
        }
        if (previous_policy >= 0) set_autograd_policy(previous_policy & 1, previous_policy & 2);
        if (precision_changed) set_float32_precision_policy(previous_precision);
        if (placement_token) { leave_module_tensor_placement(placement_token); Py_DECREF(placement_token); }
        if (type_token) { leave_module_tensor_type(type_token); Py_DECREF(type_token); }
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
            if (total + 1 > 10) { heap_buf.resize(total + 1); argv = heap_buf.data(); }
            argv[0] = module;
            for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
            return PyObject_Vectorcall(fast_module_call_fallback, argv,
                                       static_cast<size_t>(n + 1), kwnames);
        }
        if (PREDICT_BRANCH_NOT_TAKEN(kwnames != nullptr && PyTuple_GET_SIZE(kwnames) > 0)) {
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

        TypeInfo& info = info_of(Py_TYPE(module));
        PyObject* like = first_var_vec(args, n);
        Var* like_var = like ? GET_RAW_PTR(VarHolder, like)->var : nullptr;
        if (!like_var || !like_var->placement.explicit_backend) {
            PyObject* raw_active = PyObject_CallObject(device_context, nullptr);
            if (!raw_active) return nullptr;
            PyObjHolder active(raw_active);
            if (active.obj != Py_None) return call_with_vec(slow, module, args, n);
            if (Var* placed = first_placed_module_var(module)) like_var = placed;
        }
        FastModuleCallScopeGuard scope;
        if (!scope.enter(info, like_var)) return nullptr;
        PyObject* result = nullptr;
        bool is_d0 = false;
        if (!shortcut_impl(module, info, args, n, true, is_d0, scope.depth_holder)) {
            result = call_with_vec(info.native_call, module, args, n);
            if (result && parallel_linear_scope && n == 1)
                maybe_record_gated_mlp_discovery_if_needed(module, args[0]);
        } else {
            if (is_d0 && scope.depth_holder) {
                if (!py_int_one) { py_int_one = PyLong_FromLong(1); py_int_zero = PyLong_FromLong(0); }
                if (PyObject_SetAttr(scope.depth_holder, interned(call_depth_slot_key, "depth"), py_int_one) == 0)
                    scope.depth_bumped = true;
                else
                    PyErr_Clear();
            }
            result = (prefer_forward_fn && standard_rms_norm)
                ? dispatch_native_vec(module, info, args, n)
                : call_with_vec(dispatch_module_call, module, args, n);
        }
        scope.flush_if_ok(result);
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

bool module_call_is_plain_linear_type(PyObject* mod) {
    if (!mod) return false;
    TypeInfo& sub_info = info_of(Py_TYPE(mod));
    refresh_frontend_dispatch(Py_TYPE(mod), sub_info);
    return sub_info.frontend_dispatch && sub_info.fast_execute == FastExecuteKind::Linear
        && !sub_info.prefer_forward;
}

bool module_call_dict_has_hooks_or_fsdp(PyObject* dict) {
    return dict_has_hooks_or_fsdp(dict);
}

bool module_call_rms_selector_ok() {
    return !rms_selector_state || rms_selector_unchanged();
}

bool set_parallel_linear_scope(bool enabled) {
    const bool previous = parallel_linear_scope;
    parallel_linear_scope = enabled;
    return previous;
}

bool is_parallel_linear_scope_active() {
    return parallel_linear_scope;
}

PyObject* try_inplace_activation(PyObject* x, bool relu) {
    static PyObject* relu_name = nullptr;
    static PyObject* silu_name = nullptr;
    PyObject* result = torch_activation_result(relu ? FastActKind::ReLU : FastActKind::SiLU,
        relu ? interned(relu_name, "relu") : interned(silu_name, "silu"), x, true);
    if (result || PyErr_Occurred()) return result;
    Py_RETURN_NONE;
}

PyObject* try_inplace_hard_activation(PyObject* x, bool swish) {
    static PyObject* hardswish_name = nullptr;
    static PyObject* hardsigmoid_name = nullptr;
    PyObject* result = torch_activation_result(
        swish ? FastActKind::Hardswish : FastActKind::Hardsigmoid,
        swish ? interned(hardswish_name, "hardswish") : interned(hardsigmoid_name, "hardsigmoid"),
        x, true);
    if (result || PyErr_Occurred()) return result;
    Py_RETURN_NONE;
}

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
    part(conv_execute, "conv_execute");
    part(batch_norm_execute, "batch_norm_execute");
    part(layer_norm_execute, "layer_norm_execute");
    part(dropout_execute, "dropout_execute");
    part(function_module_execute, "function_module_execute");
    part(torch_activation_execute, "torch_activation_execute");
    part(group_norm_execute, "group_norm_execute");
    part(nn_namespace, "nn_namespace");
    part(relu_function, "relu_function");
    part(silu_function, "silu_function");
    part(hardswish_function, "hardswish_function");
    part(hardsigmoid_function, "hardsigmoid_function");
    part(residual_offers, "residual_offers");
    part(arg_policy_warned, "arg_policy_warned");
    part(bn_coefficients_key, "bn_coefficients_key");
    rocm_module_call_bind(dispatch_parts);
    const auto& hooks = cuda_module_call_hooks();
    if (hooks.on_bind) hooks.on_bind(dispatch_parts);
    PyObject* acl = dispatch_parts && PyDict_Check(dispatch_parts)
        ? PyDict_GetItemString(dispatch_parts, "acl_possible") : nullptr;
    acl_possible = !acl || PyObject_IsTrue(acl) != 0;
    if (!rms_training_name) rms_training_name = PyUnicode_InternFromString("nn.rms_norm.training");
    if (!rms_inference_name) rms_inference_name = PyUnicode_InternFromString("nn.rms_norm.inference");
    if (!empty_kwargs) empty_kwargs = PyDict_New();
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
    last_type_key = nullptr;
    last_type_info = nullptr;
    for (auto& entry : type_info) release(entry.second);
    type_info.clear();
}

PyObject* module_call_native(PyObject* module, PyObject* args, PyObject* kwargs) {
    if (!slow) throw std::runtime_error("the native module call is not bound");
    if (kwargs == Py_None || (kwargs && !PyDict_GET_SIZE(kwargs))) kwargs = nullptr;
    TypeInfo& info = info_of(Py_TYPE(module));
    PyObject* like = first_var(args, kwargs);
    Var* like_var = like ? GET_RAW_PTR(VarHolder, like)->var : nullptr;
    if (!like_var || !like_var->placement.explicit_backend) {
        PyObjHolder active(PyObject_CallObject(device_context, nullptr));
        if (active.obj != Py_None) return call_with(slow, module, args, kwargs);
        if (Var* placed = first_placed_module_var(module)) like_var = placed;
    }
    FastModuleCallScopeGuard scope;
    if (!scope.enter(info, like_var)) return nullptr;
    PyObject* result = nullptr;
    bool dummy_d0 = false;
    PyObject* dummy_dh = nullptr;
    if (!shortcut_impl(module, info, nullptr, 0, false, dummy_d0, dummy_dh)) {
        result = call_with(info.native_call, module, args, kwargs);
        if (result && parallel_linear_scope && !kwargs && PyTuple_GET_SIZE(args) == 1)
            maybe_record_gated_mlp_discovery_if_needed(module, PyTuple_GET_ITEM(args, 0));
    } else if (prefer_forward_fn && standard_rms_norm) {
        result = dispatch_native(module, info, args, kwargs);
    } else {
        result = call_with(dispatch_module_call, module, args, kwargs);
    }
    scope.flush_if_ok(result);
    return result;
}

void configure_compat_conv_fast(PyObject* conv1d_exec, PyObject* conv2d_allowed,
                                PyObject* conv1d_width_impl) {
    assign_ref(conv1d_execute, conv1d_exec == Py_None ? nullptr : conv1d_exec);
    const auto& hooks = cuda_module_call_hooks();
    if (hooks.configure_conv_fast)
        hooks.configure_conv_fast(conv2d_allowed, conv1d_width_impl);
    for (auto& kv : type_info) kv.second.dispatch_version = 0;
    last_type_key = nullptr;
    last_type_info = nullptr;
}

void configure_compat_conv_transpose2d_fast(PyObject* state) {
    PyObject* forward_fn = (!state || state == Py_None || !PyTuple_CheckExact(state)
                            || PyTuple_GET_SIZE(state) != 20)
        ? nullptr : PyTuple_GET_ITEM(state, 0);
    assign_ref(ct2d_forward_fn, forward_fn == Py_None ? nullptr : forward_fn);
    const auto& hooks = cuda_module_call_hooks();
    if (hooks.configure_conv_transpose2d_fast)
        hooks.configure_conv_transpose2d_fast(state);
    for (auto& kv : type_info) kv.second.dispatch_version = 0;
    last_type_key = nullptr;
    last_type_info = nullptr;
}

PyObject* make_fast_module_call(PyObject* module_cls_, PyObject* fallback) {
    USER_CHECK(PyType_Check(module_cls_)) << "module_cls must be a type";
    assign_ref(fast_module_call_fallback, fallback);
    static PyMethodDef def = {
        "__call__",
        reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(fast_module_call_method)),
        METH_FASTCALL | METH_KEYWORDS,
        "__call__($self, /, *args, **kwargs)\n--\n\nCall self as a function."
    };
    return PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(module_cls_), &def);
}

void set_module_call_bypass(bool bypass) {
    fast_module_call_bypass = bypass;
}

bool module_call_in_parallel_linear_scope() {
    return parallel_linear_scope;
}

} // namespace jittor
