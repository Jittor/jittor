#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/py_type_lifetime.h"
#include "core/grad.h"
#include "core/var_holder.h"
#include "bindings/pyjt/py_converter.h"
#include "runtime/device.h"
#include <stdexcept>

namespace jittor {

EXTERN_LIB void register_cleanup_callback(void (*cb)());
extern PyHeapTypeObject PyjtVarHolder;

namespace {
PyObject* canonical_tensor_type = nullptr;
PyObject* canonical_param_type = nullptr;
PyObject* canonical_buffer_type = nullptr;
PyObject* canonical_disabled_tf_fn = nullptr;
PyObject* canonical_cuda_api_dict = nullptr;
PyObject* canonical_object_state_type = nullptr;
PyObject* canonical_state_scalar_descr = nullptr;
PyObject* canonical_state_owner_descr = nullptr;
PyObject* canonical_state_cpu_descr = nullptr;
bool canonical_cleanup_registered = false;

PyObject* canonical_state_key_scalar() {
    static PyObject* key = PyUnicode_InternFromString("scalar_marker");
    return key;
}

PyObject* canonical_state_key_owner() {
    static PyObject* key = PyUnicode_InternFromString("data_owner");
    return key;
}

PyObject* canonical_state_key_cpu() {
    static PyObject* key = PyUnicode_InternFromString("force_cpu");
    return key;
}

void assign_canonical_ref(PyObject*& slot, PyObject* value) {
    PyObject* next = (value && value != Py_None) ? value : nullptr;
    Py_XINCREF(next);
    PyObject* prev = slot;
    slot = next;
    Py_XDECREF(prev);
}

void cleanup_canonical_torch_frontend() {
    if (!Py_IsInitialized()) return;
    PyGILState_STATE gstate = PyGILState_Ensure();
    assign_canonical_ref(canonical_tensor_type, nullptr);
    assign_canonical_ref(canonical_param_type, nullptr);
    assign_canonical_ref(canonical_buffer_type, nullptr);
    assign_canonical_ref(canonical_disabled_tf_fn, nullptr);
    assign_canonical_ref(canonical_cuda_api_dict, nullptr);
    assign_canonical_ref(canonical_object_state_type, nullptr);
    assign_canonical_ref(canonical_state_scalar_descr, nullptr);
    assign_canonical_ref(canonical_state_owner_descr, nullptr);
    assign_canonical_ref(canonical_state_cpu_descr, nullptr);
    invalidate_tensor_type_dispatch_cache();
    PyGILState_Release(gstate);
}
} // namespace

PyObject* bind_canonical_torch_frontend(PyObject* tensor_type, PyObject* param_type,
                                        PyObject* buffer_type, PyObject* disabled_tf_fn,
                                        PyObject* cuda_api_dict, PyObject* object_state_type) {
    USER_CHECK(!tensor_type || tensor_type == Py_None || PyType_Check(tensor_type))
        << "tensor_type must be a type or None";
    USER_CHECK(!param_type || param_type == Py_None || PyType_Check(param_type))
        << "param_type must be a type or None";
    USER_CHECK(!buffer_type || buffer_type == Py_None || PyType_Check(buffer_type))
        << "buffer_type must be a type or None";
    USER_CHECK(!cuda_api_dict || cuda_api_dict == Py_None || PyDict_CheckExact(cuda_api_dict))
        << "cuda_api_dict must be an exact dict or None";
    USER_CHECK(!object_state_type || object_state_type == Py_None || PyType_Check(object_state_type))
        << "object_state_type must be a type or None";
    PyObject* scalar_descr = nullptr;
    PyObject* owner_descr = nullptr;
    PyObject* cpu_descr = nullptr;
    if (object_state_type && object_state_type != Py_None) {
        auto* stp = reinterpret_cast<PyTypeObject*>(object_state_type);
        PyObject* k_scalar = canonical_state_key_scalar();
        PyObject* k_owner = canonical_state_key_owner();
        PyObject* k_cpu = canonical_state_key_cpu();
        if (k_scalar && k_owner && k_cpu) {
            PyObject* d_scalar = _PyType_Lookup(stp, k_scalar);
            PyObject* d_owner = _PyType_Lookup(stp, k_owner);
            PyObject* d_cpu = _PyType_Lookup(stp, k_cpu);
            if (d_scalar && Py_TYPE(d_scalar) == &PyMemberDescr_Type
                    && d_owner && Py_TYPE(d_owner) == &PyMemberDescr_Type
                    && d_cpu && Py_TYPE(d_cpu) == &PyMemberDescr_Type) {
                scalar_descr = d_scalar;
                owner_descr = d_owner;
                cpu_descr = d_cpu;
            }
        }
    }
    PyObject* prev = PyTuple_New(9);
    if (!prev) {
        PyErr_Clear();
        throw std::runtime_error("cannot allocate canonical torch frontend snapshot");
    }
    auto pack = [](PyObject* slot) -> PyObject* {
        PyObject* item = slot ? slot : Py_None;
        Py_INCREF(item);
        return item;
    };
    PyTuple_SET_ITEM(prev, 0, pack(canonical_tensor_type));
    PyTuple_SET_ITEM(prev, 1, pack(canonical_param_type));
    PyTuple_SET_ITEM(prev, 2, pack(canonical_buffer_type));
    PyTuple_SET_ITEM(prev, 3, pack(canonical_disabled_tf_fn));
    PyTuple_SET_ITEM(prev, 4, pack(canonical_cuda_api_dict));
    PyTuple_SET_ITEM(prev, 5, pack(canonical_object_state_type));
    PyTuple_SET_ITEM(prev, 6, pack(canonical_state_scalar_descr));
    PyTuple_SET_ITEM(prev, 7, pack(canonical_state_owner_descr));
    PyTuple_SET_ITEM(prev, 8, pack(canonical_state_cpu_descr));
    if (!canonical_cleanup_registered) {
        register_cleanup_callback(cleanup_canonical_torch_frontend);
        canonical_cleanup_registered = true;
    }
    assign_canonical_ref(canonical_tensor_type, tensor_type);
    assign_canonical_ref(canonical_param_type, param_type);
    assign_canonical_ref(canonical_buffer_type, buffer_type);
    assign_canonical_ref(canonical_disabled_tf_fn, disabled_tf_fn);
    assign_canonical_ref(canonical_cuda_api_dict, cuda_api_dict);
    assign_canonical_ref(canonical_object_state_type, object_state_type);
    assign_canonical_ref(canonical_state_scalar_descr, scalar_descr);
    assign_canonical_ref(canonical_state_owner_descr, owner_descr);
    assign_canonical_ref(canonical_state_cpu_descr, cpu_descr);
    invalidate_tensor_type_dispatch_cache();
    return prev;
}

void restore_canonical_torch_frontend(PyObject* snapshot) {
    USER_CHECK(snapshot && PyTuple_CheckExact(snapshot) && PyTuple_GET_SIZE(snapshot) == 9)
        << "canonical torch frontend snapshot must be a 9-tuple";
    PyObject* tensor_type = PyTuple_GET_ITEM(snapshot, 0);
    PyObject* param_type = PyTuple_GET_ITEM(snapshot, 1);
    PyObject* buffer_type = PyTuple_GET_ITEM(snapshot, 2);
    PyObject* disabled_tf_fn = PyTuple_GET_ITEM(snapshot, 3);
    PyObject* cuda_api_dict = PyTuple_GET_ITEM(snapshot, 4);
    PyObject* object_state_type = PyTuple_GET_ITEM(snapshot, 5);
    PyObject* scalar_descr = PyTuple_GET_ITEM(snapshot, 6);
    PyObject* owner_descr = PyTuple_GET_ITEM(snapshot, 7);
    PyObject* cpu_descr = PyTuple_GET_ITEM(snapshot, 8);
    USER_CHECK(tensor_type == Py_None || PyType_Check(tensor_type))
        << "tensor_type must be a type or None";
    USER_CHECK(param_type == Py_None || PyType_Check(param_type))
        << "param_type must be a type or None";
    USER_CHECK(buffer_type == Py_None || PyType_Check(buffer_type))
        << "buffer_type must be a type or None";
    USER_CHECK(cuda_api_dict == Py_None || PyDict_CheckExact(cuda_api_dict))
        << "cuda_api_dict must be an exact dict or None";
    USER_CHECK(object_state_type == Py_None || PyType_Check(object_state_type))
        << "object_state_type must be a type or None";
    USER_CHECK(scalar_descr == Py_None || Py_TYPE(scalar_descr) == &PyMemberDescr_Type)
        << "scalar_descr must be a member descriptor or None";
    USER_CHECK(owner_descr == Py_None || Py_TYPE(owner_descr) == &PyMemberDescr_Type)
        << "owner_descr must be a member descriptor or None";
    USER_CHECK(cpu_descr == Py_None || Py_TYPE(cpu_descr) == &PyMemberDescr_Type)
        << "cpu_descr must be a member descriptor or None";
    if (!canonical_cleanup_registered) {
        register_cleanup_callback(cleanup_canonical_torch_frontend);
        canonical_cleanup_registered = true;
    }
    assign_canonical_ref(canonical_tensor_type, tensor_type);
    assign_canonical_ref(canonical_param_type, param_type);
    assign_canonical_ref(canonical_buffer_type, buffer_type);
    assign_canonical_ref(canonical_disabled_tf_fn, disabled_tf_fn);
    assign_canonical_ref(canonical_cuda_api_dict, cuda_api_dict);
    assign_canonical_ref(canonical_object_state_type, object_state_type);
    assign_canonical_ref(canonical_state_scalar_descr, scalar_descr);
    assign_canonical_ref(canonical_state_owner_descr, owner_descr);
    assign_canonical_ref(canonical_state_cpu_descr, cpu_descr);
    invalidate_tensor_type_dispatch_cache();
}

bool is_canonical_plain_torch_type(PyTypeObject* type, bool allow_param_and_buffer) {
    if (!type) return false;
    if (type == &PyjtVarHolder.ht_type) return true;
    PyObject* tp_obj = reinterpret_cast<PyObject*>(type);
    if (canonical_tensor_type && tp_obj == canonical_tensor_type) return true;
    if (allow_param_and_buffer) {
        if (canonical_param_type && tp_obj == canonical_param_type) return true;
        if (canonical_buffer_type && tp_obj == canonical_buffer_type) return true;
    }
    return false;
}

bool is_canonical_disabled_torch_function(PyTypeObject* type) {
    if (!type) return false;
    const TensorTypeDispatchInfo info = tensor_type_dispatch_info(type);
    return info.has_ordinary_meta_lookup() && info.has_disabled_or_default_torch_function();
}

namespace {

PyTypeObject PyjtTensorMetaBase = {};
bool tensor_meta_base_ready = false;

PyObject* pyjt_tensor_meta_getattro(PyObject* obj, PyObject* name);

// Must stay in exact sync with self-named entries in
// python/jittor/compat/torch/installers/tensor/subclass_support.py:_DUNDER_TF_MAP.
// Returns 1 on match, 0 on mismatch, -1 on Python exception.
int is_self_named_tf_dunder(PyObject* name) {
    static PyObject* const k_dunders[] = {
        PyUnicode_InternFromString("__bool__"),
        PyUnicode_InternFromString("__complex__"),
        PyUnicode_InternFromString("__contains__"),
        PyUnicode_InternFromString("__float__"),
        PyUnicode_InternFromString("__format__"),
        PyUnicode_InternFromString("__getitem__"),
        PyUnicode_InternFromString("__index__"),
        PyUnicode_InternFromString("__int__"),
        PyUnicode_InternFromString("__len__"),
        PyUnicode_InternFromString("__matmul__"),
        PyUnicode_InternFromString("__repr__"),
        PyUnicode_InternFromString("__reversed__"),
        PyUnicode_InternFromString("__setitem__"),
    };
    for (PyObject* k : k_dunders) {
        if (!k) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return -1;
        }
        if (name == k) return 1;
        int cmp = PyUnicode_Compare(name, k);
        if (cmp == -1 && PyErr_Occurred()) return -1;
        if (cmp == 0) return 1;
    }
    return 0;
}

// True iff `meta`'s entire MRO uses ordinary lookup (either plain `type` or a
// single-chain canonical subclass of `PyjtTensorMetaBase` with `type`
// immediately following `PyjtTensorMetaBase` in the MRO, and no cooperative
// sibling metaclass introducing custom lookup).
bool is_standard_meta_hierarchy(PyTypeObject* meta) {
    if (!meta) return false;
    if (meta->tp_getattro == PyType_Type.tp_getattro) {
        if (!meta->tp_mro || !PyTuple_CheckExact(meta->tp_mro)) return false;
        const Py_ssize_t n = PyTuple_GET_SIZE(meta->tp_mro);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyTuple_GET_ITEM(meta->tp_mro, i);
            if (!PyType_Check(item)) return false;
            auto* b = reinterpret_cast<PyTypeObject*>(item);
            if (b == &PyBaseObject_Type) continue;
            if (b->tp_getattro != PyType_Type.tp_getattro) return false;
        }
        return true;
    }
    if (meta->tp_getattro != pyjt_tensor_meta_getattro) return false;
    if (!meta->tp_mro || !PyTuple_CheckExact(meta->tp_mro)) return false;
    const Py_ssize_t n = PyTuple_GET_SIZE(meta->tp_mro);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(meta->tp_mro, i);
        if (!PyType_Check(item)) return false;
        auto* b = reinterpret_cast<PyTypeObject*>(item);
        if (b == &PyjtTensorMetaBase) {
            // Require `type` immediately after `PyjtTensorMetaBase` so no
            // cooperative MI metaclass sits between them.
            return (i + 1 < n)
                && PyTuple_GET_ITEM(meta->tp_mro, i + 1) == reinterpret_cast<PyObject*>(&PyType_Type);
        }
        if (b->tp_getattro != pyjt_tensor_meta_getattro) return false;
    }
    return false;
}

// True when another metaclass follows `PyjtTensorMetaBase` before `type` in
// `meta->tp_mro` (cooperative multiple inheritance).
bool has_cooperative_next_meta(PyTypeObject* meta) {
    if (!meta || !meta->tp_mro || !PyTuple_CheckExact(meta->tp_mro)) return false;
    const Py_ssize_t n = PyTuple_GET_SIZE(meta->tp_mro);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyTuple_GET_ITEM(meta->tp_mro, i) == reinterpret_cast<PyObject*>(&PyjtTensorMetaBase)) {
            return !(i + 1 < n
                && PyTuple_GET_ITEM(meta->tp_mro, i + 1) == reinterpret_cast<PyObject*>(&PyType_Type));
        }
    }
    return false;
}

PyObject* call_python_get_unbound(PyObject* obj, PyObject* name, PyObject* val) {
    // Pure CPython C-API (no throwing wrappers): this runs inside tp_getattro.
    static PyObject* k_sub_mod = PyUnicode_InternFromString(
        "jittor.compat.torch.installers.tensor.subclass_support");
    static PyObject* k_get_unbound = PyUnicode_InternFromString(
        "get_unbound_tensor_attr");
    if (!k_sub_mod || !k_get_unbound) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        Py_DECREF(val);
        return nullptr;
    }
    PyObject* mods = PyImport_GetModuleDict();
    PyObject* sub_mod = nullptr;
    if (mods) {
        sub_mod = PyDict_GetItemWithError(mods, k_sub_mod);
        if (!sub_mod && PyErr_Occurred()) {
            Py_DECREF(val);
            return nullptr;
        }
    }
    PyObject* owned_mod = nullptr;
    if (!sub_mod || sub_mod == Py_None) {
        owned_mod = PyImport_Import(k_sub_mod);
        if (!owned_mod) {
            Py_DECREF(val);
            return nullptr;
        }
        sub_mod = owned_mod;
    } else {
        Py_INCREF(sub_mod);
        owned_mod = sub_mod;
    }
    PyObject* fn = PyObject_GetAttr(sub_mod, k_get_unbound);
    Py_DECREF(owned_mod);
    if (!fn) {
        Py_DECREF(val);
        return nullptr;
    }
    PyObject* wrapped = PyObject_CallFunctionObjArgs(fn, obj, name, val, nullptr);
    Py_DECREF(fn);
    Py_DECREF(val);
    return wrapped;
}

PyObject* pyjt_tensor_meta_getattro(PyObject* obj, PyObject* name) {
    // Pure CPython C-API: never let a C++ exception cross a tp_getattro slot.
    PyObject* val = nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(has_cooperative_next_meta(Py_TYPE(obj)))) {
        static PyObject* k_getattribute = PyUnicode_InternFromString("__getattribute__");
        if (!k_getattribute) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return nullptr;
        }
        PyObject* sup = PyObject_CallFunctionObjArgs(
            reinterpret_cast<PyObject*>(&PySuper_Type),
            reinterpret_cast<PyObject*>(&PyjtTensorMetaBase),
            obj, nullptr);
        if (!sup) return nullptr;
        val = PyObject_CallMethodObjArgs(sup, k_getattribute, name, nullptr);
        Py_DECREF(sup);
    } else {
        val = PyType_Type.tp_getattro(obj, name);
    }
    if (!val) return nullptr;

    // Preserve explicit `__dict__` exemption BEFORE reading `_torch_unbound_tf_enabled`.
    static PyObject* k_dict = PyUnicode_InternFromString("__dict__");
    if (!k_dict) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        Py_DECREF(val);
        return nullptr;
    }
    const bool exact_str = PyUnicode_CheckExact(name) != 0;
    if (exact_str) {
        if (name == k_dict) return val;
        int cmp = PyUnicode_Compare(name, k_dict);
        if (cmp == -1 && PyErr_Occurred()) {
            Py_DECREF(val);
            return nullptr;
        }
        if (cmp == 0) return val;
    } else {
        // Match Python `name != "__dict__"` so custom str subclass __ne__ runs
        // and propagates exceptions identically to the Python metaclass.
        int ne = PyObject_RichCompareBool(name, k_dict, Py_NE);
        if (ne < 0) {
            Py_DECREF(val);
            return nullptr;
        }
        if (ne == 0) return val;
    }

    auto* cls = reinterpret_cast<PyTypeObject*>(obj);
    PyObject* cls_dict = cls->tp_dict;
    if (!cls_dict || !PyDict_CheckExact(cls_dict)) return val;

    static PyObject* k_unbound_tf_enabled =
        PyUnicode_InternFromString("_torch_unbound_tf_enabled");
    if (!k_unbound_tf_enabled) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        Py_DECREF(val);
        return nullptr;
    }

    PyObject* enabled = PyDict_GetItemWithError(cls_dict, k_unbound_tf_enabled);
    if (!enabled) {
        if (PyErr_Occurred()) {
            Py_DECREF(val);
            return nullptr;
        }
        return val;
    }
    if (enabled == Py_False || enabled == Py_None) return val;
    if (enabled != Py_True) {
        Py_INCREF(enabled);
        int truth = PyObject_IsTrue(enabled);
        Py_DECREF(enabled);
        if (truth < 0) {
            Py_DECREF(val);
            return nullptr;
        }
        if (truth == 0) return val;
    }

    // Non-exact str subclasses may override __hash__/__eq__/startswith;
    // delegate directly to Python get_unbound_tensor_attr for exact parity.
    if (!exact_str) {
        return call_python_get_unbound(obj, name, val);
    }

    const Py_ssize_t len = PyUnicode_GetLength(name);
    if (len < 0) {
        Py_DECREF(val);
        return nullptr;
    }
    if (len > 0 && PyUnicode_ReadChar(name, 0) == '_') {
        if (len < 2 || PyUnicode_ReadChar(name, 1) != '_') {
            return val;
        }
        int dunder = is_self_named_tf_dunder(name);
        if (dunder < 0) {
            Py_DECREF(val);
            return nullptr;
        }
        if (dunder == 0) return val;
    }

    if (PyObject_TypeCheck(val, &PyProperty_Type)
            || PyType_Check(val)
            || PyObject_TypeCheck(val, &PyStaticMethod_Type)
            || PyObject_TypeCheck(val, &PyClassMethod_Type)
            || Py_TYPE(val) == &PyGetSetDescr_Type
            || !PyCallable_Check(val)) {
        return val;
    }

    static PyObject* k_cache =
        PyUnicode_InternFromString("_torch_unbound_dispatch_cache");
    if (!k_cache) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        Py_DECREF(val);
        return nullptr;
    }
    PyObject* cache = PyDict_GetItemWithError(cls_dict, k_cache);
    if (!cache && PyErr_Occurred()) {
        Py_DECREF(val);
        return nullptr;
    }
    if (cache && PyDict_CheckExact(cache)) {
        // Hold strong reference to cache across lookup in case a colliding key
        // invokes Python __eq__ and mutates or deletes the class cache.
        Py_INCREF(cache);
        PyObject* entry = PyDict_GetItemWithError(cache, name);
        if (!entry && PyErr_Occurred()) {
            Py_DECREF(cache);
            Py_DECREF(val);
            return nullptr;
        }
        if (entry && PyTuple_CheckExact(entry) && PyTuple_GET_SIZE(entry) == 2
                && PyTuple_GET_ITEM(entry, 0) == val) {
            PyObject* wrapped = PyTuple_GET_ITEM(entry, 1);
            Py_INCREF(wrapped);
            Py_DECREF(cache);
            Py_DECREF(val);
            return wrapped;
        }
        Py_DECREF(cache);
    }

    return call_python_get_unbound(obj, name, val);
}

} // namespace

PyObject* tensor_meta_base() {
    if (!tensor_meta_base_ready) {
        PyjtTensorMetaBase.ob_base = {PyObject_HEAD_INIT(nullptr) 0};
        PyjtTensorMetaBase.tp_name = "jittor_core._TensorMetaBase";
        PyjtTensorMetaBase.tp_basicsize = 0;
        PyjtTensorMetaBase.tp_itemsize = 0;
        PyjtTensorMetaBase.tp_getattro = pyjt_tensor_meta_getattro;
        PyjtTensorMetaBase.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
        PyjtTensorMetaBase.tp_doc = "C metaclass base for Torch Tensor types";
        PyjtTensorMetaBase.tp_base = &PyType_Type;
        if (PyType_Ready(&PyjtTensorMetaBase) < 0)
            return nullptr;
        tensor_meta_base_ready = true;
    }
    Py_INCREF(&PyjtTensorMetaBase);
    return reinterpret_cast<PyObject*>(&PyjtTensorMetaBase);
}

bool is_canonical_tensor_meta_getattro(getattrofunc fn) {
    return fn == pyjt_tensor_meta_getattro;
}

bool is_standard_meta_getattro(PyTypeObject* meta) {
    return is_standard_meta_hierarchy(meta);
}

namespace {

// CPython 3.9-3.13 type-version compatibility helper:
// - 3.9 / 3.10: PyType_ClearCache() resets next_version_tag to 1, so persistent
//   numeric version-tag caching is conservatively disabled (returns false).
// - 3.11 / 3.12: require Py_TPFLAGS_VALID_VERSION_TAG and nonzero tp_version_tag.
// - 3.13+: Py_TPFLAGS_VALID_VERSION_TAG is unused; nonzero tp_version_tag suffices.
inline bool valid_type_version_tag(PyTypeObject* tp, unsigned int& tag_out) {
#if PY_VERSION_HEX < 0x030B0000
    (void)tp;
    (void)tag_out;
    return false;
#else
    if (!tp) return false;
#if PY_VERSION_HEX < 0x030D0000
    if (!PyType_HasFeature(tp, Py_TPFLAGS_VALID_VERSION_TAG)) return false;
#endif
    const unsigned int ver = tp->tp_version_tag;
    if (ver == 0) return false;
    tag_out = ver;
    return true;
#endif
}

struct DispatchCacheEntry {
    PyInterpreterState* interp = nullptr;
    uint64_t epoch = 0;
    PyTypeObject* tp = nullptr;
    PyTypeObject* meta = nullptr;
    unsigned int ver = 0;
    unsigned int mver = 0;
    TensorTypeDispatchInfo info{};
};

constexpr size_t kSubclassCacheSize = 64;
uint64_t g_dispatch_cache_epoch = 1;
DispatchCacheEntry g_slot_var{};
DispatchCacheEntry g_slot_tensor{};
DispatchCacheEntry g_slot_param{};
DispatchCacheEntry g_slot_buffer{};
DispatchCacheEntry g_subclass_slots[kSubclassCacheSize]{};

inline void clear_dispatch_entry(DispatchCacheEntry& e) {
    e.tp = nullptr;
    e.meta = nullptr;
    e.ver = 0;
    e.mver = 0;
    e.epoch = 0;
    e.interp = nullptr;
    e.info = {};
}

void forget_tensor_type_dispatch_cache(PyObject* dead) {
    auto* dead_tp = reinterpret_cast<PyTypeObject*>(dead);
    auto scrub = [dead_tp](DispatchCacheEntry& e) {
        if (e.tp == dead_tp || e.meta == dead_tp) clear_dispatch_entry(e);
    };
    scrub(g_slot_var);
    scrub(g_slot_tensor);
    scrub(g_slot_param);
    scrub(g_slot_buffer);
    for (size_t i = 0; i < kSubclassCacheSize; ++i) scrub(g_subclass_slots[i]);
}

inline DispatchCacheEntry& select_dispatch_slot(PyTypeObject* tp) {
    if (tp == &PyjtVarHolder.ht_type) return g_slot_var;
    PyObject* tp_obj = reinterpret_cast<PyObject*>(tp);
    if (canonical_tensor_type && tp_obj == canonical_tensor_type) return g_slot_tensor;
    if (canonical_param_type && tp_obj == canonical_param_type) return g_slot_param;
    if (canonical_buffer_type && tp_obj == canonical_buffer_type) return g_slot_buffer;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(tp);
    const size_t idx = ((addr >> 4) ^ (addr >> 10)) & (kSubclassCacheSize - 1);
    return g_subclass_slots[idx];
}

// Live canonical disabled __torch_function__ sentinel (NEW reference, GIL held).
// Checks the live cuda.api module dict so mutating or reloading the sentinel
// takes effect immediately without relying on a process-lifetime pointer.
PyObject* live_canonical_disabled_tf_owned() {
    static PyObject* k_attr = PyUnicode_InternFromString("_api_c_mod__disabled_torch_function_impl");
    if (!k_attr) {
        PyErr_Clear();
        return nullptr;
    }
    if (canonical_disabled_tf_fn && canonical_cuda_api_dict
            && PyDict_CheckExact(canonical_cuda_api_dict)) {
        PyObject* dict = canonical_cuda_api_dict;
        Py_INCREF(dict);
        PyObject* cur = PyDict_GetItemWithError(dict, k_attr);
        if (!cur && PyErr_Occurred()) PyErr_Clear();
        PyObject* out = (cur && cur == canonical_disabled_tf_fn) ? canonical_disabled_tf_fn : nullptr;
        Py_XINCREF(out);
        Py_DECREF(dict);
        return out;
    }
    // Fallback before bind_canonical_torch_frontend() runs (e.g. direct unit probes).
    static PyObject* k_cuda_mod = PyUnicode_InternFromString("jittor.compat.torch.installers.cuda.api");
    if (!k_cuda_mod) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* mods = PyImport_GetModuleDict();
    PyObject* mod = mods ? PyDict_GetItemWithError(mods, k_cuda_mod) : nullptr;
    if (!mod && PyErr_Occurred()) PyErr_Clear();
    if (!mod || !PyModule_Check(mod)) return nullptr;
    Py_INCREF(mod);
    PyObject* dict = PyModule_GetDict(mod);
    PyObject* cur = dict ? PyDict_GetItemWithError(dict, k_attr) : nullptr;
    if (!cur && PyErr_Occurred()) PyErr_Clear();
    Py_XINCREF(cur);
    Py_DECREF(mod);
    return cur;
}

// Live canonical Tensor._tensor_torch_function binding (NEW reference, GIL held).
PyObject* live_canonical_tensor_tf_owned() {
    static PyObject* k_sub_mod = PyUnicode_InternFromString(
        "jittor.compat.torch.installers.tensor.subclass_support");
    static PyObject* k_tensor_tf = PyUnicode_InternFromString("_tensor_torch_function");
    if (!k_sub_mod || !k_tensor_tf) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* mods = PyImport_GetModuleDict();
    PyObject* sub_mod = mods ? PyDict_GetItemWithError(mods, k_sub_mod) : nullptr;
    if (!sub_mod && PyErr_Occurred()) PyErr_Clear();
    if (!sub_mod || !PyModule_Check(sub_mod)) return nullptr;
    Py_INCREF(sub_mod);
    PyObject* sub_dict = PyModule_GetDict(sub_mod);
    PyObject* cur = sub_dict ? PyDict_GetItemWithError(sub_dict, k_tensor_tf) : nullptr;
    if (!cur && PyErr_Occurred()) PyErr_Clear();
    Py_XINCREF(cur);
    Py_DECREF(sub_mod);
    return cur;
}

// Inspect a raw MRO attribute entry (`_PyType_Lookup`, borrowed, NEVER invoking
// arbitrary user `__get__` or module-dict lookups). Caller supplies already-resolved
// owned `disabled_tf` and `canon_tf` references.
void inspect_static_torch_hook(PyObject* raw, PyTypeObject* tp, bool is_tf,
                               PyObject* disabled_tf, PyObject* canon_tf,
                               TorchHookKind& kind_out,
                               bool& wrapped_out,
                               bool& uses_sentinel_out) {
    wrapped_out = false;
    uses_sentinel_out = false;
    if (!raw) {
        kind_out = TorchHookKind::Absent;
        return;
    }
    if (raw == Py_None) {
        kind_out = TorchHookKind::Disabled;
        return;
    }
    if (Py_IS_TYPE(raw, &PyFunction_Type) || Py_IS_TYPE(raw, &PyCFunction_Type)) {
        if (is_tf) {
            if (canonical_disabled_tf_fn && raw == canonical_disabled_tf_fn) {
                // Always retain sentinel dependency even while the live module
                // binding temporarily differs so restoration revalidates cleanly.
                uses_sentinel_out = true;
            }
            if (disabled_tf && raw == disabled_tf) {
                kind_out = TorchHookKind::Disabled;
                uses_sentinel_out = true;
            } else {
                kind_out = TorchHookKind::ActiveStatic;
            }
        } else {
            kind_out = TorchHookKind::ActiveStatic;
        }
        return;
    }
    const bool is_sm = Py_IS_TYPE(raw, &PyStaticMethod_Type);
    const bool is_cm = !is_sm && Py_IS_TYPE(raw, &PyClassMethod_Type);
    if (is_sm || is_cm) {
        // Always retain wrapped_out=true for staticmethod/classmethod objects,
        // including uninitialized or non-function wrappers: in-place `__init__`
        // mutates `__func__` without bumping `tp->tp_version_tag`, so cached
        // entries must continue revalidating the wrapper.
        wrapped_out = true;
        // For exact staticmethod, call CPython's built-in tp_descr_get rather
        // than reading `__func__`: on an uninitialized staticmethod object,
        // `__func__` returns Py_None (indistinguishable from staticmethod(None))
        // whereas tp_descr_get raises RuntimeError without running Python code.
        PyObject* inner = nullptr;
        if (is_sm) {
            inner = PyStaticMethod_Type.tp_descr_get(
                raw, nullptr, reinterpret_cast<PyObject*>(tp));
        } else {
            static PyObject* k_func = PyUnicode_InternFromString("__func__");
            if (!k_func) {
                PyErr_Clear();
                kind_out = TorchHookKind::Dynamic;
                return;
            }
            inner = PyObject_GetAttr(raw, k_func);
        }
        if (!inner) {
            PyErr_Clear();
            kind_out = TorchHookKind::Dynamic;
            return;
        }
        if (is_sm && inner == Py_None) {
            kind_out = TorchHookKind::Disabled;
        } else if (Py_IS_TYPE(inner, &PyFunction_Type) || Py_IS_TYPE(inner, &PyCFunction_Type)) {
            if (is_tf && is_sm) {
                if (canonical_disabled_tf_fn && inner == canonical_disabled_tf_fn) {
                    uses_sentinel_out = true;
                }
                if (disabled_tf && inner == disabled_tf) {
                    kind_out = TorchHookKind::Disabled;
                    uses_sentinel_out = true;
                } else {
                    kind_out = TorchHookKind::ActiveStatic;
                }
            } else if (is_tf && is_cm && canonical_tensor_type
                       && reinterpret_cast<PyObject*>(tp) == canonical_tensor_type) {
                kind_out = (canon_tf && inner == canon_tf)
                    ? TorchHookKind::CanonicalTensorDefault
                    : TorchHookKind::ActiveStatic;
            } else {
                kind_out = TorchHookKind::ActiveStatic;
            }
        } else {
            kind_out = TorchHookKind::Dynamic;
        }
        Py_DECREF(inner);
        return;
    }
    kind_out = TorchHookKind::Dynamic;
}

TensorTypeDispatchInfo compute_tensor_type_dispatch_info(
        PyTypeObject* tp, PyObject* disabled_tf, PyObject* canon_tf) {
    TensorTypeDispatchInfo info{};
    if (!tp) return info;

    static PyObject* k_fb = PyUnicode_InternFromString("_frontend_backend");
    static PyObject* k_getattr = PyUnicode_InternFromString("__getattr__");
    static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
    static PyObject* k_td = PyUnicode_InternFromString("__torch_dispatch__");
    static PyObject* k_wm = PyUnicode_InternFromString("_torch_wrapper_meta");
    static PyObject* k_jtd = PyUnicode_InternFromString("_jt_op_dispatch");
    if (!k_fb || !k_getattr || !k_tf || !k_td || !k_wm || !k_jtd) {
        PyErr_Clear();
        return info;
    }

    PyObject* tp_obj = reinterpret_cast<PyObject*>(tp);
    if (PyType_IsSubtype(tp, &PyjtVarHolder.ht_type)) info.flags |= TTF_IS_VARHOLDER;
    if (tp == &PyjtVarHolder.ht_type) info.flags |= TTF_EXACT_VAR;
    if (canonical_tensor_type && tp_obj == canonical_tensor_type) info.flags |= TTF_EXACT_TENSOR;
    if (canonical_param_type) {
        if (tp_obj == canonical_param_type) info.flags |= TTF_EXACT_PARAM | TTF_IS_PARAM_SUBTYPE;
        else if (PyType_IsSubtype(tp, reinterpret_cast<PyTypeObject*>(canonical_param_type)))
            info.flags |= TTF_IS_PARAM_SUBTYPE;
    }
    if (canonical_buffer_type && tp_obj == canonical_buffer_type) info.flags |= TTF_EXACT_BUFFER;
    if (tp->tp_dict && PyDict_CheckExact(tp->tp_dict)) {
        PyObject* fb_val = PyDict_GetItemWithError(tp->tp_dict, k_fb);
        if (!fb_val && PyErr_Occurred()) PyErr_Clear();
        if (fb_val != nullptr) info.flags |= TTF_HAS_FRONTEND_MARKER;
    }
    if (tp->tp_getattro == PyObject_GenericGetAttr) info.flags |= TTF_STD_GETATTRO;
    if (tp->tp_setattro == PyObject_GenericSetAttr) info.flags |= TTF_STD_SETATTRO;

    PyTypeObject* meta = Py_TYPE(tp);
    const bool std_meta = is_standard_meta_hierarchy(meta);
    if (std_meta) info.flags |= TTF_STD_META;

    bool no_meta_hooks = false;
    if (std_meta) {
        no_meta_hooks = (_PyType_Lookup(meta, k_getattr) == nullptr)
            && (_PyType_Lookup(meta, k_tf) == nullptr)
            && (_PyType_Lookup(meta, k_td) == nullptr);
        if (no_meta_hooks) {
            PyObject* meta_wm = _PyType_Lookup(meta, k_wm);
            PyObject* meta_jtd = _PyType_Lookup(meta, k_jtd);
            if ((meta_wm && meta_wm != Py_None) || (meta_jtd && meta_jtd != Py_None))
                no_meta_hooks = false;
        }
    }
    if (no_meta_hooks) info.flags |= TTF_NO_META_HOOKS;

    if (!std_meta || !no_meta_hooks) {
        info.tf = TorchHookKind::Dynamic;
        info.td = TorchHookKind::Dynamic;
        return info;
    }

    PyObject* raw_wm = _PyType_Lookup(tp, k_wm);
    if (!raw_wm || raw_wm == Py_None) info.flags |= TTF_NO_TYPE_WRAPPER_META;
    PyObject* raw_jtd = _PyType_Lookup(tp, k_jtd);
    if (!raw_jtd || raw_jtd == Py_None) info.flags |= TTF_NO_TYPE_JT_DISPATCH;

    bool td_wrapped = false;
    bool td_uses_sentinel = false;
    inspect_static_torch_hook(
        _PyType_Lookup(tp, k_td), tp, /*is_tf=*/false, disabled_tf, nullptr,
        info.td, td_wrapped, td_uses_sentinel);
    if (td_wrapped) info.flags |= TTF_TD_WRAPPED;

    bool tf_wrapped = false;
    bool tf_uses_sentinel = false;
    inspect_static_torch_hook(
        _PyType_Lookup(tp, k_tf), tp, /*is_tf=*/true, disabled_tf, canon_tf,
        info.tf, tf_wrapped, tf_uses_sentinel);
    if (tf_wrapped) info.flags |= TTF_TF_WRAPPED;
    if (tf_uses_sentinel) info.flags |= TTF_TF_USES_SENTINEL;
    return info;
}

struct TypeSnapshot {
    PyTypeObject* meta = nullptr;
    uint64_t epoch = 0;
    unsigned int raw_ver = 0;
    unsigned int raw_mver = 0;
    unsigned int valid_ver = 0;
    unsigned int valid_mver = 0;
    bool has_valid_ver = false;
    bool has_valid_mver = false;
};

inline TypeSnapshot capture_type_snapshot(PyTypeObject* tp) {
    TypeSnapshot s{};
    s.meta = Py_TYPE(tp);
    s.epoch = g_dispatch_cache_epoch;
    s.raw_ver = tp->tp_version_tag;
    s.raw_mver = s.meta ? s.meta->tp_version_tag : 0;
    s.has_valid_ver = valid_type_version_tag(tp, s.valid_ver);
    s.has_valid_mver = valid_type_version_tag(s.meta, s.valid_mver);
    return s;
}

inline bool type_snapshot_matches(PyTypeObject* tp, const TypeSnapshot& before) {
    const TypeSnapshot after = capture_type_snapshot(tp);
    return after.meta == before.meta
        && after.epoch == before.epoch
        && after.raw_ver == before.raw_ver
        && after.raw_mver == before.raw_mver
        && after.has_valid_ver == before.has_valid_ver
        && after.has_valid_mver == before.has_valid_mver
        && (!after.has_valid_ver || after.valid_ver == before.valid_ver)
        && (!after.has_valid_mver || after.valid_mver == before.valid_mver);
}

} // namespace

void invalidate_tensor_type_dispatch_cache() {
    ++g_dispatch_cache_epoch;
    clear_dispatch_entry(g_slot_var);
    clear_dispatch_entry(g_slot_tensor);
    clear_dispatch_entry(g_slot_param);
    clear_dispatch_entry(g_slot_buffer);
    for (size_t i = 0; i < kSubclassCacheSize; ++i) clear_dispatch_entry(g_subclass_slots[i]);
}

TensorTypeDispatchInfo tensor_type_dispatch_info(PyTypeObject* tp) {
    if (!tp) return {};
    Py_INCREF(tp);
    PyObjHolder tp_hold(reinterpret_cast<PyObject*>(tp));

    PyTypeObject* meta = Py_TYPE(tp);
    PyThreadState* tstate = PyThreadState_GET();
    PyInterpreterState* interp = tstate ? tstate->interp : nullptr;
    unsigned int ver = 0;
    unsigned int mver = 0;
    DispatchCacheEntry& slot = select_dispatch_slot(tp);

    if (interp && valid_type_version_tag(tp, ver) && valid_type_version_tag(meta, mver)
            && slot.tp == tp && slot.meta == meta
            && slot.ver == ver && slot.mver == mver
            && slot.epoch == g_dispatch_cache_epoch
            && slot.interp == interp) {
        const TensorTypeDispatchInfo cached = slot.info;
        const bool need_td_reval = cached.has(TTF_TD_WRAPPED);
        const bool need_tf_reval = cached.has(TTF_TF_WRAPPED)
            || cached.has(TTF_TF_USES_SENTINEL)
            || cached.tf == TorchHookKind::CanonicalTensorDefault
            || (!canonical_disabled_tf_fn && cached.tf == TorchHookKind::ActiveStatic);

        if (!need_td_reval && !need_tf_reval) {
            return cached;
        }

        Py_INCREF(meta);
        PyObjHolder meta_hold(reinterpret_cast<PyObject*>(meta));
        const TypeSnapshot hit_snap = capture_type_snapshot(tp);

        PyObject* disabled_tf = nullptr;
        PyObject* canon_tf = nullptr;
        bool still_valid = true;
        if (need_tf_reval) {
            static PyObject* k_tf_peek = PyUnicode_InternFromString("__torch_function__");
            if (!k_tf_peek) {
                PyErr_Clear();
                still_valid = false;
            } else {
                PyObject* raw_tf = _PyType_Lookup(tp, k_tf_peek);
                if (!type_snapshot_matches(tp, hit_snap)) {
                    still_valid = false;
                } else if (raw_tf) {
                    const bool want_canon = canonical_tensor_type
                        && reinterpret_cast<PyObject*>(tp) == canonical_tensor_type
                        && Py_IS_TYPE(raw_tf, &PyClassMethod_Type);
                    const bool want_disabled = !want_canon
                        && (Py_IS_TYPE(raw_tf, &PyFunction_Type)
                            || Py_IS_TYPE(raw_tf, &PyCFunction_Type)
                            || Py_IS_TYPE(raw_tf, &PyStaticMethod_Type));
                    if (want_canon) {
                        canon_tf = live_canonical_tensor_tf_owned();
                    } else if (want_disabled) {
                        disabled_tf = live_canonical_disabled_tf_owned();
                    }
                    if (!type_snapshot_matches(tp, hit_snap)) {
                        still_valid = false;
                    }
                }
            }
        }
        if (still_valid && need_td_reval) {
            static PyObject* k_td = PyUnicode_InternFromString("__torch_dispatch__");
            if (!k_td) {
                PyErr_Clear();
                still_valid = false;
            } else {
                TorchHookKind live_td = TorchHookKind::Dynamic;
                bool live_wrapped = false;
                bool live_sentinel = false;
                inspect_static_torch_hook(
                    _PyType_Lookup(tp, k_td), tp, /*is_tf=*/false, nullptr, nullptr,
                    live_td, live_wrapped, live_sentinel);
                if (!live_wrapped || live_td != cached.td || !type_snapshot_matches(tp, hit_snap))
                    still_valid = false;
            }
        }
        if (still_valid && need_tf_reval) {
            static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
            if (!k_tf) {
                PyErr_Clear();
                still_valid = false;
            } else {
                TorchHookKind live_tf = TorchHookKind::Dynamic;
                bool live_wrapped = false;
                bool live_sentinel = false;
                inspect_static_torch_hook(
                    _PyType_Lookup(tp, k_tf), tp, /*is_tf=*/true, disabled_tf, canon_tf,
                    live_tf, live_wrapped, live_sentinel);
                if (live_tf != cached.tf
                        || live_wrapped != cached.has(TTF_TF_WRAPPED)
                        || live_sentinel != cached.has(TTF_TF_USES_SENTINEL)
                        || !type_snapshot_matches(tp, hit_snap)) {
                    still_valid = false;
                }
            }
        }
        Py_XDECREF(disabled_tf);
        Py_XDECREF(canon_tf);
        if (still_valid) {
            return cached;
        }
    }

    // Bounded retry loop so any reentrant mutation (e.g. colliding dict key
    // __eq__ during module or class-dict lookup) can never publish pre-mutation
    // flags under a post-mutation version tag.
    static PyObject* k_warm = PyUnicode_InternFromString("__torch_function__");
    if (!k_warm) PyErr_Clear();

    for (int attempt = 0; attempt < 3; ++attempt) {
        // Pre-warm version tags on tp and its metaclass before snapshotting.
        if (k_warm) {
            (void)_PyType_Lookup(tp, k_warm);
            if (Py_TYPE(tp)) (void)_PyType_Lookup(Py_TYPE(tp), k_warm);
        }

        PyTypeObject* meta_cur = Py_TYPE(tp);
        Py_XINCREF(meta_cur);
        const TypeSnapshot snap_before = capture_type_snapshot(tp);

        // Resolve ONLY the single live binding relevant to raw `__torch_function__`
        // (classmethod on canonical Tensor vs plain/staticmethod sentinel are
        // mutually exclusive) so a second module-dict lookup can never invalidate
        // a previously resolved binding.
        PyObject* disabled_tf = nullptr;
        PyObject* canon_tf = nullptr;
        if (k_warm) {
            PyObject* raw_tf = _PyType_Lookup(tp, k_warm);
            if (!type_snapshot_matches(tp, snap_before)) {
                Py_XDECREF(meta_cur);
                continue;
            }
            if (raw_tf) {
                const bool want_canon = canonical_tensor_type
                    && reinterpret_cast<PyObject*>(tp) == canonical_tensor_type
                    && Py_IS_TYPE(raw_tf, &PyClassMethod_Type);
                const bool want_disabled = !want_canon
                    && (Py_IS_TYPE(raw_tf, &PyFunction_Type)
                        || Py_IS_TYPE(raw_tf, &PyCFunction_Type)
                        || Py_IS_TYPE(raw_tf, &PyStaticMethod_Type));
                if (want_canon) {
                    canon_tf = live_canonical_tensor_tf_owned();
                } else if (want_disabled) {
                    disabled_tf = live_canonical_disabled_tf_owned();
                }
                if (!type_snapshot_matches(tp, snap_before)) {
                    Py_XDECREF(disabled_tf);
                    Py_XDECREF(canon_tf);
                    Py_XDECREF(meta_cur);
                    continue;
                }
            }
        }

        const TensorTypeDispatchInfo fresh = compute_tensor_type_dispatch_info(
            tp, disabled_tf, canon_tf);
        Py_XDECREF(disabled_tf);
        Py_XDECREF(canon_tf);

        if (!type_snapshot_matches(tp, snap_before)) {
            Py_XDECREF(meta_cur);
            continue;
        }

        if (interp && snap_before.has_valid_ver && snap_before.has_valid_mver && meta_cur) {
            bool watched_ok = true;
            try {
                on_type_collected(reinterpret_cast<PyObject*>(tp), forget_tensor_type_dispatch_cache);
                on_type_collected(reinterpret_cast<PyObject*>(meta_cur), forget_tensor_type_dispatch_cache);
            } catch (...) {
                PyErr_Clear();
                watched_ok = false;
            }
            if (!type_snapshot_matches(tp, snap_before)) {
                Py_XDECREF(meta_cur);
                continue;
            }
            if (watched_ok) {
                DispatchCacheEntry& dst = select_dispatch_slot(tp);
                dst.interp = interp;
                dst.epoch = snap_before.epoch;
                dst.tp = tp;
                dst.meta = meta_cur;
                dst.ver = snap_before.valid_ver;
                dst.mver = snap_before.valid_mver;
                dst.info = fresh;
            }
        }
        Py_XDECREF(meta_cur);
        return fresh;
    }

    // Persistent reentrant instability across retries: return conservative
    // Dynamic classification without caching.
    TensorTypeDispatchInfo fallback{};
    fallback.tf = TorchHookKind::Dynamic;
    fallback.td = TorchHookKind::Dynamic;
    return fallback;
}

PyObject* py_tensor_type_dispatch_flags(PyObject* cls) {
    if (!cls || !PyType_Check(cls)) Py_RETURN_NONE;
    const TensorTypeDispatchInfo info = tensor_type_dispatch_info(reinterpret_cast<PyTypeObject*>(cls));
    return Py_BuildValue(
        "(KII)",
        static_cast<unsigned long long>(info.flags),
        static_cast<unsigned int>(info.tf),
        static_cast<unsigned int>(info.td));
}

bool is_canonical_object_state_type(PyObject* raw_state) {
    if (!raw_state || raw_state == Py_None || !canonical_object_state_type
            || !canonical_state_scalar_descr || !canonical_state_owner_descr
            || !canonical_state_cpu_descr)
        return false;
    PyTypeObject* tp = Py_TYPE(raw_state);
    if (reinterpret_cast<PyObject*>(tp) != canonical_object_state_type
            || tp->tp_getattro != PyObject_GenericGetAttr)
        return false;
    PyObject* k_scalar = canonical_state_key_scalar();
    PyObject* k_owner = canonical_state_key_owner();
    PyObject* k_cpu = canonical_state_key_cpu();
    if (!k_scalar || !k_owner || !k_cpu) return false;
    return _PyType_Lookup(tp, k_scalar) == canonical_state_scalar_descr
        && _PyType_Lookup(tp, k_owner) == canonical_state_owner_descr
        && _PyType_Lookup(tp, k_cpu) == canonical_state_cpu_descr;
}

namespace {
unordered_map<PyObject*, bool> view_base_ownership_cache;
PyObject* last_ownership_tp = nullptr;
bool last_ownership_retain = false;
void forget_view_base_ownership(PyObject* dead) {
    if (last_ownership_tp == dead) last_ownership_tp = nullptr;
    view_base_ownership_cache.erase(dead);
}
} // namespace

void bind_python_tensor_owner(PyObject* object) {
    bool retain = false;
    PyTypeObject* tp = Py_TYPE(object);
    if (tp != &PyjtVarHolder.ht_type) {
        PyObject* tp_obj = reinterpret_cast<PyObject*>(tp);
        if (tp_obj == last_ownership_tp) {
            retain = last_ownership_retain;
        } else {
            auto it = view_base_ownership_cache.find(tp_obj);
            if (it != view_base_ownership_cache.end()) {
                retain = it->second;
            } else {
                static PyObject* ownership = PyUnicode_InternFromString("_frontend_view_base_ownership");
                if (!ownership) throw std::runtime_error("cannot intern frontend view ownership");
                PyObjHolder requested;
                requested.obj = PyObject_GetAttr(tp_obj, ownership);
                if (!requested.obj) {
                    if (!PyErr_ExceptionMatches(PyExc_AttributeError))
                        throw std::runtime_error("cannot read frontend view ownership");
                    PyErr_Clear();
                } else {
                    if (!PyBool_Check(requested.obj))
                        throw std::runtime_error("frontend view ownership must be a bool");
                    retain = requested.obj == Py_True;
                }
                on_type_collected(tp_obj, forget_view_base_ownership);
                view_base_ownership_cache[tp_obj] = retain;
            }
            last_ownership_tp = tp_obj;
            last_ownership_retain = retain;
        }
    }
    GET_RAW_PTR(VarHolder, object)->bind_python_owner(object, retain);
}

namespace {
// One shared symbol owner across the core and all loaded JIT extensions.
// Access occurs with the GIL held, just like the Python conversion boundary.
PyObject* frontend_context = nullptr;
PyObject* placement_context = nullptr;
// Whether either variable has ever been given a value in this process. Every
// binding call reads both -- the result type, the construction placement --
// and a program that never selects a frontend or a placement (plain Jittor)
// paid two context lookups per operator for an answer that cannot be anything
// but "unset": until one of the setters below runs, no context holds a value.
bool frontend_context_set = false;
bool placement_context_set = false;
PyObject* device_zero_placements[int(BackendId::Corex) + 1]{};

PyObject* placement_variable() {
    if (!placement_context) {
        placement_context = PyContextVar_New("jittor.tensor_placement", nullptr);
        if (!placement_context)
            throw std::runtime_error("cannot create tensor placement context");
    }
    return placement_context;
}

TensorPlacement selected_placement() {
    if (!placement_context_set) return {};
    PyObject* value = nullptr;
    if (PyContextVar_Get(placement_variable(), nullptr, &value) < 0)
        throw std::runtime_error("cannot read tensor placement context");
    if (!value) return {};
    int backend = int(PyLong_AsLong(PyTuple_GET_ITEM(value, 0)));
    int index = int(PyLong_AsLong(PyTuple_GET_ITEM(value, 1)));
    Py_DECREF(value);
    return TensorPlacement({static_cast<BackendId>(backend), index});
}

PyObject* context_variable() {
    if (!frontend_context) {
        frontend_context = PyContextVar_New("jittor.tensor_frontend", nullptr);
        if (!frontend_context)
            throw std::runtime_error("cannot create tensor frontend context");
    }
    return frontend_context;
}

PyObject* selected_type() {
    if (!frontend_context_set) return nullptr;
    PyObject* value = nullptr;
    if (PyContextVar_Get(context_variable(), nullptr, &value) < 0)
        throw std::runtime_error("cannot read tensor frontend context");
    return value;
}

bool is_frontend_instance(PyObject* value) {
    return value && Py_TYPE(value) != &PyjtVarHolder.ht_type
        && PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

PyObject* frontend_candidate(PyObject* value, bool scan_sequences) {
    if (is_frontend_instance(value)) return value;
    // Match the vector converter's accepted containers without invoking any
    // user iterator, recursing, or scanning ordinary array/list factories.
    if (scan_sequences && value
            && (PyList_CheckExact(value) || PyTuple_CheckExact(value))) {
        auto items = PySequence_Fast_ITEMS(value);
        for (Py_ssize_t i = 0; i < Py_SIZE(value); ++i)
            if (is_frontend_instance(items[i])) return items[i];
    }
    return nullptr;
}
} // namespace

PyObject* current_tensor_frontend_type() {
    PyObject* value = selected_type();
    if (!value) {
        value = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
        Py_INCREF(value);
    }
    return value;
}

bool is_canonical_frontend_type(PyTypeObject* t) {
    if (!t) return false;
    if (t == &PyjtVarHolder.ht_type) return true;
    PyObject* obj = reinterpret_cast<PyObject*>(t);
    if ((canonical_tensor_type && obj == canonical_tensor_type)
            || (canonical_param_type && obj == canonical_param_type)
            || (canonical_buffer_type && obj == canonical_buffer_type))
        return true;
    static PyObject* k_frontend_backend = PyUnicode_InternFromString("_frontend_backend");
    return t->tp_dict && k_frontend_backend && PyDict_GetItem(t->tp_dict, k_frontend_backend) != nullptr;
}

PyObject* fast_wrap_plain_frontend_type(PyObject* self) {
    if (PyObject* selected = selected_type()) return selected;
    PyObject* value = reinterpret_cast<PyObject*>(Py_TYPE(self));
    // Fast calls bypass PyTensorFrontendScope. Parameters and buffers inherit
    // Tensor as their result type, including when a subtype takes this path.
    if (canonical_tensor_type && value != canonical_tensor_type && Py_TYPE(self) != &PyjtVarHolder.ht_type) {
        auto matches = [self](PyObject* type) {
            return type && PyObject_TypeCheck(self, reinterpret_cast<PyTypeObject*>(type));
        };
        if (matches(canonical_param_type) || matches(canonical_buffer_type))
            value = canonical_tensor_type;
    }
    Py_INCREF(value);
    return value;
}

PyObject* set_tensor_frontend_type(PyObject* type) {
    USER_CHECK(type && PyType_Check(type)
        && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(type),
                            &PyjtVarHolder.ht_type))
        << "tensor frontend must be a real Var type or subtype";
    frontend_context_set = true;
    PyObject* token = PyContextVar_Set(context_variable(), type);
    if (!token)
        throw std::runtime_error("cannot set tensor frontend context");
    return token;
}

void reset_tensor_frontend_type(PyObject* token) {
    if (PyContextVar_Reset(context_variable(), token) < 0)
        throw std::runtime_error("cannot reset tensor frontend context token");
}

PyObject* set_tensor_placement_context(int backend, int device) {
    USER_CHECK(backend >= 0 && backend <= int(BackendId::Corex) && device >= 0)
        << "tensor placement requires a registered backend id and a non-negative device index";
    device = backend == 0 ? 0 : device;
    PyObjHolder temporary;
    // The common device-zero scopes can use the same immutable tuple across
    // calls and contexts. Each setter still gets its own reset token.
    PyObject*& value = device == 0 ? device_zero_placements[backend] : temporary.obj;
    if (!value) {
        value = Py_BuildValue("(ii)", backend, device);
        if (!value) throw std::runtime_error("cannot create tensor placement value");
    }
    placement_context_set = true;
    PyObject* token = PyContextVar_Set(placement_variable(), value);
    if (!token) throw std::runtime_error("cannot set tensor placement context");
    return token;
}

void reset_tensor_placement_context(PyObject* token) {
    if (PyContextVar_Reset(placement_variable(), token) < 0)
        throw std::runtime_error("cannot reset tensor placement context");
}

namespace {
void restore_context_value(PyObject* variable, PyObject* saved) {
    PyObjHolder current;
    if (PyContextVar_Get(variable, nullptr, &current.obj) < 0)
        throw std::runtime_error("cannot read the module's tensor context");
    if (current.obj == saved) return;
    PyObjHolder token(PyContextVar_Set(variable, saved));
    if (!token.obj) throw std::runtime_error("cannot restore the module's tensor context");
}
} // namespace

PyObject* enter_module_tensor_type(PyObject* type) {
    PyObjHolder current;
    current.obj = selected_type();
    if (current.obj == type) return current.release();
    return set_tensor_frontend_type(type);
}

void leave_module_tensor_type(PyObject* saved) {
    if (PyType_Check(saved)) restore_context_value(context_variable(), saved);
    else reset_tensor_frontend_type(saved);
}

PyObject* enter_module_tensor_placement(int backend, int device) {
    if (device == 0 && placement_context_set && backend >= 0 && backend <= int(BackendId::Corex)
            && device_zero_placements[backend]) {
        PyObjHolder current;
        if (PyContextVar_Get(placement_variable(), nullptr, &current.obj) < 0)
            throw std::runtime_error("cannot read tensor placement context");
        if (current.obj == device_zero_placements[backend]) return current.release();
    }
    return set_tensor_placement_context(backend, device);
}

void leave_module_tensor_placement(PyObject* saved) {
    if (PyTuple_CheckExact(saved)) restore_context_value(placement_variable(), saved);
    else reset_tensor_placement_context(saved);
}

PyObject* set_construction_placement(int backend, int device) {
    USER_CHECK(backend >= 0 && backend <= int(BackendId::Corex) && device >= 0)
        << "construction placement requires a registered backend id and a non-negative device index";
    TensorPlacement previous = current_tensor_placement();
    PyObject* token = Py_BuildValue("(iii)", int(previous.explicit_backend),
                                    int(previous.device.backend), previous.device.index);
    if (!token) throw std::runtime_error("cannot create construction placement token");
    set_tensor_placement(TensorPlacement({static_cast<BackendId>(backend), backend == 0 ? 0 : device}));
    return token;
}

void restore_construction_placement(PyObject* previous) {
    USER_CHECK(PyTuple_Check(previous) && PyTuple_GET_SIZE(previous) == 3)
        << "_restore_construction_placement takes the token _set_construction_placement returned";
    if (!PyLong_AsLong(PyTuple_GET_ITEM(previous, 0))) {
        set_tensor_placement(TensorPlacement());
        return;
    }
    set_tensor_placement(TensorPlacement({
        static_cast<BackendId>(PyLong_AsLong(PyTuple_GET_ITEM(previous, 1))),
        int(PyLong_AsLong(PyTuple_GET_ITEM(previous, 2)))}));
}

TensorPlacement frontend_placement_request() { return selected_placement(); }

PyObject* try_enter_device_scope_like(PyObject* reference, PyObject* prefer_reference) {
    if (!PyBool_Check(prefer_reference) ||
        !is_canonical_plain_torch_type(Py_TYPE(reference), /*allow_param_and_buffer=*/true) ||
        !PyObject_TypeCheck(reference, &PyjtVarHolder.ht_type) ||
        !GET_INITED_FLAG(VarHolder, 1, reference))
        Py_RETURN_NOTIMPLEMENTED;
    auto* holder = GET_RAW_PTR(VarHolder, reference);
    if (!holder->var) Py_RETURN_NOTIMPLEMENTED;
    if (prefer_reference == Py_False && selected_placement().explicit_backend)
        Py_RETURN_NONE;

    int device = holder->device_id();
    if (device >= 0 && device != current_device()) Py_RETURN_NOTIMPLEMENTED;
    int backend = holder->placement_backend();
    if (backend < 0) Py_RETURN_NONE;
    if (device < 0) device = 0;

    // Allocate the pair before changing either placement. The existing
    // Python exit path restores construction first, then the context.
    PyObjHolder saved;
    saved.obj = PyTuple_New(2);
    if (!saved.obj) return nullptr;
    PyObject* token = set_tensor_placement_context(backend, device);
    PyTuple_SET_ITEM(saved.obj, 0, token);
    try {
        PyTuple_SET_ITEM(saved.obj, 1, set_construction_placement(backend, device));
    } catch (...) {
        reset_tensor_placement_context(token);
        throw;
    }
    return saved.release();
}

PyObject* current_tensor_placement_request() {
    TensorPlacement placement = selected_placement();
    if (!placement.explicit_backend) Py_RETURN_NONE;
    return Py_BuildValue("(ii)", int(placement.device.backend), placement.device.index);
}

PyObject* set_float32_precision_context(int matmul, int cudnn) {
    USER_CHECK(matmul >= 0 && matmul <= 2 && cudnn >= 0 && cudnn <= 2)
        << "frontend precision tiers must be in [0, 2]";
    auto previous = current_float32_precision_policy();
    PyObject* token = Py_BuildValue("(ii)", previous.matmul, previous.cudnn);
    if (!token) throw std::runtime_error("cannot create precision scope token");
    set_float32_precision_policy({matmul, cudnn});
    return token;
}

void reset_float32_precision_context(PyObject* token) {
    int matmul, cudnn;
    if (!PyArg_ParseTuple(token, "ii", &matmul, &cudnn))
        throw std::runtime_error("invalid precision scope token");
    USER_CHECK(matmul >= -1 && matmul <= 2 && cudnn >= -1 && cudnn <= 2)
        << "invalid previous precision tiers";
    set_float32_precision_policy({matmul, cudnn});
}

PyObject* enter_tensor_frontend_scope(PyObject* type, PyObject* resolve_placement,
                                      PyObject* args, bool stop, bool preserve) {
    struct Setup {
        PyObjHolder type, placement;
        Float32PrecisionPolicy precision{};
        bool precision_set = false;
        int policy = -1;
        bool committed = false;
        ~Setup() {
            if (committed) return;
            PyObject *error_type, *error_value, *error_tb;
            PyErr_Fetch(&error_type, &error_value, &error_tb);
            if (policy >= 0) set_autograd_policy(policy & 1, policy & 2);
            if (precision_set) set_float32_precision_policy(precision);
            if (placement.obj) PyContextVar_Reset(placement_variable(), placement.obj);
            if (type.obj) PyContextVar_Reset(context_variable(), type.obj);
            PyErr_Restore(error_type, error_value, error_tb);
        }
    } setup;
    setup.type.obj = set_tensor_frontend_type(type);
    PyObjHolder tiers;
    {
        GraphLockSuspend python_call;
        tiers.obj = PyObject_CallMethod(type, "_frontend_precision_policy", nullptr);
    }
    if (!tiers.obj) return nullptr;
    int matmul, cudnn;
    if (!PyArg_ParseTuple(tiers.obj, "ii", &matmul, &cudnn)) return nullptr;
    USER_CHECK(matmul >= 0 && matmul <= 2 && cudnn >= 0 && cudnn <= 2)
        << "frontend precision tiers must be in [0, 2]";
    setup.precision = current_float32_precision_policy();
    set_float32_precision_policy({matmul, cudnn});
    setup.precision_set = true;

    PyObjHolder placement;
    {
        GraphLockSuspend python_call;
        placement.obj = PyObject_CallObject(resolve_placement, args);
    }
    if (!placement.obj) return nullptr;
    if (placement.obj != Py_None) {
        int backend, device;
        if (!PyArg_ParseTuple(placement.obj, "ii", &backend, &device)) return nullptr;
        setup.placement.obj = set_tensor_placement_context(backend, device);
    }
    setup.policy = get_autograd_policy();
    set_autograd_policy(stop, preserve);
    PyObject* token = Py_BuildValue("(OOiii)", setup.type.obj,
        setup.placement.obj ? setup.placement.obj : Py_None,
        setup.precision.matmul, setup.precision.cudnn, setup.policy);
    setup.committed = token != nullptr;
    return token;
}

void leave_tensor_frontend_scope(PyObject* token) {
    PyObject *type, *placement;
    int matmul, cudnn, policy;
    if (!PyArg_ParseTuple(token, "OOiii", &type, &placement, &matmul, &cudnn, &policy))
        throw std::runtime_error("invalid tensor frontend scope");
    USER_CHECK(matmul >= -1 && matmul <= 2 && cudnn >= -1 && cudnn <= 2
               && policy >= 0 && policy <= 3)
        << "invalid saved tensor frontend policy";
    set_autograd_policy(policy & 1, policy & 2);
    set_float32_precision_policy({matmul, cudnn});
    if (placement != Py_None) reset_tensor_placement_context(placement);
    reset_tensor_frontend_type(type);
}

namespace {
PyObject* frontend_result_type(PyObject* actual_type);
} // namespace

void PyTensorFrontendScope::select(
    PyObject* self, PyObject** args, int64 count, bool scan_sequences) {
    // Factories may have no tensor inputs. Their explicit context still owns
    // both the Python result type and the native autograd policy for this call.
    PyObject* candidate = is_frontend_instance(self) ? self : nullptr;
    for (int64 i = 0; !candidate && args && i < count; ++i)
        candidate = frontend_candidate(args[i], scan_sequences);
    PyObject* existing = selected_type();
    if (existing) {
        try {
            apply_policy(existing, candidate);
        } catch (...) {
            Py_DECREF(existing);
            throw;
        }
        Py_DECREF(existing);
        return;
    }
    if (!candidate) return;
    PyObject* result_type = frontend_result_type(reinterpret_cast<PyObject*>(Py_TYPE(candidate)));
    try {
        // Parameters retain their Python identity when explicitly constructed,
        // while their operations may request ordinary frontend Tensor results.
        // The shared setter validates a marker just as strictly as an explicit
        // frontend selection before changing the context.
        token_ = set_tensor_frontend_type(result_type);
        apply_policy(result_type, candidate);
    } catch (...) {
        Py_DECREF(result_type);
        throw;
    }
    Py_DECREF(result_type);
}

namespace {
// What apply_policy reads from a frontend type. Every native call made through
// a frontend tensor enters a scope that needs it, and reading it through the
// type's attributes -- a string attribute lookup, a second one, and a call into
// a Python function for the precision tiers -- was 13-16% of all host time in
// a diffusers sampling loop, a DDPM training step and a Qwen3 decode alike.
// It changes only when the precision policy is set, which is rare, so it is
// read once per type and kept until `invalidate_frontend_policies`.
struct FrontendPolicy {
    bool has_autograd = false;
    long bits = 0;
    bool has_precision = false;
    long matmul = 0, cudnn = 0;
    uint64 epoch = 0;
};
// Guarded by the GIL: apply_policy runs with it held (it may call Python).
// Dropped when the type is collected.
unordered_map<PyObject*, FrontendPolicy> frontend_policies;
uint64 frontend_policy_epoch = 1;

void forget_frontend_policy(PyObject* type) { frontend_policies.erase(type); }

FrontendPolicy read_frontend_policy(PyObject* type) {
    FrontendPolicy policy;
    policy.epoch = frontend_policy_epoch;
    PyObject* value = PyObject_GetAttrString(type, "_frontend_autograd_policy");
    if (!value) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            return policy;
        }
        throw std::runtime_error("cannot read tensor frontend autograd policy");
    }
    bool integer = PyLong_Check(value);
    if (!integer) {
        Py_DECREF(value);
        USER_CHECK(integer) << "tensor frontend autograd policy must be an integer";
    }
    long bits = PyLong_AsLong(value);
    Py_DECREF(value);
    if (PyErr_Occurred())
        throw std::runtime_error("invalid tensor frontend autograd policy integer");
    USER_CHECK(bits >= 0 && bits <= 3)
        << "tensor frontend autograd policy must be in [0, 3]";
    policy.has_autograd = true;
    policy.bits = bits;
    PyObject* precision_getter = PyObject_GetAttrString(type, "_frontend_precision_policy");
    if (!precision_getter) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); return policy; }
        throw std::runtime_error("cannot read frontend precision policy");
    }
    PyObject* precision = PyObject_CallObject(precision_getter, nullptr);
    Py_DECREF(precision_getter);
    if (!precision) throw std::runtime_error("cannot resolve frontend precision policy");
    bool valid = PyTuple_Check(precision) && PyTuple_GET_SIZE(precision) == 2
        && PyLong_Check(PyTuple_GET_ITEM(precision, 0)) && PyLong_Check(PyTuple_GET_ITEM(precision, 1));
    if (!valid) {
        Py_DECREF(precision);
        USER_CHECK(valid) << "frontend precision policy requires two integer tiers";
    }
    long matmul = PyLong_AsLong(PyTuple_GET_ITEM(precision, 0));
    long cudnn = PyLong_AsLong(PyTuple_GET_ITEM(precision, 1));
    Py_DECREF(precision);
    if (PyErr_Occurred()) throw std::runtime_error("invalid frontend precision tier");
    USER_CHECK(matmul >= 0 && matmul <= 2 && cudnn >= 0 && cudnn <= 2)
        << "frontend precision tiers must be in [0, 2]";
    policy.has_precision = true;
    policy.matmul = matmul;
    policy.cudnn = cudnn;
    return policy;
}

const FrontendPolicy& frontend_policy(PyObject* type) {
    auto found = frontend_policies.find(type);
    if (found != frontend_policies.end() && found->second.epoch == frontend_policy_epoch)
        return found->second;
    FrontendPolicy policy = read_frontend_policy(type);
    if (found == frontend_policies.end()) {
        on_type_collected(type, forget_frontend_policy);
        return frontend_policies.emplace(type, policy).first->second;
    }
    found->second = policy;
    return found->second;
}

// `type._frontend_result_type`, or `type` itself, as a new reference. Asked
// for every native call made through a frontend tensor outside a frontend
// scope -- and a type without the attribute answered with an AttributeError
// whose message was formatted each time -- so it is kept per type, under the
// same epoch as the policies, until the type is collected. A type that is its
// own result type is not held by its entry (`type` is null).
struct ResultType {
    PyObject* type = nullptr;
    uint64 epoch = 0;
};
unordered_map<PyObject*, ResultType> result_types;

void forget_result_type(PyObject* type) {
    auto found = result_types.find(type);
    if (found == result_types.end()) return;
    PyObject* held = found->second.type;
    result_types.erase(found);
    Py_XDECREF(held);
}

PyObject* frontend_result_type(PyObject* actual_type) {
    auto found = result_types.find(actual_type);
    if (found != result_types.end() && found->second.epoch == frontend_policy_epoch) {
        PyObject* result_type = found->second.type ? found->second.type : actual_type;
        Py_INCREF(result_type);
        return result_type;
    }
    PyObject* result_type = PyObject_GetAttrString(actual_type, "_frontend_result_type");
    if (!result_type) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError))
            throw std::runtime_error("cannot read tensor frontend result type");
        PyErr_Clear();
        result_type = actual_type;
        Py_INCREF(result_type);
    }
    if (found == result_types.end()) {
        try {
            on_type_collected(actual_type, forget_result_type);
        } catch (...) {
            Py_DECREF(result_type);
            throw;
        }
        found = result_types.emplace(actual_type, ResultType()).first;
    }
    PyObject* previous = found->second.type;
    PyObject* held = result_type == actual_type ? nullptr : result_type;
    Py_XINCREF(held);
    found->second = {held, frontend_policy_epoch};
    Py_XDECREF(previous);
    return result_type;
}
} // namespace

void invalidate_frontend_policies() { frontend_policy_epoch++; invalidate_tensor_type_dispatch_cache(); }

bool frontend_precision_tiers(PyObject* type, int& matmul, int& cudnn) {
    const FrontendPolicy& policy = frontend_policy(type);
    if (!policy.has_precision) return false;
    matmul = int(policy.matmul);
    cudnn = int(policy.cudnn);
    return true;
}

void PyTensorFrontendScope::apply_policy(PyObject* type, PyObject* candidate) {
    const FrontendPolicy policy = frontend_policy(type);
    if (!policy.has_autograd) return;
    long bits = policy.bits;
    previous_policy_ = get_autograd_policy();
    set_autograd_policy((bits & 1) != 0, (bits & 2) != 0);
    TensorPlacement placement = selected_placement();
    if (!placement.explicit_backend && candidate && GET_INITED_FLAG(VarHolder, 1, candidate))
        placement = GET_RAW_PTR(VarHolder, candidate)->var->placement;
    if (!placement.explicit_backend) placement = current_tensor_placement();
    if (!placement.explicit_backend)
        placement = TensorPlacement({runtime_use_cuda() ? accelerator_backend_id() : BackendId::Cpu,
                                     runtime_use_cuda() ? current_device() : 0});
    previous_placement_ = current_tensor_placement();
    restore_placement_ = true;
    set_tensor_placement(placement);
    if (!policy.has_precision) return;
    previous_precision_ = current_float32_precision_policy();
    restore_precision_ = true;
    set_float32_precision_policy({int(policy.matmul), int(policy.cudnn)});
}

PyTensorFrontendScope::PyTensorFrontendScope()
    : PyTensorFrontendScope(static_cast<PyObject*>(nullptr)) {}

PyTensorFrontendScope::PyTensorFrontendScope(PyObject* candidate) {
    try {
        select(candidate, nullptr, 0, false);
    } catch (...) {
        restore();
        throw;
    }
}

PyTensorFrontendScope::PyTensorFrontendScope(PyTypeObject* type) {
    try {
        token_ = set_tensor_frontend_type(reinterpret_cast<PyObject*>(type));
        apply_policy(reinterpret_cast<PyObject*>(type));
    } catch (...) {
        restore();
        throw;
    }
}

PyTensorFrontendScope::PyTensorFrontendScope(
    PyObject* self, PyObject** args, int64 count, bool scan_sequences) {
    try {
        select(self, args, count, scan_sequences);
    } catch (...) {
        restore();
        throw;
    }
}

void PyTensorFrontendScope::restore() noexcept {
    if (!token_ && previous_policy_ < 0 && !restore_placement_ && !restore_precision_) return;
    PyObject *error_type = nullptr, *error_value = nullptr, *error_traceback = nullptr;
    if (PyErr_Occurred()) PyErr_Fetch(&error_type, &error_value, &error_traceback);
    if (restore_precision_) {
        set_float32_precision_policy(previous_precision_);
        restore_precision_ = false;
    }
    if (restore_placement_) {
        set_tensor_placement(previous_placement_);
        restore_placement_ = false;
    }
    if (previous_policy_ >= 0) {
        // This setter only writes the two native policy bits; it cannot invoke
        // Python or allocate. Keep destruction safe even during unwinding.
        set_autograd_policy((previous_policy_ & 1) != 0,
                            (previous_policy_ & 2) != 0);
        previous_policy_ = -1;
    }
    if (token_) {
        if (PyContextVar_Reset(frontend_context, token_) < 0) PyErr_Clear();
        Py_DECREF(token_);
        token_ = nullptr;
    }
    if (error_type)
        PyErr_Restore(error_type, error_value, error_traceback);
    else if (PyErr_Occurred())
        PyErr_Clear();
}

PyTensorFrontendScope::~PyTensorFrontendScope() noexcept {
    restore();
}

} // namespace jittor
