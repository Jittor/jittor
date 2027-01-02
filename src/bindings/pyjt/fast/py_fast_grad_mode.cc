// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Fast module traversal, tensor identity predicate, and grad-mode context managers.

#include "bindings/pyjt/fast/py_fast_internal.h"
#include "runtime/traversal_epoch.h"

namespace jittor {
using namespace compat_fast_detail;

// Avoid executing user code while deciding whether a subtype check suffices.
static bool may_proxy_class(PyTypeObject* type) {
    static PyObject* key = PyUnicode_InternFromString("__class__");
    static auto* builtin = _PyType_Lookup(&PyBaseObject_Type, key);
    if (_PyType_Lookup(type, key) != builtin) return true;
    auto* getattro = type->tp_getattro;
    if (getattro == PyObject_GenericGetAttr
            || getattro == PyjtVarHolder.ht_type.tp_getattro
            || is_standard_meta_getattro(type)
            || getattro == PyModule_Type.tp_getattro
            || getattro == PyMethod_Type.tp_getattro)
        return false;
    return true;
}

// Filter a single live attribute dictionary. Keep the outer traversal lazy:
// a caller may replace children and parameters between generator yields.
PyObject* module_attr_pairs(PyObject* attrs, PyObject* cls) {
    if (!PyDict_CheckExact(attrs)) Py_RETURN_NONE;
    PyObjHolder pairs(PyList_New(0));
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    const auto size = PyDict_GET_SIZE(attrs);
    // For a plain class, isinstance only needs a subtype check unless
    // __class__ can differ from the actual type. Keep the full protocol
    // for proxies, user descriptors and custom metaclasses.
    auto* plain = Py_TYPE(cls) == &PyType_Type ? reinterpret_cast<PyTypeObject*>(cls) : nullptr;
    while (PyDict_Next(attrs, &pos, &key, &value)) {
        if (plain) {
            if (PyObject_TypeCheck(value, plain)) {
                PyObjHolder pair(PyTuple_Pack(2, key, value));
                if (!pair.obj || PyList_Append(pairs.obj, pair.obj) < 0) return nullptr;
                continue;
            }
            if (!may_proxy_class(Py_TYPE(value))) continue;
        }
        // __class__ proxies may execute Python during isinstance.
        Py_INCREF(key);
        Py_INCREF(value);
        PyObjHolder name(key), item(value);
        int matches = PyObject_IsInstance(value, cls);
        if (matches < 0) return nullptr;
        if (PyDict_GET_SIZE(attrs) != size) {
            PyErr_SetString(PyExc_RuntimeError, "dictionary changed size during iteration");
            return nullptr;
        }
        if (matches) {
            PyObjHolder pair(PyTuple_Pack(2, key, value));
            if (PyList_Append(pairs.obj, pair.obj) < 0) return nullptr;
        }
    }
    return pairs.release();
}

// Check the live tree without invoking user code. Only skip repeated mode
// assignments when every visited module uses the stock training protocol.
bool module_training_matches(PyObject* root, PyObject* mode, PyObject* module_cls,
                             PyObject* methods, PyObject* setters, PyObject* seq_dfs) {
    if (!PyType_Check(module_cls) || !PyDict_CheckExact(methods)
            || !PyTuple_CheckExact(setters) || !PyBool_Check(mode)) return false;
    auto* base = reinterpret_cast<PyTypeObject*>(module_cls);
    static PyObject* flag = PyUnicode_InternFromString("is_train");
    static PyObject* dfs = PyUnicode_InternFromString("dfs");
    static PyObject* layers = PyUnicode_InternFromString("layers");
    static PyObject* setter = PyUnicode_InternFromString("__setattr__");
    static PyObject* values = PyUnicode_InternFromString("_values");
    std::unordered_map<PyTypeObject*, bool> types;
    std::unordered_set<PyObject*> seen;
    std::unordered_set<PyObject*> non_module;
    PyObjHolder non_module_refs(PyList_New(0));
    if (!non_module_refs.obj) {
        PyErr_Clear();
        return false;
    }
    vector<PyObject*> todo{root};
    while (!todo.empty()) {
        auto* mod = todo.back();
        todo.pop_back();
        auto* type = Py_TYPE(mod);
        auto** ptr = _PyObject_GetDictPtr(mod);
        if (!ptr || !*ptr || !PyDict_CheckExact(*ptr)) return false;
        auto* attrs = *ptr;
        if (PyDict_GetItem(attrs, flag) != mode) return false;
        if (!seen.insert(mod).second) continue;
        auto known = types.find(type);
        if (known == types.end()) {
            if (_PyType_Lookup(type, flag) || _PyType_Lookup(type, layers)) return false;
            auto* set = _PyType_Lookup(type, setter);
            bool allowed = false;
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(setters); ++i)
                allowed |= set == PyTuple_GET_ITEM(setters, i);
            if (!allowed) return false;
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(methods, &pos, &key, &value)) {
                auto* impl = _PyType_Lookup(type, key);
                if (impl != value && !(key == dfs && impl == seq_dfs)) return false;
            }
            known = types.emplace(type, _PyType_Lookup(type, dfs) == seq_dfs).first;
        }
        auto* items = attrs;
        if (known->second) {
            items = PyDict_GetItem(attrs, layers);
            if (!items || (!PyDict_CheckExact(items) && Py_TYPE(items) != &PyODict_Type)
                    || PyDict_GetItem(items, flag)) return false;
        }
        auto* mapping = PyDict_GetItem(attrs, values);
        if (mapping && (!PyDict_Check(mapping) || PyDict_GetItem(mapping, flag))) return false;
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(methods, &pos, &key, &value))
            if (PyDict_GetItem(attrs, key)) return false;
        pos = 0;
        const auto items_size = PyDict_GET_SIZE(items);
        while (PyDict_Next(items, &pos, &key, &value)) {
            if (PyObject_TypeCheck(value, base)) todo.push_back(value);
            else if (may_proxy_class(Py_TYPE(value))) {
                if (PyWeakref_CheckProxy(value)) return false;
                if (non_module.find(value) != non_module.end()) continue;
                Py_INCREF(value);
                PyObjHolder hold(value);
                int matches = PyObject_IsInstance(value, module_cls);
                if (matches < 0) {
                    PyErr_Clear();
                    return false;
                }
                if (matches != 0 || PyDict_GET_SIZE(items) != items_size) return false;
                if (PyList_Append(non_module_refs.obj, value) < 0) {
                    PyErr_Clear();
                    return false;
                }
                non_module.insert(value);
            }
        }
    }
    return true;
}

PyObject* try_collect_module_params(PyObject* root, bool recurse,
    PyObject* module_cls, PyObject* module_dfs, PyObject* seq_dfs,
    PyObject* default_roles, PyObject* default_attrs, PyObject* leaf_reg, PyObject* dict_attrs) {
    if (!PyType_Check(module_cls) || !module_dfs || !default_roles || !default_attrs)
        Py_RETURN_NONE;
    auto* module_type = reinterpret_cast<PyTypeObject*>(module_cls);
    if (!PyObject_TypeCheck(root, module_type)) Py_RETURN_NONE;
    const bool check_leaf = (leaf_reg && leaf_reg != Py_None);
    if (check_leaf && !PyDict_Check(leaf_reg)) Py_RETURN_NONE;

    static PyObject* k_dfs = PyUnicode_InternFromString("dfs");
    static PyObject* k_var_roles = PyUnicode_InternFromString("_var_roles");
    static PyObject* k_var_attrs = PyUnicode_InternFromString("_var_attrs");
    static PyObject* k_layers = PyUnicode_InternFromString("layers");
    static PyObject* k_buffer_names = PyUnicode_InternFromString("_buffer_names");
    static PyObject* k_non_param_names = PyUnicode_InternFromString("_non_parameter_names");
    static PyObject* k_param_names = PyUnicode_InternFromString("_parameter_names");
    static PyObject* k_is_buffer = PyUnicode_InternFromString("is_buffer");
    static PyObject* k_persistent = PyUnicode_InternFromString("persistent");
    static PyObject* k_param_override = PyUnicode_InternFromString("_torch_parameter_mapping_override");

    PyObjHolder out(PyList_New(0));
    if (!out.obj) return nullptr;
    PyObjHolder missing;

    struct Frame { PyObject* mod; uint8_t mode; }; // 0=leave, 1=visit, 2=visit+descend
    vector<Frame> stack;
    stack.reserve(64);
    stack.push_back({root, static_cast<uint8_t>(recurse ? 2 : 1)});

    std::unordered_set<PyObject*> ancestors;
    std::unordered_set<PyObject*> seen_vars;
    vector<PyObject*> children;
    children.reserve(32);

    while (!stack.empty()) {
        Frame f = stack.back();
        stack.pop_back();
        PyObject* mod = f.mod;
        if (f.mode == 0) {
            ancestors.erase(mod);
            continue;
        }
        if (ancestors.count(mod)) continue;

        PyTypeObject* mtype = Py_TYPE(mod);
        if (Py_TYPE(mtype)->tp_getattro != PyType_Type.tp_getattro) Py_RETURN_NONE;
        if (_PyType_Lookup(mtype, k_var_roles) != default_roles) Py_RETURN_NONE;
        auto* attrs_fn = _PyType_Lookup(mtype, k_var_attrs);
        if (attrs_fn != default_attrs && attrs_fn != dict_attrs) Py_RETURN_NONE;
        PyObject* dfs_fn = _PyType_Lookup(mtype, k_dfs);
        const bool is_mod_dfs = (dfs_fn == module_dfs);
        const bool is_seq_dfs = (!is_mod_dfs && seq_dfs && seq_dfs != Py_None && dfs_fn == seq_dfs);
        if (!is_mod_dfs && !is_seq_dfs) Py_RETURN_NONE;

        PyObject** dptr = _PyObject_GetDictPtr(mod);
        if (!dptr || !*dptr || !PyDict_CheckExact(*dptr)) Py_RETURN_NONE;
        PyObject* d = *dptr;

        // An empty parameter dictionary has no direct Vars. Check its live
        // storage every time and delegate populated mappings to their owner.
        if (attrs_fn != default_attrs) {
            static PyObject* values = PyUnicode_InternFromString("_values");
            auto* mapping = PyDict_GetItem(d, values);
            if (PyDict_GetItem(d, k_var_attrs) || PyDict_GetItem(d, k_var_roles)
                    || !mapping || Py_TYPE(mapping) != &PyODict_Type || PyDict_GET_SIZE(mapping))
                Py_RETURN_NONE;
        }
        PyObject* param_override = PyDict_GetItem(d, k_param_override);
        if (param_override && param_override != Py_None) Py_RETURN_NONE;

        PyObject* buffer_names = PyDict_GetItem(d, k_buffer_names);
        if (buffer_names) {
            if (Py_TYPE(buffer_names) != &PySet_Type) Py_RETURN_NONE;
            if (PySet_GET_SIZE(buffer_names) == 0) buffer_names = nullptr;
        }
        PyObject* non_param_names = PyDict_GetItem(d, k_non_param_names);
        if (non_param_names) {
            if (Py_TYPE(non_param_names) != &PySet_Type) Py_RETURN_NONE;
            if (PySet_GET_SIZE(non_param_names) == 0) non_param_names = nullptr;
        }
        PyObject* param_names = PyDict_GetItem(d, k_param_names);
        if (param_names) {
            if (Py_TYPE(param_names) != &PySet_Type) Py_RETURN_NONE;
            if (PySet_GET_SIZE(param_names) == 0) param_names = nullptr;
        }

        const bool descend = (f.mode == 2);
        children.clear();

        Py_ssize_t pos = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(d, &pos, &k, &v)) {
            if (PyObject_TypeCheck(v, &PyjtVarHolder.ht_type)) {
                if (attrs_fn != default_attrs) continue;
                if (PyUnicode_CheckExact(k) && PyUnicode_GET_LENGTH(k) > 0
                        && PyUnicode_READ_CHAR(k, 0) == '_') {
                    if (!param_names) continue;
                    int in_p = PySet_Contains(param_names, k);
                    if (in_p < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                    if (in_p == 0) continue;
                }
                if (buffer_names) {
                    int in_b = PySet_Contains(buffer_names, k);
                    if (in_b < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                    if (in_b != 0) continue;
                }
                if (non_param_names) {
                    int in_np = PySet_Contains(non_param_names, k);
                    if (in_np < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                    if (in_np != 0) continue;
                }
                PyObject** vdptr = _PyObject_GetDictPtr(v);
                if (vdptr && *vdptr) {
                    if (!PyDict_CheckExact(*vdptr)) Py_RETURN_NONE;
                    if (PyDict_GetItem(*vdptr, k_is_buffer) == Py_True
                            || PyDict_GetItem(*vdptr, k_persistent) == Py_False)
                        continue;
                }
                if (seen_vars.insert(v).second) {
                    if (PyList_Append(out.obj, v) < 0) return nullptr;
                    if (check_leaf) {
                        PyObjHolder vid(PyLong_FromVoidPtr(v));
                        if (!vid.obj) return nullptr;
                        if (PyDict_GetItem(leaf_reg, vid.obj) == nullptr) {
                            if (!missing.obj) {
                                missing.obj = PyList_New(0);
                                if (!missing.obj) return nullptr;
                            }
                            if (PyList_Append(missing.obj, v) < 0) return nullptr;
                        }
                    }
                }
            } else if (descend && is_mod_dfs && PyObject_TypeCheck(v, module_type)) {
                children.push_back(v);
            }
        }

        if (descend && is_seq_dfs) {
            PyObject* layers = PyDict_GetItem(d, k_layers);
            if (!layers) Py_RETURN_NONE;
            if (PyDict_CheckExact(layers)) {
                Py_ssize_t lpos = 0;
                PyObject *lk = nullptr, *lv = nullptr;
                while (PyDict_Next(layers, &lpos, &lk, &lv)) {
                    if (PyObject_TypeCheck(lv, module_type)) children.push_back(lv);
                }
            } else if (PyDict_Check(layers)
                    && std::strcmp(Py_TYPE(layers)->tp_name, "collections.OrderedDict") == 0) {
                PyObject* it_raw = PyObject_GetIter(layers);
                if (!it_raw) { PyErr_Clear(); Py_RETURN_NONE; }
                PyObjHolder it(it_raw);
                while (true) {
                    PyObject* lk_raw = PyIter_Next(it.obj);
                    if (!lk_raw) {
                        if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
                        break;
                    }
                    PyObjHolder lk(lk_raw);
                    PyObject* lv = PyDict_GetItem(layers, lk.obj);
                    if (lv && PyObject_TypeCheck(lv, module_type)) children.push_back(lv);
                }
            } else {
                Py_RETURN_NONE;
            }
        }

        if (!children.empty()) {
            ancestors.insert(mod);
            stack.push_back({mod, 0});
            for (size_t i = children.size(); i > 0; --i) {
                stack.push_back({children[i - 1], 2});
            }
        }
    }

    if (missing.obj) {
        return PyTuple_Pack(2, out.obj, missing.obj);
    }
    return out.release();
}

namespace {

// Read through the install ledger. The memo is invalidated on rebind and
// rollback, and the target can independently replace or drop its context.
// Return a new reference, or nullptr without an error for a cache miss.
PyObject* active_tensor_type(PyObject* owner) {
    static auto* cache_key = PyUnicode_InternFromString("_CONTEXT_CACHE");
    static auto* backend_key = PyUnicode_InternFromString("jt");
    static auto* context_key = PyUnicode_InternFromString("_torch_compat_install_context");
    static auto* state_key = PyUnicode_InternFromString("state");
    static auto* var_key = PyUnicode_InternFromString("Var");
    if (!cache_key || !backend_key || !context_key || !state_key || !var_key)
        return PyErr_NoMemory();
    auto* globals = PyModule_GetDict(owner);
    auto* cache = PyDict_GetItemWithError(globals, cache_key);
    if (!cache || !PyDict_CheckExact(cache)) return nullptr;
    auto* backend = PyDict_GetItemWithError(globals, backend_key);
    if (!backend) return nullptr;
    auto* entry = PyDict_GetItemWithError(cache, backend);
    if (!entry || !PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 2) return nullptr;
    auto* target = PyTuple_GET_ITEM(entry, 0);
    auto* context = PyTuple_GET_ITEM(entry, 1);
    if (context == Py_None || !PyModule_Check(target)
            || PyDict_GetItemWithError(PyModule_GetDict(target), context_key) != context)
        return nullptr;
    Py_INCREF(context);
    auto* state = PyObject_GetAttr(context, state_key);
    Py_DECREF(context);
    if (!state) return nullptr;
    auto* type = PyDict_CheckExact(state) ? PyDict_GetItemWithError(state, var_key) : nullptr;
    Py_XINCREF(type);
    Py_DECREF(state);
    return type;
}

int tensor_instance(PyObject* value, PyObject* type) {
    if (reinterpret_cast<PyObject*>(Py_TYPE(value)) == type) return 1;
    // Bypass descriptor calls only for the default instance protocol.
    // A proxy can report a different __class__ through a descriptor or
    // custom attribute access even when its real type is unrelated.
    static auto* hook = PyUnicode_InternFromString("__instancecheck__");
    static auto* cls = PyUnicode_InternFromString("__class__");
    if (!hook || !cls) return -1;
    static auto* builtin = _PyType_Lookup(&PyType_Type, hook);
    static auto* default_class = _PyType_Lookup(&PyBaseObject_Type, cls);
    if (PyType_Check(type) && builtin && _PyType_Lookup(Py_TYPE(type), hook) == builtin) {
        auto* actual = Py_TYPE(value);
        if (PyType_IsSubtype(actual, reinterpret_cast<PyTypeObject*>(type))) return 1;
        if (actual->tp_getattro == PyObject_GenericGetAttr && default_class
                && _PyType_Lookup(actual, cls) == default_class) return 0;
    }
    return PyObject_IsInstance(value, type);
}

PyObject* fast_is_tensor(PyObject* owner, PyObject* const* args,
                         Py_ssize_t nargs, PyObject* kwnames) {
    if (nargs == 1 && !kwnames) {
        if (auto* type = active_tensor_type(owner)) {
            int result = tensor_instance(args[0], type);
            Py_DECREF(type);
            return result < 0 ? nullptr : PyBool_FromLong(result);
        }
        if (PyErr_Occurred()) return nullptr;
    }
    auto* slow = PyObject_GetAttrString(owner, "_python_is_tensor");
    if (!slow) return nullptr;
    auto* result = PyObject_Vectorcall(slow, args, nargs, kwnames);
    Py_DECREF(slow);
    return result;
}

} // namespace

PyObject* make_fast_is_tensor(PyObject* owner) {
    if (!PyModule_Check(owner))
        throw std::runtime_error("_make_fast_is_tensor requires an installer module");
    static PyMethodDef def = {
        "is_tensor", reinterpret_cast<PyCFunction>(fast_is_tensor), METH_FASTCALL | METH_KEYWORDS,
        "is_tensor($module, /, value)\n--\n\nTest membership in the active frontend Tensor type."
    };
    PyObjHolder name(PyModule_GetNameObject(owner));
    return PyCFunction_NewEx(&def, owner, name.obj);
}

namespace {

// C++ context manager for torch.no_grad() / torch.enable_grad() /
// torch.inference_mode(). Uses an inline 64-entry bitstack on the owning
// thread (zero heap allocation on the common single-thread path) plus a
// thread_local side map keyed by (ctx, generation) whenever another thread
// enters the same shared ctx instance concurrently, keeping thread-local
// gradient and inference-mode states 100% isolated across threads.
// During inference, Torch's public grad switch can be on even though
// recording must stay off. Keep the override here, at mode transitions, so
// neither tensor creation nor operators need an extra recording check.
static thread_local bool inference_grad_enabled = false;

struct FastGradModeCtx {
    PyObject_HEAD
    uint64_t owner_tid;
    uint64_t generation;
    uint64_t saved_bits;
    uint64_t saved_inf_bits;
    int depth;
    bool target_no_grad;
    bool shared;
    int mode;  // 0=no_grad, 1=enable_grad, 2=inference_mode
};

struct GradModeThreadStack {
    uint64_t generation = 0;
    uint64_t saved_bits = 0;
    uint64_t saved_inf_bits = 0;
    int depth = 0;
};

static thread_local std::unordered_map<const FastGradModeCtx*, GradModeThreadStack> tls_shared_grad_stacks;
static uint64_t grad_ctx_next_generation = 1;

constexpr int kGradCtxFreelistCap = 32;
static FastGradModeCtx* grad_ctx_freelist[3][kGradCtxFreelistCap];
static int grad_ctx_freelist_len[3] = {};
static PyTypeObject grad_types[3] = {
    {PyVarObject_HEAD_INIT(nullptr, 0)},
    {PyVarObject_HEAD_INIT(nullptr, 0)},
    {PyVarObject_HEAD_INIT(nullptr, 0)},
};

static void fast_grad_ctx_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
    if (PREDICT_BRANCH_NOT_TAKEN(self->shared)) tls_shared_grad_stacks.erase(self);
    const int mode = self->mode;
    // Python subclasses can have extra slots, a dict and a GC header.
    if (Py_TYPE(self_obj) == &grad_types[mode] && grad_ctx_freelist_len[mode] < kGradCtxFreelistCap) {
        grad_ctx_freelist[mode][grad_ctx_freelist_len[mode]++] = self;
        return;
    }
    Py_TYPE(self_obj)->tp_free(self_obj);
}

static PyObject* fast_grad_ctx_enter(PyObject* self_obj, PyObject* Py_UNUSED(ignored)) {
    try {
        auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
        const uint64_t tid = static_cast<uint64_t>(PyThreadState_GetID(PyThreadState_Get()));
        const bool prev_inf = is_inference_mode_enabled();
        bool& no_grad = runtime_flag_no_grad();
        const bool prev = prev_inf ? !inference_grad_enabled : no_grad;
        if (!PREDICT_BRANCH_NOT_TAKEN(tid != self->owner_tid)) {
            if (PREDICT_BRANCH_NOT_TAKEN(self->depth >= 64)) {
                PyErr_SetString(PyExc_RuntimeError, "grad mode context nesting depth exceeded 64");
                return nullptr;
            }
            if (prev) self->saved_bits |= (uint64_t(1) << self->depth);
            else self->saved_bits &= ~(uint64_t(1) << self->depth);
            if (prev_inf) self->saved_inf_bits |= (uint64_t(1) << self->depth);
            else self->saved_inf_bits &= ~(uint64_t(1) << self->depth);
            self->depth += 1;
        } else {
            self->shared = true;
            auto& slot = tls_shared_grad_stacks[self];
            if (slot.generation != self->generation) {
                slot.generation = self->generation;
                slot.saved_bits = 0;
                slot.saved_inf_bits = 0;
                slot.depth = 0;
            }
            if (PREDICT_BRANCH_NOT_TAKEN(slot.depth >= 64)) {
                PyErr_SetString(PyExc_RuntimeError, "grad mode context nesting depth exceeded 64");
                return nullptr;
            }
            if (prev) slot.saved_bits |= (uint64_t(1) << slot.depth);
            else slot.saved_bits &= ~(uint64_t(1) << slot.depth);
            if (prev_inf) slot.saved_inf_bits |= (uint64_t(1) << slot.depth);
            else slot.saved_inf_bits &= ~(uint64_t(1) << slot.depth);
            slot.depth += 1;
        }
        const bool inference = self->mode == 2 ? self->target_no_grad : prev_inf;
        if (self->mode == 2) set_inference_mode_enabled(inference);
        if (inference) inference_grad_enabled = !self->target_no_grad;
        set_runtime_no_grad_with_probe(no_grad, inference || self->target_no_grad);
        Py_RETURN_NONE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in grad mode enter");
        return nullptr;
    }
}

static inline void restore_grad_mode(int mode, uint64_t bits, uint64_t inf_bits, int depth) {
    const bool disabled = (bits >> depth) & 1u;
    const bool inference = (inf_bits >> depth) & 1u;
    if (mode == 2) set_inference_mode_enabled(inference);
    if (inference) inference_grad_enabled = !disabled;
    set_runtime_no_grad_with_probe(runtime_flag_no_grad(), inference || disabled);
}

static PyObject* fast_grad_ctx_exit(PyObject* self_obj, PyObject* const* args, Py_ssize_t nargs) {
    (void)args; (void)nargs;
    try {
        auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
        const uint64_t tid = static_cast<uint64_t>(PyThreadState_GetID(PyThreadState_Get()));
        if (!PREDICT_BRANCH_NOT_TAKEN(tid != self->owner_tid)) {
            if (self->depth > 0) {
                self->depth -= 1;
                restore_grad_mode(self->mode, self->saved_bits, self->saved_inf_bits, self->depth);
            }
        } else {
            auto it = tls_shared_grad_stacks.find(self);
            if (it != tls_shared_grad_stacks.end()
                    && it->second.generation == self->generation
                    && it->second.depth > 0) {
                it->second.depth -= 1;
                restore_grad_mode(self->mode, it->second.saved_bits, it->second.saved_inf_bits, it->second.depth);
                if (it->second.depth == 0) {
                    tls_shared_grad_stacks.erase(it);
                }
            }
        }
        Py_RETURN_FALSE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in grad mode exit");
        return nullptr;
    }
}

// The Python decorator helper is needed only when decorating a function.
static PyObject* fast_grad_ctx_call(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* func;
    static const char* names[] = {"func", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O", const_cast<char**>(names), &func))
        return nullptr;
    return PyObject_CallMethod(self, "_decorate", "(O)", func);
}

static PyObject* fast_grad_ctx_clone(PyObject* self, PyObject*) {
    auto* ctx = reinterpret_cast<FastGradModeCtx*>(self);
    auto* cls = reinterpret_cast<PyObject*>(Py_TYPE(self));
    if (ctx->mode == 2)
        return PyObject_CallOneArg(cls, ctx->target_no_grad ? Py_True : Py_False);
    return PyObject_CallNoArgs(cls);
}

static PyObject* fast_grad_ctx_mode(PyObject* self, void*) {
    return PyBool_FromLong(reinterpret_cast<FastGradModeCtx*>(self)->target_no_grad);
}

static PyGetSetDef inference_getset[] = {
    {"mode", fast_grad_ctx_mode, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyMethodDef fast_grad_ctx_methods[] = {
    {"__enter__", fast_grad_ctx_enter, METH_NOARGS, nullptr},
    {"__exit__", reinterpret_cast<PyCFunction>(fast_grad_ctx_exit), METH_FASTCALL, nullptr},
    {"clone", fast_grad_ctx_clone, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

template<int mode>
static PyObject* new_grad_ctx(PyTypeObject* type, PyObject* args, PyObject* kwargs) {
    bool disabled = mode != 1;
    PyObject* func = nullptr;
    if (PyTuple_GET_SIZE(args) || (kwargs && PyDict_GET_SIZE(kwargs))) {
        static const char* names[] = {mode == 2 ? "mode" : "orig_func", nullptr};
        PyObject* arg;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O", const_cast<char**>(names), &arg))
            return nullptr;
        if (mode == 2 && PyBool_Check(arg)) {
            disabled = arg == Py_True;
        } else if (arg == Py_None && mode == 0) {
            PyErr_SetString(PyExc_TypeError, "no_grad.__init__() takes no arguments");
            return nullptr;
        } else if (mode != 1 || arg != Py_None) {
            func = arg;
        }
    }

    FastGradModeCtx* obj;
    if (type == &grad_types[mode] && grad_ctx_freelist_len[mode] > 0) {
        obj = grad_ctx_freelist[mode][--grad_ctx_freelist_len[mode]];
        Py_SET_REFCNT(obj, 1);
    } else {
        obj = reinterpret_cast<FastGradModeCtx*>(type->tp_alloc(type, 0));
        if (!obj) return nullptr;
    }
    obj->owner_tid = static_cast<uint64_t>(PyThreadState_GetID(PyThreadState_Get()));
    obj->generation = grad_ctx_next_generation++;
    obj->saved_bits = 0;
    obj->saved_inf_bits = 0;
    obj->depth = 0;
    obj->target_no_grad = disabled;
    obj->shared = false;
    obj->mode = mode;
    auto* ctx = reinterpret_cast<PyObject*>(obj);
    if (!func) return ctx;
    PyObjHolder holder(ctx);
    return PyObject_CallOneArg(ctx, func);
}

} // namespace

bool torch_grad_enabled() {
    return is_inference_mode_enabled() ? inference_grad_enabled : !runtime_flag_no_grad();
}

bool set_current_grad_create_graph(bool enabled) {
    const bool previous = current_grad_create_graph();
    set_grad_create_graph(enabled);
    return previous;
}

void set_inference_grad_enabled(bool enabled) {
    inference_grad_enabled = enabled;
}

PyObject* make_fast_grad_mode(PyObject* decorate, int mode) {
    if (!PyCallable_Check(decorate) || mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_TypeError, "expected a decorator helper and a grad mode id");
        return nullptr;
    }
    static const char* names[] = {
        "torch.autograd.grad_mode.no_grad", "torch.autograd.grad_mode.enable_grad",
        "torch.autograd.grad_mode.inference_mode",
    };
    static const char* docs[] = {
        "no_grad()\n--\n\nDisable gradient calculation.",
        "enable_grad(orig_func=None)\n--\n\nEnable gradient calculation.",
        "inference_mode(mode=True)\n--\n\nEnable or disable inference mode.",
    };
    static newfunc constructors[] = {new_grad_ctx<0>, new_grad_ctx<1>, new_grad_ctx<2>};
    auto* type = &grad_types[mode];
    if (!(type->tp_flags & Py_TPFLAGS_READY)) {
        type->tp_name = names[mode];
        type->tp_doc = docs[mode];
        type->tp_basicsize = sizeof(FastGradModeCtx);
        type->tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
        type->tp_new = constructors[mode];
        type->tp_dealloc = fast_grad_ctx_dealloc;
        type->tp_call = fast_grad_ctx_call;
        type->tp_methods = fast_grad_ctx_methods;
        if (mode == 2) type->tp_getset = inference_getset;
        if (PyType_Ready(type) < 0) return nullptr;
    }
    if (PyDict_SetItemString(type->tp_dict, "_decorate", decorate) < 0) return nullptr;
    PyType_Modified(type);
    Py_INCREF(type);
    return reinterpret_cast<PyObject*>(type);
}

} // namespace jittor
