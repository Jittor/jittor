#include "bindings/pyjt/py_serving_ops.h"
#include "bindings/pyjt/py_replay_common.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/executor.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/graph_pool.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, auto_flush_ops);
DECLARE_FLAG(int64, auto_flush_bytes);

using namespace py_replay_detail;

namespace {

constexpr const char* kFastGraphReplayCapsule = "jittor.fast_graph_replay";

struct FastBindingEntry {
    PyObject* child_ref = nullptr; // owned weakref
    bool expected_mode = true;
    PyObject* expected_keys = nullptr; // owned frozenset
    vector<std::pair<PyObject*, PyObject*>> var_slots; // owned key, owned Var
    vector<std::pair<PyObject*, PyObject*>> mod_slots; // owned key, owned weakref
    vector<PyObject*> none_slots; // owned keys
    vector<PyObject*> other_keys; // owned keys

    FastBindingEntry() = default;
    FastBindingEntry(const FastBindingEntry&) = delete;
    FastBindingEntry& operator=(const FastBindingEntry&) = delete;
    FastBindingEntry(FastBindingEntry&& o) noexcept
        : child_ref(o.child_ref), expected_mode(o.expected_mode),
          expected_keys(o.expected_keys), var_slots(move(o.var_slots)),
          mod_slots(move(o.mod_slots)), none_slots(move(o.none_slots)),
          other_keys(move(o.other_keys)) {
        o.child_ref = nullptr;
        o.expected_keys = nullptr;
    }
    ~FastBindingEntry() {
        Py_XDECREF(child_ref);
        Py_XDECREF(expected_keys);
        for (auto& kv : var_slots) { Py_XDECREF(kv.first); Py_XDECREF(kv.second); }
        for (auto& kv : mod_slots) { Py_XDECREF(kv.first); Py_XDECREF(kv.second); }
        for (auto* k : none_slots) Py_XDECREF(k);
        for (auto* k : other_keys) Py_XDECREF(k);
    }
};

struct FastBindingContainer {
    enum class Kind : uint8_t { Layers, Params, ValuesDict, ValuesList };
    PyObject* child_ref = nullptr; // owned weakref
    Kind kind = Kind::Layers;
    PyObject* attr_key = nullptr; // owned interned attr name
    vector<PyObject*> keys; // owned keys (empty for ValuesList)
    vector<PyObject*> vals; // owned values (weakrefs for Module entries in Layers)
    vector<uint8_t> val_is_weakref;

    FastBindingContainer() = default;
    FastBindingContainer(const FastBindingContainer&) = delete;
    FastBindingContainer& operator=(const FastBindingContainer&) = delete;
    FastBindingContainer(FastBindingContainer&& o) noexcept
        : child_ref(o.child_ref), kind(o.kind), attr_key(o.attr_key),
          keys(move(o.keys)), vals(move(o.vals)), val_is_weakref(move(o.val_is_weakref)) {
        o.child_ref = nullptr;
        o.attr_key = nullptr;
    }
    ~FastBindingContainer() {
        Py_XDECREF(child_ref);
        Py_XDECREF(attr_key);
        for (auto* k : keys) Py_XDECREF(k);
        for (auto* v : vals) Py_XDECREF(v);
    }
};

struct FastGraphParam {
    PyObject* holder_obj = nullptr;
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct FastGraphReplay {
    int64 graph_handle = 0;
    int expected_amp_reg = 0;
    bool expected_autocast = false;
    int64 output_bytes = 0;
    int64 pending_out_bytes = 0;
    int output_kind = 3; // 0=single var, 1=tuple, 2=list, 3=list for _rebuild

    PyObject* module_cls = nullptr;
    PyObject* autocast_state = nullptr;

    vector<FastArgSlot> pos_slots;
    vector<FastKwargSlot> kw_slots;
    vector<PyObject*> target_objs;
    vector<VarHolder*> targets;
    vector<PyObject*> cap_output_objs;
    vector<VarHolder*> cap_outputs;
    vector<PyObject*> graph_out_objs;
    vector<VarHolder*> graph_outs;
    vector<PyTypeObject*> graph_out_types;
    vector<FastGraphParam> params;
    vector<FastBindingEntry> binding_entries;
    vector<FastBindingContainer> binding_containers;

    ~FastGraphReplay() {
        Py_XDECREF(module_cls);
        Py_XDECREF(autocast_state);
        for (auto* o : target_objs) Py_XDECREF(o);
        for (auto* o : cap_output_objs) Py_XDECREF(o);
        for (auto* o : graph_out_objs) Py_XDECREF(o);
        for (auto& p : params) Py_XDECREF(p.holder_obj);
    }
};

void fast_graph_replay_destructor(PyObject* capsule) {
    auto* state = static_cast<FastGraphReplay*>(
        PyCapsule_GetPointer(capsule, kFastGraphReplayCapsule));
    delete state;
}

bool match_graph_call_args(const FastGraphReplay& state, PyObject* args, PyObject* kwargs,
                           vector<VarHolder*>* given) {
    if (!PyTuple_Check(args) || PyTuple_GET_SIZE(args) != (Py_ssize_t)state.pos_slots.size())
        return false;
    if (kwargs == nullptr || kwargs == Py_None) {
        if (!state.kw_slots.empty()) return false;
    } else {
        if (!PyDict_Check(kwargs)
                || PyDict_GET_SIZE(kwargs) != (Py_ssize_t)state.kw_slots.size())
            return false;
    }
    for (size_t i = 0; i < state.pos_slots.size(); ++i) {
        if (!match_arg_slot(PyTuple_GET_ITEM(args, i), state.pos_slots[i], false, given))
            return false;
    }
    if (!state.kw_slots.empty()) {
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        size_t idx = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            if (idx >= state.kw_slots.size()) return false;
            const auto& kw = state.kw_slots[idx];
            if (!same_scalar_or_key(key, kw.key)) return false;
            if (!match_arg_slot(val, kw.slot, false, given)) return false;
            ++idx;
        }
        if (idx != state.kw_slots.size()) return false;
    }
    return true;
}

bool read_torch_autocast_active(PyObject* autocast_state) {
    static PyObject* kActive = PyUnicode_InternFromString("active");
    PyObject* attr = PyObject_GetAttr(autocast_state, kActive);
    if (!attr) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            return false;
        }
        PyErr_Clear();
        return false;
    }
    int truth = PyObject_IsTrue(attr);
    Py_DECREF(attr);
    if (truth < 0) { PyErr_Clear(); return false; }
    return truth == 1;
}

PyObject* cached_ordered_dict_type() {
    static PyObject* od_type = nullptr;
    static bool looked_up = false;
    if (!looked_up) {
        looked_up = true;
        PyObject* mod = PyImport_ImportModule("collections");
        if (mod) {
            od_type = PyObject_GetAttrString(mod, "OrderedDict");
            Py_DECREF(mod);
        }
        if (PyErr_Occurred()) PyErr_Clear();
    }
    return od_type;
}

bool verify_fast_graph_bindings(const FastGraphReplay& state) {
    static PyObject* kIsTrain = PyUnicode_InternFromString("is_train");
    PyObject* module_cls = state.module_cls;

    for (const auto& e : state.binding_entries) {
        PyObject* child = PyWeakref_GetObject(e.child_ref);
        if (!child || child == Py_None) return false;
        PyObject** dptr = _PyObject_GetDictPtr(child);
        if (!dptr || !*dptr || !PyDict_Check(*dptr)) return false;
        PyObject* attrs = *dptr;

        PyObject* tr = PyDict_GetItem(attrs, kIsTrain);
        bool cur_mode = true;
        if (tr) {
            if (PyBool_Check(tr)) {
                cur_mode = (tr == Py_True);
            } else {
                Py_INCREF(tr);
                PyObjHolder tr_guard(tr);
                int t = PyObject_IsTrue(tr);
                if (t < 0) { PyErr_Clear(); return false; }
                cur_mode = (t == 1);
            }
        }
        if (cur_mode != e.expected_mode) return false;

        Py_ssize_t present = 0;
        for (const auto& kv : e.var_slots) {
            if (PyDict_GetItem(attrs, kv.first) != kv.second) return false;
            ++present;
        }
        for (const auto& kv : e.mod_slots) {
            PyObject* mod = PyWeakref_GetObject(kv.second);
            if (!mod || mod == Py_None) return false;
            if (PyDict_GetItem(attrs, kv.first) != mod) return false;
            ++present;
        }
        for (PyObject* k : e.none_slots) {
            if (PyDict_GetItem(attrs, k) != Py_None) return false;
            ++present;
        }
        for (PyObject* k : e.other_keys) {
            PyObject* v = PyDict_GetItem(attrs, k);
            if (v) {
                if (PyObject_TypeCheck(v, &PyjtVarHolder.ht_type)) return false;
                Py_INCREF(v);
                PyObjHolder v_guard(v);
                int is_mod = PyObject_IsInstance(v, module_cls);
                if (is_mod != 0) {
                    if (is_mod < 0) PyErr_Clear();
                    return false;
                }
                ++present;
            }
        }
        if (present != PyDict_GET_SIZE(attrs)) {
            SmallVector<PyObject*, 8> extra_vals;
            struct DecrefExtras {
                SmallVector<PyObject*, 8>& vals;
                ~DecrefExtras() { for (PyObject* o : vals) Py_DECREF(o); }
            } extras_guard{extra_vals};
            PyObject *k = nullptr, *v = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(attrs, &pos, &k, &v)) {
                int in_exp = PySet_Contains(e.expected_keys, k);
                if (in_exp < 0) { PyErr_Clear(); return false; }
                if (in_exp == 0) {
                    if (PyObject_TypeCheck(v, &PyjtVarHolder.ht_type)) return false;
                    Py_INCREF(v);
                    extra_vals.push_back(v);
                }
            }
            for (PyObject* ev : extra_vals) {
                int is_mod = PyObject_IsInstance(ev, module_cls);
                if (is_mod != 0) {
                    if (is_mod < 0) PyErr_Clear();
                    return false;
                }
            }
        }
    }

    PyObject* od_type = cached_ordered_dict_type();
    for (const auto& c : state.binding_containers) {
        PyObject* child = PyWeakref_GetObject(c.child_ref);
        if (!child || child == Py_None) return false;
        PyObject** dptr = _PyObject_GetDictPtr(child);
        if (!dptr || !*dptr || !PyDict_Check(*dptr)) return false;
        PyObject* cur = PyDict_GetItem(*dptr, c.attr_key);
        if (!cur) return false;

        if (c.kind == FastBindingContainer::Kind::ValuesList) {
            if (!PyList_Check(cur) || PyList_GET_SIZE(cur) != (Py_ssize_t)c.vals.size())
                return false;
            for (size_t i = 0; i < c.vals.size(); ++i) {
                if (PyList_GET_ITEM(cur, i) != c.vals[i]) return false;
            }
        } else if (PyDict_CheckExact(cur)) {
            if (PyDict_GET_SIZE(cur) != (Py_ssize_t)c.keys.size())
                return false;
            PyObject *k = nullptr, *v = nullptr;
            Py_ssize_t pos = 0;
            size_t idx = 0;
            while (PyDict_Next(cur, &pos, &k, &v)) {
                if (idx >= c.keys.size()) return false;
                if (!same_scalar_or_key(k, c.keys[idx])) return false;
                if (c.val_is_weakref[idx]) {
                    PyObject* exp = PyWeakref_GetObject(c.vals[idx]);
                    if (!exp || exp == Py_None || v != exp) return false;
                } else {
                    if (v != c.vals[idx]) return false;
                }
                ++idx;
            }
            if (idx != c.keys.size()) return false;
        } else if (od_type && reinterpret_cast<PyObject*>(Py_TYPE(cur)) == od_type) {
            // OrderedDict stores its logical order in a linked list separate
            // from the underlying dict hash table, so iterate via OrderedDict's
            // own iterator to detect move_to_end() reorderings (e.g. nn.Sequential).
            if (PyDict_GET_SIZE(cur) != (Py_ssize_t)c.keys.size())
                return false;
            PyObject* iter_raw = PyObject_GetIter(cur);
            if (!iter_raw) { PyErr_Clear(); return false; }
            PyObjHolder iter(iter_raw);
            size_t idx = 0;
            while (true) {
                PyObject* k_raw = PyIter_Next(iter.obj);
                if (!k_raw) {
                    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
                    break;
                }
                PyObjHolder k_hold(k_raw);
                if (idx >= c.keys.size()) return false;
                if (!same_scalar_or_key(k_hold.obj, c.keys[idx])) return false;
                PyObject* v = PyDict_GetItem(cur, k_hold.obj);
                if (!v) return false;
                if (c.val_is_weakref[idx]) {
                    PyObject* exp = PyWeakref_GetObject(c.vals[idx]);
                    if (!exp || exp == Py_None || v != exp) return false;
                } else {
                    if (v != c.vals[idx]) return false;
                }
                ++idx;
            }
            if (idx != c.keys.size()) return false;
        } else {
            // Custom dict subclass: fall back to Python _ModuleBindings.valid().
            return false;
        }
    }
    return true;
}

bool verify_fast_graph_guards(const FastGraphReplay& state, PyObject* args, PyObject* kwargs,
                              vector<VarHolder*>* given) {
    for (VarHolder* out_h : state.cap_outputs) {
        if (out_h->var->is_finished()) return false;
    }
    if (!match_graph_call_args(state, args, kwargs, given)) return false;
    if (amp_reg != state.expected_amp_reg) return false;
    if (read_torch_autocast_active(state.autocast_state) != state.expected_autocast)
        return false;
    if (!verify_fast_graph_bindings(state)) return false;
    for (const auto& p : state.params) {
        Var* v = p.holder->var;
        if (reinterpret_cast<int64>(v) != p.var_ptr || uint64(v->id) != p.var_id)
            return false;
        auto tok = v->storage_version_token();
        if (tok->identity != p.identity
                || tok->value.load(std::memory_order_relaxed) != p.version)
            return false;
    }
    return true;
}

} // namespace

PyObject* build_fast_graph_replay(
    int64 graph_handle, PyObject* pos_args, PyObject* kwargs,
    PyObject* targets, PyObject* cap_outputs, PyObject* graph_outs,
    PyObject* params, PyObject* binding_entries, PyObject* binding_containers,
    PyObject* module_cls, PyObject* autocast_state,
    int expected_amp_reg, bool expected_autocast,
    int64 output_bytes, int output_kind) {
    if (!graph_handle || output_kind < 0 || output_kind > 3) Py_RETURN_NONE;
    if (!PyTuple_Check(pos_args)) Py_RETURN_NONE;
    if (kwargs != Py_None && !PyDict_Check(kwargs)) Py_RETURN_NONE;
    if (!module_cls || module_cls == Py_None || !autocast_state || autocast_state == Py_None)
        Py_RETURN_NONE;

    unique_ptr<FastGraphReplay> state(new FastGraphReplay());
    state->graph_handle = graph_handle;
    state->expected_amp_reg = expected_amp_reg;
    state->expected_autocast = expected_autocast;
    state->output_bytes = output_bytes;
    state->output_kind = output_kind;
    Py_INCREF(module_cls);
    state->module_cls = module_cls;
    Py_INCREF(autocast_state);
    state->autocast_state = autocast_state;

    int next_input_idx = 0;
    std::unordered_map<VarHolder*, int> seen_vars;
    Py_ssize_t n_pos = PyTuple_GET_SIZE(pos_args);
    state->pos_slots.reserve(n_pos);
    for (Py_ssize_t i = 0; i < n_pos; ++i) {
        FastArgSlot slot;
        if (!build_arg_slot(PyTuple_GET_ITEM(pos_args, i), next_input_idx, seen_vars, slot))
            Py_RETURN_NONE;
        state->pos_slots.push_back(move(slot));
    }
    if (kwargs != Py_None) {
        Py_ssize_t n_kw = PyDict_GET_SIZE(kwargs);
        state->kw_slots.reserve(n_kw);
        PyObject *key = nullptr, *val = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            if (!PyUnicode_CheckExact(key)) Py_RETURN_NONE;
            FastKwargSlot kw;
            if (!build_arg_slot(val, next_input_idx, seen_vars, kw.slot)) Py_RETURN_NONE;
            Py_INCREF(key);
            kw.key = key;
            state->kw_slots.push_back(move(kw));
        }
    }

    auto collect_var_holders = [](PyObject* seq_obj, vector<PyObject*>& objs,
                                  vector<VarHolder*>& ptrs) -> bool {
        NullablePyObj seq(PySequence_Fast(seq_obj, "var sequence"));
        if (!seq.obj) { PyErr_Clear(); return false; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        objs.reserve(n);
        ptrs.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type)) return false;
            Py_INCREF(items[i]);
            objs.push_back(items[i]);
            ptrs.push_back(GET_RAW_PTR(VarHolder, items[i]));
        }
        return true;
    };

    if (!collect_var_holders(targets, state->target_objs, state->targets)) Py_RETURN_NONE;
    if ((int)state->targets.size() != next_input_idx) Py_RETURN_NONE;
    if (!collect_var_holders(cap_outputs, state->cap_output_objs, state->cap_outputs))
        Py_RETURN_NONE;
    if (!collect_var_holders(graph_outs, state->graph_out_objs, state->graph_outs))
        Py_RETURN_NONE;
    if (state->cap_outputs.size() != state->graph_outs.size()) Py_RETURN_NONE;
    if (output_kind == 0 && state->graph_outs.size() != 1) Py_RETURN_NONE;
    state->graph_out_types.reserve(state->graph_out_objs.size());
    for (PyObject* o : state->graph_out_objs) state->graph_out_types.push_back(Py_TYPE(o));

    // Parse cap.params: sequence of (holder, var_ptr, saved_storage_version)
    {
        NullablePyObj seq(PySequence_Fast(params, "params"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->params.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj entry(PySequence_Fast(items[i], "param"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 3) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** p = PySequence_Fast_ITEMS(entry.obj);
            if (!PyObject_TypeCheck(p[0], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            int64 ptr = PyLong_AsLongLong(p[1]);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            FastGraphParam fp;
            if (!parse_version3(p[2], fp.var_id, fp.identity, fp.version)) Py_RETURN_NONE;
            Py_INCREF(p[0]);
            fp.holder_obj = p[0];
            fp.holder = GET_RAW_PTR(VarHolder, p[0]);
            fp.var_ptr = ptr;
            state->params.push_back(fp);
        }
    }

    // Parse _ModuleBindings.entries
    {
        NullablePyObj seq(PySequence_Fast(binding_entries, "binding_entries"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->binding_entries.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj entry(PySequence_Fast(items[i], "binding_entry"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 8) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** f = PySequence_Fast_ITEMS(entry.obj);
            if (!PyWeakref_CheckRef(f[0])) Py_RETURN_NONE;
            int fast_mode = PyObject_IsTrue(f[1]);
            int mode = PyObject_IsTrue(f[2]);
            if (fast_mode != 1 || mode < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            if (f[3] == Py_None || !PyAnySet_Check(f[3])) Py_RETURN_NONE;

            FastBindingEntry be;
            Py_INCREF(f[0]); be.child_ref = f[0];
            be.expected_mode = (mode != 0);
            Py_INCREF(f[3]); be.expected_keys = f[3];

            NullablePyObj vs(PySequence_Fast(f[4], "var_slots"));
            NullablePyObj ms(PySequence_Fast(f[5], "mod_slots"));
            NullablePyObj ns(PySequence_Fast(f[6], "none_slots"));
            NullablePyObj os(PySequence_Fast(f[7], "other_keys"));
            if (!vs.obj || !ms.obj || !ns.obj || !os.obj) { PyErr_Clear(); Py_RETURN_NONE; }

            Py_ssize_t nv = PySequence_Fast_GET_SIZE(vs.obj);
            be.var_slots.reserve(nv);
            for (Py_ssize_t j = 0; j < nv; ++j) {
                NullablePyObj kv(PySequence_Fast(PySequence_Fast_GET_ITEM(vs.obj, j), "kv"));
                if (!kv.obj || PySequence_Fast_GET_SIZE(kv.obj) != 2) {
                    PyErr_Clear(); Py_RETURN_NONE;
                }
                PyObject* k = PySequence_Fast_GET_ITEM(kv.obj, 0);
                PyObject* v = PySequence_Fast_GET_ITEM(kv.obj, 1);
                Py_INCREF(k); Py_INCREF(v);
                be.var_slots.emplace_back(k, v);
            }

            Py_ssize_t nm = PySequence_Fast_GET_SIZE(ms.obj);
            be.mod_slots.reserve(nm);
            for (Py_ssize_t j = 0; j < nm; ++j) {
                NullablePyObj kv(PySequence_Fast(PySequence_Fast_GET_ITEM(ms.obj, j), "kv"));
                if (!kv.obj || PySequence_Fast_GET_SIZE(kv.obj) != 2) {
                    PyErr_Clear(); Py_RETURN_NONE;
                }
                PyObject* k = PySequence_Fast_GET_ITEM(kv.obj, 0);
                PyObject* v = PySequence_Fast_GET_ITEM(kv.obj, 1);
                if (!PyWeakref_CheckRef(v)) Py_RETURN_NONE;
                Py_INCREF(k); Py_INCREF(v);
                be.mod_slots.emplace_back(k, v);
            }

            Py_ssize_t nn = PySequence_Fast_GET_SIZE(ns.obj);
            be.none_slots.reserve(nn);
            for (Py_ssize_t j = 0; j < nn; ++j) {
                PyObject* k = PySequence_Fast_GET_ITEM(ns.obj, j);
                Py_INCREF(k);
                be.none_slots.push_back(k);
            }

            Py_ssize_t no = PySequence_Fast_GET_SIZE(os.obj);
            be.other_keys.reserve(no);
            for (Py_ssize_t j = 0; j < no; ++j) {
                PyObject* k = PySequence_Fast_GET_ITEM(os.obj, j);
                Py_INCREF(k);
                be.other_keys.push_back(k);
            }
            state->binding_entries.push_back(move(be));
        }
    }

    // Parse _ModuleBindings.containers
    {
        NullablePyObj seq(PySequence_Fast(binding_containers, "binding_containers"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->binding_containers.reserve(n);
        static PyObject* kLayers = PyUnicode_InternFromString("layers");
        static PyObject* kParams = PyUnicode_InternFromString("params");
        static PyObject* kValues = PyUnicode_InternFromString("_values");
        for (Py_ssize_t i = 0; i < n; ++i) {
            NullablePyObj entry(PySequence_Fast(items[i], "binding_container"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 4) {
                PyErr_Clear(); Py_RETURN_NONE;
            }
            PyObject** f = PySequence_Fast_ITEMS(entry.obj);
            if (!PyWeakref_CheckRef(f[0]) || !PyUnicode_CheckExact(f[1])) Py_RETURN_NONE;
            const char* kind_s = PyUnicode_AsUTF8(f[1]);
            if (!kind_s) { PyErr_Clear(); Py_RETURN_NONE; }

            FastBindingContainer bc;
            Py_INCREF(f[0]); bc.child_ref = f[0];
            if (std::strcmp(kind_s, "layers") == 0) {
                bc.kind = FastBindingContainer::Kind::Layers;
                Py_INCREF(kLayers); bc.attr_key = kLayers;
            } else if (std::strcmp(kind_s, "params") == 0) {
                bc.kind = FastBindingContainer::Kind::Params;
                Py_INCREF(kParams); bc.attr_key = kParams;
            } else if (std::strcmp(kind_s, "_values_dict") == 0) {
                bc.kind = FastBindingContainer::Kind::ValuesDict;
                Py_INCREF(kValues); bc.attr_key = kValues;
            } else if (std::strcmp(kind_s, "_values_list") == 0) {
                bc.kind = FastBindingContainer::Kind::ValuesList;
                Py_INCREF(kValues); bc.attr_key = kValues;
            } else {
                Py_RETURN_NONE;
            }

            NullablePyObj vseq(PySequence_Fast(f[3], "vals"));
            if (!vseq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
            Py_ssize_t nv = PySequence_Fast_GET_SIZE(vseq.obj);
            bc.vals.reserve(nv);
            bc.val_is_weakref.reserve(nv);
            for (Py_ssize_t j = 0; j < nv; ++j) {
                PyObject* v = PySequence_Fast_GET_ITEM(vseq.obj, j);
                Py_INCREF(v);
                bc.vals.push_back(v);
                bool is_wr = (bc.kind == FastBindingContainer::Kind::Layers)
                    && PyWeakref_CheckRef(v);
                bc.val_is_weakref.push_back(is_wr ? 1 : 0);
            }

            if (bc.kind != FastBindingContainer::Kind::ValuesList) {
                NullablePyObj kseq(PySequence_Fast(f[2], "keys"));
                if (!kseq.obj || PySequence_Fast_GET_SIZE(kseq.obj) != nv) {
                    PyErr_Clear(); Py_RETURN_NONE;
                }
                bc.keys.reserve(nv);
                for (Py_ssize_t j = 0; j < nv; ++j) {
                    PyObject* k = PySequence_Fast_GET_ITEM(kseq.obj, j);
                    Py_INCREF(k);
                    bc.keys.push_back(k);
                }
            }
            state->binding_containers.push_back(move(bc));
        }
    }

    PyObject* cap = PyCapsule_New(
        state.get(), kFastGraphReplayCapsule, fast_graph_replay_destructor);
    if (!cap) return nullptr;
    state.release();
    return cap;
}

bool check_fast_graph_replay_auto(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    auto* state = static_cast<FastGraphReplay*>(
        PyCapsule_GetPointer(capsule, kFastGraphReplayCapsule));
    if (!state) { PyErr_Clear(); return false; }
    vector<VarHolder*> given(state->targets.size(), nullptr);
    return verify_fast_graph_guards(*state, args, kwargs, &given);
}

PyObject* try_fast_graph_replay(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    const BackendId accel = accelerator_backend_id();
    if (graph_capture_active() || state_capture_active()
            || !runtime_flag_use_cuda()
            || accel == BackendId::Cpu || !backend_graph_supported())
        Py_RETURN_NONE;
    auto* state = static_cast<FastGraphReplay*>(
        PyCapsule_GetPointer(capsule, kFastGraphReplayCapsule));
    if (!state) { PyErr_Clear(); Py_RETURN_NONE; }

    // Flush pending non-kept work BEFORE checking guards so any queued op that
    // mutates a captured parameter/buffer or finishes a captured output is
    // visible to verify_fast_graph_guards().
    if (state->pending_out_bytes >= (1LL << 20)) {
        const int64 flush_bytes = auto_flush_bytes;
        if (flush_bytes > 0 && auto_flush_ops > 0
                && state->pending_out_bytes >= flush_bytes) {
            state->pending_out_bytes = 0;
            flush_pending_non_kept_entry();
        }
    }

    const size_t n_inputs = state->targets.size();
    vector<VarHolder*> given(n_inputs, nullptr);
    if (!verify_fast_graph_guards(*state, args, kwargs, &given))
        Py_RETURN_NONE;

    const Device device{accel, current_device()};
    auto ready_on_device = [device](Var* value) {
        if (!value->is_finished() || !value->is_contiguous() || !value->size
                || !value->mem_ptr || !value->allocator
                || value->flag(VarFlags::_execution_failed))
            return false;
        const Device owner = allocation_device(value->allocator);
        return owner.backend == device.backend && owner.index == device.index;
    };
    auto overlaps = [](const Var* a, const Var* b) {
        auto x = reinterpret_cast<uintptr_t>(a->mem_ptr);
        auto y = reinterpret_cast<uintptr_t>(b->mem_ptr);
        return x <= y ? y - x < a->size : x - y < b->size;
    };

    const size_t n_outs = state->graph_outs.size();
    vector<VarPtr> outputs;
    outputs.reserve(n_outs);
    {
        ExecutorEntryScope entry;
        async_exec_wait();
        for (VarHolder* cap_out : state->cap_outputs) {
            if (cap_out->var->is_finished()) Py_RETURN_NONE;
        }
        if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;

        for (VarHolder* out_h : state->graph_outs) {
            if (!ready_on_device(out_h->var)) Py_RETURN_NONE;
        }

        vector<Var*> destinations;
        destinations.reserve(n_inputs);
        vector<Var*> pending;
        for (size_t i = 0; i < n_inputs; ++i) {
            VarHolder* target_h = state->targets[i];
            Var* target = target_h->var;
            Var* source = given[i]->var;
            if (target_h->is_view() || !ready_on_device(target)
                    || target->shape != source->shape || target->dtype() != source->dtype())
                Py_RETURN_NONE;
            destinations.push_back(target);
            if (ready_on_device(source)) continue;
            if (source->is_finished() || source->flag(VarFlags::_kept)
                    || source->flag(VarFlags::_execution_failed) || !source->is_contiguous()
                    || (source->device_id != device.index && source->device_id != -1)
                    || (source->placement.explicit_backend
                        && source->placement.device.backend != device.backend))
                Py_RETURN_NONE;
            pending.push_back(source);
        }

        if (!pending.empty()) {
            if (!saved_storage_readers(destinations).empty()) Py_RETURN_NONE;
            for (Var* source : pending) {
                auto owner = source->peek_storage_version();
                if (owner)
                    for (Var* target : destinations)
                        if (target->peek_storage_version() == owner) Py_RETURN_NONE;
            }
            struct KeepZeroScope {
                int previous = keep_graph;
                KeepZeroScope() { keep_graph = 0; }
                ~KeepZeroScope() { keep_graph = previous; }
            } keep_zero;
            materialize_step_values(pending, false);
            if (!std::all_of(pending.begin(), pending.end(), ready_on_device))
                Py_RETURN_NONE;
            for (VarHolder* out_h : state->cap_outputs) {
                if (out_h->var->is_finished()) Py_RETURN_NONE;
            }
            if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;
        }

        for (size_t i = 0; i < n_inputs; ++i)
            for (size_t j = 0; j < n_inputs; ++j)
                if (overlaps(destinations[i], given[j]->var)
                        || (i < j && overlaps(destinations[i], destinations[j])))
                    Py_RETURN_NONE;
        if (!destinations.empty() && !saved_storage_readers(destinations).empty())
            Py_RETURN_NONE;

        struct NoGradScope {
            bool previous = runtime_flag_no_grad();
            NoGradScope() { runtime_flag_no_grad() = true; }
            ~NoGradScope() { runtime_flag_no_grad() = previous; }
        } no_grad_scope;

        vector<VarPtr> held_sources;
        vector<VarPtr> held_targets;
        held_sources.reserve(n_inputs);
        held_targets.reserve(n_inputs);
        for (size_t i = 0; i < n_inputs; ++i) {
            state->targets[i]->check_inplace_autograd();
            held_targets.emplace_back(destinations[i]);
            held_sources.emplace_back(given[i]->var);
        }

        Allocator* regular_alloc = get_regular_allocator(device, false);
        // Pre-allocate snapshot output buffers on the caller's active stream
        // BEFORE entering the PTDS replay relay so returned tensors stay owned
        // by the caller's stream and any prior reuse on that stream is ordered
        // ahead of the PTDS output copy by `ptds_relay`'s entry event.
        for (size_t i = 0; i < n_outs; ++i) {
            Var* val = state->graph_outs[i]->var;
            VarPtr snap(val->shape, val->dtype());
            snap->placement = val->placement;
            snap->device_id = val->device_id;
            snap->set_stop_grad();
            CHECK(snap->alloc(regular_alloc));
            outputs.push_back(move(snap));
        }
        {
            struct StreamScope {
                int dev_index;
                explicit StreamScope(int d) : dev_index(d) {
                    backend_compute_stream_acquire();
                }
                ~StreamScope() {
                    if (dev_index >= 0 && dev_index < 64) {
                        try {
                            backend_compute_stream_release(1ull << dev_index);
                        } catch (const std::exception& error) {
                            LOGe << "Fast graph replay stream release failed: " << error.what();
                        }
                    }
                }
            } stream_scope(device.index);

            // Execute the entire replay transaction (input copies, CUDA graph
            // launch on PTDS, and output snapshot copies) atomically on PTDS
            // inside one event-fenced relay so user streams never race with
            // PTDS or with shared fixed graph buffers across streams.
            LegacyPerThreadStreamRelayScope ptds_relay(device.index);

            for (size_t i = 0; i < n_inputs; ++i) {
                state->targets[i]->record_inplace_write();
                if (held_targets[i]->mem_ptr != held_sources[i]->mem_ptr) {
                    backend_copy(held_targets[i]->mem_ptr, device, held_sources[i]->mem_ptr,
                                 device, held_targets[i]->size, true);
                }
            }

            int64 launch_scope = graph_pool_enter_launch(state->graph_handle);
            try {
                note_graph_launch_begin();
                backend_graph_launch(reinterpret_cast<void*>(state->graph_handle));
                note_graph_launch_end();
            } catch (...) {
                graph_pool_leave_launch(launch_scope);
                throw;
            }
            graph_pool_leave_launch(launch_scope);

            for (size_t i = 0; i < n_outs; ++i) {
                Var* val = state->graph_outs[i]->var;
                backend_copy(outputs[i]->mem_ptr, device, val->mem_ptr, device, val->size, true);
                outputs[i]->finish_pending_liveness();
            }
            ptds_relay.finish();
        }
    }

    state->pending_out_bytes += state->output_bytes;

    auto wrap_out = [&](size_t i) -> PyObject* {
        PyTensorFrontendScope frontend(state->graph_out_types[i]);
        return to_py_object<VarHolder*>(new VarHolder(move(outputs[i])));
    };

    if (state->output_kind == 0) return wrap_out(0);
    if (state->output_kind == 1) {
        PyObject* tup = PyTuple_New(n_outs);
        if (!tup) return nullptr;
        for (size_t i = 0; i < n_outs; ++i) {
            PyObject* item = wrap_out(i);
            if (!item) { Py_DECREF(tup); return nullptr; }
            PyTuple_SET_ITEM(tup, i, item);
        }
        return tup;
    }
    PyObject* lst = PyList_New(n_outs);
    if (!lst) return nullptr;
    for (size_t i = 0; i < n_outs; ++i) {
        PyObject* item = wrap_out(i);
        if (!item) { Py_DECREF(lst); return nullptr; }
        PyList_SET_ITEM(lst, i, item);
    }
    return lst;
}


} // namespace jittor
