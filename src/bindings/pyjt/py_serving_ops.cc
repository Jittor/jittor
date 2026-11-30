#include "bindings/pyjt/py_serving_ops.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/op.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "ops/composite/code_op.h"
#include "ops/composite/tape_op.h"
#include "ops/op_register.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/dispatch_context.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/graph_pool.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace jittor {

DECLARE_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace {
auto make_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    string&&, vector<string>&&, string&&, string&&, vector<string>&&, string&&,
    DataMap&&, string&&>("code");
}

PyObject* try_rms_norm_cuda(PyObject* x, PyObject* weight, PyObject* epsilon,
                           PyObject* source_fn) {
    if (amp_reg || !PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(weight, &PyjtVarHolder.ht_type)
            || !(PyFloat_CheckExact(epsilon) || PyLong_CheckExact(epsilon)))
        Py_RETURN_NONE;
    Var* input = GET_RAW_PTR(VarHolder, x)->var;
    Var* gamma = GET_RAW_PTR(VarHolder, weight)->var;
    if (!no_grad
            && ((!input->is_stop_grad() && !input->flag(VarFlags::_requires_grad_disabled))
                || (!gamma->is_stop_grad() && !gamma->flag(VarFlags::_requires_grad_disabled))))
        Py_RETURN_NONE;
    NanoString dt = input->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || gamma->dtype() != dt || !input->shape.size())
        Py_RETURN_NONE;
    for (int i = 0; i < input->shape.size(); ++i)
        if (input->shape[i] <= 0) Py_RETURN_NONE;
    int64 hidden = input->shape[input->shape.size()-1];
    if (hidden > 16384 || gamma->shape.size() != 1 || gamma->shape[0] != hidden)
        Py_RETURN_NONE;
    double eps = PyFloat_AsDouble(epsilon);
    if (PyErr_Occurred()) {
        // The Python contract declines an integer too large for a float.
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return nullptr;
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (!std::isfinite(eps) || eps <= 0) Py_RETURN_NONE;
    if (query_dispatch_context({input, gamma}).backend != "cuda") Py_RETURN_NONE;

    if (accelerator_backend_id() == BackendId::Cuda && has_op("fast_rms_norm")) {
        static auto make_fast_rms = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        return to_py_object<VarHolder*>(new VarHolder(make_fast_rms(input, gamma, eps)));
    }
    if (dt != ns_float32) Py_RETURN_NONE;

    int64 threads = 32;
    while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
    PyObjHolder source(PyObject_CallFunction(source_fn, "LLLd", (long long)hidden,
        (long long)threads, (long long)(threads/32), eps));
    if (!source.obj) return nullptr;
    Py_ssize_t length;
    const char* text = PyUnicode_AsUTF8AndSize(source.obj, &length);
    if (!text) return nullptr;

    PyTensorFrontendScope scope(x, nullptr, 0, false);
    // The generated code-op constructor normalizes storage strides, just as
    // jt.code does. Source text is owned and cached by the CUDA backend.
    // Pass eps via DataMap so different eps values share one compiled kernel.
    unique_ptr<VarHolder> result(new VarHolder(make_code(input->shape,
        input->dtype(), {input, gamma}, "", {}, "", string(text, length), {}, "",
        DataMap{{"eps", eps}}, "")));
    result->stop_grad();
    return to_py_object<VarHolder*>(result.release());
}

PyObject* try_snapshot_cuda_step_output(PyObject* source, bool allow_grad) {
    if ((!no_grad && !allow_grad) || state_capture_active() || graph_capture_active()
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    Var* value = GET_RAW_PTR(VarHolder, source)->var;
    if (!value->is_finished() || !value->is_contiguous() || !value->size
            || !value->mem_ptr || !value->allocator || value->flag(VarFlags::_execution_failed))
        Py_RETURN_NONE;
    const Device device = allocation_device(value->allocator);
    if (device.backend != BackendId::Cuda) Py_RETURN_NONE;

    PyTensorFrontendScope frontend(Py_TYPE(source));
    ExecutorEntryScope entry;
    VarPtr snapshot(value->shape, value->dtype());
    snapshot->placement = value->placement;
    snapshot->device_id = value->device_id;
    if (allow_grad && !no_grad && (value->dtype().is_float() || value->dtype().is_complex())) {
        snapshot->flags.set(NodeFlags::_stop_grad, 0);
        snapshot->set_flag(VarFlags::_requires_grad_disabled, 0);
    } else {
        snapshot->set_stop_grad();
    }
    // The snapshot is owned by the caller and may outlive the graph pool.
    CHECK(snapshot->alloc(get_regular_allocator(device, false)));
    backend_compute_stream_acquire();
    backend_copy(snapshot->mem_ptr, device, value->mem_ptr, device, value->size, true);
    if (device.index >= 0 && device.index < 64)
        backend_compute_stream_release(1ull << device.index);
    snapshot->finish_pending_liveness();
    return to_py_object<VarHolder*>(new VarHolder(move(snapshot)));
}

namespace {

constexpr const char* kReplayedResultGradError =
    "jt.grad: the loss depends on the result of a captured or replayed "
    "jt.capture_step call, which has no autograd history: its values were "
    "copied out of the recorded step, so the gradient that flows into the step "
    "would silently be dropped. Compute the gradient inside the step function, "
    "or call the step under jt.no_grad() (or with stop_grad inputs and "
    "parameters) to use its result as a constant.";

PyObject* make_replayed_result_obj(Var* val_var, PyTypeObject* py_type,
                                   const vector<Var*>& diff_vars) {
    vector<Var*> active;
    active.reserve(diff_vars.size());
    std::unordered_set<Var*> seen;
    seen.reserve(diff_vars.size());
    for (Var* src : diff_vars) {
        if (!src || src->is_stop_grad() || src->flag(VarFlags::_requires_grad_disabled))
            continue;
        if (seen.insert(src).second) active.push_back(src);
    }
    if (active.empty()) return nullptr;
    static auto make_tape = op_constructor<VarPtr, Var*>("tape");
    PyTensorFrontendScope frontend(py_type);
    unique_ptr<VarHolder> taped(new VarHolder(make_tape(val_var)));
    GradCallback cb(
        [](int, Var**, int, VarPtr*) {
            throw std::runtime_error(kReplayedResultGradError);
        },
        []() {});
    new Tapes(move(active), taped.get(), move(cb));
    return to_py_object<VarHolder*>(taped.release());
}

constexpr const char* kFastCudaStepReplayCapsule = "jittor.fast_cuda_step_replay";

struct FastArgSlot {
    bool is_var = false;
    PyTypeObject* py_type = nullptr;
    NanoVector shape;
    NanoString dtype;
    int input_idx = -1;
    PyObject* expected = nullptr; // owned ref when !is_var
};

struct FastKwargSlot {
    PyObject* key = nullptr; // owned ref
    FastArgSlot slot;
};

struct FastFoldedLeaf {
    PyObject* holder_obj = nullptr; // owned ref
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct FastGradLeaf {
    PyObject* holder_obj = nullptr; // owned ref
    VarHolder* holder = nullptr;
    int64 var_ptr = 0;
    bool requires_grad = false;
};

struct FastConstInput {
    int input_idx = 0;
    uint64 var_id = 0;
    uint64 identity = 0;
    uint64 version = 0;
};

struct FastCudaStepReplay {
    int64 graph_handle = 0;
    int64 pool_handle = 0;
    bool guard_external_backward = false;
    bool expect_no_grad = true;
    int output_kind = 3; // 0=single var, 1=tuple, 2=list, 3=list for _rebuild

    vector<FastArgSlot> pos_slots;
    vector<FastKwargSlot> kw_slots;
    vector<PyObject*> target_objs;
    vector<VarHolder*> targets;
    vector<PyObject*> pending_root_objs;
    vector<VarHolder*> pending_roots;
    vector<FastFoldedLeaf> folded_leaves;
    vector<FastGradLeaf> grad_leaves;
    vector<FastConstInput> const_inputs;
    vector<PyObject*> state_holder_objs;
    vector<VarHolder*> state_holders;
    vector<PyObject*> state_old_objs;
    vector<VarHolder*> state_olds;
    vector<Var*> state_old_vars;
    vector<std::pair<PyObject*, PyObject*>> guards;
    vector<PyObject*> prologue_hooks;
    vector<bool> out_requires_grad;
    vector<PyObject*> diff_leaf_objs;
    vector<VarHolder*> diff_leaves;
    vector<PyObject*> graph_out_objs;
    vector<VarHolder*> graph_outs;
    vector<PyTypeObject*> graph_out_types;

    ~FastCudaStepReplay() {
        for (auto& s : pos_slots) Py_XDECREF(s.expected);
        for (auto& kw : kw_slots) {
            Py_XDECREF(kw.key);
            Py_XDECREF(kw.slot.expected);
        }
        for (auto* o : target_objs) Py_XDECREF(o);
        for (auto* o : pending_root_objs) Py_XDECREF(o);
        for (auto& fl : folded_leaves) Py_XDECREF(fl.holder_obj);
        for (auto& gl : grad_leaves) Py_XDECREF(gl.holder_obj);
        for (auto* o : state_holder_objs) Py_XDECREF(o);
        for (auto* o : state_old_objs) Py_XDECREF(o);
        for (auto& g : guards) {
            Py_XDECREF(g.first);
            Py_XDECREF(g.second);
        }
        for (auto* o : prologue_hooks) Py_XDECREF(o);
        for (auto* o : diff_leaf_objs) Py_XDECREF(o);
        for (auto* o : graph_out_objs) Py_XDECREF(o);
    }
};

void fast_cuda_step_replay_destructor(PyObject* capsule) {
    auto* state = static_cast<FastCudaStepReplay*>(
        PyCapsule_GetPointer(capsule, kFastCudaStepReplayCapsule));
    delete state;
}

bool parse_version3(PyObject* seq_obj, uint64& v0, uint64& v1, uint64& v2) {
    PyObjHolder seq(PySequence_Fast(seq_obj, "version sequence"));
    if (!seq.obj) { PyErr_Clear(); return false; }
    if (PySequence_Fast_GET_SIZE(seq.obj) != 3) return false;
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    v0 = PyLong_AsUnsignedLongLong(items[0]);
    v1 = PyLong_AsUnsignedLongLong(items[1]);
    v2 = PyLong_AsUnsignedLongLong(items[2]);
    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
    return true;
}

bool build_arg_slot(PyObject* val, int& next_input_idx, FastArgSlot& out) {
    if (PyObject_TypeCheck(val, &PyjtVarHolder.ht_type)) {
        auto* vh = GET_RAW_PTR(VarHolder, val);
        out.is_var = true;
        out.py_type = Py_TYPE(val);
        out.shape = vh->var->shape;
        out.dtype = vh->var->dtype();
        out.input_idx = next_input_idx++;
        return true;
    }
    if (val == Py_None || PyBool_Check(val) || PyLong_CheckExact(val)
            || PyFloat_CheckExact(val) || PyUnicode_CheckExact(val)) {
        out.is_var = false;
        Py_INCREF(val);
        out.expected = val;
        return true;
    }
    return false;
}

bool match_arg_slot(PyObject* val, const FastArgSlot& slot, bool guard_external_backward,
                    vector<VarHolder*>& given) {
    if (slot.is_var) {
        if (Py_TYPE(val) != slot.py_type) return false;
        auto* vh = GET_RAW_PTR(VarHolder, val);
        if (guard_external_backward && vh->get_requires_grad()) return false;
        Var* v = vh->var;
        if (v->shape != slot.shape || v->dtype() != slot.dtype) return false;
        given[slot.input_idx] = vh;
        return true;
    }
    if (Py_TYPE(val) != Py_TYPE(slot.expected)) return false;
    if (val == slot.expected) return true;
    int eq = PyObject_RichCompareBool(val, slot.expected, Py_EQ);
    if (eq < 0) { PyErr_Clear(); return false; }
    return eq == 1;
}

} // namespace

PyObject* tag_replayed_result(PyObject* value, PyObject* sources) {
    if (!PyObject_TypeCheck(value, &PyjtVarHolder.ht_type)) {
        Py_INCREF(value);
        return value;
    }
    PyObjHolder seq(PySequence_Fast(sources, "sources"));
    if (!seq.obj) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    vector<Var*> diff_vars;
    diff_vars.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type))
            diff_vars.push_back(GET_RAW_PTR(VarHolder, items[i])->var);
    }
    PyObject* tagged = make_replayed_result_obj(
        GET_RAW_PTR(VarHolder, value)->var, Py_TYPE(value), diff_vars);
    if (!tagged) {
        Py_INCREF(value);
        return value;
    }
    return tagged;
}

PyObject* build_fast_cuda_step_replay(
    int64 graph_handle, int64 pool_handle, bool guard_external_backward,
    bool expect_no_grad, PyObject* pos_args, PyObject* kwargs, PyObject* targets,
    PyObject* pending_roots, PyObject* folded_leaves, PyObject* grad_leaves,
    PyObject* const_inputs, PyObject* state_holders, PyObject* state_olds,
    PyObject* guards, PyObject* prologue_hooks, PyObject* out_requires_grad,
    PyObject* diff_leaves, PyObject* graph_outs, int output_kind) {
    if (!graph_handle || output_kind < 0 || output_kind > 3) Py_RETURN_NONE;
    if (!PyTuple_Check(pos_args)) Py_RETURN_NONE;
    if (kwargs != Py_None && !PyDict_Check(kwargs)) Py_RETURN_NONE;

    unique_ptr<FastCudaStepReplay> state(new FastCudaStepReplay());
    state->graph_handle = graph_handle;
    state->pool_handle = pool_handle;
    state->guard_external_backward = guard_external_backward;
    state->expect_no_grad = expect_no_grad;
    state->output_kind = output_kind;

    int next_input_idx = 0;
    Py_ssize_t n_pos = PyTuple_GET_SIZE(pos_args);
    state->pos_slots.reserve(n_pos);
    for (Py_ssize_t i = 0; i < n_pos; ++i) {
        FastArgSlot slot;
        if (!build_arg_slot(PyTuple_GET_ITEM(pos_args, i), next_input_idx, slot))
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
            if (!build_arg_slot(val, next_input_idx, kw.slot)) Py_RETURN_NONE;
            Py_INCREF(key);
            kw.key = key;
            state->kw_slots.push_back(move(kw));
        }
    }

    auto collect_var_holders = [](PyObject* seq_obj, vector<PyObject*>& objs,
                                  vector<VarHolder*>& ptrs) -> bool {
        PyObjHolder seq(PySequence_Fast(seq_obj, "var sequence"));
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
    if (!collect_var_holders(pending_roots, state->pending_root_objs, state->pending_roots))
        Py_RETURN_NONE;
    if (!collect_var_holders(graph_outs, state->graph_out_objs, state->graph_outs))
        Py_RETURN_NONE;
    if (output_kind == 0 && state->graph_outs.size() != 1) Py_RETURN_NONE;
    state->graph_out_types.reserve(state->graph_out_objs.size());
    for (PyObject* o : state->graph_out_objs) state->graph_out_types.push_back(Py_TYPE(o));

    if (state_holders != Py_None && state_olds != Py_None) {
        if (!collect_var_holders(state_holders, state->state_holder_objs, state->state_holders))
            Py_RETURN_NONE;
        if (!collect_var_holders(state_olds, state->state_old_objs, state->state_olds))
            Py_RETURN_NONE;
        if (state->state_holders.size() != state->state_olds.size()) Py_RETURN_NONE;
        state->state_old_vars.reserve(state->state_olds.size());
        for (VarHolder* h : state->state_olds) state->state_old_vars.push_back(h->var);
    }

    if (guards != Py_None) {
        PyObjHolder seq(PySequence_Fast(guards, "guards"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->guards.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder pair(PySequence_Fast(items[i], "guard"));
            if (!pair.obj || PySequence_Fast_GET_SIZE(pair.obj) != 2) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** kv = PySequence_Fast_ITEMS(pair.obj);
            if (!PyCallable_Check(kv[0])) Py_RETURN_NONE;
            Py_INCREF(kv[0]);
            Py_INCREF(kv[1]);
            state->guards.emplace_back(kv[0], kv[1]);
        }
    }

    if (prologue_hooks != Py_None) {
        PyObjHolder seq(PySequence_Fast(prologue_hooks, "prologue_hooks"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->prologue_hooks.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyCallable_Check(items[i])) Py_RETURN_NONE;
            Py_INCREF(items[i]);
            state->prologue_hooks.push_back(items[i]);
        }
    }

    state->out_requires_grad.assign(state->graph_outs.size(), false);
    if (out_requires_grad != Py_None) {
        PyObjHolder seq(PySequence_Fast(out_requires_grad, "out_requires_grad"));
        if (!seq.obj || PySequence_Fast_GET_SIZE(seq.obj) != (Py_ssize_t)state->graph_outs.size()) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        for (size_t i = 0; i < state->graph_outs.size(); ++i) {
            int req = PyObject_IsTrue(items[i]);
            if (req < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            state->out_requires_grad[i] = (req != 0);
        }
    }

    if (diff_leaves != Py_None) {
        if (!collect_var_holders(diff_leaves, state->diff_leaf_objs, state->diff_leaves))
            Py_RETURN_NONE;
    }

    if (folded_leaves != Py_None) {
        PyObjHolder seq(PySequence_Fast(folded_leaves, "folded_leaves"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->folded_leaves.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder entry(PySequence_Fast(items[i], "folded_leaf"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 3) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** f = PySequence_Fast_ITEMS(entry.obj);
            if (!PyObject_TypeCheck(f[0], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            int64 ptr = PyLong_AsLongLong(f[1]);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            FastFoldedLeaf fl;
            if (!parse_version3(f[2], fl.var_id, fl.identity, fl.version)) Py_RETURN_NONE;
            Py_INCREF(f[0]);
            fl.holder_obj = f[0];
            fl.holder = GET_RAW_PTR(VarHolder, f[0]);
            fl.var_ptr = ptr;
            state->folded_leaves.push_back(fl);
        }
    }

    if (grad_leaves != Py_None && PySequence_Size(grad_leaves) > 0) {
        PyObjHolder outer(PySequence_Fast(grad_leaves, "grad_leaves"));
        if (!outer.obj || PySequence_Fast_GET_SIZE(outer.obj) != 3) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        PyObject** parts = PySequence_Fast_ITEMS(outer.obj);
        PyObjHolder lseq(PySequence_Fast(parts[0], "leaves"));
        PyObjHolder pseq(PySequence_Fast(parts[1], "ptrs"));
        PyObjHolder rseq(PySequence_Fast(parts[2], "reqs"));
        if (!lseq.obj || !pseq.obj || !rseq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(lseq.obj);
        if (PySequence_Fast_GET_SIZE(pseq.obj) != n || PySequence_Fast_GET_SIZE(rseq.obj) != n)
            Py_RETURN_NONE;
        PyObject** li = PySequence_Fast_ITEMS(lseq.obj);
        PyObject** pi = PySequence_Fast_ITEMS(pseq.obj);
        PyObject** ri = PySequence_Fast_ITEMS(rseq.obj);
        state->grad_leaves.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyObject_TypeCheck(li[i], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
            int64 ptr = PyLong_AsLongLong(pi[i]);
            int req = PyObject_IsTrue(ri[i]);
            if (PyErr_Occurred() || req < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            FastGradLeaf gl;
            Py_INCREF(li[i]);
            gl.holder_obj = li[i];
            gl.holder = GET_RAW_PTR(VarHolder, li[i]);
            gl.var_ptr = ptr;
            gl.requires_grad = (req != 0);
            state->grad_leaves.push_back(gl);
        }
    } else if (PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    if (const_inputs != Py_None) {
        PyObjHolder seq(PySequence_Fast(const_inputs, "const_inputs"));
        if (!seq.obj) { PyErr_Clear(); Py_RETURN_NONE; }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        PyObject** items = PySequence_Fast_ITEMS(seq.obj);
        state->const_inputs.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObjHolder entry(PySequence_Fast(items[i], "const_input"));
            if (!entry.obj || PySequence_Fast_GET_SIZE(entry.obj) != 2) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            PyObject** c = PySequence_Fast_ITEMS(entry.obj);
            long idx = PyLong_AsLong(c[0]);
            if (PyErr_Occurred() || idx < 0 || idx >= (long)state->targets.size()) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            FastConstInput ci;
            ci.input_idx = (int)idx;
            if (!parse_version3(c[1], ci.var_id, ci.identity, ci.version)) Py_RETURN_NONE;
            state->const_inputs.push_back(ci);
        }
    }

    PyObject* cap = PyCapsule_New(
        state.get(), kFastCudaStepReplayCapsule, fast_cuda_step_replay_destructor);
    if (!cap) return nullptr;
    state.release();
    return cap;
}

PyObject* try_fast_cuda_step_replay(PyObject* capsule, PyObject* args, PyObject* kwargs) {
    if (graph_capture_active() || state_capture_active()
            || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda)
        Py_RETURN_NONE;
    auto* state = static_cast<FastCudaStepReplay*>(
        PyCapsule_GetPointer(capsule, kFastCudaStepReplayCapsule));
    if (!state) { PyErr_Clear(); Py_RETURN_NONE; }
    if (bool(no_grad) != state->expect_no_grad) Py_RETURN_NONE;
    if (!PyTuple_Check(args) || PyTuple_GET_SIZE(args) != (Py_ssize_t)state->pos_slots.size())
        Py_RETURN_NONE;
    if (kwargs == nullptr || kwargs == Py_None) {
        if (!state->kw_slots.empty()) Py_RETURN_NONE;
    } else {
        if (!PyDict_Check(kwargs)
                || PyDict_GET_SIZE(kwargs) != (Py_ssize_t)state->kw_slots.size())
            Py_RETURN_NONE;
    }

    const size_t n_inputs = state->targets.size();
    vector<VarHolder*> given(n_inputs, nullptr);
    for (size_t i = 0; i < state->pos_slots.size(); ++i) {
        if (!match_arg_slot(PyTuple_GET_ITEM(args, i), state->pos_slots[i],
                            state->guard_external_backward, given))
            Py_RETURN_NONE;
    }
    if (!state->kw_slots.empty()) {
        for (const auto& kw : state->kw_slots) {
            PyObject* val = PyDict_GetItem(kwargs, kw.key);
            if (!val || !match_arg_slot(val, kw.slot, state->guard_external_backward, given))
                Py_RETURN_NONE;
        }
    }

    for (const auto& ci : state->const_inputs) {
        VarHolder* src = given[ci.input_idx];
        if (src->placement_backend() != 1) Py_RETURN_NONE;
        auto v = src->step_guarded_storage_version();
        if (v.size() != 3 || v[0] != ci.var_id || v[1] != ci.identity || v[2] != ci.version)
            Py_RETURN_NONE;
    }
    for (VarHolder* root : state->pending_roots) {
        if (root->var->is_finished()) Py_RETURN_NONE;
    }
    for (const auto& fl : state->folded_leaves) {
        if (fl.holder->var_ptr() != fl.var_ptr) Py_RETURN_NONE;
        auto v = fl.holder->step_guarded_storage_version();
        if (v.size() != 3 || v[0] != fl.var_id || v[1] != fl.identity || v[2] != fl.version)
            Py_RETURN_NONE;
    }
    for (size_t i = 0; i < state->state_holders.size(); ++i) {
        if (state->state_holders[i]->var != state->state_olds[i]->var)
            Py_RETURN_NONE;
    }
    for (const auto& gl : state->grad_leaves) {
        if (gl.holder->var_ptr() != gl.var_ptr
                || gl.holder->get_requires_grad() != gl.requires_grad)
            Py_RETURN_NONE;
    }
    for (const auto& g : state->guards) {
        PyObjHolder cur(PyObject_CallNoArgs(g.first));
        if (!cur.obj) return nullptr;
        int eq = PyObject_RichCompareBool(cur.obj, g.second, Py_EQ);
        if (eq < 0) { PyErr_Clear(); Py_RETURN_NONE; }
        if (eq != 1) Py_RETURN_NONE;
    }

    const Device device{BackendId::Cuda, current_device()};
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

    vector<Var*> destinations;
    destinations.reserve(n_inputs);

    struct PoolScopeGuard {
        int64 token = 0;
        explicit PoolScopeGuard(int64 pool) {
            if (pool) token = graph_pool_scope_begin(pool, false);
        }
        ~PoolScopeGuard() {
            if (token) graph_pool_scope_end(token);
        }
    } pool_guard(state->pool_handle);

    {
        ExecutorEntryScope entry;
        if (graph_leaves_moved(state->graph_handle)) Py_RETURN_NONE;
        async_exec_wait();

        for (VarHolder* out_h : state->graph_outs) {
            if (!ready_on_device(out_h->var)) Py_RETURN_NONE;
        }
        if (!state->state_old_vars.empty()
                && !saved_storage_readers(state->state_old_vars).empty())
            Py_RETURN_NONE;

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
                    || source->device_id != device.index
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
            for (VarHolder* root : state->pending_roots) {
                if (root->var->is_finished()) Py_RETURN_NONE;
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
    }

    // All read-only guards and input readiness passed; safe to advance
    // prologue hooks (e.g. live optimizer step counters) once.
    for (PyObject* hook : state->prologue_hooks) {
        PyObjHolder res(PyObject_CallNoArgs(hook));
        if (!res.obj) return nullptr;
    }

    const bool outer_no_grad = no_grad;
    const size_t n_outs = state->graph_outs.size();
    vector<VarPtr> snapshots;
    snapshots.reserve(n_outs);
    {
        ExecutorEntryScope entry;
        struct KeepGraphTwoScope {
            int previous = keep_graph;
            KeepGraphTwoScope() { keep_graph = 2; }
            ~KeepGraphTwoScope() { keep_graph = previous; }
        } keep_two;
        struct NoGradScope {
            bool previous = no_grad;
            NoGradScope() { no_grad = true; }
            ~NoGradScope() { no_grad = previous; }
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

        Allocator* regular_alloc = n_outs ? get_regular_allocator(device, false) : nullptr;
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
                            LOGe << "Fast step replay stream release failed: " << error.what();
                        }
                    }
                }
            } stream_scope(device.index);

            for (size_t i = 0; i < n_inputs; ++i) {
                state->targets[i]->record_inplace_write();
                backend_copy(held_targets[i]->mem_ptr, device, held_sources[i]->mem_ptr,
                             device, held_targets[i]->size, true);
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
                VarPtr snap(val->shape, val->dtype());
                snap->placement = val->placement;
                snap->device_id = val->device_id;
                if (!outer_no_grad && state->out_requires_grad[i]
                        && (val->dtype().is_float() || val->dtype().is_complex())) {
                    snap->flags.set(NodeFlags::_stop_grad, 0);
                    snap->set_flag(VarFlags::_requires_grad_disabled, 0);
                } else {
                    snap->set_stop_grad();
                }
                CHECK(snap->alloc(regular_alloc));
                backend_copy(snap->mem_ptr, device, val->mem_ptr, device, val->size, true);
                snap->finish_pending_liveness();
                snapshots.push_back(move(snap));
            }
        }
    }

    // Build differentiable leaf list once only if any output requires grad.
    vector<Var*> diff_vars;
    bool need_diff = false;
    if (!no_grad) {
        for (bool req : state->out_requires_grad) {
            if (req) { need_diff = true; break; }
        }
    }
    if (need_diff) {
        diff_vars.reserve(state->diff_leaves.size() + n_inputs);
        for (VarHolder* h : state->diff_leaves) diff_vars.push_back(h->var);
        for (VarHolder* g : given) {
            if (g->get_requires_grad()) diff_vars.push_back(g->var);
        }
    }

    auto wrap_out = [&](size_t i) -> PyObject* {
        if (!no_grad && state->out_requires_grad[i] && !diff_vars.empty()) {
            PyObject* tagged = make_replayed_result_obj(
                snapshots[i].ptr, state->graph_out_types[i], diff_vars);
            if (tagged) return tagged;
        }
        PyTensorFrontendScope frontend(state->graph_out_types[i]);
        return to_py_object<VarHolder*>(new VarHolder(move(snapshots[i])));
    };

    if (state->output_kind == 0) {
        return wrap_out(0);
    }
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
