#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_converter.h"
#include "core/var_holder.h"
#include "runtime/dispatch_context.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "runtime/device.h"
#include "ops/op_register.h"
#include <cmath>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);

namespace {

// A native stand-in for a `supports` predicate; see kernel_select_native_rule.
struct NativeRule {
    enum Kind { none, same_float, same_float_or_complex, same_blas, rms_inference, rms_training, ln_inference,
                depthwise_conv2d, group_norm, rocm_conv2d, rocm_group, rocm_layer, rocm_linear_bias, rocm_matmul, rocm_batched_matmul } kind = none;
    string op;
};
enum Verdict { declines = 0, accepts = 1, unknown = 2 };

struct Candidate {
    PyObject* implementation;
    PyObject* dtypes;         // frozenset of names, or nullptr
    PyObject* supports;       // callable, or nullptr
    PyObject* runtime_modes;  // frozenset of ints, or nullptr
    NativeRule rule;
};

PyObject* candidates_fn = nullptr;
PyObject* dtype_name_fn = nullptr;
PyObject* registered_ops = nullptr;                       // frozenset of str
std::unordered_map<string, bool> native_membership;
std::unordered_map<string, vector<Candidate>> resolved;   // "op\0backend"
std::unordered_map<string, PyObject*> dtype_names;        // raw -> canonical str
std::unordered_map<PyObject*, NativeRule> native_rules;   // supports -> rule
uint64_t registry_epoch = 1;

PyObject* attr_or_null(PyObject* obj, const char* name) {
    PyObject* value = PyObject_GetAttrString(obj, name);
    if (!value) throw std::runtime_error("kernel registration without " + string(name));
    if (value == Py_None) { Py_DECREF(value); return nullptr; }
    return value;
}

void release(vector<Candidate>& entries) {
    for (auto& e : entries) {
        Py_XDECREF(e.implementation);
        Py_XDECREF(e.dtypes);
        Py_XDECREF(e.supports);
        Py_XDECREF(e.runtime_modes);
    }
    entries.clear();
}

const vector<Candidate>& lookup(const char* op, const string& backend) {
    // The key buffer is needed only through the lookup. Own it on a miss,
    // before the Python loader can reenter this selector.
    static thread_local string query;
    query.assign(op);
    query.push_back('\0');
    query += backend;
    auto found = resolved.find(query);
    if (found != resolved.end()) return found->second;
    string key = query;
    PyObjHolder entries(PyObject_CallFunction(candidates_fn, "ss", op, backend.c_str()));
    PyObjHolder seq(PySequence_Fast(entries.obj, "candidates must be a sequence"));
    vector<Candidate> list;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    auto items = PySequence_Fast_ITEMS(seq.obj);
    for (Py_ssize_t i = 0; i < n; i++) {
        Candidate c;
        c.implementation = PyObject_GetAttrString(items[i], "implementation");
        if (!c.implementation) throw std::runtime_error("kernel registration without implementation");
        c.dtypes = attr_or_null(items[i], "dtypes");
        c.supports = attr_or_null(items[i], "supports");
        c.runtime_modes = attr_or_null(items[i], "runtime_modes");
        if (c.supports) {
            auto rule = native_rules.find(c.supports);
            if (rule != native_rules.end()) c.rule = rule->second;
        }
        list.push_back(c);
    }
    return resolved.emplace(key, move(list)).first->second;
}

bool is_var(PyObject* value) {
    return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

// The Vars among `values`, in argument order, through tuples, lists and
// dicts, as `_collect_tensors` finds them.
void collect(PyObject* value, SmallVector<VarHolder*, 8>& tensors, int depth) {
    if (is_var(value)) {
        tensors.push_back(GET_RAW_PTR(VarHolder, value));
        return;
    }
    if (PyTuple_Check(value) || PyList_Check(value)) {
        if (depth > 32) throw std::invalid_argument("cyclic kernel argument container");
        PyObjHolder seq(PySequence_Fast(value, "sequence"));
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        auto items = PySequence_Fast_ITEMS(seq.obj);
        for (Py_ssize_t i = 0; i < n; i++) collect(items[i], tensors, depth + 1);
    } else if (PyDict_Check(value)) {
        if (depth > 32) throw std::invalid_argument("cyclic kernel argument container");
        PyObject *key, *item;
        Py_ssize_t pos = 0;
        while (PyDict_Next(value, &pos, &key, &item)) collect(item, tensors, depth + 1);
    }
}

PyObject* canonical_dtype(NanoString dtype) {
    const char* raw = dtype.to_cstring();
    auto found = dtype_names.find(raw);
    if (found != dtype_names.end()) return found->second;
    PyObjHolder text(PyUnicode_FromString(raw));
    PyObject* name = PyObject_CallFunctionObjArgs(dtype_name_fn, text.obj, nullptr);
    if (!name) throw std::runtime_error("dtype_name failed");
    dtype_names.emplace(raw, name);
    return name;
}

bool is_floating(NanoString dtype) {
    return dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32;
}

bool requires_grad(Var* v) {
    return !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
}

// `rule` for `supports(*args, **kwargs)`, or `unknown` when Python must say.
// `conv2d`'s one keyword argument: whether the depthwise kernel may take the
// call (`select_kernel("conv2d", ..., _depthwise_fast_path=...)`). 1 or 0, or
// -1 for any other keyword argument.
int depthwise_fast_path(PyObject* kwargs) {
    if (!kwargs || kwargs == Py_None || !PyDict_GET_SIZE(kwargs)) return 1;
    PyObject* flag = PyDict_GetItemString(kwargs, "_depthwise_fast_path");
    if (!flag || PyDict_GET_SIZE(kwargs) != 1) return -1;
    int on = PyObject_IsTrue(flag);
    if (on < 0) { PyErr_Clear(); return -1; }
    return on;
}

bool integer64(PyObject* value, int64& result) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    result = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
    return !overflow;
}

bool geometry_pair(PyObject* value, int64& a, int64& b) {
    if (PyLong_CheckExact(value)) return integer64(value, a) && (b = a, true);
    if (PyTuple_CheckExact(value) && PyTuple_GET_SIZE(value) == 2)
        return integer64(PyTuple_GET_ITEM(value, 0), a) && integer64(PyTuple_GET_ITEM(value, 1), b);
    if (PyList_CheckExact(value) && PyList_GET_SIZE(value) == 2)
        return integer64(PyList_GET_ITEM(value, 0), a) && integer64(PyList_GET_ITEM(value, 1), b);
    return false;
}

Verdict rocm_matmul_rule(PyObject* args, bool batched) {
    auto n = PyTuple_GET_SIZE(args);
    if (n < 2 || n > 4 || !is_var(PyTuple_GET_ITEM(args, 0))
            || !is_var(PyTuple_GET_ITEM(args, 1))) return unknown;
    Var* a = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
    Var* b = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 1))->var;
    if (a->num < 0 || b->num < 0) return unknown;
    if (a->dtype() != b->dtype()) return declines;
    auto rank = a->shape.size();
    if (batched) {
        if (rank < 3 || b->shape.size() != rank) return declines;
        for (uint axis = 0; axis < rank-2; ++axis)
            if (a->shape[axis] != b->shape[axis]) return declines;
        return accepts;
    }
    if (b->shape.size() != 2) return declines;
    if (rank == 2) return accepts;
    if (rank < 2 || !is_floating(a->dtype())) return declines;
    if (n == 2) return accepts;
    PyObject* trans_a = PyTuple_GET_ITEM(args, 2);
    if (!PyBool_Check(trans_a) && !PyLong_CheckExact(trans_a)) return unknown;
    return PyObject_IsTrue(trans_a) ? declines : accepts;
}

Verdict rocm_linear_bias_rule(PyObject* args) {
    if (PyTuple_GET_SIZE(args) != 3) return unknown;
    Var* values[3];
    bool dense = true;
    for (int i = 0; i < 3; ++i) {
        PyObject* value = PyTuple_GET_ITEM(args, i);
        if (!is_var(value)) return unknown;
        values[i] = GET_RAW_PTR(VarHolder, value)->var;
        if (values[i]->num < 0) return unknown;
        dense &= values[i]->is_contiguous();
        // Autograd and mixed inputs retain the Python autocast predicate.
        if ((!runtime_flag_no_grad() && requires_grad(values[i])) || values[i]->dtype() != values[0]->dtype())
            return unknown;
    }
    Var* x = values[0];
    Var* w = values[1];
    Var* b = values[2];
    if (amp_reg) return unknown;
    NanoString dtype = x->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return declines;
    if (x->shape.size() < 2 || w->shape.size() != 2 || b->shape.size() != 1
            || x->num <= 0 || w->num <= 0
            || x->shape[x->shape.size()-1] != w->shape[1] || b->shape[0] != w->shape[0]) return declines;
    if (w->shape[1] > INT_MAX || w->shape[0] > INT_MAX || x->num / w->shape[1] > INT_MAX)
        return declines;
    // Half GEMM packs strided inputs to keep bias addition in FP32.
    return dense || dtype != ns_float32 ? accepts : declines;
}

Verdict rocm_norm_rule(PyObject* args, bool group) {
    if (PyTuple_GET_SIZE(args) != 5 || !is_var(PyTuple_GET_ITEM(args, 0))
            || !is_var(PyTuple_GET_ITEM(args, 2)) || !is_var(PyTuple_GET_ITEM(args, 3)))
        return unknown;  // Scalar/mixed affine forms retain the Python predicate.
    Var* x = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
    Var* w = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 2))->var;
    Var* b = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 3))->var;
    if (x->num < 0 || w->num < 0 || b->num < 0) return unknown;
    if (!is_floating(x->dtype()) || w->dtype() != x->dtype() || b->dtype() != x->dtype()
            || amp_reg || (!runtime_flag_no_grad() && (requires_grad(x) || requires_grad(w) || requires_grad(b))))
        return declines;
    PyObject* eps = PyTuple_GET_ITEM(args, 4);
    if (!PyFloat_CheckExact(eps) && !PyLong_CheckExact(eps)) return unknown;
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) { PyErr_Clear(); return unknown; }
    if (!std::isfinite(epsilon) || epsilon <= 0) return declines;
    PyObject* extent = PyTuple_GET_ITEM(args, 1);
    int64 width = 1, rows;
    if (group) {
        int64 groups;
        if (!integer64(extent, groups)) return unknown;
        if (x->shape.size() < 2 || groups <= 0 || x->shape[1] <= 0 || x->shape[1] % groups)
            return declines;
        if (w->shape != NanoVector{x->shape[1]} || b->shape != NanoVector{x->shape[1]}) return declines;
        width = x->shape[1] / groups;
        for (int i = 2; i < x->shape.size(); ++i) {
            if (x->shape[i] <= 0 || width > 1048576 / x->shape[i]) return declines;
            width *= x->shape[i];
        }
        if (x->shape[0] > INT_MAX / groups) return declines;
        rows = x->shape[0] * groups;
        // Match the ROCm single-block group normalization predicate.
        if (rows > 0 && rows <= 32 && width >= 262144) return declines;
    } else {
        if (!PyTuple_CheckExact(extent)) return unknown;
        int rank = PyTuple_GET_SIZE(extent);
        if (!rank || rank > x->shape.size()) return declines;
        if (w->shape.size() != rank || b->shape.size() != rank) return declines;
        for (int i = 0; i < rank; ++i) {
            int64 size;
            if (!integer64(PyTuple_GET_ITEM(extent, i), size)) return unknown;
            if (size <= 0 || size != x->shape[x->shape.size()-rank+i]
                    || w->shape[i] != size || b->shape[i] != size || width > 1048576 / size)
                return declines;
            width *= size;
        }
        rows = x->num / width;
    }
    return width > 0 && width <= 1048576 && rows <= INT_MAX ? accepts : declines;
}

Verdict rocm_conv_rule(PyObject* args) {
    if (PyTuple_GET_SIZE(args) != 7 || !is_var(PyTuple_GET_ITEM(args, 0))
            || !is_var(PyTuple_GET_ITEM(args, 1))) return unknown;
    if (amp_reg) return unknown;  // prefers_half(), including native AMP policy.
    Var* x = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
    Var* w = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 1))->var;
    PyObject* bias = PyTuple_GET_ITEM(args, 2);
    if (bias != Py_None && !is_var(bias)) return unknown;
    if (x->num < 0 || w->num < 0
            || (bias != Py_None && GET_RAW_PTR(VarHolder, bias)->var->num < 0)) return unknown;
    const auto dtype = x->dtype();
    const bool narrow = dtype == ns_float16 || dtype == ns_bfloat16;
    // Leave training, bias, and frozen-input decisions to Python.
    if (narrow && (!runtime_flag_no_grad() || bias != Py_None)) return unknown;
    if (x->shape.size() != 4 || w->shape.size() != 4
            || (dtype != ns_float32 && !narrow) || w->dtype() != dtype
            || (bias != Py_None && GET_RAW_PTR(VarHolder, bias)->var->dtype() != ns_float32)) return declines;
    int64 groups, sh, sw, ph, pw, dh, dw;
    if (!integer64(PyTuple_GET_ITEM(args, 6), groups)
            || !geometry_pair(PyTuple_GET_ITEM(args, 3), sh, sw)
            || !geometry_pair(PyTuple_GET_ITEM(args, 4), ph, pw)
            || !geometry_pair(PyTuple_GET_ITEM(args, 5), dh, dw)) return unknown;
    if (groups != 1) return unknown;  // Python owns the bounded grouped inference predicate.
    if (!w->is_contiguous()) return declines;
    if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || ph < 0 || pw < 0) return unknown;
    for (int i = 0; i < 4; ++i) {
        if (x->shape[i] > INT_MAX || w->shape[i] > INT_MAX) return declines;
        if (w->shape[i] <= 0 || (i && x->shape[i] <= 0)) return unknown;
    }
    for (int64 v : {sh, sw, ph, pw, dh, dw}) if (v > INT_MAX) return declines;
    int64 h = x->shape[2] + 2*ph - dh*(w->shape[2]-1) - 1;
    int64 v = x->shape[3] + 2*pw - dw*(w->shape[3]-1) - 1;
    if (h < 0 || v < 0) return declines;
    int64 oh = h/sh+1, ow = v/sw+1;
    if (oh > INT_MAX || ow > INT_MAX || oh > INT_MAX/ow) return declines;
    int64 spatial = oh*ow, batch = x->shape[0];
    if (batch > INT_MAX/spatial || x->shape[1] > INT_MAX/w->shape[2]
            || x->shape[1]*w->shape[2] > INT_MAX/w->shape[3]) return declines;
    int64 inner = x->shape[1]*w->shape[2]*w->shape[3], columns = batch*spatial;
    // Narrow inference is forward-only and tiles typed columns as needed.
    if (narrow) return inner <= (256LL << 20)/2 ? accepts : declines;
    if (!columns || inner <= (256LL << 20)/4/columns) return accepts;
    // Large inference calls can tile the workspace; the Python predicate
    // owns the shared autograd decision for this case.
    return unknown;
}

Verdict evaluate(const NativeRule& rule, PyObject* args, PyObject* kwargs) {
    if (!PyTuple_Check(args)) return unknown;
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    // The conv2d predicates take `(x, weight, bias, stride, padding, dilation,
    // groups, *, _depthwise_fast_path)`; nothing else here takes a keyword.
    bool conv2d_call = n == 7 && depthwise_fast_path(kwargs) >= 0;
    if (kwargs && kwargs != Py_None && PyDict_GET_SIZE(kwargs) && !conv2d_call)
        return unknown;
    if (rule.kind == NativeRule::rocm_group || rule.kind == NativeRule::rocm_layer)
        return rocm_norm_rule(args, rule.kind == NativeRule::rocm_group);
    if (rule.kind == NativeRule::rocm_conv2d) return rocm_conv_rule(args);
    if (rule.kind == NativeRule::rocm_linear_bias) return rocm_linear_bias_rule(args);
    if (rule.kind == NativeRule::rocm_matmul || rule.kind == NativeRule::rocm_batched_matmul)
        return rocm_matmul_rule(args, rule.kind == NativeRule::rocm_batched_matmul);
    if (rule.kind == NativeRule::group_norm) {
        // `_supports_group_norm(x, num_groups, weight, bias, eps)`.
        if (n != 5 || !is_var(PyTuple_GET_ITEM(args, 0))) return unknown;
        PyObject* groups = PyTuple_GET_ITEM(args, 1);
        PyObject* weight = PyTuple_GET_ITEM(args, 2);
        PyObject* bias = PyTuple_GET_ITEM(args, 3);
        PyObject* eps = PyTuple_GET_ITEM(args, 4);
        if (!is_var(weight) || !is_var(bias)) return declines;
        if (!PyLong_CheckExact(groups) || !(PyFloat_CheckExact(eps) || PyLong_CheckExact(eps)))
            return unknown;
        Var* x = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
        if (x->shape.size() != 4) return declines;
        for (int i = 0; i < 4; i++) if (x->shape[i] <= 0) return declines;
        int64 channels = x->shape[1];
        int64 g = PyLong_AsLongLong(groups);
        double e = PyFloat_AsDouble(eps);
        if (PyErr_Occurred()) { PyErr_Clear(); return unknown; }
        if (g <= 0 || channels % g || GET_RAW_PTR(VarHolder, weight)->var->num != channels
                || GET_RAW_PTR(VarHolder, bias)->var->num != channels
                || !std::isfinite(e) || e <= 0)
            return declines;
        return accepts;
    }
    if (rule.kind == NativeRule::depthwise_conv2d) {
        // `_supports_depthwise_conv2d`: groups == weight.shape[0] ==
        // x.shape[1], one dtype, and the caller allowing it.
        if (!conv2d_call || !is_var(PyTuple_GET_ITEM(args, 0)) || !is_var(PyTuple_GET_ITEM(args, 1)))
            return unknown;
        PyObject* groups = PyTuple_GET_ITEM(args, 6);
        if (!PyLong_CheckExact(groups)) return unknown;
        if (!depthwise_fast_path(kwargs)) return declines;
        Var* x = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
        Var* w = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 1))->var;
        if (x->shape.size() < 2 || w->shape.size() < 1) return unknown;
        int64 g = PyLong_AsLongLong(groups);
        if (PyErr_Occurred()) { PyErr_Clear(); return unknown; }
        return g == w->shape[0] && w->shape[0] == x->shape[1] && x->dtype() == w->dtype()
            ? accepts : declines;
    }
    if (rule.kind == NativeRule::same_float || rule.kind == NativeRule::same_float_or_complex) {
        if (n < 2 || !is_var(PyTuple_GET_ITEM(args, 0)) || !is_var(PyTuple_GET_ITEM(args, 1)))
            return unknown;
        Var* a = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
        Var* b = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 1))->var;
        bool complex_ok = rule.kind == NativeRule::same_float_or_complex && a->dtype().is_complex();
        if (a->dtype() != b->dtype() || !(a->dtype().is_float() || complex_ok)) return declines;
        // Not registered may only mean not loaded yet; Python loads it.
        return has_op(rule.op) ? accepts : unknown;
    }
    if (rule.kind == NativeRule::same_blas) {
        // `_supports_blas`/`_supports_blas_batched`: one float32/float64/
        // complex dtype, rank 2 for the 2-D relay. The Python predicate also
        // re-reads the library's `enabled` policy from the environment, two
        // `os.environ` lookups a product; once the relay is registered that
        // answer is in, as for the cuBLAS rule above.
        if (n < 2 || !is_var(PyTuple_GET_ITEM(args, 0)) || !is_var(PyTuple_GET_ITEM(args, 1)))
            return unknown;
        Var* a = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
        Var* b = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 1))->var;
        NanoString dtype = a->dtype();
        if (dtype != b->dtype()) return declines;
        if (dtype != ns_float32 && dtype != ns_float64 && dtype != ns_complex64 && dtype != ns_complex128)
            return declines;
        // AMP retyping a float32 product's output to a half is Python's call.
        // Both half policies retype: `prefers_half` in the Python predicate
        // tests the bfloat16 bit too, so this rule must defer for it or the
        // two answers disagree and the relay returns float32.
        if (dtype == ns_float32
                && (amp_reg & (amp_prefer16 | amp_prefer_bfloat16))) return unknown;
        if (rule.op == "blas_matmul" && (a->shape.size() != 2 || b->shape.size() != 2))
            return declines;
        return has_op(rule.op) ? accepts : unknown;
    }
    if (rule.kind == NativeRule::rms_training)
        return runtime_flag_no_grad() ? declines : unknown;
    if (rule.kind == NativeRule::ln_inference) {
        // `_supports_layer_norm_inference(x, normalized_shape, weight, bias, eps)`
        // for a Var weight (with Var bias, None, or scalar 0); scalar-only
        // affine reads the environment, so Python answers that.
        if (n != 5 || !is_var(PyTuple_GET_ITEM(args, 0))) return unknown;
        PyObject* shape = PyTuple_GET_ITEM(args, 1);
        PyObject* weight = PyTuple_GET_ITEM(args, 2);
        PyObject* bias = PyTuple_GET_ITEM(args, 3);
        if (!PyTuple_Check(shape)) return unknown;
        Var* x = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
        bool w_is_var = is_var(weight);
        bool b_is_var = is_var(bias);
        bool b_is_zero = (bias == Py_None)
            || (PyFloat_CheckExact(bias) && PyFloat_AS_DOUBLE(bias) == 0.0)
            || (PyLong_CheckExact(bias) && PyLong_AsLongLong(bias) == 0 && !PyErr_Occurred());
        if (PyErr_Occurred()) { PyErr_Clear(); return unknown; }
        if (!w_is_var) return b_is_var ? declines : unknown;
        if (!b_is_var && !b_is_zero) return declines;
        Var* w = GET_RAW_PTR(VarHolder, weight)->var;
        Var* b = b_is_var ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
        // Grad mode is the Python side's to judge.
        if (!runtime_flag_no_grad() && (requires_grad(x) || requires_grad(w) || (b && requires_grad(b))))
            return unknown;
        if (x->dtype() != ns_float16 && x->dtype() != ns_bfloat16 && x->dtype() != ns_float32)
            return declines;
        if (x->dtype() == ns_bfloat16
                && (w->dtype() != ns_bfloat16 || (b && b->dtype() != ns_bfloat16)))
            return declines;
        if (PyTuple_GET_SIZE(shape) != 1) return declines;
        PyObject* size = PyTuple_GET_ITEM(shape, 0);
        if (!PyLong_CheckExact(size) || !x->shape.size()) return unknown;
        int64 hidden = PyLong_AsLongLong(size);
        if (PyErr_Occurred()) { PyErr_Clear(); return unknown; }
        if (x->shape[x->shape.size() - 1] != hidden) return declines;
        if (w->num != hidden || (b && b->num != hidden)) return declines;
        return accepts;
    }
    if (rule.kind != NativeRule::rms_inference) return unknown;
    // `_rms_norm_contract(x, gamma, epsilon)`.
    if (n < 2 || n > 3 || !is_var(PyTuple_GET_ITEM(args, 0)) || !is_var(PyTuple_GET_ITEM(args, 1)))
        return unknown;
    Var* x = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 0))->var;
    Var* gamma = GET_RAW_PTR(VarHolder, PyTuple_GET_ITEM(args, 1))->var;
    double epsilon = 1e-6;
    if (n == 3) {
        PyObject* e = PyTuple_GET_ITEM(args, 2);
        if (!PyFloat_Check(e) && !PyLong_Check(e)) return unknown;
        epsilon = PyFloat_AsDouble(e);
        if (PyErr_Occurred()) { PyErr_Clear(); return unknown; }
    }
    // Grad mode and autocast are the Python side's to judge.
    if (!runtime_flag_no_grad() && (requires_grad(x) || requires_grad(gamma))) return unknown;
    if (amp_reg) return unknown;
    int rank = x->shape.size();
    if (!rank) return declines;
    for (int i = 0; i < rank; i++) if (x->shape[i] <= 0) return declines;
    int64 hidden = x->shape[rank - 1];
    if (hidden > 16384 || gamma->shape.size() != 1 || gamma->shape[0] != hidden) return declines;
    if (!is_floating(x->dtype()) || !is_floating(gamma->dtype())) return declines;
    if (!std::isfinite(epsilon) || epsilon <= 0) return declines;
    return accepts;
}

} // namespace

void kernel_select_native_rule(PyObject* fn, const string& rule) {
    NativeRule parsed;
    if (rule.compare(0, 11, "same_float:") == 0) {
        parsed.kind = NativeRule::same_float;
        parsed.op = rule.substr(11);
    } else if (rule.compare(0, 22, "same_float_or_complex:") == 0) {
        parsed.kind = NativeRule::same_float_or_complex;
        parsed.op = rule.substr(22);
    } else if (rule.compare(0, 10, "same_blas:") == 0) {
        parsed.kind = NativeRule::same_blas;
        parsed.op = rule.substr(10);
    } else if (rule == "rms_norm_inference") {
        parsed.kind = NativeRule::rms_inference;
    } else if (rule == "rms_norm_training") {
        parsed.kind = NativeRule::rms_training;
    } else if (rule == "layer_norm_inference") {
        parsed.kind = NativeRule::ln_inference;
    } else if (rule == "depthwise_conv2d") {
        parsed.kind = NativeRule::depthwise_conv2d;
    } else if (rule == "group_norm") {
        parsed.kind = NativeRule::group_norm;
    } else if (rule == "rocm_conv2d") {
        parsed.kind = NativeRule::rocm_conv2d;
    } else if (rule == "rocm_group_norm") {
        parsed.kind = NativeRule::rocm_group;
    } else if (rule == "rocm_layer_norm") {
        parsed.kind = NativeRule::rocm_layer;
    } else if (rule == "rocm_linear_bias") {
        parsed.kind = NativeRule::rocm_linear_bias;
    } else if (rule == "rocm_matmul") {
        parsed.kind = NativeRule::rocm_matmul;
    } else if (rule == "rocm_batched_matmul") {
        parsed.kind = NativeRule::rocm_batched_matmul;
    } else {
        throw std::invalid_argument("unknown native kernel rule: " + rule);
    }
    Py_INCREF(fn);
    auto found = native_rules.find(fn);
    if (found != native_rules.end()) Py_DECREF(fn);
    native_rules[fn] = parsed;
    // Resolved candidates carry their rule; take them again.
    for (auto& kv : resolved) release(kv.second);
    resolved.clear();
    ++registry_epoch;
}

uint64_t kernel_registry_epoch() {
    return registry_epoch;
}

static bool kernel_backend_sole_candidate(const char* backend, const char* op, PyObject* expected_impl) {
    if (!candidates_fn || !registered_ops || !expected_impl) return false;
    if (!kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, backend);
    if (entries.size() != 1 || entries[0].implementation != expected_impl) return false;
    if (entries[0].runtime_modes) {
        long mode = runtime_use_cuda() ? runtime_use_cuda() : 1;
        PyObjHolder boxed(PyLong_FromLong(mode));
        int in = PySet_Contains(entries[0].runtime_modes, boxed.obj);
        if (in <= 0) { PyErr_Clear(); return false; }
    }
    return true;
}

bool kernel_cuda_sole_candidate(const char* op, PyObject* expected_impl) {
    return kernel_backend_sole_candidate("cuda", op, expected_impl);
}

bool kernel_acl_sole_candidate(const char* op, PyObject* expected_impl) {
    return kernel_backend_sole_candidate("acl", op, expected_impl);
}

bool kernel_cuda_candidates_subset(const char* op, PyObject* required_impl, PyObject* allowed_tuple) {
    if (!candidates_fn || !registered_ops || !required_impl || !allowed_tuple
            || !PyTuple_Check(allowed_tuple))
        return false;
    if (!kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, "cuda");
    if (entries.empty()) return false;
    const Py_ssize_t n_allowed = PyTuple_GET_SIZE(allowed_tuple);
    bool found_required = false;
    for (const auto& e : entries) {
        bool in_allowed = false;
        for (Py_ssize_t i = 0; i < n_allowed; ++i) {
            if (e.implementation == PyTuple_GET_ITEM(allowed_tuple, i)) {
                in_allowed = true;
                break;
            }
        }
        if (!in_allowed) return false;
        if (e.implementation == required_impl) {
            if (e.runtime_modes) {
                long mode = runtime_use_cuda() ? runtime_use_cuda() : 1;
                PyObjHolder boxed(PyLong_FromLong(mode));
                int in = PySet_Contains(e.runtime_modes, boxed.obj);
                if (in <= 0) { PyErr_Clear(); return false; }
            }
            found_required = true;
        }
    }
    return found_required;
}

bool kernel_cuda_has_no_candidates(const char* op) {
    return kernel_backend_has_no_candidates(op, "cuda");
}

bool kernel_backend_has_no_candidates(const char* op, const char* backend) {
    if (!candidates_fn || !registered_ops) return false;
    if (!kernel_op_registered(op)) return true;
    const auto& entries = lookup(op, backend);
    return entries.empty();
}

bool kernel_acl_has_no_candidates(const char* op) {
    return kernel_backend_has_no_candidates(op, "acl");
}

static bool callable_matches_unwrapped_name(PyObject* fn, const char* module_name,
                                            const char* func_name) {
    if (!fn || !PyFunction_Check(fn)) return false;
    PyObjHolder wrapped;
    wrapped.obj = PyObject_GetAttrString(fn, "__wrapped__");
    if (wrapped.obj) return false;
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) {
        PyErr_Clear();
        return false;
    }
    PyErr_Clear();
    PyObjHolder mod, name;
    mod.obj = PyObject_GetAttrString(fn, "__module__");
    if (!mod.obj) { PyErr_Clear(); return false; }
    name.obj = PyObject_GetAttrString(fn, "__name__");
    if (!name.obj) { PyErr_Clear(); return false; }
    if (!PyUnicode_Check(mod.obj) || !PyUnicode_Check(name.obj)) return false;
    const char* m = PyUnicode_AsUTF8(mod.obj);
    const char* n = PyUnicode_AsUTF8(name.obj);
    if (!m || !n) { PyErr_Clear(); return false; }
    return std::strcmp(m, module_name) == 0 && std::strcmp(n, func_name) == 0;
}

bool kernel_backend_sole_named_candidate(const char* op, const char* backend,
                                         const char* module_name, const char* func_name,
                                         const char* supports_func_name,
                                         std::initializer_list<NanoString> expected_dtypes) {
    if (!candidates_fn || !registered_ops || !module_name || !func_name) return false;
    if (!kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, backend);
    if (entries.size() != 1 || entries[0].runtime_modes) return false;
    const auto& entry = entries[0];
    if (!callable_matches_unwrapped_name(entry.implementation, module_name, func_name))
        return false;
    if (supports_func_name) {
        if (!callable_matches_unwrapped_name(entry.supports, module_name, supports_func_name))
            return false;
    }
    if (expected_dtypes.size() > 0) {
        if (!entry.dtypes || !PyAnySet_Check(entry.dtypes)
                || PySet_GET_SIZE(entry.dtypes) != static_cast<Py_ssize_t>(expected_dtypes.size()))
            return false;
        for (NanoString dt : expected_dtypes) {
            int in = PySet_Contains(entry.dtypes, canonical_dtype(dt));
            if (in <= 0) { PyErr_Clear(); return false; }
        }
    }
    return true;
}

bool kernel_clamp_is_default(const char* backend) {
    // Candidate order includes wildcard providers. An unrestricted first
    // provider wins, even when there are lower-priority fallbacks.
    static uint64_t epoch = 0;
    static string target;
    static bool available = false;
    if (epoch == registry_epoch && target == backend) return available;
    if (!candidates_fn || !registered_ops) return false;
    const auto before = registry_epoch;
    const bool acl = std::strcmp(backend, "acl") == 0;
    const char* module = acl ? "jittor.backends.acl.kernels.tensor" : "jittor._core.var";
    auto is_builtin = [&](const char* op, const char* name) {
        if (!kernel_op_registered(op)) return false;
        const auto& entries = lookup(op, backend);
        if (before != registry_epoch || entries.empty()) return false;
        const auto& first = entries.front();
        if (first.dtypes || first.supports || first.runtime_modes) return false;
        // A replacement may have the same name as the original.
        auto* owner = PyDict_GetItemString(PyImport_GetModuleDict(), module);
        return owner && PyModule_Check(owner) &&
            PyDict_GetItemString(PyModule_GetDict(owner), name) == first.implementation;
    };
    const bool ok = is_builtin("clamp", acl ? "clamp_acl" : "_clamp_cpu") &&
        (!acl || is_builtin("clamp.scalar", "_clamp_acl"));
    if (before != registry_epoch) return false;
    target = backend;
    available = ok;
    epoch = before;
    return ok;
}

bool kernel_backend_sole_unconditional_named_candidate(
    const char* op, const char* backend,
    const char* module_name, const char* func_name,
    const char* supports_func_name,
    const char* supports_module_name) {
    if (!candidates_fn || !registered_ops || !module_name || !func_name) return false;
    if (!kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, backend);
    if (entries.size() != 1) return false;
    const auto& entry = entries[0];
    if (entry.runtime_modes || entry.dtypes) return false;
    if (supports_func_name) {
        const char* sup_mod = supports_module_name ? supports_module_name : module_name;
        if (!callable_matches_unwrapped_name(entry.supports, sup_mod, supports_func_name))
            return false;
    } else if (entry.supports) {
        return false;
    }
    return callable_matches_unwrapped_name(entry.implementation, module_name, func_name);
}

bool kernel_cuda_declines_no_grad_rms_training(const char* op) {
    if (!candidates_fn || !registered_ops) return false;
    if (!kernel_op_registered(op)) return true;
    const auto& entries = lookup(op, "cuda");
    for (const auto& e : entries) {
        if (e.rule.kind != NativeRule::rms_training) return false;
    }
    return true;
}

bool kernel_op_registered(const char* op) {
    // Not bound yet: nothing asked for a kernel, so say one may exist and
    // let the caller take the general path.
    if (!registered_ops) return true;
    auto found = native_membership.find(op);
    if (found != native_membership.end()) return found->second;
    PyObjHolder name(PyUnicode_FromString(op));
    if (!name.obj) throw std::runtime_error("cannot convert kernel operator name");
    int present = PySet_Contains(registered_ops, name.obj);
    if (present < 0) throw std::runtime_error("cannot test the registered operator set");
    native_membership.emplace(op, present != 0);
    return present != 0;
}

bool kernel_is_sole_cuda_provider(const char* op, PyObject* provider, PyObject* supports) {
    if (!registered_ops || !kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, "cuda");
    return entries.size() == 1 && entries.front().implementation == provider
        && entries.front().supports == supports && !entries.front().runtime_modes
        && !entries.front().dtypes;
}

bool kernel_is_sole_provider(const char* op, const char* backend,
                             PyObject* provider, PyObject* supports, NanoString dtype) {
    if (!registered_ops || !kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, backend);
    if (entries.size() != 1) return false;
    const auto& e = entries.front();
    return e.implementation == provider && e.supports == (supports == Py_None ? nullptr : supports)
        && !e.runtime_modes && (!e.dtypes || PySet_Contains(e.dtypes, canonical_dtype(dtype)) == 1);
}

bool kernel_selects_cublas(const char* op, PyObject* provider, NanoString dtype) {
    if (!registered_ops || !kernel_op_registered(op)) return false;
    const auto& entries = lookup(op, "cuda");
    if (entries.size() != 1) return false;
    const auto& entry = entries.front();
    if (entry.implementation != provider || entry.runtime_modes
            || entry.rule.kind != NativeRule::same_float_or_complex
            || entry.rule.op != "cublas_matmul" || !has_op(entry.rule.op))
        return false;
    if (!entry.dtypes) return true;
    return PySet_Contains(entry.dtypes, canonical_dtype(dtype)) == 1;
}

void kernel_select_bind(PyObject* candidates, PyObject* dtype_name) {
    Py_XINCREF(candidates);
    Py_XINCREF(dtype_name);
    Py_XDECREF(candidates_fn);
    Py_XDECREF(dtype_name_fn);
    candidates_fn = candidates;
    dtype_name_fn = dtype_name;
    ++registry_epoch;
}

void kernel_select_invalidate(PyObject* op_names) {
    for (auto& kv : resolved) release(kv.second);
    native_membership.clear();
    resolved.clear();
    Py_XINCREF(op_names);
    Py_XDECREF(registered_ops);
    registered_ops = op_names;
    ++registry_epoch;
}

PyObject* kernel_select(PyObject* op, PyObject* args, PyObject* kwargs) {
    if (!candidates_fn || !registered_ops)
        throw std::runtime_error("the native kernel selector is not bound");
    int present = PySet_Contains(registered_ops, op);
    if (present < 0) throw std::runtime_error("cannot test the registered operator set");
    if (!present) { Py_INCREF(Py_None); return Py_None; }
    SmallVector<VarHolder*, 8> tensors;
    collect(args, tensors, 0);
    if (kwargs && kwargs != Py_None && PyDict_Check(kwargs)) collect(kwargs, tensors, 0);
    SmallVector<Var*, 8> vars;
    bool placed = false;
    for (size_t i = 0; i < tensors.size(); i++) {
        Var* var = tensors[i]->var;
        vars.push_back(var);
        placed = placed || var->placement.explicit_backend;
    }
    // With no placed input the answer is where the result is being built:
    // the frontend's request, which this binding (it takes no Var) does not
    // enter a scope for. Without it `torch.arange()` on torch's default CPU
    // device picked the accelerator's kernel -- ACL's `index` code op -- and
    // then ran on the host, which that op has no source for.
    unique_ptr<TensorPlacementScope> requested;
    if (!placed) {
        TensorPlacement wanted = frontend_placement_request();
        if (wanted.explicit_backend) requested.reset(new TensorPlacementScope(wanted));
    }
    auto context = query_dispatch_context(vars.begin(), vars.size());
    requested.reset();
    string backend = context.backend == "acl_legacy" ? "acl" : context.backend;
    const char* op_name = PyUnicode_AsUTF8(op);
    if (!op_name) throw std::runtime_error("kernel operator must be a str");
    const auto& entries = lookup(op_name, backend);
    SmallVector<PyObject*, 8> names;
    for (auto& entry : entries) {
        if (entry.runtime_modes) {
            long mode = backend == "cpu" ? 0 : (runtime_use_cuda() ? runtime_use_cuda() : 1);
            PyObjHolder boxed(PyLong_FromLong(mode));
            int in = PySet_Contains(entry.runtime_modes, boxed.obj);
            if (in < 0) throw std::runtime_error("runtime_modes must be a set");
            if (!in) continue;
        }
        if (entry.dtypes) {
            if (names.empty() && !tensors.empty())
                for (auto* t : tensors) names.push_back(canonical_dtype(t->var->dtype()));
            bool all = true;
            for (auto* name : names) {
                int in = PySet_Contains(entry.dtypes, name);
                if (in < 0) throw std::runtime_error("dtypes must be a set");
                if (!in) { all = false; break; }
            }
            if (!all) continue;
        }
        if (entry.supports) {
            Verdict verdict = entry.rule.kind == NativeRule::none
                ? unknown : evaluate(entry.rule, args, kwargs);
            if (verdict == declines) continue;
            if (verdict == accepts) {
                Py_INCREF(entry.implementation);
                return entry.implementation;
            }
            PyObject* ok = PyObject_Call(entry.supports, args,
                                         kwargs && kwargs != Py_None ? kwargs : nullptr);
            if (!ok) return nullptr;
            int truth = PyObject_IsTrue(ok);
            Py_DECREF(ok);
            if (truth < 0) return nullptr;
            if (!truth) continue;
        }
        Py_INCREF(entry.implementation);
        return entry.implementation;
    }
    Py_INCREF(Py_None);
    return Py_None;
}

} // namespace jittor
