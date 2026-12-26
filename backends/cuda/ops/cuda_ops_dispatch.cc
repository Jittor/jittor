// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Single registration source of truth for all precompiled differentiable CUDA
// operators under backends/cuda/ops/. Frontends dispatch through the backend-
// neutral BackendOpSlot table (src/ops/backend_dispatch.{h,cc}).

#include <algorithm>
#include <limits>
#include <unordered_set>
#include "ops/backend_dispatch.h"
#include "ops/indexing/fast_scatter_op.h"
#include "bindings/pyjt/py_converter.h"
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/composite/clone_op.h"
#include "ops/composite/reshape_op.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/runtime.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

// Keep holder and capture checks at the frontend boundary. The op also
// calls this for direct construction, where dispatch may have been bypassed.
bool FastScatterOp::standalone_target(Var* x) {
    auto* holder = x->holder;
    return (!holder || (!holder->view && !holder->views && holder->var_holder_next == holder))
        && !x->share_next && !x->share_src && !x->flag(VarFlags::_kept)
        && !x->capture_owners && !graph_capture_active() && !state_capture_active();
}

namespace {

inline bool var_is_cuda_target(const Var* v) {
    if (!v) return false;
    if (v->placement.explicit_backend) {
        return v->placement.device.backend == BackendId::Cuda;
    }
    return runtime_use_cuda() && accelerator_backend_id() == BackendId::Cuda;
}

inline int var_cuda_device_index(const Var* v) {
    if (v->placement.explicit_backend) return v->placement.device.index;
    if (v->device_id >= 0) return v->device_id;
    return current_device();
}

inline VarHolder* check_cuda_vh(PyObject* obj, uint32_t dtype_mask = kDtypeAll,
                                bool allow_dynamic_shape = false) {
    if (!obj || !PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return nullptr;
    VarHolder* vh = GET_RAW_PTR(VarHolder, obj);
    if (!vh || !vh->var) return nullptr;
    if (!var_is_cuda_target(vh->var)) return nullptr;
    if (!allow_dynamic_shape && vh->var->has_dynamic_shape()) return nullptr;
    if (dtype_mask != kDtypeAll && (backend_dtype_bit(vh->var->dtype()) & dtype_mask) == 0)
        return nullptr;
    return vh;
}

inline bool same_cuda_device(const Var* a, const Var* b) {
    return var_cuda_device_index(a) == var_cuda_device_index(b);
}

inline bool parse_int(PyObject* obj, int& out) {
    if (!obj) return false;
    long v = PyLong_AsLong(obj);
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return false; }
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_int64(PyObject* obj, int64& out) {
    if (!obj) return false;
    long long v = PyLong_AsLongLong(obj);
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return false; }
    out = static_cast<int64>(v);
    return true;
}

inline bool parse_double(PyObject* obj, double& out) {
    if (!obj) return false;
    double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return false; }
    out = v;
    return true;
}

inline bool parse_bool(PyObject* obj, bool& out) {
    if (!obj) return false;
    if (!PyBool_Check(obj) && !PyLong_Check(obj)) return false;
    int v = PyObject_IsTrue(obj);
    if (v < 0) { PyErr_Clear(); return false; }
    out = (v != 0);
    return true;
}

inline bool parse_nanovec(PyObject* obj, NanoVector& out) {
    if (!obj || !is_type<NanoVector>(obj)) return false;
    out = from_py_object<NanoVector>(obj);
    return true;
}

inline PyObject* wrap_one(VarPtr&& vp) {
    return to_py_object<VarHolder*>(new VarHolder(move(vp)));
}

inline PyObject* wrap_many(vector<VarPtr>&& vps) {
    return to_py_object<vector_to_tuple<VarHolder*>>(make_vh_vector(move(vps)));
}

inline bool dsize_1_2_4_8(const Var* v) {
    size_t ds = v->dsize();
    return ds == 1 || ds == 2 || ds == 4 || ds == 8;
}

// ---------------- Elementwise ----------------

PyObject* cuda_dispatch_unary_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int op_code = 0, flags_arg = 0;
    double p0 = 0.0, p1 = 0.0;
    if (!parse_int(args[1], op_code)) return nullptr;
    if (nargs >= 3 && !parse_double(args[2], p0)) return nullptr;
    if (nargs >= 4 && !parse_double(args[3], p1)) return nullptr;
    if (nargs >= 5 && !parse_int(args[4], flags_arg)) return nullptr;
    const int budget = nvrtc_fusible_unary_ext_budget(op_code, x->var->dtype(), flags_arg);
    if (budget > 0 && can_fuse_lazy_unary_input(x->var, budget)) {
        return nullptr;
    }
    static auto ctor = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
    return wrap_one(ctor(x->grad_input(), op_code, p0, p1, flags_arg));
}

PyObject* cuda_dispatch_binary_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* y = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !y || x->var->dtype() != y->var->dtype()
            || x->var->shape != y->var->shape || !same_cuda_device(x->var, y->var))
        return nullptr;
    int op_code = 0;
    if (!parse_int(args[2], op_code)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");
    return wrap_one(ctor(x->grad_input(), y->grad_input(), op_code));
}

PyObject* cuda_dispatch_silu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs == 1) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
        if (!x) return nullptr;
        if (can_fuse_lazy_unary_input(x->var, silu_decomposed_ops(x->var->dtype())))
            return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*>("fast_silu");
        return wrap_one(ctor(x->grad_input()));
    }
    if (nargs == 2) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
        VarHolder* y = check_cuda_vh(args[1], kDtypeFloat3);
        if (!x || !y || x->var->dtype() != y->var->dtype() || !same_cuda_device(x->var, y->var))
            return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_silu");
        return wrap_one(ctor(x->grad_input(), y->grad_input()));
    }
    return nullptr;
}

PyObject* cuda_dispatch_glu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    int ndim = static_cast<int>(x->var->shape.size());
    if (ndim < 1) return nullptr;
    int d = dim < 0 ? dim + ndim : dim;
    if (d < 0 || d >= ndim || (x->var->shape[d] % 2) != 0) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int>("fast_glu");
    return wrap_one(ctor(x->grad_input(), d));
}

PyObject* cuda_dispatch_prelu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* w = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !w || x->var->dtype() != w->var->dtype() || !same_cuda_device(x->var, w->var))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_prelu");
    return wrap_one(ctor(x->grad_input(), w->grad_input()));
}

// ---------------- NN ----------------

PyObject* cuda_dispatch_softmax(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_log = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_log)) return nullptr;
    int ndim = static_cast<int>(x->var->shape.size());
    if (ndim < 1) return nullptr;
    int d = dim < 0 ? dim + ndim : dim;
    if (d < 0 || d >= ndim) return nullptr;
    for (int i = d + 1; i < ndim; ++i) {
        if (x->var->shape[i] != 1) return nullptr;
    }
    static auto ctor = op_constructor<VarPtr, Var*, int, bool>("fast_softmax");
    return wrap_one(ctor(x->grad_input(), d, is_log));
}

PyObject* cuda_dispatch_loss(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* t = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !t || x->var->num <= 0 || x->var->dtype() != t->var->dtype()
            || x->var->shape != t->var->shape || !same_cuda_device(x->var, t->var))
        return nullptr;
    int loss_kind = 0, red_mode = 2;
    double param = 1.0;
    if (!parse_int(args[2], loss_kind)) return nullptr;
    if (nargs >= 4 && !parse_double(args[3], param)) return nullptr;
    if (nargs >= 5 && !parse_int(args[4], red_mode)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, float64, int>("fast_loss");
    return wrap_one(ctor(x->grad_input(), t->grad_input(), loss_kind, param, red_mode));
}

PyObject* cuda_dispatch_nll_loss(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* t = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!x || !t || !same_cuda_device(x->var, t->var)) return nullptr;
    if (x->var->shape.size() != 2 || x->var->shape[0] <= 0 || x->var->shape[1] <= 0)
        return nullptr;
    // Overload 1: (x, target, ignore_idx=-100, red_mode=2)
    // Overload 2: (x, target, weight, ignore_idx=-100, red_mode=2)
    if (nargs >= 3 && PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type)) {
        VarHolder* w = check_cuda_vh(args[2], kDtypeFloat3);
        if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var))
            return nullptr;
        if (!runtime_flag_no_grad() && !w->var->is_stop_grad() && !w->var->flag(VarFlags::_requires_grad_disabled))
            return nullptr;
        int64 ignore_idx = -100;
        int red_mode = 2;
        if (nargs >= 4 && !parse_int64(args[3], ignore_idx)) return nullptr;
        if (nargs >= 5 && !parse_int(args[4], red_mode)) return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int64, int>("fast_nll_loss");
        return wrap_one(ctor(x->grad_input(), t->grad_input(), w->grad_input(), ignore_idx, red_mode));
    }
    if (nargs > 4) return nullptr;
    int64 ignore_idx = -100;
    int red_mode = 2;
    if (nargs >= 3 && !parse_int64(args[2], ignore_idx)) return nullptr;
    if (nargs >= 4 && !parse_int(args[3], red_mode)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int64, int>("fast_nll_loss");
    return wrap_one(ctor(x->grad_input(), t->grad_input(), ignore_idx, red_mode));
}

// Only the frontend's temporary tuple (or its view's private base_owner)
// may own a Python tensor we bypass. Never replace a retained holder, even
// if nobody has requested its gradient or registered a hook yet.
bool private_ce_holder(VarHolder* h, bool no_grad, Var* cast_input) {
    PyObject* obj = h->python_owner;
    if (!obj || Py_REFCNT(obj) != 1 || h->var_holder_next != h
            || !is_canonical_plain_torch_type(Py_TYPE(obj), false)
            || !is_canonical_disabled_torch_function(Py_TYPE(obj))) return false;
    auto** dict = _PyObject_GetDictPtr(obj);
    if (!dict || !*dict) return true;
    if (!PyDict_CheckExact(*dict)) return false;
    if (!PyDict_GET_SIZE(*dict)) return true;
    // Torch .float() annotates the widening itself during inference. This
    // one internal tag is harmless only when it names the actual operand.
    if (!no_grad || !cast_input || PyDict_GET_SIZE(*dict) != 1) return false;
    PyObject* tag = PyDict_GetItemString(*dict, "_jt_widen_src");
    if (!tag || !PyTuple_CheckExact(tag) || PyTuple_GET_SIZE(tag) != 2) return false;
    auto* source = check_cuda_vh(PyTuple_GET_ITEM(tag, 0), kDtypeFloat3);
    if (!source || source->var != cast_input) return false;
    // _modulated_ln_stamp stores (var_ptr, [id, storage identity, version]).
    // Only accept exact builtins: no arbitrary Python conversions here.
    PyObject* stamp = PyTuple_GET_ITEM(tag, 1);
    if (!PyTuple_CheckExact(stamp) || PyTuple_GET_SIZE(stamp) != 2) return false;
    PyObject* ptr = PyTuple_GET_ITEM(stamp, 0);
    PyObject* version = PyTuple_GET_ITEM(stamp, 1);
    int64 address;
    if (!PyLong_CheckExact(ptr) || !parse_int64(ptr, address) || address != source->var_ptr()
            || !PyList_CheckExact(version) || PyList_GET_SIZE(version) != 3) return false;
    const auto current = source->saved_storage_version();
    for (size_t i = 0; i < current.size(); ++i) {
        PyObject* item = PyList_GET_ITEM(version, i);
        if (!PyLong_CheckExact(item)) return false;
        const auto value = PyLong_AsUnsignedLongLong(item);
        if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        if (value != current[i]) return false;
    }
    return true;
}

// A version check cannot recover overwritten logits. saved_storage_readers
// orders pending reads before writes, but after forward a physical copy_
// can still overwrite even a leaf through a view or detach. Preserve the
// cast's snapshot boundary with a differentiable, independent 2-byte copy.
// Only a fresh, exclusively consumed GEMM result is provably private here.
VarPtr ce_training_input(Var* src) {
    if (!src->holder && !src->is_finished() && !src->mem_ptr && !src->is_sharing()
            && !src->share_next && !src->autograd_alias && src->_outputs.size() == 1
            && src->liveness.backward.count() == 1 && src->input()) {
        // These dynamically registered cuBLAS ops create a separate C and
        // write GEMM directly to it. A cuBLASLt Function's tape shares its
        // input, so it must keep the snapshot, as must generic code ops.
        for (const char* name : {"cublas_matmul", "cublas_batched_matmul"}) {
            auto def = get_op_definition(name, false);
            if (def && src->input()->is_op(def->id)) return VarPtr(src);
        }
    }
    static auto copy = op_constructor<VarPtr, Var*>("copy");
    return copy(src);
}

PyObject* cross_entropy_cast_source(VarHolder* arg) {
    if (rematerialization_has_recording_owner()) return nullptr;
    Var* x = arg->var;
    const bool no_grad = runtime_flag_no_grad();
    auto eligible = [&](Var* v) {
        return v->num == x->num && !v->has_dynamic_shape()
            && !v->has_unresolved_storage_layout() && v->is_contiguous()
            && v->placement == x->placement && var_is_cuda_target(v) && same_cuda_device(x, v)
            && !v->is_meta && !v->borrowed_storage && !v->flag(VarFlags::_is_swapped)
            && !v->capture_owners && !v->flag(VarFlags::_kept)
            && !v->flag(VarFlags::_capture_dynamic_input)
            && !v->flag(VarFlags::_execution_failed) && !v->flag(VarFlags::_graph_freed)
            && (no_grad || (!v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled)
                && !v->flag(VarFlags::_unrecorded_view)))
            && (!v->autograd_alias || !*v->autograd_alias->version);
    };
    if (x->num <= 0 || (x->shape.size() != 2 && x->shape.size() != 4)
            || x->holder != arg || arg->views) return nullptr;
    // Only an exclusive flattening view can keep a holder on an interior
    // cast. A weak (native) base still alive is held by somebody else.
    VarHolder* base = nullptr;
    if (auto* view = arg->view) {
        if (x->shape.size() != 2) return nullptr;
        for (const auto& step : view->steps)
            if (step.kind != VarViewStep::Reshape) return nullptr;
        base = view->base;
        if (base && (!view->base_owner || view->base_owner != base->python_owner
                || base->view || base->views != view || view->next)) return nullptr;
        if (!base && view->base_owner) return nullptr;
    }
    for (Var* v = x; ; ) {
        if (v->dtype() != ns_float32 || v->is_finished() || v->mem_ptr
                || !eligible(v) || v->grad_hook
                || v->_outputs.size() != (v == x ? 0u : 1u)
                || v->liveness.backward.count() != 1 + int(v != x && v->holder)
                || v->_inputs.size() != 1
                || v->_inputs.front().is_control()) return nullptr;
        Op* op = v->input();
        if (!op || op->rematerialization_owner || op->inputs().size() != 1
                || op->_inputs.front().is_control()
                || (!no_grad && (op->is_stop_grad() || op->flag(OpFlags::_requires_grad_disabled))))
            return nullptr;
        Var* src = op->input(0);
        const bool cast = op->is_op(op_ids::unary()) && op->ns == ns_cast;
        if (v->holder && ((v != x && (!cast || v->holder != base))
                || !private_ce_holder(v->holder, no_grad, cast ? src : nullptr)))
            return nullptr;
        if (cast) {
            if ((base && v->holder != base) || (v == x && arg->view)
                    || (src->dtype() != ns_float16 && src->dtype() != ns_bfloat16)
                    || src->shape != v->shape || !eligible(src)) return nullptr;
            VarPtr input = no_grad ? VarPtr(src) : ce_training_input(src);
            if (src->shape == x->shape) return wrap_one(move(input));
            static auto reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
            return wrap_one(reshape(input.ptr, x->shape));
        }
        // attach_view may insert a detached storage alias in no_grad. A
        // dense contiguous() already forwards its input. Never cross an
        // actual layout conversion, a slice, or a training detach.
        if (!dynamic_cast<ReshapeOp*>(op) && !(no_grad && dynamic_cast<CloneOp*>(op)
                && v->share_src == src && !v->share_offset && v->shape == src->shape
                && v->dtype() == src->dtype())) return nullptr;
        v = src;
    }
}

PyObject* cuda_dispatch_cross_entropy(PyObject* const* args, Py_ssize_t nargs) {
    // Private one-argument query, before the frontend permutes spatial logits.
    if (nargs == 1 && PyTuple_CheckExact(args[0]) && PyTuple_GET_SIZE(args[0]) == 1) {
        auto* x = check_cuda_vh(PyTuple_GET_ITEM(args[0], 0), kDtypeFloat3);
        return x ? cross_entropy_cast_source(x) : nullptr;
    }
    if (nargs < 2 || nargs > 7) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* t = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!x || !t || !same_cuda_device(x->var, t->var)) return nullptr;
    if (x->var->shape.size() != 2 || x->var->shape[0] <= 0 || x->var->shape[1] <= 0)
        return nullptr;
    // Overload 1: (x, target, has_ignore=True, ignore_idx=-100, red_mode=2, out_f32=False)
    // Overload 2: (x, target, weight, has_ignore=True, ignore_idx=-100, red_mode=2, out_f32=False)
    if (nargs >= 3 && PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type)) {
        VarHolder* w = check_cuda_vh(args[2], kDtypeFloat3);
        if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var))
            return nullptr;
        if (!runtime_flag_no_grad() && !w->var->is_stop_grad() && !w->var->flag(VarFlags::_requires_grad_disabled))
            return nullptr;
        bool has_ignore = true;
        int64 ignore_idx = -100;
        int red_mode = 2;
        bool out_f32 = false;
        if (nargs >= 4 && !parse_bool(args[3], has_ignore)) return nullptr;
        if (nargs >= 5 && !parse_int64(args[4], ignore_idx)) return nullptr;
        if (nargs >= 6 && !parse_int(args[5], red_mode)) return nullptr;
        if (nargs >= 7 && !parse_bool(args[6], out_f32)) return nullptr;
        static auto ctor = op_constructor<vector<VarPtr>, Var*, Var*, Var*, bool, int64, int, bool>("fast_cross_entropy");
        auto res = ctor(x->grad_input(), t->grad_input(), w->grad_input(), has_ignore, ignore_idx, red_mode, out_f32);
        return wrap_one(move(res[0]));
    }
    if (nargs > 6) return nullptr;
    bool has_ignore = true;
    int64 ignore_idx = -100;
    int red_mode = 2;
    bool out_f32 = false;
    if (nargs >= 3 && !parse_bool(args[2], has_ignore)) return nullptr;
    if (nargs >= 4 && !parse_int64(args[3], ignore_idx)) return nullptr;
    if (nargs >= 5 && !parse_int(args[4], red_mode)) return nullptr;
    if (nargs >= 6 && !parse_bool(args[5], out_f32)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, Var*, bool, int64, int, bool>("fast_cross_entropy");
    auto res = ctor(x->grad_input(), t->grad_input(), has_ignore, ignore_idx, red_mode, out_f32);
    return wrap_one(move(res[0]));
}

PyObject* cuda_dispatch_multi_tensor_l2_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 4) return nullptr;
    PyObject* seq = args[0];
    bool is_list = PyList_Check(seq);
    bool is_tuple = PyTuple_Check(seq);
    if (!is_list && !is_tuple) return nullptr;
    Py_ssize_t len = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (len <= 0) return nullptr;
    bool out_is_f64 = false;
    bool take_sqrt = true;
    if (nargs >= 2 && !parse_bool(args[1], out_is_f64)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], take_sqrt)) return nullptr;
    double order = 2;
    if (nargs >= 4 && !parse_double(args[3], order)) return nullptr;
    const bool no_grad_now = runtime_flag_no_grad();
    vector<Var*> vars;
    vars.reserve(static_cast<size_t>(len));
    Var* first = nullptr;
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = is_list ? PyList_GET_ITEM(seq, i) : PyTuple_GET_ITEM(seq, i);
        VarHolder* vh = check_cuda_vh(item, kDtypeFloat4);
        if (!vh || !vh->var->is_contiguous()) return nullptr;
        if (!no_grad_now && vh->get_requires_grad()) return nullptr;
        if (!first) first = vh->var;
        else if (!same_cuda_device(first, vh->var)) return nullptr;
        vars.push_back(vh->var);
    }
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, bool, bool, float64>("fast_multi_tensor_l2_norm");
    return wrap_one(ctor(move(vars), out_is_f64, take_sqrt, order));
}

PyObject* cuda_dispatch_multi_tensor_clip_scale(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 4) return nullptr;
    PyObject* seq = args[0];
    bool is_list = PyList_Check(seq);
    bool is_tuple = PyTuple_Check(seq);
    if (!is_list && !is_tuple) return nullptr;
    Py_ssize_t len = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (len <= 0) return nullptr;
    VarHolder* tn = check_cuda_vh(args[1], kDtypeFloat4);
    if (!tn || tn->var->num != 1) return nullptr;
    double max_norm = 0.0;
    double eps = 1e-6;
    if (!parse_double(args[2], max_norm)) return nullptr;
    if (nargs >= 4 && !parse_double(args[3], eps)) return nullptr;
    const bool no_grad_now = runtime_flag_no_grad();
    if (!no_grad_now && tn->get_requires_grad()) return nullptr;

    vector<Var*> vars;
    vars.reserve(static_cast<size_t>(len));
    std::unordered_set<Var*> seen;
    seen.reserve(static_cast<size_t>(len) * 2);
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = is_list ? PyList_GET_ITEM(seq, i) : PyTuple_GET_ITEM(seq, i);
        VarHolder* vh = check_cuda_vh(item, kDtypeFloat4);
        if (!vh || vh->view || vh->views || !vh->var->is_contiguous()
                || vh->var->flag(VarFlags::_kept)
                || !same_cuda_device(tn->var, vh->var))
            return nullptr;
        if (!no_grad_now && vh->get_requires_grad()) return nullptr;
        if (!seen.insert(vh->var).second) return nullptr;
        vars.push_back(vh->var);
    }
    // Clip-scale orders overlapping byte ranges at launch, once all
    // destination addresses (including lazy allocations) are known.
    static auto ctor = op_constructor<vector<VarPtr>, vector<Var*>&&, Var*, float64, float64>("fast_multi_tensor_clip_scale");
    return wrap_many(ctor(move(vars), tn->var, max_norm, eps));
}

PyObject* cuda_dispatch_cosine_sim(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    VarHolder* x1 = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* x2 = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x1 || !x2 || x1->var->dtype() != x2->var->dtype() || !same_cuda_device(x1->var, x2->var))
        return nullptr;
    int dim = 1;
    double eps = 1e-8;
    if (nargs >= 3 && !parse_int(args[2], dim)) return nullptr;
    if (nargs >= 4 && !parse_double(args[3], eps)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, float64>("fast_cosine_sim");
    return wrap_one(ctor(x1->grad_input(), x2->grad_input(), dim, eps));
}

PyObject* cuda_dispatch_layer_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    if (!runtime_flag_no_grad() && x->get_requires_grad()) return nullptr;
    if (nargs == 1 || (nargs == 2 && !PyObject_TypeCheck(args[1], &PyjtVarHolder.ht_type))) {
        double eps = 1e-5;
        if (nargs == 2 && !parse_double(args[1], eps)) return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
        return wrap_one(ctor(x->grad_input(), eps));
    }
    VarHolder* w = check_cuda_vh(args[1], kDtypeFloat3);
    if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var))
        return nullptr;
    if (!runtime_flag_no_grad() && w->get_requires_grad()) return nullptr;
    if (nargs == 2 || (nargs == 3 && !PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type))) {
        double eps = 1e-5;
        if (nargs == 3 && !parse_double(args[2], eps)) return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
        return wrap_one(ctor(x->grad_input(), w->grad_input(), eps));
    }
    VarHolder* b = check_cuda_vh(args[2], kDtypeFloat3);
    if (!b || b->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, b->var))
        return nullptr;
    if (!runtime_flag_no_grad() && b->get_requires_grad()) return nullptr;
    double eps = 1e-5;
    if (nargs == 4 && !parse_double(args[3], eps)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
    return wrap_one(ctor(x->grad_input(), w->grad_input(), b->grad_input(), eps));
}

PyObject* cuda_dispatch_rms_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* w = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !w || x->var->dtype() != w->var->dtype() || !same_cuda_device(x->var, w->var))
        return nullptr;
    if (!runtime_flag_no_grad() && (x->get_requires_grad() || w->get_requires_grad())) return nullptr;
    double eps = 1e-6;
    bool round_before_weight = true;
    if (nargs >= 3 && !parse_double(args[2], eps)) return nullptr;
    if (nargs == 4 && !parse_bool(args[3], round_before_weight)) return nullptr;
    if (round_before_weight) {
        static auto ctor = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
        return wrap_one(ctor(x->grad_input(), w->grad_input(), eps));
    }
    static auto ctor = op_constructor<VarPtr, Var*, Var*, float64, bool>("fast_rms_norm");
    return wrap_one(ctor(x->grad_input(), w->grad_input(), eps, false));
}

// ---------------- Reduce & Scan ----------------

PyObject* cuda_dispatch_reduce_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1 || x->var->shape[x->var->shape.size() - 1] <= 0)
        return nullptr;
    int kind = 0;
    double param = 0.0;
    bool keepdims = false;
    if (!parse_int(args[1], kind)) return nullptr;
    if (nargs >= 3 && !parse_double(args[2], param)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], keepdims)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int, float64, bool>("fast_reduce_ext");
    return wrap_one(ctor(x->grad_input(), kind, param, keepdims));
}

PyObject* cuda_dispatch_arg_reduce(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3 | kDtypeInt32_64);
    if (!x) return nullptr;
    bool is_min = false, keepdims = false;
    if (nargs >= 2 && !parse_bool(args[1], is_min)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], keepdims)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, bool, bool>("fast_arg_reduce");
    return wrap_many(ctor(x->grad_input(), is_min, keepdims));
}

PyObject* cuda_dispatch_scan(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_prod = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_prod)) return nullptr;
    // A warp carries its rounded prefix from tile to tile. Let the
    // device-wide CUB scan handle long single-row sums in both directions.
    const auto& shape = x->var->shape;
    int axis = dim < 0 ? dim + shape.size() : dim;
    if (!is_prod && x->var->dtype() == ns_float32 && axis >= 0 && axis < shape.size()
            && shape[axis] >= 32768 && x->var->num == shape[axis])
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int, bool>("fast_scan");
    return wrap_one(ctor(x->grad_input(), dim, is_prod));
}

PyObject* cuda_dispatch_cumminmax(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_min = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_min)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, int, bool>("fast_cumminmax");
    return wrap_many(ctor(x->grad_input(), dim, is_min));
}

PyObject* cuda_dispatch_count_nonzero(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    if (!x) return nullptr;
    int dim = -1000;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int>("fast_count_nonzero");
    return wrap_one(ctor(x->grad_input(), dim));
}

// ---------------- Sorting & Selection ----------------

PyObject* cuda_dispatch_order(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 4 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1) return nullptr;
    int64 width = x->var->shape[x->var->shape.size() - 1];
    if (width <= 0 || width > 2048) return nullptr;
    int64 k = 0;
    bool largest = true, keepdim = false;
    int mode = 0;
    if (!parse_int64(args[1], k)) return nullptr;
    if (!parse_bool(args[2], largest)) return nullptr;
    if (!parse_int(args[3], mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], keepdim)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, int64, bool, int, bool>("fast_order");
    return wrap_many(ctor(x->grad_input(), k, largest, mode, keepdim));
}

PyObject* cuda_dispatch_unique(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat32 | kDtypeInt32_64, /*allow_dynamic_shape=*/true);
    if (!x) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*>("fast_unique");
    return wrap_one(ctor(x->grad_input()));
}

PyObject* cuda_dispatch_nonzero(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6, /*allow_dynamic_shape=*/true);
    if (!x) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*>("fast_nonzero");
    return wrap_one(ctor(x->grad_input()));
}

PyObject* cuda_dispatch_masked_select(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    VarHolder* m = check_cuda_vh(args[1], kDtypeBool);
    if (!x || !m || !dsize_1_2_4_8(x->var)
            || x->var->has_dynamic_shape() || m->var->has_dynamic_shape()
            || x->var->shape != m->var->shape
            || !same_cuda_device(x->var, m->var))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_masked_select");
    return wrap_one(ctor(x->grad_input(), m->grad_input()));
}

PyObject* cuda_dispatch_searchsorted(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    constexpr uint32_t kMask = kDtypeFloat3 | kDtypeInt32_64;
    VarHolder* s = check_cuda_vh(args[0], kMask);
    VarHolder* v = check_cuda_vh(args[1], kMask);
    if (!s || !v || s->var->dtype() != v->var->dtype() || !same_cuda_device(s->var, v->var))
        return nullptr;
    bool right = false, out_i32 = false;
    if (nargs >= 3 && !parse_bool(args[2], right)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], out_i32)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, bool, bool>("fast_searchsorted");
    return wrap_one(ctor(s->grad_input(), v->grad_input(), right, out_i32));
}

// ---------------- Indexing & Shape ----------------

PyObject* cuda_dispatch_embedding(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 6) return nullptr;
    VarHolder* w = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* idx = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!w || !idx || !same_cuda_device(w->var, idx->var)) return nullptr;
    int64 padding_idx = -1;
    bool has_max_norm = false;
    double max_norm = 0.0, norm_type = 2.0;
    if (nargs >= 3 && !parse_int64(args[2], padding_idx)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], has_max_norm)) return nullptr;
    if (has_max_norm) return nullptr;
    if (nargs >= 5 && !parse_double(args[4], max_norm)) return nullptr;
    if (nargs >= 6 && !parse_double(args[5], norm_type)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int64, bool, float, float>("fast_embedding");
    return wrap_one(ctor(w->grad_input(), idx->grad_input(), padding_idx,
                         has_max_norm, static_cast<float>(max_norm), static_cast<float>(norm_type)));
}

PyObject* cuda_dispatch_gather(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    VarHolder* idx = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!x || !idx || !dsize_1_2_4_8(x->var) || !same_cuda_device(x->var, idx->var))
        return nullptr;
    const bool need_grad = !runtime_flag_no_grad()
        && !x->var->is_stop_grad()
        && !x->var->flag(VarFlags::_requires_grad_disabled);
    if (need_grad && (backend_dtype_bit(x->var->dtype()) & (kDtypeFloat3 | kDtypeInt32)) == 0)
        return nullptr;
    int dim = 0, mode = 0;
    if (!parse_int(args[2], dim) || !parse_int(args[3], mode)) return nullptr;
    if (mode != 2) {
        int ndim = static_cast<int>(x->var->shape.size());
        if (ndim < 1) return nullptr;
        int d = dim < 0 ? dim + ndim : dim;
        if (d < 0 || d >= ndim) return nullptr;
        if (mode == 0) {
            if (static_cast<int>(idx->var->shape.size()) != ndim) return nullptr;
            for (int i = 0; i < ndim; ++i)
                if (i != d && idx->var->shape[i] != x->var->shape[i]) return nullptr;
        } else if (mode == 1) {
            if (idx->var->shape.size() != 1) return nullptr;
        } else {
            return nullptr;
        }
    }
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_gather");
    return wrap_one(ctor(x->grad_input(), idx->grad_input(), dim, mode));
}

PyObject* cuda_dispatch_scatter(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 4 || nargs > 9) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    VarHolder* idx = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!x || !idx || !same_cuda_device(x->var, idx->var))
        return nullptr;
    int dim = 0, mode = 0;
    double alpha = 1.0;
    bool zero_base = false;
    bool in_place = false;
    bool version_recorded = false;
    if (!parse_int(args[3], dim)) return nullptr;
    if (nargs >= 5 && !parse_double(args[4], alpha)) return nullptr;
    if (nargs >= 6 && !parse_int(args[5], mode)) return nullptr;
    if (nargs >= 7 && !parse_bool(args[6], zero_base)) return nullptr;
    if (nargs >= 8 && !parse_bool(args[7], in_place)) return nullptr;
    if (nargs >= 9 && !parse_bool(args[8], version_recorded)) return nullptr;
    const int base_mode = mode & ~FastScatterOp::strict_bounds;
    if (args[2] == Py_None && (base_mode == 3 || base_mode == 4)) {
        const NanoString xdt = x->var->dtype();
        if (base_mode == 4 && (backend_dtype_bit(xdt) & (kDtypeFloat3 | kDtypeInt32)) == 0)
            return nullptr;
        // Guard integer casts against UB on NaN/Inf/out-of-range doubles.
        if (xdt == ns_int32) {
            if (!std::isfinite(alpha) || alpha < -2147483648.0 || alpha > 2147483647.0)
                return nullptr;
        } else if (xdt == ns_int64) {
            if (!std::isfinite(alpha) || alpha < -9007199254740992.0 || alpha > 9007199254740992.0)
                return nullptr;
        }
        int ndim = static_cast<int>(x->var->shape.size());
        if (ndim < 1) return nullptr;
        int d = dim < 0 ? dim + ndim : dim;
        if (d < 0 || d >= ndim) return nullptr;
        if (static_cast<int>(idx->var->shape.size()) != ndim) return nullptr;
        for (int a = 0; a < ndim; ++a)
            if (a != d && idx->var->shape[a] != x->var->shape[a]) return nullptr;
        static auto ctor_sc = op_constructor<VarPtr, Var*, Var*, int, double, int, bool>("fast_scatter");
        return wrap_one(ctor_sc(x->grad_input(), idx->grad_input(), dim, alpha, mode, zero_base));
    }
    VarHolder* src = check_cuda_vh(args[2], kDtypeBasic6);
    if (!src || x->var->dtype() != src->var->dtype() || !same_cuda_device(x->var, src->var))
        return nullptr;
    if (base_mode != 0 && (backend_dtype_bit(x->var->dtype()) & (kDtypeFloat3 | kDtypeInt32)) == 0)
        return nullptr;
    {
        int ndim = static_cast<int>(x->var->shape.size());
        if (ndim < 1) return nullptr;
        int d = dim < 0 ? dim + ndim : dim;
        if (d < 0 || d >= ndim) return nullptr;
        if (base_mode == 2) {
            if (idx->var->shape.size() != 1 || static_cast<int>(src->var->shape.size()) != ndim
                    || src->var->shape[d] != idx->var->shape[0])
                return nullptr;
            for (int a = 0; a < ndim; ++a)
                if (a != d && src->var->shape[a] != x->var->shape[a]) return nullptr;
        } else if (base_mode == 0 || base_mode == 1) {
            if (idx->var->shape != src->var->shape || static_cast<int>(idx->var->shape.size()) != ndim)
                return nullptr;
            for (int a = 0; a < ndim; ++a)
                if (a != d && idx->var->shape[a] != x->var->shape[a]) return nullptr;
        } else {
            return nullptr;
        }
    }
    if (in_place) {
        static auto ctor_ip = op_constructor<VarPtr, Var*, Var*, Var*, int, double, int, bool, bool, bool>("fast_scatter");
        return wrap_one(ctor_ip(x->grad_input(), idx->grad_input(), src->grad_input(),
                                dim, alpha, mode, zero_base, true, version_recorded));
    }
    static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int, double, int, bool>("fast_scatter");
    return wrap_one(ctor(x->grad_input(), idx->grad_input(), src->grad_input(),
                         dim, alpha, mode, zero_base));
}

PyObject* cuda_dispatch_masked_fill(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    VarHolder* m = check_cuda_vh(args[1], kDtypeBool);
    if (!x || !m || x->var->shape != m->var->shape || !same_cuda_device(x->var, m->var))
        return nullptr;
    double fill_val = 0.0;
    if (!parse_double(args[2], fill_val)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, double>("fast_masked_fill");
    return wrap_one(ctor(x->grad_input(), m->grad_input(), fill_val));
}

PyObject* cuda_dispatch_shape(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    if (!x || !dsize_1_2_4_8(x->var)) return nullptr;
    int p0 = 0, mode = 0;
    int64 p1 = 0;
    if (!parse_int(args[1], p0) || !parse_int64(args[2], p1) || !parse_int(args[3], mode))
        return nullptr;
    if ((mode == 2 || mode == 3) && x->var->dsize() != 2 && x->var->dsize() != 4)
        return nullptr;
    if (mode == 4 && (backend_dtype_bit(x->var->dtype()) & kDtypeFloat3) == 0)
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int, int64, int>("fast_shape");
    return wrap_one(ctor(x->grad_input(), p0, p1, mode));
}

PyObject* cuda_dispatch_repeat(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    if (!x || !dsize_1_2_4_8(x->var)) return nullptr;
    int ndim = static_cast<int>(x->var->shape.size());
    if (ndim < 1 || ndim > 6) return nullptr;
    NanoVector repeats;
    if (!parse_nanovec(args[1], repeats) || static_cast<int>(repeats.size()) != ndim)
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, NanoVector>("fast_repeat");
    return wrap_one(ctor(x->grad_input(), repeats));
}

PyObject* cuda_dispatch_cat2(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs >= 2 && nargs <= 4 && PyObject_TypeCheck(args[1], &PyjtVarHolder.ht_type)) {
        VarHolder* a = check_cuda_vh(args[0], kDtypeAll);
        VarHolder* b = check_cuda_vh(args[1], kDtypeAll);
        if (!a || !b || !dsize_1_2_4_8(a->var) || a->var->dtype() != b->var->dtype()
                || !same_cuda_device(a->var, b->var))
            return nullptr;
        int dim = 0;
        bool neg_a = false;
        if (nargs >= 3 && !parse_int(args[2], dim)) return nullptr;
        if (nargs >= 4 && !parse_bool(args[3], neg_a)) return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_cat2");
        return wrap_one(ctor(a->grad_input(), b->grad_input(), dim, neg_a));
    }
    if (nargs == 5) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
        if (!x || !dsize_1_2_4_8(x->var)) return nullptr;
        int dim = 0;
        int64 fill_len = 0, fill_bits = 0;
        bool fill_first = false;
        if (!parse_int(args[1], dim) || !parse_int64(args[2], fill_len)
                || !parse_int64(args[3], fill_bits) || !parse_bool(args[4], fill_first))
            return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, int, int64, int64, bool>("fast_cat2");
        return wrap_one(ctor(x->grad_input(), dim, fill_len, fill_bits, fill_first));
    }
    return nullptr;
}

PyObject* cuda_dispatch_cat_n(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) return nullptr;
    PyObject* seq = args[0];
    Py_ssize_t len = 0;
    bool is_list = PyList_Check(seq);
    bool is_tuple = PyTuple_Check(seq);
    if (!is_list && !is_tuple) return nullptr;
    len = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (len < 2 || len > 32) return nullptr;
    int dim = 0;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    vector<Var*> vars;
    vars.reserve(static_cast<size_t>(len));
    Var* first = nullptr;
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = is_list ? PyList_GET_ITEM(seq, i) : PyTuple_GET_ITEM(seq, i);
        VarHolder* vh = check_cuda_vh(item, kDtypeAll);
        if (!vh || !dsize_1_2_4_8(vh->var)) return nullptr;
        if (!first) first = vh->var;
        else if (vh->var->dtype() != first->dtype() || !same_cuda_device(first, vh->var))
            return nullptr;
        vars.push_back(vh->grad_input());
    }
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");
    return wrap_one(ctor(move(vars), dim));
}

PyObject* cuda_dispatch_slice_fill(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    if (!x) return nullptr;
    NanoVector starts, lens, steps;
    double fill_val = 0.0;
    if (!parse_nanovec(args[1], starts) || !parse_nanovec(args[2], lens)
            || !parse_nanovec(args[3], steps) || !parse_double(args[4], fill_val))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, float64>("fast_slice_fill");
    return wrap_one(ctor(x->grad_input(), starts, lens, steps, fill_val));
}

// ---------------- Vision ----------------

PyObject* cuda_dispatch_avg_pool(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    NanoVector kernel, stride, padding, out_spatial;
    bool count_include_pad = true;
    int mode = 0;
    if (!parse_nanovec(args[1], kernel) || !parse_nanovec(args[2], stride)
            || !parse_nanovec(args[3], padding) || !parse_nanovec(args[4], out_spatial)
            || !parse_bool(args[5], count_include_pad) || !parse_int(args[6], mode))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool");
    return wrap_one(ctor(x->grad_input(), kernel, stride, padding, out_spatial, count_include_pad, mode));
}

PyObject* cuda_dispatch_max_pool(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 5 || nargs > 7) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    NanoVector kernel, stride, padding, out_spatial;
    bool need_indices = false, is_3d = false;
    if (!parse_nanovec(args[1], kernel) || !parse_nanovec(args[2], stride)
            || !parse_nanovec(args[3], padding) || !parse_nanovec(args[4], out_spatial))
        return nullptr;
    if (nargs >= 6 && !parse_bool(args[5], need_indices)) return nullptr;
    if (nargs >= 7 && !parse_bool(args[6], is_3d)) return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, bool>("fast_max_pool");
    return wrap_many(ctor(x->grad_input(), kernel, stride, padding, out_spatial, need_indices, is_3d));
}

PyObject* cuda_dispatch_resize(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 6) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int64 oH = 0, oW = 0;
    int mode = 0;
    bool align_corners = false, tf_mode = false;
    if (!parse_int64(args[1], oH) || !parse_int64(args[2], oW)) return nullptr;
    if (nargs >= 4 && !parse_int(args[3], mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], align_corners)) return nullptr;
    if (nargs >= 6 && !parse_bool(args[5], tf_mode)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize");
    return wrap_one(ctor(x->grad_input(), oH, oW, mode, align_corners, tf_mode));
}

PyObject* cuda_dispatch_grid_sample(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* grid = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !grid || x->var->dtype() != grid->var->dtype() || !same_cuda_device(x->var, grid->var))
        return nullptr;
    int mode = 0, padding_mode = 0;
    bool align_corners = false;
    if (nargs >= 3 && !parse_int(args[2], mode)) return nullptr;
    if (nargs >= 4 && !parse_int(args[3], padding_mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], align_corners)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int, bool>("fast_grid_sample");
    return wrap_one(ctor(x->grad_input(), grid->grad_input(), mode, padding_mode, align_corners));
}

PyObject* cuda_dispatch_affine_grid(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 4) return nullptr;
    VarHolder* theta = check_cuda_vh(args[0], kDtypeFloat3);
    if (!theta) return nullptr;
    int64 H = 0, W = 0;
    bool align_corners = false;
    if (!parse_int64(args[1], H) || !parse_int64(args[2], W)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], align_corners)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int64, int64, bool>("fast_affine_grid");
    return wrap_one(ctor(theta->grad_input(), H, W, align_corners));
}

PyObject* cuda_dispatch_pad4d(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 5 || nargs > 7) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3 | kDtypeInt32_64);
    if (!x || x->var->shape.size() != 4) return nullptr;
    int64 pl = 0, pr = 0, pt = 0, pb = 0;
    int mode = 0;
    double fill_val = 0.0;
    if (!parse_int64(args[1], pl) || !parse_int64(args[2], pr)
            || !parse_int64(args[3], pt) || !parse_int64(args[4], pb))
        return nullptr;
    if (pl < 0 || pr < 0 || pt < 0 || pb < 0) return nullptr;
    if (nargs >= 6 && !parse_int(args[5], mode)) return nullptr;
    if (nargs >= 7 && !parse_double(args[6], fill_val)) return nullptr;
    if (mode < 0 || mode > 3) return nullptr;
    if (mode == 2 && (pl >= x->var->shape[3] || pr >= x->var->shape[3]
                      || pt >= x->var->shape[2] || pb >= x->var->shape[2]))
        return nullptr;
    if (mode == 3 && (pl > x->var->shape[3] || pr > x->var->shape[3]
                      || pt > x->var->shape[2] || pb > x->var->shape[2]))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int, double>("fast_pad4d");
    return wrap_one(ctor(x->grad_input(), pl, pr, pt, pb, mode, fill_val));
}

// ---------------- Linalg ----------------

PyObject* cuda_dispatch_dot(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* a = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* b = check_cuda_vh(args[1], kDtypeFloat3);
    if (!a || !b || a->var->dtype() != b->var->dtype() || !same_cuda_device(a->var, b->var))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_dot");
    return wrap_one(ctor(a->grad_input(), b->grad_input()));
}

PyObject* cuda_dispatch_linalg_pair(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    VarHolder* a = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* b = check_cuda_vh(args[1], kDtypeFloat3);
    if (!a || !b || a->var->dtype() != b->var->dtype() || !same_cuda_device(a->var, b->var))
        return nullptr;
    int dim = 0, mode = 0;
    if (!parse_int(args[2], dim) || !parse_int(args[3], mode)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_linalg_pair");
    return wrap_one(ctor(a->grad_input(), b->grad_input(), dim, mode));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_unary_ext    (BackendId::Cuda, BackendOpSlot::UnaryExt,     cuda_dispatch_unary_ext,     "fast_unary_ext",     kDtypeFloat3);
RegisterBackendOp reg_cuda_binary_ext   (BackendId::Cuda, BackendOpSlot::BinaryExt,    cuda_dispatch_binary_ext,    "fast_binary_ext",    kDtypeFloat3);
RegisterBackendOp reg_cuda_silu         (BackendId::Cuda, BackendOpSlot::Silu,         cuda_dispatch_silu,          "fast_silu",          kDtypeFloat3);
RegisterBackendOp reg_cuda_glu          (BackendId::Cuda, BackendOpSlot::Glu,          cuda_dispatch_glu,           "fast_glu",           kDtypeFloat3);
RegisterBackendOp reg_cuda_prelu        (BackendId::Cuda, BackendOpSlot::Prelu,        cuda_dispatch_prelu,         "fast_prelu",         kDtypeFloat3);
RegisterBackendOp reg_cuda_softmax      (BackendId::Cuda, BackendOpSlot::Softmax,      cuda_dispatch_softmax,       "fast_softmax",       kDtypeFloat3);
RegisterBackendOp reg_cuda_loss         (BackendId::Cuda, BackendOpSlot::Loss,         cuda_dispatch_loss,          "fast_loss",          kDtypeFloat3);
RegisterBackendOp reg_cuda_nll_loss     (BackendId::Cuda, BackendOpSlot::NllLoss,      cuda_dispatch_nll_loss,      "fast_nll_loss",      kDtypeFloat3);
RegisterBackendOp reg_cuda_cross_entropy(BackendId::Cuda, BackendOpSlot::CrossEntropy, cuda_dispatch_cross_entropy, "fast_cross_entropy", kDtypeFloat3);
RegisterBackendOp reg_cuda_mt_l2_norm   (BackendId::Cuda, BackendOpSlot::MultiTensorL2Norm,    cuda_dispatch_multi_tensor_l2_norm,    "fast_multi_tensor_l2_norm",    kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_mt_clip_scale(BackendId::Cuda, BackendOpSlot::MultiTensorClipScale, cuda_dispatch_multi_tensor_clip_scale, "fast_multi_tensor_clip_scale", kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_cosine_sim   (BackendId::Cuda, BackendOpSlot::CosineSim,    cuda_dispatch_cosine_sim,    "fast_cosine_sim",    kDtypeFloat3);
RegisterBackendOp reg_cuda_layer_norm   (BackendId::Cuda, BackendOpSlot::LayerNorm,    cuda_dispatch_layer_norm,    "fast_layer_norm",    kDtypeFloat3);
RegisterBackendOp reg_cuda_rms_norm     (BackendId::Cuda, BackendOpSlot::RmsNorm,      cuda_dispatch_rms_norm,      "fast_rms_norm",      kDtypeFloat3);
RegisterBackendOp reg_cuda_reduce_ext   (BackendId::Cuda, BackendOpSlot::ReduceExt,    cuda_dispatch_reduce_ext,    "fast_reduce_ext",    kDtypeFloat3);
RegisterBackendOp reg_cuda_arg_reduce   (BackendId::Cuda, BackendOpSlot::ArgReduce,    cuda_dispatch_arg_reduce,    "fast_arg_reduce",    kDtypeFloat3 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_scan         (BackendId::Cuda, BackendOpSlot::Scan,         cuda_dispatch_scan,          "fast_scan",          kDtypeFloat3);
RegisterBackendOp reg_cuda_cumminmax    (BackendId::Cuda, BackendOpSlot::Cumminmax,    cuda_dispatch_cumminmax,     "fast_cumminmax",     kDtypeFloat3);
RegisterBackendOp reg_cuda_count_nonzero(BackendId::Cuda, BackendOpSlot::CountNonzero, cuda_dispatch_count_nonzero, "fast_count_nonzero", kDtypeBasic6, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_order        (BackendId::Cuda, BackendOpSlot::Order,        cuda_dispatch_order,         "fast_order",         kDtypeFloat3);
RegisterBackendOp reg_cuda_unique       (BackendId::Cuda, BackendOpSlot::Unique,       cuda_dispatch_unique,        "fast_unique",        kDtypeFloat32 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_nonzero      (BackendId::Cuda, BackendOpSlot::Nonzero,      cuda_dispatch_nonzero,       "fast_nonzero",       kDtypeBasic6);
RegisterBackendOp reg_cuda_masked_select(BackendId::Cuda, BackendOpSlot::MaskedSelect, cuda_dispatch_masked_select, "fast_masked_select", kDtypeAll);
RegisterBackendOp reg_cuda_searchsorted (BackendId::Cuda, BackendOpSlot::Searchsorted, cuda_dispatch_searchsorted,  "fast_searchsorted",  kDtypeFloat3 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_embedding    (BackendId::Cuda, BackendOpSlot::Embedding,    cuda_dispatch_embedding,     "fast_embedding",     kDtypeFloat3);
RegisterBackendOp reg_cuda_gather       (BackendId::Cuda, BackendOpSlot::Gather,       cuda_dispatch_gather,        "fast_gather",        kDtypeAll);
RegisterBackendOp reg_cuda_scatter      (BackendId::Cuda, BackendOpSlot::Scatter,      cuda_dispatch_scatter,       "fast_scatter",       kDtypeBasic6);
RegisterBackendOp reg_cuda_masked_fill  (BackendId::Cuda, BackendOpSlot::MaskedFill,   cuda_dispatch_masked_fill,   "fast_masked_fill",   kDtypeBasic6, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_shape        (BackendId::Cuda, BackendOpSlot::Shape,        cuda_dispatch_shape,         "fast_shape",         kDtypeAll);
RegisterBackendOp reg_cuda_repeat       (BackendId::Cuda, BackendOpSlot::Repeat,       cuda_dispatch_repeat,        "fast_repeat",        kDtypeAll, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_cat2         (BackendId::Cuda, BackendOpSlot::Cat2,         cuda_dispatch_cat2,          "fast_cat2",          kDtypeAll, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_cat_n        (BackendId::Cuda, BackendOpSlot::CatN,         cuda_dispatch_cat_n,         "fast_cat_n",         kDtypeAll, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_slice_fill   (BackendId::Cuda, BackendOpSlot::SliceFill,    cuda_dispatch_slice_fill,    "fast_slice_fill",    kDtypeBasic6);
RegisterBackendOp reg_cuda_avg_pool     (BackendId::Cuda, BackendOpSlot::AvgPool,      cuda_dispatch_avg_pool,      "fast_avg_pool",      kDtypeFloat3, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_max_pool     (BackendId::Cuda, BackendOpSlot::MaxPool,      cuda_dispatch_max_pool,      "fast_max_pool",      kDtypeFloat3, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_resize       (BackendId::Cuda, BackendOpSlot::Resize,       cuda_dispatch_resize,        "fast_resize",        kDtypeFloat3);
RegisterBackendOp reg_cuda_grid_sample  (BackendId::Cuda, BackendOpSlot::GridSample,   cuda_dispatch_grid_sample,   "fast_grid_sample",   kDtypeFloat3);
RegisterBackendOp reg_cuda_affine_grid  (BackendId::Cuda, BackendOpSlot::AffineGrid,   cuda_dispatch_affine_grid,   "fast_affine_grid",   kDtypeFloat3);
RegisterBackendOp reg_cuda_pad4d        (BackendId::Cuda, BackendOpSlot::Pad4d,        cuda_dispatch_pad4d,         "fast_pad4d",         kDtypeFloat3 | kDtypeInt32_64, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_dot          (BackendId::Cuda, BackendOpSlot::Dot,          cuda_dispatch_dot,           "fast_dot",           kDtypeFloat3);
RegisterBackendOp reg_cuda_linalg_pair  (BackendId::Cuda, BackendOpSlot::LinalgPair,   cuda_dispatch_linalg_pair,   "fast_linalg_pair",   kDtypeFloat3);

} // namespace
} // namespace jittor
