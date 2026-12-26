// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the nn domain.

#include "ops/composite/clone_op.h"
#include "ops/composite/reshape_op.h"
#include "runtime/rematerialization_scope.h"
#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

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

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_softmax      (BackendId::Cuda, BackendOpSlot::Softmax,      cuda_dispatch_softmax,       "fast_softmax",       kDtypeFloat3);
RegisterBackendOp reg_cuda_loss         (BackendId::Cuda, BackendOpSlot::Loss,         cuda_dispatch_loss,          "fast_loss",          kDtypeFloat3);
RegisterBackendOp reg_cuda_nll_loss     (BackendId::Cuda, BackendOpSlot::NllLoss,      cuda_dispatch_nll_loss,      "fast_nll_loss",      kDtypeFloat3);
RegisterBackendOp reg_cuda_cross_entropy(BackendId::Cuda, BackendOpSlot::CrossEntropy, cuda_dispatch_cross_entropy, "fast_cross_entropy", kDtypeFloat3);
RegisterBackendOp reg_cuda_cosine_sim   (BackendId::Cuda, BackendOpSlot::CosineSim,    cuda_dispatch_cosine_sim,    "fast_cosine_sim",    kDtypeFloat3);
RegisterBackendOp reg_cuda_layer_norm   (BackendId::Cuda, BackendOpSlot::LayerNorm,    cuda_dispatch_layer_norm,    "fast_layer_norm",    kDtypeFloat3);
RegisterBackendOp reg_cuda_rms_norm     (BackendId::Cuda, BackendOpSlot::RmsNorm,      cuda_dispatch_rms_norm,      "fast_rms_norm",      kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_nn_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
