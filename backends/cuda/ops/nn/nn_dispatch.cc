// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the nn domain.
//
// Single-path architecture: each operator owns ONE BackendOpSlot entry and
// ONE precompiled .cu launcher. Materialized non-grad CUDA inputs execute the
// launcher directly via fast_direct_exec.h; lazy / trainable / captured inputs
// build the corresponding Fast*Op graph node calling the exact same launcher.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/clone_op.h"
#include "ops/composite/index_bounds.h"
#include "ops/composite/reshape_op.h"
#include "ops/dispatch_common.h"
#include "ops/fast_direct_exec.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/rematerialization_scope.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

static inline int nn_float_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
enum class RowOp { Softmax, RmsNorm, LayerNorm };

// Match before constructing the consumer. At this point zero outgoing edges
// means this call would be the first reader. Do not mutate or steal the
// producer: a Python reference to the residual must remain usable afterwards.
PyObject* try_binary_row(VarHolder* h, RowOp kind, VarHolder* weight = nullptr,
                         VarHolder* bias = nullptr, float eps = 0, bool round = true) {
    if (h->var->is_finished() || !runtime_flag_no_grad() || !prepare_direct_exec_cuda())
        return nullptr;
    Var* z = h->var;
    if (!z || !z->shape.size() || z->is_finished() || z->mem_ptr || z->num <= 0 || !z->is_stop_grad() ||
        z->holder != h || h->var_holder_next != h || h->view || h->views ||
        cuda_direct_detail::has_blocking_direct_wrapper_state(h->python_owner) ||
        z->grad_hook || z->is_meta || z->borrowed_storage || z->is_sharing() ||
        z->share_next || z->autograd_alias || z->capture_owners || z->has_dynamic_shape() ||
        z->has_unresolved_storage_layout() || !z->is_contiguous() ||
        z->flag(VarFlags::_stop_fuse) || z->flag(VarFlags::_kept) ||
        z->flag(VarFlags::_execution_failed) || z->flag(VarFlags::_graph_freed) ||
        z->flag(VarFlags::_capture_dynamic_input) || z->flags.get(NodeFlags::_fetch) ||
        !z->_outputs.empty() || z->_inputs.size() != 1 || z->_inputs.front().is_control())
        return nullptr;
    Op* op = z->input();
    if (!op || !op->is_op(op_ids::binary()) || op->rematerialization_owner ||
        op->_inputs.size() != 2 || op->_inputs[0].is_control() || op->_inputs[1].is_control() ||
        static_cast<BinaryOp*>(op)->layout_value) return nullptr;
    const bool softmax = kind == RowOp::Softmax;
    const bool mul = op->ns == ns_multiply;
    if (op->ns != ns_add && !(softmax && mul)) return nullptr;
    if ((weight && (weight->views || weight->var->shape.size() != 1)) ||
        (bias && (bias->views || bias->var->shape.size() != 1))) return nullptr;
    const int dt = nn_float_dtype_id(z->dtype());
    const int64_t width = z->shape[z->shape.size()-1];
    const int pack = dt ? 8 : 4;
    if ((weight && weight->var->shape[0] != width) || (bias && bias->var->shape[0] != width) ||
        dt < 0 || width < 64 || width % pack || width > (softmax ? 4096 : pack*1024))
        return nullptr;

    Var* x = op->input(0);
    Var* r = op->input(1);
    float scale = 1.f;
    int64_t pitch = width;
    auto row_mask = [&](Var* v) {
        if (v->shape != z->shape || v->storage_stride(v->shape.size()-1) != 1) return false;
        for (uint i = 0; i+1 < v->shape.size(); ++i)
            if (v->shape[i] > 1 && v->storage_stride(i)) return false;
        return true;
    };
    if (softmax && (!x->is_finished() || (!x->holder && x->share_next))) std::swap(x, r);
    if (softmax && r->input() && r->input()->is_op(op_ids::broadcast_to())) {
        auto* bc = static_cast<BroadcastToOp*>(r->input());
        if (bc->needs_shape_reinfer() || bc->rematerialization_owner ||
            bc->_inputs.size() != 1 || bc->_inputs.front().is_control() ||
            r->holder || r->grad_hook || r->capture_owners || r->_outputs.size() != 1 ||
            r->flag(VarFlags::_stop_fuse) || r->shape != z->shape) return nullptr;
        if (mul) {
            Var* scalar = bc->x;
            Op* src = scalar->input();
            if (!src || !src->is_op(op_ids::array()) || !src->_inputs.empty() ||
                scalar->num != 1 || scalar->dtype() != ns_float32 ||
                !scalar->flag(VarFlags::_is_scalar) || scalar->holder || scalar->grad_hook ||
                scalar->capture_owners || !static_cast<ArrayOp*>(src)->host_value_known())
                return nullptr;
            std::memcpy(&scale, static_cast<ArrayOp*>(src)->ptr<float>(), sizeof(scale));
            r = nullptr;
        } else {
            // Only a contiguous last-axis mask repeated over all outer axes.
            if (!bc->expand_is_view || bc->x->num != width || !row_mask(r)) return nullptr;
            r = bc->x;
            pitch = 0;
        }
    } else if (mul) {
        return nullptr;
    } else if (softmax && r->is_finished() && !r->holder && r->share_next) {
        // Eager broadcast views have already released the BroadcastToOp.
        // Require a unique dense base and prove the exact row addressing.
        Var* base = r->share_next;
        if (base->share_next != r || base->num != width || !r->same_backing_storage(base) ||
            r->mem_ptr != base->mem_ptr || r->dtype() != base->dtype() ||
            !row_mask(r) || r->flag(VarFlags::_kept) || r->flags.get(NodeFlags::_fetch) ||
            r->grad_hook || r->capture_owners || r->_outputs.size() != 1 ||
            r->has_dynamic_shape() || r->has_unresolved_storage_layout() ||
            r->flag(VarFlags::_stop_fuse)) return nullptr;
        r = base;
        pitch = 0;
    }
    if (x->shape != z->shape || (r && pitch && r->shape != z->shape)) return nullptr;

    // Reuse the direct path's device, stream, wrapper and capture checks on
    // every physical operand. A detached view cannot stand in for its base.
    VarHolder* holders[4];
    Var* inputs[4];
    size_t n = 0;
    for (Var* v : {x, r, weight ? weight->var : nullptr, bias ? bias->var : nullptr}) {
        if (!v) continue;
        if (!v->holder || v->holder->var != v || v->holder->view ||
            v->holder->var_holder_next != v->holder || v->dtype() != z->dtype() ||
            v->placement != z->placement || v->autograd_alias ||
            (reinterpret_cast<uintptr_t>(v->mem_ptr) & 15)) return nullptr;
        for (size_t k = 0; k < n; ++k)
            if (v == holders[k]->var || v->mem_ptr == holders[k]->var->mem_ptr ||
                v->same_backing_storage(holders[k]->var)) return nullptr;
        holders[n++] = v->holder;
    }
    DirectExecTarget tgt;
    if (!can_direct_exec_cuda_prepared(holders, n, inputs, tgt) ||
        !same_cuda_device(z, x)) return nullptr;
    const int64_t rows = z->num / width;
    const void* rp = r ? r->mem_ptr : nullptr;
    const void* wp = weight ? weight->var->mem_ptr : nullptr;
    const void* bp = bias ? bias->var->mem_ptr : nullptr;
    return run_direct_cuda_single(tgt, z->shape, z->dtype(),
        [&](Var* out, DirectExecCudaScope& sc) {
            if (reinterpret_cast<uintptr_t>(out->mem_ptr) & 15) return false;
            sc.arm_launch();
            if (softmax)
                cuda_fast_binary_softmax(x->mem_ptr, rp, pitch, scale, out->mem_ptr, rows, width, dt);
            else if (kind == RowOp::RmsNorm)
                cuda_fast_add_rms_norm(x->mem_ptr, rp, wp, out->mem_ptr, rows, width, eps, dt, round);
            else
                cuda_fast_add_layer_norm(x->mem_ptr, rp, wp, bp, out->mem_ptr, rows, width, eps, dt);
            return true;
        });
}
#endif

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

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        if (!is_log && d == ndim-1) {
            if (auto* y = try_binary_row(x, RowOp::Softmax)) return y;
        }
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int xndim = static_cast<int>(xv->shape.size());
            const int xd = dim < 0 ? dim + xndim : dim;
            const int dt = nn_float_dtype_id(xv->dtype());
            if (xd >= 0 && xd < xndim && xv->num > 0 && dt >= 0) {
                bool trailing_ones = true;
                for (int i = xd + 1; i < xndim; ++i) {
                    if (xv->shape[i] != 1) { trailing_ones = false; break; }
                }
                const int64_t width = xv->shape[xd];
                if (trailing_ones && width > 0) {
                    const int64_t rows = xv->num / width;
                    if (PyObject* res = run_direct_cuda_single(
                            tgt, xv->shape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                sc.arm_launch();
                                cuda_fast_softmax(
                                    xv->mem_ptr, out->mem_ptr, rows, width,
                                    is_log ? 1 : 0, dt);
                                return true;
                            })) {
                        return res;
                    }
                }
            }
        }
    }
#endif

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

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        Var* tv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], args[1], xv, tv, tgt, opts)
                && xv->dtype() == tv->dtype() && xv->shape == tv->shape
                && xv->num > 0 && loss_kind >= 0 && loss_kind <= 7
                && red_mode >= 0 && red_mode <= 3) {
            const int dt = nn_float_dtype_id(xv->dtype());
            if (dt >= 0) {
                const int64_t n = xv->num;
                const int64_t batch_div = (red_mode == 3 && xv->shape.size() > 0 && xv->shape[0] > 0)
                    ? xv->shape[0] : 1;
                const NanoVector oshape = (red_mode == 0) ? xv->shape : NanoVector();
                const bool is_scalar = (red_mode != 0);
                const float fparam = static_cast<float>(param);
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            if (red_mode == 0) {
                                sc.arm_launch();
                                cuda_fast_pointwise_loss(
                                    xv->mem_ptr, tv->mem_ptr, out->mem_ptr, nullptr,
                                    n, 0, loss_kind, fparam, 0, dt, batch_div);
                            } else {
                                int n_blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 256));
                                if (n_blocks < 1) n_blocks = 1;
                                VarPtr tmp = sc.alloc_var(NanoVector(n_blocks), ns_float32);
                                sc.arm_launch();
                                cuda_fast_pointwise_loss(
                                    xv->mem_ptr, tv->mem_ptr, out->mem_ptr,
                                    static_cast<float*>(tmp->mem_ptr),
                                    n, n_blocks, loss_kind, fparam, red_mode, dt, batch_div);
                            }
                            return true;
                        },
                        is_scalar)) {
                    return res;
                }
            }
        }
    }
#endif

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
    const bool has_w = (nargs >= 3 && PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type));
    VarHolder* w = nullptr;
    int64 ignore_idx = -100;
    int red_mode = 2;
    if (has_w) {
        w = check_cuda_vh(args[2], kDtypeFloat3);
        if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var))
            return nullptr;
        if (!runtime_flag_no_grad() && !w->var->is_stop_grad() && !w->var->flag(VarFlags::_requires_grad_disabled))
            return nullptr;
        if (nargs >= 4 && !parse_int64(args[3], ignore_idx)) return nullptr;
        if (nargs >= 5 && !parse_int(args[4], red_mode)) return nullptr;
    } else {
        if (nargs > 4) return nullptr;
        if (nargs >= 3 && !parse_int64(args[2], ignore_idx)) return nullptr;
        if (nargs >= 4 && !parse_int(args[3], red_mode)) return nullptr;
    }

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        Var* tv = nullptr;
        Var* wv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        bool ok = has_w
            ? can_direct_exec_cuda(args[0], args[1], args[2], xv, tv, wv, tgt, opts)
            : can_direct_exec_cuda(args[0], args[1], xv, tv, tgt, opts);
        if (ok && xv->shape.size() == 2 && tv->shape.size() == 1
                && xv->shape[0] == tv->shape[0] && xv->shape[0] > 0 && xv->shape[1] > 0
                && (!has_w || (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == xv->shape[1]))
                && red_mode >= 0 && red_mode <= 2) {
            const int dt = nn_float_dtype_id(xv->dtype());
            const int t_i64 = (tv->dtype() == ns_int64) ? 1 : (tv->dtype() == ns_int32 ? 0 : -1);
            if (dt >= 0 && t_i64 >= 0) {
                const int64_t N = xv->shape[0];
                const int64_t C = xv->shape[1];
                const NanoVector oshape = (red_mode == 0) ? NanoVector(N) : NanoVector();
                const bool is_scalar = (red_mode != 0);
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            IndexFault* fault = device_index_fault();
                            if (red_mode == 0 || N <= 1024) {
                                sc.arm_launch();
                                cuda_fast_nll_loss_t(
                                    xv->mem_ptr, tv->mem_ptr, t_i64,
                                    wv ? wv->mem_ptr : nullptr, out->mem_ptr,
                                    nullptr, nullptr, N, C, ignore_idx, red_mode, dt, fault);
                            } else {
                                if (static_cast<uint64_t>(N) > (std::numeric_limits<size_t>::max() / (2u * sizeof(float))))
                                    return false;
                                Allocator* cuda_alloc = get_allocator(Device{BackendId::Cuda, sc.device_id()}, false);
                                Allocation tmp(cuda_alloc, static_cast<size_t>(N) * 2u * sizeof(float));
                                float* tl = static_cast<float*>(tmp.ptr);
                                float* tw = tl + N;
                                sc.arm_launch();
                                cuda_fast_nll_loss_t(
                                    xv->mem_ptr, tv->mem_ptr, t_i64,
                                    wv ? wv->mem_ptr : nullptr, out->mem_ptr,
                                    tl, tw,
                                    N, C, ignore_idx, red_mode, dt, fault);
                            }
                            return true;
                        },
                        is_scalar)) {
                    return res;
                }
            }
        }
    }
#endif

    if (has_w) {
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int64, int>("fast_nll_loss");
        return wrap_one(ctor(x->grad_input(), t->grad_input(), w->grad_input(), ignore_idx, red_mode));
    }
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
    const bool has_w = (nargs >= 3 && PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type));
    VarHolder* w = nullptr;
    bool has_ignore = true;
    int64 ignore_idx = -100;
    int red_mode = 2;
    bool out_f32 = false;
    if (has_w) {
        w = check_cuda_vh(args[2], kDtypeFloat3);
        if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var))
            return nullptr;
        if (!runtime_flag_no_grad() && !w->var->is_stop_grad() && !w->var->flag(VarFlags::_requires_grad_disabled))
            return nullptr;
        if (nargs >= 4 && !parse_bool(args[3], has_ignore)) return nullptr;
        if (nargs >= 5 && !parse_int64(args[4], ignore_idx)) return nullptr;
        if (nargs >= 6 && !parse_int(args[5], red_mode)) return nullptr;
        if (nargs >= 7 && !parse_bool(args[6], out_f32)) return nullptr;
    } else {
        if (nargs > 6) return nullptr;
        if (nargs >= 3 && !parse_bool(args[2], has_ignore)) return nullptr;
        if (nargs >= 4 && !parse_int64(args[3], ignore_idx)) return nullptr;
        if (nargs >= 5 && !parse_int(args[4], red_mode)) return nullptr;
        if (nargs >= 6 && !parse_bool(args[5], out_f32)) return nullptr;
    }

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    // Preserve fused FastCrossEntropyOp graph node only for narrow-to-FP32 cast fusion (out_f32 && dt != 0).
    if (!out_f32 || x->var->dtype() == ns_float32) {
        Var* xv = nullptr;
        Var* tv = nullptr;
        Var* wv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        bool ok = has_w
            ? can_direct_exec_cuda(args[0], args[1], args[2], xv, tv, wv, tgt, opts)
            : can_direct_exec_cuda(args[0], args[1], xv, tv, tgt, opts);
        if (ok && xv->shape.size() == 2 && tv->shape.size() == 1
                && xv->shape[0] == tv->shape[0] && xv->shape[0] > 0 && xv->shape[1] > 0
                && (!has_w || (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == xv->shape[1]))
                && red_mode >= 0 && red_mode <= 2) {
            const int dt = nn_float_dtype_id(xv->dtype());
            const int t_i64 = (tv->dtype() == ns_int64) ? 1 : (tv->dtype() == ns_int32 ? 0 : -1);
            if (dt >= 0 && t_i64 >= 0 && (!out_f32 || dt == 0)) {
                const int64_t N = xv->shape[0];
                const int64_t C = xv->shape[1];
                const NanoVector oshape = (red_mode == 0) ? NanoVector(N) : NanoVector();
                const bool is_scalar = (red_mode != 0);
                const NanoString out_dt = out_f32 ? ns_float32 : xv->dtype();
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, out_dt,
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            IndexFault* fault = device_index_fault();
                            if (red_mode == 0) {
                                sc.arm_launch();
                                cuda_fast_cross_entropy_fused_fwd(
                                    xv->mem_ptr, tv->mem_ptr, t_i64,
                                    wv ? wv->mem_ptr : nullptr, out->mem_ptr,
                                    nullptr, nullptr, nullptr,
                                    N, C, has_ignore ? 1 : 0, ignore_idx, 0, dt,
                                    out_f32 ? 1 : 0, fault);
                            } else {
                                if (static_cast<uint64_t>(N) > (std::numeric_limits<size_t>::max() / (2u * sizeof(float))))
                                    return false;
                                Allocator* cuda_alloc = get_allocator(Device{BackendId::Cuda, sc.device_id()}, false);
                                Allocation tmp(cuda_alloc, static_cast<size_t>(N) * 2u * sizeof(float));
                                float* tl = static_cast<float*>(tmp.ptr);
                                float* tw = tl + N;
                                sc.arm_launch();
                                cuda_fast_cross_entropy_fused_fwd(
                                    xv->mem_ptr, tv->mem_ptr, t_i64,
                                    wv ? wv->mem_ptr : nullptr, out->mem_ptr,
                                    nullptr, tl, tw,
                                    N, C, has_ignore ? 1 : 0, ignore_idx, red_mode, dt,
                                    out_f32 ? 1 : 0, fault);
                            }
                            return true;
                        },
                        is_scalar)) {
                    return res;
                }
            }
        }
    }
#endif

    if (has_w) {
        static auto ctor = op_constructor<vector<VarPtr>, Var*, Var*, Var*, bool, int64, int, bool>("fast_cross_entropy");
        auto res = ctor(x->grad_input(), t->grad_input(), w->grad_input(), has_ignore, ignore_idx, red_mode, out_f32);
        return wrap_one(move(res[0]));
    }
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

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* v1 = nullptr;
        Var* v2 = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], args[1], v1, v2, tgt, opts)
                && v1->dtype() == v2->dtype() && v1->shape == v2->shape && v1->num > 0) {
            const int ndim = static_cast<int>(v1->shape.size());
            const int d = dim < 0 ? dim + ndim : dim;
            const int dt = nn_float_dtype_id(v1->dtype());
            if (d >= 0 && d < ndim && dt >= 0) {
                NanoVector oshape;
                for (int i = 0; i < ndim; ++i)
                    if (i != d) oshape.push_back(v1->shape[i]);
                const bool is_scalar = (oshape.size() == 0);
                int64_t outer = 1;
                for (int i = 0; i < d; ++i) outer *= v1->shape[i];
                const int64_t dim_sz = v1->shape[d];
                int64_t inner = 1;
                for (int i = d + 1; i < ndim; ++i) inner *= v1->shape[i];
                const float feps = static_cast<float>(eps);
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, v1->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            cuda_fast_cosine_similarity(
                                v1->mem_ptr, v2->mem_ptr, out->mem_ptr,
                                outer, dim_sz, inner, feps, dt);
                            return true;
                        },
                        is_scalar)) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, float64>("fast_cosine_sim");
    return wrap_one(ctor(x1->grad_input(), x2->grad_input(), dim, eps));
}

PyObject* cuda_dispatch_layer_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1) return nullptr;
    const int64_t x_hidden = x->var->shape[x->var->shape.size() - 1];
    if (x_hidden <= 0) return nullptr;
    if (!runtime_flag_no_grad() && x->get_requires_grad()) return nullptr;
    // Plain non-affine (x, eps): stay lazy so DiT/Flux modulated_layer_norm_cuda
    // fusion via `_jt_plain_ln` continues to fuse cleanly.
    if (nargs == 1 || (nargs == 2 && !PyObject_TypeCheck(args[1], &PyjtVarHolder.ht_type))) {
        double eps = 1e-5;
        if (nargs == 2 && !parse_double(args[1], eps)) return nullptr;
        if (!std::isfinite(eps) || eps < 0.0) return nullptr;
        static auto ctor = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
        return wrap_one(ctor(x->grad_input(), eps));
    }
    VarHolder* w = check_cuda_vh(args[1], kDtypeFloat3);
    if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var)
            || w->var->shape.size() != 1 || w->var->shape[0] != x_hidden)
        return nullptr;
    if (!runtime_flag_no_grad() && w->get_requires_grad()) return nullptr;
    const bool has_b = !(nargs == 2 || (nargs == 3 && !PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type)));
    VarHolder* b = nullptr;
    double eps = 1e-5;
    if (!has_b) {
        if (nargs == 3 && !parse_double(args[2], eps)) return nullptr;
    } else {
        b = check_cuda_vh(args[2], kDtypeFloat3);
        if (!b || b->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, b->var)
                || b->var->shape.size() != 1 || b->var->shape[0] != x_hidden)
            return nullptr;
        if (!runtime_flag_no_grad() && b->get_requires_grad()) return nullptr;
        if (nargs == 4 && !parse_double(args[3], eps)) return nullptr;
    }
    if (!std::isfinite(eps) || eps < 0.0) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        if (auto* y = try_binary_row(x, RowOp::LayerNorm, w, b, eps)) return y;
        Var* xv = nullptr;
        Var* wv = nullptr;
        Var* bv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        bool ok = has_b
            ? can_direct_exec_cuda(args[0], args[1], args[2], xv, wv, bv, tgt, opts)
            : can_direct_exec_cuda(args[0], args[1], xv, wv, tgt, opts);
        if (ok && xv->shape.size() >= 1 && xv->num > 0) {
            const int64_t hidden = xv->shape[xv->shape.size() - 1];
            const int dt = nn_float_dtype_id(xv->dtype());
            const bool shape_ok = hidden > 0
                && wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == hidden
                && (!has_b || (bv->dtype() == xv->dtype() && bv->shape.size() == 1 && bv->shape[0] == hidden));
            if (dt >= 0 && shape_ok) {
                const int64_t rows = xv->num / hidden;
                const float feps = static_cast<float>(eps);
                tgt.stop_grad_output = true;
                if (PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            cuda_fast_layer_norm(
                                xv->mem_ptr, wv->mem_ptr,
                                bv ? bv->mem_ptr : nullptr, out->mem_ptr,
                                rows, hidden, feps, dt);
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    if (!has_b) {
        static auto ctor = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
        return wrap_one(ctor(x->grad_input(), w->grad_input(), eps));
    }
    static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
    return wrap_one(ctor(x->grad_input(), w->grad_input(), b->grad_input(), eps));
}

PyObject* cuda_dispatch_rms_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1) return nullptr;
    const int64_t x_hidden = x->var->shape[x->var->shape.size() - 1];
    if (x_hidden <= 0) return nullptr;
    if (!runtime_flag_no_grad() && x->get_requires_grad()) return nullptr;
    const bool has_w = (args[1] != Py_None);
    VarHolder* w = nullptr;
    if (has_w) {
        w = check_cuda_vh(args[1], kDtypeFloat3);
        if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var)
                || w->var->shape.size() != 1 || w->var->shape[0] != x_hidden)
            return nullptr;
        if (!runtime_flag_no_grad() && w->get_requires_grad()) return nullptr;
    }
    double eps = 1e-6;
    bool round_before_weight = true;
    if (nargs >= 3 && !parse_double(args[2], eps)) return nullptr;
    if (nargs == 4 && !parse_bool(args[3], round_before_weight)) return nullptr;
    if (!std::isfinite(eps) || eps < 0.0) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        if (auto* y = try_binary_row(x, RowOp::RmsNorm, w, nullptr, eps, round_before_weight)) return y;
        Var* xv = nullptr;
        Var* wv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        bool ok = has_w
            ? can_direct_exec_cuda(args[0], args[1], xv, wv, tgt, opts)
            : can_direct_exec_cuda(args[0], xv, tgt, opts);
        if (ok && xv->shape.size() >= 1 && xv->num > 0) {
            const int64_t hidden = xv->shape[xv->shape.size() - 1];
            const int dt = nn_float_dtype_id(xv->dtype());
            const bool shape_ok = hidden > 0
                && (!has_w || (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == hidden));
            if (dt >= 0 && shape_ok) {
                const int64_t rows = xv->num / hidden;
                const float feps = static_cast<float>(eps);
                tgt.stop_grad_output = true;
                if (PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            cuda_fast_rms_norm(
                                xv->mem_ptr, wv ? wv->mem_ptr : nullptr, out->mem_ptr,
                                rows, hidden, feps, dt, round_before_weight ? 1 : 0);
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    if (!has_w) return nullptr;
    if (round_before_weight) {
        static auto ctor = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
        return wrap_one(ctor(x->grad_input(), w->grad_input(), eps));
    }
    static auto ctor = op_constructor<VarPtr, Var*, Var*, float64, bool>("fast_rms_norm");
    return wrap_one(ctor(x->grad_input(), w->grad_input(), eps, false));
}

PyObject* cuda_dispatch_group_norm(PyObject* const* args, Py_ssize_t nargs) {
    // Signature: (x, num_groups, weight=None/scalar/Var, bias=None/scalar/Var, eps=1e-5, act_kind=0)
    if (nargs < 2 || nargs > 6) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 2) return nullptr;
    int64 num_groups = 0;
    if (!parse_int64(args[1], num_groups) || num_groups <= 0) return nullptr;
    const int64 C = x->var->shape[1];
    if (C <= 0 || (C % num_groups) != 0) return nullptr;

    VarHolder* w = nullptr;
    double w_scalar = 1.0;
    if (nargs >= 3 && args[2] != Py_None) {
        if (PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type)) {
            w = check_cuda_vh(args[2], kDtypeFloat3);
            if (!w || w->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, w->var)
                    || w->var->shape.size() != 1 || w->var->shape[0] != C)
                return nullptr;
        } else if (!parse_double(args[2], w_scalar)) {
            return nullptr;
        }
    }

    VarHolder* b = nullptr;
    double b_scalar = 0.0;
    if (nargs >= 4 && args[3] != Py_None) {
        if (PyObject_TypeCheck(args[3], &PyjtVarHolder.ht_type)) {
            b = check_cuda_vh(args[3], kDtypeFloat3);
            if (!b || b->var->dtype() != x->var->dtype() || !same_cuda_device(x->var, b->var)
                    || b->var->shape.size() != 1 || b->var->shape[0] != C)
                return nullptr;
        } else if (!parse_double(args[3], b_scalar)) {
            return nullptr;
        }
    }

    double eps = 1e-5;
    int act_kind = 0;
    if (nargs >= 5 && !parse_double(args[4], eps)) return nullptr;
    if (nargs >= 6 && !parse_int(args[5], act_kind)) return nullptr;
    if (!std::isfinite(eps) || eps < 0.0 || act_kind < 0 || act_kind > 3) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        Var* wv = nullptr;
        Var* bv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        bool ok = false;
        if (w && b) {
            ok = can_direct_exec_cuda(args[0], args[2], args[3], xv, wv, bv, tgt, opts);
        } else if (w) {
            ok = can_direct_exec_cuda(args[0], args[2], xv, wv, tgt, opts);
        } else if (b) {
            ok = can_direct_exec_cuda(args[0], args[3], xv, bv, tgt, opts);
        } else {
            ok = can_direct_exec_cuda(args[0], xv, tgt, opts);
        }
        if (ok && xv->shape.size() >= 2 && xv->num > 0) {
            const int64_t N = xv->shape[0];
            const int64_t xC = xv->shape[1];
            const int dt = nn_float_dtype_id(xv->dtype());
            const bool shape_ok = xC > 0 && (xC % num_groups) == 0
                && (!wv || (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == xC))
                && (!bv || (bv->dtype() == xv->dtype() && bv->shape.size() == 1 && bv->shape[0] == xC));
            if (dt >= 0 && shape_ok) {
                int64_t spatial = 1;
                for (size_t i = 2; i < xv->shape.size(); ++i) spatial *= xv->shape[i];
                if (N > 0 && spatial > 0) {
                    const float feps = static_cast<float>(eps);
                    const float fw = static_cast<float>(w_scalar);
                    const float fb = static_cast<float>(b_scalar);
                    tgt.stop_grad_output = true;
                    if (PyObject* res = run_direct_cuda_single(
                            tgt, xv->shape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                sc.arm_launch();
                                cuda_fast_group_norm_fwd(
                                    xv->mem_ptr,
                                    wv ? wv->mem_ptr : nullptr,
                                    bv ? bv->mem_ptr : nullptr,
                                    out->mem_ptr, nullptr, nullptr,
                                    N, xC, spatial, num_groups,
                                    feps, fw, fb, act_kind, dt);
                                return true;
                            })) {
                        return res;
                    }
                }
            }
        }
    }
#endif

    vector<Var*> in_vars;
    in_vars.reserve(1u + (w ? 1u : 0u) + (b ? 1u : 0u));
    in_vars.push_back(x->grad_input());
    if (w) in_vars.push_back(w->grad_input());
    if (b) in_vars.push_back(b->grad_input());
    static auto ctor = op_constructor<
        vector<VarPtr>, vector<Var*>&&, int64, float64,
        bool, bool, float64, float64, int>("fast_group_norm");
    auto res = ctor(std::move(in_vars), num_groups, eps, w != nullptr, b != nullptr, w_scalar, b_scalar, act_kind);
    return wrap_one(move(res[0]));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_softmax      (BackendId::Cuda, BackendOpSlot::Softmax,      cuda_dispatch_softmax,       "fast_softmax",       kDtypeFloat3);
RegisterBackendOp reg_cuda_loss         (BackendId::Cuda, BackendOpSlot::Loss,         cuda_dispatch_loss,          "fast_loss",          kDtypeFloat3);
RegisterBackendOp reg_cuda_nll_loss     (BackendId::Cuda, BackendOpSlot::NllLoss,      cuda_dispatch_nll_loss,      "fast_nll_loss",      kDtypeFloat3);
RegisterBackendOp reg_cuda_cross_entropy(BackendId::Cuda, BackendOpSlot::CrossEntropy, cuda_dispatch_cross_entropy, "fast_cross_entropy", kDtypeFloat3);
RegisterBackendOp reg_cuda_cosine_sim   (BackendId::Cuda, BackendOpSlot::CosineSim,    cuda_dispatch_cosine_sim,    "fast_cosine_sim",    kDtypeFloat3);
RegisterBackendOp reg_cuda_layer_norm   (BackendId::Cuda, BackendOpSlot::LayerNorm,    cuda_dispatch_layer_norm,    "fast_layer_norm",    kDtypeFloat3);
RegisterBackendOp reg_cuda_rms_norm     (BackendId::Cuda, BackendOpSlot::RmsNorm,      cuda_dispatch_rms_norm,      "fast_rms_norm",      kDtypeFloat3);
RegisterBackendOp reg_cuda_group_norm   (BackendId::Cuda, BackendOpSlot::GroupNorm,    cuda_dispatch_group_norm,    "fast_group_norm",    kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_nn_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
