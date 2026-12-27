// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the indexing domain.

#include <cmath>
#include <limits>
#include "ops/composite/index_bounds.h"
#include "ops/dispatch_common.h"
#include "ops/indexing/fast_gather_op.h"
#include "ops/indexing/fast_scatter_op.h"
#include "runtime/async_exec.h"
#include "runtime/graph_capture.h"
#include "ops/fast_direct_exec.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {

// Keep holder and capture checks at the frontend boundary. The op also
// calls this for direct construction, where dispatch may have been bypassed.
bool FastScatterOp::standalone_target(Var* x) {
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) return false;
    auto* holder = x->holder;
    return (!holder || (!holder->view && !holder->views && holder->var_holder_next == holder))
        && !x->share_next && !x->share_src && !x->flag(VarFlags::_kept)
        && !x->capture_owners && !graph_capture_active() && !state_capture_active();
}

namespace {

using namespace cuda_dispatch;

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline int direct_emb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}
#endif

PyObject* cuda_dispatch_embedding(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 6) return nullptr;
    VarHolder* w = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* idx = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!w || !idx || !same_cuda_device(w->var, idx->var)) return nullptr;
    if (w->var->shape.size() != 2) return nullptr;
    int64 padding_idx = -1;
    bool has_max_norm = false;
    double max_norm = 0.0, norm_type = 2.0;
    if (nargs >= 3 && !parse_int64(args[2], padding_idx)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], has_max_norm)) return nullptr;
    if (nargs >= 5 && !parse_double(args[4], max_norm)) return nullptr;
    if (nargs >= 6 && !parse_double(args[5], norm_type)) return nullptr;

    static auto ctor = op_constructor<VarPtr, Var*, Var*, int64, bool, float, float>("fast_embedding");

#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!has_max_norm) {
        Var* wv = nullptr;
        Var* iv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], args[1], wv, iv, tgt, opts)) {
            const int dt = direct_emb_dtype_id(wv->dtype());
            if (dt >= 0 && wv->shape.size() == 2
                    && (iv->dtype() == ns_int32 || iv->dtype() == ns_int64)
                    && (iv->num == 0 || wv->shape[0] > 0)) {
                NanoVector oshape = iv->shape;
                oshape.push_back(wv->shape[1]);
                const int idx_is_i64 = (iv->dtype() == ns_int64) ? 1 : 0;
                PyObject* res = run_direct_cuda_single(
                        tgt, oshape, wv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            if (iv->num > 0) {
                                IndexFault* fault = device_index_fault();
                                sc.arm_launch();
                                cuda_fast_embedding(
                                    wv->mem_ptr, iv->mem_ptr, out->mem_ptr, nullptr,
                                    wv->shape[0], wv->shape[1], iv->num, idx_is_i64,
                                    0, 0.0f, static_cast<float>(norm_type), dt, fault);
                            }
                            return true;
                        });
                    if (res || PyErr_Occurred()) return res;
            }
        }
        return wrap_one(ctor(w->grad_input(), idx->grad_input(), padding_idx,
                             false, 0.0f, static_cast<float>(norm_type)));
    }

    // Tracked single-path in-place max_norm renorm + lookup:
    // Only mutate `w` directly when `w` is an already-materialized contiguous
    // leaf with zero pending graph consumers and zero view/alias sharing.
    if (!std::isfinite(max_norm) || max_norm < 0.0 || std::isnan(norm_type))
        return nullptr;
    auto weight_inplace_safe = [](VarHolder* wh, Var* wv) -> bool {
        if (!wh || !wv || wh->var != wv) return false;
        if (wh->view || wh->views || wv->is_sharing()
                || atomic_load_acquire_ptr(&wv->share_next) != nullptr
                || !wv->_outputs.empty())
            return false;
        if (wv->autograd_alias) {
            const auto& alias = wv->autograd_alias;
            if (alias->source || alias->custom_backward_view || alias->stale_unrecorded_view())
                return false;
        }
        return true;
    };

    // Case 1: no_grad / non-trainable weight -> ONE fused direct-exec scope
    // (validate + O(V/32 + n_idx + n_unique * D) renorm + gather), then record_inplace_write().
    {
        Var* wv = nullptr;
        Var* iv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], args[1], wv, iv, tgt, opts)
                && weight_inplace_safe(w, wv)) {
            const int dt = direct_emb_dtype_id(wv->dtype());
            EmbeddingRenormLayout layout{};
            const bool need_renorm = (iv->num > 0 && wv->shape[1] > 0);
            if (dt >= 0 && wv->shape.size() == 2
                    && (iv->dtype() == ns_int32 || iv->dtype() == ns_int64)
                    && (iv->num == 0 || wv->shape[0] > 0)
                    && (!need_renorm || cuda_fast_embedding_renorm_layout(wv->shape[0], iv->num, layout))) {
                const size_t tmp_bytes = need_renorm ? layout.total_bytes : 0u;
                NanoVector oshape = iv->shape;
                oshape.push_back(wv->shape[1]);
                const int idx_is_i64 = (iv->dtype() == ns_int64) ? 1 : 0;
                VarPtr out;
                bool ok = false;
                {
                    DirectExecCudaScope sc(tgt);
                    if (sc.ready()) {
                        VarPtr tmp_out = sc.alloc_var(oshape, wv->dtype(), false);
                        if (need_renorm) {
                            Allocator* alloc = get_allocator(Device{BackendId::Cuda, sc.device_id()}, false);
                            Allocation scratch(alloc, tmp_bytes);
                            IndexFault* fault = device_index_fault();
                            sc.arm_launch();
                            cuda_fast_embedding(
                                wv->mem_ptr, iv->mem_ptr, tmp_out->mem_ptr,
                                static_cast<uint8_t*>(scratch.ptr),
                                wv->shape[0], wv->shape[1], iv->num, idx_is_i64,
                                1, static_cast<float>(max_norm), static_cast<float>(norm_type),
                                dt, fault);
                        } else if (iv->num > 0) {
                            IndexFault* fault = device_index_fault();
                            sc.arm_launch();
                            cuda_fast_embedding(
                                wv->mem_ptr, iv->mem_ptr, tmp_out->mem_ptr, nullptr,
                                wv->shape[0], 0, iv->num, idx_is_i64,
                                0, 0.0f, static_cast<float>(norm_type), dt, fault);
                        }
                        sc.complete();
                        out = move(tmp_out);
                        ok = true;
                    }
                }
                if (ok) {
                    w->record_inplace_write();
                    return wrap_direct_cuda_var(move(out));
                }
            }
        }
    }

    // Case 2: trainable leaf weight in grad mode -> eager tracked
    // O(V/32 + n_idx + n_unique * D) renorm in-place, record_inplace_write()
    // to bump _version, then differentiable FastEmbeddingOp lookup (has_max_norm=false).
    {
        Var* wv = nullptr;
        Var* iv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        opts.check_autograd = false;
        if (can_direct_exec_cuda(args[0], args[1], wv, iv, tgt, opts)
                && weight_inplace_safe(w, wv)) {
            const int dt = direct_emb_dtype_id(wv->dtype());
            EmbeddingRenormLayout layout{};
            const bool need_renorm = (iv->num > 0 && wv->shape[1] > 0);
            if (dt >= 0 && wv->shape.size() == 2
                    && (iv->dtype() == ns_int32 || iv->dtype() == ns_int64)
                    && (iv->num == 0 || wv->shape[0] > 0)
                    && (!need_renorm || cuda_fast_embedding_renorm_layout(wv->shape[0], iv->num, layout))) {
                const size_t tmp_bytes = need_renorm ? layout.total_bytes : 0u;
                const int idx_is_i64 = (iv->dtype() == ns_int64) ? 1 : 0;
                bool ok = false;
                {
                    DirectExecCudaScope sc(tgt);
                    if (sc.ready()) {
                        if (need_renorm) {
                            Allocator* alloc = get_allocator(Device{BackendId::Cuda, sc.device_id()}, false);
                            Allocation scratch(alloc, tmp_bytes);
                            IndexFault* fault = device_index_fault();
                            sc.arm_launch();
                            cuda_fast_embedding(
                                wv->mem_ptr, iv->mem_ptr, nullptr,
                                static_cast<uint8_t*>(scratch.ptr),
                                wv->shape[0], wv->shape[1], iv->num, idx_is_i64,
                                1, static_cast<float>(max_norm), static_cast<float>(norm_type),
                                dt, fault);
                        } else if (iv->num > 0) {
                            IndexFault* fault = device_index_fault();
                            sc.arm_launch();
                            cuda_fast_embedding(
                                wv->mem_ptr, iv->mem_ptr, nullptr, nullptr,
                                wv->shape[0], 0, iv->num, idx_is_i64,
                                0, 0.0f, static_cast<float>(norm_type), dt, fault);
                        }
                        sc.complete();
                        ok = true;
                    }
                }
                if (ok) {
                    w->record_inplace_write();
                    return wrap_one(ctor(w->grad_input(), idx->grad_input(), padding_idx,
                                         false, 0.0f, static_cast<float>(norm_type)));
                }
            }
        }
    }
    return nullptr;
#else
    if (has_max_norm) return nullptr;
    return wrap_one(ctor(w->grad_input(), idx->grad_input(), padding_idx,
                         false, 0.0f, static_cast<float>(norm_type)));
#endif
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline int direct_basic6_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline bool gather_direct_globals_ready() {
    return can_direct_exec_cuda_global();
}

static inline bool gather_op_has_control_deps(Op* op) {
    if (!op) return false;
    for (auto& e : op->_inputs) {
        if (e.reverse().index < 0) return true;
    }
    return false;
}

static inline bool var_flags_clean_for_direct(const Var* v) {
    if (PREDICT_BRANCH_NOT_TAKEN(!v || v->is_meta || v->borrowed_storage)) return false;
    if (PREDICT_BRANCH_NOT_TAKEN(
            v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_is_swapped)
            || v->flag(VarFlags::_kept)
            || v->flag(VarFlags::_host_resident)
            || v->flag(VarFlags::_graph_freed)
            || v->flag(VarFlags::_capture_dynamic_input)
            || v->flag(VarFlags::_first_order_only)
            || v->capture_owners != 0
            || v->flags.get(NodeFlags::_fetch)
            || v->grad_hook != nullptr
            || v->has_dynamic_shape()
            || v->has_unresolved_storage_layout()
            || v->num < 0
            || (v->size == 0) != (v->num == 0))) {
        return false;
    }
    return true;
}

// Safely resolve an input VarHolder for direct gather execution, allowing
// finished contiguous CUDA views (including nonzero storage_offset_bytes) and
// short (<= 4 hop) contiguous single-input reshape/clone chains over a
// finished contiguous CUDA base. Wrapper inspection is strictly callback-free.
static inline bool resolve_direct_gather_input(
    PyObject* obj, Var*& logical_v, Var*& storage_v, int& out_dev, bool& out_explicit
) {
    VarHolder* vh = nullptr;
    if (!cuda_direct_detail::py_var_holder_precheck(obj, vh)) return false;
    Var* v = vh->var;
    if (!var_flags_clean_for_direct(v) || !cuda_direct_detail::var_targets_cuda_direct(v))
        return false;
    if (!runtime_flag_no_grad()) {
        if (PREDICT_BRANCH_NOT_TAKEN(v->autograd_alias != nullptr)) {
            v->refresh_alias_requires_grad();
            const auto& alias = v->autograd_alias;
            if (alias->stale_unrecorded_view()
                    || alias->custom_backward_view
                    || alias->requires_grad()) {
                return false;
            }
            if (!alias->created_without_grad
                    && alias->source
                    && alias->creation_version != alias->load_version()) {
                return false;
            }
        }
        if (PREDICT_BRANCH_NOT_TAKEN(vh->get_requires_grad())) return false;
        if ((get_autograd_policy() & 1) == 0) {
            if (PREDICT_BRANCH_NOT_TAKEN(
                    v->flag(VarFlags::_requires_grad_disabled) || !v->is_stop_grad())) {
                return false;
            }
        }
    }
    static const auto clone_id = get_op_id("clone");
    static const auto reshape_id = get_op_id("reshape");
    Var* cur = v;
    for (int hop = 0; hop < 4; ++hop) {
        if (cur->is_finished()) break;
        if (!cur->is_contiguous()) return false;
        Op* op = cur->input();
        if (!op || op->_inputs.size() != 1 || gather_op_has_control_deps(op)) return false;
        if (!op->is_op(reshape_id) && !op->is_op(clone_id)) return false;
        Var* src = op->input(0);
        if (!var_flags_clean_for_direct(src)
                || !src->is_contiguous()
                || src->dtype() != cur->dtype()
                || src->num != cur->num
                || src->placement != cur->placement) {
            return false;
        }
        cur = src;
    }
    if (!cur->is_finished() || cur->input() != nullptr || cur->is_sharing()
            || !cur->is_contiguous() || !cuda_direct_detail::var_targets_cuda_direct(cur)) {
        return false;
    }
    const int dev = cur->device_id;
    if (dev < 0 || dev >= 64 || dev >= get_device_count()) return false;
    if (cur->placement.explicit_backend && cur->placement.device.index != dev) return false;
    if (v->placement.explicit_backend && v->placement.device.index != dev) return false;
    if (cur->size > 0) {
        if (!cur->mem_ptr || !cur->allocator || !cur->allocator->is_cuda()
                || cur->allocator->device() != dev) {
            return false;
        }
    } else if (cur->allocator) {
        if (!cur->allocator->is_cuda() || cur->allocator->device() != dev) return false;
    }
    logical_v = v;
    storage_v = cur;
    out_dev = dev;
    out_explicit = v->placement.explicit_backend || cur->placement.explicit_backend;
    return true;
}

static inline bool can_direct_exec_gather_2(
    PyObject* a, PyObject* b,
    Var*& av_log, Var*& av_mem, Var*& bv_log, Var*& bv_mem,
    DirectExecTarget& out_target
) {
    if (!gather_direct_globals_ready()) return false;
    if (!prepare_direct_exec_cuda()) return false;
    int da = -1, db = -1;
    bool ea = false, eb = false;
    if (!resolve_direct_gather_input(a, av_log, av_mem, da, ea)) return false;
    if (!resolve_direct_gather_input(b, bv_log, bv_mem, db, eb)) return false;
    if (da != db) return false;
    return cuda_direct_detail::finalize_direct_target(da, ea || eb, out_target);
}

static inline bool can_direct_exec_gather_3(
    PyObject* a, PyObject* b, PyObject* c,
    Var*& av_log, Var*& av_mem, Var*& bv_log, Var*& bv_mem, Var*& cv_log, Var*& cv_mem,
    DirectExecTarget& out_target
) {
    if (!gather_direct_globals_ready()) return false;
    if (!prepare_direct_exec_cuda()) return false;
    int da = -1, db = -1, dc = -1;
    bool ea = false, eb = false, ec = false;
    if (!resolve_direct_gather_input(a, av_log, av_mem, da, ea)) return false;
    if (!resolve_direct_gather_input(b, bv_log, bv_mem, db, eb)) return false;
    if (!resolve_direct_gather_input(c, cv_log, cv_mem, dc, ec)) return false;
    if (da != db || da != dc) return false;
    return cuda_direct_detail::finalize_direct_target(da, ea || eb || ec, out_target);
}
#endif

PyObject* cuda_dispatch_gather(PyObject* const* args, Py_ssize_t nargs) {
    const bool is_fancy2d = (nargs == 5 || nargs == 6)
        && PyObject_TypeCheck(args[2], &PyjtVarHolder.ht_type);
    if (is_fancy2d) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
        VarHolder* idx0 = check_cuda_vh(args[1], kDtypeInt32_64);
        VarHolder* idx1 = check_cuda_vh(args[2], kDtypeInt32_64);
        if (!x || !idx0 || !idx1 || !dsize_1_2_4_8(x->var)
                || !same_cuda_device(x->var, idx0->var)
                || !same_cuda_device(x->var, idx1->var))
            return nullptr;
        int dim = 0, mode = 0, shape_mode = 0;
        if (!parse_int(args[3], dim) || !parse_int(args[4], mode) || mode != 3)
            return nullptr;
        if (nargs == 6 && (!parse_int(args[5], shape_mode) || (shape_mode != 0 && shape_mode != 2)))
            return nullptr;
        (void)dim;
        const bool need_grad = !runtime_flag_no_grad()
            && !x->var->is_stop_grad()
            && !x->var->flag(VarFlags::_requires_grad_disabled);
        if (need_grad && (backend_dtype_bit(x->var->dtype()) & (kDtypeFloat4 | kDtypeInt32)) == 0)
            return nullptr;
        if (x->var->shape.size() < 2
                || idx0->var->shape.size() != 1
                || idx1->var->shape.size() != 1
                || idx0->var->shape[0] != idx1->var->shape[0])
            return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
        {
            Var *xv = nullptr, *xm = nullptr;
            Var *i0v = nullptr, *i0m = nullptr;
            Var *i1v = nullptr, *i1m = nullptr;
            DirectExecTarget tgt;
            if (can_direct_exec_gather_3(args[0], args[1], args[2], xv, xm, i0v, i0m, i1v, i1m, tgt)) {
                if (dsize_1_2_4_8(xv)
                        && xv->shape.size() >= 2
                        && i0v->shape.size() == 1 && i1v->shape.size() == 1
                        && i0v->shape[0] == i1v->shape[0]
                        && (i0v->dtype() == ns_int32 || i0v->dtype() == ns_int64)
                        && (i1v->dtype() == ns_int32 || i1v->dtype() == ns_int64)
                        && (i0v->num == 0 || (xv->shape[0] > 0 && xv->shape[1] > 0))) {
                    NanoVector oshape;
                    oshape.push_back(i0v->shape[0]);
                    if (shape_mode == 2) oshape.push_back(1);
                    for (size_t i = 2; i < xv->shape.size(); ++i)
                        oshape.push_back(xv->shape[i]);
                    const int i0_i64 = (i0v->dtype() == ns_int64) ? 1 : 0;
                    const int i1_i64 = (i1v->dtype() == ns_int64) ? 1 : 0;
                    const int eb = static_cast<int>(xv->dsize());
                    PyObject* res = run_direct_cuda_single(
                            tgt, oshape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                if (out->num > 0) {
                                    const int64_t d0 = xv->shape[0];
                                    const int64_t d1 = xv->shape[1];
                                    int64_t inner = 1;
                                    for (size_t i = 2; i < xv->shape.size(); ++i) inner *= xv->shape[i];
                                    IndexFault* fault = device_index_fault();
                                    sc.arm_launch();
                                    cuda_fast_gather_fancy2d(
                                        xm->mem_ptr, i0m->mem_ptr, i1m->mem_ptr, out->mem_ptr,
                                        d0, d1, i0v->shape[0], inner,
                                        i0_i64, i1_i64, eb, fault);
                                } else if (i0v->num > 0) {
                                    IndexFault* fault = device_index_fault();
                                    sc.arm_launch();
                                    cuda_fast_flatten_fancy2d_idx(
                                        i0m->mem_ptr, i1m->mem_ptr, nullptr,
                                        xv->shape[0], xv->shape[1], i0v->shape[0],
                                        i0_i64, i1_i64, fault);
                                }
                                return true;
                            });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
#endif
        static auto ctor2d = op_constructor<VarPtr, Var*, Var*, Var*>("fast_gather");
        VarPtr out = ctor2d(x->grad_input(), idx0->grad_input(), idx1->grad_input());
        if (shape_mode == 2) {
            static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
            NanoVector oshape;
            oshape.push_back(idx0->var->shape[0]);
            oshape.push_back(1);
            for (size_t i = 2; i < x->var->shape.size(); ++i)
                oshape.push_back(x->var->shape[i]);
            out = make_reshape(out.ptr, oshape);
        }
        return wrap_one(move(out));
    }
    if (nargs != 4 && nargs != 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    VarHolder* idx = check_cuda_vh(args[1], kDtypeInt32_64);
    if (!x || !idx || !dsize_1_2_4_8(x->var) || !same_cuda_device(x->var, idx->var))
        return nullptr;
    int dim = 0, mode = 0, shape_mode = 0;
    if (!parse_int(args[2], dim) || !parse_int(args[3], mode)) return nullptr;
    const bool strict = mode == FastGatherOp::strict_bounds;
    if (strict) mode = 0;
    if (mode < 0 || mode > 2) return nullptr;
    if (nargs == 5 && (!parse_int(args[4], shape_mode)
                       || (shape_mode != 0 && shape_mode != 1 && shape_mode != 3)))
        return nullptr;
    if (shape_mode == 1 && mode != 1) return nullptr;
    if (shape_mode == 3) {
        if (mode != 0) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
        VarHolder* px = nullptr;
        VarHolder* pi = nullptr;
        if (!cuda_direct_detail::py_var_holder_precheck(args[0], px)
                || !cuda_direct_detail::py_var_holder_precheck(args[1], pi))
            return nullptr;
        if (idx->var->num <= 0) return nullptr;
#else
        return nullptr;
#endif
    }
    const bool need_grad = !runtime_flag_no_grad()
        && !x->var->is_stop_grad()
        && !x->var->flag(VarFlags::_requires_grad_disabled);
    if (need_grad && (backend_dtype_bit(x->var->dtype()) & (kDtypeFloat3 | kDtypeInt32)) == 0)
        return nullptr;
    if (mode != 2) {
        int ndim = static_cast<int>(x->var->shape.size());
        if (ndim < 1) return nullptr;
        int d = dim < 0 ? dim + ndim : dim;
        if (d < 0 || d >= ndim) return nullptr;
        if (shape_mode == 1 && d != 0) return nullptr;
        if (mode == 0) {
            if (static_cast<int>(idx->var->shape.size()) != ndim) return nullptr;
            for (int i = 0; i < ndim; ++i)
                if (i != d && idx->var->shape[i] != x->var->shape[i]) return nullptr;
            if (shape_mode == 3 && d == ndim - 1
                    && (!idx->var->is_contiguous()
                        || (ndim == 3 && x->var->dtype() == ns_float32)))
                return nullptr;
        } else {
            if (idx->var->shape.size() != 1) return nullptr;
        }
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var *xv = nullptr, *xm = nullptr;
        Var *iv = nullptr, *im = nullptr;
        DirectExecTarget tgt;
        if (can_direct_exec_gather_2(args[0], args[1], xv, xm, iv, im, tgt)) {
            if (dsize_1_2_4_8(xv) && (iv->dtype() == ns_int32 || iv->dtype() == ns_int64)) {
                const int idx_is_i64 = (iv->dtype() == ns_int64) ? 1 : 0;
                const int eb = static_cast<int>(xv->dsize());
                if (mode == 2) {
                    if (iv->num == 0 || xv->num > 0) {
                        PyObject* res = run_direct_cuda_single(
                                tgt, iv->shape, xv->dtype(),
                                [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                    if (out->num > 0) {
                                        IndexFault* fault = device_index_fault();
                                        sc.arm_launch();
                                        cuda_fast_take(
                                            xm->mem_ptr, im->mem_ptr, out->mem_ptr,
                                            xv->num, iv->num, idx_is_i64, eb, fault);
                                    }
                                    return true;
                                });
                        if (res || PyErr_Occurred()) return res;
                    }
                } else {
                    const int ndim = static_cast<int>(xv->shape.size());
                    const int d = dim < 0 ? dim + ndim : dim;
                    bool shape_ok = (ndim >= 1 && d >= 0 && d < ndim);
                    if (shape_ok) {
                        if (mode == 0) {
                            shape_ok = (static_cast<int>(iv->shape.size()) == ndim);
                            for (int i = 0; shape_ok && i < ndim; ++i)
                                if (i != d && iv->shape[i] != xv->shape[i]) shape_ok = false;
                        } else {
                            shape_ok = (iv->shape.size() == 1);
                        }
                    }
                    if (shape_ok && (iv->num == 0 || xv->shape[d] > 0)) {
                        NanoVector oshape;
                        if (mode == 0) {
                            oshape = iv->shape;
                        } else {
                            if (shape_mode == 1) oshape.push_back(1);
                            for (int i = 0; i < ndim; ++i)
                                oshape.push_back(i == d ? iv->shape[0] : xv->shape[i]);
                        }
                        PyObject* res = run_direct_cuda_single(
                                tgt, oshape, xv->dtype(),
                                [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                    if (out->num > 0) {
                                        int64_t outer = 1, inner = 1;
                                        for (int i = 0; i < d; ++i) outer *= xv->shape[i];
                                        for (int i = d + 1; i < ndim; ++i) inner *= xv->shape[i];
                                        IndexFault* fault = device_index_fault();
                                        sc.arm_launch();
                                        if (mode == 0) {
                                            cuda_fast_gather(
                                                xm->mem_ptr, im->mem_ptr, out->mem_ptr,
                                                outer, xv->shape[d], iv->shape[d], inner,
                                                idx_is_i64, eb, strict ? ~d : d, fault);
                                        } else {
                                            cuda_fast_index_select(
                                                xm->mem_ptr, im->mem_ptr, out->mem_ptr,
                                                outer, xv->shape[d], iv->shape[0], inner,
                                                idx_is_i64, eb, d, fault);
                                        }
                                    }
                                    return true;
                                });
                        if (res || PyErr_Occurred()) return res;
                    }
                }
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_gather");
    VarPtr out = ctor(x->grad_input(), idx->grad_input(), dim,
                      strict ? FastGatherOp::strict_bounds : mode);
    if (shape_mode == 1) {
        static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        NanoVector oshape;
        oshape.push_back(1);
        for (size_t i = 0; i < x->var->shape.size(); ++i)
            oshape.push_back(i == 0 ? idx->var->shape[0] : x->var->shape[i]);
        out = make_reshape(out.ptr, oshape);
    }
    return wrap_one(move(out));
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
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        Var* iv = nullptr;
        Var* sv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], args[1], args[2], xv, iv, sv, tgt, opts)) {
            const int dt = direct_basic6_dtype_id(xv->dtype());
            const int ndim = static_cast<int>(xv->shape.size());
            const int d = dim < 0 ? dim + ndim : dim;
            bool ok = (dt >= 0 && xv->dtype() == sv->dtype()
                       && (base_mode == 0 || dt <= 3)
                       && (iv->dtype() == ns_int32 || iv->dtype() == ns_int64)
                       && ndim >= 1 && d >= 0 && d < ndim);
            if (ok) {
                if (base_mode == 2) {
                    ok = (iv->shape.size() == 1 && static_cast<int>(sv->shape.size()) == ndim
                          && sv->shape[d] == iv->shape[0]);
                    for (int a = 0; ok && a < ndim; ++a)
                        if (a != d && sv->shape[a] != xv->shape[a]) ok = false;
                } else {
                    ok = (iv->shape == sv->shape && static_cast<int>(iv->shape.size()) == ndim);
                    for (int a = 0; ok && a < ndim; ++a)
                        if (a != d && iv->shape[a] != xv->shape[a]) ok = false;
                }
            }
            if (ok && (iv->num == 0 || xv->shape[d] > 0)) {
                const int idx_is_i64 = (iv->dtype() == ns_int64) ? 1 : 0;
                PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            if (out->num > 0) {
                                int64_t outer = 1, inner = 1;
                                for (int a = 0; a < d; ++a) outer *= xv->shape[a];
                                for (int a = d + 1; a < ndim; ++a) inner *= xv->shape[a];
                                const int64_t x_dim = xv->shape[d];
                                const int64_t src_dim = sv->shape[d];
                                const int64_t x_bytes = out->size;
                                const void* base_ptr = zero_base ? nullptr : xv->mem_ptr;
                                IndexFault* fault = device_index_fault();
                                sc.arm_launch();
                                if (base_mode == 2) {
                                    cuda_fast_index_add(
                                        base_ptr, iv->mem_ptr, sv->mem_ptr, out->mem_ptr,
                                        x_bytes, outer, x_dim, src_dim, inner,
                                        idx_is_i64, alpha, dt, d, fault);
                                } else {
                                    cuda_fast_scatter(
                                        base_ptr, iv->mem_ptr, sv->mem_ptr, out->mem_ptr,
                                        x_bytes, outer, x_dim, src_dim, inner,
                                        idx_is_i64, base_mode == 1 ? 1 : 0, dt, d, fault, (mode & FastScatterOp::strict_bounds) != 0);
                                }
                            }
                            return true;
                        });
                    if (res || PyErr_Occurred()) return res;
            }
        }
    }
#endif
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
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        Var* mv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], args[1], xv, mv, tgt, opts)) {
            const int dt = direct_basic6_dtype_id(xv->dtype());
            if (dt >= 0 && xv->shape == mv->shape && mv->dtype() == ns_bool) {
                PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            if (out->num > 0) {
                                sc.arm_launch();
                                cuda_fast_masked_fill(
                                    xv->mem_ptr, static_cast<const uint8_t*>(mv->mem_ptr),
                                    out->mem_ptr, xv->num, fill_val, dt);
                            }
                            return true;
                        });
                    if (res || PyErr_Occurred()) return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, Var*, double>("fast_masked_fill");
    return wrap_one(ctor(x->grad_input(), m->grad_input(), fill_val));
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline int direct_shape_fp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}
#endif

PyObject* cuda_dispatch_shape(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    if (!x || !dsize_1_2_4_8(x->var)) return nullptr;
    int p0 = 0, mode = 0;
    int64 p1 = 0;
    if (!parse_int(args[1], p0) || !parse_int64(args[2], p1) || !parse_int(args[3], mode))
        return nullptr;
    if (mode < 0 || mode > 6) return nullptr;
    if ((mode == 2 || mode == 3) && x->var->dsize() != 2 && x->var->dsize() != 4)
        return nullptr;
    if (mode == 4 && (backend_dtype_bit(x->var->dtype()) & kDtypeFloat3) == 0)
        return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int ndim = static_cast<int>(xv->shape.size());
            const int eb = static_cast<int>(xv->dsize());
            if (dsize_1_2_4_8(xv)) {
                bool valid = false;
                int norm_p0 = p0;
                NanoVector oshape;
                if (mode == 0 || mode == 1) {
                    if (ndim >= 1) {
                        if (norm_p0 < 0) norm_p0 += ndim;
                        if (norm_p0 >= 0 && norm_p0 < ndim) {
                            oshape = xv->shape;
                            valid = true;
                        }
                    }
                } else if (mode == 2 || mode == 3) {
                    if (ndim >= 2 && (eb == 2 || eb == 4)) {
                        oshape = xv->shape;
                        valid = true;
                    }
                } else if (mode == 4) {
                    if (ndim == 2 && direct_shape_fp_dtype_id(xv->dtype()) >= 0) {
                        oshape = NanoVector();
                        valid = true;
                    }
                } else if (mode == 5) {
                    if (ndim == 1 && p1 != std::numeric_limits<int64>::min()) {
                        const int64 abs_d = p1 >= 0 ? p1 : -p1;
                        if (xv->shape[0] <= std::numeric_limits<int64>::max() - abs_d) {
                            const int64 out_n = xv->shape[0] + abs_d;
                            if (out_n == 0 || (out_n <= std::numeric_limits<int64>::max() / out_n
                                    && (out_n * out_n) <= std::numeric_limits<int64>::max() / eb)) {
                                oshape = NanoVector(out_n, out_n);
                                valid = true;
                            }
                        }
                    }
                } else if (mode == 6) {
                    if (ndim >= 2) {
                        const int64 rows = xv->shape[ndim - 2];
                        const int64 cols = xv->shape[ndim - 1];
                        int64 dlen = 0;
                        if (p1 >= 0) {
                            dlen = (p1 >= cols) ? 0 : std::min<int64>(rows, cols - p1);
                        } else if (p1 != std::numeric_limits<int64>::min() && -p1 < rows) {
                            dlen = std::min<int64>(rows + p1, cols);
                        }
                        for (int i = 0; i < ndim - 2; ++i) oshape.push_back(xv->shape[i]);
                        oshape.push_back(dlen);
                        valid = true;
                    }
                }
                if (valid) {
                    PyObject* res = run_direct_cuda_single(
                            tgt, oshape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                if (!out->num && mode != 4 && mode != 5) return true;
                                if (mode == 0 || mode == 1) {
                                    int64_t outer = 1, inner = 1;
                                    for (int i = 0; i < norm_p0; ++i) outer *= xv->shape[i];
                                    for (int i = norm_p0 + 1; i < ndim; ++i) inner *= xv->shape[i];
                                    sc.arm_launch();
                                    if (mode == 0) {
                                        cuda_fast_flip_1d(
                                            xv->mem_ptr, out->mem_ptr,
                                            outer, xv->shape[norm_p0], inner, eb);
                                    } else {
                                        cuda_fast_roll_1d(
                                            xv->mem_ptr, out->mem_ptr,
                                            outer, xv->shape[norm_p0], inner, p1, eb);
                                    }
                                } else if (mode == 2 || mode == 3) {
                                    int64_t batch = 1;
                                    for (int i = 0; i < ndim - 2; ++i) batch *= xv->shape[i];
                                    const int64_t rows = xv->shape[ndim - 2];
                                    const int64_t cols = xv->shape[ndim - 1];
                                    const int is_lower = (mode == 3) ? 1 : 0;
                                    sc.arm_launch();
                                    if (eb == 4) {
                                        cuda_fast_triu_tril_u32(
                                            xv->mem_ptr, out->mem_ptr, batch, rows, cols, p1, is_lower);
                                    } else {
                                        cuda_fast_triu_tril_16f(
                                            xv->mem_ptr, out->mem_ptr, batch, rows, cols, p1, is_lower);
                                    }
                                } else if (mode == 4) {
                                    const int64_t size = std::min<int64_t>(xv->shape[0], xv->shape[1]);
                                    const int64_t stride = xv->shape[1] + 1;
                                    sc.arm_launch();
                                    if (size <= 0) {
                                        cuda_fill_bytes(
                                            out->mem_ptr, Device{BackendId::Cuda, sc.device_id()},
                                            0, static_cast<size_t>(eb));
                                    } else {
                                        cuda_fast_trace_t(
                                            xv->mem_ptr, out->mem_ptr, size, stride,
                                            direct_shape_fp_dtype_id(xv->dtype()));
                                    }
                                } else if (mode == 5) {
                                    if (out->num > 0) {
                                        sc.arm_launch();
                                        cuda_fast_diag_1d_to_2d(
                                            xv->mem_ptr, out->mem_ptr, xv->shape[0], p1, eb);
                                    }
                                } else {
                                    int64_t batch = 1;
                                    for (int i = 0; i < ndim - 2; ++i) batch *= xv->shape[i];
                                    const int64_t rows = xv->shape[ndim - 2];
                                    const int64_t cols = xv->shape[ndim - 1];
                                    const int64_t dlen = out->shape[out->shape.size() - 1];
                                    sc.arm_launch();
                                    cuda_fast_diagonal_last2(
                                        xv->mem_ptr, out->mem_ptr, batch, rows, cols, p1, dlen, eb);
                                }
                                return true;
                            });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
    }
#endif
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
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int xnd = static_cast<int>(xv->shape.size());
            if (xnd >= 1 && xnd <= 6 && static_cast<int>(repeats.size()) == xnd && dsize_1_2_4_8(xv)) {
                NanoVector oshape;
                bool ok = true;
                int64 total = 1;
                for (int i = 0; i < xnd; ++i) {
                    if (repeats[i] < 0) { ok = false; break; }
                    if (repeats[i] > 0 && xv->shape[i] > std::numeric_limits<int64>::max() / repeats[i]) {
                        ok = false;
                        break;
                    }
                    const int64 dim_sz = xv->shape[i] * repeats[i];
                    if (dim_sz > 0 && total > 0) {
                        if (total > std::numeric_limits<int64>::max() / dim_sz) {
                            ok = false;
                            break;
                        }
                        total *= dim_sz;
                    } else {
                        total = 0;
                    }
                    oshape.push_back(dim_sz);
                }
                if (ok && total > 0 && total > std::numeric_limits<int64>::max() / static_cast<int64>(xv->dsize())) {
                    ok = false;
                }
                if (ok) {
                    const int eb = static_cast<int>(xv->dsize());
                    PyObject* res = run_direct_cuda_single(
                            tgt, oshape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                if (out->num > 0) {
                                    int64_t in_s[6] = {}, out_s[6] = {};
                                    for (int i = 0; i < xnd; ++i) {
                                        in_s[i] = xv->shape[i];
                                        out_s[i] = out->shape[i];
                                    }
                                    sc.arm_launch();
                                    cuda_fast_repeat_nd(
                                        xv->mem_ptr, out->mem_ptr, xnd, in_s, out_s, out->num, eb);
                                }
                                return true;
                            });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
    }
#endif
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
#if defined(IS_CUDA) && !defined(IS_COREX)
        {
            Var* av = nullptr;
            Var* bv = nullptr;
            DirectExecTarget tgt;
            DirectExecOptions opts;
            opts.allow_empty = false;
            if (can_direct_exec_cuda(args[0], args[1], av, bv, tgt, opts)) {
                const int nd = static_cast<int>(av->shape.size());
                const int d = dim < 0 ? dim + nd : dim;
                bool ok = (nd > 0 && static_cast<int>(bv->shape.size()) == nd
                           && d >= 0 && d < nd && av->dtype() == bv->dtype()
                           && dsize_1_2_4_8(av));
                NanoVector oshape;
                for (int i = 0; ok && i < nd; ++i) {
                    if (i == d) {
                        if (av->shape[i] > std::numeric_limits<int64>::max() - bv->shape[i]) {
                            ok = false;
                            break;
                        }
                        oshape.push_back(av->shape[i] + bv->shape[i]);
                    } else {
                        if (av->shape[i] != bv->shape[i]) { ok = false; break; }
                        oshape.push_back(av->shape[i]);
                    }
                }
                if (ok) {
                    int64 total = 1;
                    for (int i = 0; i < nd; ++i) {
                        if (oshape[i] > 0 && total > 0) {
                            if (total > std::numeric_limits<int64>::max() / oshape[i]) { ok = false; break; }
                            total *= oshape[i];
                        } else {
                            total = 0;
                        }
                    }
                }
                if (ok) {
                    const int dsize = static_cast<int>(av->dtype().dsize());
                    PyObject* res = run_direct_cuda_single(
                            tgt, oshape, av->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                if (out->num > 0) {
                                    int64_t outer = 1, inner = dsize;
                                    for (int i = 0; i < d; ++i) outer *= out->shape[i];
                                    for (int i = d + 1; i < nd; ++i) inner *= out->shape[i];
                                    sc.arm_launch();
                                    cuda_fast_cat2_contig(
                                        av->mem_ptr, bv->mem_ptr, out->mem_ptr,
                                        outer, av->shape[d] * inner, bv->shape[d] * inner,
                                        neg_a ? dsize : 0);
                                }
                                return true;
                            });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
#endif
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
        if (fill_len < 0) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
        {
            Var* xv = nullptr;
            DirectExecTarget tgt;
            DirectExecOptions opts;
            opts.allow_empty = false;
            if (fill_len >= 0 && can_direct_exec_cuda(args[0], xv, tgt, opts)) {
                const int nd = static_cast<int>(xv->shape.size());
                const int d = dim < 0 ? dim + nd : dim;
                if (nd > 0 && d >= 0 && d < nd && dsize_1_2_4_8(xv)
                        && xv->shape[d] <= std::numeric_limits<int64>::max() - fill_len) {
                    NanoVector oshape;
                    bool ok = true;
                    int64 total = 1;
                    for (int i = 0; i < nd; ++i) {
                        const int64 dim_sz = (i == d) ? (xv->shape[i] + fill_len) : xv->shape[i];
                        if (dim_sz > 0 && total > 0) {
                            if (total > std::numeric_limits<int64>::max() / dim_sz) { ok = false; break; }
                            total *= dim_sz;
                        } else {
                            total = 0;
                        }
                        oshape.push_back(dim_sz);
                    }
                    if (ok) {
                    const int dsize = static_cast<int>(xv->dtype().dsize());
                    PyObject* res = run_direct_cuda_single(
                            tgt, oshape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                if (out->num > 0) {
                                    int64_t outer = 1, inner = 1;
                                    for (int i = 0; i < d; ++i) outer *= out->shape[i];
                                    for (int i = d + 1; i < nd; ++i) inner *= out->shape[i];
                                    sc.arm_launch();
                                    cuda_fast_cat2_const(
                                        xv->mem_ptr, out->mem_ptr,
                                        1, outer, out->shape[d], inner,
                                        2, fill_len, fill_first ? 1 : 0,
                                        0, xv->shape[d] * inner, inner, 1,
                                        dsize, static_cast<uint64_t>(fill_bits));
                                }
                                return true;
                            });
                    if (res || PyErr_Occurred()) return res;
                    }
                }
            }
        }
#endif
        static auto ctor = op_constructor<VarPtr, Var*, int, int64, int64, bool>("fast_cat2");
        return wrap_one(ctor(x->grad_input(), dim, fill_len, fill_bits, fill_first));
    }
    return nullptr;
}

PyObject* cuda_dispatch_cat_n(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    PyObject* raw_seq = args[0];
    if (!PyList_Check(raw_seq) && !PyTuple_Check(raw_seq)) return nullptr;
    PyObject* snap_raw = PyTuple_CheckExact(raw_seq)
        ? (Py_INCREF(raw_seq), raw_seq)
        : PySequence_Tuple(raw_seq);
    if (!snap_raw) return nullptr;
    PyObjHolder snap(snap_raw);
    PyObject* seq = snap.obj;
    const Py_ssize_t len = PyTuple_GET_SIZE(seq);
    if (len < 2 || len > INT_MAX) return nullptr;
    int dim = 0;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    bool is_stack = false;
    if (nargs == 3 && !parse_bool(args[2], is_stack)) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!is_stack && len <= 32) {
        vector<Var*> dvars;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = false;
        if (can_direct_exec_cuda_sequence(seq, dvars, tgt, opts)
                && dvars.size() >= 2 && dvars.size() <= 32) {
            Var* first = dvars[0];
            const int nd = static_cast<int>(first->shape.size());
            const int d = dim < 0 ? dim + nd : dim;
            bool ok = (nd > 0 && d >= 0 && d < nd && dsize_1_2_4_8(first));
            int64 extent = 0;
            for (size_t i = 0; ok && i < dvars.size(); ++i) {
                Var* v = dvars[i];
                if (v->dtype() != first->dtype() || static_cast<int>(v->shape.size()) != nd) {
                    ok = false;
                    break;
                }
                for (int a = 0; a < nd; ++a) {
                    if (a != d && v->shape[a] != first->shape[a]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok || extent > std::numeric_limits<int64>::max() - v->shape[d]) {
                    ok = false;
                    break;
                }
                extent += v->shape[d];
            }
            if (ok) {
                NanoVector oshape;
                int64 total = 1;
                for (int a = 0; a < nd; ++a) {
                    const int64 dim_sz = (a == d) ? extent : first->shape[a];
                    if (dim_sz > 0 && total > 0) {
                        if (total > std::numeric_limits<int64>::max() / dim_sz) { ok = false; break; }
                        total *= dim_sz;
                    } else {
                        total = 0;
                    }
                    oshape.push_back(dim_sz);
                }
                int64_t bytes;
                if (ok && fast_checked_mul_nonneg_i64(total, first->dsize(), bytes)) {
                    PyObject* res = run_direct_cuda_single(
                        tgt, oshape, first->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            if (out->num > 0) {
                                int64_t outer = 1, inner = out->dtype().dsize();
                                for (int a = 0; a < d; ++a) outer *= out->shape[a];
                                for (int a = d + 1; a < nd; ++a) inner *= out->shape[a];
                                const void* ptrs[32];
                                int64_t dim_bytes[32];
                                int64_t src_row_strides[32];
                                const int n = static_cast<int>(dvars.size());
                                for (int i = 0; i < n; ++i) {
                                    ptrs[i] = dvars[i]->mem_ptr;
                                    dim_bytes[i] = dvars[i]->shape[d] * inner;
                                    src_row_strides[i] = dim_bytes[i];
                                }
                                sc.arm_launch();
                                cuda_fast_cat_n_contig(
                                    ptrs, dim_bytes, n, out->mem_ptr, outer, src_row_strides);
                            }
                            return true;
                        });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
    }
#endif
    // Snapshot `seq` is immutable in case prepare_direct_exec_cuda drained releases.
    vector<Var*> vars;
    vars.reserve(static_cast<size_t>(len));
    Var* first = nullptr;
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = PyTuple_GET_ITEM(seq, i);
        VarHolder* vh = check_cuda_vh(item, kDtypeAll);
        if (!vh || !dsize_1_2_4_8(vh->var)) return nullptr;
        if (!first) first = vh->var;
        else if (vh->var->dtype() != first->dtype() || !same_cuda_device(first, vh->var))
            return nullptr;
        vars.push_back(vh->grad_input());
    }
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, int, bool>("fast_cat_n");
    return wrap_one(ctor(move(vars), dim, is_stack));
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

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_embedding    (BackendId::Cuda, BackendOpSlot::Embedding,    cuda_dispatch_embedding,     "fast_embedding",     kDtypeFloat3);
RegisterBackendOp reg_cuda_gather       (BackendId::Cuda, BackendOpSlot::Gather,       cuda_dispatch_gather,        "fast_gather",        kDtypeAll);
RegisterBackendOp reg_cuda_scatter      (BackendId::Cuda, BackendOpSlot::Scatter,      cuda_dispatch_scatter,       "fast_scatter",       kDtypeBasic6);
RegisterBackendOp reg_cuda_masked_fill  (BackendId::Cuda, BackendOpSlot::MaskedFill,   cuda_dispatch_masked_fill,   "fast_masked_fill",   kDtypeBasic6, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_shape        (BackendId::Cuda, BackendOpSlot::Shape,        cuda_dispatch_shape,         "fast_shape",         kDtypeAll);
RegisterBackendOp reg_cuda_repeat       (BackendId::Cuda, BackendOpSlot::Repeat,       cuda_dispatch_repeat,        "fast_repeat",        kDtypeAll, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_cat2         (BackendId::Cuda, BackendOpSlot::Cat2,         cuda_dispatch_cat2,          "fast_cat2",          kDtypeAll, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_cat_n        (BackendId::Cuda, BackendOpSlot::CatN,         cuda_dispatch_cat_n,         "fast_cat_n",         kDtypeAll, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_slice_fill   (BackendId::Cuda, BackendOpSlot::SliceFill,    cuda_dispatch_slice_fill,    "fast_slice_fill",    kDtypeBasic6);
} // namespace

namespace cuda_dispatch {
void register_indexing_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
