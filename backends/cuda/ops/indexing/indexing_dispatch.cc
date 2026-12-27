// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the indexing domain.

#include <cmath>
#include "ops/composite/index_bounds.h"
#include "ops/dispatch_common.h"
#include "ops/fast_direct_exec.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {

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
    if (nargs < 4 || nargs > 7) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    VarHolder* idx = check_cuda_vh(args[1], kDtypeInt32_64);
    VarHolder* src = check_cuda_vh(args[2], kDtypeBasic6);
    if (!x || !idx || !src || x->var->dtype() != src->var->dtype()
            || !same_cuda_device(x->var, idx->var) || !same_cuda_device(x->var, src->var))
        return nullptr;
    int dim = 0, mode = 0;
    double alpha = 1.0;
    bool zero_base = false;
    if (!parse_int(args[3], dim)) return nullptr;
    if (nargs >= 5 && !parse_double(args[4], alpha)) return nullptr;
    if (nargs >= 6 && !parse_int(args[5], mode)) return nullptr;
    if (nargs >= 7 && !parse_bool(args[6], zero_base)) return nullptr;
    if (mode != 0 && (backend_dtype_bit(x->var->dtype()) & (kDtypeFloat3 | kDtypeInt32)) == 0)
        return nullptr;
    {
        int ndim = static_cast<int>(x->var->shape.size());
        if (ndim < 1) return nullptr;
        int d = dim < 0 ? dim + ndim : dim;
        if (d < 0 || d >= ndim) return nullptr;
        if (mode == 2) {
            if (idx->var->shape.size() != 1 || static_cast<int>(src->var->shape.size()) != ndim
                    || src->var->shape[d] != idx->var->shape[0])
                return nullptr;
            for (int a = 0; a < ndim; ++a)
                if (a != d && src->var->shape[a] != x->var->shape[a]) return nullptr;
        } else if (mode == 0 || mode == 1) {
            if (idx->var->shape != src->var->shape || static_cast<int>(idx->var->shape.size()) != ndim)
                return nullptr;
            for (int a = 0; a < ndim; ++a)
                if (a != d && idx->var->shape[a] != x->var->shape[a]) return nullptr;
        } else {
            return nullptr;
        }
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
