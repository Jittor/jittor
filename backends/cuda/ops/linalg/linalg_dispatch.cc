// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the linalg domain.

#include "ops/dispatch_common.h"
#include <climits>
#include <cmath>
#include <vector>

namespace jittor {

DECLARE_FLAG(int, transpose_storage_view);
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {

using namespace cuda_dispatch;

#if defined(IS_CUDA) && !defined(IS_COREX)
inline int linalg_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}
#endif

inline bool linalg_pair_validate_shapes(
    const Var* a, const Var* b, int dim, int mode, int& norm_dim, NanoVector& out_shape
) {
    if (mode == 0) {
        if (a->shape.size() != 1 || b->shape.size() != 1) return false;
        out_shape = NanoVector{a->shape[0], b->shape[0]};
        return true;
    }
    if (mode == 1) {
        if (a->shape.size() != 2 || b->shape.size() != 2) return false;
        const int64 ah = a->shape[0], aw = a->shape[1];
        const int64 bh = b->shape[0], bw = b->shape[1];
        if (ah < 0 || aw < 0 || bh < 0 || bw < 0) return false;
        if ((bh > 0 && ah > INT64_MAX / bh) || (bw > 0 && aw > INT64_MAX / bw)) return false;
        out_shape = NanoVector{ah * bh, aw * bw};
        return true;
    }
    if (mode == 2) {
        if (a->shape.size() != 2 || b->shape.size() != 1 || a->shape[1] != b->shape[0])
            return false;
        out_shape = NanoVector{a->shape[0]};
        return true;
    }
    if (mode == 3) {
        if (a->shape != b->shape || a->shape.size() < 1) return false;
        const int nd = static_cast<int>(a->shape.size());
        int d = dim;
        if (d < 0) d += nd;
        if (d < 0 || d >= nd || a->shape[d] != 3) return false;
        norm_dim = d;
        out_shape = a->shape;
        return true;
    }
    if (mode == 4) {
        if (a->shape.size() != 2 || b->shape.size() != 2 || a->shape[1] != b->shape[1])
            return false;
        out_shape = NanoVector{a->shape[0], b->shape[0]};
        return true;
    }
    return false;
}

inline int sdpa_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

inline bool sdpa_grad_off(const Var* x) {
    return x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
}

inline bool sdpa_validate_shapes(
    const Var* q, const Var* k, const Var* v,
    int64& B, int64& Hq, int64& Hkv, int64& Lq, int64& Lk, int64& D
) {
    if (q->shape.size() != 4 || k->shape.size() != 4 || v->shape.size() != 4) return false;
    B = q->shape[0];
    Hq = q->shape[1];
    Lq = q->shape[2];
    D = q->shape[3];
    Hkv = k->shape[1];
    Lk = k->shape[2];
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || Lq <= 0 || Lk <= 0) return false;
    if ((Hq % Hkv) != 0 || (D != 64 && D != 128)) return false;
    if (k->shape[0] != B || k->shape[3] != D
            || v->shape[0] != B || v->shape[1] != Hkv
            || v->shape[2] != Lk || v->shape[3] != D) {
        return false;
    }
    if (Hq > INT_MAX || Lq > (1LL << 20) || Lk > (1LL << 20) || B > INT64_MAX / Hq) return false;
    const int64 bh = B * Hq;
    const int64 q_tiles = (D == 64) ? ((Lq + 63) / 64) : ((Lq + 31) / 32);
    if (q_tiles <= 0 || bh > INT_MAX / q_tiles) return false;
    return true;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
inline bool sdpa_direct_input_ok(const Var* x) {
    if (x->is_contiguous()) return true;
    if (x->shape.size() != 4 || x->storage_strides.size() != 4) return false;
    for (int i = 0; i < 4; ++i) {
        if (x->shape[i] < 0) return false;
        if (x->shape[i] > 1 && x->storage_strides[i] < 0) return false;
    }
    return x->shape[3] <= 1 || x->storage_strides[3] == 1;
}

inline void sdpa_strides_4d(const Var* x, int64_t out_st[4]) {
    if (x->storage_strides.size() == 4) {
        for (int i = 0; i < 4; ++i) out_st[i] = x->storage_strides[i];
    } else {
        int64_t s = 1;
        for (int i = 3; i >= 0; --i) {
            out_st[i] = s;
            s *= x->shape[i];
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (x->shape[i] == 1) out_st[i] = 0;
    }
}
#endif

PyObject* cuda_dispatch_dot(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        DirectExecOptions opts{};
        opts.require_contiguous = true;
        opts.require_zero_offset = false;
        opts.allow_empty = true;
        opts.check_autograd = true;
        DirectExecTarget target;
        Var* da = nullptr;
        Var* db = nullptr;
        if (can_direct_exec_cuda(args[0], args[1], da, db, target, opts)) {
            const int dt_id = linalg_dtype_id(da->dtype());
            if (dt_id >= 0 && db->dtype() == da->dtype()
                    && da->shape.size() == 1 && db->shape.size() == 1
                    && da->shape[0] == db->shape[0]
                    && da->shape[0] <= 16384) {
                const int64_t n = da->shape[0];
                PyObject* direct = run_direct_cuda_single(
                    target, NanoVector(), da->dtype(),
                    [&](Var* out, DirectExecCudaScope& scope) -> bool {
                        scope.arm_launch();
                        cuda_fast_dot_single_block(da->mem_ptr, db->mem_ptr, out->mem_ptr, n, dt_id);
                        return true;
                    },
                    /*is_scalar=*/true);
                if (direct || PyErr_Occurred()) return direct;
            }
        }
    }
#endif

    VarHolder* a = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* b = check_cuda_vh(args[1], kDtypeFloat3);
    if (!a || !b || a->var->dtype() != b->var->dtype() || !same_cuda_device(a->var, b->var))
        return nullptr;
    if (a->var->shape.size() != 1 || b->var->shape.size() != 1
            || a->var->shape[0] != b->var->shape[0]) {
        return nullptr;
    }
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_dot");
    return wrap_one(ctor(a->grad_input(), b->grad_input()));
}

PyObject* cuda_dispatch_linalg_pair(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    int dim = 0, mode = 0;
    if (!parse_int(args[2], dim) || !parse_int(args[3], mode)) return nullptr;
    if (mode < 0 || mode > 4) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        DirectExecOptions opts{};
        opts.require_contiguous = true;
        opts.require_zero_offset = false;
        opts.allow_empty = true;
        opts.check_autograd = true;
        DirectExecTarget target;
        Var* da = nullptr;
        Var* db = nullptr;
        if (can_direct_exec_cuda(args[0], args[1], da, db, target, opts)) {
            const int dt_id = linalg_dtype_id(da->dtype());
            int norm_dim = dim;
            NanoVector out_shape;
            if (dt_id >= 0 && db->dtype() == da->dtype()
                    && linalg_pair_validate_shapes(da, db, dim, mode, norm_dim, out_shape)) {
                PyObject* direct = run_direct_cuda_single(
                    target, out_shape, da->dtype(),
                    [&](Var* out, DirectExecCudaScope& scope) -> bool {
                        if (out->num == 0) return true;
                        scope.arm_launch();
                        if (mode == 0) {
                            cuda_fast_outer(
                                da->mem_ptr, db->mem_ptr, out->mem_ptr,
                                da->shape[0], db->shape[0], dt_id);
                        } else if (mode == 1) {
                            cuda_fast_kron_2d(
                                da->mem_ptr, db->mem_ptr, out->mem_ptr,
                                da->shape[0], da->shape[1], db->shape[0], db->shape[1], dt_id);
                        } else if (mode == 2) {
                            if (da->shape[1] == 0) {
                                cuda_fast_inner_2d(
                                    da->mem_ptr, db->mem_ptr, out->mem_ptr,
                                    da->shape[0], 1, 0, dt_id);
                            } else {
                                cuda_fast_mv(
                                    da->mem_ptr, db->mem_ptr, out->mem_ptr,
                                    da->shape[0], da->shape[1], dt_id);
                            }
                        } else if (mode == 3) {
                            const int nd = static_cast<int>(da->shape.size());
                            int64_t outer = 1, inner = 1;
                            for (int i = 0; i < norm_dim; ++i) outer *= da->shape[i];
                            for (int i = norm_dim + 1; i < nd; ++i) inner *= da->shape[i];
                            if (dt_id == 0) {
                                cuda_fast_cross_f32(
                                    static_cast<const float*>(da->mem_ptr),
                                    static_cast<const float*>(db->mem_ptr),
                                    static_cast<float*>(out->mem_ptr), outer, inner);
                            } else {
                                cuda_fast_cross_16f(
                                    da->mem_ptr, db->mem_ptr, out->mem_ptr,
                                    outer, inner, dt_id == 2 ? 1 : 0);
                            }
                        } else {
                            cuda_fast_inner_2d(
                                da->mem_ptr, db->mem_ptr, out->mem_ptr,
                                da->shape[0], db->shape[0], da->shape[1], dt_id);
                        }
                        return true;
                    });
                if (direct || PyErr_Occurred()) return direct;
            }
        }
    }
#endif

    VarHolder* a = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* b = check_cuda_vh(args[1], kDtypeFloat3);
    if (!a || !b || a->var->dtype() != b->var->dtype() || !same_cuda_device(a->var, b->var))
        return nullptr;
    int norm_dim = dim;
    NanoVector out_shape;
    if (!linalg_pair_validate_shapes(a->var, b->var, dim, mode, norm_dim, out_shape))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_linalg_pair");
    return wrap_one(ctor(a->grad_input(), b->grad_input(), norm_dim, mode));
}

PyObject* cuda_dispatch_sdpa(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) return nullptr;
    bool is_causal = false;
    bool seq_major_out = false;
    if (!parse_bool(args[3], is_causal) || !parse_bool(args[4], seq_major_out)) return nullptr;
    bool has_scale = false;
    double scale_val = 0.0;
    if (args[5] != Py_None) {
        if (PyBool_Check(args[5]) || !parse_double(args[5], scale_val) || !std::isfinite(scale_val))
            return nullptr;
        const float sf = static_cast<float>(scale_val);
        if (!std::isfinite(sf))
            return nullptr;
        has_scale = true;
    }

#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        DirectExecOptions opts{};
        opts.require_contiguous = false;
        opts.require_zero_offset = false;
        opts.allow_empty = false;
        opts.check_autograd = true;
        DirectExecTarget target;
        Var* dq = nullptr;
        Var* dk = nullptr;
        Var* dv = nullptr;
        if (can_direct_exec_cuda(args[0], args[1], args[2], dq, dk, dv, target, opts)) {
            const int dt_id = sdpa_dtype_id(dq->dtype());
            int64 B = 0, Hq = 0, Hkv = 0, Lq = 0, Lk = 0, D = 0;
            if (dt_id >= 0
                    && dk->dtype() == dq->dtype() && dv->dtype() == dq->dtype()
                    && (runtime_flag_no_grad()
                        || (sdpa_grad_off(dq) && sdpa_grad_off(dk) && sdpa_grad_off(dv)))
                    && sdpa_validate_shapes(dq, dk, dv, B, Hq, Hkv, Lq, Lk, D)
                    && sdpa_direct_input_ok(dq)
                    && sdpa_direct_input_ok(dk)
                    && sdpa_direct_input_ok(dv)
                    && cuda_fast_sdpa_fwd_supported(dt_id, D, target.dev_id)) {
                target.stop_grad_output = true;
                bool eff_seq_major = false;
                std::vector<int64> out_strides;
                if (seq_major_out && (transpose_storage_view != 0) && Hq > 1 && Lq > 1) {
                    const int64 stride_row = Hq * D;
                    if (Lq <= INT64_MAX / stride_row) {
                        const int64 stride_batch = Lq * stride_row;
                        std::vector<int64> cand{stride_batch, D, stride_row, 1};
                        if (NanoVector::fits(cand)) {
                            out_strides = std::move(cand);
                            eff_seq_major = true;
                        }
                    }
                }
                int64_t qs[4], ks[4], vs[4];
                sdpa_strides_4d(dq, qs);
                sdpa_strides_4d(dk, ks);
                sdpa_strides_4d(dv, vs);
                const float eff_scale = has_scale
                    ? static_cast<float>(scale_val)
                    : (1.0f / std::sqrt(static_cast<float>(D)));
                PyObject* direct = run_direct_cuda_single(
                    target, NanoVector{B, Hq, Lq, D}, dq->dtype(),
                    [&](Var* out, DirectExecCudaScope& scope) -> bool {
                        if (eff_seq_major) out->set_storage_strides(out_strides);
                        scope.arm_launch();
                        return cuda_fast_sdpa_fwd(
                            dq->mem_ptr, dk->mem_ptr, dv->mem_ptr, out->mem_ptr,
                            B, Hq, Hkv, Lq, Lk, D,
                            qs[0], qs[1], qs[2],
                            ks[0], ks[1], ks[2],
                            vs[0], vs[1], vs[2],
                            dt_id, is_causal ? 1 : 0, eff_seq_major ? 1 : 0, eff_scale);
                    });
                if (direct || PyErr_Occurred()) return direct;
            }
        }
    }
#endif

    VarHolder* qh = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* kh = check_cuda_vh(args[1], kDtypeFloat3);
    VarHolder* vh = check_cuda_vh(args[2], kDtypeFloat3);
    if (!qh || !kh || !vh) return nullptr;
    Var* qv = qh->var;
    Var* kv = kh->var;
    Var* vv = vh->var;
    const int dt_id = sdpa_dtype_id(qv->dtype());
    if (dt_id < 0 || kv->dtype() != qv->dtype() || vv->dtype() != qv->dtype()) return nullptr;
    if (!same_cuda_device(qv, kv) || !same_cuda_device(qv, vv)) return nullptr;
    if (!runtime_flag_no_grad() && !(sdpa_grad_off(qv) && sdpa_grad_off(kv) && sdpa_grad_off(vv)))
        return nullptr;
    int64 B = 0, Hq = 0, Hkv = 0, Lq = 0, Lk = 0, D = 0;
    if (!sdpa_validate_shapes(qv, kv, vv, B, Hq, Hkv, Lq, Lk, D)) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!cuda_fast_sdpa_fwd_supported(dt_id, D, var_cuda_device_index(qv))) return nullptr;
#else
    return nullptr;
#endif
    static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, bool, bool, float64, bool>("fast_sdpa");
    return wrap_one(ctor(
        qh->grad_input(), kh->grad_input(), vh->grad_input(),
        is_causal, seq_major_out, scale_val, has_scale));
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
static PyObject* cuda_direct_bmm_rank3(PyObject* a_obj, PyObject* b_obj, PyObject* tensor_type) {
    if (backend_deterministic_algorithms_enabled()) return nullptr;
    auto launcher = lookup_cuda_packed_bmm_launcher();
    if (!launcher) return nullptr;
    DirectExecOptions opts{};
    opts.require_contiguous = true;
    opts.require_zero_offset = true;
    opts.allow_empty = false;
    opts.check_autograd = true;
    DirectExecTarget target;
    Var* av = nullptr;
    Var* bv = nullptr;
    if (!can_direct_exec_cuda(a_obj, b_obj, av, bv, target, opts)) return nullptr;
    const NanoString dt = av->dtype();
    if (bv->dtype() != dt || (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16))
        return nullptr;
    if (av->shape.size() != 3 || bv->shape.size() != 3) return nullptr;
    const int64_t B = av->shape[0];
    const int64_t M = av->shape[1];
    const int64_t K = av->shape[2];
    const int64_t N = bv->shape[2];
    if (bv->shape[0] != B || bv->shape[1] != K) return nullptr;
    if (B <= 0 || M <= 0 || K <= 0 || N <= 0) return nullptr;
    if (B > INT_MAX || M > INT_MAX || K > INT_MAX || N > INT_MAX) return nullptr;
    // Preserve specialized tiny FP32 kernels (K<=4 or N<=4) and FP32 row products (M==1).
    if (dt == ns_float32 && (M == 1 || K <= 4 || N <= 4)) return nullptr;
    // Checked int64 matrix stride bounds before opening scope.
    if (M > INT64_MAX / K || K > INT64_MAX / N || M > INT64_MAX / N) return nullptr;
    const int64_t mn = M * N;
    if (B > INT64_MAX / mn) return nullptr;
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    return run_direct_cuda_single(
        target, NanoVector{B, M, N}, dt,
        [&](Var* out, DirectExecCudaScope& sc) -> bool {
            sc.arm_launch();
            return launcher(av->mem_ptr, bv->mem_ptr, out->mem_ptr, B, M, K, N, dt);
        });
}

struct RegisterCudaBmmDirectDispatch {
    RegisterCudaBmmDirectDispatch() {
        register_cuda_bmm_direct_dispatch(&cuda_direct_bmm_rank3);
    }
};
static RegisterCudaBmmDirectDispatch g_reg_cuda_bmm_direct_dispatch;
#endif

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_dot          (BackendId::Cuda, BackendOpSlot::Dot,          cuda_dispatch_dot,           "fast_dot",           kDtypeFloat3);
RegisterBackendOp reg_cuda_linalg_pair  (BackendId::Cuda, BackendOpSlot::LinalgPair,   cuda_dispatch_linalg_pair,   "fast_linalg_pair",   kDtypeFloat3);
RegisterBackendOp reg_cuda_sdpa         (BackendId::Cuda, BackendOpSlot::Sdpa,         cuda_dispatch_sdpa,          "fast_sdpa",          kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_linalg_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
