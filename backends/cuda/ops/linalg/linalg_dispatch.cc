// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the linalg domain.

#include "ops/dispatch_common.h"
#include "core/executor.h"
#include "core/graph.h"
#include "ops/linalg/fast_linalg_op.h"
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

PyObject* cuda_dispatch_linalg(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) return nullptr;
    int mode = -1;
    int arg = 0;
    if (!parse_int(args[2], mode) || !parse_int(args[3], arg)) return nullptr;
    if (mode < kFastLinalgSolve || mode > kFastLinalgSvd) return nullptr;
    const bool is_binary = (mode == kFastLinalgSolve);
    if (is_binary) {
        if (!args[1] || args[1] == Py_None) return nullptr;
    } else {
        if (args[1] && args[1] != Py_None) return nullptr;
    }
    // Native batched CUDA linalg synchronizes for singularity/convergence status
    // checks, which is forbidden during CUDA Graph capture or meta construction.
    if (meta_construction || graph_capture_active() || state_capture_active()) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        auto validate_pending = [](PyObject* obj, VarHolder*& out_vh, Var*& out_var,
                                   int& out_dev, bool& out_explicit,
                                   const DirectExecOptions& o) -> bool {
            return cuda_direct_detail::py_var_holder_precheck(obj, out_vh)
                && cuda_direct_detail::validate_cuda_vh_callback_free(
                    out_vh, out_var, out_dev, out_explicit, o, /*allow_pending=*/true);
        };
        DirectExecOptions pre_opts{};
        pre_opts.require_contiguous = true;
        pre_opts.require_zero_offset = false;
        pre_opts.allow_empty = false;
        pre_opts.check_autograd = true;
        if (prepare_direct_exec_cuda()) {
            VarHolder* ah_pre = nullptr;
            VarHolder* bh_pre = nullptr;
            Var* va_pre = nullptr;
            Var* vb_pre = nullptr;
            int dev_a = -1, dev_b = -1;
            bool exp_a = false, exp_b = false;
            DirectExecTarget pre_target;
            const bool pre_ok = validate_pending(args[0], ah_pre, va_pre, dev_a, exp_a, pre_opts)
                && (!is_binary
                    || (validate_pending(args[1], bh_pre, vb_pre, dev_b, exp_b, pre_opts)
                        && dev_a == dev_b))
                && cuda_direct_detail::finalize_direct_target(dev_a, exp_a || exp_b, pre_target);
            if (pre_ok) {
                const bool need_sync_a = !va_pre->is_finished();
                const bool need_sync_b = vb_pre && !vb_pre->is_finished();
                FastLinalgShapeSpec pre_spec;
                if ((need_sync_a || need_sync_b)
                        && fast_linalg_validate_shapes(va_pre, vb_pre, mode, arg, pre_spec)
                        && cuda_fast_linalg_supported(
                            dev_a, mode, pre_spec.batch, pre_spec.M, pre_spec.N, pre_spec.K, arg)) {
                    vector<VarHolder*> to_sync;
                    if (need_sync_a) to_sync.push_back(ah_pre);
                    if (need_sync_b) to_sync.push_back(bh_pre);
                    sync(to_sync, /*device_sync=*/false, /*weak_sync=*/false);
                }
            }
        }
    }
    {
        DirectExecOptions opts{};
        opts.require_contiguous = true;
        opts.require_zero_offset = false;
        opts.allow_empty = false;
        opts.check_autograd = true;
        DirectExecTarget target;
        Var* da = nullptr;
        Var* db = nullptr;
        const bool direct_ok = is_binary
            ? can_direct_exec_cuda(args[0], args[1], da, db, target, opts)
            : can_direct_exec_cuda(args[0], da, target, opts);
        if (direct_ok) {
            FastLinalgShapeSpec spec;
            if (fast_linalg_validate_shapes(da, db, mode, arg, spec)) {
                bool unsupported = false;
                PyObject* direct = nullptr;
                const float* a_ptr = static_cast<const float*>(da->mem_ptr);
                if (spec.n_outputs == 1) {
                    direct = run_direct_cuda_single(
                        target, spec.out_shapes[0], ns_float32,
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            const int dev_id = sc.device_id();
                            int rc = 0;
                            if (mode == kFastLinalgSolve) {
                                rc = cuda_fast_solve_batched_f32(
                                    dev_id, a_ptr, static_cast<const float*>(db->mem_ptr),
                                    static_cast<float*>(out->mem_ptr),
                                    spec.batch, spec.N, spec.K);
                                if (rc < 0) throw_fast_linalg_error("Singular matrix", rc, spec.batch);
                            } else if (mode == kFastLinalgInv) {
                                rc = cuda_fast_inv_batched_f32(
                                    dev_id, a_ptr, static_cast<float*>(out->mem_ptr),
                                    spec.batch, spec.N);
                                if (rc < 0) throw_fast_linalg_error("Singular matrix", rc, spec.batch);
                            } else if (mode == kFastLinalgDet) {
                                rc = cuda_fast_det_slogdet_batched_f32(
                                    dev_id, a_ptr, static_cast<float*>(out->mem_ptr),
                                    nullptr, nullptr, spec.batch, spec.N);
                            } else if (mode == kFastLinalgQr) {
                                rc = cuda_fast_qr_batched_f32(
                                    dev_id, a_ptr, nullptr,
                                    static_cast<float*>(out->mem_ptr),
                                    spec.batch, spec.M, spec.N, 2);
                            } else {
                                rc = cuda_fast_cholesky_batched_f32(
                                    dev_id, a_ptr, static_cast<float*>(out->mem_ptr),
                                    spec.batch, spec.N);
                                if (rc < 0) throw_fast_linalg_error("Matrix is not positive definite", rc, spec.batch);
                            }
                            if (rc == 0) {
                                unsupported = true;
                                return false;
                            }
                            return true;
                        },
                        spec.out_is_scalar[0]);
                } else {
                    const NanoString dtypes[3] = {ns_float32, ns_float32, ns_float32};
                    direct = run_direct_cuda_multi(
                        target, static_cast<size_t>(spec.n_outputs),
                        spec.out_shapes, dtypes,
                        [&](vector<VarPtr>& outs, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            const int dev_id = sc.device_id();
                            int rc = 0;
                            if (mode == kFastLinalgSlogdet) {
                                rc = cuda_fast_det_slogdet_batched_f32(
                                    dev_id, a_ptr, nullptr,
                                    static_cast<float*>(outs[0]->mem_ptr),
                                    static_cast<float*>(outs[1]->mem_ptr),
                                    spec.batch, spec.N);
                            } else if (mode == kFastLinalgQr) {
                                rc = cuda_fast_qr_batched_f32(
                                    dev_id, a_ptr,
                                    static_cast<float*>(outs[0]->mem_ptr),
                                    static_cast<float*>(outs[1]->mem_ptr),
                                    spec.batch, spec.M, spec.N, arg);
                            } else {
                                rc = cuda_fast_svd_batched_f32(
                                    dev_id, a_ptr,
                                    static_cast<float*>(outs[0]->mem_ptr),
                                    static_cast<float*>(outs[1]->mem_ptr),
                                    static_cast<float*>(outs[2]->mem_ptr),
                                    spec.batch, spec.M, spec.N);
                                if (rc < 0) {
                                    throw_fast_linalg_error(
                                        "svd failed to converge or input contains non-finite values",
                                        rc, spec.batch);
                                }
                            }
                            if (rc == 0) {
                                unsupported = true;
                                return false;
                            }
                            return true;
                        },
                        spec.out_is_scalar);
                }
                if (direct || PyErr_Occurred()) return direct;
                if (unsupported) return nullptr;
            }
        }
    }

    VarHolder* ah = check_cuda_vh(args[0], kDtypeFloat32);
    if (!ah || ah->var->is_meta) return nullptr;
    VarHolder* bh = nullptr;
    if (is_binary) {
        bh = check_cuda_vh(args[1], kDtypeFloat32);
        if (!bh || bh->var->is_meta || !same_cuda_device(ah->var, bh->var)) return nullptr;
    }
    FastLinalgShapeSpec spec;
    if (!fast_linalg_validate_shapes(ah->var, bh ? bh->var : nullptr, mode, arg, spec))
        return nullptr;
    const int dev_id = var_cuda_device_index(ah->var);
    if (!cuda_fast_linalg_supported(dev_id, mode, spec.batch, spec.M, spec.N, spec.K, arg))
        return nullptr;
    vector<VarPtr> res;
    if (is_binary) {
        static auto ctor2 = op_constructor<vector<VarPtr>, Var*, Var*, int, int>("fast_linalg");
        res = ctor2(ah->grad_input(), bh->grad_input(), mode, arg);
    } else {
        static auto ctor1 = op_constructor<vector<VarPtr>, Var*, int, int>("fast_linalg");
        res = ctor1(ah->grad_input(), mode, arg);
    }
    // For status-checking ops (solve/inv/cholesky/svd), execute eagerly outside
    // keep_graph / capture / native reversible-freeze so singular or non-SPD
    // inputs raise UserLinAlgError at the call site without poisoning pending
    // graph state for subsequent unrelated operations.
    const bool status_checked_mode =
        (mode == kFastLinalgSolve || mode == kFastLinalgInv
         || mode == kFastLinalgCholesky || mode == kFastLinalgSvd);
    const bool native_reversible_freeze =
        ((get_autograd_policy() & 1) == 0)
        && (ah->var->flag(VarFlags::_requires_grad_disabled)
            || (bh && bh->var->flag(VarFlags::_requires_grad_disabled)));
    if (status_checked_mode
            && !native_reversible_freeze
            && !keep_graph
            && !meta_construction
            && !graph_capture_active()
            && !state_capture_active()
            && !on_async_worker()
            && !inside_executor()) {
        vector<Var*> sync_vars;
        sync_vars.reserve(res.size());
        for (auto& vp : res) sync_vars.push_back(vp.ptr);
        async_exec_wait();
        graph_check();
        runtime_executor().run_sync(sync_vars, /*device_sync=*/false, /*weak_sync=*/false);
        graph_check();
    }
    if (spec.n_outputs == 1) return wrap_one(move(res[0]));
    return wrap_many(move(res));
#else
    return nullptr;
#endif
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_dot          (BackendId::Cuda, BackendOpSlot::Dot,          cuda_dispatch_dot,           "fast_dot",           kDtypeFloat3);
RegisterBackendOp reg_cuda_linalg_pair  (BackendId::Cuda, BackendOpSlot::LinalgPair,   cuda_dispatch_linalg_pair,   "fast_linalg_pair",   kDtypeFloat3);
RegisterBackendOp reg_cuda_sdpa         (BackendId::Cuda, BackendOpSlot::Sdpa,         cuda_dispatch_sdpa,          "fast_sdpa",          kDtypeFloat3);
RegisterBackendOp reg_cuda_linalg       (BackendId::Cuda, BackendOpSlot::Linalg,       cuda_dispatch_linalg,        "fast_linalg",        kDtypeFloat32);
} // namespace

namespace cuda_dispatch {
void register_linalg_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
