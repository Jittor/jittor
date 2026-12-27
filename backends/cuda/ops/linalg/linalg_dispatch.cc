// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the linalg domain.

#include "ops/dispatch_common.h"
#include <climits>

namespace jittor {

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

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_dot          (BackendId::Cuda, BackendOpSlot::Dot,          cuda_dispatch_dot,           "fast_dot",           kDtypeFloat3);
RegisterBackendOp reg_cuda_linalg_pair  (BackendId::Cuda, BackendOpSlot::LinalgPair,   cuda_dispatch_linalg_pair,   "fast_linalg_pair",   kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_linalg_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
