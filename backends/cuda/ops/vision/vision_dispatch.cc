// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the vision domain.

#include "ops/dispatch_common.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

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

#if defined(IS_CUDA) && !defined(IS_COREX)
inline int interp_float_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}
#endif

PyObject* cuda_dispatch_resize(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 6) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat4);
    if (!x) return nullptr;
    int64 oH = 0, oW = 0;
    int mode = 0;
    bool align_corners = false, tf_mode = false;
    if (!parse_int64(args[1], oH) || !parse_int64(args[2], oW)) return nullptr;
    if (nargs >= 4 && !parse_int(args[3], mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], align_corners)) return nullptr;
    if (nargs >= 6 && !parse_bool(args[5], tf_mode)) return nullptr;
    if (mode < 0 || mode > 5) return nullptr;
    if (mode == 5 && x->var->dtype() != ns_float32) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    DirectExecTarget tgt;
    if (can_direct_exec_cuda(args[0], xv, tgt)) {
        const int dt = interp_float_dtype_id(xv->dtype());
        bool valid = (dt >= 0 && xv->shape.size() == 4 && oH >= 0 && oW >= 0);
        if (valid && (mode == 3 || mode == 4 || mode == 5)) {
            constexpr int64 kMax = std::numeric_limits<int>::max();
            valid = (oH <= kMax && oW <= kMax
                     && xv->shape[1] <= kMax && xv->shape[2] <= kMax && xv->shape[3] <= kMax);
        }
        if (valid && mode == 4) {
            valid = (oH == xv->shape[1] * 2 && oW == xv->shape[2] * 2);
        }
        if (valid && mode == 5) {
            valid = (dt == 0);
        }
        if (valid) {
            NanoVector oshape = (mode == 3 || mode == 4)
                ? NanoVector{xv->shape[0], oH, oW, xv->shape[3]}
                : NanoVector{xv->shape[0], xv->shape[1], oH, oW};
            if (PyObject* res = run_direct_cuda_single(
                    tgt, oshape, xv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (!out->num) return true;
                        sc.arm_launch();
                        if (mode == 3) {
                            cuda_fast_resize_bilinear_nhwc_t(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], oH, oW,
                                align_corners ? 1 : 0, tf_mode ? 1 : 0, dt);
                        } else if (mode == 4) {
                            cuda_fast_resize_nearest2x_nhwc_t(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], dt);
                        } else if (mode == 5) {
                            cuda_fast_resize_bicubic_2d_f32(
                                static_cast<const float*>(xv->mem_ptr),
                                static_cast<float*>(out->mem_ptr),
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                                oH, oW, align_corners ? 1 : 0);
                        } else {
                            cuda_fast_resize_2d_t(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                                oH, oW, mode, align_corners ? 1 : 0, tf_mode ? 1 : 0, dt);
                        }
                        return true;
                    })) {
                return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int, bool, bool>("fast_resize");
    return wrap_one(ctor(x->grad_input(), oH, oW, mode, align_corners, tf_mode));
}

PyObject* cuda_dispatch_grid_sample(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat4);
    VarHolder* grid = check_cuda_vh(args[1], kDtypeFloat4);
    if (!x || !grid || x->var->dtype() != grid->var->dtype() || !same_cuda_device(x->var, grid->var))
        return nullptr;
    int mode = 0, padding_mode = 0;
    bool align_corners = false;
    if (nargs >= 3 && !parse_int(args[2], mode)) return nullptr;
    if (nargs >= 4 && !parse_int(args[3], padding_mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], align_corners)) return nullptr;
    if ((mode != 0 && mode != 1) || padding_mode < 0 || padding_mode > 2) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* gv = nullptr;
    DirectExecTarget tgt;
    if (can_direct_exec_cuda(args[0], args[1], xv, gv, tgt)) {
        const int dt = interp_float_dtype_id(xv->dtype());
        if (dt >= 0 && xv->dtype() == gv->dtype()
                && xv->shape.size() == 4 && gv->shape.size() == 4
                && gv->shape[3] == 2 && xv->shape[0] == gv->shape[0]
                && (mode == 0 || mode == 1)
                && (padding_mode >= 0 && padding_mode <= 2)) {
            NanoVector oshape{xv->shape[0], xv->shape[1], gv->shape[1], gv->shape[2]};
            if (PyObject* res = run_direct_cuda_single(
                    tgt, oshape, xv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (!out->num) return true;
                        sc.arm_launch();
                        cuda_fast_grid_sample_2d_t(
                            xv->mem_ptr, gv->mem_ptr, out->mem_ptr,
                            xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                            gv->shape[1], gv->shape[2],
                            mode, padding_mode, align_corners ? 1 : 0, dt);
                        return true;
                    })) {
                return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int, bool>("fast_grid_sample");
    return wrap_one(ctor(x->grad_input(), grid->grad_input(), mode, padding_mode, align_corners));
}

PyObject* cuda_dispatch_affine_grid(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 4) return nullptr;
    VarHolder* theta = check_cuda_vh(args[0], kDtypeFloat4);
    if (!theta) return nullptr;
    int64 H = 0, W = 0;
    bool align_corners = false;
    if (!parse_int64(args[1], H) || !parse_int64(args[2], W)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], align_corners)) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* tv = nullptr;
    DirectExecTarget tgt;
    if (can_direct_exec_cuda(args[0], tv, tgt)) {
        const int dt = interp_float_dtype_id(tv->dtype());
        if (dt >= 0 && tv->shape.size() == 3
                && tv->shape[1] == 2 && tv->shape[2] == 3
                && H >= 0 && W >= 0) {
            NanoVector oshape{tv->shape[0], H, W, 2};
            if (PyObject* res = run_direct_cuda_single(
                    tgt, oshape, tv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (!out->num) return true;
                        sc.arm_launch();
                        cuda_fast_affine_grid_4d_t(
                            tv->mem_ptr, out->mem_ptr,
                            tv->shape[0], H, W, align_corners ? 1 : 0, dt);
                        return true;
                    })) {
                return res;
            }
        }
    }
#endif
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

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_avg_pool     (BackendId::Cuda, BackendOpSlot::AvgPool,      cuda_dispatch_avg_pool,      "fast_avg_pool",      kDtypeFloat3, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_max_pool     (BackendId::Cuda, BackendOpSlot::MaxPool,      cuda_dispatch_max_pool,      "fast_max_pool",      kDtypeFloat3, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_resize       (BackendId::Cuda, BackendOpSlot::Resize,       cuda_dispatch_resize,        "fast_resize",        kDtypeFloat4);
RegisterBackendOp reg_cuda_grid_sample  (BackendId::Cuda, BackendOpSlot::GridSample,   cuda_dispatch_grid_sample,   "fast_grid_sample",   kDtypeFloat4);
RegisterBackendOp reg_cuda_affine_grid  (BackendId::Cuda, BackendOpSlot::AffineGrid,   cuda_dispatch_affine_grid,   "fast_affine_grid",   kDtypeFloat4);
RegisterBackendOp reg_cuda_pad4d        (BackendId::Cuda, BackendOpSlot::Pad4d,        cuda_dispatch_pad4d,         "fast_pad4d",         kDtypeFloat3 | kDtypeInt32_64, /*allow_amp=*/true);
} // namespace

namespace cuda_dispatch {
void register_vision_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
