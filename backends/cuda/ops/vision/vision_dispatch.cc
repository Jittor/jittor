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

#if defined(IS_CUDA) && !defined(IS_COREX)
inline int pool_float_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

inline bool pool_vec_i32_bounds(const NanoVector& v, int64 lo) {
    constexpr int64 kMax = std::numeric_limits<int>::max();
    for (int i = 0; i < (int)v.size(); ++i) {
        if (v[i] < lo || v[i] > kMax) return false;
    }
    return true;
}

inline bool pool_spatial_i32_bounds(const NanoVector& shape, int start, int end) {
    constexpr int64 kMax = std::numeric_limits<int>::max();
    for (int i = start; i < end; ++i) {
        if (shape[i] < 0 || shape[i] > kMax) return false;
    }
    return true;
}
#endif

PyObject* cuda_dispatch_avg_pool(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat4);
    if (!x) return nullptr;
    NanoVector kernel, stride, padding, out_spatial;
    bool count_include_pad = true;
    int mode = 0;
    if (!parse_nanovec(args[1], kernel) || !parse_nanovec(args[2], stride)
            || !parse_nanovec(args[3], padding) || !parse_nanovec(args[4], out_spatial)
            || !parse_bool(args[5], count_include_pad) || !parse_int(args[6], mode))
        return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    DirectExecTarget tgt;
    if (can_direct_exec_cuda(args[0], xv, tgt)) {
        const int dt = pool_float_dtype_id(xv->dtype());
        const int ndim = static_cast<int>(xv->shape.size());
        bool valid = (dt >= 0) && (mode >= 0 && mode <= 3)
            && pool_vec_i32_bounds(out_spatial, 0);
        if (valid) {
            if (mode == 1) {
                valid = (ndim == 5 && kernel.size() == 3 && stride.size() == 3
                         && padding.size() == 3 && out_spatial.size() == 3
                         && pool_vec_i32_bounds(kernel, 1)
                         && pool_vec_i32_bounds(stride, 1)
                         && pool_vec_i32_bounds(padding, 0)
                         && pool_spatial_i32_bounds(xv->shape, 2, 5));
            } else if (mode == 0) {
                const bool ok_1d = (ndim == 3 && kernel.size() == 1 && stride.size() == 1
                                    && padding.size() == 1 && out_spatial.size() == 1);
                const bool ok_2d = (ndim == 4 && kernel.size() == 2 && stride.size() == 2
                                    && padding.size() == 2 && out_spatial.size() == 2);
                valid = (ok_1d || ok_2d)
                    && pool_vec_i32_bounds(kernel, 1)
                    && pool_vec_i32_bounds(stride, 1)
                    && pool_vec_i32_bounds(padding, 0)
                    && pool_spatial_i32_bounds(xv->shape, 2, ndim);
            } else if (mode == 2) {
                const bool ok_1d = (ndim == 3 && out_spatial.size() == 1);
                const bool ok_2d = (ndim == 4 && out_spatial.size() == 2);
                valid = (ok_1d || ok_2d) && pool_spatial_i32_bounds(xv->shape, 2, ndim);
            } else {
                valid = (ndim == 4 && out_spatial.size() == 2)
                    && pool_spatial_i32_bounds(xv->shape, 1, 4);
            }
        }
        if (valid) {
            NanoVector oshape;
            if (mode == 3) {
                oshape.push_back(xv->shape[0]);
                oshape.push_back(out_spatial[0]);
                oshape.push_back(out_spatial[1]);
                oshape.push_back(xv->shape[3]);
            } else {
                oshape.push_back(xv->shape[0]);
                oshape.push_back(xv->shape[1]);
                for (int i = 0; i < (int)out_spatial.size(); ++i) oshape.push_back(out_spatial[i]);
            }
            const int cp = count_include_pad ? 1 : 0;
            if (PyObject* res = run_direct_cuda_single(
                    tgt, oshape, xv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (!out->num) return true;
                        sc.arm_launch();
                        if (mode == 3) {
                            cuda_fast_adaptive_avg_pool2d_nhwc_t(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                                out_spatial[0], out_spatial[1], dt);
                        } else if (mode == 2) {
                            if (ndim == 3) {
                                cuda_fast_adaptive_avg_pool2d_t(
                                    xv->mem_ptr, out->mem_ptr,
                                    xv->shape[0], xv->shape[1], 1, xv->shape[2],
                                    1, out_spatial[0], dt);
                            } else {
                                cuda_fast_adaptive_avg_pool2d_t(
                                    xv->mem_ptr, out->mem_ptr,
                                    xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                                    out_spatial[0], out_spatial[1], dt);
                            }
                        } else if (mode == 0) {
                            if (ndim == 3) {
                                cuda_fast_avg_pool2d_t(
                                    xv->mem_ptr, out->mem_ptr,
                                    xv->shape[0], xv->shape[1], 1, xv->shape[2],
                                    1, out_spatial[0],
                                    1, kernel[0], 1, stride[0], 0, padding[0], cp, dt);
                            } else {
                                cuda_fast_avg_pool2d_t(
                                    xv->mem_ptr, out->mem_ptr,
                                    xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                                    out_spatial[0], out_spatial[1],
                                    kernel[0], kernel[1], stride[0], stride[1],
                                    padding[0], padding[1], cp, dt);
                            }
                        } else {
                            cuda_fast_avg_pool3d_t(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1],
                                xv->shape[2], xv->shape[3], xv->shape[4],
                                out_spatial[0], out_spatial[1], out_spatial[2],
                                kernel[0], kernel[1], kernel[2],
                                stride[0], stride[1], stride[2],
                                padding[0], padding[1], padding[2], cp, dt);
                        }
                        return true;
                    })) {
                return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, int>("fast_avg_pool");
    return wrap_one(ctor(x->grad_input(), kernel, stride, padding, out_spatial, count_include_pad, mode));
}

PyObject* cuda_dispatch_max_pool(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 5 || nargs > 8) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat4);
    if (!x) return nullptr;
    NanoVector kernel, stride, padding, out_spatial;
    bool need_indices = false, is_3d = false, return_single = false;
    if (!parse_nanovec(args[1], kernel) || !parse_nanovec(args[2], stride)
            || !parse_nanovec(args[3], padding) || !parse_nanovec(args[4], out_spatial))
        return nullptr;
    if (nargs >= 6 && !parse_bool(args[5], need_indices)) return nullptr;
    if (nargs >= 7 && !parse_bool(args[6], is_3d)) return nullptr;
    if (nargs >= 8 && !parse_bool(args[7], return_single)) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    DirectExecTarget tgt;
    if (can_direct_exec_cuda(args[0], xv, tgt)) {
        const int dt = pool_float_dtype_id(xv->dtype());
        const int ndim = static_cast<int>(xv->shape.size());
        bool valid = (dt >= 0)
            && pool_vec_i32_bounds(kernel, 1)
            && pool_vec_i32_bounds(stride, 1)
            && pool_vec_i32_bounds(padding, 0)
            && pool_vec_i32_bounds(out_spatial, 0);
        if (valid) {
            if (is_3d) {
                valid = (ndim == 5 && kernel.size() == 3 && stride.size() == 3
                         && padding.size() == 3 && out_spatial.size() == 3
                         && pool_spatial_i32_bounds(xv->shape, 2, 5));
            } else {
                const bool ok_1d = (ndim == 3 && kernel.size() == 1 && stride.size() == 1
                                    && padding.size() == 1 && out_spatial.size() == 1);
                const bool ok_2d = (ndim == 4 && kernel.size() == 2 && stride.size() == 2
                                    && padding.size() == 2 && out_spatial.size() == 2);
                valid = (ok_1d || ok_2d) && pool_spatial_i32_bounds(xv->shape, 2, ndim);
            }
        }
        if (valid) {
            NanoVector oshape;
            oshape.push_back(xv->shape[0]);
            oshape.push_back(xv->shape[1]);
            for (int i = 0; i < (int)out_spatial.size(); ++i) oshape.push_back(out_spatial[i]);
            auto launch_mp = [&](Var* out, int64_t* idx_ptr, DirectExecCudaScope& sc) {
                if (!out->num) return;
                sc.arm_launch();
                if (!is_3d) {
                    if (ndim == 3) {
                        cuda_fast_max_pool2d_t(
                            xv->mem_ptr, out->mem_ptr, idx_ptr,
                            xv->shape[0], xv->shape[1], 1, xv->shape[2], 1, out_spatial[0],
                            1, kernel[0], 1, stride[0], 0, padding[0], dt);
                    } else {
                        cuda_fast_max_pool2d_t(
                            xv->mem_ptr, out->mem_ptr, idx_ptr,
                            xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                            out_spatial[0], out_spatial[1],
                            kernel[0], kernel[1], stride[0], stride[1],
                            padding[0], padding[1], dt);
                    }
                } else {
                    cuda_fast_max_pool3d_t(
                        xv->mem_ptr, out->mem_ptr, idx_ptr,
                        xv->shape[0], xv->shape[1],
                        xv->shape[2], xv->shape[3], xv->shape[4],
                        out_spatial[0], out_spatial[1], out_spatial[2],
                        kernel[0], kernel[1], kernel[2],
                        stride[0], stride[1], stride[2],
                        padding[0], padding[1], padding[2], dt);
                }
            };
            if (return_single && !need_indices) {
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            launch_mp(out, nullptr, sc);
                            return true;
                        })) {
                    return res;
                }
            } else {
                NanoVector shapes[2] = {oshape, need_indices ? oshape : NanoVector(0)};
                NanoString dtypes[2] = {xv->dtype(), ns_int64};
                if (PyObject* res = run_direct_cuda_multi(
                        tgt, 2, shapes, dtypes,
                        [&](vector<VarPtr>& outs, DirectExecCudaScope& sc) -> bool {
                            int64_t* idx_ptr = need_indices
                                ? static_cast<int64_t*>(outs[1]->mem_ptr) : nullptr;
                            launch_mp(outs[0].ptr, idx_ptr, sc);
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif
    static auto ctor = op_constructor<vector<VarPtr>, Var*, NanoVector, NanoVector, NanoVector, NanoVector, bool, bool>("fast_max_pool");
    auto res = ctor(x->grad_input(), kernel, stride, padding, out_spatial, need_indices, is_3d);
    if (return_single && !need_indices) return wrap_one(move(res[0]));
    return wrap_many(move(res));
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

#if defined(IS_CUDA) && !defined(IS_COREX)
inline int pad_dispatch_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_float64) return 5;
    return -1;
}
#endif

inline bool pad_sum_fits_i32(int64 base, int64 a, int64 b) {
    constexpr int64 kMax = std::numeric_limits<int>::max();
    if (base < 0 || a < 0 || b < 0) return false;
    if (base > kMax || a > kMax - base) return false;
    return b <= kMax - (base + a);
}

PyObject* cuda_dispatch_pad4d(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 5 || nargs > 9) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat4 | kDtypeInt32_64);
    if (!x) return nullptr;
    const int ndim = static_cast<int>(x->var->shape.size());
    if (ndim < 3 || ndim > 5) return nullptr;
    int64 pl = 0, pr = 0, pt = 0, pb = 0, pd0 = 0, pd1 = 0;
    int mode = 0;
    double fill_val = 0.0;
    if (!parse_int64(args[1], pl) || !parse_int64(args[2], pr)
            || !parse_int64(args[3], pt) || !parse_int64(args[4], pb))
        return nullptr;
    if (nargs >= 6 && !parse_int(args[5], mode)) return nullptr;
    if (nargs >= 7 && !parse_double(args[6], fill_val)) return nullptr;
    if (nargs >= 8 && !parse_int64(args[7], pd0)) return nullptr;
    if (nargs >= 9 && !parse_int64(args[8], pd1)) return nullptr;
    if (pl < 0 || pr < 0 || pt < 0 || pb < 0 || pd0 < 0 || pd1 < 0) return nullptr;
    if (mode < 0 || mode > 3) return nullptr;
    if (ndim == 3 && (pt != 0 || pb != 0 || pd0 != 0 || pd1 != 0)) return nullptr;
    if (ndim == 4 && (pd0 != 0 || pd1 != 0)) return nullptr;
    const int64 W = x->var->shape[ndim - 1];
    const int64 H = (ndim >= 4) ? x->var->shape[ndim - 2] : 1;
    const int64 D = (ndim == 5) ? x->var->shape[2] : 1;
    if (!pad_sum_fits_i32(W, pl, pr) || !pad_sum_fits_i32(H, pt, pb)
            || !pad_sum_fits_i32(D, pd0, pd1))
        return nullptr;
    if (mode == 1 && (W <= 0 || H <= 0 || D <= 0)) return nullptr;
    if (mode == 2) {
        if (pl >= W || pr >= W) return nullptr;
        if (ndim >= 4 && (pt >= H || pb >= H)) return nullptr;
        if (ndim == 5 && (pd0 >= D || pd1 >= D)) return nullptr;
    } else if (mode == 3) {
        if (W <= 0 || pl > W || pr > W) return nullptr;
        if (ndim >= 4 && (H <= 0 || pt > H || pb > H)) return nullptr;
        if (ndim == 5 && (D <= 0 || pd0 > D || pd1 > D)) return nullptr;
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    DirectExecTarget tgt;
    if (can_direct_exec_cuda(args[0], xv, tgt)) {
        const int dt = pad_dispatch_dtype_id(xv->dtype());
        const int xndim = static_cast<int>(xv->shape.size());
        if (dt >= 0 && xndim == ndim) {
            NanoVector oshape;
            if (xndim == 3) {
                oshape = NanoVector{xv->shape[0], xv->shape[1], xv->shape[2] + pl + pr};
            } else if (xndim == 4) {
                oshape = NanoVector{xv->shape[0], xv->shape[1], xv->shape[2] + pt + pb, xv->shape[3] + pl + pr};
            } else {
                oshape = NanoVector{xv->shape[0], xv->shape[1], xv->shape[2] + pd0 + pd1, xv->shape[3] + pt + pb, xv->shape[4] + pl + pr};
            }
            if (PyObject* res = run_direct_cuda_single(
                    tgt, oshape, xv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (!out->num) return true;
                        sc.arm_launch();
                        if (xndim == 3) {
                            cuda_fast_pad_4d(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], 1, xv->shape[2],
                                pl, pr, 0, 0, mode, fill_val, dt);
                        } else if (xndim == 4) {
                            cuda_fast_pad_4d(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
                                pl, pr, pt, pb, mode, fill_val, dt);
                        } else {
                            cuda_fast_pad_5d(
                                xv->mem_ptr, out->mem_ptr,
                                xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], xv->shape[4],
                                pl, pr, pt, pb, pd0, pd1, mode, fill_val, dt);
                        }
                        return true;
                    })) {
                return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int, double, int64, int64>("fast_pad4d");
    return wrap_one(ctor(x->grad_input(), pl, pr, pt, pb, mode, fill_val, pd0, pd1));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_avg_pool     (BackendId::Cuda, BackendOpSlot::AvgPool,      cuda_dispatch_avg_pool,      "fast_avg_pool",      kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_max_pool     (BackendId::Cuda, BackendOpSlot::MaxPool,      cuda_dispatch_max_pool,      "fast_max_pool",      kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_resize       (BackendId::Cuda, BackendOpSlot::Resize,       cuda_dispatch_resize,        "fast_resize",        kDtypeFloat4);
RegisterBackendOp reg_cuda_grid_sample  (BackendId::Cuda, BackendOpSlot::GridSample,   cuda_dispatch_grid_sample,   "fast_grid_sample",   kDtypeFloat4);
RegisterBackendOp reg_cuda_affine_grid  (BackendId::Cuda, BackendOpSlot::AffineGrid,   cuda_dispatch_affine_grid,   "fast_affine_grid",   kDtypeFloat4);
RegisterBackendOp reg_cuda_pad4d        (BackendId::Cuda, BackendOpSlot::Pad4d,        cuda_dispatch_pad4d,         "fast_pad4d",         kDtypeFloat4 | kDtypeInt32_64, /*allow_amp=*/true);
} // namespace

namespace cuda_dispatch {
void register_vision_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
