// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the elementwise domain.
//
// Single-path architecture: each operator owns ONE BackendOpSlot entry and
// ONE precompiled .cu launcher. Materialized non-grad CUDA inputs execute the
// launcher directly via fast_direct_exec.h; lazy / trainable / captured inputs
// build the corresponding Fast*Op graph node calling the exact same launcher.

#include "ops/dispatch_common.h"
#include "ops/fast_direct_exec.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

static constexpr int kFastUnaryKernelFlagsMask = 0x3;

static inline int ew_float_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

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

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int dt = ew_float_dtype_id(xv->dtype());
            if (dt >= 0 && xv->num > 0) {
                const float fp0 = static_cast<float>(p0);
                const float fp1 = static_cast<float>(p1);
                const int kflags = flags_arg & kFastUnaryKernelFlagsMask;
                if (PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            if (dt == 0) {
                                cuda_fast_unary_f32(
                                    static_cast<FastUnaryOp>(op_code),
                                    static_cast<const float*>(xv->mem_ptr),
                                    static_cast<float*>(out->mem_ptr),
                                    out->num, fp0, fp1, kflags);
                            } else {
                                cuda_fast_unary_16f(
                                    static_cast<FastUnaryOp>(op_code),
                                    xv->mem_ptr, out->mem_ptr,
                                    out->num, fp0, fp1, kflags, dt == 2 ? 1 : 0);
                            }
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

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

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        Var* yv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], args[1], xv, yv, tgt, opts)
                && xv->dtype() == yv->dtype() && xv->shape == yv->shape) {
            const int dt = ew_float_dtype_id(xv->dtype());
            if (dt >= 0 && xv->num > 0) {
                if (PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            if (dt == 0) {
                                cuda_fast_binary_f32(
                                    static_cast<FastBinaryOp>(op_code),
                                    static_cast<const float*>(xv->mem_ptr),
                                    static_cast<const float*>(yv->mem_ptr),
                                    static_cast<float*>(out->mem_ptr),
                                    out->num);
                            } else {
                                cuda_fast_binary_16f(
                                    static_cast<FastBinaryOp>(op_code),
                                    xv->mem_ptr, yv->mem_ptr, out->mem_ptr,
                                    out->num, dt == 2 ? 1 : 0);
                            }
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_binary_ext");
    return wrap_one(ctor(x->grad_input(), y->grad_input(), op_code));
}

PyObject* cuda_dispatch_silu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs == 1) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
        if (!x) return nullptr;
        if (can_fuse_lazy_unary_input(x->var, silu_decomposed_ops(x->var->dtype())))
            return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        {
            Var* xv = nullptr;
            DirectExecTarget tgt;
            DirectExecOptions opts;
            opts.require_zero_offset = false;
            if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
                const int dt = ew_float_dtype_id(xv->dtype());
                if (dt >= 0 && xv->num > 0) {
                    if (xv->is_stop_grad()) tgt.stop_grad_output = true;
                    if (PyObject* res = run_direct_cuda_single(
                            tgt, xv->shape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                sc.arm_launch();
                                cuda_fast_silu(xv->mem_ptr, out->mem_ptr, out->num, dt);
                                return true;
                            })) {
                        return res;
                    }
                }
            }
        }
#endif

        static auto ctor = op_constructor<VarPtr, Var*>("fast_silu");
        return wrap_one(ctor(x->grad_input()));
    }
    if (nargs == 2) {
        VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
        VarHolder* y = check_cuda_vh(args[1], kDtypeFloat3);
        if (!x || !y || x->var->dtype() != y->var->dtype() || !same_cuda_device(x->var, y->var))
            return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        {
            Var* xv = nullptr;
            Var* yv = nullptr;
            DirectExecTarget tgt;
            DirectExecOptions opts;
            opts.require_zero_offset = false;
            if (can_direct_exec_cuda(args[0], args[1], xv, yv, tgt, opts)
                    && xv->dtype() == yv->dtype() && xv->shape == yv->shape) {
                const int dt = ew_float_dtype_id(xv->dtype());
                if (dt >= 0 && xv->num > 0) {
                    if (xv->is_stop_grad() && yv->is_stop_grad()) {
                        tgt.stop_grad_output = true;
                    }
                    if (PyObject* res = run_direct_cuda_single(
                            tgt, xv->shape, xv->dtype(),
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                sc.arm_launch();
                                cuda_fast_silu_mul(
                                    xv->mem_ptr, yv->mem_ptr, out->mem_ptr, out->num, dt);
                                return true;
                            })) {
                        return res;
                    }
                }
            }
        }
#endif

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

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int xndim = static_cast<int>(xv->shape.size());
            const int xd = dim < 0 ? dim + xndim : dim;
            const int dt = ew_float_dtype_id(xv->dtype());
            if (xd >= 0 && xd < xndim && (xv->shape[xd] % 2) == 0 && xv->num > 0 && dt >= 0) {
                const int64_t half = xv->shape[xd] / 2;
                NanoVector oshape;
                for (int i = 0; i < xndim; ++i) {
                    oshape.push_back(i == xd ? half : xv->shape[i]);
                }
                int64_t outer = 1;
                for (int i = 0; i < xd; ++i) outer *= xv->shape[i];
                int64_t inner = 1;
                for (int i = xd + 1; i < xndim; ++i) inner *= xv->shape[i];
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            cuda_fast_glu(xv->mem_ptr, out->mem_ptr, outer, half, inner, dt);
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<VarPtr, Var*, int>("fast_glu");
    return wrap_one(ctor(x->grad_input(), d));
}

PyObject* cuda_dispatch_prelu(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    VarHolder* w = check_cuda_vh(args[1], kDtypeFloat3);
    if (!x || !w || x->var->dtype() != w->var->dtype() || !same_cuda_device(x->var, w->var))
        return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        Var* wv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], args[1], xv, wv, tgt, opts)
                && xv->dtype() == wv->dtype() && wv->shape.size() <= 1) {
            const int dt = ew_float_dtype_id(xv->dtype());
            const int64_t wnum = wv->num;
            const bool shape_ok = (wnum == 1)
                || (xv->shape.size() >= 2 && xv->shape[1] == wnum);
            if (dt >= 0 && xv->num > 0 && shape_ok) {
                const int per_channel = (wnum > 1) ? 1 : 0;
                const int64_t C = per_channel ? xv->shape[1] : 1;
                int64_t inner = 1;
                if (per_channel) {
                    for (size_t i = 2; i < xv->shape.size(); ++i) inner *= xv->shape[i];
                }
                if (PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            cuda_fast_prelu(
                                xv->mem_ptr, wv->mem_ptr, out->mem_ptr,
                                out->num, C, inner, per_channel, dt);
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_prelu");
    return wrap_one(ctor(x->grad_input(), w->grad_input()));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_unary_ext    (BackendId::Cuda, BackendOpSlot::UnaryExt,     cuda_dispatch_unary_ext,     "fast_unary_ext",     kDtypeFloat3);
RegisterBackendOp reg_cuda_binary_ext   (BackendId::Cuda, BackendOpSlot::BinaryExt,    cuda_dispatch_binary_ext,    "fast_binary_ext",    kDtypeFloat3);
RegisterBackendOp reg_cuda_silu         (BackendId::Cuda, BackendOpSlot::Silu,         cuda_dispatch_silu,          "fast_silu",          kDtypeFloat3);
RegisterBackendOp reg_cuda_glu          (BackendId::Cuda, BackendOpSlot::Glu,          cuda_dispatch_glu,           "fast_glu",           kDtypeFloat3);
RegisterBackendOp reg_cuda_prelu        (BackendId::Cuda, BackendOpSlot::Prelu,        cuda_dispatch_prelu,         "fast_prelu",         kDtypeFloat3);
} // namespace

namespace cuda_dispatch {
void register_elementwise_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
