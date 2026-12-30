// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the reduce_scan domain.
//
// Single-path architecture: each operator owns ONE BackendOpSlot entry and
// ONE precompiled .cu launcher. Materialized non-grad CUDA inputs execute the
// launcher directly via fast_direct_exec.h; lazy / trainable / captured inputs
// build the corresponding Fast*Op graph node calling the exact same launcher.

#include "ops/dispatch_common.h"
#include "ops/fast_direct_exec.h"
#include "mem/allocator.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/rematerialization_scope.h"

namespace jittor {

DECLARE_FLAG(int, amp_reg);

namespace {

using namespace cuda_dispatch;

static inline int reduce_ext_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

static inline bool reduce_ext_supports_dtype(int kind, int dt) {
    if (dt < 0) return false;
    if (kind <= 4 || kind == 7) return dt <= 2;
    if (kind == 5 || kind == 6 || kind == 8 || kind == 9) return dt <= 4;
    if (kind == 10 || kind == 11) return dt <= 5;
    return false;
}

static inline int arg_reduce_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

static inline int scan_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
// Fuse a lazy int32->int64 cast feeding int64 prod/sum directly into the
// precompiled int32->int64 CUDA reduction kernel without materializing an
// intermediate int64 buffer. Mirrors every callback-free eligibility check in
// fast_direct_exec.h::validate_cuda_vh_callback_free on the underlying source.
static inline bool try_unwrap_i32_to_i64_cast(
    PyObject* arg_obj, Var*& out_src, DirectExecTarget& out_target
) {
    if (!can_direct_exec_cuda_global() || !prepare_direct_exec_cuda()) {
        return false;
    }
    VarHolder* vh = nullptr;
    if (!cuda_direct_detail::py_var_holder_precheck(arg_obj, vh) || !vh || !vh->var) {
        return false;
    }
    Var* v = vh->var;
    if (v->dtype() != ns_int64 || v->is_finished() || v->mem_ptr
            || !cuda_direct_detail::var_targets_cuda_direct(v)
            || v->is_meta || v->borrowed_storage || v->is_sharing()
            || v->capture_owners != 0 || v->flags.get(NodeFlags::_fetch)
            || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_is_swapped)
            || v->flag(VarFlags::_kept)
            || v->flag(VarFlags::_host_resident)
            || v->flag(VarFlags::_graph_freed)
            || v->flag(VarFlags::_capture_dynamic_input)
            || v->flag(VarFlags::_first_order_only)
            || v->has_dynamic_shape() || v->has_unresolved_storage_layout()
            || v->grad_hook != nullptr || !v->_outputs.empty()
            || v->_inputs.size() != 1 || v->_inputs.front().is_control()) {
        return false;
    }
    Op* op = v->input();
    if (!op || op->rematerialization_owner || !op->is_op(op_ids::unary())
            || op->ns != ns_cast || op->inputs().size() != 1
            || op->_inputs.front().is_control()) {
        return false;
    }
    Var* src = op->input(0);
    if (!src || src->dtype() != ns_int32 || src->shape != v->shape
            || !cuda_direct_detail::var_targets_cuda_direct(src)
            || src->is_meta || src->borrowed_storage
            || !src->is_finished() || src->input() != nullptr || src->is_sharing()
            || src->flag(VarFlags::_execution_failed)
            || src->flag(VarFlags::_is_swapped)
            || src->flag(VarFlags::_kept)
            || src->flag(VarFlags::_host_resident)
            || src->flag(VarFlags::_graph_freed)
            || src->flag(VarFlags::_capture_dynamic_input)
            || src->flag(VarFlags::_first_order_only)
            || src->capture_owners != 0 || src->flags.get(NodeFlags::_fetch)
            || src->grad_hook != nullptr
            || src->has_dynamic_shape() || src->has_unresolved_storage_layout()
            || src->num <= 0 || (src->size == 0) != (src->num == 0)
            || !src->is_contiguous() || !src->mem_ptr
            || !src->allocator || !src->allocator->is_cuda()) {
        return false;
    }
    const int dev = src->device_id;
    if (dev < 0 || dev >= 64 || dev >= get_device_count()
            || src->allocator->device() != dev) {
        return false;
    }
    if (src->placement.explicit_backend && src->placement.device.index != dev) {
        return false;
    }
    if (v->placement.explicit_backend && v->placement.device.index != dev) {
        return false;
    }
    if (!cuda_direct_detail::finalize_direct_target(
            dev, src->placement.explicit_backend || v->placement.explicit_backend,
            out_target)) {
        return false;
    }
    out_target.stop_grad_output = true;
    out_src = src;
    return true;
}
#endif

PyObject* cuda_dispatch_reduce_ext(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 5) return nullptr;
    int kind = 0;
    double param = 0.0;
    bool keepdims = false;
    bool direct_only_mode = (nargs == 5);
    bool full_reduce = false;
    int explicit_last_dim = -1;
    if (!parse_int(args[1], kind)) return nullptr;
    if (kind < 0 || kind > 11) return nullptr;
    if (nargs >= 3 && !parse_double(args[2], param)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], keepdims)) return nullptr;
    if (direct_only_mode) {
        if (kind != 6 && kind != 7) return nullptr;
        if (PyBool_Check(args[4])) {
            full_reduce = (args[4] == Py_True);
        } else if (PyLong_CheckExact(args[4])) {
            int parsed_dim = -1;
            if (!parse_int(args[4], parsed_dim) || parsed_dim < 0) return nullptr;
            full_reduce = false;
            explicit_last_dim = parsed_dim;
        } else {
            return nullptr;
        }
        if (runtime_flag_cuda_kernel_math() != "strict") return nullptr;
    }

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = direct_only_mode;
        int eff_dt = -1;
        float eff_param = static_cast<float>(param);
        bool direct_ok = can_direct_exec_cuda(args[0], xv, tgt, opts);
        if (direct_ok) {
            eff_dt = reduce_ext_dtype_id(xv->dtype());
            direct_ok = direct_only_mode
                ? (eff_dt >= 0 && eff_dt <= 2)
                : reduce_ext_supports_dtype(kind, eff_dt);
        } else if (!direct_only_mode && (kind == 5 || kind == 6)) {
            if (try_unwrap_i32_to_i64_cast(args[0], xv, tgt)) {
                eff_dt = reduce_ext_dtype_id(xv->dtype());
                eff_param = 1.0f;
                direct_ok = (eff_dt == 3) && reduce_ext_supports_dtype(kind, eff_dt);
            }
        }
        if (direct_ok && xv->shape.size() >= 1) {
            const int ndim = static_cast<int>(xv->shape.size());
            if (explicit_last_dim >= 0 && explicit_last_dim != ndim - 1) {
                return nullptr;
            }
            const int64_t width = full_reduce ? xv->num : xv->shape[ndim - 1];
            if (width > 0 && xv->num > 0) {
                const int64_t rows = full_reduce ? 1 : (xv->num / width);
                NanoVector oshape;
                bool is_scalar = false;
                if (kind == 4) {
                    oshape = xv->shape;
                } else if (full_reduce) {
                    if (keepdims) {
                        for (int i = 0; i < ndim; ++i) oshape.push_back(1);
                    }
                    is_scalar = (oshape.size() == 0);
                } else {
                    for (int i = 0; i < ndim - 1; ++i) oshape.push_back(xv->shape[i]);
                    if (keepdims) oshape.push_back(1);
                    is_scalar = (oshape.size() == 0);
                }
                NanoString out_dt = (kind == 10 || kind == 11)
                    ? ns_bool
                    : (((kind == 5 || kind == 6) && eff_dt == 3 && eff_param > 0.5f)
                        ? ns_int64 : xv->dtype());
                if (kind == 10 || kind == 11 || eff_dt >= 3) {
                    tgt.stop_grad_output = true;
                }
                if (PyObject* res = run_direct_cuda_single(
                        tgt, oshape, out_dt,
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            switch (kind) {
                                case 0:
                                case 1:
                                    cuda_fast_var_std_welford_typed(
                                        xv->mem_ptr, out->mem_ptr, rows, width, param,
                                        kind == 1 ? 1 : 0, eff_dt);
                                    return true;
                                case 2:
                                    cuda_fast_norm_p2_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, eff_dt);
                                    return true;
                                case 3:
                                    cuda_fast_reduce_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, 4, eff_dt, 0);
                                    return true;
                                case 4:
                                    cuda_fast_normalize_p2_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, eff_param, eff_dt);
                                    return true;
                                case 5:
                                    if (eff_dt == 0) {
                                        cuda_fast_prod_lastdim_f32(
                                            static_cast<const float*>(xv->mem_ptr),
                                            static_cast<float*>(out->mem_ptr), rows, width);
                                    } else if (eff_dt <= 2) {
                                        cuda_fast_prod_lastdim_16f(
                                            xv->mem_ptr, out->mem_ptr, rows, width,
                                            eff_dt == 2 ? 1 : 0);
                                    } else {
                                        int mode = (eff_dt == 4) ? 1 : (eff_param > 0.5f ? 2 : 0);
                                        cuda_fast_prod_lastdim_int(
                                            xv->mem_ptr, out->mem_ptr, rows, width, mode);
                                    }
                                    return true;
                                case 6:
                                    if (rows == 1 && width > 4096 && eff_dt <= 2) {
                                        const size_t sbytes = cuda_fast_reduce_full_scratch_bytes(width);
                                        if (sbytes > 0) {
                                            Allocator* alloc = get_allocator(
                                                Device{BackendId::Cuda, sc.device_id()}, false);
                                            Allocation scratch(alloc, sbytes);
                                            cuda_fast_reduce_full_fp(
                                                xv->mem_ptr, out->mem_ptr, scratch.ptr,
                                                width, 0, eff_dt, 0);
                                        } else {
                                            cuda_fast_reduce_full_fp(
                                                xv->mem_ptr, out->mem_ptr, nullptr,
                                                width, 0, eff_dt, 0);
                                        }
                                    } else {
                                        cuda_fast_reduce_lastdim(
                                            xv->mem_ptr, out->mem_ptr, rows, width, 0, eff_dt,
                                            (eff_dt == 3 && eff_param > 0.5f) ? 1 : 0);
                                    }
                                    return true;
                                case 7:
                                    if (rows == 1 && width > 4096 && eff_dt <= 2) {
                                        const size_t sbytes = cuda_fast_reduce_full_scratch_bytes(width);
                                        if (sbytes > 0) {
                                            Allocator* alloc = get_allocator(
                                                Device{BackendId::Cuda, sc.device_id()}, false);
                                            Allocation scratch(alloc, sbytes);
                                            cuda_fast_reduce_full_fp(
                                                xv->mem_ptr, out->mem_ptr, scratch.ptr,
                                                width, 1, eff_dt, 0);
                                        } else {
                                            cuda_fast_reduce_full_fp(
                                                xv->mem_ptr, out->mem_ptr, nullptr,
                                                width, 1, eff_dt, 0);
                                        }
                                    } else {
                                        cuda_fast_reduce_lastdim(
                                            xv->mem_ptr, out->mem_ptr, rows, width, 1, eff_dt, 0);
                                    }
                                    return true;
                                case 8:
                                    cuda_fast_reduce_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, 2, eff_dt, 0);
                                    return true;
                                case 9:
                                    cuda_fast_reduce_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, 3, eff_dt, 0);
                                    return true;
                                case 10:
                                    cuda_fast_reduce_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, 5, eff_dt, 0);
                                    return true;
                                case 11:
                                    cuda_fast_reduce_lastdim(
                                        xv->mem_ptr, out->mem_ptr, rows, width, 6, eff_dt, 0);
                                    return true;
                                default:
                                    return false;
                            }
                        },
                        is_scalar)) {
                    return res;
                }
            }
        }
    }
#endif

    if (direct_only_mode) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    if (!x || x->var->shape.size() < 1 || x->var->shape[x->var->shape.size() - 1] <= 0)
        return nullptr;
    int dt = reduce_ext_dtype_id(x->var->dtype());
    if (!reduce_ext_supports_dtype(kind, dt)) return nullptr;
    static auto ctor = op_constructor<VarPtr, Var*, int, float64, bool>("fast_reduce_ext");
    return wrap_one(ctor(x->grad_input(), kind, param, keepdims));
}

PyObject* cuda_dispatch_arg_reduce(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3 | kDtypeInt32_64);
    if (!x) return nullptr;
    bool is_min = false, keepdims = false;
    if (nargs >= 2 && !parse_bool(args[1], is_min)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], keepdims)) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts) && xv->shape.size() >= 1) {
            const int ndim = static_cast<int>(xv->shape.size());
            const int64_t width = xv->shape[ndim - 1];
            const int dt = arg_reduce_dtype_id(xv->dtype());
            if (width > 0 && xv->num > 0 && dt >= 0) {
                const int64_t rows = xv->num / width;
                NanoVector oshape;
                for (int i = 0; i < ndim - 1; ++i) oshape.push_back(xv->shape[i]);
                if (keepdims) oshape.push_back(1);
                const bool is_scalar = (oshape.size() == 0);
                if (dt >= 3) tgt.stop_grad_output = true;
                const NanoVector shapes[2] = {oshape, oshape};
                const NanoString dtypes[2] = {xv->dtype(), ns_int64};
                const bool scalars[2] = {is_scalar, is_scalar};
                if (PyObject* res = run_direct_cuda_multi(
                        tgt, 2, shapes, dtypes,
                        [&](vector<VarPtr>& outs, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            if (dt == 0) {
                                cuda_fast_arg_reduce_lastdim_f32(
                                    static_cast<const float*>(xv->mem_ptr),
                                    static_cast<float*>(outs[0]->mem_ptr),
                                    static_cast<int64_t*>(outs[1]->mem_ptr),
                                    rows, width, is_min ? 1 : 0);
                            } else if (dt <= 2) {
                                cuda_fast_arg_reduce_lastdim_16f(
                                    xv->mem_ptr, outs[0]->mem_ptr,
                                    static_cast<int64_t*>(outs[1]->mem_ptr),
                                    rows, width, is_min ? 1 : 0, dt == 2 ? 1 : 0);
                            } else {
                                cuda_fast_arg_reduce_lastdim_int(
                                    xv->mem_ptr, outs[0]->mem_ptr,
                                    static_cast<int64_t*>(outs[1]->mem_ptr),
                                    rows, width, is_min ? 1 : 0, dt == 4 ? 1 : 0);
                            }
                            return true;
                        },
                        scalars)) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<vector<VarPtr>, Var*, bool, bool>("fast_arg_reduce");
    return wrap_many(ctor(x->grad_input(), is_min, keepdims));
}

PyObject* cuda_dispatch_scan(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_prod = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_prod)) return nullptr;
    if (!is_prod && amp_reg != 0) return nullptr;
    // A warp carries its rounded prefix from tile to tile. Let the
    // device-wide CUB scan handle long single-row sums in both directions.
    const auto& shape = x->var->shape;
    int axis = dim < 0 ? dim + static_cast<int>(shape.size()) : dim;
    if (!is_prod && x->var->dtype() == ns_float32 && axis >= 0
            && axis < static_cast<int>(shape.size())
            && shape[axis] >= 32768 && x->var->num == shape[axis])
        return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (amp_reg == 0 && can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int ndim = static_cast<int>(xv->shape.size());
            const int d = dim < 0 ? dim + ndim : dim;
            const int dt = scan_dtype_id(xv->dtype());
            if (d >= 0 && d < ndim && xv->num > 0 && dt >= 0) {
                int64_t outer = 1;
                for (int i = 0; i < d; ++i) outer *= xv->shape[i];
                const int64_t dim_size = xv->shape[d];
                int64_t inner = 1;
                for (int i = d + 1; i < ndim; ++i) inner *= xv->shape[i];
                if (PyObject* res = run_direct_cuda_single(
                        tgt, xv->shape, xv->dtype(),
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            if (dt == 0) {
                                cuda_fast_scan_f32(
                                    static_cast<const float*>(xv->mem_ptr),
                                    static_cast<float*>(out->mem_ptr),
                                    outer, dim_size, inner, is_prod ? 1 : 0);
                            } else {
                                cuda_fast_scan_16f(
                                    xv->mem_ptr, out->mem_ptr,
                                    outer, dim_size, inner,
                                    is_prod ? 1 : 0, dt == 2 ? 1 : 0);
                            }
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<VarPtr, Var*, int, bool>("fast_scan");
    return wrap_one(ctor(x->grad_input(), dim, is_prod));
}

PyObject* cuda_dispatch_cumminmax(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x) return nullptr;
    int dim = -1;
    bool is_min = false;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;
    if (nargs >= 3 && !parse_bool(args[2], is_min)) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int ndim = static_cast<int>(xv->shape.size());
            const int d = dim < 0 ? dim + ndim : dim;
            const int dt = scan_dtype_id(xv->dtype());
            if (d >= 0 && d < ndim && xv->num > 0 && dt >= 0) {
                int64_t outer = 1;
                for (int i = 0; i < d; ++i) outer *= xv->shape[i];
                const int64_t dim_size = xv->shape[d];
                int64_t inner = 1;
                for (int i = d + 1; i < ndim; ++i) inner *= xv->shape[i];
                const NanoVector shapes[2] = {xv->shape, xv->shape};
                const NanoString dtypes[2] = {xv->dtype(), ns_int64};
                if (PyObject* res = run_direct_cuda_multi(
                        tgt, 2, shapes, dtypes,
                        [&](vector<VarPtr>& outs, DirectExecCudaScope& sc) -> bool {
                            sc.arm_launch();
                            if (dt == 0) {
                                cuda_fast_cumminmax_f32(
                                    static_cast<const float*>(xv->mem_ptr),
                                    static_cast<float*>(outs[0]->mem_ptr),
                                    static_cast<int64_t*>(outs[1]->mem_ptr),
                                    outer, dim_size, inner, is_min ? 1 : 0);
                            } else {
                                cuda_fast_cumminmax_16f(
                                    xv->mem_ptr, outs[0]->mem_ptr,
                                    static_cast<int64_t*>(outs[1]->mem_ptr),
                                    outer, dim_size, inner,
                                    is_min ? 1 : 0, dt == 2 ? 1 : 0);
                            }
                            return true;
                        })) {
                    return res;
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<vector<VarPtr>, Var*, int, bool>("fast_cumminmax");
    return wrap_many(ctor(x->grad_input(), dim, is_min));
}

PyObject* cuda_dispatch_count_nonzero(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6);
    if (!x) return nullptr;
    int dim = -1000;
    if (nargs >= 2 && !parse_int(args[1], dim)) return nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.require_zero_offset = false;
        opts.check_autograd = false;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int dt = reduce_ext_dtype_id(xv->dtype());
            if (dt >= 0 && xv->num > 0) {
                tgt.stop_grad_output = true;
                if (dim == -1000) {
                    if (PyObject* res = run_direct_cuda_single(
                            tgt, NanoVector(), ns_int64,
                            [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                sc.arm_launch();
                                cuda_fast_count_nonzero(
                                    xv->mem_ptr, static_cast<int64_t*>(out->mem_ptr),
                                    xv->num, dt);
                                return true;
                            },
                            /*is_scalar=*/true)) {
                        return res;
                    }
                } else {
                    const int ndim = static_cast<int>(xv->shape.size());
                    const int d = dim < 0 ? dim + ndim : dim;
                    if (d >= 0 && d < ndim) {
                        NanoVector oshape;
                        for (int i = 0; i < ndim; ++i)
                            if (i != d) oshape.push_back(xv->shape[i]);
                        const bool is_scalar = (oshape.size() == 0);
                        int64_t outer = 1;
                        for (int i = 0; i < d; ++i) outer *= xv->shape[i];
                        const int64_t dim_sz = xv->shape[d];
                        int64_t inner = 1;
                        for (int i = d + 1; i < ndim; ++i) inner *= xv->shape[i];
                        if (PyObject* res = run_direct_cuda_single(
                                tgt, oshape, ns_int64,
                                [&](Var* out, DirectExecCudaScope& sc) -> bool {
                                    sc.arm_launch();
                                    cuda_fast_count_nonzero_dim(
                                        xv->mem_ptr, static_cast<int64_t*>(out->mem_ptr),
                                        outer, dim_sz, inner, dt);
                                    return true;
                                },
                                is_scalar)) {
                            return res;
                        }
                    }
                }
            }
        }
    }
#endif

    static auto ctor = op_constructor<VarPtr, Var*, int>("fast_count_nonzero");
    return wrap_one(ctor(x->grad_input(), dim));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_reduce_ext   (BackendId::Cuda, BackendOpSlot::ReduceExt,    cuda_dispatch_reduce_ext,    "fast_reduce_ext",    kDtypeBasic6);
RegisterBackendOp reg_cuda_arg_reduce   (BackendId::Cuda, BackendOpSlot::ArgReduce,    cuda_dispatch_arg_reduce,    "fast_arg_reduce",    kDtypeFloat3 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_scan         (BackendId::Cuda, BackendOpSlot::Scan,         cuda_dispatch_scan,          "fast_scan",          kDtypeFloat3, /*allow_amp=*/true);
RegisterBackendOp reg_cuda_cumminmax    (BackendId::Cuda, BackendOpSlot::Cumminmax,    cuda_dispatch_cumminmax,     "fast_cumminmax",     kDtypeFloat3);
RegisterBackendOp reg_cuda_count_nonzero(BackendId::Cuda, BackendOpSlot::CountNonzero, cuda_dispatch_count_nonzero, "fast_count_nonzero", kDtypeBasic6, /*allow_amp=*/true);
} // namespace

namespace cuda_dispatch {
void register_reduce_scan_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
