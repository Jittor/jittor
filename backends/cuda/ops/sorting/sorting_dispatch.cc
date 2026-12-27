// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA BackendOpSlot dispatcher registrations for the sorting domain.

#include <limits>
#include "ops/dispatch_common.h"
#include "ops/fast_direct_exec.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {

namespace {

using namespace cuda_dispatch;

constexpr int64 kCubMaxElements = std::numeric_limits<int32_t>::max();
constexpr int kCubMaxDevices = 16;

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline int direct_order_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static inline int direct_searchsorted_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

static inline int direct_nonzero_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

static inline int direct_unique_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}
#endif

static inline bool cub_limits_supported(const Var* v) {
    if (!v) return false;
    const int dev = v->device_id >= 0 ? v->device_id : current_device();
    if (dev < 0 || dev >= kCubMaxDevices) return false;
    if (!v->has_dynamic_shape() && v->num > kCubMaxElements) return false;
    return true;
}

PyObject* cuda_dispatch_order(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 4 || nargs > 5) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat3);
    if (!x || x->var->shape.size() < 1) return nullptr;
    int64 width = x->var->shape[x->var->shape.size() - 1];
    if (width <= 0 || width > 2048) return nullptr;
    int64 k = 0;
    bool largest = true, keepdim = false;
    int mode = 0;
    if (!parse_int64(args[1], k)) return nullptr;
    if (!parse_bool(args[2], largest)) return nullptr;
    if (!parse_int(args[3], mode)) return nullptr;
    if (nargs >= 5 && !parse_bool(args[4], keepdim)) return nullptr;
    if (mode < 0 || mode > 4) return nullptr;
    if (mode == 0 && (k < 0 || k > width)) return nullptr;
    if (mode == 1 && (k < 1 || k > width)) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int dt = direct_order_dtype_id(xv->dtype());
            const int ndim = static_cast<int>(xv->shape.size());
            if (dt >= 0 && ndim >= 1) {
                const int64_t xwidth = xv->shape[ndim - 1];
                if (xwidth > 0 && xwidth <= 2048
                        && (mode != 0 || (k >= 0 && k <= xwidth))
                        && (mode != 1 || (k >= 1 && k <= xwidth))) {
                    NanoVector oshape;
                    for (int i = 0; i < ndim - 1; ++i) oshape.push_back(xv->shape[i]);
                    NanoVector shapes[2];
                    const NanoString dtypes[2] = {xv->dtype(), ns_int64};
                    if (mode == 0) {
                        oshape.push_back(k);
                        shapes[0] = oshape;
                        shapes[1] = oshape;
                    } else if (mode == 1 || mode == 2) {
                        if (keepdim) oshape.push_back(1);
                        if (oshape.size() == 0) oshape.push_back(1);
                        shapes[0] = oshape;
                        shapes[1] = oshape;
                    } else if (mode == 3) {
                        shapes[0] = xv->shape;
                        shapes[1] = xv->shape;
                    } else {
                        shapes[0] = NanoVector(0);
                        shapes[1] = xv->shape;
                    }
                    PyObject* res = run_direct_cuda_multi(
                        tgt, 2, shapes, dtypes,
                        [&](vector<VarPtr>& outs, DirectExecCudaScope& sc) -> bool {
                            if (outs[1]->num > 0) {
                                int64_t rows = xv->num / xwidth;
                                if (rows > 0) {
                                    void* val_ptr = (mode == 4) ? nullptr : outs[0]->mem_ptr;
                                    sc.arm_launch();
                                    cuda_fast_topk_select_lastdim(
                                        xv->mem_ptr, val_ptr,
                                        static_cast<int64_t*>(outs[1]->mem_ptr),
                                        rows, xwidth, k, largest ? 1 : 0, mode, dt);
                                }
                            }
                            return true;
                        });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
    }
#endif
    static auto ctor = op_constructor<vector<VarPtr>, Var*, int64, bool, int, bool>("fast_order");
    return wrap_many(ctor(x->grad_input(), k, largest, mode, keepdim));
}

PyObject* cuda_dispatch_unique(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeFloat32 | kDtypeInt32_64, /*allow_dynamic_shape=*/true);
    if (!x || !cub_limits_supported(x->var)) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int dt = direct_unique_dtype_id(xv->dtype());
            const int64 n = xv->num;
            if (dt >= 0 && n <= kCubMaxElements && tgt.dev_id >= 0 && tgt.dev_id < kCubMaxDevices) {
                tgt.stop_grad_output = true;
                PyObject* res = run_direct_cuda_single(
                    tgt, NanoVector(n), xv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (n <= 0) {
                            out->set_shape({0});
                            return true;
                        }
                        sc.arm_launch();
                        int64_t nnz = cuda_fast_unique_1d(
                            sc.device_id(), xv->mem_ptr, out->mem_ptr, n, dt);
                        CHECK(nnz >= 0) << "cuda_fast_unique_1d failed";
                        out->set_shape({nnz});
                        return true;
                    });
                if (res || PyErr_Occurred()) return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*>("fast_unique");
    return wrap_one(ctor(x->grad_input()));
}

PyObject* cuda_dispatch_nonzero(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeBasic6, /*allow_dynamic_shape=*/true);
    if (!x || !cub_limits_supported(x->var)) return nullptr;
    const int x_ndim = static_cast<int>(x->var->shape.size());
    if (x_ndim < 1 || x_ndim > 8) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], xv, tgt, opts)) {
            const int ndim = static_cast<int>(xv->shape.size());
            const int dt = direct_nonzero_dtype_id(xv->dtype());
            const int64 n = xv->num;
            if (ndim >= 1 && ndim <= 8 && dt >= 0
                    && n <= kCubMaxElements && tgt.dev_id >= 0 && tgt.dev_id < kCubMaxDevices) {
                tgt.stop_grad_output = true;
                PyObject* res = run_direct_cuda_single(
                    tgt, NanoVector(n, static_cast<int64>(ndim)), ns_int64,
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (n <= 0) {
                            out->set_shape({0, static_cast<int64>(ndim)});
                            return true;
                        }
                        int64_t dims[8] = {};
                        for (int i = 0; i < ndim; ++i) dims[i] = xv->shape[i];
                        sc.arm_launch();
                        int64_t nnz = cuda_fast_nonzero(
                            sc.device_id(), xv->mem_ptr,
                            static_cast<int64_t*>(out->mem_ptr),
                            ndim, dims, n, dt);
                        CHECK(nnz >= 0) << "cuda_fast_nonzero failed";
                        out->set_shape({nnz, static_cast<int64>(ndim)});
                        return true;
                    });
                if (res || PyErr_Occurred()) return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*>("fast_nonzero");
    return wrap_one(ctor(x->grad_input()));
}

PyObject* cuda_dispatch_masked_select(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) return nullptr;
    VarHolder* x = check_cuda_vh(args[0], kDtypeAll);
    VarHolder* m = check_cuda_vh(args[1], kDtypeBool);
    if (!x || !m || !dsize_1_2_4_8(x->var)
            || !cub_limits_supported(x->var)
            || x->var->has_dynamic_shape() || m->var->has_dynamic_shape()
            || x->var->shape != m->var->shape
            || !same_cuda_device(x->var, m->var))
        return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* xv = nullptr;
        Var* mv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], args[1], xv, mv, tgt, opts)) {
            const int64 n = xv->num;
            if (xv->shape == mv->shape && dsize_1_2_4_8(xv) && mv->dtype() == ns_bool
                    && n <= kCubMaxElements && tgt.dev_id >= 0 && tgt.dev_id < kCubMaxDevices) {
                const int eb = static_cast<int>(xv->dsize());
                PyObject* res = run_direct_cuda_single(
                    tgt, NanoVector(n), xv->dtype(),
                    [&](Var* out, DirectExecCudaScope& sc) -> bool {
                        if (n <= 0) {
                            out->set_shape({0});
                            return true;
                        }
                        sc.arm_launch();
                        int64_t nnz = cuda_fast_masked_select_flat(
                            sc.device_id(), xv->mem_ptr,
                            static_cast<const uint8_t*>(mv->mem_ptr),
                            out->mem_ptr, n, eb);
                        CHECK(nnz >= 0) << "cuda_fast_masked_select_flat failed";
                        out->set_shape({nnz});
                        return true;
                    });
                if (res || PyErr_Occurred()) return res;
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_masked_select");
    return wrap_one(ctor(x->grad_input(), m->grad_input()));
}

PyObject* cuda_dispatch_searchsorted(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 4) return nullptr;
    constexpr uint32_t kMask = kDtypeFloat3 | kDtypeInt32_64;
    VarHolder* s = check_cuda_vh(args[0], kMask);
    VarHolder* v = check_cuda_vh(args[1], kMask);
    if (!s || !v || s->var->dtype() != v->var->dtype() || !same_cuda_device(s->var, v->var))
        return nullptr;
    bool right = false, out_i32 = false;
    if (nargs >= 3 && !parse_bool(args[2], right)) return nullptr;
    if (nargs >= 4 && !parse_bool(args[3], out_i32)) return nullptr;
    const int s_rank = static_cast<int>(s->var->shape.size());
    const int v_rank = static_cast<int>(v->var->shape.size());
    if (s_rank < 1) return nullptr;
    if (out_i32 && s->var->shape[s_rank - 1] > kCubMaxElements) return nullptr;
    if (s_rank > 1) {
        if (v_rank != s_rank) return nullptr;
        for (int i = 0; i < s_rank - 1; ++i) {
            if (s->var->shape[i] != v->var->shape[i]) return nullptr;
        }
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    {
        Var* sv = nullptr;
        Var* vv = nullptr;
        DirectExecTarget tgt;
        DirectExecOptions opts;
        opts.allow_empty = true;
        if (can_direct_exec_cuda(args[0], args[1], sv, vv, tgt, opts)) {
            const int dt = direct_searchsorted_dtype_id(sv->dtype());
            const int s_nd = static_cast<int>(sv->shape.size());
            const int v_nd = static_cast<int>(vv->shape.size());
            if (dt >= 0 && sv->dtype() == vv->dtype() && s_nd >= 1) {
                const int64_t sorted_len = sv->shape[s_nd - 1];
                bool shape_ok = (!out_i32 || sorted_len <= kCubMaxElements);
                int64_t batches = 1;
                int64_t vals_per_batch = vv->num;
                int64_t batch_stride = 0;
                if (shape_ok && s_nd > 1) {
                    if (v_nd != s_nd) {
                        shape_ok = false;
                    } else {
                        for (int i = 0; i < s_nd - 1; ++i) {
                            if (sv->shape[i] != vv->shape[i]) {
                                shape_ok = false;
                                break;
                            }
                            batches *= sv->shape[i];
                        }
                        if (shape_ok) {
                            if (batches == 0) {
                                shape_ok = (vv->num == 0);
                            } else if (vv->num % batches != 0) {
                                shape_ok = false;
                            } else {
                                vals_per_batch = vv->num / batches;
                                batch_stride = sorted_len;
                            }
                        }
                    }
                }
                if (shape_ok) {
                    tgt.stop_grad_output = true;
                    PyObject* res = run_direct_cuda_single(
                        tgt, vv->shape, out_i32 ? ns_int32 : ns_int64,
                        [&](Var* out, DirectExecCudaScope& sc) -> bool {
                            if (out->num > 0) {
                                sc.arm_launch();
                                cuda_fast_searchsorted(
                                    sv->mem_ptr, vv->mem_ptr, out->mem_ptr,
                                    batches, sorted_len, vals_per_batch, batch_stride,
                                    right ? 1 : 0, out_i32 ? 1 : 0, dt);
                            }
                            return true;
                        });
                    if (res || PyErr_Occurred()) return res;
                }
            }
        }
    }
#endif
    static auto ctor = op_constructor<VarPtr, Var*, Var*, bool, bool>("fast_searchsorted");
    return wrap_one(ctor(s->grad_input(), v->grad_input(), right, out_i32));
}

// ---------------- Static Registration Table ----------------

RegisterBackendOp reg_cuda_order        (BackendId::Cuda, BackendOpSlot::Order,        cuda_dispatch_order,         "fast_order",         kDtypeFloat3);
RegisterBackendOp reg_cuda_unique       (BackendId::Cuda, BackendOpSlot::Unique,       cuda_dispatch_unique,        "fast_unique",        kDtypeFloat32 | kDtypeInt32_64);
RegisterBackendOp reg_cuda_nonzero      (BackendId::Cuda, BackendOpSlot::Nonzero,      cuda_dispatch_nonzero,       "fast_nonzero",       kDtypeBasic6);
RegisterBackendOp reg_cuda_masked_select(BackendId::Cuda, BackendOpSlot::MaskedSelect, cuda_dispatch_masked_select, "fast_masked_select", kDtypeAll);
RegisterBackendOp reg_cuda_searchsorted (BackendId::Cuda, BackendOpSlot::Searchsorted, cuda_dispatch_searchsorted,  "fast_searchsorted",  kDtypeFloat3 | kDtypeInt32_64);
} // namespace

namespace cuda_dispatch {
void register_sorting_ops() {}
} // namespace cuda_dispatch

} // namespace jittor
