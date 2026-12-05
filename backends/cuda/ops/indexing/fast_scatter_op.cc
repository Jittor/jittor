// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_scatter_op.h"
#include "core/var.h"
#include "ops/composite/index_bounds.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastScatterOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_scatter_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

FastScatterOp::FastScatterOp(Var* x, Var* idx, Var* src, int d, double alpha, int mode, bool zero_base)
    : x(x), idx(idx), src(src), out(nullptr), out_shape(x->shape), dim(d), alpha(alpha), mode(mode), zero_base(zero_base) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_scatter requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_scatter invalid mode";
    USER_CHECK(x->dtype() == src->dtype()) << "fast_scatter dtype mismatch";
    if (zero_base) {
        static auto ctor_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");
        forward(ctor_zero(idx, src, x->shape, dim, alpha, mode));
        return;
    }
    USER_CHECK(idx->dtype() == ns_int32 || idx->dtype() == ns_int64) << "fast_scatter requires int32/int64 idx";
    int dt = fast_scatter_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_scatter unsupported dtype";
    if (mode != 0) {
        USER_CHECK(dt <= 3) << "fast_scatter_add/index_add requires f32/f16/bf16/i32";
    }
    int ndim = static_cast<int>(out_shape.size());
    USER_CHECK(ndim >= 1) << "fast_scatter requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_scatter dim out of range";
    if (mode == 2) {
        USER_CHECK(idx->shape.size() == 1 && src->shape.size() == out_shape.size()
                   && src->shape[dim] == idx->shape[0])
            << "fast_index_add shape mismatch";
        for (int a = 0; a < ndim; ++a) {
            if (a != dim) {
                USER_CHECK(src->shape[a] == out_shape[a]) << "fast_index_add non-dim shape mismatch";
            }
        }
    } else {
        USER_CHECK(idx->shape == src->shape && idx->shape.size() == out_shape.size())
            << "fast_scatter idx/src shape mismatch";
        for (int a = 0; a < ndim; ++a) {
            if (a != dim) {
                USER_CHECK(idx->shape[a] == out_shape[a]) << "fast_scatter non-dim shape mismatch";
            }
        }
    }
    if (!x->is_contiguous() || !idx->is_contiguous() || !src->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr ic = idx->is_contiguous() ? VarPtr(idx) : contiguous_storage(idx);
        VarPtr sc = src->is_contiguous() ? VarPtr(src) : contiguous_storage(src);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int, double, int, bool>("fast_scatter");
        forward(ctor(xc.ptr, ic.ptr, sc.ptr, dim, alpha, mode, false));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, src->dtype());
    bool grad_off = runtime_flag_no_grad()
        || ((x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled))
            && (src->is_stop_grad() || src->flag(VarFlags::_requires_grad_disabled)));
    if (!grad_off) {
        idx->set_flag(VarFlags::_needed_by_backward);
    }
}

FastScatterOp::FastScatterOp(Var* idx, Var* src, NanoVector shape, int d, double alpha, int mode)
    : x(nullptr), idx(idx), src(src), out(nullptr), out_shape(move(shape)), dim(d), alpha(alpha), mode(mode), zero_base(true) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_scatter requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_scatter invalid mode";
    USER_CHECK(idx->dtype() == ns_int32 || idx->dtype() == ns_int64) << "fast_scatter requires int32/int64 idx";
    int dt = fast_scatter_dtype_id(src->dtype());
    USER_CHECK(dt >= 0) << "fast_scatter unsupported dtype";
    if (mode != 0) {
        USER_CHECK(dt <= 3) << "fast_scatter_add/index_add requires f32/f16/bf16/i32";
    }
    int ndim = static_cast<int>(out_shape.size());
    USER_CHECK(ndim >= 1) << "fast_scatter requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_scatter dim out of range";
    if (mode == 2) {
        USER_CHECK(idx->shape.size() == 1 && src->shape.size() == out_shape.size()
                   && src->shape[dim] == idx->shape[0])
            << "fast_index_add shape mismatch";
        for (int a = 0; a < ndim; ++a) {
            if (a != dim) {
                USER_CHECK(src->shape[a] == out_shape[a]) << "fast_index_add non-dim shape mismatch";
            }
        }
    } else {
        USER_CHECK(idx->shape == src->shape && idx->shape.size() == out_shape.size())
            << "fast_scatter idx/src shape mismatch";
        for (int a = 0; a < ndim; ++a) {
            if (a != dim) {
                USER_CHECK(idx->shape[a] == out_shape[a]) << "fast_scatter non-dim shape mismatch";
            }
        }
    }
    if (!idx->is_contiguous() || !src->is_contiguous()) {
        VarPtr ic = idx->is_contiguous() ? VarPtr(idx) : contiguous_storage(idx);
        VarPtr sc = src->is_contiguous() ? VarPtr(src) : contiguous_storage(src);
        static auto ctor_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");
        forward(ctor_zero(ic.ptr, sc.ptr, out_shape, dim, alpha, mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, src->dtype());
    bool grad_off = runtime_flag_no_grad() || src->is_stop_grad() || src->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        idx->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastScatterOp::infer_shape() {
    if (idx->num > 0) {
        USER_INDEX_CHECK(out_shape[dim] > 0)
            << "index is out of bounds for dimension" << dim << "with size 0";
    }
    out->set_shape(out_shape);
}

void FastScatterOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    int ndim = static_cast<int>(out_shape.size());
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < dim; ++i) outer *= out_shape[i];
    for (int i = dim + 1; i < ndim; ++i) inner *= out_shape[i];
    int64_t x_dim = out_shape[dim];
    int64_t x_bytes = out->size;
    int64_t idx_extent = (mode == 2) ? idx->shape[0] : idx->shape[dim];
    if (!out->num && !(outer > 0 && inner > 0 && idx_extent > 0)) return;
    int idx_is_i64 = (idx->dtype() == ns_int64) ? 1 : 0;
    int dt = fast_scatter_dtype_id(src->dtype());
    const void* base_ptr = zero_base ? nullptr : x->mem_ptr;
    if (mode == 2) {
        cuda_fast_index_add(
            base_ptr, idx->mem_ptr, src->mem_ptr, out->mem_ptr,
            x_bytes, outer, x_dim, idx->shape[0], inner, idx_is_i64, alpha, dt,
            dim, device_index_fault());
    } else {
        cuda_fast_scatter(
            base_ptr, idx->mem_ptr, src->mem_ptr, out->mem_ptr,
            x_bytes, outer, x_dim, idx->shape[dim], inner, idx_is_i64, mode == 1 ? 1 : 0, dt,
            dim, device_index_fault());
    }
#else
    USER_ERROR << "fast_scatter requires CUDA";
#endif
}

VarPtr FastScatterOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    const int idx_pos = zero_base ? 0 : 1;
    const int src_pos = zero_base ? 1 : 2;
    if (v_index == idx_pos) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_gather = op_constructor<VarPtr, Var*, Var*, int, int>("fast_gather");
    static auto make_scatter = op_constructor<VarPtr, Var*, Var*, Var*, int, double, int, bool>("fast_scatter");

    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != src->dtype()) {
        df_h = make_unary(dout, src->dtype());
        df = df_h.ptr;
    }
    if (!zero_base && v_index == 0) {
        if (mode == 0) {
            // scatter assign: zero out positions overwritten by idx
            VarPtr zeros_src = make_number(0.0f, src);
            return make_scatter(df, idx, zeros_src.ptr, dim, 1.0, 0, false);
        }
        return VarPtr(df);
    }
    if (v_index != src_pos) return nullptr;
    // src gradient
    if (mode == 2) {
        VarPtr g = make_gather(df, idx, dim, 1);
        if (alpha != 1.0) {
            VarPtr a_v = make_number(static_cast<float>(alpha), g.ptr);
            g = make_binary(g.ptr, a_v.ptr, ns_multiply);
        }
        return g;
    }
    return make_gather(df, idx, dim, 0);
}

} // namespace jittor
