// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_gather_op.h"
#include "ops/indexing/fast_strided_layout.h"
#include "core/var.h"
#include "ops/composite/index_bounds.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastGatherOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);



static bool build_gather_coalesced(
    const Var* x, const Var* idx, int dim, int mode,
    int& out_ndim, int& out_dim,
    int64_t out_shape[kFastOpMaxDims],
    int64_t x_strides[kFastOpMaxDims],
    int64_t idx_strides[kFastOpMaxDims],
    int64_t& idx_1d_stride
) {
    out_ndim = 0;
    out_dim = -1;
    idx_1d_stride = 0;
    int ndim = static_cast<int>(x->shape.size());
    if (mode == 1) {
        int64_t is = (idx->shape[0] <= 1) ? 0 : idx->storage_stride(0);
        if (is < 0) return false;
        idx_1d_stride = is;
    }
    auto emit_range = [&](int beg, int end) -> bool {
        int seg_start = out_ndim;
        for (int i = beg; i < end; ++i) {
            int64_t sz = x->shape[i];
            if (sz == 1) continue;
            int64_t xs = x->storage_stride(i);
            int64_t is = (mode == 0) ? idx->storage_stride(i) : 0;
            if (xs < 0 || is < 0) return false;
            if (out_ndim > seg_start) {
                int prev = out_ndim - 1;
                bool x_merge = (x_strides[prev] == xs * sz);
                bool i_merge = (mode != 0) || (idx_strides[prev] == is * sz);
                if (x_merge && i_merge) {
                    out_shape[prev] *= sz;
                    x_strides[prev] = xs;
                    if (mode == 0) idx_strides[prev] = is;
                    continue;
                }
            }
            if (out_ndim >= kFastOpMaxDims) return false;
            out_shape[out_ndim] = sz;
            x_strides[out_ndim] = xs;
            idx_strides[out_ndim] = is;
            out_ndim++;
        }
        return true;
    };
    if (!emit_range(0, dim)) return false;
    if (out_ndim >= kFastOpMaxDims) return false;
    int64_t x_ds = (x->shape[dim] <= 1) ? 0 : x->storage_stride(dim);
    int64_t idx_ds = (mode == 0) ? ((idx->shape[dim] <= 1) ? 0 : idx->storage_stride(dim)) : 0;
    if (x_ds < 0 || idx_ds < 0) return false;
    out_dim = out_ndim;
    out_shape[out_ndim] = (mode == 0) ? idx->shape[dim] : idx->shape[0];
    x_strides[out_ndim] = x_ds;
    idx_strides[out_ndim] = idx_ds;
    out_ndim++;
    if (!emit_range(dim + 1, ndim)) return false;
    return true;
}

FastGatherOp::FastGatherOp(Var* x, Var* idx, int d, int raw_mode)
    : x(x), idx(idx), idx2(nullptr), out(nullptr), dim(d),
      mode(raw_mode & ~strict_bounds), strict_nonneg((raw_mode & strict_bounds) != 0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_gather requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_gather invalid mode";
    USER_CHECK(idx->dtype() == ns_int32 || idx->dtype() == ns_int64) << "fast_gather requires int32/int64 idx";
    int eb = static_cast<int>(x->dsize());
    USER_CHECK(eb == 1 || eb == 2 || eb == 4 || eb == 8) << "fast_gather unsupported element size";
    if (mode != 2) {
        int ndim = static_cast<int>(x->shape.size());
        USER_CHECK(ndim >= 1) << "fast_gather requires rank >= 1";
        if (dim < 0) dim += ndim;
        USER_CHECK(dim >= 0 && dim < ndim) << "fast_gather dim out of range";
        if (mode == 0) {
            USER_CHECK(idx->shape.size() == x->shape.size()) << "gather rank mismatch";
            for (int i = 0; i < ndim; ++i) {
                if (i != dim) USER_CHECK(idx->shape[i] == x->shape[i]) << "gather non-dim shape mismatch";
            }
        } else {
            USER_CHECK(idx->shape.size() == 1) << "index_select requires 1D idx";
        }
    }
    if (!x->is_contiguous() || !idx->is_contiguous()) {
        bool x_ok = true;
        bool i_ok = true;
        if (mode == 2) {
            FastStridedLayout xl{}, il{};
            x_ok = x->is_contiguous() || build_flat_strided_layout(x, xl);
            i_ok = idx->is_contiguous() || build_flat_strided_layout(idx, il);
        } else {
            int c_ndim = 0, c_dim = 0;
            int64_t osh[kFastOpMaxDims], xst[kFastOpMaxDims], ist[kFastOpMaxDims];
            int64_t i1d = 0;
            bool ok = build_gather_coalesced(x, idx, dim, mode, c_ndim, c_dim, osh, xst, ist, i1d);
            if (!ok) {
                x_ok = x->is_contiguous();
                i_ok = idx->is_contiguous();
            }
        }
        if (!x_ok || !i_ok) {
            VarPtr xc = x_ok ? VarPtr(x) : contiguous_storage(x);
            VarPtr ic = i_ok ? VarPtr(idx) : contiguous_storage(idx);
            static auto ctor = op_constructor<VarPtr, Var*, Var*, int, int>("fast_gather");
            forward(ctor(xc.ptr, ic.ptr, dim, raw_mode));
            return;
        }
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        idx->set_flag(VarFlags::_needed_by_backward);
    }
}


FastGatherOp::FastGatherOp(Var* x, Var* idx0, Var* idx1)
    : x(x), idx(idx0), idx2(idx1), out(nullptr), dim(0), mode(3), bound_d0(0), bound_d1(0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_gather requires CUDA";
    USER_CHECK(x->shape.size() >= 2) << "fast_gather fancy2d requires rank >= 2";
    USER_CHECK(idx0->shape.size() == 1 && idx1->shape.size() == 1)
        << "fast_gather fancy2d requires 1D index tensors";
    USER_CHECK(idx0->shape[0] == idx1->shape[0])
        << "fast_gather fancy2d requires matching index lengths";
    USER_CHECK((idx0->dtype() == ns_int32 || idx0->dtype() == ns_int64)
               && (idx1->dtype() == ns_int32 || idx1->dtype() == ns_int64))
        << "fast_gather fancy2d requires int32/int64 indices";
    int eb = static_cast<int>(x->dsize());
    USER_CHECK(eb == 1 || eb == 2 || eb == 4 || eb == 8) << "fast_gather unsupported element size";
    if (!x->is_contiguous() || !idx0->is_contiguous() || !idx1->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr(x) : contiguous_storage(x);
        VarPtr i0c = idx0->is_contiguous() ? VarPtr(idx0) : contiguous_storage(idx0);
        VarPtr i1c = idx1->is_contiguous() ? VarPtr(idx1) : contiguous_storage(idx1);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*>("fast_gather");
        forward(ctor(xc.ptr, i0c.ptr, i1c.ptr));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        idx->set_flag(VarFlags::_needed_by_backward);
        idx2->set_flag(VarFlags::_needed_by_backward);
    }
}

FastGatherOp::FastGatherOp(Var* idx0, Var* idx1, NanoVector dims)
    : x(nullptr), idx(idx0), idx2(idx1), out(nullptr), dim(0), mode(4), bound_d0(0), bound_d1(0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_gather requires CUDA";
    USER_CHECK(dims.size() == 2 && dims[0] >= 0 && dims[1] >= 0)
        << "fast_gather flatten requires two non-negative extents";
    USER_CHECK(idx0->shape.size() == 1 && idx1->shape.size() == 1)
        << "fast_gather fancy2d requires 1D index tensors";
    USER_CHECK(idx0->shape[0] == idx1->shape[0])
        << "fast_gather fancy2d requires matching index lengths";
    USER_CHECK((idx0->dtype() == ns_int32 || idx0->dtype() == ns_int64)
               && (idx1->dtype() == ns_int32 || idx1->dtype() == ns_int64))
        << "fast_gather fancy2d requires int32/int64 indices";
    bound_d0 = dims[0];
    bound_d1 = dims[1];
    if (!idx0->is_contiguous() || !idx1->is_contiguous()) {
        VarPtr i0c = idx0->is_contiguous() ? VarPtr(idx0) : contiguous_storage(idx0);
        VarPtr i1c = idx1->is_contiguous() ? VarPtr(idx1) : contiguous_storage(idx1);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, NanoVector>("fast_gather");
        forward(ctor(i0c.ptr, i1c.ptr, dims));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, ns_int64);
    out->set_stop_grad();
}

void FastGatherOp::infer_shape() {
    if (mode == 4) {
        if (idx->num > 0) {
            USER_INDEX_CHECK(bound_d0 > 0)
                << "index is out of bounds for dimension 0 with size 0";
            USER_INDEX_CHECK(bound_d1 > 0)
                << "index is out of bounds for dimension 1 with size 0";
        }
        out->set_shape(NanoVector(idx->shape[0]));
        return;
    }
    if (mode == 3) {
        if (idx->num > 0) {
            USER_INDEX_CHECK(x->shape[0] > 0)
                << "index is out of bounds for dimension 0 with size 0";
            USER_INDEX_CHECK(x->shape[1] > 0)
                << "index is out of bounds for dimension 1 with size 0";
        }
        NanoVector oshape;
        oshape.push_back(idx->shape[0]);
        for (int i = 2; i < (int)x->shape.size(); ++i)
            oshape.push_back(x->shape[i]);
        out->set_shape(oshape);
        return;
    }
    if (idx->num > 0) {
        int64 extent = (mode == 2) ? x->num : x->shape[dim];
        USER_INDEX_CHECK(extent > 0)
            << "index is out of bounds for dimension" << (mode == 2 ? 0 : dim) << "with size 0";
    }
    if (mode == 0 || mode == 2) {
        out->set_shape(idx->shape);
    } else {
        NanoVector oshape;
        for (int i = 0; i < (int)x->shape.size(); ++i)
            oshape.push_back(i == dim ? idx->shape[0] : x->shape[i]);
        out->set_shape(oshape);
    }
}

void FastGatherOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (mode == 4) {
        if (!out->num) return;
        int idx_is_i64 = (idx->dtype() == ns_int64) ? 1 : 0;
        int idx2_is_i64 = (idx2->dtype() == ns_int64) ? 1 : 0;
        cuda_fast_flatten_fancy2d_idx(
            idx->mem_ptr, idx2->mem_ptr, static_cast<int64_t*>(out->mem_ptr),
            bound_d0, bound_d1, idx->shape[0],
            idx_is_i64, idx2_is_i64, device_index_fault());
        return;
    }
    if (!out->num) {
        if (mode == 3 && idx->num > 0) {
            int i0_i64 = (idx->dtype() == ns_int64) ? 1 : 0;
            int i1_i64 = (idx2->dtype() == ns_int64) ? 1 : 0;
            cuda_fast_flatten_fancy2d_idx(
                idx->mem_ptr, idx2->mem_ptr, nullptr,
                x->shape[0], x->shape[1], idx->shape[0],
                i0_i64, i1_i64, device_index_fault());
        }
        return;
    }
    int idx_is_i64 = (idx->dtype() == ns_int64) ? 1 : 0;
    int eb = static_cast<int>(x->dsize());
    if (mode == 3) {
        int64_t d0 = x->shape[0];
        int64_t d1 = x->shape[1];
        int64_t n_idx = idx->shape[0];
        int64_t inner = 1;
        for (size_t i = 2; i < x->shape.size(); ++i) inner *= x->shape[i];
        int idx2_is_i64 = (idx2->dtype() == ns_int64) ? 1 : 0;
        cuda_fast_gather_fancy2d(
            x->mem_ptr, idx->mem_ptr, idx2->mem_ptr, out->mem_ptr,
            d0, d1, n_idx, inner, idx_is_i64, idx2_is_i64, eb, device_index_fault());
        return;
    }
    const bool both_contig = x->is_contiguous() && idx->is_contiguous();
    if (mode == 2) {
        if (both_contig) {
            cuda_fast_take(x->mem_ptr, idx->mem_ptr, out->mem_ptr, x->num, idx->num, idx_is_i64, eb,
                           device_index_fault());
        } else {
            FastStridedLayout xl{}, il{};
            int x_c = x->is_contiguous() ? 1 : 0;
            int i_c = idx->is_contiguous() ? 1 : 0;
            if (!x_c) CHECK(build_flat_strided_layout(x, xl));
            if (!i_c) CHECK(build_flat_strided_layout(idx, il));
            cuda_fast_take_strided(
                x->mem_ptr, idx->mem_ptr, out->mem_ptr,
                xl, x_c, x->num, il, i_c, idx->num,
                idx_is_i64, eb, device_index_fault());
        }
        return;
    }
    int64_t x_dim = x->shape[dim];
    if (both_contig) {
        int ndim = static_cast<int>(x->shape.size());
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < dim; ++i) outer *= x->shape[i];
        for (int i = dim + 1; i < ndim; ++i) inner *= x->shape[i];
        if (mode == 0) {
            cuda_fast_gather(x->mem_ptr, idx->mem_ptr, out->mem_ptr, outer, x_dim, idx->shape[dim], inner, idx_is_i64, eb,
                             strict_nonneg ? ~dim : dim, device_index_fault());
        } else {
            cuda_fast_index_select(x->mem_ptr, idx->mem_ptr, out->mem_ptr, outer, x_dim, idx->shape[0], inner, idx_is_i64, eb,
                                   dim, device_index_fault());
        }
        return;
    }
    int c_ndim = 0, c_dim = 0;
    int64_t osh[kFastOpMaxDims], xst[kFastOpMaxDims], ist[kFastOpMaxDims];
    int64_t i1d = 0;
    CHECK(build_gather_coalesced(x, idx, dim, mode, c_ndim, c_dim, osh, xst, ist, i1d));
    if (mode == 0) {
        cuda_fast_gather_strided(
            x->mem_ptr, idx->mem_ptr, out->mem_ptr,
            c_ndim, c_dim, osh, xst, ist, x_dim,
            idx_is_i64, eb, strict_nonneg ? ~dim : dim, device_index_fault());
    } else {
        cuda_fast_index_select_strided(
            x->mem_ptr, idx->mem_ptr, out->mem_ptr,
            c_ndim, c_dim, osh, xst, i1d, x_dim,
            idx_is_i64, eb, dim, device_index_fault());
    }
#else
    USER_ERROR << "fast_gather requires CUDA";
#endif
}

VarPtr FastGatherOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0 || mode == 4) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_scatter_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");
    static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    const bool scatter_supported = (
        x->dtype() == ns_float32 || x->dtype() == ns_float16
        || x->dtype() == ns_bfloat16 || x->dtype() == ns_int32);
    if (mode == 3) {
        if (idx->num == 0) {
            // Build zero gradient from x's shape/dtype metadata only (no tensor input on x).
            static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
            static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
            float zf = 0.0f;
            double zd = 0.0;
            int32 zi32 = 0;
            int64 zi64 = 0;
            VarPtr zero_s;
            if (x->dtype() == ns_float32) zero_s = make_array(&zf, NanoVector(), ns_float32);
            else if (x->dtype() == ns_float64) zero_s = make_array(&zd, NanoVector(), ns_float64);
            else if (x->dtype() == ns_int32) zero_s = make_array(&zi32, NanoVector(), ns_int32);
            else if (x->dtype() == ns_int64) zero_s = make_array(&zi64, NanoVector(), ns_int64);
            else {
                zero_s = make_array(&zf, NanoVector(), ns_float32);
                zero_s->device_id = x->device_id;
                if (x->placement.explicit_backend) zero_s->placement = x->placement;
                zero_s = make_unary(zero_s.ptr, x->dtype());
            }
            zero_s->device_id = x->device_id;
            if (x->placement.explicit_backend) zero_s->placement = x->placement;
            return make_broadcast(zero_s.ptr, x->shape, NanoVector());
        }
        int64 d0 = x->shape[0];
        int64 d1 = x->shape[1];
        int64 flat_rows = d0 * d1;
        int64 inner = 1;
        for (size_t i = 2; i < x->shape.size(); ++i) inner *= x->shape[i];
        static auto make_checked_flat = op_constructor<VarPtr, Var*, Var*, NanoVector>("fast_gather");
        VarPtr flat_idx = make_checked_flat(idx, idx2, NanoVector(d0, d1));
        VarPtr df_c = df->is_contiguous() ? VarPtr(df) : contiguous_storage(df);
        VarPtr df_2d = make_reshape(df_c.ptr, NanoVector(idx->shape[0], inner));
        VarPtr dx_2d = scatter_supported
            ? make_scatter_zero(flat_idx.ptr, df_2d.ptr, NanoVector(flat_rows, inner), 0, 1.0, 2)
            : make_reindex_reduce(
                df_2d.ptr, ns_add, NanoVector(flat_rows, inner),
                vector<string>{"@e0(i0)", "i1"}, vector<string>{}, vector<Var*>{flat_idx.ptr});
        return make_reshape(dx_2d.ptr, x->shape);
    }
    if (!scatter_supported) {
        auto wrap_neg_idx = [&](Var* raw_idx, int64 limit_val) -> VarPtr {
            static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
            static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
            static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
            static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
            VarPtr idx64 = (raw_idx->dtype() == ns_int64)
                ? VarPtr(raw_idx) : make_unary(raw_idx, ns_int64);
            int64 lv = limit_val;
            VarPtr lim_s = make_array(&lv, NanoVector(1), ns_int64);
            lim_s->device_id = idx64->device_id;
            if (idx64->placement.explicit_backend) lim_s->placement = idx64->placement;
            VarPtr lim_b = make_broadcast(lim_s.ptr, idx64->shape, NanoVector());
            VarPtr zero_i = make_number(0.0f, idx64.ptr);
            VarPtr is_neg = make_binary(idx64.ptr, zero_i.ptr, ns_less);
            VarPtr shifted = make_binary(idx64.ptr, lim_b.ptr, ns_add);
            return make_ternary(is_neg.ptr, shifted.ptr, idx64.ptr);
        };
        if (mode == 2) {
            VarPtr idx_c = idx->is_contiguous() ? VarPtr(idx) : contiguous_storage(idx);
            VarPtr df_c = df->is_contiguous() ? VarPtr(df) : contiguous_storage(df);
            VarPtr idx_flat = make_reshape(idx_c.ptr, NanoVector(idx->num));
            VarPtr idx_pos = wrap_neg_idx(idx_flat.ptr, x->num);
            VarPtr df_flat = make_reshape(df_c.ptr, NanoVector(idx->num));
            VarPtr dx_flat = make_reindex_reduce(
                df_flat.ptr, ns_add, NanoVector(x->num),
                vector<string>{"@e0(i0)"}, vector<string>{}, vector<Var*>{idx_pos.ptr});
            return make_reshape(dx_flat.ptr, x->shape);
        }
        VarPtr idx_pos = wrap_neg_idx(idx, x->shape[dim]);
        int ndim = static_cast<int>(x->shape.size());
        vector<string> indexes;
        indexes.reserve(static_cast<size_t>(ndim));
        string idx_expr;
        if (mode == 0) {
            idx_expr = "@e0(";
            for (int a = 0; a < ndim; ++a) {
                if (a > 0) idx_expr += ",";
                idx_expr += "i" + std::to_string(a);
            }
            idx_expr += ")";
        } else {
            idx_expr = "@e0(i" + std::to_string(dim) + ")";
        }
        for (int a = 0; a < ndim; ++a) {
            indexes.push_back(a == dim ? idx_expr : ("i" + std::to_string(a)));
        }
        return make_reindex_reduce(
            df, ns_add, x->shape, move(indexes), vector<string>{}, vector<Var*>{idx_pos.ptr});
    }
    if (mode == 0) {
        return make_scatter_zero(idx, df, x->shape, dim, 1.0, strict_nonneg ? strict_bounds | 1 : 1);
    }
    if (mode == 1) {
        return make_scatter_zero(idx, df, x->shape, dim, 1.0, 2);
    }
    VarPtr idx_c = idx->is_contiguous() ? VarPtr(idx) : contiguous_storage(idx);
    VarPtr df_c = df->is_contiguous() ? VarPtr(df) : contiguous_storage(df);
    VarPtr idx_flat = make_reshape(idx_c.ptr, NanoVector(idx->num));
    VarPtr df_flat = make_reshape(df_c.ptr, NanoVector(idx->num));
    VarPtr dx_flat = make_scatter_zero(idx_flat.ptr, df_flat.ptr, NanoVector(x->num), 0, 1.0, 1);
    return make_reshape(dx_flat.ptr, x->shape);
}

} // namespace jittor
