// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/indexing/fast_scatter_op.h"
#include "runtime/async_exec.h"
#include "ops/indexing/fast_strided_layout.h"
#include "core/executor.h"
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



static bool build_scatter_coalesced(
    const NanoVector& out_shape_v, const Var* idx, const Var* src, int dim, int mode,
    int& c_ndim, int& c_dim,
    int64_t src_shape[kFastOpMaxDims],
    int64_t out_strides[kFastOpMaxDims],
    int64_t idx_strides[kFastOpMaxDims],
    int64_t src_strides[kFastOpMaxDims],
    int64_t& idx_1d_stride
) {
    c_ndim = 0;
    c_dim = -1;
    idx_1d_stride = 0;
    int ndim = static_cast<int>(out_shape_v.size());
    if (mode == 2) {
        int64_t is = (idx->shape[0] <= 1) ? 0 : idx->storage_stride(0);
        if (is < 0) return false;
        idx_1d_stride = is;
    }
    // Contiguous strides of the freshly allocated output tensor `out`.
    vector<int64_t> full_out_st(static_cast<size_t>(ndim), 1);
    for (int i = ndim - 2; i >= 0; --i) {
        full_out_st[static_cast<size_t>(i)] =
            full_out_st[static_cast<size_t>(i + 1)] * out_shape_v[i + 1];
    }
    const Var* shape_v = (src != nullptr) ? src : idx;
    auto emit_range = [&](int beg, int end) -> bool {
        int seg_start = c_ndim;
        for (int i = beg; i < end; ++i) {
            int64_t sz = shape_v->shape[i];
            if (sz == 1) continue;
            int64_t ss = (src != nullptr) ? src->storage_stride(i) : 0;
            int64_t is = (mode != 2) ? idx->storage_stride(i) : 0;
            int64_t os = full_out_st[static_cast<size_t>(i)];
            if (ss < 0 || is < 0) return false;
            if (c_ndim > seg_start) {
                int prev = c_ndim - 1;
                bool s_merge = (src == nullptr) || (src_strides[prev] == ss * sz);
                bool i_merge = (mode == 2) || (idx_strides[prev] == is * sz);
                if (s_merge && i_merge) {
                    src_shape[prev] *= sz;
                    out_strides[prev] = os;
                    if (src != nullptr) src_strides[prev] = ss;
                    if (mode != 2) idx_strides[prev] = is;
                    continue;
                }
            }
            if (c_ndim >= kFastOpMaxDims) return false;
            src_shape[c_ndim] = sz;
            out_strides[c_ndim] = os;
            idx_strides[c_ndim] = is;
            src_strides[c_ndim] = ss;
            c_ndim++;
        }
        return true;
    };
    if (!emit_range(0, dim)) return false;
    if (c_ndim >= kFastOpMaxDims) return false;
    int64_t src_ds = (src != nullptr) ? ((src->shape[dim] <= 1) ? 0 : src->storage_stride(dim)) : 0;
    int64_t idx_ds = (mode != 2) ? ((idx->shape[dim] <= 1) ? 0 : idx->storage_stride(dim)) : 0;
    if (src_ds < 0 || idx_ds < 0) return false;
    c_dim = c_ndim;
    src_shape[c_ndim] = shape_v->shape[dim];
    out_strides[c_ndim] = full_out_st[static_cast<size_t>(dim)];
    idx_strides[c_ndim] = idx_ds;
    src_strides[c_ndim] = src_ds;
    c_ndim++;
    if (!emit_range(dim + 1, ndim)) return false;
    return true;
}

FastScatterOp::FastScatterOp(Var* x, Var* idx, Var* src, int d, double alpha, int mode, bool zero_base)
    : FastScatterOp(x, idx, src, d, alpha, mode, zero_base, false, false) {}

FastScatterOp::FastScatterOp(Var* x, Var* idx, Var* src, int d, double alpha, int raw_mode, bool zero_base, bool in_place_req, bool ver_rec)
    : x(x), idx(idx), src(src), out(nullptr), out_shape(x->shape), dim(d), alpha(alpha), mode(raw_mode & ~strict_bounds), zero_base(zero_base),
      in_place(false), ordered(false), version_recorded(false), strict_nonneg((raw_mode & strict_bounds) != 0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_scatter requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 2) << "fast_scatter invalid mode";
    USER_CHECK(x->dtype() == src->dtype()) << "fast_scatter dtype mismatch";
    if (zero_base) {
        static auto ctor_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");
        forward(ctor_zero(idx, src, x->shape, dim, alpha, raw_mode));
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
        FastStridedLayout xl{};
        bool x_ok = x->is_contiguous() || build_flat_strided_layout(x, xl);
        int c_ndim = 0, c_dim = 0;
        int64_t ssh[kFastOpMaxDims], ost[kFastOpMaxDims], ist[kFastOpMaxDims], sst[kFastOpMaxDims];
        int64_t i1d = 0;
        bool is_ok = (idx->is_contiguous() && src->is_contiguous())
            || build_scatter_coalesced(out_shape, idx, src, dim, mode, c_ndim, c_dim, ssh, ost, ist, sst, i1d);
        if (!x_ok || !is_ok) {
            VarPtr xc = x_ok ? VarPtr(x) : contiguous_storage(x);
            VarPtr ic = (is_ok || idx->is_contiguous()) ? VarPtr(idx) : contiguous_storage(idx);
            VarPtr sc = (is_ok || src->is_contiguous()) ? VarPtr(src) : contiguous_storage(src);
            static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int, double, int, bool>("fast_scatter");
            forward(ctor(xc.ptr, ic.ptr, sc.ptr, dim, alpha, raw_mode, zero_base));
            return;
        }
    }
    // The worker publishes allocation and alias state outside the graph lock.
    // Decline reuse before even comparing pointers, including for direct callers.
    if (in_place_req && !zero_base && (mode == 0 || mode == 1)
            && async_exec_inflight.load(std::memory_order_acquire) == 0) {
        bool x_grad_off = runtime_flag_no_grad()
            || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
        bool no_alias = (x != src) && (x != idx)
            && !x->shares_allocation_with(src) && !x->shares_allocation_with(idx)
            && !x->same_backing_storage(src) && !x->same_backing_storage(idx)
            && (!x->mem_ptr || (x->mem_ptr != src->mem_ptr && x->mem_ptr != idx->mem_ptr));
        if (x_grad_off && no_alias && standalone_target(x)
                && x->is_finished() && x->mem_ptr && x->is_contiguous()
                && x->storage_offset_bytes == 0
                // A lazy writer orders ordinary held readers in infer_shape.
                // Only backward-saved values require separate storage.
                && saved_storage_readers(vector<Var*>{x}, this).empty()) {
            in_place = true;
            version_recorded = ver_rec;
        }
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

FastScatterOp::FastScatterOp(Var* idx, Var* src, NanoVector shape, int d, double alpha, int raw_mode)
    : x(nullptr), idx(idx), src(src), out(nullptr), out_shape(move(shape)), dim(d), alpha(alpha), mode(raw_mode & ~strict_bounds), zero_base(true),
      strict_nonneg((raw_mode & strict_bounds) != 0) {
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
        int c_ndim = 0, c_dim = 0;
        int64_t ssh[kFastOpMaxDims], ost[kFastOpMaxDims], ist[kFastOpMaxDims], sst[kFastOpMaxDims];
        int64_t i1d = 0;
        if (!build_scatter_coalesced(out_shape, idx, src, dim, mode, c_ndim, c_dim, ssh, ost, ist, sst, i1d)) {
            VarPtr ic = idx->is_contiguous() ? VarPtr(idx) : contiguous_storage(idx);
            VarPtr sc = src->is_contiguous() ? VarPtr(src) : contiguous_storage(src);
            static auto ctor_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");
            forward(ctor_zero(ic.ptr, sc.ptr, out_shape, dim, alpha, raw_mode));
            return;
        }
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

FastScatterOp::FastScatterOp(Var* x, Var* idx, int d, double alpha, int raw_mode, bool zero_base)
    : x(x), idx(idx), src(nullptr), out(nullptr), out_shape(x->shape), dim(d), alpha(alpha), mode(raw_mode & ~strict_bounds), zero_base(zero_base),
      strict_nonneg((raw_mode & strict_bounds) != 0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_scatter requires CUDA";
    USER_CHECK(mode == 3 || mode == 4) << "fast_scatter scalar invalid mode";
    USER_CHECK(idx->dtype() == ns_int32 || idx->dtype() == ns_int64) << "fast_scatter requires int32/int64 idx";
    int dt = fast_scatter_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_scatter unsupported dtype";
    if (mode == 4) {
        USER_CHECK(dt <= 3) << "fast_scatter_add requires f32/f16/bf16/i32";
    }
    int ndim = static_cast<int>(out_shape.size());
    USER_CHECK(ndim >= 1) << "fast_scatter requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_scatter dim out of range";
    USER_CHECK(static_cast<int>(idx->shape.size()) == ndim) << "fast_scatter idx rank mismatch";
    for (int a = 0; a < ndim; ++a) {
        if (a != dim) {
            USER_CHECK(idx->shape[a] == out_shape[a]) << "fast_scatter non-dim shape mismatch";
        }
    }
    if ((!zero_base && !x->is_contiguous()) || !idx->is_contiguous()) {
        FastStridedLayout xl{};
        bool x_ok = zero_base || x->is_contiguous() || build_flat_strided_layout(x, xl);
        int c_ndim = 0, c_dim = 0;
        int64_t ssh[kFastOpMaxDims], ost[kFastOpMaxDims], ist[kFastOpMaxDims], sst[kFastOpMaxDims];
        int64_t i1d = 0;
        bool i_ok = idx->is_contiguous()
            || build_scatter_coalesced(out_shape, idx, nullptr, dim, mode, c_ndim, c_dim, ssh, ost, ist, sst, i1d);
        if (!x_ok || !i_ok) {
            VarPtr xc = x_ok ? VarPtr(x) : contiguous_storage(x);
            VarPtr ic = i_ok ? VarPtr(idx) : contiguous_storage(idx);
            static auto ctor_sc = op_constructor<VarPtr, Var*, Var*, int, double, int, bool>("fast_scatter");
            forward(ctor_sc(xc.ptr, ic.ptr, dim, alpha, raw_mode, zero_base));
            return;
        }
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad()
        || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off && mode == 3) {
        idx->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastScatterOp::infer_shape() {
    if (idx->num > 0) {
        USER_INDEX_CHECK(out_shape[dim] > 0)
            << "index is out of bounds for dimension" << dim << "with size 0";
    }
    out->set_shape(out_shape);
    if (in_place) {
        out->storage_strides = x->storage_strides;
        out->share_with(x);
        if (!ordered) {
            ordered = true;
            order_after_readers(this, {x});
        }
    }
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
    if (in_place) {
        if (version_recorded) {
            version_recorded = false;
        } else {
            x->note_storage_mutation();
            {
                std::lock_guard<GraphMutationMutex> lk(graph_mutation_mutex());
                x->note_autograd_alias_mutation();
            }
        }
    }
    int idx_is_i64 = (idx->dtype() == ns_int64) ? 1 : 0;
    int dt = fast_scatter_dtype_id(out->dtype());
    const int report_dim = strict_nonneg ? ~dim : dim;
    const void* base_ptr = zero_base ? nullptr : x->mem_ptr;
    const bool x_c = zero_base || x->is_contiguous();
    if (mode == 3 || mode == 4) {
        if (x_c && idx->is_contiguous()) {
            cuda_fast_scatter_scalar(
                base_ptr, idx->mem_ptr, out->mem_ptr,
                x_bytes, outer, x_dim, idx->shape[dim], inner, idx_is_i64,
                mode == 4 ? 1 : 0, alpha, dt, report_dim, device_index_fault());
            return;
        }
        FastStridedLayout xl{};
        const FastStridedLayout* xl_ptr = nullptr;
        if (!x_c) {
            CHECK(build_flat_strided_layout(x, xl));
            xl_ptr = &xl;
        }
        int c_ndim = 0, c_dim = 0;
        int64_t ssh[kFastOpMaxDims], ost[kFastOpMaxDims], ist[kFastOpMaxDims], sst[kFastOpMaxDims];
        int64_t i1d = 0;
        CHECK(build_scatter_coalesced(out_shape, idx, nullptr, dim, mode, c_ndim, c_dim, ssh, ost, ist, sst, i1d));
        cuda_fast_scatter_scalar_strided(
            base_ptr, xl_ptr, x_c ? 1 : 0,
            idx->mem_ptr, out->mem_ptr,
            x_bytes, c_ndim, c_dim, ssh, ost, ist,
            x_dim, idx_is_i64, mode == 4 ? 1 : 0, alpha, dt, report_dim, device_index_fault());
        return;
    }
    if (x_c && idx->is_contiguous() && src->is_contiguous()) {
        if (mode == 2) {
            cuda_fast_index_add(
                base_ptr, idx->mem_ptr, src->mem_ptr, out->mem_ptr,
                x_bytes, outer, x_dim, idx->shape[0], inner, idx_is_i64, alpha, dt,
                report_dim, device_index_fault());
        } else {
            cuda_fast_scatter(
                base_ptr, idx->mem_ptr, src->mem_ptr, out->mem_ptr,
                x_bytes, outer, x_dim, idx->shape[dim], inner, idx_is_i64, mode == 1 ? 1 : 0, dt,
                dim, device_index_fault(), strict_nonneg);
        }
        return;
    }
    FastStridedLayout xl{};
    const FastStridedLayout* xl_ptr = nullptr;
    if (!x_c) {
        CHECK(build_flat_strided_layout(x, xl));
        xl_ptr = &xl;
    }
    int c_ndim = 0, c_dim = 0;
    int64_t ssh[kFastOpMaxDims], ost[kFastOpMaxDims], ist[kFastOpMaxDims], sst[kFastOpMaxDims];
    int64_t i1d = 0;
    CHECK(build_scatter_coalesced(out_shape, idx, src, dim, mode, c_ndim, c_dim, ssh, ost, ist, sst, i1d));
    if (mode == 1 && alpha == 1.0) {
        bool idx_1d_along_dim = true;
        for (int a = 0; a < c_ndim; ++a) {
            if (a != c_dim && ist[a] != 0) {
                idx_1d_along_dim = false;
                break;
            }
        }
        if (idx_1d_along_dim && dt == 1 && idx->shape[dim] > 1) {
            auto acc = runtime_executor().alloc_temp(static_cast<size_t>(out->num) * sizeof(float));
            cuda_fast_scatter_strided(
                base_ptr, xl_ptr, x_c, idx->mem_ptr, src->mem_ptr, out->mem_ptr,
                x_bytes, c_ndim, c_dim, ssh, ost, ist, sst, x_dim, idx_is_i64, 1, dt,
                report_dim, device_index_fault(), static_cast<float*>(acc.ptr));
            return;
        }
        if (idx_1d_along_dim && x_c && src->is_contiguous() && idx->storage_offset_bytes == 0
                && (idx->shape[dim] <= 1 || ist[c_dim] == 1)) {
            cuda_fast_index_add(
                base_ptr, idx->mem_ptr, src->mem_ptr, out->mem_ptr,
                x_bytes, outer, x_dim, idx->shape[dim], inner, idx_is_i64, 1.0, dt,
                report_dim, device_index_fault());
            return;
        }
    }
    if (mode == 2) {
        cuda_fast_index_add_strided(
            base_ptr, xl_ptr, x_c ? 1 : 0,
            idx->mem_ptr, src->mem_ptr, out->mem_ptr,
            x_bytes, c_ndim, c_dim, ssh, ost, i1d, sst,
            x_dim, idx_is_i64, alpha, dt, report_dim, device_index_fault());
    } else {
        cuda_fast_scatter_strided(
            base_ptr, xl_ptr, x_c ? 1 : 0,
            idx->mem_ptr, src->mem_ptr, out->mem_ptr,
            x_bytes, c_ndim, c_dim, ssh, ost, ist, sst,
            x_dim, idx_is_i64, mode == 1 ? 1 : 0, dt, report_dim, device_index_fault());
    }
#else
    USER_ERROR << "fast_scatter requires CUDA";
#endif
}

VarPtr FastScatterOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    const bool is_scalar_mode = (mode == 3 || mode == 4);
    const int idx_pos = (zero_base && !is_scalar_mode) ? 0 : 1;
    const int src_pos = zero_base ? 1 : 2;
    if (v_index == idx_pos) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_gather = op_constructor<VarPtr, Var*, Var*, int, int>("fast_gather");
    static auto make_scatter_scalar = op_constructor<VarPtr, Var*, Var*, int, double, int, bool>("fast_scatter");

    NanoString target_dt = out_v ? out_v->dtype() : (src ? src->dtype() : x->dtype());
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != target_dt) {
        df_h = make_unary(dout, target_dt);
        df = df_h.ptr;
    }
    if (is_scalar_mode) {
        if (v_index != 0 || zero_base) return nullptr;
        if (mode == 3) {
            return make_scatter_scalar(df, idx, dim, 0.0, 3, false);
        }
        return VarPtr(df);
    }
    if (!zero_base && v_index == 0) {
        if (mode == 0) {
            // scatter assign: zero out positions overwritten by idx
            return make_scatter_scalar(df, idx, dim, 0.0, 3, false);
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
