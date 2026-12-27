// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/sorting/fast_masked_select_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

FastMaskedSelectOp::FastMaskedSelectOp(Var* x, Var* mask)
    : x(x), mask(mask), out(nullptr), row_bcast_len(0) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_masked_select requires CUDA";
    USER_CHECK(x->shape == mask->shape) << "fast_masked_select requires matching shapes";
    USER_CHECK(mask->dtype() == ns_bool) << "fast_masked_select requires bool mask";
    int eb = static_cast<int>(x->dsize());
    USER_CHECK(eb == 1 || eb == 2 || eb == 4 || eb == 8) << "fast_masked_select unsupported element size";
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    bool x_row_bcast = grad_off && !x->is_contiguous() && x->storage_offset_bytes == 0
        && x->shape.size() == 2 && x->shape[1] > 0
        && x->storage_stride(0) == 0
        && (x->shape[1] == 1 || x->storage_stride(1) == 1);
    if (x_row_bcast && mask->is_contiguous()) {
        row_bcast_len = x->shape[1];
    } else if (!x->is_contiguous() || !mask->is_contiguous()) {
        VarPtr xc = (x->is_contiguous() || x_row_bcast) ? VarPtr(x) : contiguous_storage(x);
        VarPtr mc = mask->is_contiguous() ? VarPtr(mask) : contiguous_storage(mask);
        static auto ctor = op_constructor<VarPtr, Var*, Var*>("fast_masked_select");
        forward(ctor(xc.ptr, mc.ptr));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    if (!grad_off) {
        mask->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastMaskedSelectOp::infer_shape() {
    int64 n = std::abs(x->num);
    out->set_shape(n > 0 ? NanoVector(-n) : NanoVector(0));
}

void FastMaskedSelectOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    int64 n = x->num;
    if (n <= 0) {
        out->set_shape({0});
        return;
    }
    int dev_id = current_device();
    int64_t eff_bcast = (!x->is_contiguous() && x->storage_offset_bytes == 0
        && x->shape.size() == 2 && x->storage_stride(0) == 0
        && (x->shape[1] == 1 || x->storage_stride(1) == 1))
        ? row_bcast_len : 0;
    int64_t nnz = cuda_fast_masked_select_flat(
        dev_id, x->mem_ptr, static_cast<const uint8_t*>(mask->mem_ptr),
        out->mem_ptr, n, static_cast<int>(x->dsize()), eff_bcast);
    CHECK(nnz >= 0) << "cuda_fast_masked_select_flat failed";
    out->set_shape({nnz});
#else
    USER_ERROR << "fast_masked_select requires CUDA";
#endif
}

VarPtr FastMaskedSelectOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_nonzero = op_constructor<VarPtr, Var*>("fast_nonzero");
    static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    int64 n = x->num;
    VarPtr m1d = make_reshape(mask, NanoVector(n));
    VarPtr nz2d = make_nonzero(m1d.ptr);
    NanoString dt = df->dtype();
    VarPtr flat_dx;
    if (!df->has_dynamic_shape()
            && (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16
                || dt == ns_int32 || dt == ns_int64 || dt == ns_bool)) {
        VarPtr nz1d = make_reshape(nz2d.ptr, df->shape);
        static auto make_scatter_zero = op_constructor<VarPtr, Var*, Var*, NanoVector, int, double, int>("fast_scatter");
        flat_dx = make_scatter_zero(nz1d.ptr, df, NanoVector(n), 0, 1.0, 0);
    } else {
        VarPtr nz1d = make_reshape(nz2d.ptr, NanoVector(-1));
        flat_dx = make_reindex_reduce(df, ns_add, NanoVector(n), vector<string>{"@e0(i0)"}, {}, vector<Var*>{nz1d.ptr});
    }
    return make_reshape(flat_dx.ptr, x->shape);
}

} // namespace jittor
