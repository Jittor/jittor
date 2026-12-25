// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/elementwise/fast_glu_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "core/var_slices.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_glu_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastGluOp::FastGluOp(Var* x, int d) : x(x), out(nullptr), dim(d) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_glu requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim > 0) << "glu does not support scalars";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "glu dim out of range";
    USER_CHECK((x->shape[dim] & 1) == 0) << "glu halving dimension must be even";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int>("fast_glu");
        forward(ctor(xc.ptr, dim));
        return;
    }
    int dt = fast_glu_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_glu requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        x->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastGluOp::infer_shape() {
    NanoVector oshape;
    for (int i = 0; i < (int)x->shape.size(); ++i)
        oshape.push_back(i == dim ? (x->shape[i] / 2) : x->shape[i]);
    out->set_shape(oshape);
}

void FastGluOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x->shape[i];
    int64_t half = x->shape[dim] / 2;
    int64_t inner = 1;
    for (int i = dim + 1; i < (int)x->shape.size(); ++i) inner *= x->shape[i];
    cuda_fast_glu(x->mem_ptr, out->mem_ptr, outer, half, inner, fast_glu_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_glu requires CUDA";
#endif
}

VarPtr FastGluOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_cat = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");

    int ndim = static_cast<int>(x->shape.size());
    int64 half = x->shape[dim] / 2;
    auto slice_half = [&](int64 start, int64 stop) -> VarPtr {
        VarSlices vs(ndim);
        for (int i = 0; i < ndim; ++i) {
            auto& s = vs.slices[i].slice;
            if (i == dim) {
                s.start = start;
                s.stop = stop;
                s.step = 1;
                s.mask = 4;
            } else {
                s.start = 0;
                s.stop = 0;
                s.step = 1;
                s.mask = 7;
            }
        }
        return make_getitem(x, std::move(vs));
    };
    VarPtr a = slice_half(0, half);
    VarPtr b = slice_half(half, half * 2);

    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr af_h, bf_h, df_h;
    Var* af = a.ptr;
    Var* bf = b.ptr;
    Var* df = dout;
    if (widen) {
        af_h = make_unary(a.ptr, ns_float32);
        bf_h = make_unary(b.ptr, ns_float32);
        af = af_h.ptr;
        bf = bf_h.ptr;
        if (dout->dtype() != ns_float32) {
            df_h = make_unary(dout, ns_float32);
            df = df_h.ptr;
        }
    } else if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }

    VarPtr sig = make_unary(bf, ns_sigmoid);
    VarPtr da = make_binary(df, sig.ptr, ns_multiply);
    VarPtr one = make_number(1.0f, bf);
    VarPtr oms = make_binary(one.ptr, sig.ptr, ns_subtract);
    VarPtr db = make_binary(
        make_binary(da.ptr, af, ns_multiply).ptr,
        oms.ptr, ns_multiply);
    if (widen) {
        da = make_unary(da.ptr, x->dtype());
        db = make_unary(db.ptr, x->dtype());
    }
    return make_cat(vector<Var*>{da.ptr, db.ptr}, dim);
}

} // namespace jittor
