// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <limits>
#include "ops/indexing/fast_repeat_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

FastRepeatOp::FastRepeatOp(Var* x, NanoVector repeats)
    : x(x), out(nullptr), repeats(repeats) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_repeat requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim >= 1 && ndim <= 6) << "fast_repeat requires 1 <= rank <= 6";
    USER_CHECK((int)repeats.size() == ndim) << "fast_repeat repeats length mismatch";
    int eb = static_cast<int>(x->dsize());
    USER_CHECK(eb == 1 || eb == 2 || eb == 4 || eb == 8) << "fast_repeat unsupported element size";
    for (int i = 0; i < ndim; ++i) USER_CHECK(repeats[i] >= 0) << "fast_repeat negative repeat";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, NanoVector>("fast_repeat");
        forward(ctor(xc.ptr, repeats));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastRepeatOp::infer_shape() {
    NanoVector oshape;
    int64 total = 1;
    for (int i = 0; i < (int)x->shape.size(); ++i) {
        USER_CHECK(repeats[i] == 0 || x->shape[i] <= std::numeric_limits<int64>::max() / repeats[i])
            << "fast_repeat output dimension overflow";
        int64 dim_sz = x->shape[i] * repeats[i];
        if (dim_sz > 0 && total > 0) {
            USER_CHECK(total <= std::numeric_limits<int64>::max() / dim_sz)
                << "fast_repeat output element count overflow";
            total *= dim_sz;
        } else {
            total = 0;
        }
        oshape.push_back_check_overflow(dim_sz);
    }
    const int64 eb = static_cast<int64>(x->dsize());
    USER_CHECK(total == 0 || total <= std::numeric_limits<int64>::max() / eb)
        << "fast_repeat output byte size overflow";
    out->set_shape(oshape);
}

void FastRepeatOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t in_s[6] = {}, out_s[6] = {};
    for (int i = 0; i < ndim; ++i) {
        in_s[i] = x->shape[i];
        out_s[i] = out->shape[i];
    }
    cuda_fast_repeat_nd(x->mem_ptr, out->mem_ptr, ndim, in_s, out_s, out->num, static_cast<int>(x->dsize()));
#else
    USER_ERROR << "fast_repeat requires CUDA";
#endif
}

VarPtr FastRepeatOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");

    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr df_h;
    Var* df = dout;
    if (widen) {
        df_h = make_unary(dout, ns_float32);
        df = df_h.ptr;
    } else if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    int ndim = static_cast<int>(x->shape.size());
    NanoVector exp_shape;
    NanoVector red_dims;
    for (int i = 0; i < ndim; ++i) {
        exp_shape.push_back(repeats[i]);
        exp_shape.push_back(x->shape[i]);
        red_dims.push_back(i * 2);
    }
    VarPtr r = make_reshape(df, exp_shape);
    VarPtr s = make_reduce(r.ptr, ns_add, red_dims, false);
    return widen ? make_unary(s.ptr, x->dtype()) : s;
}

} // namespace jittor
