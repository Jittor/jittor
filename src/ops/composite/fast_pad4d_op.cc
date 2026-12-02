// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/fast_pad4d_op.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_pad_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

FastPad4dOp::FastPad4dOp(Var* x, int64 pl, int64 pr, int64 pt, int64 pb, int mode, double fill_val)
    : x(x), out(nullptr), pl(pl), pr(pr), pt(pt), pb(pb), mode(mode), fill_val(fill_val) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_pad4d requires CUDA";
    USER_CHECK(x->shape.size() == 4) << "fast_pad4d requires 4D input";
    USER_CHECK(pl >= 0 && pr >= 0 && pt >= 0 && pb >= 0) << "fast_pad4d requires non-negative pads";
    USER_CHECK(mode >= 0 && mode <= 3) << "fast_pad4d invalid mode";
    if (mode == 2) {
        USER_CHECK(pl < x->shape[3] && pr < x->shape[3] && pt < x->shape[2] && pb < x->shape[2])
            << "fast_pad4d reflect pad must be strictly less than input dimension";
    } else if (mode == 3) {
        USER_CHECK(pl <= x->shape[3] && pr <= x->shape[3] && pt <= x->shape[2] && pb <= x->shape[2])
            << "fast_pad4d circular pad exceeds input dimension";
    }
    USER_CHECK(fast_pad_dtype_id(x->dtype()) >= 0) << "fast_pad4d unsupported dtype";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int, double>("fast_pad4d");
        forward(ctor(xc.ptr, pl, pr, pt, pb, mode, fill_val));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastPad4dOp::infer_shape() {
    out->set_shape({x->shape[0], x->shape[1], x->shape[2] + pt + pb, x->shape[3] + pl + pr});
}

void FastPad4dOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    cuda_fast_pad_4d(
        x->mem_ptr, out->mem_ptr,
        x->shape[0], x->shape[1], x->shape[2], x->shape[3],
        pl, pr, pt, pb, mode, fill_val, fast_pad_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_pad4d requires CUDA";
#endif
}

VarPtr FastPad4dOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    if (mode == 0) {
        static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
        VarSlices vs(4);
        for (int i = 0; i < 4; ++i) {
            auto& s = vs.slices[i].slice;
            if (i == 2) {
                s.start = pt; s.stop = pt + x->shape[2]; s.step = 1; s.mask = 4;
            } else if (i == 3) {
                s.start = pl; s.stop = pl + x->shape[3]; s.step = 1; s.mask = 4;
            } else {
                s.start = 0; s.stop = 0; s.step = 1; s.mask = 7;
            }
        }
        return make_getitem(df, std::move(vs));
    }
    static auto make_bwd = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int64, int64, int>("fast_pad4d_bwd");
    return make_bwd(df, x->shape[2], x->shape[3], pl, pr, pt, pb, mode);
}

} // namespace jittor
