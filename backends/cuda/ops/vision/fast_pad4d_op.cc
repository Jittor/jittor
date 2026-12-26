// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_pad4d_op.h"
#include <limits>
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
    if (dt == ns_float64) return 5;
    return -1;
}

FastPad4dOp::FastPad4dOp(
    Var* x, int64 pl, int64 pr, int64 pt, int64 pb, int mode, double fill_val, int64 pd0, int64 pd1
) : x(x), out(nullptr), pl(pl), pr(pr), pt(pt), pb(pb), pd0(pd0), pd1(pd1), mode(mode), fill_val(fill_val) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_pad4d requires CUDA";
    const int ndim = (int)x->shape.size();
    USER_CHECK(ndim >= 3 && ndim <= 5) << "fast_pad4d requires 3D/4D/5D input";
    USER_CHECK(pl >= 0 && pr >= 0 && pt >= 0 && pb >= 0 && pd0 >= 0 && pd1 >= 0)
        << "fast_pad4d requires non-negative pads";
    if (ndim == 3) {
        USER_CHECK(pt == 0 && pb == 0 && pd0 == 0 && pd1 == 0) << "fast_pad4d 3D expects only pl/pr";
    } else if (ndim == 4) {
        USER_CHECK(pd0 == 0 && pd1 == 0) << "fast_pad4d 4D expects zero depth pads";
    }
    USER_CHECK(mode >= 0 && mode <= 3) << "fast_pad4d invalid mode";
    const int64 W = x->shape[ndim - 1];
    const int64 H = (ndim >= 4) ? x->shape[ndim - 2] : 1;
    const int64 D = (ndim == 5) ? x->shape[2] : 1;
    auto sum_fits_i32 = [](int64 base, int64 a, int64 b) -> bool {
        constexpr int64 kMax = std::numeric_limits<int>::max();
        return base >= 0 && a >= 0 && b >= 0 && base <= kMax && a <= kMax - base && b <= kMax - (base + a);
    };
    USER_CHECK(sum_fits_i32(W, pl, pr) && sum_fits_i32(H, pt, pb) && sum_fits_i32(D, pd0, pd1))
        << "fast_pad4d spatial output exceeds int32 range";
    if (mode == 1) {
        USER_CHECK(W > 0 && H > 0 && D > 0) << "fast_pad4d replicate requires non-empty spatial dims";
    } else if (mode == 2) {
        USER_CHECK(pl < W && pr < W) << "fast_pad4d reflect pad must be strictly less than input width";
        if (ndim >= 4) USER_CHECK(pt < H && pb < H) << "fast_pad4d reflect pad must be strictly less than input height";
        if (ndim == 5) USER_CHECK(pd0 < D && pd1 < D) << "fast_pad4d reflect pad must be strictly less than input depth";
    } else if (mode == 3) {
        USER_CHECK(W > 0 && pl <= W && pr <= W) << "fast_pad4d circular pad exceeds input width";
        if (ndim >= 4) USER_CHECK(H > 0 && pt <= H && pb <= H) << "fast_pad4d circular pad exceeds input height";
        if (ndim == 5) USER_CHECK(D > 0 && pd0 <= D && pd1 <= D) << "fast_pad4d circular pad exceeds input depth";
    }
    USER_CHECK(fast_pad_dtype_id(x->dtype()) >= 0) << "fast_pad4d unsupported dtype";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int, double, int64, int64>("fast_pad4d");
        forward(ctor(xc.ptr, pl, pr, pt, pb, mode, fill_val, pd0, pd1));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastPad4dOp::infer_shape() {
    const int ndim = (int)x->shape.size();
    if (ndim == 3) {
        out->set_shape({x->shape[0], x->shape[1], x->shape[2] + pl + pr});
    } else if (ndim == 4) {
        out->set_shape({x->shape[0], x->shape[1], x->shape[2] + pt + pb, x->shape[3] + pl + pr});
    } else {
        out->set_shape({x->shape[0], x->shape[1], x->shape[2] + pd0 + pd1, x->shape[3] + pt + pb, x->shape[4] + pl + pr});
    }
}

void FastPad4dOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    const int ndim = (int)x->shape.size();
    const int dt = fast_pad_dtype_id(x->dtype());
    if (ndim == 3) {
        cuda_fast_pad_4d(
            x->mem_ptr, out->mem_ptr,
            x->shape[0], x->shape[1], 1, x->shape[2],
            pl, pr, 0, 0, mode, fill_val, dt);
    } else if (ndim == 4) {
        cuda_fast_pad_4d(
            x->mem_ptr, out->mem_ptr,
            x->shape[0], x->shape[1], x->shape[2], x->shape[3],
            pl, pr, pt, pb, mode, fill_val, dt);
    } else {
        cuda_fast_pad_5d(
            x->mem_ptr, out->mem_ptr,
            x->shape[0], x->shape[1], x->shape[2], x->shape[3], x->shape[4],
            pl, pr, pt, pb, pd0, pd1, mode, fill_val, dt);
    }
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
    const int ndim = (int)x->shape.size();
    if (mode == 0) {
        static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
        VarSlices vs(ndim);
        for (int i = 0; i < ndim; ++i) {
            auto& s = vs.slices[i].slice;
            if (i == ndim - 1) {
                s.start = pl; s.stop = pl + x->shape[i]; s.step = 1; s.mask = 4;
            } else if (ndim >= 4 && i == ndim - 2) {
                s.start = pt; s.stop = pt + x->shape[i]; s.step = 1; s.mask = 4;
            } else if (ndim == 5 && i == 2) {
                s.start = pd0; s.stop = pd0 + x->shape[2]; s.step = 1; s.mask = 4;
            } else {
                s.start = 0; s.stop = 0; s.step = 1; s.mask = 7;
            }
        }
        return make_getitem(df, std::move(vs));
    }
    static auto make_bwd = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int64, int64, int, int64, int64, int64>("fast_pad4d_bwd");
    if (ndim == 3) {
        return make_bwd(df, 1, x->shape[2], pl, pr, 0, 0, mode, 0, 0, 0);
    } else if (ndim == 4) {
        return make_bwd(df, x->shape[2], x->shape[3], pl, pr, pt, pb, mode, 0, 0, 0);
    }
    return make_bwd(df, x->shape[3], x->shape[4], pl, pr, pt, pb, mode, x->shape[2], pd0, pd1);
}

} // namespace jittor
