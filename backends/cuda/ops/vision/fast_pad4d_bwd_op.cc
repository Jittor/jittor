// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/vision/fast_pad4d_bwd_op.h"
#include <limits>
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_padb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_float64) return 3;
    return -1;
}

FastPad4dBwdOp::FastPad4dBwdOp(
    Var* dy, int64 H, int64 W, int64 pl, int64 pr, int64 pt, int64 pb, int mode,
    int64 D, int64 pd0, int64 pd1
) : dy(dy), dx(nullptr), D(D), H(H), W(W), pl(pl), pr(pr), pt(pt), pb(pb), pd0(pd0), pd1(pd1), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_pad4d_bwd requires CUDA";
    const int ndim = static_cast<int>(dy->shape.size());
    USER_CHECK(ndim >= 3 && ndim <= 5) << "fast_pad4d_bwd requires 3D/4D/5D dy";
    USER_CHECK(mode >= 0 && mode <= 3) << "fast_pad4d_bwd invalid mode";
    USER_CHECK(pl >= 0 && pr >= 0 && pt >= 0 && pb >= 0 && pd0 >= 0 && pd1 >= 0)
        << "fast_pad4d_bwd requires non-negative pads";
    if (ndim == 3) {
        USER_CHECK(H == 1 && pt == 0 && pb == 0 && D == 0 && pd0 == 0 && pd1 == 0)
            << "fast_pad4d_bwd 3D expects H==1 and zero H/D pads";
    } else if (ndim == 4) {
        USER_CHECK(D == 0 && pd0 == 0 && pd1 == 0)
            << "fast_pad4d_bwd 4D expects zero depth dims/pads";
    }
    const int64 eff_D = (ndim == 5) ? D : 1;
    auto sum_fits_i32 = [](int64 base, int64 a, int64 b) -> bool {
        constexpr int64 kMax = std::numeric_limits<int>::max();
        return base >= 0 && a >= 0 && b >= 0 && base <= kMax && a <= kMax - base && b <= kMax - (base + a);
    };
    USER_CHECK(sum_fits_i32(W, pl, pr) && sum_fits_i32(H, pt, pb) && sum_fits_i32(eff_D, pd0, pd1))
        << "fast_pad4d_bwd spatial dims exceed int32 range";
    USER_CHECK(dy->shape[ndim - 1] == W + pl + pr) << "fast_pad4d_bwd dy width mismatch";
    if (ndim >= 4) USER_CHECK(dy->shape[ndim - 2] == H + pt + pb) << "fast_pad4d_bwd dy height mismatch";
    if (ndim == 5) USER_CHECK(dy->shape[2] == D + pd0 + pd1) << "fast_pad4d_bwd dy depth mismatch";
    if (mode == 1) {
        USER_CHECK(W > 0 && H > 0 && eff_D > 0) << "fast_pad4d_bwd replicate requires positive spatial dims";
    } else if (mode == 2) {
        USER_CHECK(pl < W && pr < W) << "fast_pad4d_bwd reflect pad exceeds width";
        if (ndim >= 4) USER_CHECK(pt < H && pb < H) << "fast_pad4d_bwd reflect pad exceeds height";
        if (ndim == 5) USER_CHECK(pd0 < D && pd1 < D) << "fast_pad4d_bwd reflect pad exceeds depth";
    } else if (mode == 3) {
        USER_CHECK(W > 0 && pl <= W && pr <= W) << "fast_pad4d_bwd circular pad exceeds width";
        if (ndim >= 4) USER_CHECK(H > 0 && pt <= H && pb <= H) << "fast_pad4d_bwd circular pad exceeds height";
        if (ndim == 5) USER_CHECK(D > 0 && pd0 <= D && pd1 <= D) << "fast_pad4d_bwd circular pad exceeds depth";
    }
    if (!dy->is_contiguous()) {
        VarPtr dc = contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int64, int64, int, int64, int64, int64>("fast_pad4d_bwd");
        forward(ctor(dc.ptr, H, W, pl, pr, pt, pb, mode, D, pd0, pd1));
        return;
    }
    USER_CHECK(fast_padb_dtype_id(dy->dtype()) >= 0) << "fast_pad4d_bwd requires float32/float16/bfloat16/float64";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dy->dtype());
}

void FastPad4dBwdOp::infer_shape() {
    const int ndim = (int)dy->shape.size();
    if (ndim == 3) {
        dx->set_shape({dy->shape[0], dy->shape[1], W});
    } else if (ndim == 4) {
        dx->set_shape({dy->shape[0], dy->shape[1], H, W});
    } else {
        dx->set_shape({dy->shape[0], dy->shape[1], D, H, W});
    }
}

void FastPad4dBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!dx->num) return;
    const int ndim = (int)dy->shape.size();
    const int dt = fast_padb_dtype_id(dy->dtype());
    if (ndim == 3) {
        cuda_fast_pad_4d_bwd(
            dy->mem_ptr, dx->mem_ptr,
            dy->shape[0], dy->shape[1], 1, W,
            pl, pr, 0, 0, mode, dt);
    } else if (ndim == 4) {
        cuda_fast_pad_4d_bwd(
            dy->mem_ptr, dx->mem_ptr,
            dy->shape[0], dy->shape[1], H, W,
            pl, pr, pt, pb, mode, dt);
    } else {
        cuda_fast_pad_5d_bwd(
            dy->mem_ptr, dx->mem_ptr,
            dy->shape[0], dy->shape[1], D, H, W,
            pl, pr, pt, pb, pd0, pd1, mode, dt);
    }
#else
    USER_ERROR << "fast_pad4d_bwd requires CUDA";
#endif
}

VarPtr FastPad4dBwdOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_fwd = op_constructor<VarPtr, Var*, int64, int64, int64, int64, int, double, int64, int64>("fast_pad4d");
    return make_fwd(dout, pl, pr, pt, pb, mode, 0.0, pd0, pd1);
}

} // namespace jittor
