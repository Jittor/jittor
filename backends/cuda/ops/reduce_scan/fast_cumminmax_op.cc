// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/reduce_scan/fast_cumminmax_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_cmm_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastCumminmaxOp::FastCumminmaxOp(Var* x, int d, bool is_min)
    : x(x), vals(nullptr), idxs(nullptr), dim(d), is_min(is_min) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cumminmax requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim > 0) << "fast_cumminmax requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_cumminmax dim out of range";
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<vector<VarPtr>, Var*, int, bool>("fast_cumminmax");
        auto res = ctor(xc.ptr, dim, is_min);
        forward(res[0]);
        forward(res[1]);
        return;
    }
    int dt = fast_cmm_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_cumminmax requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    vals = create_output(nullptr, x->dtype());
    idxs = create_output(nullptr, ns_int64);
    idxs->set_stop_grad();
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        idxs->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastCumminmaxOp::infer_shape() {
    vals->set_shape(x->shape);
    idxs->set_shape(x->shape);
}

void FastCumminmaxOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!x->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x->shape[i];
    int64_t dim_size = x->shape[dim];
    int64_t inner = 1;
    for (int i = dim + 1; i < ndim; ++i) inner *= x->shape[i];
    int dt = fast_cmm_dtype_id(x->dtype());
    if (dt == 0) {
        cuda_fast_cumminmax_f32(
            static_cast<const float*>(x->mem_ptr),
            static_cast<float*>(vals->mem_ptr),
            static_cast<int64_t*>(idxs->mem_ptr),
            outer, dim_size, inner, is_min ? 1 : 0);
    } else {
        cuda_fast_cumminmax_16f(
            x->mem_ptr, vals->mem_ptr,
            static_cast<int64_t*>(idxs->mem_ptr),
            outer, dim_size, inner, is_min ? 1 : 0, dt == 2 ? 1 : 0);
    }
#else
    USER_ERROR << "fast_cumminmax requires CUDA";
#endif
}

VarPtr FastCumminmaxOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    (void)v_index;
    if (out_v != vals) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

    // Accumulate FP16/BF16 scatter-add gradients in FP32 to prevent narrow
    // atomic saturation (e.g. BF16 at 256 / FP16 at 2048) and intermediate
    // cancellation overflow on long winning runs.
    const bool widen_acc = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    const NanoString acc_dt = widen_acc ? ns_float32 : x->dtype();
    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != acc_dt) {
        df_h = make_unary(dout, acc_dt);
        df = df_h.ptr;
    }
    int ndim = static_cast<int>(x->shape.size());
    string args = "(";
    for (int i = 0; i < ndim; ++i) {
        if (i) args += ",";
        args += "i" + S(i);
    }
    args += ")";
    vector<string> coords;
    coords.reserve(ndim);
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) coords.push_back("@e0" + args);
        else coords.push_back("i" + S(i));
    }
    VarPtr dx = make_reindex_reduce(df, ns_add, x->shape, std::move(coords), {}, vector<Var*>{idxs});
    if (widen_acc) {
        return make_unary(dx.ptr, x->dtype());
    }
    return dx;
}

} // namespace jittor
