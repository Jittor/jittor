// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <limits>
#include "ops/indexing/fast_shape_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

static inline int fast_shape_fp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastShapeOp::FastShapeOp(Var* x, int p0, int64 p1, int mode)
    : x(x), out(nullptr), param0(p0), param1(p1), mode(mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_shape requires CUDA";
    USER_CHECK(mode >= 0 && mode <= 6) << "fast_shape invalid mode";
    int ndim = static_cast<int>(x->shape.size());
    int eb = static_cast<int>(x->dsize());
    USER_CHECK(eb == 1 || eb == 2 || eb == 4 || eb == 8) << "fast_shape unsupported element size";
    if (mode == 0 || mode == 1) {
        USER_CHECK(ndim >= 1) << "flip/roll requires rank >= 1";
        if (param0 < 0) param0 += ndim;
        USER_CHECK(param0 >= 0 && param0 < ndim) << "flip/roll dim out of range";
    } else if (mode == 2 || mode == 3) {
        USER_CHECK(ndim >= 2) << "triu/tril requires rank >= 2";
        USER_CHECK(eb == 2 || eb == 4) << "triu/tril fast path requires 2/4-byte dtype";
    } else if (mode == 4) {
        USER_CHECK(ndim == 2) << "trace requires 2D input";
        USER_CHECK(fast_shape_fp_dtype_id(x->dtype()) >= 0) << "trace requires float32/float16/bfloat16";
    } else if (mode == 5) {
        USER_CHECK(ndim == 1) << "diag_1d_to_2d requires 1D input";
    } else if (mode == 6) {
        USER_CHECK(ndim >= 2) << "diagonal_last2 requires rank >= 2";
    }
    if (!x->is_contiguous()) {
        VarPtr xc = contiguous_storage(x);
        static auto ctor = op_constructor<VarPtr, Var*, int, int64, int>("fast_shape");
        forward(ctor(xc.ptr, param0, param1, mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
}

void FastShapeOp::infer_shape() {
    int ndim = static_cast<int>(x->shape.size());
    if (mode <= 3) {
        out->set_shape(x->shape);
    } else if (mode == 4) {
        out->set_shape({});
    } else if (mode == 5) {
        int64 n = x->shape[0];
        USER_CHECK(param1 != std::numeric_limits<int64>::min())
            << "fast_shape diag offset overflow";
        int64 abs_d = param1 >= 0 ? param1 : -param1;
        USER_CHECK(n <= std::numeric_limits<int64>::max() - abs_d)
            << "fast_shape diag output dimension overflow";
        int64 out_n = n + abs_d;
        const int64 eb = static_cast<int64>(x->dsize());
        USER_CHECK(out_n == 0 || (out_n <= std::numeric_limits<int64>::max() / out_n
                && (out_n * out_n) <= std::numeric_limits<int64>::max() / eb))
            << "fast_shape diag output byte size overflow";
        NanoVector oshape;
        oshape.push_back_check_overflow(out_n);
        oshape.push_back_check_overflow(out_n);
        out->set_shape(oshape);
    } else {
        int64 rows = x->shape[ndim - 2];
        int64 cols = x->shape[ndim - 1];
        int64 offset = param1;
        int64 dlen = 0;
        if (offset >= 0) {
            dlen = (offset >= cols) ? 0 : std::min<int64>(rows, cols - offset);
        } else if (offset != std::numeric_limits<int64>::min() && -offset < rows) {
            dlen = std::min<int64>(rows + offset, cols);
        }
        NanoVector oshape;
        for (int i = 0; i < ndim - 2; ++i) oshape.push_back(x->shape[i]);
        oshape.push_back(dlen);
        out->set_shape(oshape);
    }
}

void FastShapeOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num && mode != 4 && mode != 5) return;
    int ndim = static_cast<int>(x->shape.size());
    int eb = static_cast<int>(x->dsize());
    if (mode == 0 || mode == 1) {
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < param0; ++i) outer *= x->shape[i];
        for (int i = param0 + 1; i < ndim; ++i) inner *= x->shape[i];
        if (mode == 0) {
            cuda_fast_flip_1d(x->mem_ptr, out->mem_ptr, outer, x->shape[param0], inner, eb);
        } else {
            cuda_fast_roll_1d(x->mem_ptr, out->mem_ptr, outer, x->shape[param0], inner, param1, eb);
        }
    } else if (mode == 2 || mode == 3) {
        int64_t batch = 1;
        for (int i = 0; i < ndim - 2; ++i) batch *= x->shape[i];
        int64_t rows = x->shape[ndim - 2];
        int64_t cols = x->shape[ndim - 1];
        int is_lower = (mode == 3) ? 1 : 0;
        if (eb == 4) {
            cuda_fast_triu_tril_u32(x->mem_ptr, out->mem_ptr, batch, rows, cols, param1, is_lower);
        } else {
            cuda_fast_triu_tril_16f(x->mem_ptr, out->mem_ptr, batch, rows, cols, param1, is_lower);
        }
    } else if (mode == 4) {
        int64_t size = std::min<int64_t>(x->shape[0], x->shape[1]);
        int64_t stride = x->shape[1] + 1;
        if (size <= 0) {
            int dev = out->device_id >= 0 ? out->device_id : current_device();
            cuda_fill_bytes(out->mem_ptr, Device{BackendId::Cuda, dev}, 0, static_cast<size_t>(eb));
            return;
        }
        cuda_fast_trace_t(x->mem_ptr, out->mem_ptr, size, stride, fast_shape_fp_dtype_id(x->dtype()));
    } else if (mode == 5) {
        cuda_fast_diag_1d_to_2d(x->mem_ptr, out->mem_ptr, x->shape[0], param1, eb);
    } else {
        int64_t batch = 1;
        for (int i = 0; i < ndim - 2; ++i) batch *= x->shape[i];
        int64_t rows = x->shape[ndim - 2];
        int64_t cols = x->shape[ndim - 1];
        int64_t dlen = out->shape[out->shape.size() - 1];
        cuda_fast_diagonal_last2(x->mem_ptr, out->mem_ptr, batch, rows, cols, param1, dlen, eb);
    }
#else
    USER_ERROR << "fast_shape requires CUDA";
#endif
}

VarPtr FastShapeOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    (void)v_index;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_shape = op_constructor<VarPtr, Var*, int, int64, int>("fast_shape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

    VarPtr df_h;
    Var* df = dout;
    if (dout->dtype() != x->dtype()) {
        df_h = make_unary(dout, x->dtype());
        df = df_h.ptr;
    }
    if (mode == 0) return make_shape(df, param0, 0, 0);
    if (mode == 1) {
        int64 dsz = x->shape[param0];
        int64 rev_shift = 0;
        if (dsz > 0) {
            int64 rem = param1 % dsz;
            if (rem < 0) rem += dsz;
            rev_shift = (rem == 0) ? 0 : (dsz - rem);
        }
        return make_shape(df, param0, rev_shift, 1);
    }
    if (mode == 2 || mode == 3) return make_shape(df, 0, param1, mode);
    if (mode == 4) {
        int64 d = std::min<int64>(x->shape[0], x->shape[1]);
        VarPtr diag_v = make_broadcast(df, NanoVector(d), NanoVector());
        return make_reindex_reduce(diag_v.ptr, ns_add, x->shape, vector<string>{"i0", "i0"}, {}, {});
    }
    if (mode == 5) {
        return make_shape(df, 0, param1, 6);
    }
    // mode == 6: diagonal_last2 backward -> scatter into x->shape
    if (out_v->num == 0 || x->num == 0) {
        static auto make_number = op_constructor<VarPtr, float, Var*>("number");
        return make_number(0.0f, x);
    }
    int ndim = static_cast<int>(x->shape.size());
    int64 row_off = param1 < 0 ? -param1 : 0;
    int64 col_off = param1 > 0 ? param1 : 0;
    vector<string> coords;
    coords.reserve(ndim);
    for (int i = 0; i < ndim - 2; ++i) coords.push_back("i" + S(i));
    string dvar = "i" + S(ndim - 2);
    coords.push_back(row_off ? (dvar + "+" + S(row_off)) : dvar);
    coords.push_back(col_off ? (dvar + "+" + S(col_off)) : dvar);
    return make_reindex_reduce(df, ns_add, x->shape, std::move(coords), {}, {});
}

} // namespace jittor
