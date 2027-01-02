// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <climits>
#include <string>
#include "core/op.h"
#include "core/var.h"

namespace jittor {

// Batched CUDA FP32 linear algebra modes for FastLinalgOp & BackendOpSlot::Linalg.
enum FastLinalgMode : int {
    kFastLinalgSolve    = 0, // (A, B) -> X
    kFastLinalgInv      = 1, // (A) -> inv(A)
    kFastLinalgDet      = 2, // (A, arg=keep_2d_unit) -> det(A)
    kFastLinalgSlogdet  = 3, // (A, arg=keep_2d_unit) -> (sign, logabsdet)
    kFastLinalgCholesky = 4, // (A) -> L
    kFastLinalgQr       = 5, // (A, arg=0:reduced|1:complete|2:r) -> (Q, R)
    kFastLinalgSvd      = 6, // (A) -> (U, S, Vh) reduced SVD
};

struct FastLinalgShapeSpec {
    int64 batch = 1;
    int64 M = 0;
    int64 N = 0;
    int64 K = 0;
    int n_outputs = 0;
    NanoVector out_shapes[3];
    bool out_is_scalar[3] = {false, false, false};
};

inline bool fast_linalg_validate_shapes(
    const Var* a, const Var* b, int mode, int arg, FastLinalgShapeSpec& spec
) {
    if (!a || a->dtype() != ns_float32) return false;
    const int nd = static_cast<int>(a->shape.size());
    if (nd < 2) return false;
    spec = FastLinalgShapeSpec{};

    if (mode == kFastLinalgSolve) {
        if (!b || b->dtype() != ns_float32) return false;
        const int bnd = static_cast<int>(b->shape.size());
        const int64 N = a->shape[nd - 1];
        if (a->shape[nd - 2] != N || N <= 0) return false;
        const bool vec_rhs = (bnd == nd - 1);
        if (!vec_rhs && bnd != nd) return false;
        int64 batch = 1;
        for (int i = 0; i < nd - 2; ++i) {
            const int64 d = a->shape[i];
            if (d <= 0 || b->shape[i] != d || d > INT64_MAX / batch) return false;
            batch *= d;
        }
        if (b->shape[nd - 2] != N) return false;
        const int64 K = vec_rhs ? 1 : b->shape[nd - 1];
        if (K <= 0) return false;
        spec.batch = batch;
        spec.M = N;
        spec.N = N;
        spec.K = K;
        spec.n_outputs = 1;
        spec.out_shapes[0] = b->shape;
        return true;
    }

    if (b != nullptr) return false;
    const int64 M = a->shape[nd - 2];
    const int64 N = a->shape[nd - 1];
    if (M <= 0 || N <= 0) return false;

    NanoVector batch_dims;
    int64 batch = 1;
    for (int i = 0; i < nd - 2; ++i) {
        const int64 d = a->shape[i];
        if (d <= 0 || d > INT64_MAX / batch) return false;
        batch *= d;
        batch_dims.push_back(d);
    }
    spec.batch = batch;
    spec.M = M;
    spec.N = N;

    if (mode == kFastLinalgInv || mode == kFastLinalgCholesky) {
        if (M != N) return false;
        spec.n_outputs = 1;
        spec.out_shapes[0] = a->shape;
        return true;
    }
    if (mode == kFastLinalgDet || mode == kFastLinalgSlogdet) {
        if (M != N) return false;
        const bool keep_2d_unit = (arg != 0);
        const bool is_scalar = (!keep_2d_unit && nd == 2);
        NanoVector out_shape = batch_dims;
        if (keep_2d_unit && nd == 2) out_shape.push_back(1);
        spec.n_outputs = (mode == kFastLinalgDet) ? 1 : 2;
        spec.out_shapes[0] = out_shape;
        spec.out_is_scalar[0] = is_scalar;
        if (mode == kFastLinalgSlogdet) {
            spec.out_shapes[1] = out_shape;
            spec.out_is_scalar[1] = is_scalar;
        }
        return true;
    }
    if (mode == kFastLinalgQr) {
        if (arg < 0 || arg > 2) return false;
        const int64 K = (M < N) ? M : N;
        const int64 q_cols = (arg == 1) ? M : K;
        const int64 r_rows = (arg == 1) ? M : K;
        spec.K = K;
        NanoVector rs = batch_dims;
        rs.push_back(r_rows);
        rs.push_back(N);
        if (arg == 2) {
            spec.n_outputs = 1;
            spec.out_shapes[0] = rs;
            return true;
        }
        spec.n_outputs = 2;
        NanoVector qs = batch_dims;
        qs.push_back(M);
        qs.push_back(q_cols);
        spec.out_shapes[0] = qs;
        spec.out_shapes[1] = rs;
        return true;
    }
    if (mode == kFastLinalgSvd) {
        const int64 K = (M < N) ? M : N;
        spec.K = K;
        spec.n_outputs = 3;
        NanoVector us = batch_dims;
        us.push_back(M);
        us.push_back(K);
        NanoVector ss = batch_dims;
        ss.push_back(K);
        NanoVector vhs = batch_dims;
        vhs.push_back(K);
        vhs.push_back(N);
        spec.out_shapes[0] = us;
        spec.out_shapes[1] = ss;
        spec.out_shapes[2] = vhs;
        return true;
    }
    return false;
}

[[noreturn]] inline void throw_fast_linalg_error(const char* msg, int rc, int64 batch) {
    if (batch > 1) {
        int bad = -1 - rc;
        throw UserLinAlgError(
            string(msg) + " (matrix " + std::to_string(bad) + " of the batch)");
    }
    throw UserLinAlgError(msg);
}

// Unified native CUDA batched FP32 linalg op (shared-memory fast path +
// lazy dlopen cuSOLVER fallback, zero CuPy dependency). Higher-order
// analytic adjoints remain owned by python/jittor/linalg Functions.
struct FastLinalgOp : Op {
    Var* a;
    Var* b;
    Var* out0;
    Var* out1;
    Var* out2;
    int mode;
    int arg;
    int n_outputs;

    // @attrs(multiple_outputs)
    FastLinalgOp(Var* a, int mode, int arg = 0);
    // @attrs(multiple_outputs)
    FastLinalgOp(Var* a, Var* b, int mode, int arg = 0);

    const char* name() const override { return "fast_linalg"; }
    void infer_shape() override;
    void run() override;

private:
    void init_common();
};

} // namespace jittor
