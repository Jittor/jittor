// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// On-device batched Cholesky factorization returning both the triangular
// factor and per-batch int32 potrf status from the same cuSOLVER call.
struct CusolverCholeskyExOp : Op {
    Var* a, * out, * info;
    bool upper;
    // @attrs(multiple_outputs)
    CusolverCholeskyExOp(Var* a, bool upper);

    const char* name() const override { return "cusolver_cholesky_ex"; }
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
