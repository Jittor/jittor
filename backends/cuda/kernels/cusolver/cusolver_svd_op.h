// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// On-device batched SVD via cuSOLVER gesvd for float32, float64, complex64,
// and complex128. Handles m >= n directly and m < n via conjugate transpose.
struct CusolverSvdOp : Op {
    Var* a, * u, * s, * vh;
    bool full_matrices;
    // @attrs(multiple_outputs)
    CusolverSvdOp(Var* a, bool full_matrices);

    const char* name() const override { return "cusolver_svd"; }
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
