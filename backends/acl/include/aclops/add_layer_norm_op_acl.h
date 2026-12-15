#pragma once
#include "core/var.h"

namespace jittor
{
    // Vectorized AscendC FP32 LayerNorm and fused Residual Add + LayerNorm
    // forward/backward fast paths. Return false without side effects when an
    // input layout/dtype/width is outside the fast path or the ccec toolchain
    // is unavailable, so callers fall back to ACLNN.
    bool try_run_ascendc_layer_norm_fwd(
        Var *x1, Var *x2, Var *gamma, Var *beta,
        Var *y, Var *mean, Var *rstd, Var *x_out, double eps);

    bool try_run_ascendc_layer_norm_bwd(
        Var *dy, Var *x, Var *mean, Var *rstd, Var *gamma, Var *dsum,
        Var *dx, Var *dg, Var *db);
}
