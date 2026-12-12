#pragma once
#include "core/op.h"

namespace jittor {

// @pyjt(hipfft_has_plan_scale)
bool hipfft_has_plan_scale();

struct HipfftRealOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *input, *output;
    int length;
    bool inverse;
    double scale;

    HipfftRealOp(Var* input, int length, bool inverse, double scale=1.0);
    const char* name() const override { return "hipfft_real"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
