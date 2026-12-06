#pragma once
#include "core/op.h"

namespace jittor {

struct HipfftRealOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *input, *output;
    int length;
    bool inverse;

    HipfftRealOp(Var* input, int length, bool inverse);
    const char* name() const override { return "hipfft_real"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
