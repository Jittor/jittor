#pragma once
#include "core/op.h"

namespace jittor {

// Pure geometry query. A missing bounded solution keeps the ordinary
// transposed convolution implementation in charge.
// @pyjt(miopen_conv_transpose2d_available)
bool miopen_conv_transpose2d_available(NanoVector input, NanoVector weight,
    NanoVector output, NanoString dtype, int device, NanoVector stride,
    NanoVector padding, NanoVector dilation, int groups);

struct MiopenConvTranspose2dOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* input;
    Var* weight;
    Var* result;
    NanoVector output_shape, stride, padding, dilation;
    int groups;

    MiopenConvTranspose2dOp(Var* input, Var* weight, NanoVector output_shape,
        NanoVector stride, NanoVector padding, NanoVector dilation, int groups);
    const char* name() const override { return "miopen_conv_transpose2d"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var*, Var*, Var*, int) override { return nullptr; }
};

} // namespace jittor
