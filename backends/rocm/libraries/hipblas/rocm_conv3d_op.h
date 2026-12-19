#pragma once
#include "core/op.h"

namespace jittor {

// @pyjt(rocm_volume_has_fp64)
bool rocm_volume_has_fp64(int device);

// direction 0: (x,w)->y, 1: (dy,w)->dx, 2: (dy,x)->dw.
struct RocmConv3dOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *a, *b, *result;
    NanoVector output_shape, stride, padding, dilation;
    int64 groups;
    int direction;

    RocmConv3dOp(Var* a, Var* b, NanoVector output_shape, NanoVector stride,
                 NanoVector padding, NanoVector dilation, int64 groups, int direction);
    const char* name() const override { return "rocm_conv3d"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
};

} // namespace jittor
