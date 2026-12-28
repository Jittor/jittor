#pragma once
#include "core/op.h"

namespace jittor {

// Forward and its adjoint share the packed layout and the offsets input.
// In the adjoint, input is dy and the result shape restores the token axis.
struct SegmentedOp : Op {
    Var *input, *offsets, *result;
    int mode;
    NanoVector packed;
    bool backward = false;
    vector<Var*> saved;

    SegmentedOp(Var* input, Var* offsets, int mode);
    // @pybind(None)
    SegmentedOp(Var* input, Var* offsets, int mode, NanoVector packed, vector<Var*>&& saved);

    const char* name() const override { return "segmented"; }
    bool needs_concrete_shapes_for_grad() const override { return pending_dynamic_inputs; }
    void infer_shape() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
};

} // namespace jittor
