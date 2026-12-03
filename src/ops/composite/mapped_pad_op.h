#pragma once
#include "core/op.h"

namespace jittor {

struct MappedPadOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    vector<Var*> operands;
    NanoVector widths;
    string mode;
    double value;
    int64 integer_value;
    bool backward;
    Var* result;

    MappedPadOp(vector<Var*>&& tensors, NanoVector widths, string mode, double value, bool backward, int64 integer_value=0);
    const char* name() const override { return "mapped_pad"; }
    void infer_shape() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
};

} // namespace jittor
