#pragma once
#include "core/op.h"

namespace jittor {

struct MappedLogsumexpOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *input, *result;
    NanoVector axes;

    MappedLogsumexpOp(Var* input, NanoVector axes);
    const char* name() const override { return "mapped_logsumexp"; }
    void infer_shape() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
};

} // namespace jittor
