#pragma once
#include "core/op.h"

namespace jittor {

struct RocprimArgsortOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x;
    Var* input_indices;
    Var* offsets;
    Var* indices;
    Var* values;
    bool descending;
    bool standard_indices = true;
    // @attrs(multiple_outputs)
    RocprimArgsortOp(Var* input, Var* input_indices, Var* offsets, bool descending,
                    NanoString dtype, bool uniform_rows);
    const char* name() const override { return "rocprim_argsort"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
};

} // namespace jittor
