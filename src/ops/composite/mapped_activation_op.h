#pragma once
#include "core/op.h"

namespace jittor {

struct MappedActivationOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    string kind;
    int option;
    bool backward;
    double first, second;
    vector<Var*> operands, results;

    MappedActivationOp(vector<Var*>&& tensors, string kind, int option, bool backward=false, double first=0., double second=0.);
    const char* name() const override { return "mapped_activation"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
