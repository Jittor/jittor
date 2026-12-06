#pragma once
#include "core/op.h"

namespace jittor {
// FP32 GEMMs with in-place row epilogues and bounded scratch. The Python
// training Function owns autograd. Supplying a cotangent selects the backward.
struct HipblasAttentionRowsOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    static constexpr bool accepts_storage_strides = true;
    Var* a;
    Var* b;
    Var* v;
    Var* dy;
    Var* mask;
    Var* first;
    Var* second;
    Var* third;
    bool causal;
    float qscale, kscale;
    // @attrs(multiple_outputs)
    HipblasAttentionRowsOp(Var* a, Var* b, Var* v, vector<Var*>&& cotangents, bool causal, double qscale, double kscale, vector<Var*>&& masks={});
    const char* name() const override { return "hipblas_attention_rows"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var*, Var*, Var*, int) override { return nullptr; }
};
} // namespace jittor
