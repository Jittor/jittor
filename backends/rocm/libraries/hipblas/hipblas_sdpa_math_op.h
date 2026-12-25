#pragma once
#include "core/op.h"

namespace jittor {

// Dense FP32-opmath scaled dot-product attention, inference only. This is
// the math backend (materialized scores), not FlashAttention.
struct HipblasSdpaMathOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    static constexpr bool accepts_storage_strides = true;
    Var* q;
    Var* k;
    Var* v;
    Var* mask;
    Var* result;
    float64 qscale, kscale;
    bool is_causal;
    HipblasSdpaMathOp(Var* q, Var* k, Var* v, vector<Var*>&& masks,
        float64 qscale, float64 kscale, bool is_causal=false);
    const char* name() const override { return "hipblas_sdpa_math"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var*, Var*, Var*, int) override { return nullptr; }
};

} // namespace jittor
