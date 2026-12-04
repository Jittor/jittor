#pragma once
#include "core/op.h"

namespace jittor {

struct MappedEmbeddingOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    int64 num_embeddings;
    int64 padding_idx;
    bool scale_grad_by_freq;
    bool backward;
    vector<Var*> operands, results;

    MappedEmbeddingOp(vector<Var*>&& tensors, int64 num_embeddings, int64 padding_idx, bool scale_grad_by_freq, bool backward=false);
    const char* name() const override { return "mapped_embedding"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
