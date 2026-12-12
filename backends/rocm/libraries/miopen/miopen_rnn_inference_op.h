#pragma once
#include "core/op.h"

namespace jittor {

// Optional MIOpen provider: query and cache bounded descriptor geometry, never
// cache parameter contents. Unsupported SDK geometries retain the generic RNN.
// @pyjt(miopen_rnn_inference_available)
bool miopen_rnn_inference_available(int device, int mode, int seq, int batch,
    int input_size, int hidden_size, int num_layers, bool bias);

struct MiopenRnnInferenceOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x;
    Var* y;
    Var* hy;
    Var* cy;
    vector<Var*> states, parameters;
    int mode, hidden_size, num_layers;
    bool bias;
    // @attrs(multiple_outputs)
    MiopenRnnInferenceOp(Var* x, vector<Var*>&& states, vector<Var*>&& parameters,
        int mode, int hidden_size, int num_layers, bool bias);
    const char* name() const override { return "miopen_rnn_inference"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var*, Var*, Var*, int) override { return nullptr; }
};

} // namespace jittor
