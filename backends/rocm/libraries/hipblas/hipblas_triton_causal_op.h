#pragma once
#include "core/op.h"

namespace jittor {

// Query the real device architecture; the optional Python compiler must not
// assume that every ROCm device can execute an HCU gfx928 code object.
// @pyjt(rocm_triton_causal_arch)
string rocm_triton_causal_arch(int device);

struct HipblasTritonCausalOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    static constexpr bool accepts_storage_strides = true;
    Var* q;
    Var* k;
    Var* v;
    Var* result;
    Var* saved_output;
    Var* lse;
    Var* dout;
    Var* second;
    Var* third;
    Var* delta;
    bool training = false;
    vector<string> paths, names;
    vector<int> tiles, shared_sizes, training_warps;
    float scale = 0;
    string binary_path, kernel_name;
    int length, heads, group, bm, warps, shared, key_length;
    bool is_causal, short_strided, token_major, token_output, aligned_buffers;
    HipblasTritonCausalOp(Var* q, Var* k, Var* v, string binary_path,
        string kernel_name, int length, int heads, int group, int bm, int warps, int shared, bool is_causal=true, bool short_strided=false, bool token_major=false, bool token_output=false, int key_length=0, bool aligned_buffers=false);
    static VarPtr forward_before_construct(Var* q, Var* k, Var* v, string binary_path,
        string kernel_name, int length, int heads, int group, int bm, int warps,
        int shared, bool is_causal, bool short_strided, bool token_major, bool token_output, int key_length, bool aligned_buffers);
    // @pybind(hipblas_triton_flash_train)
    // @attrs(multiple_outputs)
    HipblasTritonCausalOp(Var* q, Var* k, Var* v, vector<Var*>&& saved,
        vector<string> paths, vector<string> names, vector<int> tiles, vector<int> shared_sizes, double scale,
        vector<int> training_warps);
    void run_training();
    const char* name() const override { return "hipblas_triton_causal"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var*, Var*, Var*, int) override { return nullptr; }
};

} // namespace jittor
