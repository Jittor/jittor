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
    string binary_path, kernel_name;
    int length, heads, group, bm, warps, shared;
    bool is_causal, short_strided, token_major, token_output;
    HipblasTritonCausalOp(Var* q, Var* k, Var* v, string binary_path,
        string kernel_name, int length, int heads, int group, int bm, int warps, int shared, bool is_causal=true, bool short_strided=false, bool token_major=false, bool token_output=false);
    static VarPtr forward_before_construct(Var* q, Var* k, Var* v, string binary_path,
        string kernel_name, int length, int heads, int group, int bm, int warps,
        int shared, bool is_causal, bool short_strided, bool token_major, bool token_output);
    const char* name() const override { return "hipblas_triton_causal"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var*, Var*, Var*, int) override { return nullptr; }
};

} // namespace jittor
