#pragma once
#include "core/op.h"

namespace jittor {
// Pack a host span with the given tensor layout into disjoint dense storage.
// Both pointers start at the view's first element.
void pack_strided_cpu(const Var* x, const void* src, void* dst);

struct ContiguousOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* y;
    int cuda_copy_width = 1;
    int cuda_transpose_axis = -1;
    ContiguousOp(Var* x);
    void update_cuda_specialization();
    bool can_native_cuda_run() const;
    const char* name() const override { return "contiguous"; }
    void infer_shape() override;
    VarPtr grad(Var*, Var* dout, Var*, int) override;
    void run() override;
    DECLARE_jit_run;
};
}
