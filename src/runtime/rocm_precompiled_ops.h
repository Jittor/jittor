#pragma once
#include "core/common.h"

namespace jittor {

// Host-only ABI shared with the separately compiled HIP extension.
enum class RocmPrecompiledKind : uint8_t {
    None, UnaryFp, Predicate, BitwiseUnary, BinaryFp, Compare,
    BitwiseBinary, Where, ReduceLastdim, ReduceProd, ReduceStrided,
};
struct RocmPrecompiledCall {
    RocmPrecompiledKind kind;
    int op, dtype, extra;
    int64_t n, width, inner;
    const void *a, *b, *c;
    void* out;
};
using RocmPrecompiledLaunch = int (*)(const RocmPrecompiledCall&, void* stream);
constexpr int rocm_precompiled_abi = 1;

// @pyjt(_bind_rocm_precompiled_ops)
void bind_rocm_precompiled_ops(int abi, uint64 launcher);
// @pyjt(_rocm_precompiled_launch_count)
int64 rocm_precompiled_launch_count();
#ifdef IS_ROCM
RocmPrecompiledLaunch rocm_precompiled_launcher();
void launch_rocm_precompiled(const RocmPrecompiledCall& call, void* stream);
#endif

} // namespace jittor
