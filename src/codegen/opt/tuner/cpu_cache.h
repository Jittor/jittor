#pragma once

#include "codegen/opt/tuner/tuner.h"
#include "core/fused_op.h"
#include "core/var.h"

namespace jittor {

DECLARE_FLAG(int, l1_cache_size);

enum class CacheTraffic { Inputs, InputsAndOutputs };

inline void add_cpu_cache_candidates(
        Tuner& tuner, const FusedOp& op, int ranges, CacheTraffic traffic) {
    // FusedOp::var_index already gives each Var a single entry in vars.
    size_t bytes = 0;
    for (const auto& info : op.vars) {
        if (info.type == 0 || (info.type == 2 && traffic == CacheTraffic::InputsAndOutputs))
            bytes += info.var->dsize();
    }

    // Round the number of elements down to a power of two. A tiny or
    // disabled cache still needs a positive stride, even for a wide input.
    size_t capacity = std::max(1, l1_cache_size) / std::max<size_t>(1, bytes);
    int tile = 1;
    while (capacity > 1) {
        capacity >>= 1;
        tile *= 2;
    }
    tuner.add_candidate("split1", tile);
    tuner.add_candidate("order0", 0);
    tuner.add_candidate("order1", 1);
    for (int axis = 2; axis <= ranges; ++axis)
        tuner.add_candidate("order" + S(axis), 0);
}

} // namespace jittor
