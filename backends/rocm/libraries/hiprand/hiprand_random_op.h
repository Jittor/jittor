#pragma once
#include "core/op.h"
#include "runtime/random_generator.h"

namespace jittor {

// @pyjt(curand_generator_offset)
int64 curand_generator_offset(int device=-1);
// @pyjt(curand_generator_seed)
uint64 curand_generator_seed(int device=-1);
// @pyjt(curand_restore_state)
void curand_restore_state(int device, uint64 seed, int64 offset);
// @pyjt(curand_reserve_philox)
vector<int64> curand_reserve_philox(int64 increment);

struct HiprandRandomOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* output;
    bool normal;
    bool from_generator = false;
    bool preserve_rng = false;
    bool has_run = false;
    int64 raw_count = 0;
    uint64 seed, offset;

    HiprandRandomOp(NanoVector shape, NanoString dtype=ns_float32, NanoString type=ns_uniform, RandomGenerator* generator=nullptr);
    const char* name() const override { return "hiprand_random"; }
    void run() override;
};

} // namespace jittor
