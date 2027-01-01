#pragma once
#include "core/common.h"
#include <map>
#include <random>
#include <type_traits>

namespace jittor {

// Both minstd engines map zero to one. Redirect zero to max() so common
// seeds 0 and 1 differ, at the cost of a collision with max(). This only
// changes fresh draws, not the public seed or restored engine snapshots.
inline uint64 cpu_engine_seed(uint64 seed) {
    using Engine = std::default_random_engine;
    if (seed == 0 && (std::is_same<Engine, std::minstd_rand0>::value ||
                      std::is_same<Engine, std::minstd_rand>::value))
        return Engine::max();
    return seed;
}

struct AclRngStream {
    uint64 seed = 0;
    int64 offset = 0;
};

// Torch-style CPU normal draws are owned and checkpointed alongside the
// existing CPU engine. Keep the extra stream lazy for native-only callers.
struct TorchCpuNormal {
    explicit TorchCpuNormal(uint64 seed) : engine(static_cast<uint32>(seed)) {}
    std::mt19937 engine;
    bool has_spare = false;
    double spare = 0;
};

// One physical owner. Host and each visible ACL device have independent state;
// default device streams inherit the last global seed until explicitly seeded.
struct RuntimeRngState {
    uint64 global_seed = 0;
    uint64 host_seed = 0;
    std::default_random_engine host_engine;
    shared_ptr<TorchCpuNormal> host_torch_normal;
    std::map<int, AclRngStream> acl_streams;
};

EXTERN_LIB RuntimeRngState& runtime_rng_state();
EXTERN_LIB void note_rng_op_enqueued();
EXTERN_LIB uint64 rng_op_enqueued_gen();
EXTERN_LIB void note_rng_ops_flushed(uint64 up_to_gen);
// Shared CPU state wire format for the global and explicitly owned engines.
// Parsing is pure and commits neither engine until every field is validated.
EXTERN_LIB string encode_cpu_rng_state(uint64 seed, const std::default_random_engine& engine,
                                      const shared_ptr<TorchCpuNormal>& normal = {});
EXTERN_LIB void decode_cpu_rng_state(const string& payload, uint64& seed,
                                     std::default_random_engine& engine,
                                     shared_ptr<TorchCpuNormal>& normal);
EXTERN_LIB void fill_torch_cpu_normal(TorchCpuNormal& state, void* output, int64 size, bool is_double);
struct AclRngSpan { int64 seed; int64 offset; };
// Atomically reserves counters from the selected device stream. Callers may
// already own the executor (kernel launchers) or enter from a host generator.
EXTERN_LIB AclRngSpan reserve_acl_random(int device, int64 elements);

// Internal activation replay only. Flush lazy draws and finish host-side
// reservations without waiting for unrelated device work to complete.
// @pyjt(_checkpoint_cpu_rng_state)
string checkpoint_cpu_rng_state();
// @pyjt(_set_checkpoint_cpu_rng_state)
void set_checkpoint_cpu_rng_state(const string& state);

// These checkpoint APIs are synchronized state operations, not passive
// jt.introspection getters. Payloads are versioned and runtime-format specific.
// backend is exactly "cpu" or "acl"; cpu device is 0, -1 selects current ACL.
// @pyjt(rng_state)
string rng_state(const string& backend, int device=-1);
// @pyjt(set_rng_state)
void set_rng_state(const string& backend, const string& state, int device=-1);
// @pyjt(rng_states)
vector<string> rng_states(const string& backend);
// Validate every payload before changing any stream.
// @pyjt(set_rng_states)
void set_rng_states(const string& backend, const vector<string>& states);
// @pyjt(rng_initial_seed)
uint64 rng_initial_seed(const string& backend, int device=-1);
// @pyjt(rng_manual_seed)
void rng_manual_seed(const string& backend, uint64 seed, int device=-1);
// @pyjt(rng_manual_seed_all)
void rng_manual_seed_all(const string& backend, uint64 seed);

// Reserve a reproducible (seed, step) token from live backend RNG state so
// sequential captures diverge and any explicit reseed (including A -> A) resets.
// @pyjt(_reserve_live_rng_token)
vector<uint64> reserve_live_rng_token(const string& backend, int device=-1);

} // namespace jittor
