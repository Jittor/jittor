#pragma once
#include "runtime/async_exec.h"

namespace jittor {

// The bindings this thread is inside of, innermost first, and the innermost
// one that is suspended in a call back into Python: the ones above it are
// running C++ now. Grouped into one struct so hot entries perform at most one
// TLS lookup instead of three.
struct GraphEntryState {
    GraphEntryScope* top_scope = nullptr;
    GraphEntryScope* suspended_at = nullptr;
    // All ones means no override. Zero explicitly suppresses attribution.
    uint64 active_origin = ~uint64(0);
    bool is_worker = false;
};

inline GraphEntryState& graph_entry_state() {
    static thread_local GraphEntryState state;
    return state;
}

} // namespace jittor
