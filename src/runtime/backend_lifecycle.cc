#include "runtime/backend_lifecycle.h"
#include "runtime/backend.h"
#include <atomic>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace jittor {
namespace {
int64 process_id() {
#if defined(_WIN32)
    return int64(_getpid());
#else
    return int64(getpid());
#endif
}
// 0 before initialization, positive while ready, negative after shutdown.
// Keep the original PID even after shutdown so a fork cannot reopen the owner.
std::atomic<int64> acl_owner{0};
}

void publish_acl_initialization(bool ready) {
    acl_owner.store(ready ? process_id() : -process_id(), std::memory_order_release);
}

vector<int64> backend_initialization_state(const string& name) {
    USER_CHECK(name == "acl") << "Only the ACL backend exposes passive initialization state";
    const auto owner = acl_owner.load(std::memory_order_acquire);
    return {owner < 0 ? -owner : owner, owner == process_id() ? 1 : 0};
}

void backend_initialize(const string& name) {
    const auto state = backend_initialization_state(name);
    USER_CHECK(!state[0] || state[0] == process_id())
        << "Cannot re-initialize NPU in forked subprocess. Use spawn";
    // Device discovery is the existing ACL initialization owner.
    USER_CHECK(backend_device_count(name) > 0 && backend_initialization_state(name)[1])
        << "The ACL backend did not initialize an available device";
}

} // namespace jittor
