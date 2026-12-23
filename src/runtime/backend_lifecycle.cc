#include "runtime/backend_lifecycle.h"
#include <algorithm>
#include <atomic>
#include <stdexcept>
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
std::atomic<BackendFrontendInitializer> frontend_initializer{nullptr};
std::atomic<int64> frontend_complete_pid{0};
}

void register_backend_frontend_initializer(BackendFrontendInitializer callback) {
    if (!callback) throw std::invalid_argument("NPU frontend initializer must not be null");
    auto expected = static_cast<BackendFrontendInitializer>(nullptr);
    if (!frontend_initializer.compare_exchange_strong(expected, callback) && expected != callback)
        throw std::runtime_error("A different NPU frontend initializer is already registered");
}

vector<int64> backend_initialization_state(const string& name) {
    // An absent backend answers unavailable, not a build-flag prediction.
    auto names = backend_registry().names();
    if (std::find(names.begin(), names.end(), name) == names.end()) return {0, 0};
    const auto& ops = backend_registry().get(name);
    if (!ops.initialization_state) return {0, 0};
    const auto status = ops.initialization_state();
    return {status.pid, status.ready ? 1 : 0};
}

void backend_initialize(const string& name) {
    const auto& ops = backend_registry().get(name);
    if (!ops.initialize || !ops.initialization_state)
        throw std::runtime_error("Backend has no native initialization lifecycle owner");
    ops.initialize();
    auto status = ops.initialization_state();
    if (!status.ready || status.pid != process_id())
        throw std::runtime_error("Backend initialization did not publish this PID as ready");
}

void backend_frontend_initialized() {
    const auto status = backend_initialization_state("acl");
    if (!status[1] || status[0] != process_id())
        throw std::runtime_error("Cannot publish NPU frontend before native initialization");
    frontend_complete_pid.store(process_id(), std::memory_order_release);
}

void backend_prepare_work(BackendId backend) {
    if (backend != BackendId::Acl) return;
    auto callback = frontend_initializer.load(std::memory_order_acquire);
    if (!callback) return; // Genuine Jittor without a Torch facade has no Python queue.
    if (frontend_complete_pid.load(std::memory_order_acquire) == process_id()) return;
    callback(); // Binding owner requires an already-held GIL; no implicit acquisition.
}

} // namespace jittor
