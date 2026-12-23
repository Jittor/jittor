#include "runtime/public_streams.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "core/var_holder.h"
#include "core/var.h"
#include "mem/allocator.h"
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <stdexcept>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace jittor {
DECLARE_FLAG(int, async_execution);
DECLARE_FLAG(int, use_sfrl_allocator);
DECLARE_FLAG(int, use_nfef_allocator);

namespace {
int process_id() {
#if defined(_WIN32)
    return _getpid();
#else
    return int(getpid());
#endif
}
struct PublicEvent;
struct PublicStream {
    uint64 id = 0;
    BackendStream native{};
    bool owned = false;
    size_t exposed = 0;
    vector<std::shared_ptr<PublicEvent>> waits;
};
struct PublicEvent {
    uint64 id = 0;
    BackendEvent native{};
    bool timing = false;
    size_t exposed = 0;
    // Keep a recorded stream alive, including through elapsed_time. The ACL
    // timing implementation checks the actual stream the events recorded on.
    std::shared_ptr<PublicStream> recorded_on;
};
struct RecordedAllocation {
    Allocation allocation;
    vector<BackendEvent> completion;
    vector<StreamUse> streams;
};
struct PublicStreams {
    std::recursive_mutex mutex;
    const int pid = process_id();
    const std::thread::id thread = std::this_thread::get_id();
    uint64 next = 1;
    std::atomic<bool> closed{false};
    std::map<uint64, std::shared_ptr<PublicStream>> streams;
    std::map<uint64, std::shared_ptr<PublicEvent>> events;
    std::map<int, uint64> defaults;
    vector<std::unique_ptr<RecordedAllocation>> allocations;
};
std::atomic<PublicStreams*> existing{nullptr};
std::atomic<size_t> recorded_allocations{0};
std::atomic<size_t> selected_streams{0};
thread_local std::map<int, std::shared_ptr<PublicStream>> selected;

void profile() {
    USER_CHECK(BackendOps::owns_public_streams(accelerator_backend_id()))
        << "Public NPU streams require the ACL backend";
    USER_CHECK(async_execution == 0)
        << "Public NPU streams currently require async_execution=0";
    USER_CHECK(use_sfrl_allocator && !use_nfef_allocator)
        << "Public NPU streams currently require the sharing SFRL allocator";
    USER_CHECK(!graph_capture_recording)
        << "Public NPU streams are not admitted during graph capture";
}
PublicStreams& owner() {
    static auto* value = [] {
        auto* state = new PublicStreams();
        existing.store(state, std::memory_order_release);
        return state;
    }();
    USER_CHECK(value->pid == process_id())
        << "Public NPU stream handles cannot be inherited across fork";
    USER_CHECK(value->thread == std::this_thread::get_id())
        << "Public NPU streams currently admit one calling thread";
    USER_CHECK(!value->closed) << "Public NPU streams have been shut down";
    return *value;
}
const BackendOps& native_ops() {
    const auto& ops = backend_ops(accelerator_backend_id());
    USER_CHECK(ops.supports_public_streams())
        << "Backend does not support native public streams and event queries";
    return ops;
}
void validate_device(int device) {
    const auto& ops = native_ops();
    USER_CHECK(device >= 0 && device < ops.device_count()) << "Invalid NPU stream device";
}
uint64 next_id(PublicStreams& state) {
    USER_CHECK(state.next && state.next != ~uint64(0)) << "Public NPU resource token exhausted";
    return state.next++;
}
std::shared_ptr<PublicStream> stream(PublicStreams& state, uint64 id) {
    auto found = state.streams.find(id);
    USER_CHECK(found != state.streams.end()) << "Unknown or released public NPU stream";
    return found->second;
}
std::shared_ptr<PublicEvent> event(PublicStreams& state, uint64 id) {
    auto found = state.events.find(id);
    USER_CHECK(found != state.events.end()) << "Unknown or released public NPU event";
    return found->second;
}
std::shared_ptr<PublicStream> default_stream(PublicStreams& state, int device) {
    validate_device(device);
    auto found = state.defaults.find(device);
    if (found != state.defaults.end()) return stream(state, found->second);
    auto value = std::make_shared<PublicStream>();
    value->id = next_id(state);
    value->native = native_ops().public_stream(device, false);
    USER_CHECK(value->native.handle) << "The default stream has no native handle";
    state.streams.emplace(value->id, value);
    state.defaults.emplace(device, value->id);
    return value;
}
void submit() {
    profile();
    // The executor entry serializes the shared lazy graph. This submits on the
    // OLD selection before a stream change; it does not wait for the device.
    sync_all(false);
}
void reap_allocations(PublicStreams& state, bool wait) {
    const auto& ops = native_ops();
    for (auto it = state.allocations.begin(); it != state.allocations.end();) {
        auto& held = **it;
        bool complete = true;
        for (auto event : held.completion) {
            if (!event.handle) continue;
            if (wait) ops.event_synchronize(event);
            else if (!ops.event_query(event)) complete = false;
        }
        if (complete) {
            for (auto& event : held.completion) {
                if (event.handle) ops.event_destroy(event);
                event.handle = nullptr;
            }
            // Erasing releases the exact allocator/pointer/span/token owner,
            // not whichever storage its former Var happens to name now.
            it = state.allocations.erase(it);
            recorded_allocations.fetch_sub(1, std::memory_order_release);
        } else ++it;
    }
}
void sweep(PublicStreams& state) {
    const auto& ops = native_ops();
    reap_allocations(state, false);
    // A queued stream wait retains its actual event until that stream is done.
    for (auto& item : state.streams)
        if (!item.second->waits.empty() && ops.stream_query(item.second->native))
            item.second->waits.clear();
    for (auto it = state.events.begin(); it != state.events.end();) {
        auto& value = it->second;
        if (!value->exposed && value.use_count() == 1) {
            if (value->native.handle) {
                ops.event_synchronize(value->native);
                ops.event_destroy(value->native);
            }
            it = state.events.erase(it);
        } else ++it;
    }
    for (auto it = state.streams.begin(); it != state.streams.end();) {
        auto& value = it->second;
        if (value->owned && !value->exposed && value.use_count() == 1) {
            ops.stream_synchronize(value->native);
            ops.stream_destroy(value->native);
            it = state.streams.erase(it);
        } else ++it;
    }
}
} // namespace

uint64 public_stream_create(int device) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    validate_device(device); sweep(state);
    auto value = std::make_shared<PublicStream>();
    value->id = next_id(state);
    value->native = native_ops().public_stream(device, true);
    value->owned = true;
    USER_CHECK(value->native.handle) << "Backend returned an empty stream handle";
    try { state.streams.emplace(value->id, value); }
    catch (...) { native_ops().stream_destroy(value->native); throw; }
    return value->id;
}
uint64 public_stream_default(int device) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    return default_stream(state, device)->id;
}
uint64 public_stream_current(int device) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    validate_device(device);
    auto it = selected.find(device);
    return it == selected.end() ? default_stream(state, device)->id : it->second->id;
}
vector<uint64> public_stream_info(uint64 token) {
    profile(); auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token);
    return {uint64(value->native.device.index), uint64(value->native.handle), uint64(value->owned)};
}
void public_stream_retain(uint64 token) {
    profile(); auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    ++stream(state, token)->exposed;
}
void public_stream_release(uint64 token) {
    auto* ptr = existing.load(std::memory_order_acquire);
    if (ptr && ptr->closed && ptr->pid == process_id()) return;
    ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token);
    USER_CHECK(value->exposed) << "Duplicate public NPU stream release";
    --value->exposed; value.reset(); sweep(state);
}
void public_stream_select(uint64 token) {
    profile();
    auto& state = owner();
    std::shared_ptr<PublicStream> value;
    {
        ExecutorEntryScope entry;
        std::lock_guard<std::recursive_mutex> lock(state.mutex);
        value = stream(state, token);
        submit();
    }
    // A public selection also selects its device. The native setter owns
    // hook rollback. Publish the stream selection only AFTER that succeeds,
    // and after the executor has restored its entry device.
    const int previous_device = native_ops().current_device();
    native_ops().set_device(value->native.device.index);
    try {
        std::lock_guard<std::recursive_mutex> lock(state.mutex);
        auto it = selected.find(value->native.device.index);
        if (value->owned) {
            if (it == selected.end()) {
                selected.emplace(value->native.device.index, value);
                selected_streams.fetch_add(1, std::memory_order_release);
            } else it->second = value;
        } else if (it != selected.end()) {
            selected.erase(it);
            selected_streams.fetch_sub(1, std::memory_order_release);
        }
    } catch (...) {
        native_ops().set_device(previous_device);
        throw;
    }
}
bool public_stream_query(uint64 token) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token); submit();
    const bool complete = native_ops().stream_query(value->native);
    if (complete) value->waits.clear();
    sweep(state); return complete;
}
void public_stream_synchronize(uint64 token) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token); submit();
    { DeviceWaitScope wait; native_ops().stream_synchronize(value->native); }
    value->waits.clear(); sweep(state);
}
uint64 public_event_create(bool timing) {
    profile(); auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = std::make_shared<PublicEvent>();
    value->id = next_id(state); value->timing = timing;
    value->native.device = {native_ops().id, -1};
    state.events.emplace(value->id, value); return value->id;
}
vector<int64> public_event_info(uint64 token) {
    profile(); auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = event(state, token);
    return {int64(value->native.device.index), int64(value->native.handle)};
}
void public_event_retain(uint64 token) {
    profile(); auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    ++event(state, token)->exposed;
}
void public_event_release(uint64 token) {
    auto* ptr = existing.load(std::memory_order_acquire);
    if (ptr && ptr->closed && ptr->pid == process_id()) return;
    ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = event(state, token);
    USER_CHECK(value->exposed) << "Duplicate public NPU event release";
    --value->exposed; value.reset(); sweep(state);
}
void public_event_record(uint64 event_id, uint64 stream_id) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = event(state, event_id); auto target = stream(state, stream_id);
    USER_CHECK(!value->native.handle || value->native.device.index == target->native.device.index)
        << "An NPU event can only be recorded on its owning device";
    submit();
    if (!value->native.handle)
        value->native = backend_event(target->native.device, value->timing);
    native_ops().event_record(value->native, target->native);
    value->recorded_on = target;
}
void public_event_wait(uint64 event_id, uint64 stream_id) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = event(state, event_id); auto target = stream(state, stream_id);
    // Waiting on a never-recorded event is a no-op. For a recorded one,
    // always submit the wait to the native stream.
    if (!value->native.handle) return;
    USER_CHECK(value->native.device.index == target->native.device.index)
        << "Cross-device public event waits are unsupported";
    // Allocate the lease slot before queueing the native wait. A failed host
    // allocation must not leave an unowned event in an already-queued wait.
    target->waits.reserve(target->waits.size()+1);
    submit(); native_ops().stream_wait_event(target->native, value->native);
    target->waits.push_back(value);
}
bool public_event_query(uint64 token) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = event(state, token);
    if (!value->native.handle) return true;
    submit(); const bool complete = native_ops().event_query(value->native);
    sweep(state); return complete;
}
void public_event_synchronize(uint64 token) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = event(state, token);
    if (!value->native.handle) return;
    submit(); { DeviceWaitScope wait; native_ops().event_synchronize(value->native); }
    sweep(state);
}
float public_event_elapsed(uint64 start_id, uint64 end_id) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto start = event(state, start_id), end = event(state, end_id);
    USER_CHECK(start->timing && end->timing && start->recorded_on && end->recorded_on
        && start->recorded_on == end->recorded_on)
        << "NPU timing requires recorded timing events on the same native stream";
    submit(); DeviceWaitScope wait;
    return native_ops().event_elapsed(start->native, end->native);
}
void public_stream_record_tensor(VarHolder* holder, uint64 stream_id) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto target = stream(state, stream_id);
    USER_CHECK(holder) << "record_stream requires a tensor";
    submit(); holder->sync(false, false);
    auto* value = holder->var;
    USER_CHECK(value->allocator
        && allocation_device(value->allocator).backend == target->native.device.backend
        && value->allocator->device() == target->native.device.index)
        << "record_stream tensor and stream must share an NPU device";
    if (value->mem_ptr) {
        USER_CHECK(value->allocator->record_stream(value->allocation,
            StreamUse{target->native, target}))
            << "The tensor allocator cannot fence record_stream storage at release";
    }
}
void* public_execution_stream(int device) {
    if (selected_streams.load(std::memory_order_acquire)) { profile(); owner(); }
    auto it = selected.find(device);
    if (it == selected.end()) return backend_ops(accelerator_backend_id()).compute_stream(device);
    profile(); owner();
    return it->second->native.handle;
}
uint64 public_allocation_domain(Device device) {
    if (!BackendOps::owns_public_streams(device.backend)) return 0;
    if (selected_streams.load(std::memory_order_acquire)) { profile(); owner(); }
    auto it = selected.find(device.index);
    if (it == selected.end()) return 0;
    profile(); owner(); return it->second->id;
}
bool public_stream_selected() { return selected_streams.load(std::memory_order_acquire) != 0; }
std::shared_ptr<void> public_stream_resource_lease(BackendStream native) {
    if (!BackendOps::owns_public_streams(native.device.backend)) return {};
    auto* state = existing.load(std::memory_order_acquire);
    if (!state) return {};
    USER_CHECK(state->pid == process_id()) << "Cannot inherit a public stream owner across fork";
    std::lock_guard<std::recursive_mutex> lock(state->mutex);
    USER_CHECK(!state->closed) << "Public NPU streams have been shut down";
    for (auto& item : state->streams)
        if (item.second->native.handle == native.handle
            && item.second->native.device.index == native.device.index) return item.second;
    // This is the native backend's own default/side stream, whose lifetime is
    // already owned by its native ledger, rather than a public owned stream.
    return {};
}
void public_stream_defer_free(Allocator* allocator, void* pointer, size_t size,
        size_t allocation, const vector<StreamUse>& streams) {
    auto* previous = existing.load(std::memory_order_acquire);
    if (previous && previous->pid == process_id() && previous->closed) {
        // Successful shutdown already drained every registered native stream.
        // Live tensor owners may outlast that shutdown; release their genuine
        // underlying tuple without trying to reopen the driver ledger.
        allocator->free(pointer, size, allocation);
        return;
    }
    profile(); auto& state = owner();
    std::lock_guard<std::recursive_mutex> lock(state.mutex);
    USER_CHECK(pointer && allocator && !streams.empty()) << "Invalid deferred stream allocation";
    auto held = std::make_unique<RecordedAllocation>();
    held->streams = streams;
    held->completion.reserve(streams.size());
    const auto& ops = native_ops();
    try {
        for (const auto& use : streams) {
            held->completion.push_back(backend_event(use.stream.device));
            ops.event_record(held->completion.back(), use.stream);
        }
        // Commit ownership only after the pending-list insertion succeeds.
        // On an error the outer allocator still owns its unchanged block.
        state.allocations.push_back(move(held));
    } catch (...) {
        if (held) {
            for (const auto& use : held->streams) ops.stream_synchronize(use.stream);
            for (const auto& event : held->completion) ops.event_destroy(event);
        }
        throw;
    }
    auto& committed = state.allocations.back()->allocation;
    committed.ptr = pointer; committed.size = size;
    committed.allocation = allocation; committed.allocator = allocator;
    recorded_allocations.fetch_add(1, std::memory_order_release);
}
void public_stream_reap_allocations() {
    if (!recorded_allocations.load(std::memory_order_acquire)) return;
    auto* state = existing.load(std::memory_order_acquire);
    if (!state || state->pid != process_id() || state->closed) return;
    std::lock_guard<std::recursive_mutex> lock(state->mutex);
    reap_allocations(*state, false);
}
void public_stream_reap_completed() {
    ExecutorEntryScope entry;
    public_stream_reap_allocations();
}
void public_stream_shutdown() {
    auto* state = existing.load(std::memory_order_acquire);
    if (!state || state->pid != process_id() || state->closed) return;
    std::lock_guard<std::recursive_mutex> lock(state->mutex);
    const auto& ops = native_ops();
    // Called by the ACL owner before it closes its native resource ledger.
    // Nothing can be reused or freed while work on a public stream is pending.
    for (auto& item : state->streams) ops.stream_synchronize(item.second->native);
    reap_allocations(*state, true);
    for (auto& item : state->streams) item.second->waits.clear();
    for (auto& item : state->events) {
        if (item.second->native.handle) ops.event_destroy(item.second->native);
        item.second->native.handle = nullptr;
    }
    state->events.clear(); selected.clear();
    selected_streams.store(0, std::memory_order_release);
    // Keep native streams in the ACL backend ledger at final shutdown. Its
    // existing order releases cached workspace/coefficient owners FIRST and
    // destroys streams afterward. Those caches still carry genuine leases.
    state->streams.clear(); state->defaults.clear(); state->closed = true;
}
} // namespace jittor
