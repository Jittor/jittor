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
    vector<Allocation> retained;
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
enum class Resource { Stream, Event };
struct PublicStreams {
    std::recursive_mutex mutex;
    // A finalizer on another thread must not take the executor or call ACL.
    std::mutex release_mutex;
    vector<std::pair<Resource, uint64>> pending_releases;
    const int pid = process_id();
    const std::thread::id thread = std::this_thread::get_id();
    uint64 next = 1;
    std::atomic<bool> closed{false};
    std::map<uint64, std::shared_ptr<PublicStream>> streams;
    std::map<uint64, std::shared_ptr<PublicEvent>> events;
    std::map<int, uint64> defaults;
    std::map<int, std::shared_ptr<PublicStream>> selected;
    std::map<int, BackendEvent> handoffs;
};
std::atomic<PublicStreams*> existing{nullptr};
std::atomic<PublicStreamSwitch> switch_stream{nullptr};

void profile() {
    USER_CHECK(accelerator_backend_id() == BackendId::Acl)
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
    USER_CHECK(ops.id == BackendId::Acl && ops.stream_query && ops.event_query)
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
    value->native = BackendStream{{BackendId::Acl, device}, native_ops().compute_stream(device)};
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
bool defer_release(Resource kind, uint64 token) {
    auto* state = existing.load(std::memory_order_acquire);
    USER_CHECK(state && state->pid == process_id())
        << "Public NPU stream handles cannot be inherited across fork";
    if (state->closed) return true;
    if (state->thread == std::this_thread::get_id()) return false;
    std::lock_guard<std::mutex> lock(state->release_mutex);
    if (!state->closed) state->pending_releases.emplace_back(kind, token);
    return true;
}
void drain_releases(PublicStreams& state) {
    std::lock_guard<std::mutex> lock(state.release_mutex);
    for (auto request : state.pending_releases) {
        auto drop = [&](auto& resources) {
            auto it = resources.find(request.second);
            if (it != resources.end() && it->second->exposed) --it->second->exposed;
        };
        if (request.first == Resource::Stream) drop(state.streams);
        else drop(state.events);
    }
    state.pending_releases.clear();
}
void sweep(PublicStreams& state, PublicStream* checked = nullptr, bool complete = false) {
    drain_releases(state);
    const auto& ops = native_ops();
    // Foreign deleters may enter Python again. Run them after registry iteration.
    vector<vector<Allocation>> retired;
    auto retire = [&](PublicStream& value) {
        value.waits.clear();
        if (!value.retained.empty()) {
            retired.emplace_back();
            retired.back().swap(value.retained);
        }
    };
    for (auto& item : state.streams) {
        auto& value = *item.second;
        if (value.waits.empty() && value.retained.empty()) continue;
        if (&value == checked ? complete : ops.stream_query(value.native)) retire(value);
    }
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
            retire(*value);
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
    value->native = BackendStream{{BackendId::Acl, device}, native_ops().stream_create(device, false)};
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
    auto it = state.selected.find(device);
    return it == state.selected.end() || !it->second ? default_stream(state, device)->id : it->second->id;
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
    if (defer_release(Resource::Stream, token)) return;
    ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token);
    USER_CHECK(value->exposed) << "Duplicate public NPU stream release";
    --value->exposed; value.reset(); sweep(state);
}
void public_stream_select(uint64 token) {
    profile();
    auto& state = owner();
    const auto& ops = native_ops();
    auto apply = switch_stream.load(std::memory_order_acquire);
    USER_CHECK(apply) << "Missing native ACL stream switch";
    ExecutorEntryScope entry;
    std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto next = stream(state, token);
    const int device = next->native.device.index;
    auto& selected = state.selected[device];
    auto previous = selected ? selected : default_stream(state, device);
    submit();
    const int previous_device = ops.current_device();
    ops.set_device(device);
    try {
        if (previous != next) {
            // A single allocator pool and eager workspace are shared per device.
            // Order the incoming stream after all previous work, including work
            // issued after record_stream(). CANN's reusable handoff event avoids
            // a host wait and is owned by the backend until shutdown.
            auto& fence = state.handoffs[device];
            if (!fence.handle) fence = backend_event(next->native.device);
            ops.event_record(fence, previous->native);
            ops.stream_wait_event(next->native, fence);
            apply(previous->native, next->native, next->owned);
            // The wait orders device work but does not establish host-visible
            // completion. Keep previous's allocation leases until a query or sync.
            selected = next;
        }
        // Only an entry that captured a device may restore one. ACL leaves
        // the caller-device hooks empty, so preserve its negative sentinel.
        if (entry.caller_device >= 0) entry.caller_device = device;
    } catch (...) {
        ops.set_device(previous_device);
        throw;
    }
}
bool public_stream_query(uint64 token) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token); submit();
    const bool complete = native_ops().stream_query(value->native);
    sweep(state, value.get(), complete); return complete;
}
void public_stream_synchronize(uint64 token) {
    profile(); ExecutorEntryScope entry;
    auto& state = owner(); std::lock_guard<std::recursive_mutex> lock(state.mutex);
    auto value = stream(state, token); submit();
    { DeviceWaitScope wait; native_ops().stream_synchronize(value->native); }
    sweep(state, value.get(), true);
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
    if (defer_release(Resource::Event, token)) return;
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
    const auto& ops = native_ops();
    if (value->native.handle) {
        ops.event_record(value->native, target->native);
    } else {
        auto pending = backend_event(target->native.device, value->timing);
        try { ops.event_record(pending, target->native); }
        catch (...) { ops.event_destroy(pending); throw; }
        value->native = pending;
    }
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
        // Borrow precisely the allocation tuple, never a mutable Var. Only
        // actual completion of work on this stream retires its leases.
        target->retained.reserve(target->retained.size() + 1);
        USER_CHECK(value->allocator->share_with(value->size, value->allocation))
            << "NPU record_stream requires a shareable tensor allocation";
        target->retained.emplace_back(value->mem_ptr, value->allocation,
                                      value->size, value->allocator);
    }
}

void register_public_stream_switch(PublicStreamSwitch callback) {
    switch_stream.store(callback, std::memory_order_release);
}

void check_public_stream_access() {
    profile();
    owner();
}

void public_stream_reap_completed() {
    auto* state = existing.load(std::memory_order_acquire);
    if (!state || state->pid != process_id() || state->closed) return;
    if (state->thread != std::this_thread::get_id()) return;
    ExecutorEntryScope entry;
    std::lock_guard<std::recursive_mutex> lock(state->mutex);
    sweep(*state);
}

void public_stream_shutdown() {
    auto* state = existing.load(std::memory_order_acquire);
    if (!state || state->pid != process_id() || state->closed) return;
    // The ACL owner has drained every registered stream. It will destroy
    // native events and streams after its cached workspaces and coefficients.
    std::lock_guard<std::recursive_mutex> lock(state->mutex);
    state->closed = true;
    drain_releases(*state);
    for (auto& item : state->streams) item.second->waits.clear();
    state->events.clear();
    state->handoffs.clear();
    state->selected.clear();
    state->streams.clear();
    state->defaults.clear();
}
} // namespace jittor
