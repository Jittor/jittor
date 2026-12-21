#include <mutex>
#include <thread>
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "mem/allocator.h"

namespace jittor {
EXTERN_LIB void register_cleanup_callback(void (*cb)());

namespace {
struct SideStreams {
    BackendStream streams[2];
    BackendEvent ready[2], done[2];
    uint64 dependencies[2] = {0, 0};
    bool join_deferred[2] = {false, false};
    vector<Allocation> held[2];
};

vector<unique_ptr<SideStreams>> resources;
bool cleanup_registered = false;

int side_index(BackendStreamKind kind) {
    CHECK(kind == BackendStreamKind::Copy || kind == BackendStreamKind::Communication)
        << "Invalid side-stream kind";
    return kind == BackendStreamKind::Copy ? 0 : 1;
}

void cleanup_streams() {
    const auto& ops = backend_ops(accelerator_backend_id());
    for (auto& item : resources) {
        if (!item) continue;
        for (int kind = 0; kind < 2; ++kind) {
            try {
                ops.stream_synchronize(item->streams[kind]);
                ops.stream_destroy(item->streams[kind]);
                item->join_deferred[kind] = false;
                item->held[kind].clear();
                ops.event_destroy(item->ready[kind]);
                ops.event_destroy(item->done[kind]);
            } catch (const std::exception& error) {
                LOGe << "Backend stream cleanup failed:" << error.what();
            }
        }
    }
    resources.clear();
}

SideStreams& get_resources(int device) {
    const auto& ops = backend_ops(accelerator_backend_id());
    CHECK(device >= 0 && device < ops.device_count()) << "Invalid stream device" << device;
    if ((int)resources.size() <= device) resources.resize(device + 1);
    if (!resources[device]) {
        Device owner{ops.id, device};
        auto item = std::make_unique<SideStreams>();
        for (int kind = 0; kind < 2; ++kind) {
            item->streams[kind] = {owner, ops.stream_create(device, true)};
            item->ready[kind] = backend_event(owner);
            item->done[kind] = backend_event(owner);
        }
        resources[device] = move(item);
        if (!cleanup_registered) {
            register_cleanup_callback(&cleanup_streams);
            cleanup_registered = true;
        }
    }
    return *resources[device];
}

// The relay that orders one thread's compute work against the next thread's.
// Only ever touched from inside the executor, which the entry lock keeps to
// one thread at a time, so it needs no lock of its own.
struct ComputeHandoff {
    BackendEvent event{};
    bool created = false;
    bool recorded = false;
};
vector<ComputeHandoff> handoffs;
std::thread::id handoff_owner;
bool handoff_owner_known = false;
bool handoff_cleanup_registered = false;
// Every device any batch has run on, and whether a second thread has ever
// reached the executor. Until one has, there is nobody to hand off to and the
// recording side is skipped entirely -- a single-threaded process pays nothing
// at all for this, not even an event record per batch.
uint64 handoff_devices = 0;
bool handoff_multi_thread = false;

static constexpr int kMaxUserStreamDevices = 64;
struct ThreadUserStreams {
    uint64 handles[kMaxUserStreamDevices] = {};
    uint64 active_mask = 0;
};
thread_local ThreadUserStreams tl_user_streams;

struct UserStreamRelay {
    BackendEvent in_event{};
    BackendEvent out_event{};
    bool created = false;
};
vector<UserStreamRelay> user_stream_relays;
bool user_stream_relay_cleanup_registered = false;
std::mutex user_stream_relay_mutex;

void cleanup_user_stream_relays() {
    std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
    const auto& ops = backend_ops(accelerator_backend_id());
    for (auto& item : user_stream_relays) {
        if (!item.created) continue;
        try {
            if (ops.event_destroy) {
                ops.event_destroy(item.in_event);
                ops.event_destroy(item.out_event);
            }
        } catch (const std::exception& error) {
            LOGe << "User stream relay cleanup failed:" << error.what();
        }
    }
    user_stream_relays.clear();
    user_stream_relay_cleanup_registered = false;
}

UserStreamRelay& ensure_user_stream_relay(const BackendOps& ops, int device) {
    if ((int)user_stream_relays.size() <= device)
        user_stream_relays.resize(device + 1);
    auto& item = user_stream_relays[device];
    if (!item.created) {
        item.in_event = backend_event({ops.id, device});
        item.out_event = backend_event({ops.id, device});
        item.created = true;
        if (!user_stream_relay_cleanup_registered) {
            register_cleanup_callback(&cleanup_user_stream_relays);
            user_stream_relay_cleanup_registered = true;
        }
    }
    return item;
}

void cleanup_handoffs() {
    const auto& ops = backend_ops(accelerator_backend_id());
    for (auto& item : handoffs) {
        if (!item.created) continue;
        try {
            ops.event_destroy(item.event);
        } catch (const std::exception& error) {
            LOGe << "Compute handoff cleanup failed:" << error.what();
        }
    }
    handoffs.clear();
    handoff_owner_known = false;
    handoff_devices = 0;
    handoff_multi_thread = false;
}

BackendStreamKind legacy_kind(int kind) {
    CHECK(kind == 0 || kind == 1) << "Invalid side-stream kind" << kind;
    return kind == 0 ? BackendStreamKind::Copy : BackendStreamKind::Communication;
}
} // namespace

void* accelerator_backend_stream(int device, BackendStreamKind kind) {
    const auto& ops = backend_ops(accelerator_backend_id());
    if (kind == BackendStreamKind::Compute) return ops.compute_stream(device);
    return get_resources(device).streams[side_index(kind)].handle;
}

uint64 cuda_stream_handle(int kind, int device) {
    return (uint64)accelerator_backend_stream(device, legacy_kind(kind));
}
uint64 cuda_stream_dependency_count(int kind, int device) {
    return get_resources(device).dependencies[side_index(legacy_kind(kind))];
}
bool cuda_stream_join_pending(int kind, int device) {
    return get_resources(device).join_deferred[side_index(legacy_kind(kind))];
}

uint64 cuda_user_stream_create(int device) {
    const auto& ops = backend_ops(accelerator_backend_id());
    return reinterpret_cast<uint64>(ops.stream_create(device, true));
}
void cuda_user_stream_destroy(int device, uint64 handle) {
    if (!handle) return;
    if (device >= 0 && device < kMaxUserStreamDevices
            && tl_user_streams.handles[device] == handle) {
        tl_user_streams.handles[device] = 0;
        tl_user_streams.active_mask &= ~(1ull << device);
    }
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.stream_destroy(BackendStream{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
void cuda_user_stream_set_current(int device, uint64 handle) {
    if (device < 0 || device >= kMaxUserStreamDevices) return;
    tl_user_streams.handles[device] = handle;
    if (handle)
        tl_user_streams.active_mask |= (1ull << device);
    else
        tl_user_streams.active_mask &= ~(1ull << device);
}
uint64 cuda_user_stream_get_current(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices) return 0;
    return tl_user_streams.handles[device];
}
void cuda_compute_stream_wait_user_stream(int device, uint64 handle) {
    if (!handle || device < 0 || device >= kMaxUserStreamDevices) return;
    if (graph_capture_active()) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_record || !ops.stream_wait_event) return;
    std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
    auto& relay = ensure_user_stream_relay(ops, device);
    BackendStream user_s{{ops.id, device}, reinterpret_cast<void*>(handle)};
    BackendStream comp_s = backend_stream({ops.id, device}, BackendStreamKind::Compute);
    ops.event_record(relay.in_event, user_s);
    ops.stream_wait_event(comp_s, relay.in_event);
}
void cuda_user_stream_synchronize(int device, uint64 handle) {
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.stream_synchronize(BackendStream{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
bool cuda_user_stream_query(int device, uint64 handle) {
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.stream_query) return true;
    return ops.stream_query(BackendStream{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
void cuda_user_stream_wait_event(int stream_device, uint64 stream_handle, int event_device, uint64 event_handle) {
    if (!event_handle) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.stream_wait_event(
        BackendStream{{ops.id, stream_device}, reinterpret_cast<void*>(stream_handle)},
        BackendEvent{{ops.id, event_device}, reinterpret_cast<void*>(event_handle)});
}
bool cuda_user_stream_wait_stream(int dst_device, uint64 dst_handle, int src_device, uint64 src_handle) {
    if (dst_device < 0 || dst_device >= kMaxUserStreamDevices
            || src_device < 0 || src_device >= kMaxUserStreamDevices)
        return false;
    if (dst_device == src_device && dst_handle == src_handle)
        return true;
    if (graph_capture_active())
        return false;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_record || !ops.stream_wait_event)
        return false;
    std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
    auto& relay = ensure_user_stream_relay(ops, src_device);
    BackendStream src_s{{ops.id, src_device}, reinterpret_cast<void*>(src_handle)};
    BackendStream dst_s{{ops.id, dst_device}, reinterpret_cast<void*>(dst_handle)};
    ops.event_record(relay.in_event, src_s);
    ops.stream_wait_event(dst_s, relay.in_event);
    return true;
}
uint64 cuda_user_event_create(int device, bool enable_timing) {
    const auto& ops = backend_ops(accelerator_backend_id());
    return reinterpret_cast<uint64>(ops.event_create(device, enable_timing));
}
void cuda_user_event_destroy(int device, uint64 handle) {
    if (!handle) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.event_destroy(BackendEvent{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
void cuda_user_event_record(int event_device, uint64 event_handle, int stream_device, uint64 stream_handle) {
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.event_record(
        BackendEvent{{ops.id, event_device}, reinterpret_cast<void*>(event_handle)},
        BackendStream{{ops.id, stream_device}, reinterpret_cast<void*>(stream_handle)});
}
void cuda_user_event_synchronize(int device, uint64 handle) {
    if (!handle) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.event_synchronize(BackendEvent{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
bool cuda_user_event_query(int device, uint64 handle) {
    if (!handle) return true;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_query) return true;
    return ops.event_query(BackendEvent{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
float64 cuda_user_event_elapsed_time(int start_device, uint64 start_handle, int end_device, uint64 end_handle) {
    const auto& ops = backend_ops(accelerator_backend_id());
    return static_cast<float64>(ops.event_elapsed(
        BackendEvent{{ops.id, start_device}, reinterpret_cast<void*>(start_handle)},
        BackendEvent{{ops.id, end_device}, reinterpret_cast<void*>(end_handle)}));
}

void backend_side_stream_wait_default(BackendStreamKind kind, int stream_device, int default_device) {
    const auto& ops = backend_ops(accelerator_backend_id());
    int side = side_index(kind);
    auto event = get_resources(default_device).ready[side];
    ops.event_record(event, backend_stream({ops.id, default_device}, BackendStreamKind::Compute));
    ops.stream_wait_event(backend_stream({ops.id, stream_device}, kind), event);
    get_resources(stream_device).dependencies[side]++;
}

void backend_default_stream_wait_side(BackendStreamKind kind, int stream_device, int default_device) {
    const auto& ops = backend_ops(accelerator_backend_id());
    int side = side_index(kind);
    auto& item = get_resources(stream_device);
    ops.event_record(item.done[side], item.streams[side]);
    ops.stream_wait_event(backend_stream({ops.id, default_device}, BackendStreamKind::Compute), item.done[side]);
    item.dependencies[side]++;
}

// -- cross-thread compute handoff -----------------------------------------
//
// The compute stream is the backend's *per-thread* default stream
// (`cudaStreamPerThread`; see `compute_stream` in the CUDA driver), so every
// thread that issues work gets a different one -- while the graph, the Vars
// and their buffers are process-global and carry no stream affinity at all.
// Two threads taking turns in the executor therefore leave their kernels
// unordered against each other, and the second thread's operators can read a
// buffer the first thread's are still writing. That raises no error and logs
// nothing; it only comes out as wrong numbers. `compute_stream`'s own comment
// makes this argument for the legacy stream against the per-thread one, and
// it holds just as well for two threads' per-thread streams.
//
// Measured on the H3 video VAE: a graph built on one Python thread and
// executed on another decoded to values around 4e7 where the answer ranges
// over +-6, every frame of every run, and `CUDA_LAUNCH_BLOCKING=1` alone
// restored it. A graph short enough never to cross `auto_flush_ops` is clean,
// because then the building thread issues nothing and the executing thread's
// stream holds the whole graph -- which is why this hid behind "big model
// only" for so long.
//
// The entry lock already serialises the executor, so ordering the handoff is
// a single global relay: whoever issued last records an event on its own
// compute stream, and the next thread in makes its stream wait for that event
// before it issues anything. That is the exact dependency rather than a
// device-wide wait, and while one thread does all the work -- the normal case
// -- the waiting side is skipped after one thread-id comparison.
void backend_compute_stream_acquire() {
    // The recording already joined the last executing stream before capture.
    // Waiting on an outside event here would make it part of the recording.
    if (graph_capture_active()) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (ops.execution.per_thread_compute_stream
            && handoff_owner_known && handoff_owner != std::this_thread::get_id()) {
        if (!handoff_multi_thread) {
            // The first time a second thread reaches the executor. Nothing was
            // recorded for it to wait on, because until this moment there was
            // nobody to record for, so this one handoff is paid with a device
            // wait -- once per process, and never again.
            handoff_multi_thread = true;
            ops.synchronize(handoff_devices);
        } else {
            for (int device = 0; device < (int)handoffs.size(); ++device) {
                auto& item = handoffs[device];
                if (!item.recorded) continue;
                ops.stream_wait_event(backend_stream({ops.id, device}, BackendStreamKind::Compute),
                                      item.event);
            }
        }
    }
    if (tl_user_streams.active_mask != 0 && ops.event_record && ops.stream_wait_event) {
        std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
        uint64 mask = tl_user_streams.active_mask;
        for (int device = 0; mask != 0 && device < kMaxUserStreamDevices; ++device) {
            uint64 bit = 1ull << device;
            if (!(mask & bit)) continue;
            mask &= ~bit;
            uint64 handle = tl_user_streams.handles[device];
            if (!handle) continue;
            auto& relay = ensure_user_stream_relay(ops, device);
            BackendStream user_s{{ops.id, device}, reinterpret_cast<void*>(handle)};
            BackendStream comp_s = backend_stream({ops.id, device}, BackendStreamKind::Compute);
            ops.event_record(relay.in_event, user_s);
            ops.stream_wait_event(comp_s, relay.in_event);
        }
    }
}

bool backend_compute_stream_owned_here() {
    if (tl_user_streams.active_mask != 0) return false;
    if (!backend_ops(accelerator_backend_id()).execution.per_thread_compute_stream)
        return true;
    return !handoff_owner_known || handoff_owner == std::this_thread::get_id();
}

bool backend_compute_stream_has_active_user_stream() {
    return tl_user_streams.active_mask != 0;
}

// `devices` is the batch's touched-device set, so a batch that ran entirely on
// the host records nothing and leaves the previous owner in place.
void backend_compute_stream_release(uint64 devices) {
    // Kernels recorded into a graph have yet to run. Publish a live event
    // when the graph launches, keeping the previous relay event usable.
    if (!devices || graph_capture_active()) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (ops.execution.per_thread_compute_stream) {
        handoff_devices |= devices;
        handoff_owner = std::this_thread::get_id();
        handoff_owner_known = true;
        if (handoff_multi_thread) {
            for (int device = 0; device < 64; ++device) {
                if (!(devices & (1ull << device))) continue;
                if ((int)handoffs.size() <= device) handoffs.resize(device + 1);
                auto& item = handoffs[device];
                if (!item.created) {
                    item.event = backend_event({ops.id, device});
                    item.created = true;
                    if (!handoff_cleanup_registered) {
                        register_cleanup_callback(&cleanup_handoffs);
                        handoff_cleanup_registered = true;
                    }
                }
                ops.event_record(item.event,
                                 backend_stream({ops.id, device}, BackendStreamKind::Compute));
                item.recorded = true;
            }
        }
    }
    uint64 active = devices & tl_user_streams.active_mask;
    if (active != 0 && ops.event_record && ops.stream_wait_event) {
        std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
        for (int device = 0; active != 0 && device < kMaxUserStreamDevices; ++device) {
            uint64 bit = 1ull << device;
            if (!(active & bit)) continue;
            active &= ~bit;
            uint64 handle = tl_user_streams.handles[device];
            if (!handle) continue;
            auto& relay = ensure_user_stream_relay(ops, device);
            BackendStream user_s{{ops.id, device}, reinterpret_cast<void*>(handle)};
            BackendStream comp_s = backend_stream({ops.id, device}, BackendStreamKind::Compute);
            ops.event_record(relay.out_event, comp_s);
            ops.stream_wait_event(user_s, relay.out_event);
        }
    }
}

void backend_side_stream_defer_join(BackendStreamKind kind, int device) {
    int side = side_index(kind);
    auto& item = get_resources(device);
    backend_ops(accelerator_backend_id()).event_record(item.done[side], item.streams[side]);
    item.join_deferred[side] = true;
}

bool backend_side_stream_hold_block(BackendStreamKind kind, int device,
        void* ptr, size_t allocation, size_t size, Allocator* allocator) {
    int side = side_index(kind);
    if (!allocator || !allocator->can_share()) return false;
    get_resources(device).held[side].emplace_back(ptr, allocation, size, allocator);
    return true;
}

int backend_side_stream_resolve_join(BackendStreamKind kind) {
    int side = side_index(kind);
    int joined = 0;
    for (int device = 0; device < (int)resources.size(); ++device) {
        auto& item = resources[device];
        if (!item || (!item->join_deferred[side] && item->held[side].empty())) continue;
        backend_default_stream_wait_side(kind, device, device);
        item->join_deferred[side] = false;
        item->held[side].clear();
        joined++;
    }
    return joined;
}

bool backend_side_stream_any_join_pending(BackendStreamKind kind) {
    int side = side_index(kind);
    for (auto& item : resources)
        if (item && (item->join_deferred[side] || !item->held[side].empty())) return true;
    return false;
}
} // namespace jittor
