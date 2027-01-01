#include "acl_foreach_coefficients.h"
#include "acl_runtime.h"
#include "acl_jittor.h"
#include "acl_workspace.h"
#include "core/graph.h"
#include "core/var.h"
#include "runtime/graph_capture.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device_state.h"
#include "mem/allocator.h"
#include "mem/mem_info.h"
#include <atomic>
#include <cstring>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <pthread.h>

namespace jittor {

EXTERN_LIB void init_acl_ops();
void acl_eager_adamw_clear() noexcept;
void acl_binary_scalar_pool_clear() noexcept;
void acl_eager_sdpa_cache_clear() noexcept;
void acl_eager_plans_clear() noexcept;

namespace {

void check_acl(aclError status, const char* operation) {
    if (status != ACL_SUCCESS)
        throw std::runtime_error(string(operation) + " failed with ACL status " + std::to_string(status));
}

void report_acl(aclError status, const char* operation) noexcept {
    if (status != ACL_SUCCESS)
        std::fprintf(stderr, "ACL shutdown: %s failed with status %d\n", operation, int(status));
}

struct ReportThread {
    std::thread worker;
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable ready;
    uint64_t id = 0;
    bool started = false;
    std::exception_ptr failure;
};

struct StreamRecord { int device; bool subscribed = false; };
struct EventRecord { int device; bool timing; aclrtStream recorded_on = nullptr; };
struct MemoryRecord { int device; BackendMemoryKind kind; };

constexpr aclError kAclErrorRepeatInitialize = static_cast<aclError>(100002);

struct AclState {
    std::recursive_mutex mutex;
    bool initialized = false;
    bool owns_acl_runtime = false;
    bool shutdown = false;
    std::thread::id draining_thread;
    bool drained = false;
    bool resources_closed = false;
    bool finalized = false;
    int count = 0;
    std::set<int> touched;
    std::map<int, aclrtStream> compute;
    std::map<aclrtStream, StreamRecord> streams;
    std::map<aclrtEvent, EventRecord> events;
    std::map<void*, MemoryRecord> memory;
    // Device pairs peer access has been enabled for, each way once.
    std::set<std::pair<int, int>> peer_access;
    std::map<int, std::unique_ptr<ReportThread>> reporters;
    std::exception_ptr callback_failure;
};

std::atomic<AclState*> created_state{nullptr};

AclState& state() {
    static auto* value = [] {
        auto* result = new AclState();
        created_state.store(result, std::memory_order_release);
        return result;
    }();
    return *value;
}

// One ACL operator resolves the current device around a dozen times (the
// allocator, the executor, mallocWorkSpace, acl_workspace_address and
// acl_current_stream all ask), and every one of those used to take
// AclState::mutex just to learn that the backend was already up. The answers
// that never change once initialization completes are published here as
// lock-free atomics; the locked state stays the owner of record and the fast
// values are only ever written while it is held.
constexpr int kFastDeviceSlots = 64;
std::atomic<bool> backend_ready{false};
std::atomic<int> ready_device_count{0};
std::atomic<void*> fast_compute_stream[kFastDeviceSlots];
std::atomic<uint64_t> touched_device_mask{0};
std::atomic<bool> external_stream_used[kFastDeviceSlots];

// With exactly one visible ACL device the current device cannot move.
// aclrtSetDevice rejects any index at or above the visible count, so every
// setter in the process -- this file, the workspace and foreach-coefficient
// shutdown loops, HCCL init -- can only ever select device 0; aclrtResetDevice
// runs only from finalize_if_unused(), which requires a completed shutdown,
// and shutdown bumps the epoch below first. The first call on a thread still
// asks ACL, so a thread without an ACL context still fails where it did
// before. With two or more visible devices nothing is cached and every call
// asks aclrtGetDevice, exactly as before.
struct DeviceCache { uint32_t epoch = 0; int device = -1; };
thread_local DeviceCache device_cache;
std::atomic<uint32_t> device_epoch{1};

// Called with AclState::mutex held, from initialize() and from shutdown.
void publish_fast_state(bool ready, int count) {
    ready_device_count.store(count, std::memory_order_relaxed);
    backend_ready.store(ready, std::memory_order_release);
}

void forget_fast_compute_streams() {
    for (auto& slot : fast_compute_stream) slot.store(nullptr, std::memory_order_release);
}

void initialize_locked();

// Fast path: a single acquire load once the backend is up. Shutdown clears
// backend_ready under the mutex before it marks the state shut down, so a call
// that races with shutdown still reaches initialize_locked() and raises there.
inline void initialize() {
    if (backend_ready.load(std::memory_order_acquire)) return;
    initialize_locked();
}

int initial_device(uint32_t count) {
    const char* rank = std::getenv("JT_HCCL_LOCAL_RANK");
    if (!rank) rank = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    if (!rank) rank = std::getenv("LOCAL_RANK");
    if (!rank || !count) return 0;
    char* end = nullptr;
    long value = std::strtol(rank, &end, 10);
    USER_CHECK(end != rank && !*end && value >= 0) << "Invalid ACL local rank:" << rank;
    return static_cast<int>(static_cast<unsigned long>(value) % count);
}

void initialize_locked() {
    auto& owner = state();
    std::lock_guard<std::recursive_mutex> guard(owner.mutex);
    USER_CHECK(!owner.shutdown) << "ACL backend has been shut down";
    if (owner.draining_thread != std::thread::id{}) {
        // Workspace deallocation can query the current device. Only the
        // draining thread may do so, without republishing the fast path.
        USER_CHECK(owner.draining_thread == std::this_thread::get_id())
            << "ACL backend is shutting down";
        return;
    }
    if (owner.initialized) { publish_fast_state(true, owner.count); return; }
    bool owned_init = false;
    {
        auto _st = aclInit(nullptr);
        if (_st == ACL_SUCCESS) {
            owned_init = true;
        } else if (_st != kAclErrorRepeatInitialize) {
            check_acl(_st, "aclInit");
        }
    }
    owner.owns_acl_runtime = owned_init;
    try {
        uint32_t count = 0;
        check_acl(aclrtGetDeviceCount(&count), "aclrtGetDeviceCount");
        owner.count = static_cast<int>(count);
        runtime_device_state().device_count = owner.count;
        if (count) {
            int device = initial_device(count);
            check_acl(aclrtSetDevice(device), "aclrtSetDevice");
            owner.touched.insert(device);
            if (unsigned(device) < 64u)
                touched_device_mask.fetch_or(1ull << device, std::memory_order_release);
            runtime_device_state().current_device = runtime_device_state().device_id = device;
            if (count == 1) {
                device_cache.device = device;
                device_cache.epoch = device_epoch.load(std::memory_order_acquire);
            }
        }
        owner.initialized = true;
        publish_fast_state(true, owner.count);
    } catch (...) {
        if (owned_init) {
            report_acl(aclFinalize(), "aclFinalize after failed initialization");
        }
        owner.owns_acl_runtime = false;
        throw;
    }
}

void validate_device(int device) {
    initialize();
    const int count = ready_device_count.load(std::memory_order_relaxed);
    USER_CHECK(device >= 0 && device < count)
        << "Invalid ACL device index" << device << "visible device count" << count;
}

template<class Function>
void on_device(int device, Function&& function) {
    // Lock-free single-device fast path: when only one visible device exists,
    // this thread has confirmed its context for the current epoch, and the
    // device is already recorded in `touched`, neither the context nor
    // `touched` can change until shutdown bumps device_epoch.
    const uint32_t epoch = device_epoch.load(std::memory_order_acquire);
    if (device == 0
            && backend_ready.load(std::memory_order_acquire)
            && device_cache.epoch == epoch && device_cache.device == 0
            && ready_device_count.load(std::memory_order_relaxed) == 1
            && (touched_device_mask.load(std::memory_order_acquire) & 1ull)) {
        function();
        return;
    }
    const uint32_t sampled_epoch = device_epoch.load(std::memory_order_acquire);
    validate_device(device);
    int32_t previous = -1;
    check_acl(aclrtGetDevice(&previous), "aclrtGetDevice");
    if (previous != device) check_acl(aclrtSetDevice(device), "aclrtSetDevice");
    if (unsigned(device) >= 64u
            || !(touched_device_mask.load(std::memory_order_acquire) & (1ull << device))) {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        state().touched.insert(device);
        if (unsigned(device) < 64u)
            touched_device_mask.fetch_or(1ull << device, std::memory_order_release);
    }
    if (device == 0
            && backend_ready.load(std::memory_order_acquire)
            && ready_device_count.load(std::memory_order_relaxed) == 1
            && device_epoch.load(std::memory_order_acquire) == sampled_epoch) {
        device_cache.device = 0;
        device_cache.epoch = sampled_epoch;
    }
    try {
        function();
    } catch (...) {
        if (previous >= 0 && previous != device)
            report_acl(aclrtSetDevice(previous), "restore device after ACL failure");
        throw;
    }
    if (previous >= 0 && previous != device)
        check_acl(aclrtSetDevice(previous), "restore ACL device");
}

void capture_callback_failure(std::exception_ptr failure) noexcept {
    try {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        if (!state().callback_failure) state().callback_failure = failure;
    } catch (...) {
        std::fprintf(stderr, "ACL callback failure could not be recorded\n");
    }
}

void check_callback_failure() {
    std::exception_ptr failure;
    {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        failure = state().callback_failure;
        state().callback_failure = nullptr;
        for (const auto& entry : state().reporters) {
            std::lock_guard<std::mutex> thread_guard(entry.second->mutex);
            if (!failure && entry.second->failure) failure = entry.second->failure;
        }
    }
    if (failure) std::rethrow_exception(failure);
}

int device_count() { initialize(); return ready_device_count.load(std::memory_order_relaxed); }

void set_device(int device) {
    const uint32_t sampled_epoch = device_epoch.load(std::memory_order_acquire);
    validate_device(device);
    int32_t previous = -1;
    // A thread that has never bound a device has no context, and asking which
    // device it is on fails (107002) instead of answering "none". That is the
    // state every fresh thread starts in -- the async-execution worker among
    // them -- and binding is exactly what it is here to do, so the question
    // not having an answer is not an error. A device that cannot be bound is
    // still reported, by `aclrtSetDevice` below.
    if (aclrtGetDevice(&previous) != ACL_SUCCESS) previous = -1;
    if (previous != device) check_acl(aclrtSetDevice(device), "aclrtSetDevice");
    auto& runtime = runtime_device_state();
    runtime.current_device = runtime.device_id = device;
    if (unsigned(device) >= 64u
            || !(touched_device_mask.load(std::memory_order_acquire) & (1ull << device))) {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        state().touched.insert(device);
        if (unsigned(device) < 64u)
            touched_device_mask.fetch_or(1ull << device, std::memory_order_release);
    }
    if (backend_ready.load(std::memory_order_acquire)
            && ready_device_count.load(std::memory_order_relaxed) == 1
            && device_epoch.load(std::memory_order_acquire) == sampled_epoch) {
        device_cache.device = device;
        device_cache.epoch = sampled_epoch;
    }
    if (previous == device) return;
    try {
        for (auto callback : runtime.switch_hooks) callback(device);
    } catch (...) {
        auto failure = std::current_exception();
        // Nothing to restore on a thread that had no device to begin with.
        if (previous >= 0 && aclrtSetDevice(previous) == ACL_SUCCESS) {
            runtime.current_device = runtime.device_id = previous;
            try { for (auto callback : runtime.switch_hooks) callback(previous); }
            catch (...) { std::fprintf(stderr, "ACL device-hook rollback failed\n"); }
        }
        std::rethrow_exception(failure);
    }
}

void validate_stream(BackendStream stream) {
    initialize();
    USER_CHECK(stream.device.backend == BackendId::Acl && stream.handle)
        << "Expected an ACL stream";
    const int dev = stream.device.index;
    if (unsigned(dev) < unsigned(kFastDeviceSlots)
            && fast_compute_stream[dev].load(std::memory_order_acquire) == stream.handle)
        return;
    {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        auto found = state().streams.find(static_cast<aclrtStream>(stream.handle));
        USER_CHECK(found != state().streams.end() && found->second.device == stream.device.index)
            << "Unknown ACL stream or wrong owning device";
    }
    if (unsigned(dev) < kFastDeviceSlots)
        external_stream_used[dev].store(true, std::memory_order_release);
}

void validate_event(BackendEvent event) {
    initialize();
    USER_CHECK(event.device.backend == BackendId::Acl && event.handle)
        << "Expected an ACL event";
    std::lock_guard<std::recursive_mutex> guard(state().mutex);
    auto found = state().events.find(static_cast<aclrtEvent>(event.handle));
    USER_CHECK(found != state().events.end() && found->second.device == event.device.index)
        << "Unknown ACL event or wrong owning device";
}

void* create_stream(int device, bool external) {
    aclrtStream stream = nullptr;
    on_device(device, [&] {
        check_acl(aclrtCreateStream(&stream), "aclrtCreateStream");
        try {
            std::lock_guard<std::recursive_mutex> guard(state().mutex);
            state().streams.emplace(stream, StreamRecord{device, false});
        } catch (...) { report_acl(aclrtDestroyStream(stream), "discard ACL stream"); throw; }
        if (external && unsigned(device) < kFastDeviceSlots)
            external_stream_used[device].store(true, std::memory_order_release);
    });
    return stream;
}

void* compute_stream(int device) {
    // A cached slot is only ever filled for a device that already passed
    // validate_device() and whose stream is live, and shutdown empties the
    // cache before it destroys any stream, so a hit needs no further checks.
    if (unsigned(device) < unsigned(kFastDeviceSlots))
        if (auto* cached = fast_compute_stream[device].load(std::memory_order_acquire))
            return cached;
    validate_device(device);
    std::lock_guard<std::recursive_mutex> guard(state().mutex);
    auto found = state().compute.find(device);
    if (found == state().compute.end()) {
        auto stream = static_cast<aclrtStream>(create_stream(device, false));
        found = state().compute.emplace(device, stream).first;
    }
    if (unsigned(device) < unsigned(kFastDeviceSlots))
        fast_compute_stream[device].store(found->second, std::memory_order_release);
    return found->second;
}

// -- graph capture ---------------------------------------------------------
// CANN's model-run-instance capture records what is issued on a stream into
// a replayable aclmdlRI, as cudaStreamBeginCapture does for CUDA, and the
// replay is one aclmdlRIExecuteAsync: an aclnn operator's host time (the
// workspace query, the descriptors, the launch) is paid once, at recording.
// Relaxed mode, as on CUDA: a pool that has to grow mid-recording allocates.
// A capture that cannot start or close is not an error: the caller keeps
// launching operator by operator, as it did before.
std::atomic<int> live_graphs{0};
std::atomic<int> capturing_graphs{0};
constexpr int kMaxCaptureDevices = 64;
std::atomic<void*> capturing_stream_by_device[kMaxCaptureDevices];
struct StagedH2D {
    void* pinned = nullptr;
    VarPtr source_var;
    size_t size = 0;

    StagedH2D() = default;
    StagedH2D(void* p, Var* sv, size_t sz) : pinned(p), source_var(sv), size(sz) {
        if (source_var.ptr) register_native_var_root(source_var.ptr);
    }
    ~StagedH2D() { reset(); }
    StagedH2D(const StagedH2D&) = delete;
    StagedH2D& operator=(const StagedH2D&) = delete;
    StagedH2D(StagedH2D&& other) noexcept
        : pinned(other.pinned), source_var(std::move(other.source_var)), size(other.size) {
        other.pinned = nullptr;
        other.size = 0;
    }
    StagedH2D& operator=(StagedH2D&& other) noexcept {
        if (this != &other) {
            reset();
            pinned = other.pinned;
            source_var = std::move(other.source_var);
            size = other.size;
            other.pinned = nullptr;
            other.size = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (source_var.ptr) {
            unregister_native_var_root(source_var.ptr);
            source_var.free_liveness();
        }
        if (pinned) {
            report_acl(aclrtFreeHost(pinned), "aclrtFreeHost");
            pinned = nullptr;
        }
        size = 0;
    }
};
std::mutex g_graph_host_staging_mu;
std::vector<StagedH2D> g_capturing_host_staging[kMaxCaptureDevices];
std::unordered_map<void*, std::vector<StagedH2D>> g_graph_host_staging;

void free_graph_host_staging(std::vector<StagedH2D>& entries) {
    entries.clear();
}

bool is_stream_capturing(int device, void* stream_handle) {
    if (device < 0 || device >= kMaxCaptureDevices || !stream_handle) return false;
    return capturing_stream_by_device[device].load(std::memory_order_acquire) == stream_handle;
}

// All aclmdlRI launches for a device use its compute stream. Serialize their
// submission with observing/resetting the sticky flags at a sync boundary.
// Each allocation holds a 64-byte status followed by its dense index buffer.
constexpr size_t status_bytes = 64;
struct FreeEmbeddingBlock {
    void operator()(void* p) const noexcept { report_acl(aclrtFree(p), "free embedding scratch"); }
};
using EmbeddingBlock = std::unique_ptr<void, FreeEmbeddingBlock>;
struct IndexErrorRecord {
    int64_t invalid, index, rows;
};
struct GraphChecks {
    std::vector<EmbeddingBlock> blocks;
    bool pending = false;
    bool resetting = false;

    void inspect(aclrtStream stream, IndexErrorRecord& first) {
        resetting = false;
        if (!pending) return;
        for (const auto& block : blocks) {
            IndexErrorRecord result{};
            check_acl(aclrtMemcpy(&result, sizeof(result), block.get(), sizeof(result),
                                  ACL_MEMCPY_DEVICE_TO_HOST), "read embedding status");
            if (!result.invalid) continue;
            if (!first.invalid) first = result;
            // A retiring graph will never be launched again.
            if (stream) {
                check_acl(aclrtMemsetAsync(block.get(), status_bytes, 0, status_bytes, stream),
                          "clear embedding status");
                resetting = true;
            }
        }
        pending = false;
    }
};
struct DeviceChecks {
    std::mutex mutex;
    GraphChecks recording;
    std::unordered_map<void*, GraphChecks> graphs;
    std::vector<EmbeddingBlock> retired;
    IndexErrorRecord deferred{};
};
DeviceChecks embedding_checks[kMaxCaptureDevices];

void sync_checked(int device, aclrtStream stream) {
    auto wait = [&] {
        if (stream) check_acl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
        else check_acl(aclrtSynchronizeDevice(), "aclrtSynchronizeDevice");
    };
    if (unsigned(device) >= kMaxCaptureDevices) return wait();
    auto compute = static_cast<aclrtStream>(fast_compute_stream[device].load(std::memory_order_acquire));
    if (stream && stream != compute) return wait();
    auto& checks = embedding_checks[device];
    IndexErrorRecord error{};
    {
        std::unique_lock<std::mutex> lock(checks.mutex);
        if (checks.graphs.empty() && !checks.deferred.invalid
                && (stream != nullptr || checks.retired.empty())) {
            lock.unlock();
            return wait();
        }
        wait();
        if (stream == nullptr && !checks.retired.empty())
            checks.retired.clear();
        for (auto& entry : checks.graphs)
            entry.second.inspect(compute, checks.deferred);
        error = checks.deferred;
        checks.deferred = {};
    }
    USER_CHECK(!error.invalid) << "embedding index out of range:" << error.index
                               << "for" << error.rows << "rows";
}

// The last graph gone: what was kept for the recordings can go too.
void graph_gone() {
    if (live_graphs.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    acl_workspace_release_retired();
    acl_scalar_cache_release_retired();
    acl_foreach_coefficients_release_retired();
    acl_adamw_descs_release_retired();
}

bool graph_capture_begin(int device) {
    bool started = false;
    void* cap_stream = nullptr;
    on_device(device, [&] {
        cap_stream = compute_stream(device);
        auto stream = static_cast<aclrtStream>(cap_stream);
        const aclError status = aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_RELAXED);
        if (status != ACL_SUCCESS) {
            LOGvv << "ACL graph capture could not start:" << acl_error_to_string(status);
            return;
        }
        started = true;
    });
    // Counted from the start of the recording: what the recording reads has
    // to be kept from then on.
    if (started) {
        if (device >= 0 && device < kMaxCaptureDevices) {
            std::vector<StagedH2D> stale;
            {
                std::lock_guard<std::mutex> guard(g_graph_host_staging_mu);
                stale.swap(g_capturing_host_staging[device]);
            }
            free_graph_host_staging(stale);
            capturing_stream_by_device[device].store(cap_stream, std::memory_order_release);
        }
        live_graphs.fetch_add(1, std::memory_order_acq_rel);
        capturing_graphs.fetch_add(1, std::memory_order_acq_rel);
    }
    return started;
}

void* graph_capture_end(int device) {
    aclmdlRI model = nullptr;
    on_device(device, [&] {
        auto stream = static_cast<aclrtStream>(compute_stream(device));
        const aclError status = aclmdlRICaptureEnd(stream, &model);
        if (status != ACL_SUCCESS || !model) {
            LOGvv << "ACL graph capture did not close:" << acl_error_to_string(status);
            if (model) report_acl(aclmdlRIDestroy(model), "aclmdlRIDestroy");
            model = nullptr;
        }
        if (unsigned(device) < kMaxCaptureDevices) {
            auto& checks = embedding_checks[device];
            std::lock_guard<std::mutex> lock(checks.mutex);
            if (model && !checks.recording.blocks.empty())
                checks.graphs.emplace(reinterpret_cast<void*>(model), std::move(checks.recording));
            checks.recording = {};
        }
    });
    std::vector<StagedH2D> staged_host;
    if (device >= 0 && device < kMaxCaptureDevices) {
        capturing_stream_by_device[device].store(nullptr, std::memory_order_release);
        std::lock_guard<std::mutex> guard(g_graph_host_staging_mu);
        staged_host.swap(g_capturing_host_staging[device]);
    }
    int cur_cap = capturing_graphs.load(std::memory_order_acquire);
    while (cur_cap > 0 && !capturing_graphs.compare_exchange_weak(
            cur_cap, cur_cap - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {}
    if (model) {
        if (!staged_host.empty()) {
            std::lock_guard<std::mutex> guard(g_graph_host_staging_mu);
            g_graph_host_staging[reinterpret_cast<void*>(model)] = std::move(staged_host);
        }
    } else {
        free_graph_host_staging(staged_host);
        graph_gone();
    }
    return reinterpret_cast<void*>(model);
}

void graph_launch(void* graph, int device) {
    struct RefreshItem {
        void* pinned;
        Var* source_var;
        size_t size;
    };
    std::vector<RefreshItem> to_check;
    {
        std::lock_guard<std::mutex> guard(g_graph_host_staging_mu);
        auto it = g_graph_host_staging.find(graph);
        if (it != g_graph_host_staging.end()) {
            for (const auto& entry : it->second) {
                if (entry.source_var.ptr) {
                    to_check.push_back({entry.pinned, entry.source_var.ptr, entry.size});
                }
            }
        }
    }
    on_device(device, [&] {
        void* stream_handle = compute_stream(device);
        auto stream = static_cast<aclrtStream>(stream_handle);
        if (!to_check.empty()) {
            bool synced = false;
            for (const auto& item : to_check) {
                Var* sv = item.source_var;
                if (!sv || !sv->mem_ptr || !sv->allocator || sv->allocator->is_cuda()
                        || static_cast<size_t>(sv->size) < item.size) {
                    throw std::runtime_error(
                        "Captured ACL H2D staging source is no longer a valid host buffer; "
                        "the recording must be released");
                }
                if (std::memcmp(item.pinned, sv->mem_ptr, item.size) != 0) {
                    if (!synced) {
                        sync_checked(device, stream);
                        synced = true;
                    }
                    std::memcpy(item.pinned, sv->mem_ptr, item.size);
                }
            }
        }
        auto launch = [&] {
            check_acl(aclmdlRIExecuteAsync(reinterpret_cast<aclmdlRI>(graph), stream),
                      "aclmdlRIExecuteAsync");
        };
        if (unsigned(device) >= kMaxCaptureDevices) return launch();
        auto& checks = embedding_checks[device];
        std::lock_guard<std::mutex> lock(checks.mutex);
        launch();
        auto it = checks.graphs.find(graph);
        if (it != checks.graphs.end()) it->second.pending = true;
    });
}

void graph_release(void* graph, int device) {
    on_device(device, [&] {
        GraphChecks retiring;
        if (unsigned(device) < kMaxCaptureDevices) {
            auto& checks = embedding_checks[device];
            std::lock_guard<std::mutex> lock(checks.mutex);
            auto it = checks.graphs.find(graph);
            if (it != checks.graphs.end()) {
                auto& entry = it->second;
                if (entry.pending || entry.resetting) {
                    auto stream = static_cast<aclrtStream>(compute_stream(device));
                    check_acl(aclrtSynchronizeStream(stream), "drain embedding graph");
                    // Release may run from a destructor. Preserve any unobserved
                    // error for the next explicit synchronization on this device.
                    entry.inspect(nullptr, checks.deferred);
                }
                retiring = std::move(entry);
                checks.graphs.erase(it);
            }
        }
        report_acl(aclmdlRIDestroy(reinterpret_cast<aclmdlRI>(graph)), "aclmdlRIDestroy");
    });
    std::vector<StagedH2D> staged_host;
    {
        std::lock_guard<std::mutex> guard(g_graph_host_staging_mu);
        auto it = g_graph_host_staging.find(graph);
        if (it != g_graph_host_staging.end()) {
            staged_host = std::move(it->second);
            g_graph_host_staging.erase(it);
        }
    }
    free_graph_host_staging(staged_host);
    graph_gone();
}

void synchronize_stream(BackendStream stream) {
    validate_stream(stream);
    on_device(stream.device.index, [&] {
        sync_checked(stream.device.index, static_cast<aclrtStream>(stream.handle));
    });
    check_callback_failure();
}

void destroy_stream(BackendStream stream) {
    validate_stream(stream);
    bool subscribed = false;
    uint64_t reporter_id = 0;
    {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        auto found = state().streams.find(static_cast<aclrtStream>(stream.handle));
        USER_CHECK(found != state().streams.end() && found->second.device == stream.device.index)
            << "ACL stream handle is not active on device" << stream.device.index;
        subscribed = found->second.subscribed;
        if (subscribed) reporter_id = state().reporters.at(stream.device.index)->id;
        // Unpublish before draining or destroying so no concurrent lock-free
        // validate_stream/compute_stream caller can observe the dying handle.
        auto compute = state().compute.find(stream.device.index);
        if (compute != state().compute.end() && compute->second == stream.handle) {
            if (unsigned(stream.device.index) < unsigned(kFastDeviceSlots))
                fast_compute_stream[stream.device.index].store(nullptr, std::memory_order_release);
            state().compute.erase(compute);
        }
        state().streams.erase(found);
    }
    on_device(stream.device.index, [&] {
        aclrtStream raw = static_cast<aclrtStream>(stream.handle);
        std::exception_ptr first_err;
        try {
            check_acl(aclrtSynchronizeStream(raw), "aclrtSynchronizeStream");
        } catch (...) {
            first_err = std::current_exception();
        }
        if (subscribed) {
            if (first_err)
                report_acl(aclrtUnSubscribeReport(reporter_id, raw), "aclrtUnSubscribeReport");
            else
                try { check_acl(aclrtUnSubscribeReport(reporter_id, raw), "aclrtUnSubscribeReport"); }
                catch (...) { first_err = std::current_exception(); }
        }
        if (first_err) {
            report_acl(aclrtDestroyStream(raw), "aclrtDestroyStream");
            std::rethrow_exception(first_err);
        }
        check_acl(aclrtDestroyStream(raw), "aclrtDestroyStream");
    });
    check_callback_failure();
}

void* create_event(int device, bool timing) {
    aclrtEvent event = nullptr;
    on_device(device, [&] {
        // `...ExWithFlag` for the plain event because the caller records it
        // again every time it needs it -- the compute-stream handoff keeps
        // one event per device and records it once per batch -- and only
        // that constructor gives an event that "can be reused naturally".
        // An `aclrtCreateEvent` event fails the second record with
        // ACL_ERROR_RT_FEATURE_NOT_SUPPORT (207000).
        auto status = timing ? aclrtCreateEventWithFlag(&event, ACL_EVENT_TIME_LINE)
                             : aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC);
        check_acl(status, "create ACL event");
        try {
            std::lock_guard<std::recursive_mutex> guard(state().mutex);
            state().events.emplace(event, EventRecord{device, timing, nullptr});
        } catch (...) { report_acl(aclrtDestroyEvent(event), "discard ACL event"); throw; }
    });
    return event;
}

void destroy_event(BackendEvent event) {
    validate_event(event);
    on_device(event.device.index, [&] {
        check_acl(aclrtDestroyEvent(static_cast<aclrtEvent>(event.handle)), "aclrtDestroyEvent");
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        state().events.erase(static_cast<aclrtEvent>(event.handle));
    });
}

void record_event(BackendEvent event, BackendStream stream) {
    validate_event(event);
    validate_stream(stream);
    USER_CHECK(event.device.index == stream.device.index) << "ACL event and stream must share a device";
    on_device(stream.device.index, [&] {
        check_acl(aclrtRecordEvent(static_cast<aclrtEvent>(event.handle), static_cast<aclrtStream>(stream.handle)), "aclrtRecordEvent");
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        state().events.at(static_cast<aclrtEvent>(event.handle)).recorded_on = static_cast<aclrtStream>(stream.handle);
    });
}

void synchronize_event(BackendEvent event) {
    validate_event(event);
    on_device(event.device.index, [&] {
        check_acl(aclrtSynchronizeEvent(static_cast<aclrtEvent>(event.handle)), "aclrtSynchronizeEvent");
    });
    check_callback_failure();
}

bool query_event(BackendEvent event) {
    validate_event(event);
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    on_device(event.device.index, [&] {
        check_acl(aclrtQueryEventStatus(static_cast<aclrtEvent>(event.handle), &status),
                  "aclrtQueryEventStatus");
    });
    return status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
}

float elapsed_event(BackendEvent start, BackendEvent end) {
    validate_event(start);
    validate_event(end);
    USER_CHECK(start.device.index == end.device.index) << "ACL timing events must share a device";
    aclrtStream stream;
    {
        std::lock_guard<std::recursive_mutex> guard(state().mutex);
        const auto& first = state().events.at(static_cast<aclrtEvent>(start.handle));
        const auto& last = state().events.at(static_cast<aclrtEvent>(end.handle));
        USER_CHECK(first.timing && last.timing && first.recorded_on
                   && first.recorded_on == last.recorded_on)
            << "ACL timing requires two timing events recorded on one stream";
        stream = last.recorded_on;
    }
    float milliseconds = 0;
    on_device(start.device.index, [&] {
        sync_checked(start.device.index, stream);
        check_acl(aclrtEventElapsedTime(&milliseconds, static_cast<aclrtEvent>(start.handle),
                                      static_cast<aclrtEvent>(end.handle)), "aclrtEventElapsedTime");
    });
    check_callback_failure();
    return milliseconds;
}

void wait_event(BackendStream stream, BackendEvent event) {
    validate_stream(stream);
    validate_event(event);
    USER_CHECK(stream.device.index == event.device.index)
        << "Cross-device ACL event waits are not supported";
    on_device(stream.device.index, [&] {
        check_acl(aclrtStreamWaitEvent(static_cast<aclrtStream>(stream.handle),
                                      static_cast<aclrtEvent>(event.handle)), "aclrtStreamWaitEvent");
    });
}

void synchronize(uint64 devices) {
    initialize();
    if (!devices) {
        int device = acl_runtime_current_device();
        USER_CHECK(device >= 0) << "No ACL device is available";
        on_device(device, [device] { sync_checked(device, nullptr); });
    } else {
        for (int device = 0; device < 64; ++device)
            if (devices & (1ull << device))
                on_device(device, [device] { sync_checked(device, nullptr); });
    }
    check_callback_failure();
}

aclrtMemcpyKind copy_kind(Device destination, Device source) {
    USER_CHECK((destination.backend == BackendId::Cpu || destination.backend == BackendId::Acl)
               && (source.backend == BackendId::Cpu || source.backend == BackendId::Acl))
        << "ACL copy cannot use another accelerator backend";
    USER_CHECK(destination.backend == BackendId::Acl || source.backend == BackendId::Acl)
        << "ACL copy requires an ACL endpoint";
    if (source.backend == BackendId::Cpu) return ACL_MEMCPY_HOST_TO_DEVICE;
    if (destination.backend == BackendId::Cpu) return ACL_MEMCPY_DEVICE_TO_HOST;
    return ACL_MEMCPY_DEVICE_TO_DEVICE;
}

void enable_peer_copy(int destination, int source) {
    auto& owner = state();
    std::lock_guard<std::recursive_mutex> guard(owner.mutex);
    if (owner.peer_access.count({destination, source})) return;
    int32_t supported = 0;
    check_acl(aclrtDeviceCanAccessPeer(&supported, destination, source),
              "aclrtDeviceCanAccessPeer");
    USER_CHECK(supported) << "ACL devices do not support peer access:"
                          << destination << "<-" << source;
    check_acl(aclrtDeviceCanAccessPeer(&supported, source, destination),
              "aclrtDeviceCanAccessPeer");
    USER_CHECK(supported) << "ACL devices do not support peer access:"
                          << source << "<-" << destination;
    // Both directions at once: ACL enables access one way per call, and the
    // tensor that just came over is as likely to go back.
    for (auto pair : {std::make_pair(destination, source),
                      std::make_pair(source, destination)}) {
        if (owner.peer_access.count(pair)) continue;
        on_device(pair.first, [&] {
            check_acl(aclrtDeviceEnablePeerAccess(pair.second, 0),
                      "aclrtDeviceEnablePeerAccess");
        });
        owner.peer_access.insert(pair);
    }
}

void copy_async(void* destination, Device destination_device, const void* source,
                Device source_device, size_t size, BackendStream stream) {
    if (!size) return;
    auto kind = copy_kind(destination_device, source_device);
    validate_stream(stream);
    const int device = destination_device.backend == BackendId::Acl
        ? destination_device.index : source_device.index;
    USER_CHECK(device == stream.device.index) << "ACL copy stream belongs to another device";
    if (source_device.backend == BackendId::Acl
            && destination_device.backend == BackendId::Acl
            && source_device.index != destination_device.index) {
        enable_peer_copy(destination_device.index, source_device.index);
        // The destination stream cannot wait on an event of the source
        // device, so the producers there are finished before this copy is
        // queued rather than ordered against.
        synchronize(1ull << source_device.index);
    }
    on_device(device, [&] {
        check_acl(aclrtMemcpyAsync(destination, size, source, size, kind,
                                   static_cast<aclrtStream>(stream.handle)), "aclrtMemcpyAsync");
    });
}

void copy(void* destination, Device destination_device, const void* source,
          Device source_device, size_t size, bool ordered) {
    if (!size) return;
    const int device = destination_device.backend == BackendId::Acl
        ? destination_device.index : source_device.index;
    BackendStream stream{{BackendId::Acl, device}, compute_stream(device)};
    const auto kind = copy_kind(destination_device, source_device);
    const bool capturing_h2d = ordered
        && source_device.backend == BackendId::Cpu
        && destination_device.backend == BackendId::Acl
        && is_stream_capturing(device, stream.handle);
    if (capturing_h2d) {
        // Stage host bytes into graph-owned page-locked memory so captured
        // aclrtMemcpyAsync never reads freed temporary host buffers and
        // satisfies CANN's pinned-host requirement for aclmdlRI capture.
        void* pinned = nullptr;
        check_acl(aclrtMallocHost(&pinned, size), "aclrtMallocHost");
        Var* src_var = current_capture_h2d_source_var();
        Var* tracked_src = (src_var && src_var->mem_ptr == source
                            && static_cast<size_t>(src_var->size) >= size)
            ? src_var : nullptr;
        // StagedH2D owns pinned host memory and native root registration via RAII.
        StagedH2D entry(pinned, tracked_src, size);
        std::memcpy(entry.pinned, source, size);
        void* staged_ptr = entry.pinned;
        {
            std::lock_guard<std::mutex> guard(g_graph_host_staging_mu);
            g_capturing_host_staging[device].push_back(std::move(entry));
        }
        copy_async(destination, destination_device, staged_ptr, source_device, size, stream);
        return;
    }
    // A non-ordered D2H is the blocking host-read boundary used by the
    // finished-tensor fast path.  aclrtMemcpy already waits for the device
    // producer and completes the host write, while the async-plus-stream
    // synchronize sequence adds a second host/runtime round trip for every
    // transfer size.  Keep ordered copies on the stream path because they
    // establish an explicit dependency for a later device consumer.
    if (!ordered && destination_device.backend == BackendId::Cpu
            && source_device.backend == BackendId::Acl) {
        on_device(device, [&] {
            check_acl(aclrtMemcpy(destination, size, source, size, kind),
                      "aclrtMemcpy");
        });
        return;
    }
    copy_async(destination, destination_device, source, source_device, size, stream);
    if (!ordered || destination_device.backend == BackendId::Cpu
                 || source_device.backend == BackendId::Cpu)
        synchronize_stream(stream);
}

void finalize_if_unused() noexcept {
    auto& owner = state();
    std::lock_guard<std::recursive_mutex> guard(owner.mutex);
    if (!owner.drained || !owner.resources_closed || owner.finalized || !owner.memory.empty()) return;
    owner.finalized = true;
    if (owner.owns_acl_runtime) {
        for (int device : owner.touched)
            report_acl(aclrtResetDevice(device), "aclrtResetDevice");
        report_acl(aclFinalize(), "aclFinalize");
    }
}

namespace {
// 207001, ACL_ERROR_RT_MEMORY_ALLOCATION.  Only this specific refusal means
// "the peer pool cannot serve this size", and only then is the fallback used.
constexpr aclError kAclErrorRtMemoryAllocation = static_cast<aclError>(207001);
constexpr int kMaxTrackedDevices = 64;
// One flag per device: a refusal on one card must not downgrade allocations
// on the other cards, which may still have P2P capacity.
std::atomic<bool> p2p_refused_by_device[kMaxTrackedDevices];

// `JT_ACL_DISABLE_P2P=1` exercises the ordinary-HBM path (and the peer copy
// that then has to enable the pair itself) without waiting for a real 207001.
bool p2p_disabled_by_env() {
    static const bool disabled = [] {
        const char* value = std::getenv("JT_ACL_DISABLE_P2P");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return disabled;
}

bool p2p_refused_on(int device) {
    if (p2p_disabled_by_env()) return true;
    return device >= 0 && device < kMaxTrackedDevices
        && p2p_refused_by_device[device].load(std::memory_order_relaxed);
}

void p2p_refuse(int device) {
    if (device >= 0 && device < kMaxTrackedDevices) {
        p2p_refused_by_device[device].store(true, std::memory_order_relaxed);
    }
}
}  // namespace

void* allocate_memory(int device, BackendMemoryKind kind, size_t size) {
    if (!size) return nullptr;
    USER_CHECK(kind != BackendMemoryKind::Managed) << "ACL has no managed-memory allocator";
    void* pointer = nullptr;
    on_device(device, [&] {
        // Storage that may later be read from a peer has to be reachable
        // through the peer link from its first allocation, and which tensors
        // those are is not known here.
        //
        // The P2P pool is capped far below the card's HBM on 910B3: after the
        // process has touched a second device, an allocation served from
        // ACL_MEM_MALLOC_HUGE_FIRST_P2P can fail with 207001 while HBM is
        // still mostly free.  Remembering that refusal avoids one failed
        // aclrtMalloc per tensor, which dominated the offloader's parameter
        // moves (17 s to stage a 10 GiB module).  The memory is refused
        // *per device* and only for an ACL allocation failure: a device that
        // still has P2P capacity keeps using it, and any other error (bad
        // device, invalid size) is reported unchanged instead of being
        // retried against ordinary HBM.  Ordinary HBM remains usable for
        // cross-device copies -- `enable_peer_copy` enables the pair and
        // re-checks `aclrtDeviceCanAccessPeer` when the copy is issued.
        const bool p2p_policy =
            ready_device_count.load(std::memory_order_relaxed) > 1
            && !p2p_refused_on(device);
        auto policy = p2p_policy ? ACL_MEM_MALLOC_HUGE_FIRST_P2P
                                 : ACL_MEM_MALLOC_HUGE_FIRST;
        aclError status = kind == BackendMemoryKind::Pinned
            ? aclrtMallocHost(&pointer, size)
            : aclrtMalloc(&pointer, size, policy);
        if (status != ACL_SUCCESS && p2p_policy
                && kind != BackendMemoryKind::Pinned
                && status == kAclErrorRtMemoryAllocation) {
            p2p_refuse(device);
            status = aclrtMalloc(&pointer, size, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        if (status == kAclErrorRtMemoryAllocation && kind != BackendMemoryKind::Pinned) {
            size_t device_free = 0, device_total = 0;
            aclError info = aclrtGetMemInfo(ACL_DDR_MEM, &device_free, &device_total);
            string advice = info == ACL_SUCCESS && size > device_total
                ? "This one allocation is larger than the whole device, "
                  "so freeing memory will not help; check the shape of "
                  "the operator that requested it."
                : "Another process may be holding the device; reduce the "
                  "batch size, or set auto_flush_ops=0 to let the whole "
                  "graph be scheduled at once, which frees intermediates "
                  "earlier.";
            throw DeviceOutOfMemoryError(
                device_out_of_memory_message(
                    device, size, info == ACL_SUCCESS ? (int64)device_free : -1,
                    info == ACL_SUCCESS ? (int64)device_total : -1, -1,
                    "ACL", "NPU") +
                " " + advice);
        }
        check_acl(status, "allocate ACL memory");
        try {
            std::lock_guard<std::recursive_mutex> guard(state().mutex);
            state().memory.emplace(pointer, MemoryRecord{device, kind});
        } catch (...) {
            report_acl(kind == BackendMemoryKind::Pinned ? aclrtFreeHost(pointer) : aclrtFree(pointer), "discard ACL allocation");
            throw;
        }
    });
    return pointer;
}

void free_memory(int device, BackendMemoryKind kind, void* pointer) {
    if (!pointer) return;
    auto& owner = state();
    std::vector<int> users{device};
    {
        std::lock_guard<std::recursive_mutex> guard(owner.mutex);
        auto found = owner.memory.find(pointer);
        USER_CHECK(found != owner.memory.end() && found->second.device == device && found->second.kind == kind)
            << "ACL allocation does not belong to this device and memory kind";
        if (owner.draining_thread != std::thread::id{} && !owner.drained) return;
        // Pinned host storage can be the endpoint of copies on any device,
        // independently of which device owned its allocation request.
        if (kind == BackendMemoryKind::Pinned)
            for (int touched : owner.touched)
                if (touched != device) users.push_back(touched);
    }
    int32_t previous = -1;
    check_acl(aclrtGetDevice(&previous), "aclrtGetDevice before free");
    // Returning a block to the caching allocator is stream-ordered reuse;
    // releasing its underlying allocation is different. ACL's raw free does
    // not wait for queued kernels or copies. Pool trimming, GC and allocation
    // retries can reach here while those tasks still use the allocation.
    // Synchronize only at this SDK release boundary, including pinned sources
    // of asynchronous copies, before making the address inaccessible.
    int32_t selected = previous;
    aclError sync_status = ACL_SUCCESS;
    for (int user : users) {
        if (selected != user) {
            sync_status = aclrtSetDevice(user);
            if (sync_status != ACL_SUCCESS) break;
            selected = user;
        }
        sync_status = aclrtSynchronizeDevice();
        if (sync_status != ACL_SUCCESS) break;
    }
    auto status = sync_status == ACL_SUCCESS
        ? (kind == BackendMemoryKind::Pinned ? aclrtFreeHost(pointer) : aclrtFree(pointer))
        : sync_status;
    if (previous >= 0 && previous != selected) report_acl(aclrtSetDevice(previous), "restore ACL device after free");
    check_acl(sync_status, "synchronize ACL memory before free");
    check_acl(status, "free ACL memory");
    {
        std::lock_guard<std::recursive_mutex> guard(owner.mutex);
        owner.memory.erase(pointer);
    }
    finalize_if_unused();
}

// ACL must not borrow the CUDA allocator stack.  Apart from selecting the
// wrong driver API, doing so loses the ACL device id used by allocation
// placement and shutdown accounting.  Keep this thin adapter here so the
// public BackendOps allocator contract and the native ACL allocation ledger
// have one owner.
class AclAllocator final : public Allocator {
    int device_;
    BackendMemoryKind kind_;
public:
    AclAllocator(int device, BackendMemoryKind kind) : device_(device), kind_(kind) {}
    uint64 flags() const override {
        return kind_ == BackendMemoryKind::Pinned ? 0 : Allocator::_cuda;
    }
    int device() const override {
        return kind_ == BackendMemoryKind::Pinned ? -1 : device_;
    }
    const char* name() const override {
        return kind_ == BackendMemoryKind::Pinned ? "acl_pinned" : "acl_device";
    }
    void* alloc(size_t size, size_t& allocation) override {
        allocation = size;
        return allocate_memory(device_, kind_, size);
    }
    void free(void* pointer, size_t size, const size_t&) override {
        free_memory(device_, kind_, pointer);
        (void)size;
    }
    bool can_share() const override { return false; }
};

Allocator* acl_allocator(int device, BackendMemoryKind kind) {
    USER_CHECK(kind == BackendMemoryKind::Device || kind == BackendMemoryKind::Pinned)
        << "ACL allocator does not support managed memory";
    validate_device(device);
    static std::mutex mutex;
    static std::map<std::pair<int, BackendMemoryKind>, std::unique_ptr<AclAllocator>> allocators;
    std::lock_guard<std::mutex> guard(mutex);
    auto key = std::make_pair(device, kind);
    auto found = allocators.find(key);
    if (found == allocators.end())
        found = allocators.emplace(key, std::make_unique<AclAllocator>(device, kind)).first;
    return found->second.get();
}

void memory_info(int device, size_t& free, size_t& total) {
    on_device(device, [&] {
        size_t f = 0, t = 0;
        aclError err = aclrtGetMemInfo(ACL_HBM_MEM, &f, &t);
        if (err != ACL_SUCCESS || t == 0) {
            check_acl(aclrtGetMemInfo(ACL_DDR_MEM, &f, &t), "aclrtGetMemInfo");
        }
        free = f;
        total = t;
    });
}

// ACL documents these as process-wide runtime options. Nothing is shadowed
// in a flag here: every query reads the option back out of the runtime, and
// every failure escapes rather than being reported as "not deterministic".
bool get_deterministic_algorithms() {
    initialize();
    std::lock_guard<std::recursive_mutex> guard(state().mutex);
    int64_t value = -1;
    check_acl(aclrtGetSysParamOpt(ACL_OPT_DETERMINISTIC, &value),
              "aclrtGetSysParamOpt(DETERMINISTIC)");
    if (value != 0 && value != 1)
        throw std::runtime_error("ACL returned an unknown deterministic algorithm policy value");
    return value == 1;
}

void set_deterministic_algorithms(bool enabled) {
    initialize();
    std::lock_guard<std::recursive_mutex> guard(state().mutex);
    check_acl(aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, enabled ? 1 : 0),
              "aclrtSetSysParamOpt(DETERMINISTIC)");
}

struct Callback { void (*function)(void*); void* argument; };

void run_callback(void* pointer) noexcept {
    std::unique_ptr<Callback> callback(static_cast<Callback*>(pointer));
    try { callback->function(callback->argument); }
    catch (...) { capture_callback_failure(std::current_exception()); }
}

ReportThread& reporter_for(int device) {
    std::lock_guard<std::recursive_mutex> guard(state().mutex);
    USER_CHECK(!state().shutdown) << "ACL backend has been shut down";
    auto found = state().reporters.find(device);
    if (found != state().reporters.end()) return *found->second;
    auto insertion = state().reporters.emplace(device, std::make_unique<ReportThread>());
    auto* value = insertion.first->second.get();
    try {
      value->worker = std::thread([value, device] {
        try {
            check_acl(aclrtSetDevice(device), "ACL callback device");
            {
                std::lock_guard<std::mutex> guard(value->mutex);
                value->id = static_cast<uint64_t>(pthread_self());
                value->started = true;
            }
            value->ready.notify_one();
            while (!value->stop.load(std::memory_order_acquire)) {
                auto status = aclrtProcessReport(50);
                if (status == ACL_ERROR_RT_THREAD_SUBSCRIBE)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (status != ACL_SUCCESS && status != ACL_ERROR_RT_REPORT_TIMEOUT
                        && status != ACL_ERROR_RT_THREAD_SUBSCRIBE)
                    check_acl(status, "aclrtProcessReport");
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(value->mutex);
            value->failure = std::current_exception();
            value->started = true;
            value->ready.notify_one();
        }
      });
      {
        std::unique_lock<std::mutex> ready(value->mutex);
        value->ready.wait(ready, [&] { return value->started; });
        if (value->failure) {
            auto failure = value->failure;
            ready.unlock();
            std::rethrow_exception(failure);
        }
      }
    } catch (...) {
        value->stop.store(true, std::memory_order_release);
        if (value->worker.joinable()) value->worker.join();
        state().reporters.erase(insertion.first);
        throw;
    }
    return *value;
}

void host_callback(BackendStream stream, void (*function)(void*), void* argument) {
    USER_CHECK(function) << "ACL host callback must be callable";
    validate_stream(stream);
    auto& reporter = reporter_for(stream.device.index);
    check_callback_failure();
    auto callback = std::make_unique<Callback>(Callback{function, argument});
    on_device(stream.device.index, [&] {
        {
            std::lock_guard<std::recursive_mutex> guard(state().mutex);
            auto& record = state().streams.at(static_cast<aclrtStream>(stream.handle));
            if (!record.subscribed) {
                check_acl(aclrtSubscribeReport(reporter.id, static_cast<aclrtStream>(stream.handle)), "aclrtSubscribeReport");
                record.subscribed = true;
            }
        }
        check_acl(aclrtLaunchCallback(run_callback, callback.get(), ACL_CALLBACK_BLOCK,
                                      static_cast<aclrtStream>(stream.handle)), "aclrtLaunchCallback");
        callback.release();
    });
}

void peer_access(int from, int to) {
    validate_device(from);
    validate_device(to);
    if (from == to) return;
    enable_peer_copy(from, to);
}

const char* acl_device_name(int device) {
    const char* name = nullptr;
    on_device(device, [&] { name = aclrtGetSocName(); });
    return name;
}

struct Finalizer { ~Finalizer() { shutdown_acl_backend(); } } finalizer;

} // namespace

int acl_runtime_current_device() {
    // Hot path: one thread-local read on a single-device process, otherwise a
    // lock-free initialize() plus the authoritative aclrtGetDevice. Around a
    // dozen callers ask this per ACL operator (the allocator, the executor,
    // mallocWorkSpace, acl_workspace_address and acl_current_stream).
    const uint32_t epoch = device_epoch.load(std::memory_order_acquire);
    auto& cache = device_cache;
    if (cache.epoch == epoch && backend_ready.load(std::memory_order_acquire))
        return cache.device;
    const uint32_t sampled_epoch = device_epoch.load(std::memory_order_acquire);
    initialize();
    const int count = ready_device_count.load(std::memory_order_relaxed);
    if (!count) return -1;
    int32_t device = -1;
    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
        // A thread that has never bound a device has no context, and ACL
        // answers "which device am I on" with a failure (107002) rather than
        // "none". Every thread but the first starts there -- a dataloader
        // thread, the async-execution worker -- and the answer it is owed is
        // the device the process is using, so bind that one here instead of
        // making a second thread's first operator an error.
        device = runtime_device_state().device_id;
        if (device < 0) device = 0;
        check_acl(aclrtSetDevice(device), "aclrtSetDevice");
    }
    if (count == 1
            && backend_ready.load(std::memory_order_acquire)
            && device_epoch.load(std::memory_order_acquire) == sampled_epoch) {
        cache.device = device;
        cache.epoch = sampled_epoch;
    }
    return device;
}

aclrtStream acl_current_stream() {
    return static_cast<aclrtStream>(compute_stream(acl_runtime_current_device()));
}

bool acl_has_external_streams(int device) noexcept {
    return device >= 0 && device < kFastDeviceSlots
        && external_stream_used[device].load(std::memory_order_acquire);
}

bool acl_backend_is_alive() noexcept {
    return backend_ready.load(std::memory_order_acquire);
}

AclEmbeddingScratch acl_capture_embedding_scratch(size_t bytes) {
    int device = acl_runtime_current_device();
    USER_CHECK(is_stream_capturing(device, aclstream)) << "Expected ACL capture on embedding stream";
    USER_CHECK(bytes && bytes <= SIZE_MAX - status_bytes) << "Invalid embedding scratch size";
    void* ptr = nullptr;
    check_acl(aclrtMalloc(&ptr, status_bytes + bytes, ACL_MEM_MALLOC_HUGE_FIRST),
              "allocate embedding scratch");
    EmbeddingBlock block(ptr);
    // The compute stream is being captured here. Initialize the fresh status
    // on a private helper stream so this memset is neither recorded nor a
    // synchronous operation on the captured stream. It is paid once per
    // capture and never repeated by graph replay.
    aclrtStream helper = nullptr;
    bool memset_submitted = false;
    bool helper_synced = false;
    try {
        check_acl(aclrtCreateStream(&helper), "create embedding status stream");
        check_acl(aclrtMemsetAsync(ptr, status_bytes, 0, status_bytes, helper),
                  "initialize embedding status");
        memset_submitted = true;
        check_acl(aclrtSynchronizeStream(helper), "initialize embedding status stream");
        helper_synced = true;
        check_acl(aclrtDestroyStream(helper), "destroy embedding status stream");
        helper = nullptr;
    } catch (...) {
        if (helper) {
            if (memset_submitted && !helper_synced) {
                if (aclrtSynchronizeStream(helper) == ACL_SUCCESS)
                    helper_synced = true;
            }
            report_acl(aclrtDestroyStream(helper), "destroy embedding status stream");
        }
        // Defer freeing device storage until a later full device sync confirms
        // the async memset on the failed helper stream is no longer in flight.
        if (memset_submitted && !helper_synced && unsigned(device) < kMaxCaptureDevices) {
            auto& checks = embedding_checks[device];
            std::lock_guard<std::mutex> lock(checks.mutex);
            checks.retired.emplace_back(std::move(block));
        }
        throw;
    }
    auto& checks = embedding_checks[device];
    std::lock_guard<std::mutex> lock(checks.mutex);
    checks.recording.blocks.emplace_back(std::move(block));
    return {static_cast<char*>(ptr) + status_bytes, ptr};
}

int acl_live_graphs() { return live_graphs.load(std::memory_order_acquire); }

bool acl_graph_capture_active() { return capturing_graphs.load(std::memory_order_acquire) > 0; }

void shutdown_acl_backend() noexcept {
    try {
    auto* owner = created_state.load(std::memory_order_acquire);
    if (!owner) return;
    {
        std::lock_guard<std::recursive_mutex> guard(owner->mutex);
        if (!owner->initialized || owner->shutdown ||
                owner->draining_thread != std::thread::id{}) return;
        owner->draining_thread = std::this_thread::get_id();
        // Gate new entrants, but keep the count available to the draining
        // thread for the device checks performed by the allocator.
        publish_fast_state(false, owner->count);
        forget_fast_compute_streams();
        touched_device_mask.store(0, std::memory_order_release);
        // Retires every thread's cached device, so a post-shutdown query goes
        // back through initialize() and raises there.
        device_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    bool drained = true;
    for (const auto& stream : owner->streams) {
        auto selected = aclrtSetDevice(stream.second.device);
        report_acl(selected, "select ACL shutdown device");
        auto status = selected == ACL_SUCCESS ? aclrtSynchronizeStream(stream.first) : selected;
        report_acl(status, "drain ACL stream");
        if (status != ACL_SUCCESS) drained = false;
    }
    if (drained) {
        {
            std::lock_guard<std::recursive_mutex> guard(owner->mutex);
            owner->drained = true;
        }
        // Allocator callbacks may query ACL state. Do not hold the state
        // mutex across workspace release, or publish shutdown before it.
        release_all_acl_workspaces();
    }
    {
        std::lock_guard<std::recursive_mutex> guard(owner->mutex);
        owner->shutdown = true;
        publish_fast_state(false, 0);
        forget_fast_compute_streams();
        device_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    if (!drained) {
        acl_async_transfer_shutdown(false);
        std::fprintf(stderr, "ACL shutdown retained resources because stream drain failed\n");
        return;
    }
    release_all_acl_foreach_coefficients();
    acl_async_transfer_shutdown();
    acl_eager_adamw_clear();
    acl_binary_scalar_pool_clear();
    acl_eager_sdpa_cache_clear();
    acl_eager_plans_clear();
    for (const auto& stream : owner->streams) {
        report_acl(aclrtSetDevice(stream.second.device), "select ACL unsubscribe device");
        if (stream.second.subscribed)
            report_acl(aclrtUnSubscribeReport(owner->reporters.at(stream.second.device)->id, stream.first), "aclrtUnSubscribeReport");
    }
    for (auto& reporter : owner->reporters) reporter.second->stop.store(true, std::memory_order_release);
    for (auto& reporter : owner->reporters)
        if (reporter.second->worker.joinable()) reporter.second->worker.join();
    for (const auto& event : owner->events) {
        report_acl(aclrtSetDevice(event.second.device), "select ACL event cleanup device");
        report_acl(aclrtDestroyEvent(event.first), "aclrtDestroyEvent");
    }
    for (const auto& stream : owner->streams) {
        report_acl(aclrtSetDevice(stream.second.device), "select ACL stream cleanup device");
        report_acl(aclrtDestroyStream(stream.first), "aclrtDestroyStream");
    }
    owner->events.clear();
    owner->streams.clear();
    owner->compute.clear();
    owner->resources_closed = true;
    finalize_if_unused();
    } catch (const std::exception& error) {
        acl_async_transfer_shutdown(false);
        std::fprintf(stderr, "ACL shutdown retained resources after failure: %s\n", error.what());
    } catch (...) {
        acl_async_transfer_shutdown(false);
        std::fprintf(stderr, "ACL shutdown retained resources after an unknown failure\n");
    }
}

BackendOps make_acl_backend() {
    BackendOps ops;
    ops.id = BackendId::Acl;
    ops.name = "acl";
    ops.device_count = device_count;
    ops.current_device = acl_runtime_current_device;
    ops.set_device = set_device;
    ops.device_name = acl_device_name;
    ops.allocator = acl_allocator;
    ops.copy = copy;
    ops.copy_async = copy_async;
    ops.synchronize = synchronize;
    ops.stream = accelerator_backend_stream;
    ops.enable_peer = peer_access;
    ops.memory_allocate = allocate_memory;
    ops.memory_free = free_memory;
    ops.memory_info = memory_info;
    ops.set_deterministic_algorithms = set_deterministic_algorithms;
    ops.get_deterministic_algorithms = get_deterministic_algorithms;
    ops.check_error = check_callback_failure;
    ops.compute_stream = compute_stream;
    ops.graph_capture_begin = graph_capture_begin;
    ops.graph_capture_end = graph_capture_end;
    ops.graph_launch = graph_launch;
    ops.graph_release = graph_release;
    ops.op_may_fallback = acl_op_may_fallback;
    ops.stream_create = create_stream;
    ops.stream_destroy = destroy_stream;
    ops.stream_synchronize = synchronize_stream;
    ops.event_create = create_event;
    ops.event_destroy = destroy_event;
    ops.event_record = record_event;
    ops.event_query = query_event;
    ops.event_synchronize = synchronize_event;
    ops.event_elapsed = elapsed_event;
    ops.stream_wait_event = wait_event;
    ops.host_callback = host_callback;
    ops.register_operators = init_acl_ops;
    ops.execution.allocation_padding = 32;
    ops.execution.supports_parallel_compile = false;
    ops.execution.requires_pinned_host_storage = true;
    // Measured on a Qwen3 decode step: every inline flush (128/64/256 ops)
    // was slower than none, an extra batch costing the Python thread more
    // than the device time it hides.
    ops.execution.async_auto_flush_only = true;
    // AclCpuFallbackScope uses thread-local ExecutionBackendScope and
    // HostExecutionScope without mutating process-wide `use_cuda`, and
    // `may_run_async` rejects any plan with an op where `op_may_fallback`
    // is true, so native ACL plans safely run on the async worker under the
    // default `backend_fallback="warn"` policy too.
    ops.execution.async_requires_strict_fallback = false;
    // Measured: the worker is worth a third of a Qwen3 decode step and a
    // fifth of a ResNet50 batch-32 inference, and costs 2-5% on the steps
    // short enough that the caller waits right after handing over.
    ops.execution.async_handover_must_pay = true;
    // ACL fuses nothing (`supports_generated_device_kernels` is false), so a
    // flush in the middle of a training forward cuts no fusion the backward
    // was relying on: measured over the four training workloads, the peak
    // moved between -4.6% and +3.7% while the step got 8-18% faster.
    ops.execution.async_admits_grad = true;
    ops.execution.raw_free_is_synchronous = true;
    ops.execution.per_thread_compute_stream = false;
    ops.execution.preserve_reduction_dtype = true;
    ops.execution.native_low_precision_reduction = true;
    ops.execution.supports_generated_device_kernels = false;
    ops.execution.warp_shuffle_width = 0;
    ops.execution.ordered_float_atomics = false;
    ops.execution.prefer_compaction_kernel = false;
    return ops;
}

} // namespace jittor
