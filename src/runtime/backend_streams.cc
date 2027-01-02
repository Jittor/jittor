#if defined(IS_CUDA) && !defined(IS_COREX)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#endif
#endif
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "mem/allocator.h"
#include "mem/allocator/sfrl_allocator.h"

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
                PrimaryCtxCleanupScope ctx_scope(item->streams[kind].device.index);
                item->join_deferred[kind] = false;
                if (ctx_scope.active) {
                    ops.stream_synchronize(item->streams[kind]);
                    ops.stream_destroy(item->streams[kind]);
                    item->held[kind].clear();
                    ops.event_destroy(item->ready[kind]);
                    ops.event_destroy(item->done[kind]);
                } else {
                    item->held[kind].clear();
                }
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
static constexpr uint8 kHandoffAcquiredCap = 4;
static constexpr uint8 kHandoffUserCap = 4;

struct UserHandoffSlot {
    BackendEvent event{};
    bool created = false;
    bool recorded = false;
    uint64 owner_ptds = 0;
    uint64 stream_token = 0; // owned_stream_tag(gen) or kStreamMulti for external streams
    // Monotonic per-binding external stream generation (non-zero only for
    // `kStreamMulti` external streams) so repeated releases within one continuous
    // external-stream binding reuse the same slot without identifying lifetimes
    // by raw CUDA handle.
    uint64 ext_bind_gen = 0;
    // True when this slot was recorded on the thread's forced PTDS stream inside
    // `LegacyPerThreadStreamRelayScope` (e.g. graph replay while a user stream is
    // active). Kept distinct from non-forced user-stream slots while letting
    // repeated forced-PTDS releases on the same thread reuse one FIFO slot.
    bool forced_ptds = false;
    uint64 acquired_tokens[kHandoffAcquiredCap]{};
    uint8 acquired_n = 0;
};

struct ComputeHandoff {
    // Latest pure-PTDS handoff event on this device. Kept separate from
    // `user_slots` so an intervening user-stream release on another thread
    // never clobbers an unacquired worker PTDS event or forces same-thread
    // PTDS <-> user-stream serialization.
    BackendEvent ptds_event{};
    bool ptds_created = false;
    bool ptds_recorded = false;
    uint64 ptds_owner_tag = 0;
    uint64 ptds_release_epoch = 0;
    uint64 ptds_acquired_tokens[kHandoffAcquiredCap]{};
    uint8 ptds_acquired_n = 0;

    // Bounded per-stream handoff slots for independent user/external-stream
    // producers on this device (created lazily on user-stream release). Same-thread
    // releases on the same owned stream reuse their slot in-place; distinct
    // concurrent user streams keep independent events so a second stream never
    // overwrites an unresolved producer dependency. Overflow beyond
    // `kHandoffUserCap` fails closed into `handoff_recovery_devices`.
    UserHandoffSlot user_slots[kHandoffUserCap]{};
};
vector<ComputeHandoff> handoffs;
// Monotonic per-thread PTDS tag of the most recent releasing thread (never
// relies on reusable `std::thread::id` values).
uint64 handoff_owner_ptds = 0;
// Bitmask of devices released on pure PTDS by `handoff_owner_ptds` while
// `!handoff_multi_thread`.
uint64 handoff_owner_pure_ptds_mask = 0;
bool handoff_owner_known = false;
bool handoff_cleanup_registered = false;
// Every device any batch has run on, and whether a second thread has ever
// reached the executor. Until one has, there is nobody to hand off to and the
// recording side is skipped entirely -- a single-threaded process pays nothing
// at all for this, not even an event record per batch.
uint64 handoff_devices = 0;
// Devices whose release failed during event creation/recording and therefore
// require a verified device synchronization before any stream trusts the relay.
uint64 handoff_recovery_devices = 0;
bool handoff_multi_thread = false;
std::atomic<HandoffFaultHook> g_handoff_test_fault_hook{nullptr};

static constexpr int kMaxUserStreamDevices = 64;
struct ThreadUserStreams {
    uint64 handles[kMaxUserStreamDevices] = {};
    uint64 gens[kMaxUserStreamDevices] = {};
    uint64 ext_bind_gens[kMaxUserStreamDevices] = {};
    uint64 active_mask = 0;
    uint64 force_ptds_mask = 0;
    uint64 ptds_tag = 0;
};
thread_local ThreadUserStreams tl_user_streams;

static std::atomic<uint64> g_next_ptds_thread_id{1};
static std::atomic<uint64> g_next_ext_bind_gen{1};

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

inline uint64 current_compute_stream_token(int device, uint64 cur_ptds) noexcept {
    if (cuda_user_stream_get_current(device) == 0)
        return cur_ptds;
    // While inside `LegacyPerThreadStreamRelayScope`, compute work executes on
    // forced PTDS rather than directly on the logical user stream; fail closed
    // so acquire never caches the logical user stream as already ordered before
    // the outgoing PTDS -> user_stream fence succeeds.
    if (backend_compute_stream_ptds_forced(device))
        return SFRLAllocator::kStreamMulti;
    const uint64 gen = cuda_user_stream_get_current_gen(device);
    return gen ? SFRLAllocator::owned_stream_tag(gen) : SFRLAllocator::kStreamMulti;
}

inline bool handoff_token_acquired(
        const uint64* tokens, uint8 n, uint64 tok) noexcept {
    // Non-owning external streams (`kStreamMulti`) fail closed and never match
    // a cached acquisition token.
    if (tok == 0 || tok == SFRLAllocator::kStreamMulti) return false;
    for (uint8 i = 0; i < n; ++i) {
        if (tokens[i] == tok) return true;
    }
    return false;
}

inline void handoff_record_acquired(
        uint64* tokens, uint8& n, uint64 tok) noexcept {
    if (tok == 0 || tok == SFRLAllocator::kStreamMulti) return;
    for (uint8 i = 0; i < n; ++i) {
        if (tokens[i] == tok) return;
    }
    if (n < kHandoffAcquiredCap) {
        tokens[n++] = tok;
    }
}

void cleanup_handoffs() {
    const auto& ops = backend_ops(accelerator_backend_id());
    for (auto& item : handoffs) {
        if (item.ptds_created) {
            try {
                ops.event_destroy(item.ptds_event);
            } catch (const std::exception& error) {
                LOGe << "Compute handoff PTDS event cleanup failed:" << error.what();
            }
        }
        for (auto& slot : item.user_slots) {
            if (!slot.created) continue;
            try {
                ops.event_destroy(slot.event);
            } catch (const std::exception& error) {
                LOGe << "Compute handoff user event cleanup failed:" << error.what();
            }
        }
    }
    handoffs.clear();
    handoff_owner_ptds = 0;
    handoff_owner_pure_ptds_mask = 0;
    handoff_owner_known = false;
    handoff_devices = 0;
    handoff_recovery_devices = 0;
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

struct OwnedUserStreamEntry {
    int device = -1;
    uint64 gen = 0;
};
struct OwnedStreamByGen {
    int device = -1;
    uint64 handle = 0;
};

static std::mutex user_stream_destroy_cb_mutex;
static vector<CudaUserStreamDestroyCallback> user_stream_destroy_cbs;
static std::mutex owned_user_streams_mutex;
static std::unordered_map<uint64, OwnedUserStreamEntry> owned_user_streams;
static std::unordered_map<uint64, OwnedStreamByGen> owned_streams_by_gen;
static std::unordered_set<uint64> failed_destroy_stream_gens;
static std::atomic<bool> g_any_owned_stream_sync_failed{false};
static uint64 g_next_owned_stream_gen = 0;

static inline uint64 get_or_init_thread_ptds_tag() noexcept {
    uint64 tag = tl_user_streams.ptds_tag;
    if (PREDICT_BRANCH_NOT_TAKEN(tag == 0)) {
        tag = (g_next_ptds_thread_id.fetch_add(1, std::memory_order_relaxed) << 1) | 1ull;
        tl_user_streams.ptds_tag = tag;
    }
    return tag;
}

uint64 current_thread_ptds_tag() {
    return get_or_init_thread_ptds_tag();
}

uint64 cuda_sfrl_active_stream_tag(int device) noexcept {
    const uint64 ptds = get_or_init_thread_ptds_tag();
    if (!PREDICT_BRANCH_NOT_TAKEN(tl_user_streams.active_mask != 0)
            || device < 0 || device >= kMaxUserStreamDevices
            || graph_capture_active()) {
        return ptds;
    }
    const uint64 h = tl_user_streams.handles[device];
    if (h) {
        const uint64 gen = tl_user_streams.gens[device];
        return gen ? SFRLAllocator::owned_stream_tag(gen) : SFRLAllocator::kStreamMulti;
    }
    return ptds;
}

uint64 cuda_active_compute_stream_tag(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices
            || graph_capture_active()
            || backend_compute_stream_ptds_forced(device)) {
        return current_thread_ptds_tag();
    }
    const uint64 h = tl_user_streams.handles[device];
    if (!h) return current_thread_ptds_tag();
    const uint64 gen = tl_user_streams.gens[device];
    return gen ? SFRLAllocator::owned_stream_tag(gen) : SFRLAllocator::kStreamMulti;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {
static std::atomic<int> g_test_primary_ctx_fail_mode{0};
// Sticky per-thread failure code set if PrimaryCtxCleanupScope fails to restore
// the caller's context on exit; forces subsequent CUDA context validations on
// this thread to fail closed rather than executing under an unintended context.
static thread_local int tl_ctx_restore_failed_rc = 0;
static thread_local int tl_last_primary_dev = -1;
static thread_local int tl_verified_primary_dev = -2;
// Set only in the single surviving thread, before the child can start workers.
// Invalidate the inherited fast path here so verified scopes need no PID checks.
static bool cuda_bad_fork = false;

#ifndef _WIN32
void invalidate_cuda_after_fork() {
    tl_verified_primary_dev = -2;
    cuda_bad_fork = true;
}
#endif

struct CudaPrimaryCtxApi {
    static constexpr int kCudaSuccess = 0;
    static constexpr int kCudaErrorNotInitialized = 3;
    static constexpr int kCudaErrorDeinitialized = 4;
    static constexpr int kInjectedFailure = 999;

    static inline bool is_terminal_driver_state(int rc) noexcept {
        return rc == kCudaErrorNotInitialized || rc == kCudaErrorDeinitialized;
    }

    int (*ctx_get_current)(void**) = nullptr;
    int (*ctx_set_current)(void*) = nullptr;
    int (*ctx_get_device)(int*) = nullptr;
    int (*ctx_push_current)(void*) = nullptr;
    int (*ctx_pop_current)(void**) = nullptr;
    int (*primary_ctx_get_state)(int, unsigned int*, int*) = nullptr;
    int (*primary_ctx_retain)(void**, int) = nullptr;
    int (*primary_ctx_release)(int) = nullptr;
    int (*stream_get_ctx)(void*, void**) = nullptr;
    mutable std::atomic<void*> primary_ctxs[kMaxUserStreamDevices]{};

    CudaPrimaryCtxApi() {
#ifdef _WIN32
        HMODULE h = LoadLibraryA("nvcuda.dll");
        if (!h) return;
        auto load_sym = [&](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(h, name));
        };
#else
        // Arm the guard on the first CUDA context access, never on CPU import.
        USER_CHECK(pthread_atfork(nullptr, nullptr, invalidate_cuda_after_fork) == 0)
            << "Cannot register CUDA fork guard";
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        auto load_sym = [&](const char* name) -> void* {
            return dlsym(h, name);
        };
#endif
        ctx_get_current = reinterpret_cast<int(*)(void**)>(load_sym("cuCtxGetCurrent"));
        ctx_set_current = reinterpret_cast<int(*)(void*)>(load_sym("cuCtxSetCurrent"));
        ctx_get_device = reinterpret_cast<int(*)(int*)>(load_sym("cuCtxGetDevice"));
        ctx_push_current = reinterpret_cast<int(*)(void*)>(load_sym("cuCtxPushCurrent_v2"));
        if (!ctx_push_current)
            ctx_push_current = reinterpret_cast<int(*)(void*)>(load_sym("cuCtxPushCurrent"));
        ctx_pop_current = reinterpret_cast<int(*)(void**)>(load_sym("cuCtxPopCurrent_v2"));
        if (!ctx_pop_current)
            ctx_pop_current = reinterpret_cast<int(*)(void**)>(load_sym("cuCtxPopCurrent"));
        primary_ctx_get_state = reinterpret_cast<int(*)(int, unsigned int*, int*)>(
            load_sym("cuDevicePrimaryCtxGetState"));
        primary_ctx_retain = reinterpret_cast<int(*)(void**, int)>(
            load_sym("cuDevicePrimaryCtxRetain"));
        primary_ctx_release = reinterpret_cast<int(*)(int)>(
            load_sym("cuDevicePrimaryCtxRelease_v2"));
        if (!primary_ctx_release)
            primary_ctx_release = reinterpret_cast<int(*)(int)>(
                load_sym("cuDevicePrimaryCtxRelease"));
        stream_get_ctx = reinterpret_cast<int(*)(void*, void**)>(
            load_sym("cuStreamGetCtx"));
    }

    static const CudaPrimaryCtxApi& instance() {
        static const CudaPrimaryCtxApi api;
        return api;
    }

    bool is_exact_primary_ctx_for_device(int dev, void* ctx, int* out_err = nullptr) const {
        if (out_err) *out_err = 0;
        if (!ctx || dev < 0) {
            if (out_err) *out_err = -1;
            return false;
        }
        const int fail_mode = g_test_primary_ctx_fail_mode.load(std::memory_order_acquire);
        if (fail_mode != 2 && fail_mode != 4 && dev < kMaxUserStreamDevices) {
            void* cached = primary_ctxs[dev].load(std::memory_order_acquire);
            if (cached == ctx) return true;
            if (cached != nullptr) return false;
        }
        // Fail closed if required driver query symbols are missing.
        if (!primary_ctx_get_state || !primary_ctx_retain || !primary_ctx_release) {
            if (out_err) *out_err = -1;
            return false;
        }
        // If device `dev`'s primary context is inactive while `ctx` is a
        // non-null context on `dev`, `ctx` is guaranteed to be a secondary
        // context; reject without activating the primary context.
        unsigned int flags = 0;
        int prim_active = 0;
        const int st_rc = primary_ctx_get_state(dev, &flags, &prim_active);
        if (st_rc != kCudaSuccess) {
            if (out_err) *out_err = st_rc;
            return false;
        }
        if (prim_active == 0) {
            return false;
        }
        if (PREDICT_BRANCH_NOT_TAKEN(fail_mode == 2)) {
            if (out_err) *out_err = kInjectedFailure;
            return false;
        }
        void* primary = nullptr;
        const int ret_rc = primary_ctx_retain(&primary, dev);
        if (ret_rc != kCudaSuccess || !primary) {
            if (out_err) *out_err = ret_rc ? ret_rc : -1;
            return false;
        }
        const int real_rel_rc = primary_ctx_release(dev);
        const int rel_rc = PREDICT_BRANCH_NOT_TAKEN(fail_mode == 4)
            ? kInjectedFailure : real_rel_rc;
        if (rel_rc != kCudaSuccess) {
            if (out_err) *out_err = rel_rc;
            return false;
        }
        if (dev < kMaxUserStreamDevices) {
            primary_ctxs[dev].store(primary, std::memory_order_release);
        }
        return primary == ctx;
    }

    bool is_current_ctx_primary(int hint_device, int* out_err = nullptr) const {
        if (out_err) *out_err = 0;
        if (PREDICT_BRANCH_NOT_TAKEN(tl_ctx_restore_failed_rc != 0)) {
            if (out_err) *out_err = tl_ctx_restore_failed_rc;
            return false;
        }
        if (cuda_bad_fork || !ctx_get_current) {
            if (out_err) *out_err = -1;
            return false;
        }
        const int fail_mode = g_test_primary_ctx_fail_mode.load(std::memory_order_acquire);
        if (PREDICT_BRANCH_NOT_TAKEN(fail_mode == 1)) {
            if (out_err) *out_err = kInjectedFailure;
            return false;
        }
        void* cur = nullptr;
        const int cur_rc = ctx_get_current(&cur);
        // Only an uninitialized driver or zero current context is permitted
        // before controlled primary-context initialization.
        if (cur_rc == kCudaErrorNotInitialized || (cur_rc == kCudaSuccess && !cur))
            return true;
        if (cur_rc != kCudaSuccess) {
            if (out_err) *out_err = cur_rc;
            return false;
        }
        if (fail_mode != 2 && fail_mode != 4) {
            const int check_dev = (hint_device >= 0 && hint_device < kMaxUserStreamDevices)
                ? hint_device : tl_last_primary_dev;
            if (check_dev >= 0 && check_dev < kMaxUserStreamDevices) {
                void* cached = primary_ctxs[check_dev].load(std::memory_order_acquire);
                if (cached != nullptr && cached == cur)
                    return true;
            }
        }
        if (!ctx_get_device) {
            if (out_err) *out_err = -1;
            return false;
        }
        int cur_dev = -1;
        const int dev_rc = ctx_get_device(&cur_dev);
        if (dev_rc != kCudaSuccess || cur_dev < 0) {
            if (out_err) *out_err = dev_rc ? dev_rc : -1;
            return false;
        }
        const bool ok = is_exact_primary_ctx_for_device(cur_dev, cur, out_err);
        if (ok && cur_dev >= 0 && cur_dev < kMaxUserStreamDevices) {
            tl_last_primary_dev = cur_dev;
        }
        return ok;
    }
};
} // namespace

bool cuda_primary_ctx_cleanup_enter(
        int dev, void*& prev_ctx, bool& switched, bool& pushed, bool& retained) noexcept {
    prev_ctx = nullptr;
    switched = false;
    pushed = false;
    retained = false;
    if (dev < 0 || cuda_bad_fork) return false;
    const auto& api = CudaPrimaryCtxApi::instance();
    if (!api.ctx_get_current) {
        try {
            LOGw << "Primary CUDA context cleanup skipped on device " << dev
                 << ": cuCtxGetCurrent unavailable";
        } catch (...) {}
        return false;
    }
    void* cur = nullptr;
    const int cur_rc = api.ctx_get_current(&cur);
    if (cur_rc != CudaPrimaryCtxApi::kCudaSuccess) {
        // Expected terminal/uninitialized driver states silently skip cleanup;
        // unexpected operational query failures emit a diagnostic and return
        // immediately before any further driver queries or retains.
        if (!CudaPrimaryCtxApi::is_terminal_driver_state(cur_rc)) {
            try {
                LOGw << "Primary CUDA context cleanup skipped on device " << dev
                     << ": cuCtxGetCurrent failed with status=" << cur_rc;
            } catch (...) {}
        }
        return false;
    }
    if (cur != nullptr && dev < kMaxUserStreamDevices) {
        void* cached = api.primary_ctxs[dev].load(std::memory_order_acquire);
        if (cached != nullptr && cached == cur) {
            return true;
        }
    }
    if (!api.primary_ctx_get_state || !api.primary_ctx_retain
            || !api.primary_ctx_release) {
        try {
            LOGw << "Primary CUDA context cleanup skipped on device " << dev
                 << ": primary context driver symbols unavailable";
        } catch (...) {}
        return false;
    }
    unsigned int flags = 0;
    int prim_active = 0;
    const int state_rc = api.primary_ctx_get_state(dev, &flags, &prim_active);
    if (state_rc != CudaPrimaryCtxApi::kCudaSuccess) {
        if (!CudaPrimaryCtxApi::is_terminal_driver_state(state_rc)) {
            try {
                LOGw << "Primary CUDA context cleanup skipped on device " << dev
                     << ": cuDevicePrimaryCtxGetState failed with status=" << state_rc;
            } catch (...) {}
        }
        return false;
    }
    if (prim_active == 0) {
        // Inactive primary context (e.g. during process teardown): expected no-op.
        return false;
    }
    void* primary = nullptr;
    const int retain_rc = api.primary_ctx_retain(&primary, dev);
    if (retain_rc != CudaPrimaryCtxApi::kCudaSuccess || !primary) {
        if (!CudaPrimaryCtxApi::is_terminal_driver_state(retain_rc)) {
            try {
                LOGw << "Primary CUDA context cleanup skipped on device " << dev
                     << ": cuDevicePrimaryCtxRetain failed with status=" << retain_rc;
            } catch (...) {}
        }
        return false;
    }
    retained = true;
    if (dev < kMaxUserStreamDevices) {
        api.primary_ctxs[dev].store(primary, std::memory_order_release);
    }
    if (cur == primary) {
        return true;
    }
    if (cur != nullptr) {
        // Caller has an active non-primary (or other-device) context on top of
        // the stack: replace top-of-stack with `primary` and explicitly restore
        // `prev_ctx` via `cuCtxSetCurrent` on exit so internal cudart/cuBLAS
        // calls during teardown cannot disturb the caller's restored context.
        if (!api.ctx_set_current) {
            try {
                LOGw << "Primary CUDA context cleanup skipped on device " << dev
                     << ": cuCtxSetCurrent unavailable";
            } catch (...) {}
        } else {
            const int set_rc = api.ctx_set_current(primary);
            if (set_rc == CudaPrimaryCtxApi::kCudaSuccess) {
                prev_ctx = cur;
                switched = true;
                return true;
            }
            if (!CudaPrimaryCtxApi::is_terminal_driver_state(set_rc)) {
                try {
                    LOGw << "Primary CUDA context cleanup skipped on device " << dev
                         << ": cuCtxSetCurrent(primary) failed with status=" << set_rc;
                } catch (...) {}
            }
        }
    } else {
        // Calling thread has no current CUDA context: push primary and pop on exit.
        if (!api.ctx_push_current || !api.ctx_pop_current) {
            try {
                LOGw << "Primary CUDA context cleanup skipped on device " << dev
                     << ": cuCtxPushCurrent/cuCtxPopCurrent unavailable";
            } catch (...) {}
        } else {
            const int push_rc = api.ctx_push_current(primary);
            if (push_rc == CudaPrimaryCtxApi::kCudaSuccess) {
                pushed = true;
                return true;
            }
            if (!CudaPrimaryCtxApi::is_terminal_driver_state(push_rc)) {
                try {
                    LOGw << "Primary CUDA context cleanup skipped on device " << dev
                         << ": cuCtxPushCurrent(primary) failed with status=" << push_rc;
                } catch (...) {}
            }
        }
    }
    const int rel_rc = api.primary_ctx_release(dev);
    if (rel_rc != CudaPrimaryCtxApi::kCudaSuccess
            && !CudaPrimaryCtxApi::is_terminal_driver_state(rel_rc)) {
        try {
            LOGw << "Primary CUDA context release after failed cleanup switch on device "
                 << dev << " failed with status=" << rel_rc;
        } catch (...) {}
    }
    retained = false;
    return false;
}

void cuda_primary_ctx_cleanup_leave(
        int dev, void* prev_ctx, bool switched, bool pushed, bool retained) noexcept {
    const auto& api = CudaPrimaryCtxApi::instance();
    const int fail_mode = g_test_primary_ctx_fail_mode.load(std::memory_order_acquire);
    if (switched) {
        int set_rc = -1;
        if (api.ctx_set_current) {
            const int real_rc = api.ctx_set_current(prev_ctx);
            set_rc = PREDICT_BRANCH_NOT_TAKEN(fail_mode == 5)
                ? CudaPrimaryCtxApi::kInjectedFailure : real_rc;
        }
        if (set_rc != CudaPrimaryCtxApi::kCudaSuccess) {
            tl_ctx_restore_failed_rc = set_rc;
            if (!CudaPrimaryCtxApi::is_terminal_driver_state(set_rc)) {
                try {
                    LOGw << "Primary CUDA context cleanup failed to restore caller context on device "
                         << dev << " (cuCtxSetCurrent status=" << set_rc
                         << "); failing closed on subsequent CUDA operations on this thread";
                } catch (...) {}
            }
        }
    } else if (pushed) {
        int pop_rc = -1;
        if (api.ctx_pop_current) {
            void* popped = nullptr;
            const int real_rc = api.ctx_pop_current(&popped);
            pop_rc = PREDICT_BRANCH_NOT_TAKEN(fail_mode == 5)
                ? CudaPrimaryCtxApi::kInjectedFailure : real_rc;
        }
        if (pop_rc != CudaPrimaryCtxApi::kCudaSuccess) {
            tl_ctx_restore_failed_rc = pop_rc;
            if (!CudaPrimaryCtxApi::is_terminal_driver_state(pop_rc)) {
                try {
                    LOGw << "Primary CUDA context cleanup failed to pop temporary primary context on device "
                         << dev << " (cuCtxPopCurrent status=" << pop_rc
                         << "); failing closed on subsequent CUDA operations on this thread";
                } catch (...) {}
            }
        }
    }
    if (retained && dev >= 0) {
        int rel_rc = -1;
        if (api.primary_ctx_release) {
            rel_rc = api.primary_ctx_release(dev);
        }
        if (rel_rc != CudaPrimaryCtxApi::kCudaSuccess
                && !CudaPrimaryCtxApi::is_terminal_driver_state(rel_rc)) {
            try {
                LOGw << "Primary CUDA context cleanup failed to release primary context on device "
                     << dev << " (cuDevicePrimaryCtxRelease status=" << rel_rc << ")";
            } catch (...) {}
        }
    }
}

void cuda_test_set_primary_ctx_fail_mode(int mode) {
    g_test_primary_ctx_fail_mode.store(mode, std::memory_order_release);
    if (mode == 0) {
        tl_ctx_restore_failed_rc = 0;
        tl_last_primary_dev = -1;
        tl_verified_primary_dev = -2;
    } else if (mode == 4) {
        tl_last_primary_dev = -1;
        tl_verified_primary_dev = -2;
        const auto& api = CudaPrimaryCtxApi::instance();
        for (int d = 0; d < kMaxUserStreamDevices; ++d) {
            api.primary_ctxs[d].store(nullptr, std::memory_order_release);
        }
    }
}

bool cuda_test_primary_ctx_is_cached(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices) return false;
    return CudaPrimaryCtxApi::instance().primary_ctxs[device].load(std::memory_order_acquire) != nullptr;
}

bool cuda_is_in_bad_fork() { return cuda_bad_fork; }

bool cuda_is_primary_context(int device) {
    return CudaPrimaryCtxApi::instance().is_current_ctx_primary(device);
}

void cuda_assert_primary_context(int device) {
    if (tl_verified_primary_dev >= 0
            && (device < 0 || device == tl_verified_primary_dev)
            && !PREDICT_BRANCH_NOT_TAKEN(tl_ctx_restore_failed_rc != 0)
            && !PREDICT_BRANCH_NOT_TAKEN(g_test_primary_ctx_fail_mode.load(std::memory_order_relaxed) != 0)) {
        return;
    }
    int err = 0;
    const bool ok = CudaPrimaryCtxApi::instance().is_current_ctx_primary(device, &err);
    if (!ok && cuda_bad_fork)
        throw std::runtime_error(
            "Cannot re-initialize CUDA in forked subprocess. To use CUDA with "
            "multiprocessing, you must use the 'spawn' start method");
    USER_CHECK(ok)
        << "Jittor CUDA operations only support the device primary CUDA context; "
           "secondary CUcontext or failed CUDA driver context query (status="
        << err << ") is not supported";
}

int cuda_primary_ctx_verified_enter(int device) {
    const int prev = tl_verified_primary_dev;
    if (device < 0) return prev;
    cuda_assert_primary_context(device);
    if (!PREDICT_BRANCH_NOT_TAKEN(tl_ctx_restore_failed_rc != 0)
            && !PREDICT_BRANCH_NOT_TAKEN(g_test_primary_ctx_fail_mode.load(std::memory_order_acquire) != 0)) {
        tl_verified_primary_dev = device;
    }
    return prev;
}

void cuda_primary_ctx_verified_leave(int prev_dev) noexcept {
    tl_verified_primary_dev = prev_dev;
}

void cuda_assert_primary_stream(int device, uint64 stream_handle) {
    cuda_assert_primary_context(device);
    // Sentinels (0=default, 1=legacy, 2=PTDS) and Jittor-owned streams
    // (created exclusively in the primary context) need no cuStreamGetCtx query.
    if (stream_handle <= 2 || cuda_user_stream_is_owned(device, stream_handle))
        return;
    const auto& api = CudaPrimaryCtxApi::instance();
    USER_CHECK(api.stream_get_ctx != nullptr)
        << "Unable to verify CUDA ExternalStream primary CUDA context on device "
        << device << " (cuStreamGetCtx unavailable)";
    void* s_ctx = nullptr;
    const int fail_mode = g_test_primary_ctx_fail_mode.load(std::memory_order_acquire);
    const int rc = PREDICT_BRANCH_NOT_TAKEN(fail_mode == 3)
        ? CudaPrimaryCtxApi::kInjectedFailure
        : api.stream_get_ctx(reinterpret_cast<void*>(stream_handle), &s_ctx);
    USER_CHECK(rc == 0 && s_ctx != nullptr)
        << "Invalid external CUDA stream handle on device " << device
        << " (cuStreamGetCtx status=" << rc
        << "); only live streams in the device primary CUDA context are supported";
    int err = 0;
    USER_CHECK(api.is_exact_primary_ctx_for_device(device, s_ctx, &err))
        << "Jittor CUDA ExternalStream only supports streams belonging to the "
           "device primary CUDA context; secondary CUcontext or driver query failure (status="
        << err << ") is not supported";
}
#else
bool cuda_primary_ctx_cleanup_enter(
        int dev, void*& prev_ctx, bool& switched, bool& pushed, bool& retained) noexcept {
    (void)dev;
    prev_ctx = nullptr;
    switched = false;
    pushed = false;
    retained = false;
    return true;
}
void cuda_primary_ctx_cleanup_leave(
        int dev, void* prev_ctx, bool switched, bool pushed, bool retained) noexcept {
    (void)dev; (void)prev_ctx; (void)switched; (void)pushed; (void)retained;
}
void cuda_test_set_primary_ctx_fail_mode(int mode) { (void)mode; }
bool cuda_test_primary_ctx_is_cached(int device) { (void)device; return false; }
bool cuda_is_in_bad_fork() { return false; }
bool cuda_is_primary_context(int device) { (void)device; return true; }
void cuda_assert_primary_context(int device) { (void)device; }
void cuda_assert_primary_stream(int device, uint64 stream_handle) {
    (void)device; (void)stream_handle;
}
int cuda_primary_ctx_verified_enter(int device) { (void)device; return -2; }
void cuda_primary_ctx_verified_leave(int prev_dev) noexcept { (void)prev_dev; }
#endif

void register_cuda_user_stream_destroy_callback(CudaUserStreamDestroyCallback cb) {
    if (!cb) return;
    std::lock_guard<std::mutex> lock(user_stream_destroy_cb_mutex);
    for (auto existing : user_stream_destroy_cbs)
        if (existing == cb) return;
    user_stream_destroy_cbs.push_back(cb);
}

uint64 cuda_user_stream_owned_gen(int device, uint64 stream_handle) {
    if (!stream_handle) return 0;
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    auto it = owned_user_streams.find(stream_handle);
    if (it != owned_user_streams.end() && it->second.device == device)
        return it->second.gen;
    return 0;
}

bool cuda_user_stream_is_owned(int device, uint64 stream_handle) {
    return cuda_user_stream_owned_gen(device, stream_handle) != 0;
}

uint64 cuda_user_stream_owned_tag(int device, uint64 stream_handle) {
    const uint64 gen = cuda_user_stream_owned_gen(device, stream_handle);
    return gen ? SFRLAllocator::owned_stream_tag(gen) : 0;
}

uint64 cuda_user_stream_get_current_gen(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices) return 0;
    return tl_user_streams.gens[device];
}

OwnedStreamEventStatus cuda_owned_stream_record_event(
        int device, uint64 gen, void* event_handle) {
    if (!gen || !event_handle)
        return OwnedStreamEventStatus::Failed;
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    auto it = owned_streams_by_gen.find(gen);
    if (it != owned_streams_by_gen.end() && it->second.device == device
            && it->second.handle != 0) {
        const auto& ops = backend_ops(accelerator_backend_id());
        if (!ops.event_record) return OwnedStreamEventStatus::Failed;
        try {
            Device target{ops.id, device};
            ops.event_record(
                BackendEvent{target, event_handle},
                BackendStream{target, reinterpret_cast<void*>(it->second.handle)});
            return OwnedStreamEventStatus::Recorded;
        } catch (...) {
            return OwnedStreamEventStatus::Failed;
        }
    }
    if (gen > g_next_owned_stream_gen
            || failed_destroy_stream_gens.find(gen) != failed_destroy_stream_gens.end()) {
        return OwnedStreamEventStatus::Failed;
    }
    return OwnedStreamEventStatus::RetiredAlready;
}

OwnedStreamState cuda_owned_stream_status(uint64 gen) {
    if (!gen) return OwnedStreamState::FailedDestroy;
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    if (owned_streams_by_gen.find(gen) != owned_streams_by_gen.end())
        return OwnedStreamState::Live;
    if (gen > g_next_owned_stream_gen
            || failed_destroy_stream_gens.find(gen) != failed_destroy_stream_gens.end()) {
        return OwnedStreamState::FailedDestroy;
    }
    return OwnedStreamState::RetiredOk;
}

bool cuda_owned_stream_sync_failed(uint64 gen) {
    if (!gen || !g_any_owned_stream_sync_failed.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    return failed_destroy_stream_gens.find(gen) != failed_destroy_stream_gens.end();
}

uint64 cuda_test_register_owned_stream(int device, uint64 fake_handle) {
    if (!fake_handle) return 0;
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    const uint64 gen = ++g_next_owned_stream_gen;
    owned_user_streams[fake_handle] = OwnedUserStreamEntry{device, gen};
    owned_streams_by_gen[gen] = OwnedStreamByGen{device, fake_handle};
    return gen;
}

void cuda_test_unregister_owned_stream(
        int device, uint64 fake_handle, uint64 gen, bool sync_ok) {
    if (!gen) return;
    if (device >= 0 && device < kMaxUserStreamDevices
            && tl_user_streams.handles[device] == fake_handle
            && tl_user_streams.gens[device] == gen) {
        tl_user_streams.handles[device] = 0;
        tl_user_streams.gens[device] = 0;
        tl_user_streams.active_mask &= ~(1ull << device);
    }
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    auto it = owned_user_streams.find(fake_handle);
    if (it != owned_user_streams.end() && it->second.gen == gen) {
        owned_user_streams.erase(it);
    }
    owned_streams_by_gen.erase(gen);
    if (!sync_ok) {
        failed_destroy_stream_gens.insert(gen);
        g_any_owned_stream_sync_failed.store(true, std::memory_order_release);
    }
}

void cuda_test_set_external_stream(int device, uint64 fake_handle) {
    if (device < 0 || device >= kMaxUserStreamDevices) return;
    tl_user_streams.handles[device] = fake_handle;
    tl_user_streams.gens[device] = 0;
    tl_user_streams.ext_bind_gens[device] = fake_handle
        ? g_next_ext_bind_gen.fetch_add(1, std::memory_order_relaxed) : 0;
    if (fake_handle)
        tl_user_streams.active_mask |= (1ull << device);
    else
        tl_user_streams.active_mask &= ~(1ull << device);
}

uint64 cuda_user_stream_create(int device) {
    cuda_assert_primary_context(device);
    const auto& ops = backend_ops(accelerator_backend_id());
    uint64 handle = reinterpret_cast<uint64>(ops.stream_create(device, true));
    if (handle) {
        std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
        const uint64 gen = ++g_next_owned_stream_gen;
        owned_user_streams[handle] = OwnedUserStreamEntry{device, gen};
        owned_streams_by_gen[gen] = OwnedStreamByGen{device, handle};
    }
    return handle;
}
void cuda_user_stream_destroy(int device, uint64 handle) {
    if (!handle) return;
    const uint64 gen = cuda_user_stream_owned_gen(device, handle);
    if (device >= 0 && device < kMaxUserStreamDevices
            && tl_user_streams.handles[device] == handle) {
        tl_user_streams.handles[device] = 0;
        tl_user_streams.gens[device] = 0;
        tl_user_streams.active_mask &= ~(1ull << device);
    }
    const auto& ops = backend_ops(accelerator_backend_id());
    BackendStream user_s{{ops.id, device}, reinterpret_cast<void*>(handle)};
    // Ensure primary-context synchronization, callback teardown (cuBLAS handles),
    // and stream destruction execute in `device`'s primary context even if a
    // secondary CUcontext is currently bound on this thread, restoring the
    // caller's context on exit.
    PrimaryCtxCleanupScope ctx_scope(device);
    uint64 sync_epoch = sfrl_advance_stream_epoch();
    bool sync_ok = false;
    if (ctx_scope.active) {
        if (ops.stream_synchronize) {
            try {
                ops.stream_synchronize(user_s);
                sync_ok = true;
            } catch (const std::exception& error) {
                LOGw << "User stream sync before destroy failed:" << error.what();
            }
        } else {
            sync_ok = true;
        }
    }
    if (sync_ok && gen != 0) {
        sfrl_release_stream_blocks(device, SFRLAllocator::owned_stream_tag(gen), sync_epoch);
    }
    vector<CudaUserStreamDestroyCallback> cbs;
    {
        std::lock_guard<std::mutex> lock(user_stream_destroy_cb_mutex);
        cbs = user_stream_destroy_cbs;
    }
    for (auto cb : cbs) {
        try {
            cb(device, handle);
        } catch (const std::exception& error) {
            LOGw << "User stream destroy callback failed:" << error.what();
        }
    }
    // Hold `owned_user_streams_mutex` across erasing the live entry and
    // calling `ops.stream_destroy` so no concurrent `cuda_owned_stream_record_event`
    // can race with `cudaStreamDestroy` on `handle`.
    std::lock_guard<std::mutex> lock(owned_user_streams_mutex);
    auto it = owned_user_streams.find(handle);
    uint64 erase_gen = gen;
    if (it != owned_user_streams.end()) {
        if (erase_gen == 0) erase_gen = it->second.gen;
        if (it->second.gen == erase_gen) {
            owned_user_streams.erase(it);
        }
    }
    if (erase_gen != 0) {
        owned_streams_by_gen.erase(erase_gen);
        if (!sync_ok) {
            failed_destroy_stream_gens.insert(erase_gen);
            g_any_owned_stream_sync_failed.store(true, std::memory_order_release);
        }
    }
    if (ctx_scope.active) {
        ops.stream_destroy(user_s);
    }
}
void cuda_user_stream_set_current(int device, uint64 handle) {
    if (device < 0 || device >= kMaxUserStreamDevices) return;
    const uint64 owned_gen = handle ? cuda_user_stream_owned_gen(device, handle) : 0;
    if (handle) {
        if (owned_gen != 0)
            cuda_assert_primary_context(device);
        else
            cuda_assert_primary_stream(device, handle);
    }
    tl_user_streams.handles[device] = handle;
    tl_user_streams.gens[device] = owned_gen;
    tl_user_streams.ext_bind_gens[device] = (handle && owned_gen == 0)
        ? g_next_ext_bind_gen.fetch_add(1, std::memory_order_relaxed) : 0;
    if (handle)
        tl_user_streams.active_mask |= (1ull << device);
    else
        tl_user_streams.active_mask &= ~(1ull << device);
}
uint64 cuda_user_stream_get_current(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices) return 0;
    return tl_user_streams.handles[device];
}
bool backend_compute_stream_ptds_forced(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices) return false;
    return (tl_user_streams.force_ptds_mask & (1ull << device)) != 0;
}
BackendStream resolve_user_or_default_stream(const BackendOps& ops, int device, uint64 handle) {
    if (handle) {
        return BackendStream{{ops.id, device}, reinterpret_cast<void*>(handle)};
    }
    void* raw = (ops.id == BackendId::Acl && ops.compute_stream)
        ? ops.compute_stream(device)
        : nullptr;
    return BackendStream{{ops.id, device}, raw};
}

bool backend_legacy_ptds_enter(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices || graph_capture_active())
        return false;
    const uint64 bit = 1ull << device;
    if (tl_user_streams.force_ptds_mask & bit) return false;
    const uint64 handle = tl_user_streams.handles[device];
    if (!handle) return false;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_record || !ops.stream_wait_event) return false;
    {
        std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
        auto& relay = ensure_user_stream_relay(ops, device);
        BackendStream user_s = resolve_user_or_default_stream(ops, device, handle);
        BackendStream ptds_s = resolve_user_or_default_stream(ops, device, 0);
        if (user_s.handle != ptds_s.handle) {
            ops.event_record(relay.in_event, user_s);
            ops.stream_wait_event(ptds_s, relay.in_event);
        }
    }
    tl_user_streams.force_ptds_mask |= bit;
    return true;
}
void backend_legacy_ptds_leave(int device) {
    if (device < 0 || device >= kMaxUserStreamDevices) return;
    const uint64 bit = 1ull << device;
    if (!(tl_user_streams.force_ptds_mask & bit)) return;
    tl_user_streams.force_ptds_mask &= ~bit;
    if (graph_capture_active()) return;
    const uint64 handle = tl_user_streams.handles[device];
    if (!handle) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_record || !ops.stream_wait_event) return;
    std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
    auto& relay = ensure_user_stream_relay(ops, device);
    BackendStream user_s = resolve_user_or_default_stream(ops, device, handle);
    BackendStream ptds_s = resolve_user_or_default_stream(ops, device, 0);
    if (user_s.handle != ptds_s.handle) {
        auto hook = g_handoff_test_fault_hook.load(std::memory_order_acquire);
        try {
            if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                hook(HandoffFaultPoint::LegacyRelayLeaveRecord, device, bit);
            }
            ops.event_record(relay.out_event, ptds_s);
            if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                hook(HandoffFaultPoint::LegacyRelayLeaveWait, device, bit);
            }
            ops.stream_wait_event(user_s, relay.out_event);
        } catch (...) {
            // Outgoing PTDS -> user_stream fence failed: mark `device` for
            // verified device-sync recovery so no subsequent caller trusts
            // an incomplete relay transition.
            handoff_recovery_devices |= bit;
            throw;
        }
    }
}
void cuda_compute_stream_wait_user_stream(int device, uint64 handle) {
    if (!handle || device < 0 || device >= kMaxUserStreamDevices) return;
    if (graph_capture_active()) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_record || !ops.stream_wait_event) return;
    std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
    auto& relay = ensure_user_stream_relay(ops, device);
    BackendStream user_s = resolve_user_or_default_stream(ops, device, handle);
    // Order PTDS / backend default compute stream (handle 0) after `handle`,
    // and if a different user stream is currently active on this thread,
    // order it after `handle` as well.
    BackendStream ptds_s = resolve_user_or_default_stream(ops, device, 0);
    ops.event_record(relay.in_event, user_s);
    if (ptds_s.handle != user_s.handle) {
        ops.stream_wait_event(ptds_s, relay.in_event);
    }
    uint64 cur_handle = tl_user_streams.handles[device];
    if (cur_handle && cur_handle != handle) {
        BackendStream cur_s = resolve_user_or_default_stream(ops, device, cur_handle);
        if (cur_s.handle != user_s.handle) {
            ops.stream_wait_event(cur_s, relay.in_event);
        }
    }
}
void cuda_user_stream_synchronize(int device, uint64 handle) {
    cuda_assert_primary_stream(device, handle);
    const auto& ops = backend_ops(accelerator_backend_id());
    const uint64 owned_gen = handle ? cuda_user_stream_owned_gen(device, handle) : 0;
    uint64 sync_epoch = sfrl_advance_stream_epoch();
    ops.stream_synchronize(resolve_user_or_default_stream(ops, device, handle));
    // For handle == 0 (PTDS), retire ONLY the calling host thread's PTDS tag
    // so synchronizing thread B's PTDS never retires blocks still live on thread A's PTDS.
    // For an owned user stream, retire by its globally unique monotonic generation token.
    // For non-owning external streams (owned_gen == 0), allocations are quarantined under
    // `kStreamMulti` and retire on verified device-wide sync (never matched by raw pointer).
    if (!handle) {
        sfrl_release_stream_blocks(device, current_thread_ptds_tag(), sync_epoch);
    } else if (owned_gen != 0) {
        sfrl_release_stream_blocks(device, SFRLAllocator::owned_stream_tag(owned_gen), sync_epoch);
    }
}
bool cuda_user_stream_query(int device, uint64 handle) {
    cuda_assert_primary_stream(device, handle);
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.stream_query) return true;
    return ops.stream_query(resolve_user_or_default_stream(ops, device, handle));
}
void cuda_user_stream_wait_event(int stream_device, uint64 stream_handle, int event_device, uint64 event_handle) {
    if (!event_handle) return;
    cuda_assert_primary_stream(stream_device, stream_handle);
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.stream_wait_event(
        resolve_user_or_default_stream(ops, stream_device, stream_handle),
        BackendEvent{{ops.id, event_device}, reinterpret_cast<void*>(event_handle)});
}
bool cuda_user_stream_wait_stream(int dst_device, uint64 dst_handle, int src_device, uint64 src_handle) {
    if (dst_device < 0 || dst_device >= kMaxUserStreamDevices
            || src_device < 0 || src_device >= kMaxUserStreamDevices)
        return false;
    cuda_assert_primary_stream(dst_device, dst_handle);
    cuda_assert_primary_stream(src_device, src_handle);
    if (dst_device == src_device && dst_handle == src_handle)
        return true;
    if (graph_capture_active())
        return false;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_record || !ops.stream_wait_event)
        return false;
    std::lock_guard<std::mutex> lock(user_stream_relay_mutex);
    auto& relay = ensure_user_stream_relay(ops, src_device);
    BackendStream src_s = resolve_user_or_default_stream(ops, src_device, src_handle);
    BackendStream dst_s = resolve_user_or_default_stream(ops, dst_device, dst_handle);
    if (dst_device == src_device && src_s.handle == dst_s.handle)
        return true;
    ops.event_record(relay.in_event, src_s);
    ops.stream_wait_event(dst_s, relay.in_event);
    return true;
}
uint64 cuda_user_event_create(int device, bool enable_timing) {
    cuda_assert_primary_context(device);
    const auto& ops = backend_ops(accelerator_backend_id());
    return reinterpret_cast<uint64>(ops.event_create(device, enable_timing));
}
void cuda_user_event_destroy(int device, uint64 handle) {
    if (!handle) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.event_destroy(BackendEvent{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
void cuda_user_event_record(int event_device, uint64 event_handle, int stream_device, uint64 stream_handle) {
    cuda_assert_primary_stream(stream_device, stream_handle);
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.event_record(
        BackendEvent{{ops.id, event_device}, reinterpret_cast<void*>(event_handle)},
        resolve_user_or_default_stream(ops, stream_device, stream_handle));
}
void cuda_user_event_synchronize(int device, uint64 handle) {
    if (!handle) return;
    cuda_assert_primary_context(device);
    const auto& ops = backend_ops(accelerator_backend_id());
    ops.event_synchronize(BackendEvent{{ops.id, device}, reinterpret_cast<void*>(handle)});
}
bool cuda_user_event_query(int device, uint64 handle) {
    if (!handle) return true;
    cuda_assert_primary_context(device);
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
// When no user stream is active, the compute stream is the backend's
// *per-thread* default stream (`cudaStreamPerThread`; see `compute_stream` in
// the CUDA driver), so every thread that issues work gets a different one.
// When a non-default `torch.cuda.Stream` is active on this thread, stream-aware
// ops execute directly on that user stream while legacy kernels and CUDA graph
// replay transactions run inside an event-fenced PTDS relay
// (`LegacyPerThreadStreamRelayScope`), and `SFRLAllocator` isolates cross-stream
// memory reuse via per-stream ownership tags and `record_stream` completion
// events. Across threads, the graph, Vars, and buffers remain process-global,
// so two threads taking turns in the executor still need an explicit stream
// handoff to keep the second thread's kernels ordered after the first's.
//
// Measured on the H3 video VAE: a graph built on one Python thread and
// executed on another decoded to values around 4e7 where the answer ranges
// over +-6, every frame of every run, and `CUDA_LAUNCH_BLOCKING=1` alone
// restored it. A graph short enough never to cross `auto_flush_ops` is clean,
// because then the building thread issues nothing and the executing thread's
// stream holds the whole graph -- which is why this hid behind "big model
// only" for so long.
//
// The entry lock already serialises the executor, so ordering cross-thread
// handoffs uses per-device event relays indexed by monotonic thread PTDS tags
// (`current_thread_ptds_tag()`, never reusable `std::thread::id`):
// - Single-threaded processes (`!handoff_multi_thread`) pay only a single
//   monotonic tag check and zero event records; the first cross-thread transition
//   performs one device synchronization to enter multi-thread relay mode.
// - In multi-thread mode, each device maintains one pure-PTDS event slot and up
//   to `kHandoffUserCap` (4) independent user/external-stream slots so an
//   intervening user-stream submission neither clobbers an unacquired worker
//   PTDS event nor overwrites another independent user stream's event, while
//   preserving same-thread user-stream concurrency.
// - Each event caches up to `kHandoffAcquiredCap` (4) destination stream tokens
//   that have already waited on it; non-owning external streams (`kStreamMulti`)
//   and cache overflows (>4 distinct readers) fail closed and re-wait.
// - Event create/record failures or >4 concurrent live user-stream producers on
//   a device mark that device in `handoff_recovery_devices`, failing closed to a
//   verified `ops.synchronize(rec_devs)` on the next acquire (which clears all
//   stale slots on those devices and preserves recovery bits if sync throws).
void backend_compute_stream_acquire() {
    // The recording already joined the last executing stream before capture.
    // Waiting on an outside event here would make it part of the recording.
    if (graph_capture_active()) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.execution.per_thread_compute_stream) return;
    const uint64 dst_ptds = current_thread_ptds_tag();

    // First resolve any devices whose previous release failed during event
    // creation/recording. Preserve `handoff_recovery_devices` if synchronize
    // itself throws so subsequent callers keep failing closed until sync succeeds.
    if (PREDICT_BRANCH_NOT_TAKEN(handoff_recovery_devices != 0)) {
        const uint64 rec_devs = handoff_recovery_devices;
        const uint64 sync_epoch = sfrl_advance_stream_epoch();
        auto hook = g_handoff_test_fault_hook.load(std::memory_order_acquire);
        if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
            hook(HandoffFaultPoint::RecoverySync, -1, rec_devs);
        }
        ops.synchronize(rec_devs);
        handoff_recovery_devices &= ~rec_devs;
        for (int device = 0; device < 64; ++device) {
            if (!(rec_devs & (1ull << device))) continue;
            sfrl_release_stream_blocks(device, SFRLAllocator::kStreamAny, sync_epoch);
            uint64 prev_ptds = handoff_owner_ptds;
            if (device < (int)handoffs.size()) {
                auto& item = handoffs[device];
                if (item.ptds_owner_tag != 0) prev_ptds = item.ptds_owner_tag;
                item.ptds_recorded = false;
                item.ptds_acquired_n = 0;
                for (auto& slot : item.user_slots) {
                    slot.recorded = false;
                    slot.ext_bind_gen = 0;
                    slot.forced_ptds = false;
                    slot.acquired_n = 0;
                }
            }
            if (prev_ptds != 0 && prev_ptds != dst_ptds
                    && cuda_user_stream_get_current(device) == 0) {
                sfrl_handoff_ptds_stream_blocks(device, prev_ptds, dst_ptds, sync_epoch);
            }
        }
    }

    if (!handoff_multi_thread) {
        if (handoff_owner_known && handoff_owner_ptds != dst_ptds) {
            // The first time a second thread reaches the executor. Nothing was
            // recorded for it to wait on, because until this moment there was
            // nobody to record for, so this one handoff is paid with a device
            // wait -- once per process, and never again.
            const uint64 sync_epoch = sfrl_advance_stream_epoch();
            ops.synchronize(handoff_devices);
            handoff_multi_thread = true;
            for (int device = 0; device < 64; ++device) {
                if (!(handoff_devices & (1ull << device))) continue;
                sfrl_release_stream_blocks(device, SFRLAllocator::kStreamAny, sync_epoch);
                if (handoff_owner_ptds != 0 && handoff_owner_ptds != dst_ptds
                        && (handoff_owner_pure_ptds_mask & (1ull << device))
                        && cuda_user_stream_get_current(device) == 0) {
                    sfrl_handoff_ptds_stream_blocks(device, handoff_owner_ptds, dst_ptds, sync_epoch);
                }
            }
        }
        return;
    }

    auto hook = g_handoff_test_fault_hook.load(std::memory_order_acquire);
    for (int device = 0; device < (int)handoffs.size(); ++device) {
        auto& item = handoffs[device];
        bool any_user_recorded = false;
        for (const auto& slot : item.user_slots) {
            if (slot.recorded) { any_user_recorded = true; break; }
        }
        if (!item.ptds_recorded && !any_user_recorded) continue;
        const uint64 user_h = cuda_user_stream_get_current(device);
        const uint64 cur_tok = current_compute_stream_token(device, dst_ptds);

        if (item.ptds_recorded && item.ptds_owner_tag != dst_ptds
                && !handoff_token_acquired(item.ptds_acquired_tokens, item.ptds_acquired_n, cur_tok)) {
            if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                hook(HandoffFaultPoint::StreamWaitEvent, device, 1ull << device);
            }
            ops.stream_wait_event(backend_stream({ops.id, device}, BackendStreamKind::Compute),
                                  item.ptds_event);
            handoff_record_acquired(item.ptds_acquired_tokens, item.ptds_acquired_n, cur_tok);
            // When both sides operate on pure PTDS (no active user/external
            // stream on `device`), `stream_wait_event` establishes strict GPU
            // ordering `item.ptds_owner_tag(<= ptds_release_epoch) -> dst_ptds`.
            // Transfer sole-PTDS free blocks so serialized executor threads
            // share one pool instead of duplicating segments across threads.
            if (user_h == 0 && item.ptds_owner_tag != 0) {
                sfrl_handoff_ptds_stream_blocks(device, item.ptds_owner_tag, dst_ptds,
                                                item.ptds_release_epoch);
            }
        }

        if (any_user_recorded) {
            for (auto& slot : item.user_slots) {
                if (!slot.recorded || slot.owner_ptds == dst_ptds) continue;
                if (handoff_token_acquired(slot.acquired_tokens, slot.acquired_n, cur_tok)) continue;
                if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                    hook(HandoffFaultPoint::StreamWaitEvent, device, 1ull << device);
                }
                ops.stream_wait_event(backend_stream({ops.id, device}, BackendStreamKind::Compute),
                                      slot.event);
                handoff_record_acquired(slot.acquired_tokens, slot.acquired_n, cur_tok);
            }
        }
    }
}

bool backend_compute_stream_owned_here() {
    if (!backend_ops(accelerator_backend_id()).execution.per_thread_compute_stream)
        return true;
    if (PREDICT_BRANCH_NOT_TAKEN(handoff_recovery_devices != 0))
        return false;
    if (!handoff_owner_known)
        return true;
    const uint64 cur_ptds = current_thread_ptds_tag();
    if (!handoff_multi_thread) {
        return handoff_owner_ptds == cur_ptds;
    }
    for (int device = 0; device < (int)handoffs.size(); ++device) {
        const auto& item = handoffs[device];
        bool any_user_recorded = false;
        for (const auto& slot : item.user_slots) {
            if (slot.recorded) { any_user_recorded = true; break; }
        }
        if (!item.ptds_recorded && !any_user_recorded) continue;
        const uint64 cur_tok = current_compute_stream_token(device, cur_ptds);
        if (item.ptds_recorded && item.ptds_owner_tag != cur_ptds
                && !handoff_token_acquired(item.ptds_acquired_tokens, item.ptds_acquired_n, cur_tok)) {
            return false;
        }
        if (any_user_recorded) {
            for (const auto& slot : item.user_slots) {
                if (!slot.recorded || slot.owner_ptds == cur_ptds) continue;
                if (!handoff_token_acquired(slot.acquired_tokens, slot.acquired_n, cur_tok)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool backend_compute_stream_fast_owned_here(int device) {
    if (device < 0 || device >= 64) return false;
    if (!backend_ops(accelerator_backend_id()).execution.per_thread_compute_stream)
        return true;
    if (PREDICT_BRANCH_NOT_TAKEN(handoff_multi_thread || handoff_recovery_devices != 0
            || !handoff_owner_known))
        return false;
    if (handoff_owner_ptds != current_thread_ptds_tag()) return false;
    const uint64 bit = 1ull << device;
    if ((handoff_devices & bit) == 0 || (handoff_owner_pure_ptds_mask & bit) == 0)
        return false;
    return cuda_user_stream_get_current(device) == 0;
}

bool backend_compute_stream_needs_recovery() {
    return handoff_recovery_devices != 0;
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
    if (!ops.execution.per_thread_compute_stream) return;

    const uint64 cur_ptds = current_thread_ptds_tag();
    if (!handoff_owner_known || handoff_owner_ptds != cur_ptds) {
        handoff_owner_pure_ptds_mask = 0;
    }
    handoff_devices |= devices;
    handoff_owner_ptds = cur_ptds;
    handoff_owner_known = true;
    if (!handoff_multi_thread) {
        uint64 mask = devices;
        while (mask) {
#if defined(__GNUC__) || defined(__clang__)
            const int device = __builtin_ctzll(mask);
#else
            int device = 0;
            while (((mask >> device) & 1ull) == 0) ++device;
#endif
            mask &= (mask - 1);
            if (cuda_user_stream_get_current(device) == 0)
                handoff_owner_pure_ptds_mask |= (1ull << device);
            else
                handoff_owner_pure_ptds_mask &= ~(1ull << device);
        }
        return;
    }

    // Mark every released device as needing verified device-sync recovery up
    // front and clear each bit only after its event is recorded. Any exception
    // in event creation or recording therefore fails closed instead of leaving
    // stale events or skipped devices usable.
    const uint64 prior_recovery = handoff_recovery_devices;
    handoff_recovery_devices |= devices;
    // Snapshot the SFRL stream epoch BEFORE recording handoff events so only
    // blocks freed before `event_record` can transfer on acquire.
    const uint64 rel_epoch = sfrl_advance_stream_epoch();
    auto hook = g_handoff_test_fault_hook.load(std::memory_order_acquire);
    for (int device = 0; device < 64; ++device) {
        if (!(devices & (1ull << device))) continue;
        if ((int)handoffs.size() <= device) handoffs.resize(device + 1);
        auto& item = handoffs[device];
        const bool pure_ptds = (cuda_user_stream_get_current(device) == 0);
        if (pure_ptds) {
            item.ptds_recorded = false;
            item.ptds_acquired_n = 0;
            if (!item.ptds_created) {
                if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                    hook(HandoffFaultPoint::EventCreate, device, 1ull << device);
                }
                item.ptds_event = backend_event({ops.id, device});
                item.ptds_created = true;
                if (!handoff_cleanup_registered) {
                    register_cleanup_callback(&cleanup_handoffs);
                    handoff_cleanup_registered = true;
                }
            }
            if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                hook(HandoffFaultPoint::EventRecord, device, 1ull << device);
            }
            ops.event_record(item.ptds_event,
                             backend_stream({ops.id, device}, BackendStreamKind::Compute));
            item.ptds_owner_tag = cur_ptds;
            item.ptds_release_epoch = rel_epoch;
            item.ptds_recorded = true;
        } else {
            // Separate producer slot identity from consumer acquisition caching:
            // inside `LegacyPerThreadStreamRelayScope`, `event_record` targets
            // this thread's physical PTDS (`cudaStreamPerThread`), so repeated
            // forced-PTDS releases on the same thread are strictly FIFO and reuse
            // one dedicated `(cur_ptds, forced_ptds=true)` slot without either
            // clobbering non-forced user-stream slots or exhausting `user_slots`.
            // Recording `stream_token = cur_ptds` also prevents `RetiredOk`
            // owned-stream reclamation from prematurely dropping a forced-PTDS event.
            const bool forced_ptds = backend_compute_stream_ptds_forced(device);
            const uint64 stream_tok = forced_ptds
                ? cur_ptds
                : current_compute_stream_token(device, cur_ptds);
            const uint64 cur_ext_gen = (!forced_ptds
                    && device >= 0 && device < kMaxUserStreamDevices
                    && stream_tok == SFRLAllocator::kStreamMulti)
                ? tl_user_streams.ext_bind_gens[device] : 0;
            UserHandoffSlot* target_slot = nullptr;
            // 1. Same-thread release on the same physical producer stream
            //    (forced PTDS, same owned user stream, or same continuous
            //    external-stream binding generation) supersedes its own slot
            //    in-place without identifying external lifetimes by raw handle.
            if (forced_ptds) {
                for (auto& slot : item.user_slots) {
                    if (slot.recorded && slot.owner_ptds == cur_ptds && slot.forced_ptds) {
                        target_slot = &slot;
                        break;
                    }
                }
            } else if (stream_tok != SFRLAllocator::kStreamMulti) {
                for (auto& slot : item.user_slots) {
                    if (slot.recorded && !slot.forced_ptds && slot.owner_ptds == cur_ptds
                            && slot.stream_token == stream_tok) {
                        target_slot = &slot;
                        break;
                    }
                }
            } else if (cur_ext_gen != 0) {
                for (auto& slot : item.user_slots) {
                    if (slot.recorded && !slot.forced_ptds && slot.owner_ptds == cur_ptds
                            && slot.stream_token == SFRLAllocator::kStreamMulti
                            && slot.ext_bind_gen == cur_ext_gen) {
                        target_slot = &slot;
                        break;
                    }
                }
            }
            // 2. Otherwise reclaim any cleanly-retired owned-stream slot or
            //    demonstrably completed producer event (`ops.event_query`)
            //    before falling back to fail-closed recovery on true overflow.
            if (!target_slot) {
                UserHandoffSlot* empty_created = nullptr;
                UserHandoffSlot* empty_any = nullptr;
                for (auto& slot : item.user_slots) {
                    if (slot.recorded) {
                        bool reclaim = false;
                        if (!slot.forced_ptds
                                && slot.stream_token != SFRLAllocator::kStreamMulti
                                && !SFRLAllocator::is_ptds_tag(slot.stream_token)
                                && slot.stream_token != SFRLAllocator::kStreamAny) {
                            const uint64 gen = SFRLAllocator::owned_stream_gen_from_tag(slot.stream_token);
                            if (cuda_owned_stream_status(gen) == OwnedStreamState::RetiredOk) {
                                reclaim = true;
                            }
                        }
                        if (!reclaim && slot.created && ops.event_query) {
                            try {
                                if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                                    hook(HandoffFaultPoint::EventQuery, device, 1ull << device);
                                }
                                if (ops.event_query(slot.event)) {
                                    reclaim = true;
                                }
                            } catch (...) {
                                // Fail closed: treat query errors as still in flight.
                            }
                        }
                        if (reclaim) {
                            slot.recorded = false;
                            slot.ext_bind_gen = 0;
                            slot.forced_ptds = false;
                            slot.acquired_n = 0;
                        }
                    }
                    if (!slot.recorded) {
                        if (slot.created && !empty_created) empty_created = &slot;
                        if (!empty_any) empty_any = &slot;
                    }
                }
                target_slot = empty_created ? empty_created : empty_any;
            }
            if (!target_slot) {
                // Overflow (> kHandoffUserCap independent in-flight user/external
                // stream producers on this device): fail closed by leaving `device`
                // in `handoff_recovery_devices` so the next acquire runs a verified
                // device sync instead of overwriting an unresolved producer event.
                continue;
            }
            target_slot->recorded = false;
            target_slot->ext_bind_gen = 0;
            target_slot->forced_ptds = false;
            target_slot->acquired_n = 0;
            if (!target_slot->created) {
                if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                    hook(HandoffFaultPoint::EventCreate, device, 1ull << device);
                }
                target_slot->event = backend_event({ops.id, device});
                target_slot->created = true;
                if (!handoff_cleanup_registered) {
                    register_cleanup_callback(&cleanup_handoffs);
                    handoff_cleanup_registered = true;
                }
            }
            if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) {
                hook(HandoffFaultPoint::EventRecord, device, 1ull << device);
            }
            ops.event_record(target_slot->event,
                             backend_stream({ops.id, device}, BackendStreamKind::Compute));
            target_slot->owner_ptds = cur_ptds;
            target_slot->stream_token = stream_tok;
            target_slot->ext_bind_gen = cur_ext_gen;
            target_slot->forced_ptds = forced_ptds;
            target_slot->recorded = true;
        }
        if (!(prior_recovery & (1ull << device))) {
            handoff_recovery_devices &= ~(1ull << device);
        }
    }
}

void backend_test_set_handoff_fault_hook(HandoffFaultHook hook) {
    g_handoff_test_fault_hook.store(hook, std::memory_order_release);
}

void backend_test_reset_handoff_state() {
    g_handoff_test_fault_hook.store(nullptr, std::memory_order_release);
    cleanup_handoffs();
}

uint64 backend_test_handoff_recovery_devices() {
    return handoff_recovery_devices;
}

void backend_test_set_handoff_multi_thread(bool enabled) {
    handoff_multi_thread = enabled;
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
