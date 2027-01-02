#pragma once
#include "runtime/backend.h"

namespace jittor {

void* accelerator_backend_stream(int device, BackendStreamKind kind);
void backend_side_stream_wait_default(BackendStreamKind kind, int stream_device, int default_device);
void backend_default_stream_wait_side(BackendStreamKind kind, int stream_device, int default_device);
void backend_side_stream_defer_join(BackendStreamKind kind, int device);
bool backend_side_stream_hold_block(BackendStreamKind kind, int device,
    void* ptr, size_t allocation, size_t size, Allocator* allocator);
int backend_side_stream_resolve_join(BackendStreamKind kind);
bool backend_side_stream_any_join_pending(BackendStreamKind kind);

// Order this thread's compute stream after the work another thread issued on
// its own, and publish this thread's work for the next one. See the comment
// on the definitions: the compute stream is per-thread and the graph is not.
EXTERN_LIB void backend_compute_stream_acquire();
EXTERN_LIB bool backend_compute_stream_owned_here();
EXTERN_LIB bool backend_compute_stream_fast_owned_here(int device);
EXTERN_LIB bool backend_compute_stream_needs_recovery();
EXTERN_LIB bool backend_compute_stream_has_active_user_stream();
EXTERN_LIB void backend_compute_stream_release(uint64 devices);

// Scoped relay onto the per-thread default stream (PTDS) for legacy kernels
// that launch with bare `<<<>>>` instead of an explicit stream argument.
// Stream-aware ops (cuBLAS, cuDNN, fast_ops, NVRTC, async copies) run directly
// on the active user stream without entering this scope.
EXTERN_LIB bool backend_compute_stream_ptds_forced(int device);
EXTERN_LIB bool backend_legacy_ptds_enter(int device);
EXTERN_LIB void backend_legacy_ptds_leave(int device);

// Register a callback invoked before a Jittor-owned user CUDA stream is
// destroyed (after the stream has synchronized). Used to tear down per-stream
// library handles (e.g. cuBLAS handles bound to owned user streams).
using CudaUserStreamDestroyCallback = void (*)(int device, uint64 stream_handle);
EXTERN_LIB void register_cuda_user_stream_destroy_callback(CudaUserStreamDestroyCallback cb);
// Unique odd tag (`>= 3`, never `0` or `~0ull`, never colliding with aligned
// stream pointers) identifying the calling host thread's per-thread default
// stream (`cudaStreamPerThread`).
EXTERN_LIB uint64 current_thread_ptds_tag();
// Fast SFRL allocator stream-tag query: combines PTDS tag + active user-stream
// lookup in one call while preserving active user-stream attribution across
// LegacyPerThreadStreamRelayScope.
EXTERN_LIB uint64 cuda_sfrl_active_stream_tag(int device) noexcept;
// Unified globally unique monotonic stream token for the calling thread's
// active CUDA compute stream on `device`:
//   - per-thread PTDS (including during graph capture / forced PTDS relay):
//     odd tag `>= 3` (`current_thread_ptds_tag()`)
//   - live Jittor-owned user stream: even tag `gen << 1`
//   - non-owning external stream: `~uint64(0)` (`kStreamMulti`)
EXTERN_LIB uint64 cuda_active_compute_stream_tag(int device);
// Primary-CUDA-context-only contract enforcement:
// Jittor's CUDA allocators, sync primitives, cuBLAS/cuBLASLt caches, direct
// eager CUDA mutations, and ExternalStream only support each device's primary
// CUDA context (matching PyTorch). Secondary `CUcontext`s and failed driver
// context queries are rejected fail-closed without clobbering the caller's
// context or touching device-global primary-context pools.
EXTERN_LIB bool cuda_is_primary_context(int device);
EXTERN_LIB void cuda_assert_primary_context(int device);
EXTERN_LIB void cuda_assert_primary_stream(int device, uint64 stream_handle);
// Scoped guard for pure-C++ CUDA execution regions (no user Python/ctypes
// callbacks): verifies `cuda_assert_primary_context(device)` once on entry
// and elides redundant nested queries for the same device until exit.
// Always bypassed if any fail-mode hook or restore error is active.
EXTERN_LIB int cuda_primary_ctx_verified_enter(int device);
EXTERN_LIB void cuda_primary_ctx_verified_leave(int prev_dev) noexcept;

struct PrimaryCtxVerifiedScope {
    int prev_dev = -2;
    bool active = false;
    explicit PrimaryCtxVerifiedScope(int device) {
        if (device >= 0) {
            prev_dev = cuda_primary_ctx_verified_enter(device);
            active = true;
        }
    }
    ~PrimaryCtxVerifiedScope() noexcept {
        if (active) cuda_primary_ctx_verified_leave(prev_dev);
    }
    PrimaryCtxVerifiedScope(const PrimaryCtxVerifiedScope&) = delete;
    PrimaryCtxVerifiedScope& operator=(const PrimaryCtxVerifiedScope&) = delete;
};
// Test-only failure injection for driver context/stream queries & teardown:
//   0 = normal (also resets thread-local failed-restore sticky state),
//   1 = fail cuCtxGetCurrent, 2 = fail cuDevicePrimaryCtxRetain,
//   3 = fail cuStreamGetCtx, 4 = fail cuDevicePrimaryCtxRelease (validation),
//   5 = fail cuCtxSetCurrent/cuCtxPopCurrent restore during PrimaryCtxCleanupScope.
EXTERN_LIB void cuda_test_set_primary_ctx_fail_mode(int mode);
EXTERN_LIB bool cuda_test_primary_ctx_is_cached(int device);
EXTERN_LIB uint64 cuda_user_stream_owned_tag(int device, uint64 stream_handle);

// Context-safe noexcept RAII scope for tearing down primary-context-owned CUDA
// resources (streams, events, cuBLAS handles, workspaces, raw frees, graphs)
// even if an external secondary CUcontext is currently active on the calling
// thread. Fast-paths when already in `device`'s primary context; otherwise
// temporarily pushes `device`'s active primary context and pops it on exit,
// preserving the caller's context. Sets `active = false` if the primary context
// is inactive or cannot be pushed so teardown skips native CUDA calls rather
// than destroying primary resources against an unverified secondary context.
EXTERN_LIB bool cuda_primary_ctx_cleanup_enter(
    int dev, void*& prev_ctx, bool& switched, bool& pushed, bool& retained) noexcept;
EXTERN_LIB void cuda_primary_ctx_cleanup_leave(
    int dev, void* prev_ctx, bool switched, bool pushed, bool retained) noexcept;

struct PrimaryCtxCleanupScope {
    int device = -1;
    void* prev_ctx = nullptr;
    bool switched = false;
    bool pushed = false;
    bool retained = false;
    bool active = false;

    explicit PrimaryCtxCleanupScope(int dev) noexcept
        : device(dev),
          active(cuda_primary_ctx_cleanup_enter(
              dev, prev_ctx, switched, pushed, retained)) {}
    ~PrimaryCtxCleanupScope() noexcept {
        if (switched || pushed || retained) {
            cuda_primary_ctx_cleanup_leave(device, prev_ctx, switched, pushed, retained);
        }
    }

    PrimaryCtxCleanupScope(const PrimaryCtxCleanupScope&) = delete;
    PrimaryCtxCleanupScope& operator=(const PrimaryCtxCleanupScope&) = delete;
};
// Returns true iff `stream_handle` was created by `cuda_user_stream_create`
// on `device` and has not yet been destroyed (false for external streams).
EXTERN_LIB bool cuda_user_stream_is_owned(int device, uint64 stream_handle);
// Returns the monotonic nonzero generation of an owned live user stream on
// `device`, or `0` if `stream_handle` is external or already destroyed.
EXTERN_LIB uint64 cuda_user_stream_owned_gen(int device, uint64 stream_handle);
// Returns the cached owned generation of the calling thread's active user
// stream on `device` (`0` for default/PTDS or non-owning external streams).
EXTERN_LIB uint64 cuda_user_stream_get_current_gen(int device);
// Result of atomically recording a completion event on an owned user stream
// identified by its globally unique monotonic generation `gen`.
enum class OwnedStreamEventStatus : int {
    Recorded = 0,
    RetiredAlready = 1,
    Failed = 2,
};
// Lifetime state of a Jittor-owned user stream identified by `gen`.
enum class OwnedStreamState : int {
    Live = 0,
    RetiredOk = 1,
    FailedDestroy = 2,
};
// Atomically validates `gen` against the owned stream table and records
// `event_handle` on its native stream while preventing concurrent destroy.
// Returns `RetiredAlready` if `gen` was cleanly synchronized and destroyed,
// or `Failed` if sync/record failed or `gen` is invalid.
EXTERN_LIB OwnedStreamEventStatus cuda_owned_stream_record_event(
    int device, uint64 gen, void* event_handle);
// Returns the lifetime state of owned stream `gen`.
EXTERN_LIB OwnedStreamState cuda_owned_stream_status(uint64 gen);
// Returns true iff owned stream `gen` was destroyed after a failed sync.
EXTERN_LIB bool cuda_owned_stream_sync_failed(uint64 gen);
// Internal test hooks for synthetic owned/external stream tests without CUDA APIs.
EXTERN_LIB uint64 cuda_test_register_owned_stream(int device, uint64 fake_handle);
EXTERN_LIB void cuda_test_unregister_owned_stream(
    int device, uint64 fake_handle, uint64 gen, bool sync_ok);
EXTERN_LIB void cuda_test_set_external_stream(int device, uint64 fake_handle);

// Internal test hooks for verifying compute-stream handoff readiness and failure recovery.
enum class HandoffFaultPoint : int {
    EventCreate = 0,
    EventRecord = 1,
    RecoverySync = 2,
    StreamWaitEvent = 3,
    LegacyRelayLeaveRecord = 4,
    LegacyRelayLeaveWait = 5,
    EventQuery = 6,
};
using HandoffFaultHook = void (*)(HandoffFaultPoint point, int device, uint64 mask);
EXTERN_LIB void backend_test_set_handoff_fault_hook(HandoffFaultHook hook);
EXTERN_LIB void backend_test_reset_handoff_state();
EXTERN_LIB uint64 backend_test_handoff_recovery_devices();
EXTERN_LIB void backend_test_set_handoff_multi_thread(bool enabled);

struct LegacyPerThreadStreamRelayScope {
    int device = -1;
    bool active = false;
    explicit LegacyPerThreadStreamRelayScope(int dev) : device(dev) {
        if (PREDICT_BRANCH_NOT_TAKEN(backend_compute_stream_has_active_user_stream())) {
            active = backend_legacy_ptds_enter(dev);
        }
    }
    // Explicit throwing completion on normal (non-unwinding) paths so outgoing
    // PTDS -> user_stream fence failures propagate to the caller/executor error
    // handler instead of letting subsequent ops in the same batch launch on an
    // un-synchronized user stream.
    void finish() {
        if (PREDICT_BRANCH_NOT_TAKEN(active)) {
            active = false;
            backend_legacy_ptds_leave(device);
        }
    }
    ~LegacyPerThreadStreamRelayScope() {
        if (PREDICT_BRANCH_NOT_TAKEN(active)) {
            active = false;
            try {
                backend_legacy_ptds_leave(device);
            } catch (const std::exception& error) {
                LOGe << "Legacy PTDS stream handoff failed:" << error.what();
            }
        }
    }
    LegacyPerThreadStreamRelayScope(const LegacyPerThreadStreamRelayScope&) = delete;
    LegacyPerThreadStreamRelayScope& operator=(const LegacyPerThreadStreamRelayScope&) = delete;
};

} // namespace jittor
