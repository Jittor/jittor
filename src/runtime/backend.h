#pragma once
#include "core/common.h"
#include <map>

namespace jittor {

struct Allocator;
struct Var;
struct Op;
struct IndexFault;
struct IndexedStorageLayout;

enum class BackendId : uint32 { Cpu = 0, Cuda = 1, Acl = 2, Rocm = 3, Corex = 4 };

struct Device {
    BackendId backend = BackendId::Cpu;
    int index = 0;
};

enum class BackendMemoryKind { Device, Managed, Pinned };
enum class BackendStreamKind { Compute, Copy, Communication };

struct BackendStream {
    Device device;
    void* handle = nullptr;
};

struct BackendEvent {
    Device device;
    void* handle = nullptr;
};

struct BackendExecutionPolicy {
    size_t allocation_padding = 0;
    bool supports_auto_flush = false;
    bool prefer_compaction_kernel = false;
    bool supports_generated_device_kernels = true;
    int warp_shuffle_width = 32;
    bool ordered_float_atomics = true;
    bool supports_parallel_compile = true;
    bool requires_pinned_host_storage = false;
    bool preserve_reduction_dtype = false;
    bool decompose_left_shift = false;
    bool native_low_precision_reduction = false;
    // Auto-flush only a batch the async worker takes (see `may_run_async`).
    // For a backend whose every extra batch costs the calling thread more than
    // the device time it hides, a flush pays only once it is off that thread.
    bool async_auto_flush_only = false;
    // The async worker takes a batch only under `backend_fallback=error`. Set
    // by a backend whose host fallback switches the process-wide `use_cuda`
    // while it runs: on the worker that would switch it under the thread
    // still building the graph. Under "error" no fallback ever runs.
    bool async_requires_strict_fallback = false;
    // Hand a batch to the worker only while the calling thread has something
    // to do meanwhile (`async_exec_handover_pays`). For a backend where a
    // handover the caller immediately waits on costs more than it saves.
    bool async_handover_must_pay = false;
    // Hand a training forward's batches to the worker too, not an inference
    // graph's only. What an auto-flush costs a training step is that an
    // intermediate the backward reads is written out instead of fusing into
    // its readers. A backend admits this when overlapping fresh submissions
    // with graph construction pays for those extra materializations.
    bool async_admits_grad = false;
    // Releasing a raw segment back to the backend forces a full device
    // synchronize (ACL's `aclrtFree` does not wait for queued kernels, so
    // its raw free drains the device first). Speculative pool trimming on
    // growth would stall the pipeline on every freed segment. Allow
    // pressure-driven reclamation for driver allocations, but skip the
    // speculative high-water trim when this is set.
    bool raw_free_is_synchronous = false;
    // True when `BackendStreamKind::Compute` resolves to a per-thread stream
    // (such as CUDA's `cudaStreamPerThread`) that requires explicit event
    // handoffs when another thread enters the executor. False when all
    // threads share one in-order compute stream per device (such as ACL).
    bool per_thread_compute_stream = true;
};

// The registry copies this versioned table; callback code and allocator pools
// must outlive the runtime. Published callbacks retain the serialized contract.
struct BackendOps {
    uint32 abi_version = 5;
    uint32 struct_size = sizeof(BackendOps);
    BackendId id = BackendId::Cpu;
    const char* name = nullptr;
    int (*device_count)() = nullptr;
    int (*current_device)() = nullptr;
    // `current_device` is asked on every thread that runs work, so it binds a
    // thread that has none yet (CUDA's `tls_bound_device`, ACL's
    // `aclrtSetDevice` after a failed `aclrtGetDevice`) rather than failing:
    // the async-execution worker and any dataloader thread arrive there.
    void (*set_device)(int) = nullptr;
    // The device the calling thread's runtime has current -- what a library
    // that set it itself (CuPy, torch) sees, which `current_device`'s cache
    // does not know about -- and putting it back after Jittor ran. Restoring
    // also drops that cache, so Jittor binds its own device again before it
    // next launches. Optional; the DLPack boundary uses them (dlpack.cc).
    int (*caller_device)() = nullptr;
    void (*restore_caller_device)(int) = nullptr;
    // Human-readable accelerator model (CANN SoC name, GPU marketing name,
    // ...). Backends without one leave this null; the binding then reports "".
    const char* (*device_name)(int) = nullptr;
    Allocator* (*allocator)(int, BackendMemoryKind) = nullptr;
    void (*copy)(void*, Device, const void*, Device, size_t, bool) = nullptr;
    void (*copy_async)(void*, Device, const void*, Device, size_t, BackendStream) = nullptr;
    // Optional same-device copy from dense storage into a validated strided
    // destination. Shape/strides are in elements; the provider enqueues on the
    // compute stream and copies metadata before returning. False means the
    // caller must use its contiguous-run fallback. No dtype conversion.
    bool (*copy_strided_from_dense)(void*, const void*, Device, const int64*,
                                    const int64*, int, size_t) = nullptr;
    // Optional same-device copy from a validated strided source into dense
    // storage on the compute stream. False asks the caller to use its fallback.
    bool (*copy_dense_from_strided)(void*, const void*, Device, const int64*,
                                    const int64*, int, size_t) = nullptr;
    // Optional same-device precompiled indexed storage write on the compute stream.
    bool (*indexed_storage_write)(void*, const void*, Device, size_t,
                                  const IndexedStorageLayout&, IndexFault*) = nullptr;
    void (*synchronize)(uint64) = nullptr;
    void* (*stream)(int, BackendStreamKind) = nullptr;
    void (*enable_peer)(int, int) = nullptr;
    void* (*memory_allocate)(int, BackendMemoryKind, size_t) = nullptr;
    void (*memory_free)(int, BackendMemoryKind, void*) = nullptr;
    void (*memory_info)(int, size_t&, size_t&) = nullptr;
    // A process-wide deterministic-algorithm policy, where the runtime has
    // one. Left null rather than defaulted: a backend that cannot promise
    // determinism must say so, not report that it is already deterministic.
    void (*set_deterministic_algorithms)(bool) = nullptr;
    bool (*get_deterministic_algorithms)() = nullptr;
    void (*check_error)() = nullptr;
    void* (*compute_stream)(int) = nullptr;
    void* (*stream_create)(int, bool) = nullptr;
    void (*stream_destroy)(BackendStream) = nullptr;
    void (*stream_synchronize)(BackendStream) = nullptr;
    bool (*stream_query)(BackendStream) = nullptr;
    void* (*event_create)(int, bool) = nullptr;
    void (*event_destroy)(BackendEvent) = nullptr;
    void (*event_record)(BackendEvent, BackendStream) = nullptr;
    void (*event_synchronize)(BackendEvent) = nullptr;
    bool (*event_query)(BackendEvent) = nullptr;
    float (*event_elapsed)(BackendEvent, BackendEvent) = nullptr;
    void (*stream_wait_event)(BackendStream, BackendEvent) = nullptr;
    void (*host_callback)(BackendStream, void (*)(void*), void*) = nullptr;
    vector<int> (*architectures)() = nullptr;
    void (*check_nan)(Var*, Op*) = nullptr;
    void (*register_operators)() = nullptr;
    // Record the compute stream's launches into a replayable graph instead of
    // issuing them. `capture_begin` starts recording; `capture_end` stops and
    // hands back an opaque executable graph, or nullptr if the capture could
    // not be turned into one. `graph_launch` re-issues the whole recording
    // with a single call -- which is the point: a launch costs microseconds of
    // host time each, and a graph of two hundred of them launches in one.
    // A backend that leaves these null simply cannot capture, and the caller
    // falls back to launching normally.
    bool (*graph_capture_begin)(int) = nullptr;
    void* (*graph_capture_end)(int) = nullptr;
    void (*graph_launch)(void*, int) = nullptr;
    void (*graph_release)(void*, int) = nullptr;
    // Optional preflight: return true when `op` may trigger a host fallback on
    // this backend, so the async worker and single-op accelerator fast path
    // leave it to the main-thread execution path.
    bool (*op_may_fallback)(Op*) = nullptr;
    BackendExecutionPolicy execution;
};

class BackendRegistry {
public:
    BackendRegistry() = default;
    BackendRegistry(const BackendRegistry&) = delete;
    BackendRegistry& operator=(const BackendRegistry&) = delete;
    BackendRegistry(BackendRegistry&&) = default;
    BackendRegistry& operator=(BackendRegistry&&) = default;
    void register_backend(const BackendOps& backend);
    const BackendOps& get(BackendId id) const;
    const BackendOps& get(const string& name) const;
    vector<string> names() const;

private:
    std::map<BackendId, BackendOps> backends_;
    std::map<BackendId, string> names_;
};

EXTERN_LIB BackendRegistry& backend_registry();
EXTERN_LIB BackendId accelerator_backend_id();
EXTERN_LIB const BackendOps& backend_ops(BackendId id);
EXTERN_LIB Device allocation_device(const Allocator* allocator);
EXTERN_LIB Allocator* backend_raw_allocator(Device device, BackendMemoryKind kind);
// Host destinations are readable on return after prior work on the source's
// compute stream. Ordered device copies instead establish stream dependencies.
EXTERN_LIB void backend_copy(void* dst, Device dst_device, const void* src,
                            Device src_device, size_t size, bool ordered = false);
EXTERN_LIB void backend_copy_async(void* dst, Device dst_device, const void* src,
                                  Device src_device, size_t size, BackendStream stream);
#if defined(IS_CUDA) && !defined(IS_COREX)
// Fill a dense range on the destination device's compute stream.
EXTERN_LIB void cuda_fill_bytes(void* dst, Device device, int value, size_t size);
#endif
EXTERN_LIB bool backend_copy_strided_from_dense(void* dst, const void* src, Device device,
                                               const vector<int64>& shape,
                                               const vector<int64>& strides, size_t item_size);
EXTERN_LIB bool backend_copy_dense_from_strided(void* dst, const void* src, Device device,
                                                const int64* shape, const int64* strides,
                                                int rank, size_t item_size);
EXTERN_LIB bool backend_indexed_storage_write(void* dst, const void* src, Device device,
                                              size_t item_size,
                                              const IndexedStorageLayout& layout,
                                              IndexFault* fault);
EXTERN_LIB void backend_synchronize(Device device);
EXTERN_LIB BackendStream backend_stream(Device device, BackendStreamKind kind);
EXTERN_LIB BackendEvent backend_event(Device device, bool timing = false);
// The accelerator's deterministic-algorithm policy. Unlike graph capture
// below, these throw where the backend has no such control: "deterministic"
// is a promise about results, and a caller that asked for it has no fallback
// that would still keep it.
// @pyjt(backend_set_deterministic_algorithms)
void backend_set_deterministic_algorithms(bool enabled);
// @pyjt(backend_get_deterministic_algorithms)
bool backend_get_deterministic_algorithms();
// Non-throwing query for kernels: returns true only when an accelerator is
// active (`use_cuda`), exposes a deterministic policy, and has it enabled.
// @pyjt(backend_deterministic_algorithms_enabled)
bool backend_deterministic_algorithms_enabled();

// Graph capture on the accelerator's compute stream. `backend_graph_supported`
// answers before anything is recorded; the rest return false/nullptr when the
// backend cannot capture, so the caller never has to know which one it is.
EXTERN_LIB bool backend_graph_supported();
EXTERN_LIB bool backend_graph_capture_begin();
EXTERN_LIB void* backend_graph_capture_end();
EXTERN_LIB void backend_graph_launch(void* graph);
EXTERN_LIB void backend_graph_release(void* graph);

// Canonical spelling of a backend id, independent of registration.
// This is the enum's own name, not a registry lookup.
EXTERN_LIB const char* backend_name(BackendId id);

// @pyjt(registered_backends)
vector<string> registered_backends();
// Every backend this core declares, whether or not this build registered one.
// `registered_backends()` answers "what can run here"; a cross-backend
// contract matrix needs "what is this core supposed to cover", so that a
// backend absent from the build is reported as unverified instead of being
// silently missing from the rows.
// @pyjt(known_backends)
vector<string> known_backends();
// @pyjt(backend_device_count)
int backend_device_count(const string& name);
// The accelerator model behind a registered backend name, or "" when the
// backend is absent or does not expose one (ACL: the CANN SoC name).
// @pyjt(backend_device_name)
string backend_device_name(const string& name);
// @pyjt(initialize_backend_operators)
void initialize_backend_operators();

BackendOps make_cpu_backend();
BackendOps make_accelerator_backend();
BackendOps make_cuda_backend();
BackendOps make_acl_backend();
BackendOps make_rocm_backend();
BackendOps make_corex_backend();
Allocator* accelerator_allocator_for(int device, BackendMemoryKind kind);

} // namespace jittor
