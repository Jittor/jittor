#include "runtime/backend.h"
#include "ops/composite/indexed_storage_write_cuda.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/device.h"
#include "runtime/device_state.h"
#include "runtime/graph_capture.h"
#include "ops/composite/index_bounds.h"
#include <cuda_runtime.h>
#include "helper_cuda.h"
#include "mem/mem_info.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <unistd.h>
#include <vector>

namespace jittor {
DECLARE_FLAG(int, cuda_device_allocator_managed_fallback);
EXTERN_LIB bool no_device_error_when_free;
void cuda_backend_check_nan(Var*, Op*);
#if defined(IS_CUDA) && !defined(IS_COREX)
bool cuda_copy_strided_from_dense(void*, const void*, const int64*, const int64*, int, size_t, cudaStream_t);
bool cuda_copy_dense_from_strided(void*, const void*, const int64*, const int64*, int, size_t, cudaStream_t);
bool cuda_indexed_storage_write(void*, const void*, size_t, const IndexedStorageLayout&, IndexFault*, cudaStream_t);
#endif
namespace {
int accelerator_count() {
    auto& count = runtime_device_state().device_count;
    if (count == -1) {
        const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
        if (visible && visible[0] == '\0') {
            count = 0;
        } else if (cudaGetDeviceCount(&count) != cudaSuccess) {
            count = 0;
        }
    }
    return count;
}

static std::atomic<bool> cuda_deterministic_algorithms{false};

void set_deterministic_algorithms(bool enabled) {
    if (!runtime_device_state().use_cuda || accelerator_count() <= 0)
        throw std::runtime_error("Backend does not support deterministic algorithm policy");
    cuda_deterministic_algorithms.store(enabled, std::memory_order_release);
}

bool get_deterministic_algorithms() {
    if (!runtime_device_state().use_cuda || accelerator_count() <= 0)
        throw std::runtime_error("Backend does not support deterministic algorithm policy");
    return cuda_deterministic_algorithms.load(std::memory_order_acquire);
}

// The device the calling thread is actually bound to, or -1 when unknown.
//
// CUDA's current device is per-host-thread and starts at 0 on every new thread;
// jittor's is a single value for the whole process
// (RuntimeDeviceState::current_device). A worker thread that has never called
// cudaSetDevice therefore sits on device 0 while the process device is 1, and
// everything that resolves a device through jittor and then issues a call on
// *this thread's* context -- an allocation, a memory query, a copy, an event,
// a library handle -- silently works on device 0 under device-1 bookkeeping.
// That is a cross-device mismatch, and its signature is a Xid 31 MMU fault and
// a context-sticky cudaErrorIllegalAddress that surfaces later, on a call like
// cudaMemGetInfo that only reports that the context is gone. It is invariant
// for rank 1 of a multi-process run and never happens on rank 0, whose threads
// default to the device it uses anyway.
//
// record_event() already works around this by calling cudaSetDevice itself
// ("a thread whose CUDA context is still the process default"). Do it once
// here instead, so "the device jittor reports" and "the device this thread is
// bound to" cannot disagree for anything that goes through this entry point.
//
// Only the first call on a thread (or the first after the process device moves)
// pays for cudaSetDevice; until then `accelerator_current` consults this cache
// with one thread-local read.
static thread_local int tls_bound_device = -1;

int bind_isolated_device(int target) {
    if (tls_bound_device != target) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == target) {
            tls_bound_device = target;
        } else {
            cudaGetLastError();
            checkCudaErrors(cudaSetDevice(target));
            tls_bound_device = target;
        }
    }
    set_thread_execution_device_override(target);
    return target;
}

int active_device_no_hooks() {
    if (thread_execution_device_isolated()) {
        int target = thread_execution_device_override();
        if (target < 0) {
            target = runtime_device_state().current_device;
            if (target < 0) {
                if (accelerator_count() <= 0) return -1;
                int device = 0;
                if (cudaGetDevice(&device) != cudaSuccess) {
                    cudaGetLastError();
                    return -1;
                }
                target = device;
            }
        }
        return bind_isolated_device(target);
    }
    auto& state = runtime_device_state();
    if (state.current_device < 0) {
        if (accelerator_count() <= 0) return -1;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        state.current_device = state.device_id = device;
        tls_bound_device = device;
        return device;
    }
    int device = state.current_device;
    if (tls_bound_device != device) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == device) {
            tls_bound_device = device;
        } else {
            cudaGetLastError();
            if (cudaSetDevice(device) == cudaSuccess) {
                tls_bound_device = device;
            } else {
                cudaGetLastError();
            }
        }
    }
    return device;
}

int accelerator_current() {
    if (thread_execution_device_isolated()) {
        int target = thread_execution_device_override();
        if (target < 0) {
            target = runtime_device_state().current_device;
            if (target < 0) {
                if (accelerator_count() <= 0) return -1;
                int device = 0;
                if (cudaGetDevice(&device) != cudaSuccess) {
                    cudaGetLastError();
                    return -1;
                }
                target = device;
            }
        }
        return bind_isolated_device(target);
    }
    auto& state = runtime_device_state();
    if (state.current_device < 0) {
        if (accelerator_count() <= 0) return -1;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        state.current_device = state.device_id = device;
        tls_bound_device = device;
        return device;
    }
    if (tls_bound_device != state.current_device) {
        int device = state.current_device;
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == device) {
            // Preserve an active secondary CUcontext on `device` rather than
            // calling `cudaSetDevice(device)` which resets back to the primary context.
            tls_bound_device = device;
            for (auto hook : state.switch_hooks) hook(device);
            return device;
        }
        cudaGetLastError();
        if (cudaSetDevice(device) != cudaSuccess) {
            // Leave the cache unset rather than claim a binding that is not
            // there; the next call retries, and the caller still gets the
            // device jittor is configured for.
            cudaGetLastError();
            return device;
        }
        tls_bound_device = device;
        // Set before the hooks: a hook may ask for the current device, and
        // re-entering the branch above would switch device a second time.
        for (auto hook : state.switch_hooks) hook(device);
    }
    return state.current_device;
}

int accelerator_caller_device() {
    if (accelerator_count() <= 1) return -1;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return device;
}

static cudaError_t ensure_cuda_device(int device) {
    int cur = -1;
    cudaError_t err = cudaGetDevice(&cur);
    if (err == cudaSuccess && cur == device) return cudaSuccess;
    if (err == cudaErrorCudartUnloading) return err;
    if (err != cudaSuccess) cudaGetLastError();
    return cudaSetDevice(device);
}

void accelerator_restore_caller_device(int device) {
    if (ensure_cuda_device(device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    tls_bound_device = -1;
}

void accelerator_set(int device) {
    cuda_assert_primary_context(device);
    int count = accelerator_count();
    CHECK(device >= 0 && device < count)
        << "Invalid CUDA device index" << device >> ", visible device count is" << count;
    int previous = accelerator_current();
    auto& state = runtime_device_state();
    if (thread_execution_device_isolated()) {
        if (device == previous && tls_bound_device == device) {
            set_thread_execution_device_override(device);
            return;
        }
        checkCudaErrors(cudaSetDevice(device));
        tls_bound_device = device;
        set_thread_execution_device_override(device);
        for (auto hook : state.switch_hooks) hook(device);
        return;
    }
    state.device_id = device;
    if (device == previous) return;
    checkCudaErrors(cudaSetDevice(device));
    tls_bound_device = device;
    state.current_device = device;
    for (auto hook : state.switch_hooks) hook(device);
}

template<class Func>
auto on_device(int device, Func&& func) -> decltype(func()) {
    LaunchErrorScope error_scope({BackendId::Cuda, device});
    int previous = active_device_no_hooks();
    if (device == previous && tls_bound_device == device) {
        return func();
    }
    cuda_assert_primary_context(device);
    int count = accelerator_count();
    CHECK(device >= 0 && device < count)
        << "Invalid CUDA device index" << device >> ", visible device count is" << count;
    // Isolate temporary driver-level device switches to this thread so
    // operations such as Stream(device=1), raw_allocate(1), or event queries
    // never overwrite RuntimeDeviceState::{current_device, device_id} or run
    // global library switch hooks observed by another thread.
    ScopedThreadDeviceOverride isolated(device);
    checkCudaErrors(cudaSetDevice(device));
    tls_bound_device = device;
    auto restore_previous = [&]() {
        if (previous >= 0) {
            checkCudaErrors(cudaSetDevice(previous));
            tls_bound_device = previous;
        }
    };
    try {
        auto result = func();
        restore_previous();
        return result;
    } catch (...) {
        auto failure = std::current_exception();
        try {
            restore_previous();
        } catch (...) {
            tls_bound_device = -1;
            LOGe << "Could not restore device after backend operation failed";
        }
        std::rethrow_exception(failure);
    }
}

void accelerator_sync(uint64 devices) {
    cuda_assert_primary_context(-1);
    if (!devices) {
        LaunchErrorScope error_scope({BackendId::Cuda, accelerator_current()});
        checkCudaErrors(cudaGetLastError());
        checkCudaErrors(cudaDeviceSynchronize());
        return;
    }
    for (int device = 0; device < 64; ++device) {
        if (!(devices & (1ull << device))) continue;
        on_device(device, [&] {
            checkCudaErrors(cudaDeviceSynchronize());
            return 0;
        });
    }
}

void accelerator_peer(int from, int to) {
    if (from == to || from < 0 || to < 0) return;
    int count = accelerator_count();
    if (from >= count || to >= count) return;
    auto& enabled = runtime_device_state().peer_enabled;
    if ((int)enabled.size() < count * count) enabled.resize(count * count, 0);
    auto& done = enabled[from * count + to];
    if (done) return;
    int can = 0;
    auto can_err = cudaDeviceCanAccessPeer(&can, to, from);
    if (can_err != cudaSuccess) {
        LOGw << "cudaDeviceCanAccessPeer(" >> to << "," >> from >> ") failed:"
            << cudaGetErrorString(can_err);
        cudaGetLastError();
        return;
    }
    if (!can) {
        done = 1;
        return;
    }
    on_device(to, [&] {
        auto error = cudaDeviceEnablePeerAccess(from, 0);
        if (error == cudaSuccess || error == cudaErrorPeerAccessAlreadyEnabled) {
            done = 1;
        } else {
            LOGw << "cudaDeviceEnablePeerAccess(" >> from << "->" >> to >> ") failed:"
                << cudaGetErrorString(error);
        }
        cudaGetLastError();
        return 0;
    });
}

template<class Func>
void on_device_void(int device, Func&& func) {
    on_device(device, [&] { func(); return 0; });
}

static string readable_bytes(size_t size) {
    const char* units[] = {"bytes", "KiB", "MiB", "GiB", "TiB", "PiB"};
    double value = (double)size;
    int unit = 0;
    while (value >= 1024 && unit < 5) { value /= 1024; unit++; }
    std::ostringstream out;
    out.precision(unit ? 1 : 0);
    out << std::fixed << value << ' ' << units[unit];
    return out.str();
}

// What NVML says this process holds on `device` (CUDA context, modules and
// every allocation, not only the pools'), or -1 when it cannot say: no NVML,
// or the process is not in the list it returns (another PID namespace).
// Loaded on demand, as PyTorch's caching allocator does for the same sentence.
static int64 process_device_memory(int device) {
    typedef int (*NvmlInit)();
    typedef int (*NvmlByBusId)(const char*, void**);
    struct ProcessInfo { unsigned pid; unsigned long long used; unsigned gpu_instance, compute_instance; };
    typedef int (*NvmlProcesses)(void*, unsigned*, ProcessInfo*);
    static void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return -1;
    static bool ready = [] {
        auto init = (NvmlInit)dlsym(lib, "nvmlInit_v2");
        return init && init() == 0;
    }();
    auto by_bus_id = (NvmlByBusId)dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
    auto processes = (NvmlProcesses)dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3");
    if (!ready || !by_bus_id || !processes) return -1;
    char bus_id[32];
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    void* handle = nullptr;
    if (by_bus_id(bus_id, &handle) != 0) return -1;
    ProcessInfo infos[256];
    unsigned count = 256;
    if (processes(handle, &count, infos) != 0) return -1;
    for (unsigned i = 0; i < count; i++)
        if (infos[i].pid == (unsigned)getpid()) return (int64)infos[i].used;
    return -1;
}

void* raw_allocate(int device, BackendMemoryKind kind, size_t size) {
    if (!size) return nullptr;
    cuda_assert_primary_context(device);
    return on_device(device, [&]() -> void* {
        void* ptr = nullptr;
        if (kind == BackendMemoryKind::Pinned || kind == BackendMemoryKind::Managed) {
            bool pinned = kind == BackendMemoryKind::Pinned;
            auto error = pinned ? cudaMallocHost(&ptr, size) : cudaMallocManaged(&ptr, size);
            if (error == cudaErrorMemoryAllocation) {
                // Not the generic CUDA error report: "code=2(cudaErrorMemoryAllocation)
                // cudaMallocHost" does not say how much was asked for, and the
                // launch history it appends has nothing to do with an allocation.
                cudaGetLastError();
                throw std::runtime_error(
                    "out of memory: could not allocate " + readable_bytes(size) + " (" +
                    S(size) + " bytes) of " +
                    (pinned ? "page-locked host memory" : "CUDA managed memory") +
                    ". CUDA said: " + cudaGetErrorString(error) + ".");
            }
            check(error, pinned ? "cudaMallocHost(&ptr, size)" : "cudaMallocManaged(&ptr, size)",
                  __FILE__, __LINE__);
        } else {
            auto error = cudaMalloc(&ptr, size);
            if (error != cudaSuccess) {
                cudaGetLastError();
                if (!cuda_device_allocator_managed_fallback) {
                    // "cudaMalloc failed" on its own tells the reader nothing
                    // they can act on: not how much was asked for, not how much
                    // the device had, not which device. The commonest cause is
                    // another process holding the card, and that is exactly the
                    // case the bare message cannot distinguish from a model that
                    // is too large. The caching allocators above have already
                    // released their cached blocks and retried by the time this
                    // is thrown, so these numbers are the real ones.
                    size_t device_free = 0, device_total = 0;
                    auto info = cudaMemGetInfo(&device_free, &device_total);
                    if (info != cudaSuccess) cudaGetLastError();
                    // Freeing memory cannot help a request bigger than the
                    // card, and advice about batch sizes sends the reader
                    // after the wrong thing: it is usually a shape bug.
                    string advice = info == cudaSuccess && size > device_total
                        ? "This one allocation is larger than the whole device, "
                          "so freeing memory will not help; check the shape of "
                          "the operator that requested it."
                        : "Another process may be holding the device; reduce the "
                          "batch size, or set auto_flush_ops=0 to let the whole "
                          "graph be scheduled at once, which frees intermediates "
                          "earlier.";
                    // PyTorch's sentences first, so that what reads its
                    // message reads this one; then what to do about it here.
                    throw DeviceOutOfMemoryError(
                        device_out_of_memory_message(
                            device, size, info == cudaSuccess ? (int64)device_free : -1,
                            info == cudaSuccess ? (int64)device_total : -1,
                            process_device_memory(device)) +
                        " " + advice);
                }
                LOGw << "Unable to alloc cuda device memory for size" << size
                     << ", falling back to cudaMallocManaged";
                checkCudaErrors(cudaMallocManaged(&ptr, size));
            }
        }
        return ptr;
    });
}

void raw_free(int device, BackendMemoryKind kind, void* ptr) {
    if (!ptr || no_device_error_when_free) return;
    PrimaryCtxCleanupScope ctx_scope(device);
    if (!ctx_scope.active) return;
    cudaError_t err = (kind == BackendMemoryKind::Pinned)
        ? cudaFreeHost(ptr)
        : cudaFree(ptr);
    if (err == cudaErrorCudartUnloading) return;
    checkCudaErrors(err);
}
void memory_info(int device, size_t& free, size_t& total) {
    on_device_void(device, [&] { checkCudaErrors(cudaMemGetInfo(&free, &total)); });
}
void check_error() { checkCudaErrors(cudaGetLastError()); }

// The active compute stream for `device`:
// - Default / capture / PTDS-relay mode: `cudaStreamPerThread` (never the
//   legacy default stream 0, because the legacy stream cannot be captured into
//   a CUDA graph).
// - Active user stream mode (`with torch.cuda.stream(s):`, outside graph
//   capture and outside `LegacyPerThreadStreamRelayScope`): the thread's
//   current user `cudaStream_t`.
//
// Everything launching directly on a user stream (audited `fast_ops`, cuBLAS,
// cuDNN, NVRTC, Tier-0, async D2D/H2D copies) queries this function. Legacy
// nvcc bare-`<<<>>>` kernels (compiled with `--default-stream per-thread`) and
// CUDA graph replay transactions enter an event-fenced
// `LegacyPerThreadStreamRelayScope`, which forces this function to return
// `cudaStreamPerThread` and joins user stream -> PTDS -> user stream.
// Cross-thread ordering is handled at executor boundaries by
// `backend_compute_stream_acquire`/`_release` (src/runtime/backend_streams.cc).
void* compute_stream(int device) {
    CHECK(device >= 0 && device < accelerator_count()) << "Invalid compute stream device";
    if (!graph_capture_active() && !backend_compute_stream_ptds_forced(device)) {
        if (uint64 user_h = cuda_user_stream_get_current(device))
            return reinterpret_cast<void*>(user_h);
    }
    return reinterpret_cast<void*>(cudaStreamPerThread);
}
// -- graph capture ---------------------------------------------------------
// Record everything issued on the compute stream instead of running it, then
// hand back one executable graph that re-issues the lot.  This is worth doing
// because jittor pays about 4 us of host time per operator on top of the
// launch, and a captured graph pays it once for the whole recording: measured
// on this machine, 200 launches go from 346 us to 2.1 us.
//
// Two things make a capture fail, and both are the caller's to avoid:
//   - work on a stream that is not being captured (the legacy default stream
//     above all, which is why `compute_stream` is `cudaStreamPerThread`);
//   - anything that has to talk to the driver synchronously -- an allocation,
//     a readback, an event query.  The replay path only ever re-runs a graph
//     whose buffers are already allocated, so it has none of these.
// A failed capture is not an error here: `capture_end` returns nullptr and the
// caller keeps launching one kernel at a time, which is what it did before.
// Is the compute stream currently being recorded? Anything that needs a
// synchronous answer from the driver has to take a different path while it is.
static inline bool capturing() {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    checkCudaErrors(cudaStreamIsCapturing(cudaStreamPerThread, &status));
    return status != cudaStreamCaptureStatusNone;
}

bool graph_capture_begin(int device) {
    cuda_assert_primary_context(device);
    return on_device(device, [&]() -> bool {
        cudaGetLastError();
        // Relaxed: a pool that has to grow mid-recording calls cudaMalloc,
        // which the stricter modes refuse. The block is ordinary memory and
        // the recording holds it until the graph is released.
        const auto status = cudaStreamBeginCapture(cudaStreamPerThread,
                                                   cudaStreamCaptureModeRelaxed);
        if (status != cudaSuccess) {
            cudaGetLastError();
            LOGvv << "graph capture could not start:" << cudaGetErrorString(status);
            return false;
        }
        return true;
    });
}

void* graph_capture_end(int device) {
    return on_device(device, [&]() -> void* {
        cudaGraph_t graph = nullptr;
        auto status = cudaStreamEndCapture(cudaStreamPerThread, &graph);
        if (status != cudaSuccess || !graph) {
            cudaGetLastError();
            string reason = string("CUDA graph capture failed: ") + cudaGetErrorString(status);
            if (status == cudaErrorStreamCaptureUnsupported
                    || status == cudaErrorStreamCaptureInvalidated
                    || status == cudaErrorStreamCaptureImplicit
                    || status == cudaErrorStreamCaptureIsolation
                    || status == cudaErrorStreamCaptureUnjoined) {
                reason += " (likely caused by a host sync such as .item()/.numpy()/.sync(), "
                          "a synchronous allocation, or work on an untracked stream during capture)";
            }
            graph_capture_refuse(reason, false);
            LOGvv << "graph capture did not close:" << cudaGetErrorString(status);
            return nullptr;
        }
        size_t nodes = 0;
        cudaGraphGetNodes(graph, nullptr, &nodes);
        if (!nodes) {
            // An empty recording instantiates happily and then does nothing,
            // which as a replay is a silently frozen answer. Refuse it.
            cudaGraphDestroy(graph);
            LOGvv << "graph capture recorded no work";
            return nullptr;
        }
        LOGvv << "graph captured" << nodes << "nodes";
        cudaGraphExec_t exec = nullptr;
        status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (status != cudaSuccess || !exec) {
            cudaGetLastError();
            LOGvv << "graph would not instantiate:" << cudaGetErrorString(status);
            return nullptr;
        }
        return reinterpret_cast<void*>(exec);
    });
}

// Graph recordings capture work on `cudaStreamPerThread`; callers running
// inside a user stream enter `LegacyPerThreadStreamRelayScope` around the full
// replay transaction (input copies, graph launch, output copies) so PTDS and
// the active user stream remain strictly ordered.
void graph_launch(void* graph, int device) {
    cuda_assert_primary_context(device);
    on_device_void(device, [&] {
        LaunchErrorScope error_scope(
            {accelerator_backend_id(), device}, true,
            reinterpret_cast<uintptr_t>(cudaStreamPerThread));
        checkCudaErrors(cudaGraphLaunch(
            reinterpret_cast<cudaGraphExec_t>(graph), cudaStreamPerThread));
    });
}

void graph_release(void* graph, int device) {
    PrimaryCtxCleanupScope ctx_scope(device);
    if (!ctx_scope.active) return;
    const auto status = cudaGraphExecDestroy(
        reinterpret_cast<cudaGraphExec_t>(graph));
    if (status != cudaSuccess && status != cudaErrorCudartUnloading)
        LOGe << "graph release failed:" << cudaGetErrorString(status);
}

void* create_stream(int device, bool nonblocking) {
    cuda_assert_primary_context(device);
    return on_device(device, [&]() -> void* {
        checkCudaErrors(ensure_cuda_device(device));
        cudaStream_t stream;
        checkCudaErrors(cudaStreamCreateWithFlags(&stream,
            nonblocking ? cudaStreamNonBlocking : cudaStreamDefault));
        return reinterpret_cast<void*>(stream);
    });
}
void destroy_stream(BackendStream stream) {
    PrimaryCtxCleanupScope ctx_scope(stream.device.index);
    if (!ctx_scope.active) return;
    cudaError_t err = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream.handle));
    if (err == cudaErrorCudartUnloading) return;
    checkCudaErrors(err);
}
void synchronize_stream(BackendStream stream) {
    cuda_assert_primary_context(stream.device.index);
    BackendStream target = stream;
    if (!target.handle)
        target.handle = reinterpret_cast<void*>(cudaStreamPerThread);
    on_device_void(target.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(target.device.index));
        LaunchErrorScope error_scope(target.device, true, reinterpret_cast<uintptr_t>(target.handle));
        checkCudaErrors(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(target.handle)));
    });
}
bool query_stream(BackendStream stream) {
    cuda_assert_primary_context(stream.device.index);
    BackendStream target = stream;
    if (!target.handle)
        target.handle = reinterpret_cast<void*>(cudaStreamPerThread);
    return on_device(target.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(target.device.index));
        cudaError_t err = cudaStreamQuery(reinterpret_cast<cudaStream_t>(target.handle));
        if (err == cudaSuccess) return true;
        if (err == cudaErrorNotReady) return false;
        checkCudaErrors(err);
        return false;
    });
}
void* create_event(int device, bool timing) {
    cuda_assert_primary_context(device);
    return on_device(device, [&]() -> void* {
        checkCudaErrors(ensure_cuda_device(device));
        cudaEvent_t event;
        checkCudaErrors(cudaEventCreateWithFlags(&event, timing ? cudaEventDefault : cudaEventDisableTiming));
        return reinterpret_cast<void*>(event);
    });
}
void destroy_event(BackendEvent event) {
    PrimaryCtxCleanupScope ctx_scope(event.device.index);
    if (!ctx_scope.active) return;
    cudaError_t err = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event.handle));
    if (err == cudaErrorCudartUnloading) return;
    checkCudaErrors(err);
}
void record_event(BackendEvent event, BackendStream stream) {
    cuda_assert_primary_context(stream.device.index);
    CHECK(event.device.index == stream.device.index) << "Event and recording stream must share a device";
    BackendStream target = stream;
    if (!target.handle)
        target.handle = reinterpret_cast<void*>(cudaStreamPerThread);
    on_device_void(target.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(target.device.index));
        LaunchErrorScope error_scope(target.device, true, reinterpret_cast<uintptr_t>(target.handle));
        checkCudaErrors(cudaEventRecord(reinterpret_cast<cudaEvent_t>(event.handle),
                                      reinterpret_cast<cudaStream_t>(target.handle)));
    });
}
void synchronize_event(BackendEvent event) {
    cuda_assert_primary_context(event.device.index);
    on_device_void(event.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(event.device.index));
        checkCudaErrors(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event.handle)));
    });
}
bool query_event(BackendEvent event) {
    cuda_assert_primary_context(event.device.index);
    return on_device(event.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(event.device.index));
        cudaError_t err = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event.handle));
        if (err == cudaSuccess) return true;
        if (err == cudaErrorNotReady) return false;
        checkCudaErrors(err);
        return false;
    });
}
float elapsed_event(BackendEvent start, BackendEvent end) {
    cuda_assert_primary_context(start.device.index);
    return on_device(start.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(start.device.index));
        float milliseconds = 0;
        cudaError_t err = cudaEventElapsedTime(
            &milliseconds,
            reinterpret_cast<cudaEvent_t>(start.handle),
            reinterpret_cast<cudaEvent_t>(end.handle));
        if (err == cudaErrorNotReady) {
            checkCudaErrors(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(end.handle)));
            err = cudaEventElapsedTime(
                &milliseconds,
                reinterpret_cast<cudaEvent_t>(start.handle),
                reinterpret_cast<cudaEvent_t>(end.handle));
        }
        checkCudaErrors(err);
        return milliseconds;
    });
}
void wait_event(BackendStream stream, BackendEvent event) {
    cuda_assert_primary_context(stream.device.index);
    BackendStream target = stream;
    if (!target.handle)
        target.handle = reinterpret_cast<void*>(cudaStreamPerThread);
    on_device_void(target.device.index, [&] {
        checkCudaErrors(ensure_cuda_device(target.device.index));
        LaunchErrorScope error_scope(target.device, true, reinterpret_cast<uintptr_t>(target.handle));
        checkCudaErrors(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(target.handle),
                                          reinterpret_cast<cudaEvent_t>(event.handle), 0));
    });
}
void host_callback(BackendStream stream, void (*callback)(void*), void* context) {
    on_device_void(stream.device.index, [&] {
        LaunchErrorScope error_scope(stream.device, true, reinterpret_cast<uintptr_t>(stream.handle));
        checkCudaErrors(cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream.handle), callback, context));
    });
}
vector<int> architectures() {
    vector<int> result;
    for (int device = 0; device < accelerator_count(); ++device) {
        cudaDeviceProp properties;
        checkCudaErrors(cudaGetDeviceProperties(&properties, device));
        result.push_back(properties.major * 10 + properties.minor);
    }
    return result;
}

auto copy_kind(Device dst, Device src) {
    if (src.backend == BackendId::Cpu) return cudaMemcpyHostToDevice;
    if (dst.backend == BackendId::Cpu) return cudaMemcpyDeviceToHost;
    if (src.index != dst.index) return cudaMemcpyDefault;
    return cudaMemcpyDeviceToDevice;
}
void copy_async(void* dst, Device target, const void* src, Device source, size_t size, BackendStream stream) {
    if (!size) return;
    cuda_assert_primary_context(stream.device.index);
    on_device_void(stream.device.index, [&] {
        LaunchErrorScope error_scope(stream.device, true, reinterpret_cast<uintptr_t>(stream.handle));
        record_active_launch(stream);
        checkCudaErrors(cudaMemcpyAsync(dst, src, size, copy_kind(target, source),
                                       reinterpret_cast<cudaStream_t>(stream.handle)));
    });
}
// Pinned staging for small device-to-host readbacks; see `copy`. A few
// slots, so that readbacks from several host threads need not wait for each
// other -- one that finds them all taken copies straight into its destination,
// as before. Allocated on first use as portable pinned memory (any device's
// context may copy into it) and kept for the life of the process.
struct ReadbackSlot {
    static constexpr size_t capacity = 16u << 10;
    static constexpr int count = 4;
    char* data = nullptr;
    explicit ReadbackSlot(size_t size) {
        static std::atomic<char*> buffers[count];
        static std::atomic<bool> taken[count];
        // No capture check: a readback cannot be recorded, with a slot or without.
        if (size > capacity) return;
        for (int i = 0; i < count; i++) {
            if (taken[i].exchange(true, std::memory_order_acquire)) continue;
            char* buffer = buffers[i].load(std::memory_order_relaxed);
            if (!buffer) {
                void* pinned = nullptr;
                if (cudaHostAlloc(&pinned, capacity, cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    taken[i].store(false, std::memory_order_release);
                    return;
                }
                buffer = static_cast<char*>(pinned);
                buffers[i].store(buffer, std::memory_order_relaxed);
            }
            data = buffer;
            release_ = &taken[i];
            return;
        }
    }
    ~ReadbackSlot() { if (release_) release_->store(false, std::memory_order_release); }
    explicit operator bool() const { return data != nullptr; }
    ReadbackSlot(const ReadbackSlot&) = delete;
    ReadbackSlot& operator=(const ReadbackSlot&) = delete;
private:
    std::atomic<bool>* release_ = nullptr;
};

#if defined(IS_CUDA) && !defined(IS_COREX)
bool copy_strided_from_dense(void* dst, const void* src, Device device,
                             const int64* shape, const int64* strides,
                             int rank, size_t item_size) {
    cuda_assert_primary_context(device.index);
    return on_device(device.index, [&] {
        auto stream = reinterpret_cast<cudaStream_t>(compute_stream(device.index));
        LaunchErrorScope error_scope(device, false,
                                    reinterpret_cast<uintptr_t>(stream));
        return cuda_copy_strided_from_dense(dst, src, shape, strides, rank, item_size, stream);
    });
}

bool copy_dense_from_strided(void* dst, const void* src, Device device,
                             const int64* shape, const int64* strides,
                             int rank, size_t item_size) {
    cuda_assert_primary_context(device.index);
    return on_device(device.index, [&] {
        auto stream = reinterpret_cast<cudaStream_t>(compute_stream(device.index));
        LaunchErrorScope error_scope(device, false,
                                    reinterpret_cast<uintptr_t>(stream));
        return cuda_copy_dense_from_strided(dst, src, shape, strides, rank, item_size, stream);
    });
}

bool indexed_storage_write_cuda_dispatch(void* dst, const void* src, Device device,
                                         size_t item_size,
                                         const IndexedStorageLayout& layout,
                                         IndexFault* fault) {
    cuda_assert_primary_context(device.index);
    return on_device(device.index, [&] {
        auto stream = reinterpret_cast<cudaStream_t>(compute_stream(device.index));
        LaunchErrorScope error_scope(device, false,
                                    reinterpret_cast<uintptr_t>(stream));
        return cuda_indexed_storage_write(dst, src, item_size, layout, fault, stream);
    });
}
#endif

void copy(void* dst, Device target, const void* src, Device source, size_t size, bool ordered) {
    if (!size) return;
    int device = target.backend == BackendId::Cpu ? source.index : target.index;
    cuda_assert_primary_context(device);
    on_device_void(device, [&] {
        if (ordered && source.backend != BackendId::Cpu && target.backend != BackendId::Cpu) {
            // Same-device ordered D2D copies already need compute-stream order:
            // routing them to the copy stream forces two event joins and a
            // cross-stream handoff with zero overlap opportunity. Keep peer
            // transfers on the copy stream.
            if (source.index == target.index) {
                copy_async(dst, target, src, source, size,
                           backend_stream(target, BackendStreamKind::Compute));
                return;
            }
            if (source.index != device) accelerator_peer(source.index, device);
            auto stream = backend_stream(target, BackendStreamKind::Copy);
            backend_side_stream_wait_default(BackendStreamKind::Copy, device, source.index);
            // Order the copy after prior destination compute work (e.g. an
            // earlier write to `dst` or same-stream SFRL block reuse).
            backend_side_stream_wait_default(BackendStreamKind::Copy, device, device);
            copy_async(dst, target, src, source, size, stream);
            backend_default_stream_wait_side(BackendStreamKind::Copy, device, device);
            if (source.index != device)
                backend_default_stream_wait_side(BackendStreamKind::Copy, device, source.index);
        } else if (ordered && source.backend == BackendId::Cpu) {
            // A host input, ordered against the compute stream rather than
            // blocking on it. The blocking form is pathologically slow for
            // small transfers on some drivers -- a 2 KB copy measures 2.3 ms
            // here against 1.5 us for the same bytes issued asynchronously,
            // and the cliff sits exactly at the 64 KB pageable staging
            // threshold. A caller that asks for `ordered` only needs the bytes
            // to land before the kernels that read them, which stream order
            // already gives.
            //
            // Pageable source memory is staged into the driver's own buffer
            // before cudaMemcpyAsync returns, so the caller may reuse it the
            // moment this call does. Pinned memory carries no such guarantee,
            // so that case still waits for the copy to drain.
            cudaPointerAttributes attr{};
            const auto query = cudaPointerGetAttributes(&attr, src);
            // An unregistered pointer is the ordinary case, not a failure;
            // older drivers report it as an error, so clear the sticky flag.
            if (query != cudaSuccess) cudaGetLastError();
            bool pageable = query != cudaSuccess
                || attr.type == cudaMemoryTypeUnregistered;
            // A small pinned source goes through a pageable bounce buffer
            // instead, which the driver stages before returning. Host Vars are
            // pinned whenever CUDA is in use, so this is every 0-d CPU operand
            // of a CUDA op -- `cuda_x / cpu_scalar`, a scheduler's
            // `alphas_cumprod[t] ** 0.5 * sample` -- and the wait below made
            // each one block the host until the GPU drained its queue: 54 ms
            // behind 20 queued 4096^2 matmuls, 2.35 ms twice per DDIM step.
            // Not while recording a graph: the node would read the bounce
            // buffer on every launch.
            const void* from = src;
            thread_local vector<char> bounce;
            if (!pageable && !capturing() && size <= (64u << 10)) {
                bounce.resize(std::max(bounce.size(), size));
                std::memcpy(bounce.data(), src, size);
                from = bounce.data();
                pageable = true;
            }
            auto active_stream = reinterpret_cast<cudaStream_t>(compute_stream(device));
            checkCudaErrors(cudaMemcpyAsync(dst, from, size, cudaMemcpyHostToDevice,
                                            active_stream));
            // Except while recording a graph, where a wait is illegal and the
            // copy becomes a node that reads `src` each time the graph runs;
            // the recording's owner keeps `src` alive and waits for the
            // previous launch before rewriting it (see `graph_wait`).
            if (!pageable && !capturing()) {
                LaunchErrorScope error_scope(
                    target, true, reinterpret_cast<uintptr_t>(active_stream));
                checkCudaErrors(cudaStreamSynchronize(active_stream));
            }
        } else if (target.backend == BackendId::Cpu && source.backend != BackendId::Cpu) {
            auto active_stream = reinterpret_cast<cudaStream_t>(compute_stream(device));
            LaunchErrorScope error_scope(
                source, true, reinterpret_cast<uintptr_t>(active_stream));
            // Readback waits for its producer stream, not the device. This
            // also serves data-dependent shape counts and scalar item(), some
            // seven thousand times per shape in a sort/unique-heavy loop.
            //
            // It used to record an event and wait for that, from when the copy
            // went to the legacy stream 0: synchronizing stream 0 itself would
            // also have waited for every other blocking stream. The per-thread
            // stream has no such implicit wait, so synchronizing it waits for
            // exactly what the event did -- the copy and everything queued
            // before it -- without creating, recording and destroying an event
            // on every readback.
            //
            // A small readback lands in a pinned slot and is copied out from
            // there. Into pageable memory the driver stages the bytes itself
            // and cudaMemcpyAsync returns only once they are there, so the
            // stream wait after it waits for nothing -- and the pair costs a
            // microsecond more than a pinned copy and its wait (4 bytes:
            // 5.4 us against 4.9; 16 KB: 7.6 against 7.0; beyond 64 KB the
            // extra host copy loses). Count readbacks for `nonzero`, `item()`
            // and a Var's truth value are this size, thousands per second in
            // a mask-driven loop.
            if (ReadbackSlot slot{size}) {
                checkCudaErrors(cudaMemcpyAsync(slot.data, src, size, cudaMemcpyDeviceToHost,
                                                active_stream));
                checkCudaErrors(cudaStreamSynchronize(active_stream));
                std::memcpy(dst, slot.data, size);
                return;
            }
            checkCudaErrors(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost,
                                            active_stream));
            checkCudaErrors(cudaStreamSynchronize(active_stream));
        } else if (target.backend != BackendId::Cpu && source.backend != BackendId::Cpu) {
            auto active_stream = reinterpret_cast<cudaStream_t>(compute_stream(device));
            if (target.index != source.index) {
                auto reject_peer_capture = [&](const char* side) {
                    // Never return normally without performing the copy:
                    // storage-migration callers commit/detach old storage on
                    // normal return and rely on exceptions for rollback.
                    if (graph_capture_active()) {
                        graph_capture_refuse(
                            "unordered cross-device CUDA copy cannot be captured into a CUDA graph",
                            false);
                    }
                    USER_CHECK(false)
                        << "Unordered cross-device CUDA copy is unsupported while "
                        << side << " stream is capturing a CUDA graph";
                };
                if (graph_capture_active()) {
                    reject_peer_capture("framework graph");
                }
                cudaStreamCaptureStatus dst_cap_status = cudaStreamCaptureStatusNone;
                checkCudaErrors(cudaStreamIsCapturing(active_stream, &dst_cap_status));
                if (dst_cap_status != cudaStreamCaptureStatusNone || capturing()) {
                    reject_peer_capture("destination");
                }
                struct ScopedPeerEvent {
                    int dev = -1;
                    cudaEvent_t ev = nullptr;
                    ~ScopedPeerEvent() {
                        if (!ev) return;
                        PrimaryCtxCleanupScope ctx_scope(dev);
                        if (ctx_scope.active) peekCudaErrorsAlways(cudaEventDestroy(ev));
                    }
                } src_done;
                // Establish source compute -> target compute ordering before
                // copying so unordered peer transfers (e.g. migration/swap)
                // never read unfinished source writes. Check source stream
                // capture state before recording so a capturing source stream
                // cannot pull `active_stream` into capture before sync.
                src_done.dev = source.index;
                on_device_void(source.index, [&] {
                    checkCudaErrors(ensure_cuda_device(source.index));
                    auto src_stream = reinterpret_cast<cudaStream_t>(compute_stream(source.index));
                    cudaStreamCaptureStatus src_cap_status = cudaStreamCaptureStatusNone;
                    checkCudaErrors(cudaStreamIsCapturing(src_stream, &src_cap_status));
                    if (src_cap_status != cudaStreamCaptureStatusNone) {
                        reject_peer_capture("source");
                    }
                    checkCudaErrors(cudaEventCreateWithFlags(&src_done.ev, cudaEventDisableTiming));
                    checkCudaErrors(cudaEventRecord(src_done.ev, src_stream));
                });
                checkCudaErrors(ensure_cuda_device(device));
                accelerator_peer(source.index, device);
                checkCudaErrors(cudaStreamWaitEvent(active_stream, src_done.ev, 0));
                checkCudaErrors(cudaMemcpyAsync(dst, src, size,
                                                copy_kind(target, source),
                                                active_stream));
                LaunchErrorScope error_scope(
                    target, true, reinterpret_cast<uintptr_t>(active_stream));
                checkCudaErrors(cudaStreamSynchronize(active_stream));
                return;
            }
            checkCudaErrors(cudaMemcpyAsync(dst, src, size,
                                            copy_kind(target, source),
                                            active_stream));
        } else if (capturing()) {
            // A blocking copy is impossible while the stream is being
            // recorded -- `cudaMemcpy` reports cudaErrorStreamCaptureImplicit
            // and poisons the capture. The copy that lands here during a
            // capture is an operator staging its own constants (every `x * 2`
            // builds an array op, and a kept graph re-executes it on every
            // run), so issuing it stream-ordered is both legal and what the
            // graph needs: the node reads the operator's host buffer on each
            // launch, and a kept graph holds that buffer for as long as it
            // holds the operator.
            checkCudaErrors(cudaMemcpyAsync(dst, src, size,
                                            copy_kind(target, source),
                                            cudaStreamPerThread));
        } else {
            checkCudaErrors(cudaMemcpy(dst, src, size, copy_kind(target, source)));
        }
    });
}

// Page-locked and mapped, so an indexing kernel can write it and the host can
// still read it after the kernel has trapped (index_bounds.h). Portable,
// because the faulting kernel may run on any device. Kept for the life of the
// process.
bool allocate_index_fault(IndexFault** host, IndexFault** device) {
    void* host_ptr = nullptr;
    auto error = cudaHostAlloc(&host_ptr, sizeof(IndexFault),
                               cudaHostAllocMapped | cudaHostAllocPortable);
    void* device_ptr = nullptr;
    if (error == cudaSuccess) {
        error = cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);
        if (error != cudaSuccess) cudaFreeHost(host_ptr);
    }
    if (error != cudaSuccess) {
        cudaGetLastError();
        LOGw << "Could not allocate the device index-fault record:"
            << cudaGetErrorString(error) >> "; indexing kernels will print an"
            << "out-of-range index to stdout instead of naming it in the error.";
        return false;
    }
    *host = static_cast<IndexFault*>(host_ptr);
    *device = static_cast<IndexFault*>(device_ptr);
    return true;
}
} // namespace

#if defined(IS_CUDA) && !defined(IS_COREX)
void cuda_fill_bytes(void* dst, Device device, int value, size_t size) {
    if (!size) return;
    cuda_assert_primary_context(device.index);
    // Callers like cuda_fast_zeros and VarHolder::try_fill_{zero,bool}_cuda
    // run on the Python thread without a full executor batch, while async
    // execution may have last used (or will next use) the worker thread's
    // per-thread compute stream. Order the memset across the handoff relay.
    const bool handoff = device.index >= 0 && device.index < 64;
    if (handoff) backend_compute_stream_acquire();
    on_device_void(device.index, [&] {
        auto stream = reinterpret_cast<cudaStream_t>(backend_stream(device, BackendStreamKind::Compute).handle);
        checkCudaErrors(cudaMemsetAsync(dst, value, size, stream));
    });
    if (handoff) backend_compute_stream_release(1ull << device.index);
}
#endif

BackendOps make_cuda_backend() {
    BackendOps ops;
    ops.id = BackendId::Cuda;
    ops.name = "cuda";
    ops.execution.supports_auto_flush = true;
    ops.execution.async_admits_grad = true;
    ops.device_count = accelerator_count;
    ops.current_device = accelerator_current;
    ops.set_device = accelerator_set;
    ops.caller_device = accelerator_caller_device;
    ops.restore_caller_device = accelerator_restore_caller_device;
    ops.allocator = accelerator_allocator_for;
    ops.copy = copy;
    ops.copy_async = copy_async;
#if defined(IS_CUDA) && !defined(IS_COREX)
    ops.copy_strided_from_dense = copy_strided_from_dense;
    ops.copy_dense_from_strided = copy_dense_from_strided;
    ops.indexed_storage_write = indexed_storage_write_cuda_dispatch;
#endif
    ops.synchronize = accelerator_sync;
    ops.stream = accelerator_backend_stream;
    ops.enable_peer = accelerator_peer;
    ops.memory_allocate = raw_allocate;
    ops.memory_free = raw_free;
    ops.memory_info = memory_info;
    ops.set_deterministic_algorithms = set_deterministic_algorithms;
    ops.get_deterministic_algorithms = get_deterministic_algorithms;
    ops.check_error = check_error;
    ops.compute_stream = compute_stream;
    ops.graph_capture_begin = graph_capture_begin;
    ops.graph_capture_end = graph_capture_end;
    ops.graph_launch = graph_launch;
    ops.graph_release = graph_release;
    ops.stream_create = create_stream;
    ops.stream_destroy = destroy_stream;
    ops.stream_synchronize = synchronize_stream;
    ops.stream_query = query_stream;
    ops.event_create = create_event;
    ops.event_destroy = destroy_event;
    ops.event_record = record_event;
    ops.event_synchronize = synchronize_event;
    ops.event_query = query_event;
    ops.event_elapsed = elapsed_event;
    ops.stream_wait_event = wait_event;
    ops.host_callback = host_callback;
    ops.architectures = architectures;
    ops.check_nan = cuda_backend_check_nan;
    set_device_index_fault_allocator(allocate_index_fault);
    return ops;
}
} // namespace jittor
