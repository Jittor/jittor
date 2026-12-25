#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device_state.h"
#include "runtime/graph_capture.h"
#include "mem/mem_info.h"
#include "hip/hip_runtime.h"
#include <cstdlib>
#include <stdexcept>

namespace jittor {
EXTERN_LIB bool no_device_error_when_free;
namespace {
void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        throw std::runtime_error(string(operation) + ": " + hipGetErrorString(status));
}
int device_count() {
    auto& count = runtime_device_state().device_count;
    if (count == -1) hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    return count;
}
// HIP device bindings are thread-local; the runtime device is shared.
thread_local int bound_device = -1;
int active_device() {
    auto& state = runtime_device_state();
    if (state.current_device < 0) {
        if (device_count() <= 0) return -1;
        hip_check(hipGetDevice(&state.current_device), "hipGetDevice");
        state.device_id = state.current_device;
        bound_device = state.current_device;
    }
    if (bound_device != state.current_device) {
        hip_check(hipSetDevice(state.current_device), "hipSetDevice");
        bound_device = state.current_device;
        for (auto hook : state.switch_hooks) hook(state.current_device);
    }
    return state.current_device;
}
void set_device(int device) {
    USER_INDEX_CHECK(device >= 0 && device < device_count())
        << "Invalid ROCm device index " >> device << "(available device count: " >> device_count() >> ").";
    if (device == active_device()) return;
    hip_check(hipSetDevice(device), "hipSetDevice");
    auto& state = runtime_device_state();
    state.current_device = state.device_id = device;
    bound_device = device;
    for (auto hook : state.switch_hooks) hook(device);
}
int caller_device() {
    int device = -1;
    hip_check(hipGetDevice(&device), "hipGetDevice");
    return device;
}
void restore_caller_device(int device) {
    hip_check(hipSetDevice(device), "hipSetDevice");
    bound_device = -1;
}
template<class F> auto on_device(int device, F&& f) -> decltype(f()) {
    int previous = active_device();
    try {
        if (device != previous) set_device(device);
        auto result = f();
        if (previous >= 0 && previous != active_device()) set_device(previous);
        return result;
    } catch (...) {
        try { if (previous >= 0 && previous != active_device()) set_device(previous); }
        catch (...) { LOGe << "Could not restore ROCm device after failure"; }
        throw;
    }
}
template<class F> void on_device_void(int device, F&& f) { on_device(device, [&] { f(); return 0; }); }
void synchronize(uint64 devices) {
    if (!devices) { hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize"); return; }
    int previous = active_device();
    try {
        for (int device = 0; device < 64; ++device) if (devices & (1ull << device)) {
            if (device != active_device()) set_device(device);
            hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
        }
    } catch (...) {
        try { if (previous >= 0 && previous != active_device()) set_device(previous); }
        catch (...) { LOGe << "Could not restore ROCm device after synchronization failure"; }
        throw;
    }
    if (previous >= 0 && previous != active_device()) set_device(previous);
}
void enable_peer(int from, int to) {
    int can = 0;
    if (from == to || hipDeviceCanAccessPeer(&can, to, from) != hipSuccess || !can) return;
    on_device_void(to, [&] {
        auto status = hipDeviceEnablePeerAccess(from, 0);
        if (status != hipSuccess && status != hipErrorPeerAccessAlreadyEnabled)
            throw std::runtime_error("hipDeviceEnablePeerAccess failed");
        hipGetLastError();
    });
}
void* allocate(int device, BackendMemoryKind kind, size_t size) {
    if (!size) return nullptr;
    return on_device(device, [&]() -> void* {
        void* result = nullptr;
        hipError_t status = hipSuccess;
        const char* op_name = "hipMalloc";
        if (kind == BackendMemoryKind::Pinned) {
            op_name = "hipHostMalloc";
            status = hipHostMalloc(&result, size);
        } else if (kind == BackendMemoryKind::Managed) {
            op_name = "hipMallocManaged";
            status = hipMallocManaged(&result, size);
        } else {
            status = hipMalloc(&result, size);
        }
        if (status == hipErrorMemoryAllocation) {
            hipGetLastError();
            size_t device_free = 0, device_total = 0;
            auto info = hipMemGetInfo(&device_free, &device_total);
            if (info != hipSuccess) hipGetLastError();
            string advice = info == hipSuccess && size > device_total
                ? "This one allocation is larger than the whole device, "
                  "so freeing memory will not help; check the shape of "
                  "the operator that requested it."
                : "Another process may be holding the device; reduce the "
                  "batch size, or set auto_flush_ops=0 to let the whole "
                  "graph be scheduled at once, which frees intermediates "
                  "earlier.";
            throw DeviceOutOfMemoryError(
                device_out_of_memory_message(
                    device, size, info == hipSuccess ? (int64)device_free : -1,
                    info == hipSuccess ? (int64)device_total : -1, -1,
                    "ROCm", "GPU") +
                " " + advice);
        }
        hip_check(status, op_name);
        return result;
    });
}
void release(int device, BackendMemoryKind kind, void* ptr) {
    if (!ptr || no_device_error_when_free) return;
    on_device_void(device, [&] { hip_check(kind == BackendMemoryKind::Pinned ? hipHostFree(ptr) : hipFree(ptr), "hipFree"); });
}
void memory_info(int device, size_t& free, size_t& total) {
    on_device_void(device, [&] { hip_check(hipMemGetInfo(&free, &total), "hipMemGetInfo"); });
}
void check_error() { hip_check(hipGetLastError(), "hipGetLastError"); }
// Use the per-thread default stream so every kernel launch (compiled with
// -fgpu-default-stream=per-thread), copy, and library handle stays on one
// stream that HIP stream capture can record without legacy stream 0 conflicts.
void* compute_stream(int device) {
    CHECK(device >= 0 && device < device_count());
    return reinterpret_cast<void*>(hipStreamPerThread);
}
bool capturing() {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(hipStreamPerThread, &status) != hipSuccess) {
        hipGetLastError();
        return false;
    }
    return status != hipStreamCaptureStatusNone;
}
bool graph_capture_begin(int device) {
    return on_device(device, [&]() -> bool {
        hipGetLastError();
        const auto status = hipStreamBeginCapture(hipStreamPerThread,
                                                  hipStreamCaptureModeRelaxed);
        if (status != hipSuccess) {
            hipGetLastError();
            LOGvv << "ROCm graph capture could not start:" << hipGetErrorString(status);
            return false;
        }
        return true;
    });
}
void* graph_capture_end(int device) {
    return on_device(device, [&]() -> void* {
        hipGraph_t graph = nullptr;
        auto status = hipStreamEndCapture(hipStreamPerThread, &graph);
        if (status != hipSuccess || !graph) {
            hipGetLastError();
            string reason = string("ROCm graph capture failed: ") + hipGetErrorString(status);
            if (status == hipErrorStreamCaptureUnsupported
                    || status == hipErrorStreamCaptureInvalidated
                    || status == hipErrorStreamCaptureImplicit
                    || status == hipErrorStreamCaptureIsolation
                    || status == hipErrorStreamCaptureUnjoined) {
                reason += " (likely caused by a host sync such as .item()/.numpy()/.sync(), "
                          "a synchronous allocation, or work on an untracked stream during capture)";
            }
            graph_capture_refuse(reason, false);
            LOGvv << "ROCm graph capture did not close:" << hipGetErrorString(status);
            return nullptr;
        }
        size_t nodes = 0;
        if (hipGraphGetNodes(graph, nullptr, &nodes) != hipSuccess || !nodes) {
            hipGetLastError();
            hipGraphDestroy(graph);
            LOGvv << "ROCm graph capture recorded no work";
            return nullptr;
        }
        LOGvv << "ROCm graph captured" << nodes << "nodes";
        hipGraphExec_t exec = nullptr;
        status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        hipGraphDestroy(graph);
        if (status != hipSuccess || !exec) {
            hipGetLastError();
            LOGvv << "ROCm graph would not instantiate:" << hipGetErrorString(status);
            return nullptr;
        }
        return reinterpret_cast<void*>(exec);
    });
}
void graph_launch(void* graph, int device) {
    on_device_void(device, [&] {
        hip_check(hipGraphLaunch(
            reinterpret_cast<hipGraphExec_t>(graph), hipStreamPerThread), "hipGraphLaunch");
    });
}
void graph_release(void* graph, int device) {
    on_device_void(device, [&] {
        const auto status = hipGraphExecDestroy(
            reinterpret_cast<hipGraphExec_t>(graph));
        if (status != hipSuccess)
            LOGe << "ROCm graph release failed:" << hipGetErrorString(status);
    });
}
hipStream_t resolve_stream(BackendStream stream) {
    return stream.handle ? static_cast<hipStream_t>(stream.handle) : hipStreamPerThread;
}
bool query_result(hipError_t status, const char* operation) {
    if (status == hipErrorNotReady) {
        // Prior to ROCm 7.0, hipStreamQuery/hipEventQuery returning
        // hipErrorNotReady could also leave hipErrorNotReady in the thread's
        // last-error slot; clear only that benign status without hiding an
        // unrelated sticky runtime error.
        if (hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
        return false;
    }
    hip_check(status, operation);
    return true;
}
void* create_stream(int device, bool nonblocking) {
    return on_device(device, [&]() -> void* { hipStream_t stream; hip_check(hipStreamCreateWithFlags(&stream, nonblocking ? hipStreamNonBlocking : hipStreamDefault), "hipStreamCreate"); return stream; });
}
void destroy_stream(BackendStream stream) { on_device_void(stream.device.index, [&] { hip_check(hipStreamDestroy((hipStream_t)stream.handle), "hipStreamDestroy"); }); }
void synchronize_stream(BackendStream stream) { on_device_void(stream.device.index, [&] { hip_check(hipStreamSynchronize(resolve_stream(stream)), "hipStreamSynchronize"); }); }
bool query_stream(BackendStream stream) {
    return on_device(stream.device.index, [&] {
        return query_result(hipStreamQuery(resolve_stream(stream)), "hipStreamQuery");
    });
}
void* create_event(int device, bool timing) {
    return on_device(device, [&]() -> void* { hipEvent_t event; hip_check(hipEventCreateWithFlags(&event, timing ? hipEventDefault : hipEventDisableTiming), "hipEventCreate"); return event; });
}
void destroy_event(BackendEvent event) { on_device_void(event.device.index, [&] { hip_check(hipEventDestroy((hipEvent_t)event.handle), "hipEventDestroy"); }); }
void record_event(BackendEvent event, BackendStream stream) { CHECK(event.device.index == stream.device.index); on_device_void(stream.device.index, [&] { hip_check(hipEventRecord((hipEvent_t)event.handle, resolve_stream(stream)), "hipEventRecord"); }); }
void synchronize_event(BackendEvent event) { on_device_void(event.device.index, [&] { hip_check(hipEventSynchronize((hipEvent_t)event.handle), "hipEventSynchronize"); }); }
bool query_event(BackendEvent event) {
    return on_device(event.device.index, [&] {
        return query_result(hipEventQuery(static_cast<hipEvent_t>(event.handle)), "hipEventQuery");
    });
}
float elapsed_event(BackendEvent start, BackendEvent end) { return on_device(start.device.index, [&] { float ms = 0; hip_check(hipEventElapsedTime(&ms, (hipEvent_t)start.handle, (hipEvent_t)end.handle), "hipEventElapsedTime"); return ms; }); }
void wait_event(BackendStream stream, BackendEvent event) { on_device_void(stream.device.index, [&] { hip_check(hipStreamWaitEvent(resolve_stream(stream), (hipEvent_t)event.handle, 0), "hipStreamWaitEvent"); }); }
void host_callback(BackendStream stream, void (*callback)(void*), void* context) { on_device_void(stream.device.index, [&] { hip_check(hipLaunchHostFunc(resolve_stream(stream), callback, context), "hipLaunchHostFunc"); }); }
vector<int> architectures() {
    vector<int> result;
    for (int device = 0; device < device_count(); ++device) {
        hipDeviceProp_t prop;
        hip_check(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
        // Keep the numeric part of names such as gfx90a for the existing
        // architecture cache key; the suffix is handled by HIP itself.
        result.push_back(atoi(prop.gcnArchName + 3));
    }
    return result;
}
hipMemcpyKind copy_kind(Device dst, Device src) {
    if (src.backend == BackendId::Cpu) return hipMemcpyHostToDevice;
    if (dst.backend == BackendId::Cpu) return hipMemcpyDeviceToHost;
    return hipMemcpyDeviceToDevice;
}
void copy_async(void* dst, Device target, const void* src, Device source, size_t size, BackendStream stream) { if (size) on_device_void(stream.device.index, [&] { hip_check(hipMemcpyAsync(dst, src, size, copy_kind(target, source), resolve_stream(stream)), "hipMemcpyAsync"); }); }
void copy(void* dst, Device target, const void* src, Device source, size_t size, bool ordered) {
    if (!size) return;
    if (graph_capture_active() && target.backend == BackendId::Cpu && source.backend != BackendId::Cpu) {
        constexpr auto reason = "ROCm D2H copy during graph capture";
        graph_capture_refuse(reason, false);
        // A synchronous caller must not consume a buffer we did not fill.
        USER_CHECK(false) << reason;
    }
    if (graph_capture_active() && source.backend == BackendId::Cpu && target.backend != BackendId::Cpu) {
        constexpr auto reason = "ROCm H2D copy during graph capture";
        graph_capture_refuse(reason, false);
        // Transient host staging buffers may be freed as soon as copy() returns.
        USER_CHECK(false) << reason;
    }
    int device = target.backend == BackendId::Cpu ? source.index : target.index;
    on_device_void(device, [&] {
        if (capturing() && (target.backend == BackendId::Cpu || source.backend == BackendId::Cpu)) {
            const auto* reason = target.backend == BackendId::Cpu
                ? "ROCm D2H copy during graph capture"
                : "ROCm H2D copy during graph capture";
            graph_capture_refuse(reason, false);
            USER_CHECK(false) << reason;
        }
        if (ordered && source.backend != BackendId::Cpu && target.backend != BackendId::Cpu) {
            if (source.index == target.index) {
                copy_async(dst, target, src, source, size,
                           backend_stream(target, BackendStreamKind::Compute));
                return;
            }
            if (source.index != device) enable_peer(source.index, device);
            auto stream = backend_stream(target, BackendStreamKind::Copy);
            backend_side_stream_wait_default(BackendStreamKind::Copy, device, device);
            backend_side_stream_wait_default(BackendStreamKind::Copy, device, source.index);
            copy_async(dst, target, src, source, size, stream);
            backend_default_stream_wait_side(BackendStreamKind::Copy, device, device);
            if (source.index != device)
                backend_default_stream_wait_side(BackendStreamKind::Copy, device, source.index);
        } else if (target.backend == BackendId::Cpu && source.backend != BackendId::Cpu) {
            hip_check(hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToHost,
                                     hipStreamPerThread), "hipMemcpyAsync D2H");
            hip_check(hipStreamSynchronize(hipStreamPerThread), "hipStreamSynchronize D2H");
        } else if (target.backend != BackendId::Cpu && source.backend != BackendId::Cpu) {
            hip_check(hipMemcpyAsync(dst, src, size, copy_kind(target, source),
                                     hipStreamPerThread), "hipMemcpyAsync D2D");
            if (!capturing() && target.index != source.index)
                hip_check(hipStreamSynchronize(hipStreamPerThread), "hipStreamSynchronize D2D");
        } else {
            hip_check(hipMemcpyAsync(dst, src, size, copy_kind(target, source),
                                     hipStreamPerThread), "hipMemcpyAsync H2D");
            hip_check(hipStreamSynchronize(hipStreamPerThread), "hipStreamSynchronize H2D");
        }
    });
}
}

EXTERN_LIB void rocm_fill_bytes(void* dst, Device device, int value, size_t size) {
    const auto stream = backend_stream(device, BackendStreamKind::Compute);
    on_device_void(device.index, [&] {
        hip_check(hipMemsetAsync(dst, value, size, static_cast<hipStream_t>(stream.handle)),
                  "hipMemsetAsync");
    });
}

BackendOps make_rocm_backend() {
    BackendOps ops; ops.id = BackendId::Rocm; ops.name = "rocm"; ops.execution.supports_auto_flush = true;
    ops.execution.async_requires_strict_fallback = true;
    // The wave64 generated path is valid only on homogeneous wave64 devices.
    // Do not require a device for CPU-only use of a ROCm build.
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess && count > 0) {
        ops.execution.warp_shuffle_width = 64;
        for (int device = 0; device < count; ++device) {
            int width = 0;
            if (hipDeviceGetAttribute(&width, hipDeviceAttributeWarpSize, device) != hipSuccess || width != 64) {
                ops.execution.warp_shuffle_width = 0;
                break;
            }
        }
    } else {
        ops.execution.warp_shuffle_width = 0;
    }
    ops.caller_device = caller_device; ops.restore_caller_device = restore_caller_device;
    ops.device_count = device_count; ops.current_device = active_device; ops.set_device = set_device; ops.allocator = accelerator_allocator_for;
    ops.copy = copy; ops.copy_async = copy_async; ops.synchronize = synchronize; ops.stream = accelerator_backend_stream; ops.enable_peer = enable_peer;
    ops.memory_allocate = allocate; ops.memory_free = release; ops.memory_info = memory_info; ops.check_error = check_error; ops.compute_stream = compute_stream;
    ops.graph_capture_begin = graph_capture_begin; ops.graph_capture_end = graph_capture_end; ops.graph_launch = graph_launch; ops.graph_release = graph_release;
    ops.stream_create = create_stream; ops.stream_destroy = destroy_stream; ops.stream_synchronize = synchronize_stream; ops.stream_query = query_stream;
    ops.event_create = create_event; ops.event_destroy = destroy_event; ops.event_record = record_event; ops.event_synchronize = synchronize_event;
    ops.event_query = query_event; ops.event_elapsed = elapsed_event;
    ops.stream_wait_event = wait_event; ops.host_callback = host_callback; return ops;
}
} // namespace jittor
