#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device_state.h"
#include "runtime/runtime.h"
#include "runtime/executor_entry.h"
#include "runtime/launch_diagnostics.h"
#include "mem/allocator.h"
#include <stdexcept>

namespace jittor {

BackendRegistry& backend_registry() {
    auto& registry = native_runtime().backends();
    // Descriptor construction does not query a driver or allocate a device.
    static const bool registered = [&] {
        BackendRegistry initial;
        initial.register_backend(make_cpu_backend());
        initial.register_backend(make_accelerator_backend());
        registry = move(initial);
        return true;
    }();
    (void)registered;
    return registry;
}

BackendId accelerator_backend_id() {
#if defined(IS_ACL)
    return BackendId::Acl;
#elif defined(IS_ROCM)
    return BackendId::Rocm;
#elif defined(IS_COREX)
    return BackendId::Corex;
#else
    return BackendId::Cuda;
#endif
}

const BackendOps& backend_ops(BackendId id) {
    // The runtime publishes both tables once. Its std::map keeps references
    // stable across further registrations. Keep the tables by reference so
    // in-place changes to callbacks remain visible on every dispatch.
    if (id == BackendId::Cpu) {
        static const auto& cpu = backend_registry().get(BackendId::Cpu);
        return cpu;
    }
    if (id == accelerator_backend_id()) {
        static const auto& accelerator = backend_registry().get(id);
        return accelerator;
    }
    return backend_registry().get(id);
}

Device allocation_device(const Allocator* allocator) {
    if (!allocator || !allocator->is_cuda()) return {BackendId::Cpu, 0};
    int index = allocator->device();
    USER_CHECK(index >= 0) << "Accelerator allocator must identify its device";
    return {accelerator_backend_id(), index};
}

Allocator* backend_raw_allocator(Device device, BackendMemoryKind kind) {
    const auto& backend = backend_ops(device.backend);
    USER_CHECK(device.index >= 0 && device.index < backend.device_count())
        << "Invalid device index for backend" << backend.name << device.index;
    auto* allocator = backend.allocator(device.index, kind);
    USER_CHECK(allocator) << "Backend returned no allocator:" << backend.name;
    return allocator;
}

static BackendId copy_backend(Device dst, Device src) {
    if (dst.backend == BackendId::Cpu) return src.backend;
    USER_CHECK(src.backend == BackendId::Cpu || src.backend == dst.backend)
        << "Copy between different accelerator backends is unsupported";
    return dst.backend;
}

void backend_copy(void* dst, Device dst_device, const void* src,
                  Device src_device, size_t size, bool ordered) {
    if (!size) return;
    USER_CHECK(dst && src) << "Backend copy requires non-null storage";
    const auto id = copy_backend(dst_device, src_device);
    const auto copy = backend_ops(id).copy;
    if (id == BackendId::Cpu) {
        copy(dst, dst_device, src, src_device, size, ordered);
    } else {
        // All blocking accelerator transfers share this boundary, including
        // alias-group and delayed-free migration. Pool bookkeeping remains
        // outside; callers must own the executor before the GIL can drop.
        DeviceWaitScope wait;
        copy(dst, dst_device, src, src_device, size, ordered);
    }
}

void backend_copy_async(void* dst, Device dst_device, const void* src,
                        Device src_device, size_t size, BackendStream stream) {
    if (!size) return;
    USER_CHECK(dst && src) << "Backend copy requires non-null storage";
    BackendId id = copy_backend(dst_device, src_device);
    USER_CHECK(stream.device.backend == id) << "Copy stream belongs to another backend";
    backend_ops(id).copy_async(dst, dst_device, src, src_device, size, stream);
}

bool backend_copy_strided_from_dense(void* dst, const void* src, Device device,
                                    const vector<int64>& shape,
                                    const vector<int64>& strides, size_t item_size) {
    const auto copy = backend_ops(device.backend).copy_strided_from_dense;
    if (!copy) return false;
    USER_CHECK(shape.size() == strides.size() && item_size)
        << "Invalid strided storage copy descriptor";
    return copy(dst, src, device, shape.data(), strides.data(), int(shape.size()), item_size);
}

bool backend_copy_dense_from_strided(void* dst, const void* src, Device device,
                                     const int64* shape, const int64* strides,
                                     int rank, size_t item_size) {
    const auto copy = backend_ops(device.backend).copy_dense_from_strided;
    if (!copy) return false;
    USER_CHECK(rank >= 0 && item_size && (rank == 0 || (shape && strides)))
        << "Invalid strided storage copy descriptor";
    return copy(dst, src, device, shape, strides, rank, item_size);
}

bool backend_indexed_storage_write(void* dst, const void* src, Device device,
                                   size_t item_size,
                                   const IndexedStorageLayout& layout,
                                   IndexFault* fault) {
    const auto writer = backend_ops(device.backend).indexed_storage_write;
    if (!writer) return false;
    USER_CHECK(item_size) << "Invalid indexed storage write descriptor";
    return writer(dst, src, device, item_size, layout, fault);
}

void backend_synchronize(Device device) {
    USER_CHECK(device.index >= 0 && device.index < 64) << "Invalid synchronization device";
    backend_ops(device.backend).synchronize(1ull << device.index);
}

BackendStream backend_stream(Device device, BackendStreamKind kind) {
    BackendStream stream{device, backend_ops(device.backend).stream(device.index, kind)};
    if (kind != BackendStreamKind::Compute) record_active_launch(stream);
    return stream;
}

BackendEvent backend_event(Device device, bool timing) {
    return {device, backend_ops(device.backend).event_create(device.index, timing)};
}

// -- graph capture ---------------------------------------------------------
// All four answer for the accelerator's current device. They are deliberately
// total: a backend with no capture support, or no accelerator at all, gets a
// false/nullptr rather than an error, because the caller's fallback (launch
// the kernels one by one, as always) is always available and always correct.
void backend_set_deterministic_algorithms(bool enabled) {
    const auto& backend = backend_ops(accelerator_backend_id());
    if (!backend.set_deterministic_algorithms || !backend.get_deterministic_algorithms)
        throw std::runtime_error("Backend does not support deterministic algorithm policy");
    backend.set_deterministic_algorithms(enabled);
    // Read it back: the option is the runtime's, not a flag kept here, and a
    // setter that reported success without taking effect would leave the
    // caller believing it had determinism it does not have.
    if (backend.get_deterministic_algorithms() != enabled)
        throw std::runtime_error("Backend deterministic algorithm policy readback mismatch");
}

bool backend_get_deterministic_algorithms() {
    const auto& backend = backend_ops(accelerator_backend_id());
    if (!backend.get_deterministic_algorithms)
        throw std::runtime_error("Backend does not support deterministic algorithm policy");
    return backend.get_deterministic_algorithms();
}

bool backend_deterministic_algorithms_enabled() {
    if (!runtime_device_state().use_cuda) return false;
    const auto& backend = backend_ops(accelerator_backend_id());
    if (!backend.get_deterministic_algorithms) return false;
    if (backend.device_count && backend.device_count() <= 0) return false;
    return backend.get_deterministic_algorithms();
}

static const BackendOps* graph_backend() {
    const auto id = accelerator_backend_id();
    if (id == BackendId::Cpu) return nullptr;
    const auto& ops = backend_ops(id);
    return ops.graph_capture_begin ? &ops : nullptr;
}

bool backend_graph_supported() { return graph_backend() != nullptr; }

bool backend_graph_capture_begin() {
    const auto* ops = graph_backend();
    if (!ops) return false;
    return ops->graph_capture_begin(ops->current_device());
}

void* backend_graph_capture_end() {
    const auto* ops = graph_backend();
    if (!ops) return nullptr;
    return ops->graph_capture_end(ops->current_device());
}

void backend_graph_launch(void* graph) {
    const auto* ops = graph_backend();
    if (!ops || !graph) return;
    const int device = ops->current_device();
    // Ensure standalone graph launches on PTDS are ordered against any active
    // user stream (no-op when caller already opened an outer PTDS relay scope).
    LegacyPerThreadStreamRelayScope ptds_relay(device);
    ops->graph_launch(graph, device);
    if (device >= 0 && device < 64)
        backend_compute_stream_release(1ull << device);
    ptds_relay.finish();
}

void backend_graph_release(void* graph) {
    const auto* ops = graph_backend();
    if (!ops || !graph) return;
    ops->graph_release(graph, ops->current_device());
}

const char* backend_name(BackendId id) {
    switch (id) {
    case BackendId::Cpu: return "cpu";
    case BackendId::Cuda: return "cuda";
    case BackendId::Acl: return "acl";
    case BackendId::Rocm: return "rocm";
    case BackendId::Corex: return "corex";
    }
    USER_CHECK(false) << "Unknown backend id" << uint32(id);
    return "unknown";
}

vector<string> registered_backends() { return backend_registry().names(); }

vector<string> known_backends() {
    // Listed rather than iterated: a new BackendId must be added here to be
    // covered, and backend_name() rejects an id it does not spell, so a
    // backend cannot join the enum and stay out of the contract matrix.
    static const BackendId ids[] = {BackendId::Cpu, BackendId::Cuda,
                                    BackendId::Acl, BackendId::Rocm,
                                    BackendId::Corex};
    vector<string> result;
    result.reserve(sizeof(ids) / sizeof(ids[0]));
    for (auto id : ids) result.emplace_back(backend_name(id));
    return result;
}

int backend_device_count(const string& name) {
    return backend_registry().get(name).device_count();
}

string backend_device_name(const string& name) {
    const auto& ops = backend_registry().get(name);
    if (!ops.device_name) return "";
    const char* value = ops.device_name(ops.current_device());
    return value ? value : "";
}

void initialize_backend_operators() {
    auto callback = backend_ops(accelerator_backend_id()).register_operators;
    if (callback) callback();
}

} // namespace jittor
