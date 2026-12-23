#include "acl_foreach_coefficients.h"
#include "acl_runtime.h"
#include "runtime/public_streams.h"

#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <vector>

namespace jittor {
namespace {

// Uploading a coefficient has two ordering constraints and they pull opposite
// ways. The write has to be stream-ordered, or a kernel still queued behind us
// reads the next launch's value instead of its own; that rules out the
// blocking `aclrtMemcpy`, which runs on its own stream. And the host bytes an
// async copy reads have to stay put until the copy engine reaches them, which
// rules out reusing one host slot per launch.
//
// A ring settles both. Within one lap no slot is written twice, so no pending
// copy can have its source overwritten; the lap that wraps drains the stream
// first, which retires every copy issued in the lap before it. With this many
// slots and a handful of coefficients per optimizer step, that drain lands
// roughly once per hundred steps on a stream the executor is already
// synchronising for its own reasons.
const int coefficient_slots = 512;

struct CoefficientRing {
    void* device = nullptr;
    float* host = nullptr;
    aclrtStream stream = nullptr;
    std::shared_ptr<void> stream_owner;
    // The first reservation wraps. Draining a stream that has never carried one
    // of these copies costs nothing and keeps the wrap path on one branch.
    int cursor = coefficient_slots;

    void* slot(int index) const {
        return static_cast<char*>(device) + size_t(index) * sizeof(float);
    }
};

struct RetiredCoefficientRing {
    int device_id = 0;
    void* device = nullptr;
    float* host = nullptr;
    std::shared_ptr<void> stream_owner;
};

struct DeviceRestoreGuard {
    int32_t previous = 0;
    bool active = false;
    const char* context = nullptr;

    explicit DeviceRestoreGuard(const char* ctx) : context(ctx) {
        const auto status = aclrtGetDevice(&previous);
        if (status == ACL_SUCCESS) {
            active = true;
        } else {
            std::fprintf(stderr,
                         "ACL foreach coefficient %s: cannot query current device (%d)\n",
                         context, static_cast<int>(status));
        }
    }

    ~DeviceRestoreGuard() {
        if (!active) return;
        const auto status = aclrtSetDevice(previous);
        if (status != ACL_SUCCESS) {
            std::fprintf(stderr,
                         "ACL foreach coefficient %s: cannot restore device %d (%d)\n",
                         context, previous, static_cast<int>(status));
        }
    }
};

std::mutex& ring_mutex() {
    static std::mutex* mu = new std::mutex();
    return *mu;
}

std::vector<RetiredCoefficientRing>& retired_rings() {
    static std::vector<RetiredCoefficientRing>* retired = new std::vector<RetiredCoefficientRing>();
    return *retired;
}

std::atomic<size_t> g_retired_rings_count{0};

std::map<int, CoefficientRing>*& ring_state() {
    // The backend drains these before it destroys CANN's resources.
    static std::map<int, CoefficientRing>* state = nullptr;
    return state;
}

std::map<int, CoefficientRing>& rings() {
    auto*& state = ring_state();
    if (!state)
        state = new std::map<int, CoefficientRing>();
    return *state;
}

void drain(aclrtStream stream) {
    if (!stream)
        return;
    const auto status = aclrtSynchronizeStream(stream);
    if (status != ACL_SUCCESS)
        LOGf << "ACL foreach coefficient drain failed, return code" << status;
}

void release_ring(CoefficientRing& ring) {
    const CoefficientRing previous = ring;
    ring = CoefficientRing();
    if (previous.device) {
        const auto sync_status = aclrtSynchronizeDevice();
        if (sync_status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient drain failed, return code" << sync_status;
        const auto status = aclrtFree(previous.device);
        if (status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient device release failed, return code" << status;
    }
    if (previous.host) {
        const auto status = aclrtFreeHost(previous.host);
        if (status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient host release failed, return code" << status;
    }
}

void release_retired_entry(const RetiredCoefficientRing& entry) {
    if (entry.device) {
        // Synchronize the selected device rather than a cached stream handle,
        // which may have been destroyed while this ring sat retired.
        const auto sync_status = aclrtSynchronizeDevice();
        if (sync_status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient retired drain failed, return code" << sync_status;
        const auto status = aclrtFree(entry.device);
        if (status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient device release failed, return code" << status;
    }
    if (entry.host) {
        const auto status = aclrtFreeHost(entry.host);
        if (status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient host release failed, return code" << status;
    }
}

void allocate_ring(CoefficientRing& ring) {
    const size_t bytes = size_t(coefficient_slots) * sizeof(float);
    void* device = nullptr;
    auto status = aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != ACL_SUCCESS)
        LOGf << "ACL foreach coefficient device allocation failed, return code" << status;
    void* host = nullptr;
    status = aclrtMallocHost(&host, bytes);
    if (status != ACL_SUCCESS) {
        aclrtFree(device);
        LOGf << "ACL foreach coefficient host allocation failed, return code" << status;
    }
    ring.device = device;
    ring.host = static_cast<float*>(host);
}

} // namespace

void acl_stage_foreach_coefficients(const float* values, int count,
                                    aclTensor** tensors) {
    if (count <= 0)
        return;
    if (count > coefficient_slots)
        LOGf << "ACL foreach coefficient staging asked for" << count
             << "coefficients, the ring holds" << coefficient_slots;
    std::lock_guard<std::mutex> lock(ring_mutex());
    const int device_id = acl_runtime_current_device();
    auto& ring = rings()[device_id];
    const aclrtStream stream = acl_current_stream();
    if (!ring.device) {
        allocate_ring(ring);
        ring.stream = stream;
        ring.cursor = 0;
    } else if (ring.stream != stream || ring.cursor + count > coefficient_slots) {
        if (acl_live_graphs() > 0) {
            // Kept, and nothing waited on: the stream may be the one recording
            // and live recorded graphs replay H2D copies from these addresses.
            retired_rings().push_back({device_id, ring.device, ring.host, ring.stream_owner});
            g_retired_rings_count.store(retired_rings().size(), std::memory_order_release);
            ring.device = nullptr;
            ring.host = nullptr;
            allocate_ring(ring);
            ring.stream = stream;
            ring.cursor = 0;
        } else {
            // A different stream cannot be ordered against copies in flight on
            // the old one (whose handle may already have been destroyed); a wrap
            // on the current stream only needs that stream drained.
            if (ring.stream != stream) {
                const auto sync_status = aclrtSynchronizeDevice();
                if (sync_status != ACL_SUCCESS)
                    LOGf << "ACL foreach coefficient drain failed, return code" << sync_status;
            } else {
                drain(stream);
            }
            ring.stream = stream;
            ring.cursor = 0;
        }
    }
    // Preserve the active stream until its pending copies (or recorded
    // graphs retaining a retired ring) can no longer refer to its slots.
    ring.stream_owner = public_stream_resource_lease({{BackendId::Acl, device_id}, stream});
    const int base = ring.cursor;
    ring.cursor += count;
    for (int index = 0; index < count; ++index)
        ring.host[base + index] = values[index];
    const size_t bytes = size_t(count) * sizeof(float);
    const auto status = aclrtMemcpyAsync(ring.slot(base), bytes,
                                         ring.host + base, bytes,
                                         ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (status != ACL_SUCCESS)
        LOGf << "ACL foreach coefficient upload failed, return code" << status;
    static const int64_t one = 1;
    for (int index = 0; index < count; ++index) {
        tensors[index] = aclCreateTensor(
            &one, 1, ACL_FLOAT, &one, 0, ACL_FORMAT_ND, &one, 1,
            ring.slot(base + index));
        if (!tensors[index])
            LOGf << "ACL foreach coefficient tensor creation failed at index" << index;
    }
}

void acl_foreach_coefficients_release_retired() {
    if (g_retired_rings_count.load(std::memory_order_acquire) == 0)
        return;
    std::vector<RetiredCoefficientRing> pending;
    {
        std::lock_guard<std::mutex> lock(ring_mutex());
        if (acl_live_graphs() > 0 || retired_rings().empty())
            return;
        pending.swap(retired_rings());
        g_retired_rings_count.store(0, std::memory_order_release);
    }
    DeviceRestoreGuard restore("retired release");
    for (const auto& entry : pending) {
        const auto selected = aclrtSetDevice(entry.device_id);
        if (selected != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient retired release: cannot select device"
                 << entry.device_id << "status" << selected;
        release_retired_entry(entry);
    }
}

void release_all_acl_foreach_coefficients() noexcept {
    std::vector<RetiredCoefficientRing> pending;
    {
        std::lock_guard<std::mutex> lock(ring_mutex());
        pending.swap(retired_rings());
        g_retired_rings_count.store(0, std::memory_order_release);
    }
    if (!ring_state() && pending.empty())
        return;
    DeviceRestoreGuard restore("shutdown");
    for (const auto& entry : pending) {
        const auto selected = aclrtSetDevice(entry.device_id);
        if (selected != ACL_SUCCESS) {
            std::fprintf(stderr,
                         "ACL foreach coefficient shutdown: cannot select device %d (%d)\n",
                         entry.device_id, static_cast<int>(selected));
            continue;
        }
        try {
            release_retired_entry(entry);
        } catch (const std::exception& error) {
            std::fprintf(stderr,
                         "ACL foreach coefficient retired release failed on device %d: %s\n",
                         entry.device_id, error.what());
        } catch (...) {
            std::fprintf(stderr,
                         "ACL foreach coefficient retired release failed on device %d\n",
                         entry.device_id);
        }
    }
    if (ring_state()) {
        std::lock_guard<std::mutex> lock(ring_mutex());
        for (auto& entry : rings()) {
            if (!entry.second.device && !entry.second.host)
                continue;
            const auto selected = aclrtSetDevice(entry.first);
            if (selected != ACL_SUCCESS) {
                std::fprintf(stderr,
                             "ACL foreach coefficient shutdown: cannot select device %d (%d)\n",
                             entry.first, static_cast<int>(selected));
                continue;
            }
            try {
                release_ring(entry.second);
            } catch (const std::exception& error) {
                std::fprintf(stderr,
                             "ACL foreach coefficient release failed on device %d: %s\n",
                             entry.first, error.what());
            } catch (...) {
                std::fprintf(stderr,
                             "ACL foreach coefficient release failed on device %d\n",
                             entry.first);
            }
        }
    }
}

} // namespace jittor
