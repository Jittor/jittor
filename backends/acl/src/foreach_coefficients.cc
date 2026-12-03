#include "acl_foreach_coefficients.h"
#include "acl_runtime.h"

#include <cstdio>
#include <map>

namespace jittor {
namespace {

// Replays read the source address of an H2D copy again. The scalar cache
// owns immutable pinned bytes until the last graph releases them. Only the
// device slots rotate: their copies and consumers are ordered on the stream.
const int coefficient_slots = 512;

struct CoefficientRing {
    void* device = nullptr;
    aclrtStream stream = nullptr;
    int cursor = 0;

    void* slot(int index) const {
        return static_cast<char*>(device) + size_t(index) * sizeof(float);
    }
};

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
        drain(previous.stream);
        const auto status = aclrtFree(previous.device);
        if (status != ACL_SUCCESS)
            LOGf << "ACL foreach coefficient device release failed, return code" << status;
    }
}

void allocate_ring(CoefficientRing& ring) {
    const size_t bytes = size_t(coefficient_slots) * sizeof(float);
    void* device = nullptr;
    auto status = aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != ACL_SUCCESS)
        LOGf << "ACL foreach coefficient device allocation failed, return code" << status;
    ring.device = device;
}

} // namespace

void acl_stage_foreach_coefficients(const float* values, int count,
                                    aclTensor** tensors) {
    if (count <= 0)
        return;
    if (count > coefficient_slots)
        LOGf << "ACL foreach coefficient staging asked for" << count
             << "coefficients, the ring holds" << coefficient_slots;
    auto& ring = rings()[acl_runtime_current_device()];
    if (!ring.device)
        allocate_ring(ring);
    const aclrtStream stream = acl_current_stream();
    if (ring.stream != stream) {
        // A different stream cannot be ordered against the copies already in
        // flight on the old one, so retire those before reusing any slot.
        drain(ring.stream);
        ring.stream = stream;
        ring.cursor = 0;
    }
    if (ring.cursor + count > coefficient_slots)
        ring.cursor = 0;
    const int base = ring.cursor;
    ring.cursor += count;
    const size_t bytes = size_t(count) * sizeof(float);
    const auto status = aclrtMemcpyAsync(ring.slot(base), bytes,
                                         persistent_acl_scalar_data(values, bytes), bytes,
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

void release_all_acl_foreach_coefficients() noexcept {
    if (!ring_state())
        return;
    int32_t previous_device = 0;
    const auto previous_status = aclrtGetDevice(&previous_device);
    if (previous_status != ACL_SUCCESS)
        std::fprintf(stderr,
                     "ACL foreach coefficient shutdown: cannot query current device (%d)\n",
                     static_cast<int>(previous_status));
    for (auto& entry : rings()) {
        if (!entry.second.device)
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
    if (previous_status == ACL_SUCCESS) {
        const auto status = aclrtSetDevice(previous_device);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr,
                         "ACL foreach coefficient shutdown: cannot restore device %d (%d)\n",
                         previous_device, static_cast<int>(status));
    }
}

} // namespace jittor
