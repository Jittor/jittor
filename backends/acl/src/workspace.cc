#include "acl_workspace.h"
#include "acl_runtime.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/public_streams.h"

#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace jittor {
namespace {

struct Workspace {
    void* address = nullptr;
    size_t size = 0;
    Allocator* allocator = nullptr;
    size_t allocation = 0;
    aclrtStream stream = nullptr;
    std::shared_ptr<void> stream_owner;
};

std::map<int, Workspace>*& workspace_state() {
    // The backend explicitly drains these before destroying CANN resources.
    static std::map<int, Workspace>* state = nullptr;
    return state;
}

std::map<int, Workspace>& workspaces() {
    auto*& state = workspace_state();
    if (!state)
        state = new std::map<int, Workspace>();
    return *state;
}

// Workspaces replaced while a recorded graph was alive or being recorded: the
// recording still reads them. Freed with the last graph (acl_live_graphs).
std::vector<Workspace> retired_workspaces;

std::map<int, Workspace>*& graph_binary_input_state() {
    // Like the ACLNN workspace, this outlives the backend's finalizer in
    // another translation unit. The finalizer releases the device storage.
    static std::map<int, Workspace>* state = nullptr;
    return state;
}

// Both entry points below run twice per ACL operator (mallocWorkSpace then the
// workspaceAddr macro), so the per-device record is reached through a direct
// index instead of an ordered-map lookup. std::map nodes never move and the
// map is never cleared, so a cached pointer stays valid for the process.
constexpr int kFastWorkspaceSlots = 64;
Workspace* fast_workspace[kFastWorkspaceSlots] = {};

Workspace& workspace_for(int device) {
    if (unsigned(device) < unsigned(kFastWorkspaceSlots)) {
        if (auto* cached = fast_workspace[device])
            return *cached;
        auto& created = workspaces()[device];
        fast_workspace[device] = &created;
        return created;
    }
    return workspaces()[device];
}

void release_workspace(Workspace& workspace, bool checked_sync=false) {
    if (!workspace.address)
        return;
    auto status = aclrtSynchronizeStream(workspace.stream);
    if (status != ACL_SUCCESS && checked_sync)
        throw std::runtime_error("ACL workspace synchronization failed, return code " +
                                 std::to_string(static_cast<int>(status)));
    if (status != ACL_SUCCESS)
        LOGf << "ACL workspace synchronization failed, return code" << status;

    const Workspace previous = workspace;
    workspace = Workspace();
    ASSERT(previous.allocator != nullptr);
    previous.allocator->free(previous.address, previous.size, previous.allocation);
}

void release_workspace_and_gc(Workspace& workspace, bool checked_sync=false) {
    if (!workspace.address)
        return;
    Allocator* allocator = workspace.allocator;
    release_workspace(workspace, checked_sync);
    if (allocator)
        allocator->gc();
}

void* reserve_workspace(Workspace& workspace, uint64_t size, int device, bool captured) {
    if (size == 0)
        return nullptr;
    if (size > std::numeric_limits<size_t>::max() - 31)
        LOGf << "ACL workspace allocation failed: workspace requested bytes"
             << size << "overflow alignment";
    const size_t alloc_size = (size + 31) / 32 * 32;
    const aclrtStream stream = acl_current_stream();
    if (alloc_size <= workspace.size && workspace.stream == stream)
        return workspace.address;

    Allocator* allocator = runtime_executor().temp_allocator;
    if (!allocator || allocator->device() != device)
        allocator = get_allocator(device, true);
    if (!allocator || allocator->device() != device)
        LOGf << "ACL workspace allocation failed: workspace allocator is not"
             << "ready for device" << device << "workspace requested bytes"
             << alloc_size;
    if (captured && acl_live_graphs() > 0) {
        // Kept, and nothing waited on: the stream may be the one recording.
        if (workspace.address) retired_workspaces.push_back(workspace);
        workspace = Workspace();
    } else if (workspace.allocator == allocator) {
        // Growth within a shared pool can reuse its cached segments.
        release_workspace(workspace, true);
    } else {
        // The replacement pool cannot reuse memory held by the former owner.
        release_workspace_and_gc(workspace, true);
    }
    size_t allocation = 0;
    void* address = nullptr;
    try {
        address = allocator->alloc(alloc_size, allocation);
    } catch (const std::exception& error) {
        LOGf << "ACL workspace allocation failed: workspace requested bytes"
             << alloc_size << "workspace allocator" << allocator->name()
             << error.what();
    }
    if (!address)
        LOGf << "ACL workspace allocation failed: workspace requested bytes"
             << alloc_size << "workspace allocator" << allocator->name();
    workspace.address = address;
    workspace.size = alloc_size;
    workspace.allocator = allocator;
    workspace.allocation = allocation;
    workspace.stream = stream;
    workspace.stream_owner = public_stream_resource_lease({{BackendId::Acl, device}, stream});
    return address;
}

} // namespace

void* acl_workspace_address() {
    const int device = acl_runtime_current_device();
    return device < 0 ? nullptr : workspace_for(device).address;
}

AclWorkspaceInfo acl_operator_workspace_info(int device) {
    AclWorkspaceInfo result;
    result.device = device;
    result.live_graph_count = acl_live_graphs();
    // Do not construct a map, insert an empty workspace or initialize ACL.
    if (const auto* owners = workspace_state()) {
        auto found = owners->find(device);
        if (found != owners->end() && found->second.address) {
            const auto& owner = found->second;
            ASSERT(owner.allocator != nullptr);
            result.current_bytes = static_cast<int64>(owner.size);
            result.current_address = static_cast<int64>(reinterpret_cast<uintptr_t>(owner.address));
            result.allocator_address = static_cast<int64>(reinterpret_cast<uintptr_t>(owner.allocator));
            result.allocator_name = owner.allocator->name();
            result.allocator_device = owner.allocator->device();
            result.allocator_is_device = owner.allocator->is_cuda();
            result.allocation_id = static_cast<int64>(owner.allocation);
            result.stream_address = static_cast<int64>(reinterpret_cast<uintptr_t>(owner.stream));
        }
    }
    result.retired_count = static_cast<int64>(retired_workspaces.size());
    for (const auto& owner : retired_workspaces)
        result.retired_bytes += static_cast<int64>(owner.size);
    return result;
}

void acl_release_operator_workspace(int device) {
    USER_CHECK(acl_live_graphs() == 0)
        << "Cannot release ACL workspace while a captured graph is alive or recording";
    USER_CHECK(device == acl_runtime_current_device())
        << "Select the requested ACL logical device before workspace release";
    const auto release = [device](std::map<int, Workspace>& owners) {
        auto found = owners.find(device);
        if (found == owners.end() || !found->second.address)
            return;
        auto& owner = found->second;
        ASSERT(owner.allocator != nullptr && owner.allocator->is_cuda());
        ASSERT(owner.allocator->device() == device);
        // A failing wait leaves this exact allocation owned for a retry.
        Allocator* allocator = owner.allocator;
        release_workspace(owner, true);
        allocator->gc();
    };
    if (auto* owners = workspace_state())
        release(*owners);
    if (auto* owners = graph_binary_input_state())
        release(*owners);
}

void releaseWorkSpace() {
    acl_release_operator_workspace(acl_runtime_current_device());
}

void* mallocWorkSpace(uint64_t size) {
    if (size == 0)
        return nullptr;
    const int device = acl_runtime_current_device();
    return reserve_workspace(workspace_for(device), size, device, true);
}

void* reserve_acl_graph_binary_inputs(size_t bytes) {
    if (bytes == 0)
        return nullptr;
    const int device = acl_runtime_current_device();
    auto*& owners = graph_binary_input_state();
    if (!owners)
        owners = new std::map<int, Workspace>();
    // The GE runner refuses capture, so a saved graph cannot reference this lane.
    return reserve_workspace((*owners)[device], bytes, device, false);
}

void acl_workspace_release_retired() {
    for (auto& retired : retired_workspaces) release_workspace_and_gc(retired);
    retired_workspaces.clear();
}

void release_all_acl_workspaces() noexcept {
    if (!workspace_state() && !graph_binary_input_state())
        return;
    int32_t previous_device = 0;
    const auto previous_status = aclrtGetDevice(&previous_device);
    if (previous_status != ACL_SUCCESS)
        std::fprintf(stderr, "ACL workspace shutdown: cannot query current device (%d)\n",
                     static_cast<int>(previous_status));
    const auto release = [](std::map<int, Workspace>& owners) {
        for (auto& entry : owners) {
            if (!entry.second.address)
                continue;
            const auto status = aclrtSetDevice(entry.first);
            if (status != ACL_SUCCESS) {
                std::fprintf(stderr, "ACL workspace shutdown: cannot select device %d (%d)\n",
                             entry.first, static_cast<int>(status));
                continue;
            }
            try {
                release_workspace_and_gc(entry.second, true);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "ACL workspace release failed during shutdown on device %d: %s\n",
                             entry.first, error.what());
            } catch (...) {
                std::fprintf(stderr, "ACL workspace release failed during shutdown on device %d: unknown exception\n",
                             entry.first);
            }
        }
    };
    if (auto* owners = workspace_state())
        release(*owners);
    if (auto* owners = graph_binary_input_state())
        release(*owners);
    if (previous_status == ACL_SUCCESS) {
        const auto status = aclrtSetDevice(previous_device);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr, "ACL workspace shutdown: cannot restore device %d (%d)\n",
                         previous_device, static_cast<int>(status));
    }
}

} // namespace jittor
