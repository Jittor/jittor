#include "acl_workspace.h"
#include "acl_runtime.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/async_exec.h"
#include "runtime/executor_entry.h"
#include <mutex>

#include <cstdio>
#include <limits>
#include <map>
#include <vector>

namespace jittor {
namespace {

struct Workspace {
    void* address = nullptr;
    size_t size = 0;
    Allocator* allocator = nullptr;
    size_t allocation = 0;
    aclrtStream stream = nullptr;
};

// Immortal mutex guarding per-device workspace slots, fast_workspace cache,
// and retired_workspaces across executor launches, explicit releases, GC hooks,
// and process shutdown. Recursive because allocator->free() probes
// acl_workspace_address() on the releasing thread.
std::recursive_mutex& workspace_mutex() {
    static auto* mu = new std::recursive_mutex();
    return *mu;
}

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

void release_workspace(Workspace& workspace) {
    if (!workspace.address)
        return;
    auto status = aclrtSynchronizeStream(workspace.stream);
    if (status != ACL_SUCCESS)
        LOGf << "ACL workspace synchronization failed, return code" << status;

    const Workspace previous = workspace;
    workspace = Workspace();
    ASSERT(previous.allocator != nullptr);
    previous.allocator->free(previous.address, previous.size, previous.allocation);
}

void release_workspace_and_gc(Workspace& workspace) {
    if (!workspace.address)
        return;
    Allocator* allocator = workspace.allocator;
    release_workspace(workspace);
    if (allocator)
        allocator->gc();
}

thread_local bool g_in_acl_workspace_alloc = false;

struct WorkspaceAllocGuard {
    bool prev;
    WorkspaceAllocGuard() : prev(g_in_acl_workspace_alloc) {
        g_in_acl_workspace_alloc = true;
    }
    ~WorkspaceAllocGuard() {
        g_in_acl_workspace_alloc = prev;
    }
};

struct AclDeviceRestoreGuard {
    int32_t prev_dev = 0;
    bool valid = false;
    AclDeviceRestoreGuard() {
        valid = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
    }
    ~AclDeviceRestoreGuard() {
        if (valid)
            aclrtSetDevice(prev_dev);
    }
};

void gc_release_acl_workspaces() {
    if (g_in_acl_workspace_alloc || on_async_worker()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !workspace_state() || !acl_backend_is_alive() || acl_live_graphs() > 0)
        return;
    // Exclude concurrent executor/eager launches before synchronizing and
    // releasing shared per-device workspaces. Using TryExecutorEntryScope when
    // outside the executor avoids lock-order inversion with allocator retry
    // paths (e.g. TempAllocator::mutex -> gc_all()) while still permitting
    // same-thread OOM reclamation inside Executor::run_sync().
    TryExecutorEntryScope try_exec;
    if (!inside_executor() && !try_exec.owns)
        return;
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    if (async_exec_inflight.load(std::memory_order_acquire) != 0
            || !workspace_state() || !acl_backend_is_alive() || acl_live_graphs() > 0)
        return;
    AclDeviceRestoreGuard device_guard;
    for (auto& entry : workspaces()) {
        if (!entry.second.address)
            continue;
        if (aclrtSetDevice(entry.first) != ACL_SUCCESS)
            continue;
        release_workspace(entry.second);
    }
}

void ensure_workspace_gc_hook() {
    static std::once_flag registered;
    std::call_once(registered, []() {
        register_pinned_gc_hook(&gc_release_acl_workspaces);
    });
}

} // namespace

void* acl_workspace_address() {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    const int device = acl_runtime_current_device();
    return device < 0 ? nullptr : workspace_for(device).address;
}

void releaseWorkSpace() {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    const int device = acl_runtime_current_device();
    if (device >= 0)
        release_workspace_and_gc(workspace_for(device));
}

void* mallocWorkSpace(uint64_t size) {
    if (size == 0)
        return nullptr;
    ensure_workspace_gc_hook();
    WorkspaceAllocGuard alloc_guard;
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    if (size > std::numeric_limits<size_t>::max() - 31)
        LOGf << "ACL workspace allocation failed: workspace requested bytes"
             << size << "overflow alignment";
    const size_t alloc_size = (size + 31) / 32 * 32;
    const int device = acl_runtime_current_device();
    auto& workspace = workspace_for(device);
    if (alloc_size <= workspace.size)
        return workspace.address;

    if (acl_live_graphs() > 0) {
        // Kept, and nothing waited on: the stream may be the one recording.
        if (workspace.address) retired_workspaces.push_back(workspace);
        workspace = Workspace();
    } else {
        // Workspace shares the device's caching pool with tensors: do not flush
        // every cached tensor segment (forcing device-wide syncs on ACL) right
        // before requesting a larger block from that same pool. OOM retries in
        // SFRLAllocator already reclaim cached segments when HBM is tight.
        release_workspace(workspace);
    }
    Allocator* allocator = runtime_executor().temp_allocator;
    if (!allocator || allocator->device() != device)
        allocator = get_allocator(device, true);
    if (!allocator || allocator->device() != device)
        LOGf << "ACL workspace allocation failed: workspace allocator is not"
             << "ready for device" << device << "workspace requested bytes"
             << alloc_size;
    const aclrtStream stream = acl_current_stream();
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
    return address;
}

void acl_workspace_release_retired() {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    for (auto& retired : retired_workspaces) release_workspace_and_gc(retired);
    retired_workspaces.clear();
}

void release_all_acl_workspaces() noexcept {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    if (!workspace_state())
        return;
    int32_t previous_device = 0;
    const auto previous_status = aclrtGetDevice(&previous_device);
    if (previous_status != ACL_SUCCESS)
        std::fprintf(stderr, "ACL workspace shutdown: cannot query current device (%d)\n",
                     static_cast<int>(previous_status));
    for (auto& entry : workspaces()) {
        if (!entry.second.address)
            continue;
        const auto status = aclrtSetDevice(entry.first);
        if (status != ACL_SUCCESS) {
            std::fprintf(stderr, "ACL workspace shutdown: cannot select device %d (%d)\n",
                         entry.first, static_cast<int>(status));
            continue;
        }
        try {
            release_workspace_and_gc(entry.second);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "ACL workspace release failed during shutdown on device %d: %s\n",
                         entry.first, error.what());
        } catch (...) {
            std::fprintf(stderr, "ACL workspace release failed during shutdown on device %d: unknown exception\n",
                         entry.first);
        }
    }
    if (previous_status == ACL_SUCCESS) {
        const auto status = aclrtSetDevice(previous_device);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr, "ACL workspace shutdown: cannot restore device %d (%d)\n",
                         previous_device, static_cast<int>(status));
    }
}


} // namespace jittor
