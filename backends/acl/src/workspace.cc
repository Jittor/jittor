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

std::map<int, Workspace>*& eager_workspace_state() {
    // Eager workspaces are never referenced by recorded aclmdlRI graphs, so
    // they can always be grown or reclaimed without pinning retired blocks.
    static std::map<int, Workspace>* state = nullptr;
    return state;
}

std::map<int, Workspace>& eager_workspaces() {
    auto*& state = eager_workspace_state();
    if (!state)
        state = new std::map<int, Workspace>();
    return *state;
}

std::map<int, Workspace>*& capture_workspace_state() {
    // Capture workspaces are handed out only while acl_graph_capture_active().
    static std::map<int, Workspace>* state = nullptr;
    return state;
}

std::map<int, Workspace>& capture_workspaces() {
    auto*& state = capture_workspace_state();
    if (!state)
        state = new std::map<int, Workspace>();
    return *state;
}

// Capture workspaces replaced while a recorded graph was alive or being
// recorded: the recording still reads them. Freed when acl_live_graphs() == 0.
// Process-lifetime storage avoids cross-TU static destruction order UAF.
std::vector<Workspace>*& retired_workspace_state() {
    static std::vector<Workspace>* state = nullptr;
    return state;
}

std::vector<Workspace>& retired_workspaces() {
    auto*& state = retired_workspace_state();
    if (!state)
        state = new std::vector<Workspace>();
    return *state;
}

// Both entry points below run twice per ACL operator (mallocWorkSpace then the
// workspaceAddr macro), so the per-device record is reached through a direct
// index instead of an ordered-map lookup. std::map nodes never move and the
// map is never cleared, so a cached pointer stays valid for the process.
constexpr int kFastWorkspaceSlots = 64;
Workspace* fast_eager_workspace[kFastWorkspaceSlots] = {};
Workspace* fast_capture_workspace[kFastWorkspaceSlots] = {};

Workspace& eager_workspace_for(int device) {
    if (unsigned(device) < unsigned(kFastWorkspaceSlots)) {
        if (auto* cached = fast_eager_workspace[device])
            return *cached;
        auto& created = eager_workspaces()[device];
        fast_eager_workspace[device] = &created;
        return created;
    }
    return eager_workspaces()[device];
}

Workspace& capture_workspace_for(int device) {
    if (unsigned(device) < unsigned(kFastWorkspaceSlots)) {
        if (auto* cached = fast_capture_workspace[device])
            return *cached;
        auto& created = capture_workspaces()[device];
        fast_capture_workspace[device] = &created;
        return created;
    }
    return capture_workspaces()[device];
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
            || !acl_backend_is_alive() || acl_graph_capture_active())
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
    if ((!eager_workspace_state() && !capture_workspace_state())
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !acl_backend_is_alive() || acl_graph_capture_active())
        return;
    AclDeviceRestoreGuard device_guard;
    if (auto* eager_map = eager_workspace_state()) {
        for (auto& entry : *eager_map) {
            if (!entry.second.address)
                continue;
            if (aclrtSetDevice(entry.first) != ACL_SUCCESS)
                continue;
            release_workspace(entry.second);
        }
    }
    if (acl_live_graphs() == 0) {
        if (auto* cap_map = capture_workspace_state()) {
            for (auto& entry : *cap_map) {
                if (!entry.second.address)
                    continue;
                if (aclrtSetDevice(entry.first) != ACL_SUCCESS)
                    continue;
                release_workspace(entry.second);
            }
        }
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
    if (device < 0)
        return nullptr;
    return acl_graph_capture_active()
        ? capture_workspace_for(device).address
        : eager_workspace_for(device).address;
}

void acl_rebind_eager_workspace(int device, void* stream) {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    auto* slots = eager_workspace_state();
    if (!slots) return;
    auto found = slots->find(device);
    if (found != slots->end()) found->second.stream = static_cast<aclrtStream>(stream);
}

void releaseWorkSpace() {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    const int device = acl_runtime_current_device();
    if (device < 0 || acl_graph_capture_active())
        return;
    release_workspace_and_gc(eager_workspace_for(device));
    if (acl_live_graphs() == 0)
        release_workspace_and_gc(capture_workspace_for(device));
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
    const bool capturing = acl_graph_capture_active();
    auto& workspace = capturing ? capture_workspace_for(device) : eager_workspace_for(device);
    if (alloc_size <= workspace.size)
        return workspace.address;

    if (capturing && acl_live_graphs() > 0) {
        // Kept, and nothing waited on: the stream is recording and an earlier
        // live aclmdlRI may still reference the previous capture workspace.
        if (workspace.address) retired_workspaces().push_back(workspace);
        workspace = Workspace();
    } else {
        // Eager workspaces are never referenced by any recorded graph, so they
        // can always be released immediately without accumulating retired HBM.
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

void acl_workspace_release_retired() noexcept {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    auto* retired_vec = retired_workspace_state();
    auto* cap_map = capture_workspace_state();
    const bool has_retired = (retired_vec && !retired_vec->empty());
    const bool release_cap = (acl_live_graphs() == 0 && cap_map != nullptr);
    if (!has_retired && !release_cap)
        return;
    int32_t previous_device = 0;
    const auto previous_status = aclrtGetDevice(&previous_device);
    if (previous_status != ACL_SUCCESS)
        std::fprintf(stderr, "ACL workspace release_retired: cannot query current device (%d)\n",
                     static_cast<int>(previous_status));
    if (has_retired) {
        size_t keep = 0;
        for (size_t i = 0; i < retired_vec->size(); ++i) {
            Workspace& retired = (*retired_vec)[i];
            if (!retired.address)
                continue;
            if (retired.allocator) {
                const int dev = retired.allocator->device();
                if (dev >= 0) {
                    const auto status = aclrtSetDevice(dev);
                    if (status != ACL_SUCCESS) {
                        std::fprintf(stderr, "ACL retired workspace release: cannot select device %d (%d)\n",
                                     dev, static_cast<int>(status));
                        (*retired_vec)[keep++] = retired;
                        continue;
                    }
                }
            }
            try {
                release_workspace_and_gc(retired);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "ACL retired workspace release failed: %s\n", error.what());
            } catch (...) {
                std::fprintf(stderr, "ACL retired workspace release failed: unknown exception\n");
            }
            if (retired.address)
                (*retired_vec)[keep++] = retired;
        }
        retired_vec->resize(keep);
    }
    if (release_cap) {
        for (auto& entry : *cap_map) {
            if (!entry.second.address)
                continue;
            const auto status = aclrtSetDevice(entry.first);
            if (status != ACL_SUCCESS) {
                std::fprintf(stderr, "ACL capture workspace release: cannot select device %d (%d)\n",
                             entry.first, static_cast<int>(status));
                continue;
            }
            try {
                release_workspace_and_gc(entry.second);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "ACL capture workspace release failed on device %d: %s\n",
                             entry.first, error.what());
            } catch (...) {
                std::fprintf(stderr, "ACL capture workspace release failed on device %d: unknown exception\n",
                             entry.first);
            }
        }
    }
    if (previous_status == ACL_SUCCESS) {
        const auto status = aclrtSetDevice(previous_device);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr, "ACL workspace release_retired: cannot restore device %d (%d)\n",
                         previous_device, static_cast<int>(status));
    }
}

AclWorkspaceStats acl_workspace_stats() {
    AclWorkspaceStats stats;
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    if (auto* eager_map = eager_workspace_state()) {
        for (const auto& entry : *eager_map)
            if (entry.second.address) stats.eager_bytes += static_cast<int64_t>(entry.second.size);
    }
    if (auto* cap_map = capture_workspace_state()) {
        for (const auto& entry : *cap_map)
            if (entry.second.address) stats.capture_bytes += static_cast<int64_t>(entry.second.size);
    }
    if (auto* retired_vec = retired_workspace_state()) {
        for (const auto& retired : *retired_vec) {
            if (retired.address) {
                stats.retired_bytes += static_cast<int64_t>(retired.size);
                stats.retired_count += 1;
            }
        }
    }
    return stats;
}

void release_all_acl_workspaces() noexcept {
    std::lock_guard<std::recursive_mutex> ws_lock(workspace_mutex());
    auto* retired_vec = retired_workspace_state();
    const bool has_retired = (retired_vec && !retired_vec->empty());
    if (!eager_workspace_state() && !capture_workspace_state() && !has_retired)
        return;
    int32_t previous_device = 0;
    const auto previous_status = aclrtGetDevice(&previous_device);
    if (previous_status != ACL_SUCCESS)
        std::fprintf(stderr, "ACL workspace shutdown: cannot query current device (%d)\n",
                     static_cast<int>(previous_status));
    auto release_map = [](std::map<int, Workspace>* map_ptr, const char* label) noexcept {
        if (!map_ptr) return;
        for (auto& entry : *map_ptr) {
            if (!entry.second.address)
                continue;
            const auto status = aclrtSetDevice(entry.first);
            if (status != ACL_SUCCESS) {
                std::fprintf(stderr, "ACL %s workspace shutdown: cannot select device %d (%d)\n",
                             label, entry.first, static_cast<int>(status));
                continue;
            }
            try {
                release_workspace_and_gc(entry.second);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "ACL %s workspace release failed during shutdown on device %d: %s\n",
                             label, entry.first, error.what());
            } catch (...) {
                std::fprintf(stderr, "ACL %s workspace release failed during shutdown on device %d: unknown exception\n",
                             label, entry.first);
            }
        }
    };
    release_map(eager_workspace_state(), "eager");
    release_map(capture_workspace_state(), "capture");
    if (has_retired) {
        size_t keep = 0;
        for (size_t i = 0; i < retired_vec->size(); ++i) {
            Workspace& retired = (*retired_vec)[i];
            if (!retired.address)
                continue;
            if (retired.allocator) {
                const int dev = retired.allocator->device();
                if (dev >= 0) {
                    const auto status = aclrtSetDevice(dev);
                    if (status != ACL_SUCCESS) {
                        std::fprintf(stderr, "ACL retired workspace shutdown: cannot select device %d (%d)\n",
                                     dev, static_cast<int>(status));
                        (*retired_vec)[keep++] = retired;
                        continue;
                    }
                }
            }
            try {
                release_workspace_and_gc(retired);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "ACL retired workspace release failed during shutdown: %s\n",
                             error.what());
            } catch (...) {
                std::fprintf(stderr, "ACL retired workspace release failed during shutdown: unknown exception\n");
            }
            if (retired.address)
                (*retired_vec)[keep++] = retired;
        }
        retired_vec->resize(keep);
    }
    if (previous_status == ACL_SUCCESS) {
        const auto status = aclrtSetDevice(previous_device);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr, "ACL workspace shutdown: cannot restore device %d (%d)\n",
                         previous_device, static_cast<int>(status));
    }
}


} // namespace jittor
