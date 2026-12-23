#pragma once
#include "core/common.h"

namespace jittor {

/** Detached metadata for the ACL operator scratch owner, not Var storage. */
// @pyjt(AclWorkspaceInfo)
struct AclWorkspaceInfo {
    // @pyjt(device)
    int device;
    // @pyjt(current_bytes)
    int64 current_bytes;
    // @pyjt(current_address)
    int64 current_address;
    // @pyjt(allocator_address)
    int64 allocator_address;
    // @pyjt(allocator_name)
    string allocator_name;
    // @pyjt(allocator_device)
    int allocator_device;
    // @pyjt(allocator_is_device)
    bool allocator_is_device;
    // @pyjt(allocation_id)
    int64 allocation_id;
    // @pyjt(stream_address)
    int64 stream_address;
    // @pyjt(retired_count)
    int64 retired_count;
    // @pyjt(retired_bytes)
    int64 retired_bytes;
    // @pyjt(live_graph_count)
    int live_graph_count;
    inline AclWorkspaceInfo() : device(-1), current_bytes(0), current_address(0), allocator_address(0), allocator_device(-1), allocator_is_device(false), allocation_id(0), stream_address(0), retired_count(0), retired_bytes(0), live_graph_count(0) {}
    inline AclWorkspaceInfo(const AclWorkspaceInfo&) = default;
};

// Snapshot existing owner metadata under the executor lock. Does not flush,
// initialize a device, allocate scratch or read tensor values. Device is the
// ACL logical index, not a physical board ID. Retired totals cover all devices.
// @pyjt(acl_workspace_info)
AclWorkspaceInfo acl_workspace_info(int device);

// Explicitly flush pending work and wait before freeing only current-device
// ACL scratch via its original allocator. Rejects every live captured graph,
// including an in-progress recording, before any flush and again before free.
// The caller must already have this logical device selected. No-op if empty.
// @pyjt(acl_release_workspace)
void acl_release_workspace(int device);

} // namespace jittor
