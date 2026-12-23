#pragma once

#include "core/common.h"
#include "mem/mem_info.h"

namespace jittor {

EXTERN_LIB void* acl_workspace_address();
EXTERN_LIB void* mallocWorkSpace(uint64_t size);
// Separate stream-owned storage for dense inputs to a GE graph operator.
EXTERN_LIB void* reserve_acl_graph_binary_inputs(size_t bytes);
EXTERN_LIB void releaseWorkSpace();
// The snapshot describes the single ACLNN workspace owner. Dense graph inputs
// have a separate owner in the same device allocator and use the same release API.
// Caller holds the executor lock; this snapshot does not touch the driver.
EXTERN_LIB AclWorkspaceInfo acl_operator_workspace_info(int device);
// Caller drained pending execution before locking. Active captures reject.
EXTERN_LIB void acl_release_operator_workspace(int device);

EXTERN_LIB void release_all_acl_workspaces() noexcept;
// Frees the workspaces kept for recorded graphs; see acl_live_graphs.
EXTERN_LIB void acl_workspace_release_retired();

} // namespace jittor
