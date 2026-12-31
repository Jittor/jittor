#pragma once

#include "core/common.h"
#include <cstdint>

namespace jittor {

struct AclWorkspaceStats {
    int64_t eager_bytes = 0;
    int64_t capture_bytes = 0;
    int64_t retired_bytes = 0;
    int64_t retired_count = 0;
};

EXTERN_LIB void* acl_workspace_address();
EXTERN_LIB void* mallocWorkSpace(uint64_t size);
EXTERN_LIB void releaseWorkSpace();
EXTERN_LIB void acl_rebind_eager_workspace(int device, void* stream);
EXTERN_LIB void release_all_acl_workspaces() noexcept;
// Frees the workspaces kept for recorded graphs; see acl_live_graphs.
EXTERN_LIB void acl_workspace_release_retired() noexcept;
EXTERN_LIB AclWorkspaceStats acl_workspace_stats();

} // namespace jittor
