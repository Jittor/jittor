#pragma once
#include "core/common.h"
#include <acl/acl.h>

namespace jittor {

struct Op;
struct Var;

EXTERN_LIB int acl_runtime_current_device();
EXTERN_LIB aclrtStream acl_current_stream();
EXTERN_LIB bool acl_backend_is_alive() noexcept;
EXTERN_LIB void shutdown_acl_backend() noexcept;
EXTERN_LIB bool acl_op_may_fallback(Op* op);

// Recorded device graphs (aclmdlRI) alive or being recorded. A recording
// re-issues the addresses it saw -- the operator workspace, the host scalars
// its copies read -- so while one lives a block that would be replaced is
// kept instead of freed, and no stream is waited on for it (the stream may be
// the one being recorded). Kept blocks go when the last graph does.
EXTERN_LIB int acl_live_graphs();
EXTERN_LIB bool acl_graph_capture_active();
EXTERN_LIB void acl_scalar_cache_release_retired();
EXTERN_LIB void acl_adamw_descs_release_retired() noexcept;
EXTERN_LIB int64 acl_adamw_graph_desc_count() noexcept;
EXTERN_LIB bool acl_eager_memset_zero(void* ptr, size_t size, int dev_id);
EXTERN_LIB bool acl_eager_gather(Var* x, int dim, Var* idx, Var* out);
EXTERN_LIB bool acl_eager_matmul(
    Var* a, Var* b, Var* out, bool trans_a, bool trans_b, bool allow_hf32);
EXTERN_LIB bool acl_soc_supports_bfloat16();

} // namespace jittor
