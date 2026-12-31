#pragma once
#include "core/common.h"
#include <acl/acl.h>
#include <vector>

namespace jittor {

struct Op;
struct Var;

EXTERN_LIB int acl_runtime_current_device();
EXTERN_LIB aclrtStream acl_current_stream();
EXTERN_LIB bool acl_backend_is_alive() noexcept;
EXTERN_LIB void shutdown_acl_backend() noexcept;
EXTERN_LIB void acl_async_transfer_shutdown(bool drain_and_release = true) noexcept;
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
EXTERN_LIB bool acl_eager_unary(
    Var* x, int op_id, double p0, double p1, int flags, Var* out);
EXTERN_LIB bool acl_eager_binary(Var* a, Var* b, int op_id, Var* out);
EXTERN_LIB bool acl_eager_softmax(Var* x, int dim, bool is_log, Var* out);
EXTERN_LIB bool acl_eager_where(Var* cond, Var* a, Var* b, Var* out);
EXTERN_LIB bool acl_eager_cat(const std::vector<Var*>& inputs, int dim, Var* out);
EXTERN_LIB bool acl_eager_stack(const std::vector<Var*>& inputs, int dim, Var* out);
EXTERN_LIB bool acl_eager_layer_norm(Var* x, Var* weight, Var* bias, double eps, Var* out);
EXTERN_LIB bool acl_eager_rms_norm(Var* x, Var* weight, double eps, Var* out);
EXTERN_LIB bool acl_eager_cumsum(Var* x, int dim, Var* out);
EXTERN_LIB bool acl_eager_scatter_inplace(
    Var* dst, int dim, Var* idx, Var* src, bool is_add, bool zero_first);
EXTERN_LIB bool acl_eager_topk(
    Var* x, int64_t k, int dim, bool largest, bool sorted, Var* out_vals, Var* out_idxs);
EXTERN_LIB bool acl_eager_sort(
    Var* x, int dim, bool descending, bool stable, Var* out_vals, Var* out_idxs);
EXTERN_LIB bool acl_eager_group_norm(
    Var* x, Var* weight, Var* bias, int64_t num_groups, double eps, Var* out);
EXTERN_LIB bool acl_eager_reduce(
    Var* x, const std::vector<int64_t>& dims, bool keepdim, bool is_mean, Var* out);
EXTERN_LIB bool acl_eager_arg_reduce(
    Var* x, int dim, bool keepdim, bool is_min, Var* out);
EXTERN_LIB bool acl_eager_sdpa(
    Var* q, Var* k, Var* v, double scale, bool is_causal, Var* out);
EXTERN_LIB bool acl_eager_linear(
    Var* x, Var* w, Var* bias, Var* out, bool allow_hf32);
EXTERN_LIB bool acl_eager_rope(
    Var* x, Var* cos, Var* sin, Var* out);
EXTERN_LIB bool acl_eager_contiguous(Var* src, Var* out);
EXTERN_LIB bool acl_eager_conv_transpose2d(
    Var* x, Var* w, Var* bias, Var* out,
    int sh, int sw, int ph, int pw, int oph, int opw, int dh, int dw,
    int groups, bool allow_hf32);
EXTERN_LIB bool acl_soc_supports_bfloat16();
const char* acl_soc_name();
bool acl_soc_supports_fp32_cube();

} // namespace jittor
