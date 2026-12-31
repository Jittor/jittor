#pragma once
#include "core/common.h"
#include <acl/acl.h>
#include <vector>

namespace jittor {

struct Op;
struct Var;
struct NanoString;

EXTERN_LIB int acl_runtime_current_device();
EXTERN_LIB aclrtStream acl_current_stream();
EXTERN_LIB bool acl_backend_is_alive() noexcept;
// Once an auxiliary or user ACL stream has been created, a host transfer must
// drain the whole device. The default compute stream is ordered by
// backend_copy itself, so the common path can avoid a duplicate device wait.
EXTERN_LIB bool acl_has_external_streams(int device) noexcept;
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
// Borrowed until graph release. The status is sticky across unsynced launches.
struct AclEmbeddingScratch { void* ids; void* status; };
EXTERN_LIB AclEmbeddingScratch acl_capture_embedding_scratch(size_t bytes);
EXTERN_LIB void acl_scalar_cache_release_retired();
EXTERN_LIB void acl_adamw_descs_release_retired() noexcept;
EXTERN_LIB int64 acl_adamw_graph_desc_count() noexcept;
EXTERN_LIB int64 acl_bn_inference_count() noexcept;
EXTERN_LIB int64 acl_fast_bn_backward_count() noexcept;
EXTERN_LIB int64 acl_bilinear_double_count() noexcept;
EXTERN_LIB int64 acl_conv_dx_skipped_count() noexcept;
EXTERN_LIB bool acl_eager_memset_zero(void* ptr, size_t size, int dev_id);
EXTERN_LIB bool acl_eager_gather(Var* x, int dim, Var* idx, Var* out);
EXTERN_LIB bool acl_eager_matmul(
    Var* a, Var* b, Var* out, bool trans_a, bool trans_b, bool allow_hf32);
EXTERN_LIB bool acl_eager_unary(
    Var* x, int op_id, double p0, double p1, int flags, Var* out);
EXTERN_LIB bool acl_eager_complex_binary(NanoString a, NanoString b, int op_id);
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
EXTERN_LIB inline bool acl_conv_transpose2d_checked_geometry(
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t wi, int64_t wo, int64_t kh, int64_t kw,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw,
    int64_t oph, int64_t opw, int64_t dh, int64_t dw,
    int64_t groups, int64_t dsize,
    int64_t& out_oc, int64_t& out_oh, int64_t& out_ow) {
    constexpr int64_t kMaxI32 = std::numeric_limits<int>::max();
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0
            || wi <= 0 || wo <= 0 || kh <= 0 || kw <= 0 || dsize <= 0)
        return false;
    if (groups <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0
            || ph < 0 || pw < 0 || oph < 0 || opw < 0)
        return false;
    if (groups > kMaxI32 || sh > kMaxI32 || sw > kMaxI32 || dh > kMaxI32 || dw > kMaxI32
            || ph > kMaxI32 || pw > kMaxI32 || oph > kMaxI32 || opw > kMaxI32)
        return false;
    if (oph >= std::max(sh, dh) || opw >= std::max(sw, dw))
        return false;
    if (C != wi || (C % groups) != 0)
        return false;
    const __int128 oc128 = static_cast<__int128>(wo) * static_cast<__int128>(groups);
    const __int128 oh128 = static_cast<__int128>(H - 1) * static_cast<__int128>(sh)
        - static_cast<__int128>(2) * static_cast<__int128>(ph)
        + static_cast<__int128>(dh) * static_cast<__int128>(kh - 1)
        + static_cast<__int128>(oph) + 1;
    const __int128 ow128 = static_cast<__int128>(W - 1) * static_cast<__int128>(sw)
        - static_cast<__int128>(2) * static_cast<__int128>(pw)
        + static_cast<__int128>(dw) * static_cast<__int128>(kw - 1)
        + static_cast<__int128>(opw) + 1;
    if (oc128 <= 0 || oh128 <= 0 || ow128 <= 0
            || oc128 > kMaxI64 || oh128 > kMaxI64 || ow128 > kMaxI64)
        return false;
    const int64_t oc = static_cast<int64_t>(oc128);
    const int64_t oh = static_cast<int64_t>(oh128);
    const int64_t ow = static_cast<int64_t>(ow128);
    const int64_t max_numel = kMaxI64 / dsize;
    if (N > max_numel) return false;
    if (oc > max_numel / N) return false;
    const int64_t n_oc = N * oc;
    if (oh > max_numel / n_oc) return false;
    const int64_t n_oc_oh = n_oc * oh;
    if (ow > max_numel / n_oc_oh) return false;
    out_oc = oc;
    out_oh = oh;
    out_ow = ow;
    return true;
}

bool acl_eager_conv_transpose2d(
    Var* x, Var* w, Var* bias, Var* out,
    int sh, int sw, int ph, int pw, int oph, int opw, int dh, int dw,
    int groups, bool allow_hf32);
EXTERN_LIB bool acl_soc_supports_bfloat16();
const char* acl_soc_name();
bool acl_soc_supports_fp32_cube();

} // namespace jittor
