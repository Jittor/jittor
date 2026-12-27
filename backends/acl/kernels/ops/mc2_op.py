"""Ascend 910B CANN MC2 fused Matmul + HCCL AllReduce operators.

Resolves CANN MC2 symbols dynamically via ``dlsym`` so builds remain portable
across CANN versions and SoCs. Check :func:`has_acl_mc2` before selecting the
fused path.
"""

import jittor as jt

from ._code import canonical_dtype_name
from .._soc import optional_aclnn_available, soc_name

_MC2_HDR = r"""
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"

namespace jittor {
namespace {

template <typename Fn>
static Fn jt_mc2_resolve_opapi(const char* name) {
    void* sym = dlsym(RTLD_DEFAULT, name);
    if (!sym) {
        static void* opapi = dlopen("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
        if (opapi) sym = dlsym(opapi, name);
    }
    CHECK(sym != nullptr) << "ACL MC2 requires CANN symbol " << name;
    return reinterpret_cast<Fn>(sym);
}

static const char* jt_mc2_comm_name(int group_id) {
    static std::mutex mu;
    static std::unordered_map<int, std::string> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(group_id);
    if (it != cache.end()) return it->second.c_str();

    using GetCommFn = void* (*)(int);
    using GetCommNameFn = int (*)(void*, char*);
    static auto get_comm = reinterpret_cast<GetCommFn>(
        dlsym(RTLD_DEFAULT, "_ZN6jittor23hccl_process_group_commEi"));
    CHECK(get_comm != nullptr) << "Failed to resolve hccl_process_group_comm for ACL MC2";

    static GetCommNameFn get_name = []() -> GetCommNameFn {
        void* sym = dlsym(RTLD_DEFAULT, "HcclGetCommName");
        if (!sym) {
            void* hccl = dlopen("libhccl.so", RTLD_LAZY | RTLD_GLOBAL);
            if (hccl) sym = dlsym(hccl, "HcclGetCommName");
        }
        return reinterpret_cast<GetCommNameFn>(sym);
    }();
    CHECK(get_name != nullptr) << "Failed to resolve HcclGetCommName for ACL MC2";

    void* comm = get_comm(group_id);
    CHECK(comm != nullptr) << "Null HcclComm for group_id=" << group_id;
    char name_buf[128] = {0};
    int ret = get_name(comm, name_buf);
    CHECK(ret == 0) << "HcclGetCommName failed: " << ret;
    return cache.emplace(group_id, std::string(name_buf)).first->second.c_str();
}

using MatmulAllReduceGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*,
    const char*, const char*, int64_t, int64_t,
    const aclTensor*, uint64_t*, aclOpExecutor**);
using MatmulAllReduceExecFn = aclnnStatus (*)(
    void*, uint64_t, aclOpExecutor*, const aclrtStream);

using WqMatmulAllReduceGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*,
    const char*, const char*, int64_t, int64_t, int64_t,
    const aclTensor*, uint64_t*, aclOpExecutor**);
using WqMatmulAllReduceExecFn = aclnnStatus (*)(
    void*, uint64_t, aclOpExecutor*, const aclrtStream);

}  // namespace
}  // namespace jittor
"""

_MC2_BF16_SRC = r"""
    static auto get_ws = jt_mc2_resolve_opapi<MatmulAllReduceGetWsFn>(
        "aclnnMatmulAllReduceGetWorkspaceSize");
    static auto exec_fn = jt_mc2_resolve_opapi<MatmulAllReduceExecFn>(
        "aclnnMatmulAllReduce");
    int gid = static_cast<int>(this->data.at("group_id"));
    const char* comm_name = jt_mc2_comm_name(gid);
    int64_t M = in0->shape[0], K = in0->shape[1], N = out0->shape[1];
    int64_t s1[2] = {M, K}, st1[2] = {K, 1};
    int64_t s2[2] = {K, N}, st2[2] = {1, K}, s2_nd[2] = {N, K};
    int64_t so[2] = {M, N}, sto[2] = {N, 1};
    aclTensor* t1 = aclCreateTensor(s1, 2, ACL_BF16, st1, 0, ACL_FORMAT_ND, s1, 2, in0_p);
    aclTensor* t2 = aclCreateTensor(s2, 2, ACL_BF16, st2, 0, ACL_FORMAT_ND, s2_nd, 2, in1_p);
    aclTensor* to = aclCreateTensor(so, 2, ACL_BF16, sto, 0, ACL_FORMAT_ND, so, 2, out0_p);
    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    auto st = get_ws(t1, t2, nullptr, comm_name, "sum", 0, 1, to, &ws_size, &exec);
    CHECK(st == ACL_SUCCESS) << "aclnnMatmulAllReduceGetWorkspaceSize failed: " << st;
    void* ws = ws_size ? mallocWorkSpace(ws_size) : nullptr;
    st = exec_fn(ws, ws_size, exec, acl_current_stream());
    CHECK(st == ACL_SUCCESS) << "aclnnMatmulAllReduce failed: " << st;
    aclDestroyTensor(t1);
    aclDestroyTensor(t2);
    aclDestroyTensor(to);
"""

_MC2_W8A16_NZ_SRC = r"""
    static auto get_ws = jt_mc2_resolve_opapi<WqMatmulAllReduceGetWsFn>(
        "aclnnWeightQuantMatmulAllReduceGetWorkspaceSize");
    static auto exec_fn = jt_mc2_resolve_opapi<WqMatmulAllReduceExecFn>(
        "aclnnWeightQuantMatmulAllReduce");
    int gid = static_cast<int>(this->data.at("group_id"));
    const char* comm_name = jt_mc2_comm_name(gid);
    int64_t M = in0->shape[0], K = in0->shape[1], N = out0->shape[1];
    int64_t s1[2] = {M, K}, st1[2] = {K, 1};
    int64_t s2[2] = {K, N}, st2[2] = {1, K};
    int64_t s2_stor[4] = {in1->shape[0], in1->shape[1], in1->shape[2], in1->shape[3]};
    int64_t sc_s[1] = {N}, sc_st[1] = {1};
    int64_t so[2] = {M, N}, sto[2] = {N, 1};
    aclTensor* t1 = aclCreateTensor(s1, 2, ACL_BF16, st1, 0, ACL_FORMAT_ND, s1, 2, in0_p);
    aclTensor* t2 = aclCreateTensor(s2, 2, ACL_INT8, st2, 0, ACL_FORMAT_FRACTAL_NZ, s2_stor, 4, in1_p);
    aclTensor* ts = aclCreateTensor(sc_s, 1, ACL_BF16, sc_st, 0, ACL_FORMAT_ND, sc_s, 1, in2_p);
    aclTensor* tof = aclCreateTensor(sc_s, 1, ACL_BF16, sc_st, 0, ACL_FORMAT_ND, sc_s, 1, in3_p);
    aclTensor* to = aclCreateTensor(so, 2, ACL_BF16, sto, 0, ACL_FORMAT_ND, so, 2, out0_p);
    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    auto st = get_ws(
        t1, t2, nullptr, ts, tof, nullptr,
        comm_name, "sum", 0, 1, 0, to, &ws_size, &exec);
    CHECK(st == ACL_SUCCESS) << "aclnnWeightQuantMatmulAllReduceGetWorkspaceSize failed: " << st;
    void* ws = ws_size ? mallocWorkSpace(ws_size) : nullptr;
    st = exec_fn(ws, ws_size, exec, acl_current_stream());
    CHECK(st == ACL_SUCCESS) << "aclnnWeightQuantMatmulAllReduce failed: " << st;
    aclDestroyTensor(t1);
    aclDestroyTensor(t2);
    aclDestroyTensor(ts);
    aclDestroyTensor(tof);
    aclDestroyTensor(to);
"""


def has_acl_mc2() -> bool:
    """Return whether Ascend 910B CANN MC2 Matmul+AllReduce ops are available."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    return (
        soc_name().startswith("Ascend910B")
        and optional_aclnn_available("aclnnMatmulAllReduceGetWorkspaceSize")
        and optional_aclnn_available("aclnnMatmulAllReduce")
        and optional_aclnn_available("aclnnWeightQuantMatmulAllReduceGetWorkspaceSize")
        and optional_aclnn_available("aclnnWeightQuantMatmulAllReduce")
    )


def _prepare_mc2_input(x, out_features, group_id, label):
    gid = int(group_id)
    if gid < 0:
        raise ValueError(f"{label} requires non-negative group_id, got {gid}")
    out_n = int(out_features)
    if canonical_dtype_name(x.dtype) != "bfloat16":
        raise TypeError(f"{label} x must be bfloat16, got {x.dtype}")
    orig_shape = tuple(int(d) for d in x.shape)
    if not orig_shape:
        raise ValueError(f"{label} requires at least 1D input")
    k_dim = orig_shape[-1]
    if k_dim % 16 != 0 or out_n % 32 != 0:
        raise ValueError(f"{label} requires K%16==0 and N%32==0, got K={k_dim}, N={out_n}")
    m_dim = 1
    for dim in orig_shape[:-1]:
        m_dim *= dim
    return gid, out_n, orig_shape, m_dim, k_dim


def acl_bf16_matmul_all_reduce(x, w_nd, out_features, group_id=0):
    """Lossless BF16 Matmul + HCCL AllReduce via CANN aclnnMatmulAllReduce."""
    gid, out_n, orig_shape, m_dim, k_dim = _prepare_mc2_input(
        x, out_features, group_id, "acl_bf16_matmul_all_reduce"
    )
    if canonical_dtype_name(w_nd.dtype) != "bfloat16" or len(w_nd.shape) != 2:
        raise TypeError(
            f"BF16 MC2 weight must be 2D bfloat16 [N, K], got {w_nd.dtype} {tuple(w_nd.shape)}"
        )
    if int(w_nd.shape[0]) != out_n or int(w_nd.shape[1]) != k_dim:
        raise ValueError(
            f"BF16 MC2 weight shape mismatch: expected ({out_n}, {k_dim}), got {tuple(w_nd.shape)}"
        )
    if m_dim == 0:
        return jt.empty(orig_shape[:-1] + (out_n,), dtype="bfloat16")
    x2d = x.reshape((m_dim, k_dim)).contiguous()
    if not (hasattr(w_nd, "_storage_is_contiguous") and w_nd._storage_is_contiguous()):
        w_nd = w_nd.contiguous()
    out2d = jt.code(
        (m_dim, out_n),
        "bfloat16",
        [x2d, w_nd],
        cuda_header=_MC2_HDR,
        cuda_src=_MC2_BF16_SRC,
        data={"group_id": float(gid)},
        backend="acl",
    )
    return out2d if len(orig_shape) == 2 else out2d.reshape(orig_shape[:-1] + (out_n,))


def acl_w8a16_nz_matmul_all_reduce(x, w_i8_nz, scale, offset, out_features, group_id=0):
    """Fused W8A16 FRACTAL_NZ Matmul + HCCL AllReduce via CANN MC2."""
    gid, out_n, orig_shape, m_dim, k_dim = _prepare_mc2_input(
        x, out_features, group_id, "acl_w8a16_nz_matmul_all_reduce"
    )
    expected_nz = ((k_dim + 31) // 32, (out_n + 15) // 16, 16, 32)
    if (canonical_dtype_name(w_i8_nz.dtype) != "int8"
            or len(w_i8_nz.shape) != 4
            or tuple(int(d) for d in w_i8_nz.shape) != expected_nz):
        raise TypeError(
            f"MC2 weight must be 4D int8 FRACTAL_NZ {expected_nz}, "
            f"got {w_i8_nz.dtype} {tuple(w_i8_nz.shape)}"
        )
    if canonical_dtype_name(scale.dtype) != "bfloat16" or int(scale.numel()) != out_n:
        raise ValueError(
            f"MC2 scale must be bfloat16 of size {out_n}, got {scale.dtype} {tuple(scale.shape)}"
        )
    if canonical_dtype_name(offset.dtype) != "bfloat16" or int(offset.numel()) != out_n:
        raise ValueError(
            f"MC2 offset must be bfloat16 of size {out_n}, got {offset.dtype} {tuple(offset.shape)}"
        )
    if m_dim == 0:
        return jt.empty(orig_shape[:-1] + (out_n,), dtype="bfloat16")
    x2d = x.reshape((m_dim, k_dim)).contiguous()
    if not w_i8_nz._storage_is_contiguous():
        w_i8_nz = w_i8_nz.contiguous()
    if not scale._storage_is_contiguous():
        scale = scale.contiguous()
    if not offset._storage_is_contiguous():
        offset = offset.contiguous()
    out2d = jt.code(
        (m_dim, out_n),
        "bfloat16",
        [x2d, w_i8_nz, scale, offset],
        cuda_header=_MC2_HDR,
        cuda_src=_MC2_W8A16_NZ_SRC,
        data={"group_id": float(gid)},
        backend="acl",
    )
    return out2d if len(orig_shape) == 2 else out2d.reshape(orig_shape[:-1] + (out_n,))
