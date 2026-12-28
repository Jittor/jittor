"""Ascend 910B INT8 FRACTAL_NZ quantized linear primitives (W8A16_NZ + dynamic W8A8_NZ).

Packs a 2D BF16 weight ``[N, K]`` once into a single 4D INT8 FRACTAL_NZ buffer
``[N // 32, K // 16, 16, 32]`` (logical ``[K, N]``) plus a 1D per-output-channel
scale ``[N]``. That single weight representation supports both:

- **W8A16_NZ** (``aclnnWeightQuantBatchMatmulV2``): BF16 activations with zero
  activation quantization error and low launch overhead for decode (``M <= 64``).
- **Dynamic W8A8_NZ** (``aclnnDynamicQuant`` + ``aclnnQuantMatmulWeightNz``):
  per-token dynamic INT8 activations with INT8 Cube throughput for prefill
  (``M > 64``).

All optional CANN 8.5+ symbols are resolved dynamically via ``dlsym`` and all
dimensions are read at runtime (zero per-shape JIT recompilation; compatible
with ``capture_step`` ACLGraph capture and replay).
"""

import math

import jittor as jt

from ._code import canonical_dtype_name
from .._soc import optional_aclnn_available, soc_name


def _a512(n: int) -> int:
    return (n + 511) & ~511


def _op_pair_available(op_name: str) -> bool:
    return (
        optional_aclnn_available(f"{op_name}GetWorkspaceSize")
        and optional_aclnn_available(op_name)
    )


_QUANT_LINEAR_HDR = r"""
#include <dlfcn.h>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"

namespace jittor {
namespace {

struct JtAclTensorGuard {
    aclTensor* t = nullptr;
    JtAclTensorGuard() = default;
    explicit JtAclTensorGuard(aclTensor* p) : t(p) {
        CHECK(t != nullptr) << "aclCreateTensor failed";
    }
    ~JtAclTensorGuard() {
        if (t != nullptr) aclDestroyTensor(t);
    }
    JtAclTensorGuard(const JtAclTensorGuard&) = delete;
    JtAclTensorGuard& operator=(const JtAclTensorGuard&) = delete;
    operator aclTensor*() const { return t; }
};

template <typename Fn>
static Fn jt_qlin_resolve_opapi(const char* name) {
    void* sym = dlsym(RTLD_DEFAULT, name);
    if (!sym) {
        static void* opapi = dlopen("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
        if (opapi) sym = dlsym(opapi, name);
    }
    CHECK(sym != nullptr) << "ACL quantized linear requires CANN symbol " << name;
    return reinterpret_cast<Fn>(sym);
}

using QLinExecFn = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

using DynQuantGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    uint64_t*, aclOpExecutor**);

using QmmWeightNzGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, bool, bool, int64_t, aclTensor*,
    uint64_t*, aclOpExecutor**);

using WqBmmV2GetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, int, const aclTensor*,
    uint64_t*, aclOpExecutor**);

}  // namespace
}  // namespace jittor
"""

_DYN_QUANT_SRC = r"""
    static auto dq_ws = jt_qlin_resolve_opapi<DynQuantGetWsFn>(
        "aclnnDynamicQuantGetWorkspaceSize");
    static auto dq_ex = jt_qlin_resolve_opapi<QLinExecFn>("aclnnDynamicQuant");

    int64_t M = in0->shape[0], K = in0->shape[1];
    aclDataType x_dt = (in0->dtype() == ns_float16) ? ACL_FLOAT16 : ACL_BF16;
    int64_t sx[2] = {M, K}, stx[2] = {K, 1};
    int64_t sm[1] = {M}, stm[1] = {1};
    JtAclTensorGuard tx(aclCreateTensor(sx, 2, x_dt, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p));
    JtAclTensorGuard ty(aclCreateTensor(sx, 2, ACL_INT8, stx, 0, ACL_FORMAT_ND, sx, 2, out0_p));
    JtAclTensorGuard tsc(aclCreateTensor(sm, 1, ACL_FLOAT, stm, 0, ACL_FORMAT_ND, sm, 1, out1_p));
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    auto st = dq_ws(tx, nullptr, ty, tsc, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "aclnnDynamicQuantGetWorkspaceSize failed: " << st;
    st = dq_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
    CHECK(st == ACL_SUCCESS) << "aclnnDynamicQuant failed: " << st;
"""

_INT8_LINEAR_W8A16_SRC = r"""
    static auto wq_ws = jt_qlin_resolve_opapi<WqBmmV2GetWsFn>(
        "aclnnWeightQuantBatchMatmulV2GetWorkspaceSize");
    static auto wq_ex = jt_qlin_resolve_opapi<QLinExecFn>(
        "aclnnWeightQuantBatchMatmulV2");

    int64_t M = in0->shape[0], K = in0->shape[1], N = in2->shape[0];
    int64_t sx[2] = {M, K}, stx[2] = {K, 1};
    int64_t sn[1] = {N}, stn[1] = {1};
    int64_t sy[2] = {M, N}, sty[2] = {N, 1};
    int64_t sw[2] = {K, N}, stw[2] = {N, 1};
    int64_t sws[4] = {in1->shape[0], in1->shape[1], in1->shape[2], in1->shape[3]};

    JtAclTensorGuard tx(aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p));
    JtAclTensorGuard tw(aclCreateTensor(sw, 2, ACL_INT8, stw, 0, ACL_FORMAT_FRACTAL_NZ, sws, 4, in1_p));
    JtAclTensorGuard twsc(aclCreateTensor(sn, 1, ACL_BF16, stn, 0, ACL_FORMAT_ND, sn, 1, in2_p));
    JtAclTensorGuard ty(aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p));

    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    auto st = wq_ws(tx, tw, twsc, nullptr, nullptr, nullptr, nullptr, 0, ty, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "aclnnWeightQuantBatchMatmulV2GetWorkspaceSize failed: " << st;
    st = wq_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
    CHECK(st == ACL_SUCCESS) << "aclnnWeightQuantBatchMatmulV2 failed: " << st;
"""

_INT8_LINEAR_W8A8_SRC = r"""
    static auto dq_ws = jt_qlin_resolve_opapi<DynQuantGetWsFn>(
        "aclnnDynamicQuantGetWorkspaceSize");
    static auto dq_ex = jt_qlin_resolve_opapi<QLinExecFn>("aclnnDynamicQuant");
    static auto qm_ws = jt_qlin_resolve_opapi<QmmWeightNzGetWsFn>(
        "aclnnQuantMatmulWeightNzGetWorkspaceSize");
    static auto qm_ex = jt_qlin_resolve_opapi<QLinExecFn>("aclnnQuantMatmulWeightNz");

    auto stream = acl_current_stream();
    int64_t M = in0->shape[0], K = in0->shape[1], N = in2->shape[0];
    auto a512 = [](size_t n) -> size_t { return (n + 511) & ~size_t(511); };
    uint8_t* base = reinterpret_cast<uint8_t*>(out1_p);
    size_t xi8_bytes = a512(size_t(M) * size_t(K));
    size_t xsc_bytes = a512(size_t(M) * 4);
    CHECK(xi8_bytes + xsc_bytes <= static_cast<size_t>(out1->num))
        << "ACL W8A8 linear scratch too small";
    void* xi8_p = base;
    void* xsc_p = base + xi8_bytes;

    int64_t sx[2] = {M, K}, stx[2] = {K, 1};
    int64_t sm[1] = {M}, stm[1] = {1};
    int64_t sn[1] = {N}, stn[1] = {1};
    int64_t sy[2] = {M, N}, sty[2] = {N, 1};
    int64_t sw[2] = {K, N}, stw[2] = {N, 1};
    int64_t sws[4] = {in1->shape[0], in1->shape[1], in1->shape[2], in1->shape[3]};

    JtAclTensorGuard txi8(aclCreateTensor(sx, 2, ACL_INT8, stx, 0, ACL_FORMAT_ND, sx, 2, xi8_p));
    JtAclTensorGuard txsc(aclCreateTensor(sm, 1, ACL_FLOAT, stm, 0, ACL_FORMAT_ND, sm, 1, xsc_p));
    {
        JtAclTensorGuard tx(aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p));
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        auto st = dq_ws(tx, nullptr, txi8, txsc, &ws, &ex);
        CHECK(st == ACL_SUCCESS) << "aclnnDynamicQuantGetWorkspaceSize failed: " << st;
        st = dq_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
        CHECK(st == ACL_SUCCESS) << "aclnnDynamicQuant failed: " << st;
    }

    aclDataType wsc_dt = (in2->dtype() == ns_float32) ? ACL_FLOAT : ACL_BF16;
    JtAclTensorGuard tw(aclCreateTensor(sw, 2, ACL_INT8, stw, 0, ACL_FORMAT_FRACTAL_NZ, sws, 4, in1_p));
    JtAclTensorGuard twsc(aclCreateTensor(sn, 1, wsc_dt, stn, 0, ACL_FORMAT_ND, sn, 1, in2_p));
    JtAclTensorGuard ty(aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p));

    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    auto st = qm_ws(
        txi8, tw, txsc, twsc, nullptr, nullptr, nullptr, nullptr,
        nullptr, false, false, 0, ty, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "aclnnQuantMatmulWeightNzGetWorkspaceSize failed: " << st;
    st = qm_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "aclnnQuantMatmulWeightNz failed: " << st;
"""


def _check_positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def has_acl_w8a8_linear() -> bool:
    """Return whether Ascend 910B dynamic W8A8 FRACTAL_NZ linear ops are available."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    return (
        soc_name().startswith("Ascend910B")
        and _op_pair_available("aclnnDynamicQuant")
        and _op_pair_available("aclnnQuantMatmulWeightNz")
    )


def has_acl_w8a16_linear() -> bool:
    """Return whether Ascend 910B W8A16 FRACTAL_NZ linear op is available."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    return (
        soc_name().startswith("Ascend910B")
        and _op_pair_available("aclnnWeightQuantBatchMatmulV2")
    )


def acl_dynamic_quant(x):
    """Per-token symmetric dynamic INT8 quantization via CANN ``aclnnDynamicQuant``.

    Args:
        x: BF16 or FP16 tensor of shape ``[..., K]`` (``ndim >= 2``, ``K > 0``).

    Returns:
        Tuple ``(x_int8, x_scale)`` with shapes ``[..., K]`` (``int8``) and
        ``[...]`` (``float32``).
    """
    if not isinstance(x, jt.Var):
        raise TypeError("acl_dynamic_quant expects a Jittor tensor")
    dt = canonical_dtype_name(x.dtype)
    if dt not in ("bfloat16", "float16"):
        raise TypeError(f"acl_dynamic_quant supports bfloat16 or float16 only, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(f"acl_dynamic_quant requires ndim >= 2, got shape {tuple(x.shape)}")
    lead = tuple(int(d) for d in x.shape[:-1])
    k_dim = int(x.shape[-1])
    if k_dim <= 0:
        raise ValueError(f"acl_dynamic_quant requires positive last dim, got {tuple(x.shape)}")
    m_dim = math.prod(lead)
    if m_dim == 0:
        return jt.empty(lead + (k_dim,), dtype="int8"), jt.empty(lead, dtype="float32")
    x_2d = x.reshape((m_dim, k_dim))
    if not x_2d._storage_is_contiguous():
        x_2d = x_2d.contiguous()
    q_2d, sc_1d = jt.code(
        [(m_dim, k_dim), (m_dim,)],
        ["int8", "float32"],
        [x_2d],
        cuda_header=_QUANT_LINEAR_HDR,
        cuda_src=_DYN_QUANT_SRC,
        backend="acl",
    )
    if len(lead) == 1:
        return q_2d, sc_1d
    return q_2d.reshape(lead + (k_dim,)), sc_1d.reshape(lead)


def acl_pack_linear_int8_nz(weight, *, scale_dtype="bfloat16", chunk_rows=4096):
    """Quantize and pack a 2D BF16 weight ``[N, K]`` into INT8 FRACTAL_NZ on device.

    Uses per-output-channel symmetric quantization:
    ``scale[n] = max(max_k |W[n, k]|, 1e-8) / 127``,
    ``q[n, k] = clamp(round(W[n, k] / scale[n]), -127, 127)``.

    Returns ``(weight_nz, weight_scale)`` where ``weight_nz`` has shape
    ``[N // 32, K // 16, 16, 32]`` (``int8``, logical ``[K, N]`` FRACTAL_NZ)
    and ``weight_scale`` has shape ``[N]`` (``bfloat16`` or ``float32``).
    """
    if not isinstance(weight, jt.Var):
        raise TypeError("acl_pack_linear_int8_nz expects a Jittor tensor")
    if scale_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"scale_dtype must be 'bfloat16' or 'float32', got {scale_dtype!r}")
    chunk_rows = _check_positive_int(chunk_rows, "chunk_rows")
    if weight.ndim != 2:
        raise ValueError(f"acl_pack_linear_int8_nz expects 2D weight [N, K], got {tuple(weight.shape)}")
    if canonical_dtype_name(weight.dtype) != "bfloat16":
        raise TypeError(f"acl_pack_linear_int8_nz requires bfloat16 weight, got {weight.dtype}")
    n_dim, k_dim = int(weight.shape[0]), int(weight.shape[1])
    if n_dim <= 0 or k_dim <= 0 or (n_dim % 32) != 0 or (k_dim % 16) != 0:
        raise NotImplementedError(
            f"acl_pack_linear_int8_nz requires positive aligned N%32==0 and K%16==0, got N={n_dim}, K={k_dim}"
        )
    step = max(32, (chunk_rows // 32) * 32)
    with jt.no_grad():
        out_nz = jt.empty((n_dim // 32, k_dim // 16, 16, 32), dtype="int8").stop_grad()
        out_sc = jt.empty((n_dim,), dtype=scale_dtype).stop_grad()
        for r0 in range(0, n_dim, step):
            r1 = min(n_dim, r0 + step)
            rows = r1 - r0
            wf = weight[r0:r1].float32()
            max_res = jt.abs(wf).max(dim=1)
            amax = jt.maximum(max_res[0] if isinstance(max_res, tuple) else max_res, 1e-8)
            sc = amax / 127.0
            q_nk = jt.clamp(jt.round(wf / sc.unsqueeze(1)), -127.0, 127.0).int8()
            q_nz = q_nk.reshape((rows // 32, 32, k_dim // 16, 16)).permute(0, 2, 3, 1)
            out_nz[r0 // 32 : r1 // 32] = q_nz
            out_sc[r0:r1] = sc if scale_dtype == "float32" else sc.bfloat16()
            jt.sync([out_nz, out_sc])
        return out_nz, out_sc


def acl_int8_linear_nz(
    x,
    weight_nz,
    weight_scale,
    in_features,
    out_features,
    bias=None,
    *,
    mode="auto",
    w8a16_max_m=64,
):
    """Run BF16 -> BF16 linear GEMM against a packed INT8 FRACTAL_NZ weight.

    With ``mode="auto"`` (default) and ``bfloat16`` ``weight_scale``:
    - ``M <= w8a16_max_m`` dispatches ``aclnnWeightQuantBatchMatmulV2`` (W8A16_NZ).
    - ``M > w8a16_max_m`` dispatches ``aclnnDynamicQuant`` + ``aclnnQuantMatmulWeightNz`` (W8A8_NZ).

    When ``weight_scale`` is ``float32``, ``mode="auto"`` always selects W8A8_NZ.
    """
    in_features = _check_positive_int(in_features, "in_features")
    out_features = _check_positive_int(out_features, "out_features")
    if (in_features % 16) != 0 or (out_features % 32) != 0:
        raise NotImplementedError(
            f"acl_int8_linear_nz requires K%16==0 and N%32==0, got K={in_features}, N={out_features}"
        )
    if mode not in ("auto", "w8a16_nz", "w8a8_nz"):
        raise ValueError(f"mode must be 'auto', 'w8a16_nz', or 'w8a8_nz', got {mode!r}")
    if type(w8a16_max_m) is not int or w8a16_max_m < 0:
        raise ValueError(f"w8a16_max_m must be a non-negative integer, got {w8a16_max_m!r}")
    if not isinstance(x, jt.Var) or not isinstance(weight_nz, jt.Var) or not isinstance(weight_scale, jt.Var):
        raise TypeError("acl_int8_linear_nz expects Jittor tensors for x, weight_nz, and weight_scale")
    if canonical_dtype_name(x.dtype) != "bfloat16":
        raise TypeError(f"acl_int8_linear_nz requires bfloat16 x, got {x.dtype}")
    if x.ndim < 1 or int(x.shape[-1]) != in_features:
        raise ValueError(f"acl_int8_linear_nz x shape {tuple(x.shape)} incompatible with in_features={in_features}")
    exp_w = (out_features // 32, in_features // 16, 16, 32)
    if (canonical_dtype_name(weight_nz.dtype) != "int8"
            or tuple(int(d) for d in weight_nz.shape) != exp_w
            or not weight_nz._storage_is_contiguous()):
        raise ValueError(
            f"weight_nz must be contiguous int8 {exp_w}, got {weight_nz.dtype} {tuple(weight_nz.shape)}"
        )
    sc_dt = canonical_dtype_name(weight_scale.dtype)
    if (sc_dt not in ("bfloat16", "float32")
            or tuple(int(d) for d in weight_scale.shape) != (out_features,)
            or not weight_scale._storage_is_contiguous()):
        raise ValueError(
            f"weight_scale must be contiguous bfloat16/float32 ({out_features},), "
            f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if mode == "w8a16_nz" and sc_dt != "bfloat16":
        raise ValueError("acl_int8_linear_nz mode='w8a16_nz' requires bfloat16 weight_scale")
    if bias is not None:
        if (not isinstance(bias, jt.Var)
                or canonical_dtype_name(bias.dtype) != "bfloat16"
                or tuple(int(d) for d in bias.shape) != (out_features,)):
            raise ValueError(f"bias must be bfloat16 ({out_features},)")

    lead = tuple(int(d) for d in x.shape[:-1])
    m_dim = math.prod(lead) if lead else 1
    if m_dim == 0:
        return jt.empty(lead + (out_features,), dtype="bfloat16")

    if mode == "w8a8_nz":
        use_w8a8 = True
    elif mode == "w8a16_nz":
        use_w8a8 = False
    else:
        use_w8a8 = (sc_dt != "bfloat16") or (m_dim > w8a16_max_m)

    x_2d = x.reshape((m_dim, in_features))
    if not x_2d._storage_is_contiguous():
        x_2d = x_2d.contiguous()

    if use_w8a8:
        sc_bytes = _a512(m_dim * in_features) + _a512(m_dim * 4)
        y_2d, _ = jt.code(
            [(m_dim, out_features), (sc_bytes,)],
            ["bfloat16", "uint8"],
            [x_2d, weight_nz, weight_scale],
            cuda_header=_QUANT_LINEAR_HDR,
            cuda_src=_INT8_LINEAR_W8A8_SRC,
            backend="acl",
        )
    else:
        y_2d = jt.code(
            [(m_dim, out_features)],
            ["bfloat16"],
            [x_2d, weight_nz, weight_scale],
            cuda_header=_QUANT_LINEAR_HDR,
            cuda_src=_INT8_LINEAR_W8A16_SRC,
            backend="acl",
        )[0]

    out = y_2d if len(lead) == 1 else y_2d.reshape(lead + (out_features,))
    if bias is not None:
        out = out + bias
    return out


__all__ = [
    "acl_dynamic_quant",
    "acl_int8_linear_nz",
    "acl_pack_linear_int8_nz",
    "has_acl_w8a16_linear",
    "has_acl_w8a8_linear",
]
