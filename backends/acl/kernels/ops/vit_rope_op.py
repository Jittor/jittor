"""Ascend 910B fused ViT / arbitrary-even-dim Rotary Position Embedding + optional padding."""

import os

import jittor as jt
from jittor._core.dtypes import dtype_name as canonical_dtype_name
from jittor.backends.acl.kernels._soc import soc_name

_ASCENDC_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "ascendc",
    "vit_rope_pad.cpp",
)

_HEADER_SRC = f"""
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"

namespace jittor {{
namespace {{

using VitRopePadFn = void (*)(
    void*, void*, void*, void*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    uint32_t, void*
);

static std::string jt_vit_rope_read_file(const char* path) {{
    std::ifstream f(path);
    if (!f) return std::string();
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}}

static const std::string& jt_vit_rope_src() {{
    static const std::string src = jt_vit_rope_read_file(R"JTPATH({_ASCENDC_PATH})JTPATH");
    return src;
}}

static VitRopePadFn jt_vit_rope_bf16_fn() {{
    static auto fn = []() -> VitRopePadFn {{
        const std::string& src = jt_vit_rope_src();
        if (src.empty()) return nullptr;
        return reinterpret_cast<VitRopePadFn>(
            acl_compile_ascendc_kernel(
                "acl_asc_vit_rope_pad_bf16_v3",
                src,
                "acl_vit_rope_pad_bf16_launch"
            )
        );
    }}();
    return fn;
}}

static VitRopePadFn jt_vit_rope_fp16_fn() {{
    static auto fn = []() -> VitRopePadFn {{
        const std::string& src = jt_vit_rope_src();
        if (src.empty()) return nullptr;
        return reinterpret_cast<VitRopePadFn>(
            acl_compile_ascendc_kernel(
                "acl_asc_vit_rope_pad_fp16_v3",
                src,
                "acl_vit_rope_pad_fp16_launch"
            )
        );
    }}();
    return fn;
}}

}}  // namespace
}}  // namespace jittor
"""

_BODY_BF16 = r"""
    auto fn = jt_vit_rope_bf16_fn();
    CHECK(fn != nullptr) << "acl_apply_rotary_emb: failed to compile AscendC BF16 kernel";
    int64_t B64 = in0->shape[0];
    int64_t S64 = in0->shape[1];
    int64_t H64 = in0->shape[2];
    int64_t D64 = in0->shape[3];
    int64_t half64 = in1->shape[1];
    int64_t outD64 = out0->shape[3];
    CHECK(B64 > 0 && B64 <= 0x7fffffffLL && S64 > 0 && S64 <= 0x7fffffffLL && H64 > 0 && H64 <= 0x7fffffffLL);
    CHECK(D64 > 0 && half64 > 0 && 2 * half64 <= D64 && outD64 >= D64 && outD64 <= 256);
    CHECK(B64 <= (0x3fffffffffffffffLL / S64));
    int64_t total_bs = B64 * S64;
    CHECK(total_bs <= (0x3fffffffffffffffLL / H64));
    int64_t total_rows = total_bs * H64;
    CHECK(total_rows <= (0x3fffffffffffffffLL / (outD64 * 2)));
    int32_t B = static_cast<int32_t>(B64);
    int32_t S = static_cast<int32_t>(S64);
    int32_t H = static_cast<int32_t>(H64);
    int32_t D = static_cast<int32_t>(D64);
    int32_t half = static_cast<int32_t>(half64);
    int32_t out_D = static_cast<int32_t>(outD64);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t blk = (total_bs < static_cast<int64_t>(cores)) ? static_cast<uint32_t>(total_bs) : cores;
    fn(in0_p, in1_p, in2_p, out0_p, B, S, H, D, half, out_D, blk, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_BODY_FP16 = r"""
    auto fn = jt_vit_rope_fp16_fn();
    CHECK(fn != nullptr) << "acl_apply_rotary_emb: failed to compile AscendC FP16 kernel";
    int64_t B64 = in0->shape[0];
    int64_t S64 = in0->shape[1];
    int64_t H64 = in0->shape[2];
    int64_t D64 = in0->shape[3];
    int64_t half64 = in1->shape[1];
    int64_t outD64 = out0->shape[3];
    CHECK(B64 > 0 && B64 <= 0x7fffffffLL && S64 > 0 && S64 <= 0x7fffffffLL && H64 > 0 && H64 <= 0x7fffffffLL);
    CHECK(D64 > 0 && half64 > 0 && 2 * half64 <= D64 && outD64 >= D64 && outD64 <= 256);
    CHECK(B64 <= (0x3fffffffffffffffLL / S64));
    int64_t total_bs = B64 * S64;
    CHECK(total_bs <= (0x3fffffffffffffffLL / H64));
    int64_t total_rows = total_bs * H64;
    CHECK(total_rows <= (0x3fffffffffffffffLL / (outD64 * 2)));
    int32_t B = static_cast<int32_t>(B64);
    int32_t S = static_cast<int32_t>(S64);
    int32_t H = static_cast<int32_t>(H64);
    int32_t D = static_cast<int32_t>(D64);
    int32_t half = static_cast<int32_t>(half64);
    int32_t out_D = static_cast<int32_t>(outD64);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t blk = (total_bs < static_cast<int64_t>(cores)) ? static_cast<uint32_t>(total_bs) : cores;
    fn(in0_p, in1_p, in2_p, out0_p, B, S, H, D, half, out_D, blk, acl_current_stream());
    acl_ascendc_maybe_sync();
"""


def has_acl_apply_rotary_emb():
    """Return whether Ascend 910B fused ViT rotary embedding is available."""
    if os.environ.get("JT_ACL_FUSED_VIT_ROPE", "1") == "0":
        return False
    if not getattr(jt.compiler, "has_acl", False):
        return False
    return soc_name().startswith("Ascend910B") and os.path.isfile(_ASCENDC_PATH)


def acl_apply_rotary_emb(x, cos, sin, *, interleaved=False, pad_to=0):
    """Fused non-interleaved rotary embedding for arbitrary even dim (incl. D=72).

    Args:
        x: ``[B, S, H, D]`` BF16/FP16 Var on Ascend 910B.
        cos, sin: ``[S, R/2]`` Vars with ``2 * (R/2) <= D``.
        interleaved: must be ``False`` (NeoX half-split rotary).
        pad_to: optional output head_dim >= D (e.g. ``128``) zero-padded on tail.
    """
    if interleaved:
        raise NotImplementedError("acl_apply_rotary_emb currently supports interleaved=False only")
    if not (getattr(jt.flags, "use_cuda", 0) or getattr(jt.flags, "use_acl", 0)):
        raise RuntimeError("acl_apply_rotary_emb requires active ACL backend")
    if not getattr(jt.flags, "no_grad", 0):
        raise RuntimeError("acl_apply_rotary_emb supports inference (no_grad) only")
    if not has_acl_apply_rotary_emb():
        raise RuntimeError("acl_apply_rotary_emb requires Ascend 910B")
    if not (isinstance(x, jt.Var) and isinstance(cos, jt.Var) and isinstance(sin, jt.Var)):
        raise TypeError("x, cos, and sin must be Jittor Vars")
    from jittor._runtime.dispatch import dispatch_context
    for _name, _t in (("x", x), ("cos", cos), ("sin", sin)):
        if dispatch_context(_t).backend != "acl":
            raise ValueError(f"acl_apply_rotary_emb requires ACL device tensors, got {dispatch_context(_t).backend} for {_name}")
    if x.ndim != 4 or cos.ndim != 2 or sin.ndim != 2:
        raise ValueError(f"Expected x[B,S,H,D] and cos/sin[S,R/2], got {x.shape}, {cos.shape}, {sin.shape}")
    dt = canonical_dtype_name(x.dtype)
    if dt not in ("bfloat16", "float16"):
        raise ValueError(f"acl_apply_rotary_emb supports bfloat16/float16 only, got {dt}")
    b, s, h, d = (int(v) for v in x.shape)
    cs_s, half = (int(v) for v in cos.shape)
    if tuple(int(v) for v in sin.shape) != (cs_s, half) or cs_s != s:
        raise ValueError(f"cos/sin shape {cos.shape}/{sin.shape} incompatible with x shape {x.shape}")
    if (
        b <= 0 or s <= 0 or h <= 0 or half <= 0 or 2 * half > d or d > 256
        or b > 0x7FFFFFFF or s > 0x7FFFFFFF or h > 0x7FFFFFFF
    ):
        raise ValueError(f"Invalid dimensions: x={x.shape}, half={half}")
    pad_to = int(pad_to)
    if pad_to < 0 or (pad_to > 0 and pad_to < d) or pad_to > 256:
        raise ValueError(f"Invalid pad_to={pad_to} for head_dim={d}")
    out_d = pad_to if pad_to > d else d
    if b * s * h * out_d * 2 > 0x3FFFFFFFFFFFFFFF:
        raise ValueError(f"Tensor byte extent exceeds int64 kernel bounds: x={x.shape}, out_d={out_d}")
    devs = {
        int(getattr(t, "device_id", -1))
        for t in (x, cos, sin)
        if getattr(t, "device_id", None) is not None and int(getattr(t, "device_id", -1)) >= 0
    }
    if len(devs) > 1:
        raise ValueError("acl_apply_rotary_emb inputs must reside on the same ACL device")

    x_c = x if x._storage_is_contiguous() else x.contiguous()
    c_c = cos.cast(dt) if canonical_dtype_name(cos.dtype) != dt else cos
    s_c = sin.cast(dt) if canonical_dtype_name(sin.dtype) != dt else sin
    c_c = c_c if c_c._storage_is_contiguous() else c_c.contiguous()
    s_c = s_c if s_c._storage_is_contiguous() else s_c.contiguous()

    body = _BODY_BF16 if dt == "bfloat16" else _BODY_FP16
    return jt.code(
        (b, s, h, out_d),
        dt,
        [x_c, c_c, s_c],
        cuda_header=_HEADER_SRC,
        cuda_src=body,
        backend="acl",
    )
