"""Ascend 910B native Gated DeltaNet (GDN) Decode & Chunked WY Prefill operators.

AscendC kernel sources live as standalone ``.cpp`` files under
``backends/acl/kernels/ascendc/`` and are compiled on demand via
``acl_compile_ascendc_kernel`` / ``acl_compile_ascendc_mix_kernel``.
All scalar hyperparameters (``h_k``, ``h_v``, ``qkv_dim``, ``eps``,
``gate_sigmoid``) pass through the CodeOp runtime data channel so every model
and TP rank shares the same compiled operator libraries.
"""

import os
import threading
from pathlib import Path
import numpy as np

import jittor as jt

from ._code import canonical_dtype_name

_ASCENDC_DIR = Path(__file__).resolve().parent.parent / "ascendc"
_GDN_DECODE_PATH = str(_ASCENDC_DIR / "gdn_decode.cpp").replace("\\", "/")
_GDN_PREFILL_V2_PATH = str(_ASCENDC_DIR / "gdn_prefill_v2.cpp").replace("\\", "/")
_GDN_MIX_PATH = str(_ASCENDC_DIR / "gdn_chunk_h_mix.cpp").replace("\\", "/")

_GDN_HEADER = f"""
#include <cstdint>
#include <fstream>
#include <sstream>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"

namespace jittor {{
namespace {{

static string jt_gdn_read_file(const char* path) {{
    std::ifstream ifs(path);
    CHECK(ifs.good()) << "Cannot open AscendC GDN source: " << path;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}}

using GdnConvDecFn = void (*)(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
using GdnDecMegaFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, void*);
using GdnChunkHMixFn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
using GdnConvV2Fn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
using GdnPrepV2Fn = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
using GdnSolveV3Fn = void (*)(void*, void*, void*, void*, uint32_t, uint32_t, void*);
using GdnMulCastFn = void (*)(void*, void*, void*, uint32_t, uint32_t, void*);
using GdnOutV2Fn = void (*)(void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, void*);

static const string& jt_gdn_decode_src() {{
    static const string src = jt_gdn_read_file(R"JTPATH({_GDN_DECODE_PATH})JTPATH");
    return src;
}}
static const string& jt_gdn_prefill_v2_src() {{
    static const string src = jt_gdn_read_file(R"JTPATH({_GDN_PREFILL_V2_PATH})JTPATH");
    return src;
}}
static const string& jt_gdn_mix_src() {{
    static const string src = jt_gdn_read_file(R"JTPATH({_GDN_MIX_PATH})JTPATH");
    return src;
}}

static GdnConvDecFn jt_gdn_conv_dec_fn() {{
    static auto fn = reinterpret_cast<GdnConvDecFn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v5c", jt_gdn_decode_src(), "acl_gdn_conv1d_update_silu_launch"));
    return fn;
}}
static GdnDecMegaFn jt_gdn_dec_mega_fn() {{
    static auto fn = reinterpret_cast<GdnDecMegaFn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v5c", jt_gdn_decode_src(), "acl_gdn_decode_mega_launch"));
    return fn;
}}
static GdnChunkHMixFn jt_gdn_chunk_h_mix_fn() {{
    static auto fn = reinterpret_cast<GdnChunkHMixFn>(
        acl_compile_ascendc_mix_kernel("acl_gdn_chunk_h_mix_v3", jt_gdn_mix_src(), "acl_gdn_chunk_h_mix_v3_launch"));
    return fn;
}}
static GdnConvV2Fn jt_gdn_conv_v2_fn() {{
    static auto fn = reinterpret_cast<GdnConvV2Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6f", jt_gdn_prefill_v2_src(), "acl_gdn_conv1d_prefill_v2_launch"));
    return fn;
}}
static GdnPrepV2Fn jt_gdn_prep_v2_fn() {{
    static auto fn = reinterpret_cast<GdnPrepV2Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6f", jt_gdn_prefill_v2_src(), "acl_gdn_prefill_prep_v2_launch"));
    return fn;
}}
static GdnSolveV3Fn jt_gdn_solve64_v3_fn() {{
    static auto fn = reinterpret_cast<GdnSolveV3Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6f", jt_gdn_prefill_v2_src(), "acl_gdn_solve_tril_64_v3_launch"));
    return fn;
}}
static GdnSolveV3Fn jt_gdn_solve16_split_fn() {{
    static auto fn = reinterpret_cast<GdnSolveV3Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6f", jt_gdn_prefill_v2_src(), "acl_gdn_solve_tril_16_split_launch"));
    return fn;
}}
static GdnMulCastFn jt_gdn_mul_cast_fn() {{
    static auto fn = reinterpret_cast<GdnMulCastFn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6f", jt_gdn_prefill_v2_src(), "acl_gdn_mul_cast_bf16_launch"));
    return fn;
}}
static GdnOutV2Fn jt_gdn_out_v2_fn() {{
    static auto fn = reinterpret_cast<GdnOutV2Fn>(
        acl_compile_ascendc_kernel("acl_asc_gdn_v6f", jt_gdn_prefill_v2_src(), "acl_gdn_prefill_out_norm_v2_launch"));
    return fn;
}}

}}  // namespace
}}  // namespace jittor
"""

_CONV_DEC_SRC = r"""
    auto fn = jt_gdn_conv_dec_fn();
    CHECK(fn != nullptr) << "AscendC gdn conv1d_update_silu compile failed";
    uint32_t B = static_cast<uint32_t>(out0->shape[0]);
    CHECK(in0->shape[0] >= out0->shape[0]);
    uint32_t x_stride = static_cast<uint32_t>(in0->shape[1]);
    uint32_t D = static_cast<uint32_t>(out0->shape[1]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t num_slots = static_cast<uint32_t>(in1->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, out0_p, B, D, x_stride, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_DEC_MEGA_SRC = r"""
    auto fn = jt_gdn_dec_mega_fn();
    CHECK(fn != nullptr) << "AscendC gdn decode_mega compile failed";
    uint32_t B = static_cast<uint32_t>(in0->shape[0]);
    CHECK(in1->shape[0] >= in0->shape[0] && in2->shape[0] >= in0->shape[0]);
    uint32_t H_v = static_cast<uint32_t>(out0->shape[1]);
    uint32_t H_k = static_cast<uint32_t>(this->data.at("h_k"));
    float eps = static_cast<float>(this->data.at("eps"));
    uint32_t gate_sigmoid = static_cast<uint32_t>(this->data.at("gate_sigmoid"));
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t num_slots = static_cast<uint32_t>(in6->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, out0_p,
       B, H_k, H_v, eps, gate_sigmoid, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_CONV_V2_SRC = r"""
    auto fn = jt_gdn_conv_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn conv1d_prefill_v2 compile failed";
    uint32_t N = static_cast<uint32_t>(in4->shape[0]);
    uint32_t num_tc = static_cast<uint32_t>(in6->shape[0]);
    uint32_t x_stride = static_cast<uint32_t>(in0->shape[1]);
    uint32_t D = static_cast<uint32_t>(out0->shape[1]);
    uint32_t num_slots = static_cast<uint32_t>(in1->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, out0_p,
       N, num_tc, D, x_stride, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_CONV_V2_MIXED_SRC = r"""
    (void)in9_p;
    auto fn = jt_gdn_conv_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn conv1d_prefill_v2 compile failed";
    uint32_t N = static_cast<uint32_t>(in4->shape[0]);
    uint32_t num_tc = static_cast<uint32_t>(in6->shape[0]);
    uint32_t x_stride = static_cast<uint32_t>(in0->shape[1]);
    uint32_t D = static_cast<uint32_t>(out0->shape[1]);
    uint32_t num_slots = static_cast<uint32_t>(in1->shape[0]);
    uint64_t row_off = static_cast<uint64_t>(in9->shape[0]);
    CHECK(static_cast<uint64_t>(in0->shape[0]) >= row_off + static_cast<uint64_t>(out0->shape[0]));
    auto* x_pf = in0_p + row_off * static_cast<uint64_t>(x_stride);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(x_pf, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, in8_p, out0_p,
       N, num_tc, D, x_stride, num_slots, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_PREP_V2_SRC = r"""
    auto fn = jt_gdn_prep_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn prefill_prep_v2 compile failed";
    uint32_t TotalNC = static_cast<uint32_t>(in4->shape[0]);
    uint32_t H_k = static_cast<uint32_t>(this->data.at("h_k"));
    uint32_t H_v = static_cast<uint32_t>(this->data.at("h_v"));
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
       out0_p, out1_p, out2_p, out3_p, out4_p, out5_p, out6_p, out7_p, out8_p,
       H_k, H_v, TotalNC, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_PREP_V2_MIXED_SRC = r"""
    (void)in6_p;
    auto fn = jt_gdn_prep_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn prefill_prep_v2 compile failed";
    uint32_t TotalNC = static_cast<uint32_t>(in4->shape[0]);
    uint32_t H_k = static_cast<uint32_t>(this->data.at("h_k"));
    uint32_t H_v = static_cast<uint32_t>(this->data.at("h_v"));
    uint64_t row_off = static_cast<uint64_t>(in6->shape[0]);
    CHECK(static_cast<uint64_t>(in1->shape[0]) >= row_off + static_cast<uint64_t>(in0->shape[0]));
    auto* ba_pf = in1_p + row_off * static_cast<uint64_t>(2u * H_v);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, ba_pf, in2_p, in3_p, in4_p, in5_p,
       out0_p, out1_p, out2_p, out3_p, out4_p, out5_p, out6_p, out7_p, out8_p,
       H_k, H_v, TotalNC, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_SOLVE64_V3_SRC = r"""
    auto fn = jt_gdn_solve64_v3_fn();
    CHECK(fn != nullptr) << "AscendC gdn solve_tril_64_v3 compile failed";
    uint32_t M = static_cast<uint32_t>(in0->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, out0_p, out1_p, M, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_SOLVE16_SPLIT_SRC = r"""
    auto fn = jt_gdn_solve16_split_fn();
    CHECK(fn != nullptr) << "AscendC gdn solve_tril_16_split compile failed";
    uint32_t M = static_cast<uint32_t>(in0->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, out0_p, out1_p, M, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_CHUNK_H_MIX_SRC = r"""
    auto fn = jt_gdn_chunk_h_mix_fn();
    CHECK(fn != nullptr) << "AscendC MIX Cube chunk_h compile failed";
    uint32_t H_v = static_cast<uint32_t>(in0->shape[0]);
    uint32_t TotalNC = static_cast<uint32_t>(in0->shape[1]);
    uint32_t N = static_cast<uint32_t>(in5->shape[0]);
    uint32_t num_slots = static_cast<uint32_t>(in7->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
       out0_p, out1_p, in7_p, in8_p, N, H_v, TotalNC, num_slots, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_CHUNK_H_MIX_DEP_SRC = r"""
    (void)in9_p;
    auto fn = jt_gdn_chunk_h_mix_fn();
    CHECK(fn != nullptr) << "AscendC MIX Cube chunk_h compile failed";
    uint32_t H_v = static_cast<uint32_t>(in0->shape[0]);
    uint32_t TotalNC = static_cast<uint32_t>(in0->shape[1]);
    uint32_t N = static_cast<uint32_t>(in5->shape[0]);
    uint32_t num_slots = static_cast<uint32_t>(in7->shape[0]);
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
       out0_p, out1_p, in7_p, in8_p, N, H_v, TotalNC, num_slots, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_MUL_CAST_BF16_SRC = r"""
    auto fn = jt_gdn_mul_cast_fn();
    CHECK(fn != nullptr) << "AscendC gdn mul_cast_bf16 compile failed";
    uint32_t M = static_cast<uint32_t>(in0->shape[0]);
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, out0_p, M, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_OUT_V2_SRC = r"""
    auto fn = jt_gdn_out_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn prefill_out_norm_v2 compile failed";
    uint32_t TotalNC = static_cast<uint32_t>(in4->shape[0]);
    uint32_t H_v = static_cast<uint32_t>(this->data.at("h_v"));
    uint32_t qkv_dim = static_cast<uint32_t>(this->data.at("qkv_dim"));
    float eps = static_cast<float>(this->data.at("eps"));
    uint32_t gate_sigmoid = static_cast<uint32_t>(this->data.at("gate_sigmoid"));
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p,
       H_v, TotalNC, qkv_dim, eps, gate_sigmoid, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_OUT_V2_MIXED_SRC = r"""
    auto fn = jt_gdn_out_v2_fn();
    CHECK(fn != nullptr) << "AscendC gdn prefill_out_norm_v2 compile failed";
    uint32_t TotalNC = static_cast<uint32_t>(in4->shape[0]);
    uint32_t H_v = static_cast<uint32_t>(this->data.at("h_v"));
    uint32_t qkv_dim = static_cast<uint32_t>(this->data.at("qkv_dim"));
    float eps = static_cast<float>(this->data.at("eps"));
    uint32_t gate_sigmoid = static_cast<uint32_t>(this->data.at("gate_sigmoid"));
    uint64_t row_off = static_cast<uint64_t>(in6->shape[0]);
    uint64_t qkvz_stride = static_cast<uint64_t>(qkv_dim) + static_cast<uint64_t>(H_v) * 128u;
    CHECK(static_cast<uint64_t>(out0->shape[0]) >= row_off);
    CHECK(static_cast<uint64_t>(in2->shape[0]) == static_cast<uint64_t>(out0->shape[0]));
    CHECK(static_cast<uint64_t>(in6->size) == row_off * static_cast<uint64_t>(H_v) * 128u * sizeof(uint16_t));
    if (in6->size > 0) {
        CHECK(aclrtMemcpyAsync(out0_p, in6->size, in6_p, in6->size,
                               ACL_MEMCPY_DEVICE_TO_DEVICE, acl_current_stream()) == ACL_SUCCESS);
    }
    auto* qkvz_pf = in2_p + row_off * qkvz_stride;
    auto* out_pf = out0_p + row_off * static_cast<uint64_t>(H_v) * 128u;
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    fn(in0_p, in1_p, qkvz_pf, in3_p, in4_p, in5_p, out_pf,
       H_v, TotalNC, qkv_dim, eps, gate_sigmoid, cores, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_MIX_WS_BY_DEVICE = {}


def _has_bisheng_toolchain() -> bool:
    asc_home = (
        os.environ.get("ASCEND_TOOLKIT_HOME")
        or os.environ.get("ASCEND_HOME_PATH")
        or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    return os.access(os.path.join(asc_home, "bin", "bisheng"), os.X_OK)


def _get_mix_ws(ref_tensor=None):
    if not _has_bisheng_toolchain():
        return None
    dev = int(getattr(ref_tensor, "device_id", -1)) if ref_tensor is not None else -1
    if dev < 0 and ref_tensor is not None:
        try:
            ctx = jt.core.dispatch_context([ref_tensor])
            if ctx[0] in ("acl", "acl_legacy"):
                dev = int(ctx[1])
        except Exception:
            dev = -1
    if dev < 0:
        dev = int(getattr(getattr(jt, "runtime", None), "device_id", 0) or 0)
    ws = _MIX_WS_BY_DEVICE.get(dev)
    if ws is None:
        with jt.runtime.scope(device_id=dev, keep_graph=0):
            ws = jt.empty((20 * 96 * 1024,), dtype="uint8").stop_grad()
            jt.sync([ws])
        if len(_MIX_WS_BY_DEVICE) > 16:
            _MIX_WS_BY_DEVICE.clear()
        _MIX_WS_BY_DEVICE[dev] = ws
    return ws


_GDN_PLAN_META_LOCK = threading.RLock()
_GDN_PLAN_META = {}


class GdnPrefillPlan(tuple):
    """Immutable 10-tuple prefill plan carrying host-side bounds without __dict__."""

    __slots__ = ()

    def __new__(cls, items, max_slot, total_tokens, num_seqs):
        ms = int(max_slot)
        tt = int(total_tokens)
        ns = int(num_seqs)
        obj = super().__new__(cls, items)
        with _GDN_PLAN_META_LOCK:
            _GDN_PLAN_META[id(obj)] = (ms, tt, ns, False, None)
        return obj

    def __del__(self, _meta=_GDN_PLAN_META, _lock=_GDN_PLAN_META_LOCK):
        with _lock:
            _meta.pop(id(self), None)

    @property
    def max_slot(self):
        with _GDN_PLAN_META_LOCK:
            entry = _GDN_PLAN_META.get(id(self))
        if entry is None:
            raise AttributeError("max_slot")
        return entry[0]

    @property
    def total_tokens(self):
        with _GDN_PLAN_META_LOCK:
            entry = _GDN_PLAN_META.get(id(self))
        if entry is None:
            raise AttributeError("total_tokens")
        return entry[1]

    @property
    def num_seqs(self):
        with _GDN_PLAN_META_LOCK:
            entry = _GDN_PLAN_META.get(id(self))
        if entry is None:
            raise AttributeError("num_seqs")
        return entry[2]


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _validate_gdn_common(
    mixed_qkvz,
    ba,
    conv_state,
    conv_w_4d,
    a_log,
    dt_bias,
    norm_w,
    ssm_state,
    num_k_heads,
    num_v_heads,
    label,
):
    if (isinstance(num_k_heads, bool) or not isinstance(num_k_heads, int)
            or isinstance(num_v_heads, bool) or not isinstance(num_v_heads, int)
            or num_k_heads <= 0 or num_v_heads <= 0 or (num_v_heads % num_k_heads) != 0):
        raise ValueError(
            f"{label} requires positive int heads with num_v_heads % num_k_heads == 0, "
            f"got H_k={num_k_heads!r}, H_v={num_v_heads!r}"
        )
    hk, hv, hd = int(num_k_heads), int(num_v_heads), 128
    qkv_dim = (2 * hk + hv) * hd
    min_qkvz_cols = qkv_dim + hv * hd
    if ((min_qkvz_cols - hd) // 16) > 65535:
        raise ValueError(
            f"{label} head configuration exceeds AscendC uint16 DMA stride limit: "
            f"H_k={hk}, H_v={hv}, qkvz_cols={min_qkvz_cols}"
        )

    for name, tensor, expected_dt in (
        ("mixed_qkvz", mixed_qkvz, "bfloat16"),
        ("ba", ba, "bfloat16"),
        ("conv_state", conv_state, "bfloat16"),
        ("conv_w_4d", conv_w_4d, "bfloat16"),
        ("a_log", a_log, "float32"),
        ("dt_bias", dt_bias, "bfloat16"),
        ("norm_w", norm_w, "bfloat16"),
        ("ssm_state", ssm_state, "float32"),
    ):
        dt = canonical_dtype_name(tensor.dtype)
        if dt != expected_dt:
            raise TypeError(f"{label} {name} must be {expected_dt}, got {dt}")

    if len(mixed_qkvz.shape) != 2 or int(mixed_qkvz.shape[1]) != min_qkvz_cols:
        raise ValueError(
            f"{label} mixed_qkvz must be 2D [T, {min_qkvz_cols}], got {tuple(mixed_qkvz.shape)}"
        )
    t_dim = int(mixed_qkvz.shape[0])
    if len(ba.shape) != 2 or tuple(int(d) for d in ba.shape) != (t_dim, 2 * hv):
        raise ValueError(f"{label} ba must be ({t_dim}, {2 * hv}), got {tuple(ba.shape)}")
    if len(conv_w_4d.shape) != 2 or tuple(int(d) for d in conv_w_4d.shape) != (4, qkv_dim):
        raise ValueError(f"{label} conv_w_4d must be (4, {qkv_dim}), got {tuple(conv_w_4d.shape)}")
    if len(a_log.shape) != 1 or int(a_log.shape[0]) != hv:
        raise ValueError(f"{label} a_log must be ({hv},), got {tuple(a_log.shape)}")
    if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != hv:
        raise ValueError(f"{label} dt_bias must be ({hv},), got {tuple(dt_bias.shape)}")
    if len(norm_w.shape) != 1 or int(norm_w.shape[0]) != hd:
        raise ValueError(f"{label} norm_w must be ({hd},), got {tuple(norm_w.shape)}")

    if (len(conv_state.shape) != 3 or int(conv_state.shape[0]) <= 0
            or int(conv_state.shape[1]) != 3 or int(conv_state.shape[2]) != qkv_dim):
        raise ValueError(
            f"{label} conv_state must be [num_slots>0, 3, {qkv_dim}], got {tuple(conv_state.shape)}"
        )
    if (len(ssm_state.shape) != 4 or int(ssm_state.shape[0]) <= 0
            or tuple(int(d) for d in ssm_state.shape[1:]) != (hv, hd, hd)):
        raise ValueError(
            f"{label} ssm_state must be [num_slots>0, {hv}, {hd}, {hd}], got {tuple(ssm_state.shape)}"
        )
    if int(conv_state.shape[0]) != int(ssm_state.shape[0]):
        raise ValueError(
            f"{label} conv_state and ssm_state must have matching slot counts, "
            f"got {int(conv_state.shape[0])} vs {int(ssm_state.shape[0])}"
        )
    # In-place mutated state pools must already be contiguous; copying a view
    # inside jt.code would silently drop the updated state.
    if not conv_state._storage_is_contiguous():
        raise ValueError(f"{label} conv_state must be contiguous for in-place update")
    if not ssm_state._storage_is_contiguous():
        raise ValueError(f"{label} ssm_state must be contiguous for in-place update")

    devs = set()
    for tensor in (mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state):
        d_id = int(getattr(tensor, "device_id", -1))
        if d_id >= 0:
            devs.add(d_id)
    if len(devs) > 1:
        raise ValueError(f"{label} tensors must reside on the same device, got devices {sorted(devs)}")

    if not mixed_qkvz._storage_is_contiguous():
        mixed_qkvz = mixed_qkvz.contiguous()
    if not ba._storage_is_contiguous():
        ba = ba.contiguous()
    if not conv_w_4d._storage_is_contiguous():
        conv_w_4d = conv_w_4d.contiguous()
    if not a_log._storage_is_contiguous():
        a_log = a_log.contiguous()
    if not dt_bias._storage_is_contiguous():
        dt_bias = dt_bias.contiguous()
    if not norm_w._storage_is_contiguous():
        norm_w = norm_w.contiguous()
    return mixed_qkvz, ba, conv_w_4d, a_log, dt_bias, norm_w, t_dim, hk, hv, qkv_dim, devs


def _check_gdn_prefill_max_slot(max_slot, conv_state, ssm_state):
    limits = []
    if conv_state is not None:
        limits.append(int(conv_state.shape[0]))
    if ssm_state is not None:
        limits.append(int(ssm_state.shape[0]))
    if not limits:
        return
    max_slots = min(limits)
    if int(max_slot) >= max_slots:
        raise IndexError(
            f"GDN prefill state slot {int(max_slot)} out of bounds for pool size {max_slots}"
        )


def _check_gdn_prefill_slots(state_idx_list, conv_state, ssm_state):
    limits = []
    if conv_state is not None:
        limits.append(int(conv_state.shape[0]))
    if ssm_state is not None:
        limits.append(int(ssm_state.shape[0]))
    if not limits:
        return
    max_slots = min(limits)
    for slot in state_idx_list:
        s = int(slot)
        if s >= max_slots:
            raise IndexError(f"GDN prefill state slot {s} out of bounds for pool size {max_slots}")


def acl_gdn_build_prefill_plan(cu_seqlens, state_idx_list, has_init_list):
    """Build reusable chunk/tile dispatch metadata for :func:`acl_gdn_prefill_chunked`."""
    cu_list = [int(v) for v in cu_seqlens]
    idx_list = [int(v) for v in state_idx_list]
    init_list = [1 if int(v) != 0 else 0 for v in has_init_list]
    n_seq = len(idx_list)
    if len(cu_list) != n_seq + 1:
        raise ValueError(
            f"GDN prefill plan requires len(cu_seqlens) == len(state_idx_list) + 1, "
            f"got {len(cu_list)} vs {n_seq}"
        )
    if len(init_list) != n_seq:
        raise ValueError(
            f"GDN prefill plan requires len(has_init_list) == len(state_idx_list), "
            f"got {len(init_list)} vs {n_seq}"
        )
    if cu_list[0] != 0:
        raise ValueError(f"GDN prefill plan requires cu_seqlens[0] == 0, got {cu_list[0]}")
    seen_valid_slots = set()
    for s in idx_list:
        if s < _INT32_MIN or s > _INT32_MAX:
            raise ValueError(f"GDN prefill state index out of int32 range: {s}")
        if s >= 0:
            if s in seen_valid_slots:
                raise ValueError(
                    f"GDN prefill state indices must be unique for valid slots to avoid concurrent writes, got duplicate {s}"
                )
            seen_valid_slots.add(s)
    bt, tw = 64, 16
    c_start, c_len, seq_chunk_cu = [], [], [0]
    tc_seq, tc_pos, tc_len = [], [], []
    for r in range(n_seq):
        s0, s1 = cu_list[r], cu_list[r + 1]
        if s0 < 0 or s1 < s0 or s1 > _INT32_MAX:
            raise ValueError(
                f"GDN prefill cu_seqlens must be non-decreasing int32 values, got [{s0}, {s1}] at seq {r}"
            )
        seq_len = s1 - s0
        nc = (seq_len + bt - 1) // bt
        for ci in range(nc):
            c_start.append(s0 + ci * bt)
            c_len.append(min(bt, seq_len - ci * bt))
        seq_chunk_cu.append(seq_chunk_cu[-1] + nc)
        ntc = (seq_len + tw - 1) // tw
        for ti in range(ntc):
            tc_seq.append(r)
            tc_pos.append(s0 + ti * tw)
            tc_len.append(min(tw, seq_len - ti * tw))
    total_nc = seq_chunk_cu[-1]
    total_tokens = cu_list[-1]
    max_slot = max(idx_list, default=-1)
    np_arrays = (
        np.asarray(cu_list, dtype=np.int32),
        np.asarray(idx_list, dtype=np.int32),
        np.asarray(init_list, dtype=np.int32),
        np.asarray(c_start, dtype=np.int32),
        np.asarray(c_len, dtype=np.int32),
        np.asarray(seq_chunk_cu, dtype=np.int32),
        np.asarray(tc_seq, dtype=np.int32),
        np.asarray(tc_pos, dtype=np.int32),
        np.asarray(tc_len, dtype=np.int32),
    )
    public_items = tuple(jt.array(a) for a in np_arrays) + (total_nc,)
    # Keep unexposed device copies in _GDN_PLAN_META so in-place mutations to the
    # caller-visible tuple elements can never corrupt kernel descriptors.
    private_items = tuple(jt.array(a.copy()) for a in np_arrays) + (total_nc,)
    plan = GdnPrefillPlan(
        public_items,
        max_slot=max_slot,
        total_tokens=total_tokens,
        num_seqs=n_seq,
    )
    with _GDN_PLAN_META_LOCK:
        _GDN_PLAN_META[id(plan)] = (int(max_slot), int(total_tokens), int(n_seq), True, private_items)
    return plan


def _chunk_h_jittor_fallback(
    w_m, u_m, k_decay_bt_hd, g_exp_last_pad, seq_chunk_cu, state_idx_list, has_init_list, ssm_state
):
    """Pure Jittor Cube recurrence fallback matching ``acl_gdn_chunk_h_mix_kernel``."""
    _check_gdn_prefill_slots(state_idx_list, None, ssm_state)
    hv, total_nc, bt, hd = [int(d) for d in w_m.shape]
    kd_t = k_decay_bt_hd.reshape((hv, total_nc, bt, hd)).transpose(-2, -1).contiguous()
    gl_all = g_exp_last_pad.reshape((hv, total_nc, -1))[:, :, 0]
    h_chunks = [None] * total_nc
    v_chunks = [None] * total_nc
    for r in range(len(state_idx_list)):
        slot = int(state_idx_list[r])
        c0, c1 = int(seq_chunk_cu[r]), int(seq_chunk_cu[r + 1])
        if c0 >= c1:
            continue
        if int(has_init_list[r]) != 0 and slot >= 0:
            h_cur = ssm_state[slot].float32().contiguous()
        else:
            h_cur = jt.zeros((hv, hd, hd), dtype="float32")
        for c in range(c0, c1):
            # Round H and v_new at the exact same BF16 input boundaries as MIX
            # Cube while accumulating both matmuls in FP32 (matching Mmad).
            h_bf = h_cur.bfloat16()
            h_chunks[c] = h_bf
            wh_f32 = jt.matmul(w_m[:, c].float32(), h_bf.float32())
            v_c = (u_m[:, c].float32() - wh_f32).bfloat16()
            v_chunks[c] = v_c
            gl = gl_all[:, c].reshape((hv, 1, 1))
            dh_f32 = jt.matmul(kd_t[:, c].float32(), v_c.float32())
            h_cur = h_cur * gl + dh_f32
        if slot >= 0:
            ssm_state[slot] = h_cur
    return jt.stack(h_chunks, dim=1), jt.stack(v_chunks, dim=1)


def _validate_decode_state_idx(state_idx, expected_batch, devs, label):
    if canonical_dtype_name(state_idx.dtype) != "int32":
        raise TypeError(f"{label} state_idx must be int32, got {state_idx.dtype}")
    if len(state_idx.shape) != 1 or int(state_idx.shape[0]) != expected_batch:
        raise ValueError(
            f"{label} state_idx must be 1D ({expected_batch},), got {tuple(state_idx.shape)}"
        )
    idx_dev = int(getattr(state_idx, "device_id", -1))
    if idx_dev >= 0 and devs and idx_dev not in devs:
        raise ValueError(
            f"{label} state_idx device {idx_dev} does not match state device {sorted(devs)}"
        )
    if not state_idx._storage_is_contiguous():
        state_idx = state_idx.contiguous()
    return state_idx


def _validate_unique_decode_slots(slots, num_slots, label):
    seen = set()
    for raw in slots:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise TypeError(f"{label} decode_state_idx_list elements must be int, got {raw!r}")
        s = int(raw)
        if s < _INT32_MIN or s > _INT32_MAX:
            raise ValueError(f"{label} decode_state_idx_list value {s} out of int32 range")
        if 0 <= s < num_slots:
            if s in seen:
                raise ValueError(f"{label} duplicate valid decode state slot {s}")
            seen.add(s)


def _resolve_gdn_prefill_plan(plan, cu_seqlens, state_idx_list, has_init_list, expected_tokens, conv_state, ssm_state, label):
    if plan is None:
        if cu_seqlens is None or state_idx_list is None or has_init_list is None:
            raise ValueError(
                f"{label} requires cu_seqlens, state_idx_list, and has_init_list when plan is None"
            )
        plan = acl_gdn_build_prefill_plan(cu_seqlens, state_idx_list, has_init_list)
        if plan.total_tokens != expected_tokens:
            raise ValueError(
                f"GDN prefill cu_seqlens[-1]={plan.total_tokens} does not match mixed_qkvz tokens T={expected_tokens}"
            )
        _check_gdn_prefill_slots(state_idx_list, conv_state, ssm_state)
        with _GDN_PLAN_META_LOCK:
            meta = _GDN_PLAN_META.get(id(plan))
        return meta[4] if (meta is not None and meta[4] is not None) else plan
    if type(plan) is GdnPrefillPlan:
        with _GDN_PLAN_META_LOCK:
            meta = _GDN_PLAN_META.get(id(plan))
        if meta is not None and meta[3] and meta[4] is not None:
            max_slot, total_tokens, private_items = meta[0], meta[1], meta[4]
            if total_tokens != expected_tokens:
                raise ValueError(
                    f"GDN prefill plan total_tokens={total_tokens} does not match mixed_qkvz tokens T={expected_tokens}"
                )
            _check_gdn_prefill_max_slot(max_slot, conv_state, ssm_state)
            return private_items
    if not isinstance(plan, tuple) or len(plan) != 10:
        raise ValueError("GDN prefill plan must be a GdnPrefillPlan or 10-tuple")
    cu_vals = [int(v) for v in (plan[0].numpy().reshape(-1).tolist() if hasattr(plan[0], "numpy") else plan[0])]
    idx_vals = [int(v) for v in (plan[1].numpy().reshape(-1).tolist() if hasattr(plan[1], "numpy") else plan[1])]
    init_vals = [int(v) for v in (plan[2].numpy().reshape(-1).tolist() if hasattr(plan[2], "numpy") else plan[2])]
    # Rebuild chunk/tile tables from the canonical (cu, idx, init) triple so
    # stale or forged chunk descriptors on a raw tuple can never reach device code.
    rebuilt = acl_gdn_build_prefill_plan(cu_vals, idx_vals, init_vals)
    if rebuilt.total_tokens != expected_tokens:
        raise ValueError(
            f"GDN prefill raw plan cu_seqlens[-1]={rebuilt.total_tokens} does not match mixed_qkvz tokens T={expected_tokens}"
        )
    _check_gdn_prefill_max_slot(rebuilt.max_slot, conv_state, ssm_state)
    with _GDN_PLAN_META_LOCK:
        meta = _GDN_PLAN_META.get(id(rebuilt))
    return meta[4] if (meta is not None and meta[4] is not None) else rebuilt


def _run_gdn_prefill_body(
    mixed_qkvz,
    ba,
    conv_state,
    conv_w_4d,
    a_log,
    dt_bias,
    norm_w,
    ssm_state,
    plan,
    hk,
    hv,
    qkv_dim,
    eps,
    gate_sigmoid,
    row_offset=0,
    dec_out=None,
    conv_dep=None,
):
    bt, hd = 64, 128
    cu_v, idx_v, init_v, cs_v, cl_v, seq_cu_v, tcs_v, tcp_v, tcl_v, total_nc = plan
    t_total = int(mixed_qkvz.shape[0])
    t_pf = t_total - int(row_offset)
    if int(total_nc) <= 0:
        raise ValueError(f"GDN prefill plan has total_nc={total_nc} for non-empty T={t_pf}")
    m_chunks = hv * int(total_nc)
    is_mixed = int(row_offset) > 0

    if is_mixed:
        qkv_silu = jt.code(
            (t_pf, qkv_dim),
            "bfloat16",
            [mixed_qkvz, conv_state, conv_w_4d, cu_v, idx_v, init_v, tcs_v, tcp_v, tcl_v, conv_dep],
            cuda_header=_GDN_HEADER,
            cuda_src=_CONV_V2_MIXED_SRC,
            backend="acl",
        )
        q_bf, q_g_bf, k_bf, k_beta_bf, k_w_in, v_u_in, k_decay, gel_pad, dec_i = jt.code(
            [(m_chunks, bt, hd)] * 7 + [(m_chunks, 8), (m_chunks, bt, bt)],
            ["bfloat16"] * 7 + ["float32", "float32"],
            [qkv_silu, ba, a_log, dt_bias, cs_v, cl_v, dec_out],
            cuda_header=_GDN_HEADER,
            cuda_src=_PREP_V2_MIXED_SRC,
            data={"h_k": float(hk), "h_v": float(hv)},
            backend="acl",
        )
    else:
        qkv_silu = jt.code(
            (t_pf, qkv_dim),
            "bfloat16",
            [mixed_qkvz, conv_state, conv_w_4d, cu_v, idx_v, init_v, tcs_v, tcp_v, tcl_v],
            cuda_header=_GDN_HEADER,
            cuda_src=_CONV_V2_SRC,
            backend="acl",
        )
        q_bf, q_g_bf, k_bf, k_beta_bf, k_w_in, v_u_in, k_decay, gel_pad, dec_i = jt.code(
            [(m_chunks, bt, hd)] * 7 + [(m_chunks, 8), (m_chunks, bt, bt)],
            ["bfloat16"] * 7 + ["float32", "float32"],
            [qkv_silu, ba, a_log, dt_bias, cs_v, cl_v],
            cuda_header=_GDN_HEADER,
            cuda_src=_PREP_V2_SRC,
            data={"h_k": float(hk), "h_v": float(hv)},
            backend="acl",
        )

    kkt_bf = jt.matmul(k_beta_bf, k_bf.transpose(-2, -1))
    if m_chunks <= 256:
        d_inv, a_off = jt.code(
            [(m_chunks, bt, bt), (m_chunks, bt, bt)],
            ["bfloat16", "bfloat16"],
            [kkt_bf, dec_i],
            cuda_header=_GDN_HEADER,
            cuda_src=_SOLVE16_SPLIT_SRC,
            backend="acl",
        )
        b_mat = jt.matmul(d_inv, a_off)
        t1 = d_inv - jt.matmul(b_mat, d_inv)
        b2 = jt.matmul(b_mat, b_mat)
        t_mat = t1 + jt.matmul(b2, t1)
    else:
        d_inv, a_off = jt.code(
            [(m_chunks, bt, bt), (m_chunks, bt, bt)],
            ["bfloat16", "bfloat16"],
            [kkt_bf, dec_i],
            cuda_header=_GDN_HEADER,
            cuda_src=_SOLVE64_V3_SRC,
            backend="acl",
        )
        b_mat = jt.matmul(d_inv, a_off)
        t1 = d_inv - jt.matmul(b_mat, d_inv)
        b2 = jt.matmul(b_mat, b_mat)
        t2 = t1 + jt.matmul(b2, t1)
        b4 = jt.matmul(b2, b2)
        t_mat = t2 + jt.matmul(b4, t2)

    w_m = jt.matmul(t_mat, k_w_in).reshape((hv, total_nc, bt, hd))
    u_m = jt.matmul(t_mat, v_u_in).reshape((hv, total_nc, bt, hd))
    mix_ws = _get_mix_ws(ssm_state)
    if mix_ws is not None:
        if is_mixed:
            h_all, v_new = jt.code(
                [(hv, total_nc, hd, hd), (hv, total_nc, bt, hd)],
                ["bfloat16", "bfloat16"],
                [w_m, u_m, k_decay.reshape((hv, total_nc, bt, hd)), gel_pad, seq_cu_v, idx_v, init_v, ssm_state, mix_ws, dec_out],
                cuda_header=_GDN_HEADER,
                cuda_src=_CHUNK_H_MIX_DEP_SRC,
                backend="acl",
            )
        else:
            h_all, v_new = jt.code(
                [(hv, total_nc, hd, hd), (hv, total_nc, bt, hd)],
                ["bfloat16", "bfloat16"],
                [w_m, u_m, k_decay.reshape((hv, total_nc, bt, hd)), gel_pad, seq_cu_v, idx_v, init_v, ssm_state, mix_ws],
                cuda_header=_GDN_HEADER,
                cuda_src=_CHUNK_H_MIX_SRC,
                backend="acl",
            )
    else:
        if is_mixed:
            jt.sync([dec_out])
        h_all, v_new = _chunk_h_jittor_fallback(
            w_m,
            u_m,
            k_decay.reshape((hv, total_nc, bt, hd)),
            gel_pad,
            seq_cu_v.numpy().tolist(),
            idx_v.numpy().tolist(),
            init_v.numpy().tolist(),
            ssm_state,
        )

    o_inter = jt.matmul(q_g_bf, h_all.reshape((m_chunks, hd, hd)))
    qk_bf = jt.matmul(q_bf, k_bf.transpose(-2, -1))
    qk_dec = jt.code(
        (m_chunks, bt, bt),
        "bfloat16",
        [qk_bf, dec_i],
        cuda_header=_GDN_HEADER,
        cuda_src=_MUL_CAST_BF16_SRC,
        backend="acl",
    )
    o_intra = jt.matmul(qk_dec, v_new.reshape((m_chunks, bt, hd)))

    if is_mixed:
        return jt.code(
            (t_total, hv, hd),
            "bfloat16",
            [o_inter, o_intra, mixed_qkvz, norm_w, cs_v, cl_v, dec_out],
            cuda_header=_GDN_HEADER,
            cuda_src=_OUT_V2_MIXED_SRC,
            data={
                "h_v": float(hv),
                "qkv_dim": float(qkv_dim),
                "eps": float(eps),
                "gate_sigmoid": 1.0 if gate_sigmoid else 0.0,
            },
            backend="acl",
        )
    return jt.code(
        (t_pf, hv, hd),
        "bfloat16",
        [o_inter, o_intra, mixed_qkvz, norm_w, cs_v, cl_v],
        cuda_header=_GDN_HEADER,
        cuda_src=_OUT_V2_SRC,
        data={
            "h_v": float(hv),
            "qkv_dim": float(qkv_dim),
            "eps": float(eps),
            "gate_sigmoid": 1.0 if gate_sigmoid else 0.0,
        },
        backend="acl",
    )


def acl_gdn_decode_fused(
    mixed_qkvz,
    ba,
    conv_state,
    conv_w_4d,
    a_log,
    dt_bias,
    norm_w,
    ssm_state,
    state_idx,
    num_k_heads,
    num_v_heads,
    eps=1e-6,
    gate_sigmoid=0,
):
    """2-kernel fused GDN decode: conv1d_update_silu + gdn_decode_mega (ACLGraph-capturable).

    Valid state slots (``0 <= state_idx[b] < num_slots``) across the batch must
    be distinct because ``conv_state`` and ``ssm_state`` are updated in place in
    parallel across batch rows; out-of-range / negative padding slots are ignored.
    """
    mixed_qkvz, ba, conv_w_4d, a_log, dt_bias, norm_w, batch, hk, hv, qkv_dim, devs = _validate_gdn_common(
        mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
        num_k_heads, num_v_heads, "acl_gdn_decode_fused",
    )
    state_idx = _validate_decode_state_idx(state_idx, batch, devs, "acl_gdn_decode_fused")
    if batch == 0:
        return jt.empty((0, hv, 128), dtype="bfloat16")
    qkv_silu = jt.code(
        (batch, qkv_dim),
        "bfloat16",
        [mixed_qkvz, conv_state, conv_w_4d, state_idx],
        cuda_header=_GDN_HEADER,
        cuda_src=_CONV_DEC_SRC,
        backend="acl",
    )
    return jt.code(
        (batch, hv, 128),
        "bfloat16",
        [qkv_silu, mixed_qkvz, ba, a_log, dt_bias, norm_w, ssm_state, state_idx],
        cuda_header=_GDN_HEADER,
        cuda_src=_DEC_MEGA_SRC,
        data={
            "h_k": float(hk),
            "eps": float(eps),
            "gate_sigmoid": 1.0 if gate_sigmoid else 0.0,
        },
        backend="acl",
    )


def acl_gdn_prefill_chunked(
    mixed_qkvz,
    ba,
    conv_state,
    conv_w_4d,
    a_log,
    dt_bias,
    norm_w,
    ssm_state,
    cu_seqlens,
    state_idx_list,
    has_init_list,
    num_k_heads,
    num_v_heads,
    eps=1e-6,
    plan=None,
    gate_sigmoid=0,
):
    """Chunked WY GDN prefill using AscendC AIV + MIX Cube state recurrence."""
    mixed_qkvz, ba, conv_w_4d, a_log, dt_bias, norm_w, t_dim, hk, hv, qkv_dim, _ = _validate_gdn_common(
        mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
        num_k_heads, num_v_heads, "acl_gdn_prefill_chunked",
    )
    plan = _resolve_gdn_prefill_plan(
        plan, cu_seqlens, state_idx_list, has_init_list, t_dim, conv_state, ssm_state,
        "acl_gdn_prefill_chunked",
    )
    if t_dim == 0:
        return jt.empty((0, hv, 128), dtype="bfloat16")
    return _run_gdn_prefill_body(
        mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
        plan, hk, hv, qkv_dim, eps, gate_sigmoid,
    )


def acl_gdn_mixed_forward(
    mixed_qkvz,
    ba,
    conv_state,
    conv_w_4d,
    a_log,
    dt_bias,
    norm_w,
    ssm_state,
    num_decode_tokens,
    decode_state_idx,
    cu_seqlens,
    state_idx_list,
    has_init_list,
    num_k_heads,
    num_v_heads,
    eps=1e-6,
    plan=None,
    gate_sigmoid=0,
    decode_state_idx_list=None,
):
    """Zero-copy mixed decode+prefill GDN forward on a single [T_dec + T_pf, ...] batch.

    Eliminates slicing copies of ``mixed_qkvz`` / ``ba`` and output ``concat`` by
    offsetting device pointers directly inside the AscendC launchers while
    strictly ordering decode state updates before prefill state reads/writes.

    Valid decode state slots (``0 <= decode_state_idx[b] < num_slots``) across
    the decode prefix must be distinct because ``conv_state`` and ``ssm_state``
    are updated in place in parallel across decode rows; duplicate negative
    padding slots and decode-then-prefill cross-phase slot reuse are supported.
    Pass ``decode_state_idx_list`` when host slot metadata is already available
    to enforce decode-slot uniqueness without per-layer D2H syncs.
    """
    mixed_qkvz, ba, conv_w_4d, a_log, dt_bias, norm_w, t_dim, hk, hv, qkv_dim, devs = _validate_gdn_common(
        mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
        num_k_heads, num_v_heads, "acl_gdn_mixed_forward",
    )
    if isinstance(num_decode_tokens, bool) or not isinstance(num_decode_tokens, int):
        raise TypeError(f"acl_gdn_mixed_forward num_decode_tokens must be int, got {num_decode_tokens!r}")
    n_dec = int(num_decode_tokens)
    if n_dec < 0 or n_dec > t_dim:
        raise ValueError(f"acl_gdn_mixed_forward num_decode_tokens={n_dec} out of range [0, {t_dim}]")
    t_pf = t_dim - n_dec

    if n_dec > 0:
        decode_state_idx = _validate_decode_state_idx(decode_state_idx, n_dec, devs, "acl_gdn_mixed_forward")
    elif decode_state_idx is not None:
        decode_state_idx = _validate_decode_state_idx(decode_state_idx, 0, devs, "acl_gdn_mixed_forward")
    if decode_state_idx_list is not None:
        if len(decode_state_idx_list) != n_dec:
            raise ValueError(
                f"acl_gdn_mixed_forward decode_state_idx_list length {len(decode_state_idx_list)} "
                f"does not match num_decode_tokens={n_dec}"
            )
        _validate_unique_decode_slots(decode_state_idx_list, int(conv_state.shape[0]), "acl_gdn_mixed_forward")

    if t_pf > 0 or plan is not None or cu_seqlens is not None:
        plan = _resolve_gdn_prefill_plan(
            plan, cu_seqlens, state_idx_list, has_init_list, t_pf, conv_state, ssm_state,
            "acl_gdn_mixed_forward",
        )

    if t_dim == 0:
        return jt.empty((0, hv, 128), dtype="bfloat16")
    if n_dec == 0:
        return _run_gdn_prefill_body(
            mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
            plan, hk, hv, qkv_dim, eps, gate_sigmoid,
        )
    qkv_dec = jt.code(
        (n_dec, qkv_dim),
        "bfloat16",
        [mixed_qkvz, conv_state, conv_w_4d, decode_state_idx],
        cuda_header=_GDN_HEADER,
        cuda_src=_CONV_DEC_SRC,
        backend="acl",
    )
    dec_out = jt.code(
        (n_dec, hv, 128),
        "bfloat16",
        [qkv_dec, mixed_qkvz, ba, a_log, dt_bias, norm_w, ssm_state, decode_state_idx],
        cuda_header=_GDN_HEADER,
        cuda_src=_DEC_MEGA_SRC,
        data={
            "h_k": float(hk),
            "eps": float(eps),
            "gate_sigmoid": 1.0 if gate_sigmoid else 0.0,
        },
        backend="acl",
    )
    if t_pf == 0:
        return dec_out
    return _run_gdn_prefill_body(
        mixed_qkvz, ba, conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
        plan, hk, hv, qkv_dim, eps, gate_sigmoid,
        row_offset=n_dec, dec_out=dec_out, conv_dep=qkv_dec,
    )
