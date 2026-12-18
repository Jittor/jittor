"""General-purpose Ascend C fused Q/K RMSNorm + NeoX RoPE (full & partial) kernels for ACL."""

import math

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
from .._soc import soc_name


_QK_ROPE_HEADER = r'''
#include <cstdint>
#include <cstring>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"

namespace jittor {
namespace {

using JtQkNormRopeFn = void (*)(
    const void*, const void*, const void*, const void*,
    const void*, const void*,
    void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    float, uint32_t, uint32_t, uint32_t, void*);

static const string& jt_qk_norm_rope_ascendc_src() {
    static const string src =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <acl/acl.h>\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(
using namespace AscendC;

template <typename T, int32_t DEPTH>
__aicore__ inline void jt_qr_load_to_f32(
    TQue<QuePosition::VECIN, DEPTH>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t off, uint32_t N)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base) + off, N);
    LocalTensor<T> l = q.template AllocTensor<T>();
    DataCopy(l, g, N);
    q.EnQue(l);
    l = q.template DeQue<T>();
    Cast(dst, l, RoundMode::CAST_NONE, N);
    q.FreeTensor(l);
}

template <int32_t DEPTH>
__aicore__ inline void jt_qr_load_to_f32_f32(
    TQue<QuePosition::VECIN, DEPTH>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t off, uint32_t N)
{
    GlobalTensor<float> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base) + off, N);
    LocalTensor<float> l = q.template AllocTensor<float>();
    DataCopy(l, g, N);
    q.EnQue(l);
    l = q.template DeQue<float>();
    Muls(dst, l, 1.0f, N);
    q.FreeTensor(l);
}

template <typename T>
__aicore__ inline void jt_qr_load_aux_f32(
    TQue<QuePosition::VECIN, 1>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t off, uint32_t N)
{
    if constexpr (sizeof(T) == 4) {
        jt_qr_load_to_f32_f32<1>(q, dst, base, off, N);
    } else {
        jt_qr_load_to_f32<T, 1>(q, dst, base, off, N);
    }
}

template <typename T>
__aicore__ inline void jt_qr_process_heads(
    TQue<QuePosition::VECIN, 2>& qin,
    TQue<QuePosition::VECOUT, 2>& qout,
    LocalTensor<float>& xf,
    LocalTensor<float>& wf,
    LocalTensor<float>& cos_f,
    LocalTensor<float>& sin_f,
    LocalTensor<float>& sq,
    LocalTensor<float>& rb,
    LocalTensor<float>& rc,
    LocalTensor<float>& rsum,
    LocalTensor<float>& rtmp,
    GM_ADDR in_ptr,
    GM_ADDR out_ptr,
    int64_t tok_base_off,
    uint32_t H,
    uint32_t chunk_h,
    uint32_t D,
    uint32_t half,
    float inv_d,
    float eps,
    uint32_t has_weight,
    uint32_t do_norm,
    event_t ev_v_s)
{
    const uint32_t full64 = D >> 6;
    const uint32_t tail = D & 63u;
    const uint8_t rep_stride = static_cast<uint8_t>(D >> 3);
    const BinaryRepeatParams wp(1, 1, 1, rep_stride, rep_stride, 0);
    const BinaryRepeatParams rp(1, 1, 1, rep_stride, rep_stride, rep_stride);
    const UnaryRepeatParams up(1, 1, rep_stride, rep_stride);

    for (uint32_t h0 = 0u; h0 < H; h0 += chunk_h) {
        const uint32_t ch = (h0 + chunk_h <= H) ? chunk_h : (H - h0);
        const uint8_t ch8 = static_cast<uint8_t>(ch);
        const uint32_t elems = ch * D;
        const int64_t off = tok_base_off + static_cast<int64_t>(h0) * static_cast<int64_t>(D);

        GlobalTensor<T> gin;
        gin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in_ptr) + off, elems);
        LocalTensor<T> lin = qin.AllocTensor<T>();
        DataCopy(lin, gin, elems);
        qin.EnQue(lin);
        lin = qin.DeQue<T>();
        if constexpr (sizeof(T) == 4) {
            Muls(xf, lin, 1.0f, elems);
        } else {
            Cast(xf, lin, RoundMode::CAST_NONE, elems);
        }
        qin.FreeTensor(lin);

        if (do_norm != 0u) {
            // Vectorized per-head RMSNorm across all `ch` heads simultaneously.
            Mul(sq, xf, xf, elems);
            if (full64 > 0u) {
                WholeReduceSum<float>(rsum, sq, 64, static_cast<int32_t>(ch), 1, 1, static_cast<int32_t>(rep_stride));
                for (uint32_t c = 1u; c < full64; ++c) {
                    WholeReduceSum<float>(rtmp, sq[c << 6], 64, static_cast<int32_t>(ch), 1, 1, static_cast<int32_t>(rep_stride));
                    Add(rsum, rsum, rtmp, 64);
                }
            }
            if (tail > 0u) {
                WholeReduceSum<float>(rtmp, sq[full64 << 6], static_cast<int32_t>(tail), static_cast<int32_t>(ch), 1, 1, static_cast<int32_t>(rep_stride));
                if (full64 > 0u) {
                    Add(rsum, rsum, rtmp, 64);
                } else {
                    Muls(rsum, rtmp, 1.0f, 64);
                }
            }
            Muls(rsum, rsum, inv_d, 64);
            Adds(rsum, rsum, eps, 64);
            Sqrt(rsum, rsum, 64);
            Duplicate(rtmp, 1.0f, 64);
            Div(rsum, rtmp, rsum, 64);
            SetFlag<HardEvent::V_S>(ev_v_s);
            WaitFlag<HardEvent::V_S>(ev_v_s);
            for (uint32_t i = 0u; i < ch; ++i) {
                const float inv_rms = rsum.GetValue(i);
                Muls(xf[i * D], xf[i * D], inv_rms, D);
            }
            if (has_weight != 0u) {
                for (uint32_t c = 0u; c < full64; ++c) {
                    const uint32_t co = c << 6;
                    Mul(xf[co], xf[co], wf[co], 64, ch8, wp);
                }
                if (tail > 0u) {
                    const uint32_t co = full64 << 6;
                    Mul(xf[co], xf[co], wf[co], static_cast<uint64_t>(tail), ch8, wp);
                }
            }
        }

        // Vectorized NeoX RoPE across all `ch` heads simultaneously (leaves [rdim..D) untouched).
        for (uint32_t seg_off = 0u; seg_off < half; seg_off += 64u) {
            const uint64_t seg = (seg_off + 64u <= half) ? 64ull : static_cast<uint64_t>(half - seg_off);
            const uint32_t hi_off = half + seg_off;
            LocalTensor<float> x1 = xf[seg_off];
            LocalTensor<float> x2 = xf[hi_off];
            Mul(sq[seg_off], x1, cos_f[seg_off], seg, ch8, wp);
            Mul(rb[seg_off], x2, sin_f[seg_off], seg, ch8, wp);
            Sub(rc[seg_off], sq[seg_off], rb[seg_off], seg, ch8, rp);
            Mul(sq[seg_off], x2, cos_f[hi_off], seg, ch8, wp);
            Mul(rb[seg_off], x1, sin_f[hi_off], seg, ch8, wp);
            Add(x2, sq[seg_off], rb[seg_off], seg, ch8, rp);
            Muls(x1, rc[seg_off], 1.0f, seg, ch8, up);
        }

        LocalTensor<T> lout = qout.AllocTensor<T>();
        if constexpr (sizeof(T) == 4) {
            Muls(lout, xf, 1.0f, elems);
        } else {
            Cast(lout, xf, RoundMode::CAST_RINT, elems);
        }
        qout.EnQue(lout);
        lout = qout.DeQue<T>();
        GlobalTensor<T> gout;
        gout.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out_ptr) + off, elems);
        DataCopy(gout, lout, elems);
        qout.FreeTensor(lout);
    }
}

template <typename T>
__aicore__ inline void jt_qk_norm_rope_impl(
    GM_ADDR q_ptr, GM_ADDR k_ptr, GM_ADDR qw_ptr, GM_ADDR kw_ptr,
    GM_ADDR cos_ptr, GM_ADDR sin_ptr,
    GM_ADDR q_out_ptr, GM_ADDR k_out_ptr,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk,
    uint32_t D, uint32_t rdim, float eps, uint32_t has_weight, uint32_t do_norm)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t bid = GetBlockIdx();
    const uint32_t t_base = N_tok / blocks;
    const uint32_t t_rem = N_tok % blocks;
    const uint32_t t_begin = bid * t_base + (bid < t_rem ? bid : t_rem);
    const uint32_t t_end = t_begin + t_base + (bid < t_rem ? 1u : 0u);
    if (t_begin >= t_end) return;

    const uint32_t half = rdim >> 1;
    const uint32_t max_h = (Hq > Hk) ? Hq : Hk;
    // Keep chunk_elems <= 4096 floats (16 KB) and chunk_h <= 64 (one vector width).
    uint32_t chunk_h = 4096u / D;
    if (chunk_h == 0u) chunk_h = 1u;
    if (chunk_h > 64u) chunk_h = 64u;
    if (chunk_h > max_h) chunk_h = max_h;
    const uint32_t chunk_elems = chunk_h * D;
    const uint32_t elem_bytes = sizeof(T);
    const uint32_t aux_elems = (D > rdim) ? D : rdim;
    const uint32_t qdepth = (chunk_elems * elem_bytes <= 8192u) ? 2u : 1u;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qin;
    TQue<QuePosition::VECOUT, 2> qout;
    TQue<QuePosition::VECIN, 1> qaux;
    TBuf<QuePosition::VECCALC> bxf, bsq, brb, brc, bqw, bkw, bcos, bsin, brsum, brtmp;
    pipe.InitBuffer(qin, qdepth, chunk_elems * elem_bytes);
    pipe.InitBuffer(qout, qdepth, chunk_elems * elem_bytes);
    pipe.InitBuffer(qaux, 1, aux_elems * elem_bytes);
    pipe.InitBuffer(bxf, chunk_elems * 4u);
    pipe.InitBuffer(bsq, chunk_elems * 4u);
    pipe.InitBuffer(brb, chunk_elems * 4u);
    pipe.InitBuffer(brc, chunk_elems * 4u);
    pipe.InitBuffer(bqw, D * 4u);
    pipe.InitBuffer(bkw, D * 4u);
    pipe.InitBuffer(bcos, rdim * 4u);
    pipe.InitBuffer(bsin, rdim * 4u);
    pipe.InitBuffer(brsum, 64u * 4u);
    pipe.InitBuffer(brtmp, 64u * 4u);

    LocalTensor<float> xf = bxf.Get<float>();
    LocalTensor<float> sq = bsq.Get<float>();
    LocalTensor<float> rb = brb.Get<float>();
    LocalTensor<float> rc = brc.Get<float>();
    LocalTensor<float> qwf = bqw.Get<float>();
    LocalTensor<float> kwf = bkw.Get<float>();
    LocalTensor<float> cos_f = bcos.Get<float>();
    LocalTensor<float> sin_f = bsin.Get<float>();
    LocalTensor<float> rsum = brsum.Get<float>();
    LocalTensor<float> rtmp = brtmp.Get<float>();

    if (do_norm != 0u && has_weight != 0u) {
        jt_qr_load_aux_f32<T>(qaux, qwf, qw_ptr, 0, D);
        if (Hk > 0u) {
            jt_qr_load_aux_f32<T>(qaux, kwf, kw_ptr, 0, D);
        }
    }

    const float inv_d = 1.0f / static_cast<float>(static_cast<int32_t>(D));
    const event_t ev_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));

    for (uint32_t tok = t_begin; tok < t_end; ++tok) {
        const uint32_t cos_row = (N_cos == N_tok) ? tok : (tok % N_cos);
        const int64_t cs_off = static_cast<int64_t>(cos_row) * static_cast<int64_t>(rdim);
        jt_qr_load_aux_f32<T>(qaux, cos_f, cos_ptr, cs_off, rdim);
        jt_qr_load_aux_f32<T>(qaux, sin_f, sin_ptr, cs_off, rdim);

        const int64_t q_off = static_cast<int64_t>(tok) * static_cast<int64_t>(Hq) * static_cast<int64_t>(D);
        jt_qr_process_heads<T>(
            qin, qout, xf, qwf, cos_f, sin_f, sq, rb, rc, rsum, rtmp,
            q_ptr, q_out_ptr, q_off, Hq, chunk_h, D, half, inv_d, eps, has_weight, do_norm, ev_v_s);

        if (Hk > 0u) {
            const int64_t k_off = static_cast<int64_t>(tok) * static_cast<int64_t>(Hk) * static_cast<int64_t>(D);
            jt_qr_process_heads<T>(
                qin, qout, xf, kwf, cos_f, sin_f, sq, rb, rc, rsum, rtmp,
                k_ptr, k_out_ptr, k_off, Hk, chunk_h, D, half, inv_d, eps, has_weight, do_norm, ev_v_s);
        }
    }
}

extern "C" __global__ __aicore__ void jt_qk_norm_rope_bf16(
    GM_ADDR q, GM_ADDR k, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s, GM_ADDR qo, GM_ADDR ko,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,
    float eps, uint32_t has_weight, uint32_t do_norm) {
    jt_qk_norm_rope_impl<bfloat16_t>(q, k, qw, kw, c, s, qo, ko, N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);
}

extern "C" __global__ __aicore__ void jt_qk_norm_rope_fp16(
    GM_ADDR q, GM_ADDR k, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s, GM_ADDR qo, GM_ADDR ko,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,
    float eps, uint32_t has_weight, uint32_t do_norm) {
    jt_qk_norm_rope_impl<half>(q, k, qw, kw, c, s, qo, ko, N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);
}

extern "C" __global__ __aicore__ void jt_qk_norm_rope_f32(
    GM_ADDR q, GM_ADDR k, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s, GM_ADDR qo, GM_ADDR ko,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,
    float eps, uint32_t has_weight, uint32_t do_norm) {
    jt_qk_norm_rope_impl<float>(q, k, qw, kw, c, s, qo, ko, N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);
}

extern "C" void jt_qk_norm_rope_bf16_launch(
    const void* q, const void* k, const void* qw, const void* kw, const void* c, const void* s,
    void* qo, void* ko,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,
    float eps, uint32_t has_weight, uint32_t do_norm, uint32_t blocks, void* stream) {
    jt_qk_norm_rope_bf16<<<blocks, nullptr, static_cast<aclrtStream>(stream)>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(q)), reinterpret_cast<uint8_t*>(const_cast<void*>(k)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(c)), reinterpret_cast<uint8_t*>(const_cast<void*>(s)),
        reinterpret_cast<uint8_t*>(qo), reinterpret_cast<uint8_t*>(ko),
        N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);
}

extern "C" void jt_qk_norm_rope_fp16_launch(
    const void* q, const void* k, const void* qw, const void* kw, const void* c, const void* s,
    void* qo, void* ko,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,
    float eps, uint32_t has_weight, uint32_t do_norm, uint32_t blocks, void* stream) {
    jt_qk_norm_rope_fp16<<<blocks, nullptr, static_cast<aclrtStream>(stream)>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(q)), reinterpret_cast<uint8_t*>(const_cast<void*>(k)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(c)), reinterpret_cast<uint8_t*>(const_cast<void*>(s)),
        reinterpret_cast<uint8_t*>(qo), reinterpret_cast<uint8_t*>(ko),
        N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);
}

extern "C" void jt_qk_norm_rope_f32_launch(
    const void* q, const void* k, const void* qw, const void* kw, const void* c, const void* s,
    void* qo, void* ko,
    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,
    float eps, uint32_t has_weight, uint32_t do_norm, uint32_t blocks, void* stream) {
    jt_qk_norm_rope_f32<<<blocks, nullptr, static_cast<aclrtStream>(stream)>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(q)), reinterpret_cast<uint8_t*>(const_cast<void*>(k)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(c)), reinterpret_cast<uint8_t*>(const_cast<void*>(s)),
        reinterpret_cast<uint8_t*>(qo), reinterpret_cast<uint8_t*>(ko),
        N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);
}
)ASCENDC";
    return src;
}

static JtQkNormRopeFn jt_qk_norm_rope_get_fn(int dt_idx) {
    static JtQkNormRopeFn fns[3] = {nullptr, nullptr, nullptr};
    static bool attempted[3] = {false, false, false};
    if (dt_idx < 0 || dt_idx >= 3) return nullptr;
    if (attempted[dt_idx]) return fns[dt_idx];
    attempted[dt_idx] = true;
    static const char* kSyms[3] = {
        "jt_qk_norm_rope_f32_launch",
        "jt_qk_norm_rope_fp16_launch",
        "jt_qk_norm_rope_bf16_launch",
    };
    void* sym = acl_compile_ascendc_kernel("qk_norm_rope_v2", jt_qk_norm_rope_ascendc_src(), kSyms[dt_idx]);
    fns[dt_idx] = reinterpret_cast<JtQkNormRopeFn>(sym);
    return fns[dt_idx];
}

} // namespace
} // namespace jittor
'''

_DT_INDEX = {"float32": 0, "float16": 1, "bfloat16": 2}


def _acl_supported_on_910b() -> bool:
    return (
        getattr(jt.compiler, "has_acl", False)
        and bool(jt.flags.use_cuda)
        and soc_name().startswith("Ascend910B")
    )


def _on_acl_device(v) -> bool:
    if not isinstance(v, jt.Var):
        return False
    pb = getattr(v, "placement_backend", 0)
    return pb == 2 or (pb == -1 and bool(jt.flags.use_cuda))


def _is_inference_only(*vs) -> bool:
    if bool(getattr(jt.flags, "no_grad", 0)):
        return True
    return all(v.is_stop_grad() for v in vs if isinstance(v, jt.Var))


def _normalize_cos_sin(cos, sin, B: int, S: int, rdim: int, dt: str):
    if not (_on_acl_device(cos) and _on_acl_device(sin)):
        return None
    if _jittor_dtype_name(cos.dtype) != dt or _jittor_dtype_name(sin.dtype) != dt:
        return None
    if not (cos._storage_is_contiguous() and sin._storage_is_contiguous()):
        return None
    cs_shape = tuple(int(d) for d in cos.shape)
    if tuple(int(d) for d in sin.shape) != cs_shape:
        return None
    if not cs_shape or cs_shape[-1] != rdim:
        return None
    lead = 1
    for d in cs_shape[:-1]:
        lead *= d
    if lead != S and lead != B * S:
        return None
    return cos.reshape((lead, rdim)), sin.reshape((lead, rdim)), lead


def _check_head_dims(D: int, rdim: int, dt: str) -> bool:
    align_d = 8 if dt == "float32" else 16
    return (
        D > 0
        and D <= 512
        and (D % align_d) == 0
        and rdim > 0
        and rdim <= D
        and (rdim % 16) == 0
    )


def fused_qk_norm_rope_acl(
    q,
    k,
    q_weight,
    k_weight,
    cos,
    sin,
    eps: float = 1e-6,
    rotary_dim=None,
):
    """Fused Q & K RMSNorm (weighted or unweighted) + NeoX RoPE (full or partial) in 1 Ascend C kernel."""
    if not _acl_supported_on_910b():
        return None
    if not (_on_acl_device(q) and _on_acl_device(k)):
        return None
    if not (q._storage_is_contiguous() and k._storage_is_contiguous()):
        return None
    if q.ndim not in (3, 4) or k.ndim != q.ndim:
        return None
    dt = _jittor_dtype_name(q.dtype)
    if dt not in _DT_INDEX or _jittor_dtype_name(k.dtype) != dt:
        return None
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return None

    has_weight = (q_weight is not None) or (k_weight is not None)
    if has_weight:
        if q_weight is None or k_weight is None:
            return None
        if not (_on_acl_device(q_weight) and _on_acl_device(k_weight)):
            return None
        if _jittor_dtype_name(q_weight.dtype) != dt or _jittor_dtype_name(k_weight.dtype) != dt:
            return None
        if not (q_weight._storage_is_contiguous() and k_weight._storage_is_contiguous()):
            return None

    if not _is_inference_only(q, k, q_weight, k_weight, cos, sin):
        return None

    q_shape = tuple(int(d) for d in q.shape)
    k_shape = tuple(int(d) for d in k.shape)
    if q.ndim == 3:
        B, S, Hq, D = 1, q_shape[0], q_shape[1], q_shape[2]
        if k_shape[0] != S or k_shape[2] != D:
            return None
        Hk = k_shape[1]
    else:
        B, S, Hq, D = q_shape
        if k_shape[0] != B or k_shape[1] != S or k_shape[3] != D:
            return None
        Hk = k_shape[2]
    N_tok = B * S
    if N_tok <= 0 or Hq <= 0 or Hk <= 0:
        return None
    if has_weight:
        if tuple(int(d) for d in q_weight.shape) != (D,) or tuple(int(d) for d in k_weight.shape) != (D,):
            return None

    rdim = int(cos.shape[-1]) if rotary_dim is None else int(rotary_dim)
    if not _check_head_dims(D, rdim, dt):
        return None
    cs = _normalize_cos_sin(cos, sin, B, S, rdim, dt)
    if cs is None:
        return None
    cos_2d, sin_2d, _ = cs

    dt_idx = _DT_INDEX[dt]
    qw_in = q_weight if has_weight else q
    kw_in = k_weight if has_weight else k
    has_w_int = 1 if has_weight else 0
    eps_lit = f"{eps_f:.9e}f"

    src = f'''
    // aclop
    auto fn = jittor::jt_qk_norm_rope_get_fn({dt_idx});
    CHECK(fn != nullptr) << "qk_norm_rope AscendC kernel failed to load";
    const uint32_t N_tok = static_cast<uint32_t>(in0->shape[0]);
    const uint32_t Hq = static_cast<uint32_t>(in0->shape[1]);
    const uint32_t D = static_cast<uint32_t>(in0->shape[2]);
    const uint32_t Hk = static_cast<uint32_t>(in1->shape[1]);
    const uint32_t N_cos = static_cast<uint32_t>(in4->shape[0]);
    const uint32_t rdim = static_cast<uint32_t>(in4->shape[1]);
    const uint32_t max_cores = jittor::acl_ascendc_vector_cores();
    const uint32_t blocks = (N_tok < max_cores) ? N_tok : max_cores;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p,
       N_tok, N_cos, Hq, Hk, D, rdim, {eps_lit}, {has_w_int}u, 1u, blocks, aclstream);
    jittor::acl_ascendc_maybe_sync();
'''
    q_3d = q.reshape((N_tok, Hq, D))
    k_3d = k.reshape((N_tok, Hk, D))
    q_out_3d, k_out_3d = jt.code(
        [(N_tok, Hq, D), (N_tok, Hk, D)],
        [q.dtype, k.dtype],
        [q_3d, k_3d, qw_in, kw_in, cos_2d, sin_2d],
        cuda_header=_QK_ROPE_HEADER,
        cuda_src=src,
        backend="acl",
    )
    return q_out_3d.reshape(q_shape), k_out_3d.reshape(k_shape)


def rms_norm_partial_neox_rope_acl(
    x,
    weight,
    cos,
    sin,
    eps: float = 1e-6,
    rotary_dim=None,
    do_norm: bool = True,
):
    """Single-tensor Ascend C fused (optional RMSNorm) + partial/full NeoX RoPE."""
    if not _acl_supported_on_910b():
        return None
    if not _on_acl_device(x) or not x._storage_is_contiguous():
        return None
    if x.ndim not in (3, 4):
        return None
    dt = _jittor_dtype_name(x.dtype)
    if dt not in _DT_INDEX:
        return None
    eps_f = float(eps)
    if do_norm and (not math.isfinite(eps_f) or eps_f < 0.0):
        return None
    has_weight = bool(do_norm) and (weight is not None)
    if has_weight:
        if not _on_acl_device(weight) or _jittor_dtype_name(weight.dtype) != dt:
            return None
        if not weight._storage_is_contiguous():
            return None
    if not _is_inference_only(x, weight, cos, sin):
        return None

    x_shape = tuple(int(d) for d in x.shape)
    if x.ndim == 3:
        B, S, H, D = 1, x_shape[0], x_shape[1], x_shape[2]
    else:
        B, S, H, D = x_shape
    N_tok = B * S
    if N_tok <= 0 or H <= 0:
        return None
    if has_weight and tuple(int(d) for d in weight.shape) != (D,):
        return None
    rdim = int(cos.shape[-1]) if rotary_dim is None else int(rotary_dim)
    if not _check_head_dims(D, rdim, dt):
        return None
    cs = _normalize_cos_sin(cos, sin, B, S, rdim, dt)
    if cs is None:
        return None
    cos_2d, sin_2d, _ = cs

    dt_idx = _DT_INDEX[dt]
    w_in = weight if has_weight else x
    has_w_int = 1 if has_weight else 0
    do_norm_int = 1 if do_norm else 0
    eps_lit = f"{eps_f:.9e}f" if do_norm else "0.0e+00f"

    src = f'''
    // aclop
    auto fn = jittor::jt_qk_norm_rope_get_fn({dt_idx});
    CHECK(fn != nullptr) << "qk_norm_rope AscendC kernel failed to load";
    const uint32_t N_tok = static_cast<uint32_t>(in0->shape[0]);
    const uint32_t Hq = static_cast<uint32_t>(in0->shape[1]);
    const uint32_t D = static_cast<uint32_t>(in0->shape[2]);
    const uint32_t N_cos = static_cast<uint32_t>(in2->shape[0]);
    const uint32_t rdim = static_cast<uint32_t>(in2->shape[1]);
    const uint32_t max_cores = jittor::acl_ascendc_vector_cores();
    const uint32_t blocks = (N_tok < max_cores) ? N_tok : max_cores;
    fn(in0_p, in0_p, in1_p, in1_p, in2_p, in3_p, out0_p, out0_p,
       N_tok, N_cos, Hq, 0u, D, rdim, {eps_lit}, {has_w_int}u, {do_norm_int}u, blocks, aclstream);
    jittor::acl_ascendc_maybe_sync();
'''
    x_3d = x.reshape((N_tok, H, D))
    out_3d = jt.code(
        [(N_tok, H, D)],
        [x.dtype],
        [x_3d, w_in, cos_2d, sin_2d],
        cuda_header=_QK_ROPE_HEADER,
        cuda_src=src,
        backend="acl",
    )[0]
    return out_3d.reshape(x_shape)
