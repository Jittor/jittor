"""CUDA inference preprocessing for packed QKV tensors."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import math

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source


@optional_kernel("nn.packed_qkv_rms_rope_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"bfloat16", "float32"})
def packed_qkv_rms_rope_cuda(
    qkv,
    q_gamma,
    k_gamma,
    phases,
    *,
    scale=None,
    min_norm=1e-12,
):
    """Fuse packed-QKV RMS normalization and pairwise complex RoPE.

    ``qkv`` ends in ``(3, num_heads, head_dim)``. ``phases`` stores real and
    imaginary components in its final axis and covers every token preceding
    the packed axes. The inference-only kernel preserves the BF16 rounding
    point between RMS normalization and RoPE.
    """
    tensors = (qkv, q_gamma, k_gamma, phases)
    if not all(isinstance(value, jt.Var) for value in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    autocast_probe = getattr(jt, "is_autocast_enabled", None)
    if callable(autocast_probe):
        try:
            if bool(autocast_probe()):
                return None
        except Exception:
            return None

    try:
        qkv_shape = tuple(int(size) for size in qkv.shape)
        q_gamma_shape = tuple(int(size) for size in q_gamma.shape)
        k_gamma_shape = tuple(int(size) for size in k_gamma.shape)
        phases_shape = tuple(int(size) for size in phases.shape)
        scale_value = (
            math.sqrt(float(qkv_shape[-1])) if scale is None else float(scale)
        )
        min_norm_value = float(min_norm)
    except Exception:
        return None
    if len(qkv_shape) < 4 or qkv_shape[-3] != 3:
        return None
    num_heads, head_dim = qkv_shape[-2:]
    token_count = math.prod(qkv_shape[:-3])
    if (
        num_heads <= 0
        or head_dim <= 0
        or head_dim > 256
        or head_dim % 2
        or token_count <= 0
        or q_gamma_shape != (num_heads, head_dim)
        or k_gamma_shape != q_gamma_shape
        or len(phases_shape) < 2
        or phases_shape[-2:] != (head_dim // 2, 2)
        or math.prod(phases_shape[:-2]) != token_count
    ):
        return None
    if (
        _jittor_dtype_name(qkv.dtype) != "bfloat16"
        or _jittor_dtype_name(q_gamma.dtype) != "float32"
        or _jittor_dtype_name(k_gamma.dtype) != "float32"
        or _jittor_dtype_name(phases.dtype) != "float32"
    ):
        return None
    if (
        not math.isfinite(scale_value)
        or not math.isfinite(min_norm_value)
        or min_norm_value <= 0
    ):
        return None

    rows_per_block = 8
    cuda_src = cached_source(r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __global__ static void packed_qkv_rms_rope(
            const in0_type* qkv, const in1_type* q_gamma,
            const in2_type* k_gamma, const in3_type* phases,
            out0_type* output, int rows) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int row = blockIdx.x * %(rows_per_block)d + warp;
        if (row >= rows) return;

        int token = row / %(num_heads)d;
        int head = row %% %(num_heads)d;
        int token_stride = 3 * %(num_heads)d * %(head_dim)d;
        int head_stride = %(num_heads)d * %(head_dim)d;
        int q_base = token * token_stride + head * %(head_dim)d;
        int k_base = q_base + head_stride;
        int v_base = k_base + head_stride;

        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (int pair = lane; pair < %(pairs)d; pair += 32) {
            int dim = pair * 2;
            float q0 = static_cast<float>(qkv[q_base + dim]);
            float q1 = static_cast<float>(qkv[q_base + dim + 1]);
            float k0 = static_cast<float>(qkv[k_base + dim]);
            float k1 = static_cast<float>(qkv[k_base + dim + 1]);
            q_sum += q0 * q0 + q1 * q1;
            k_sum += k0 * k0 + k1 * k1;
        }
        q_sum = warp_sum(q_sum);
        k_sum = warp_sum(k_sum);
        float q_norm = sqrtf(__shfl_sync(0xffffffff, q_sum, 0));
        float k_norm = sqrtf(__shfl_sync(0xffffffff, k_sum, 0));
        if (q_norm < %(min_norm).9g) q_norm = %(min_norm).9g;
        if (k_norm < %(min_norm).9g) k_norm = %(min_norm).9g;
        float q_factor = %(scale).9g / q_norm;
        float k_factor = %(scale).9g / k_norm;

        int gamma_base = head * %(head_dim)d;
        int phase_base = token * %(head_dim)d;
        for (int pair = lane; pair < %(pairs)d; pair += 32) {
            int dim = pair * 2;
            out0_type q0 = out0_type(
                static_cast<float>(qkv[q_base + dim])
                * static_cast<float>(q_gamma[gamma_base + dim]) * q_factor);
            out0_type q1 = out0_type(
                static_cast<float>(qkv[q_base + dim + 1])
                * static_cast<float>(q_gamma[gamma_base + dim + 1]) * q_factor);
            out0_type k0 = out0_type(
                static_cast<float>(qkv[k_base + dim])
                * static_cast<float>(k_gamma[gamma_base + dim]) * k_factor);
            out0_type k1 = out0_type(
                static_cast<float>(qkv[k_base + dim + 1])
                * static_cast<float>(k_gamma[gamma_base + dim + 1]) * k_factor);
            float phase_real = static_cast<float>(phases[phase_base + dim]);
            float phase_imag = static_cast<float>(phases[phase_base + dim + 1]);
            output[q_base + dim] = out0_type(
                static_cast<float>(q0) * phase_real
                - static_cast<float>(q1) * phase_imag);
            output[q_base + dim + 1] = out0_type(
                static_cast<float>(q0) * phase_imag
                + static_cast<float>(q1) * phase_real);
            output[k_base + dim] = out0_type(
                static_cast<float>(k0) * phase_real
                - static_cast<float>(k1) * phase_imag);
            output[k_base + dim + 1] = out0_type(
                static_cast<float>(k0) * phase_imag
                + static_cast<float>(k1) * phase_real);
            output[v_base + dim] = qkv[v_base + dim];
            output[v_base + dim + 1] = qkv[v_base + dim + 1];
        }
    }
    int rows = %(token_count)d * %(num_heads)d;
    packed_qkv_rms_rope<<<
        (rows + %(rows_per_block)d - 1) / %(rows_per_block)d, 256>>>(
            in0_p, in1_p, in2_p, in3_p, out0_p, rows);
    CHECK(0 == cudaGetLastError());
    """, {
        "head_dim": head_dim,
        "min_norm": min_norm_value,
        "num_heads": num_heads,
        "pairs": head_dim // 2,
        "rows_per_block": rows_per_block,
        "scale": scale_value,
        "token_count": token_count,
    })
    return _stop_grad_outputs(
        jt.code(qkv.shape, qkv.dtype, tensors, cuda_src=cuda_src))


_FP32_MAX = 3.4028234663852886e38
_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_POS_DTYPES = ("int32", "int64")


def _autocast_active(*tensors):
    amp_reg = getattr(jt.flags, "amp_reg", 0)
    active = bool(amp_reg and (amp_reg & (jt.amp_flags.prefer16 | jt.amp_flags.prefer_bfloat16)))
    if not active:
        probe = getattr(jt, "is_autocast_enabled", None)
        if callable(probe):
            try:
                active = bool(probe())
            except Exception:
                active = True
    if not active:
        return False
    return not all(
        isinstance(t, jt.Var) and _jittor_dtype_name(t.dtype) == "float32"
        for t in tensors
    )


def _valid_int_dim(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_eps(eps):
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        return False
    val = float(eps)
    return math.isfinite(val) and 0.0 < val <= _FP32_MAX


def _block_threads_for_head(head_size):
    threads = 32
    while threads < head_size and threads < 256:
        threads *= 2
    return threads


def _qk_rms_norm_rotary_contract(
    positions,
    query,
    key,
    query_weight,
    key_weight,
    cos_sin_cache,
    head_size,
    rotary_dim,
    is_neox,
    eps,
):
    tensors = (positions, query, key, query_weight, key_weight, cos_sin_cache)
    if not all(isinstance(v, jt.Var) for v in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if _autocast_active(query, key, query_weight, key_weight, cos_sin_cache):
        return None
    if not bool(is_neox):
        return None
    if not (_valid_int_dim(head_size) and _valid_int_dim(rotary_dim) and _valid_eps(eps)):
        return None
    if head_size <= 0 or head_size > 256:
        return None
    if rotary_dim <= 0 or rotary_dim > head_size or (rotary_dim % 2) != 0:
        return None
    if _jittor_dtype_name(positions.dtype) not in _POS_DTYPES:
        return None
    q_dt = _jittor_dtype_name(query.dtype)
    if q_dt not in _FLOAT_DTYPES or _jittor_dtype_name(key.dtype) != q_dt:
        return None
    if (_jittor_dtype_name(query_weight.dtype) not in _FLOAT_DTYPES
            or _jittor_dtype_name(key_weight.dtype) not in _FLOAT_DTYPES
            or _jittor_dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES):
        return None
    try:
        q_shape = tuple(int(s) for s in query.shape)
        k_shape = tuple(int(s) for s in key.shape)
        qw_shape = tuple(int(s) for s in query_weight.shape)
        kw_shape = tuple(int(s) for s in key_weight.shape)
        c_shape = tuple(int(s) for s in cos_sin_cache.shape)
        toks = int(positions.numel())
    except Exception:
        return None
    if len(q_shape) != 2 or len(k_shape) != 2 or len(c_shape) != 2:
        return None
    if q_shape[0] != toks or k_shape[0] != toks:
        return None
    if q_shape[1] <= 0 or (q_shape[1] % head_size) != 0:
        return None
    if k_shape[1] <= 0 or (k_shape[1] % head_size) != 0:
        return None
    if qw_shape != (head_size,) or kw_shape != (head_size,):
        return None
    if c_shape[0] <= 0 or c_shape[1] < rotary_dim:
        return None
    q_heads = q_shape[1] // head_size
    k_heads = k_shape[1] // head_size
    if q_heads + k_heads > 2147483647:
        return None
    return (
        toks,
        q_heads,
        k_heads,
        head_size,
        rotary_dim,
        float(eps),
    )


def _qk_rms_norm_rotary_supported(*args):
    return _qk_rms_norm_rotary_contract(*args) is not None


_QK_RMS_NORM_ROTARY_HEADER = r"""
#include <ops/composite/index_bounds.h>
"""

_QK_RMS_NORM_ROTARY_SRC = r"""
__device__ __forceinline__ float qk_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__global__ __launch_bounds__(%(threads)d) static void qk_rms_norm_rotary_kernel(
        const in0_type* __restrict__ positions,
        const in1_type* __restrict__ query,
        const in2_type* __restrict__ key,
        const in3_type* __restrict__ q_weight,
        const in4_type* __restrict__ k_weight,
        const in5_type* __restrict__ cache,
        out0_type* __restrict__ out_q,
        out1_type* __restrict__ out_k,
        int64_t tokens,
        int q_heads,
        int k_heads,
        int head_dim,
        int rotary_dim,
        int64_t cache_rows,
        int64_t cache_stride,
        float eps,
        jittor::IndexFault* device_fault) {
    constexpr int kWarps = %(threads)d / 32;
    __shared__ float warp_buf[kWarps];
    __shared__ float smem[256];
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int64_t slots = (int64_t)q_heads + (int64_t)k_heads;
    const int64_t total_heads = tokens * slots;
    const int half = rotary_dim >> 1;
    for (int64_t ghead = (int64_t)blockIdx.x; ghead < total_heads; ghead += gridDim.x) {
        const int64_t tok = ghead / slots;
        const int h = (int)(ghead - tok * slots);
        const bool is_q = h < q_heads;
        const int64_t head_off = is_q
            ? (tok * (int64_t)q_heads + h) * (int64_t)head_dim
            : (tok * (int64_t)k_heads + (h - q_heads)) * (int64_t)head_dim;
        float val = 0.0f;
        float sq = 0.0f;
        if (d < head_dim) {
            val = is_q
                ? static_cast<float>(query[head_off + d])
                : static_cast<float>(key[head_off + d]);
            sq = val * val;
        }
        sq = qk_warp_sum(sq);
        if (lane == 0) warp_buf[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float total = (lane < kWarps) ? warp_buf[lane] : 0.0f;
            total = qk_warp_sum(total);
            if (lane == 0) warp_buf[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv = warp_buf[0];
        if (d < head_dim) {
            float norm = val * inv;
            norm = static_cast<float>(out0_type(norm));
            const float w = is_q
                ? static_cast<float>(q_weight[d])
                : static_cast<float>(k_weight[d]);
            smem[d] = static_cast<float>(out0_type(norm * w));
        }
        __syncthreads();
        if (d < half) {
            const int64_t pos = jittor::bounded_index(
                static_cast<int64_t>(positions[tok]), cache_rows, 0, device_fault);
            const int64_t cbase = pos * cache_stride;
            const float x1 = smem[d];
            const float x2 = smem[d + half];
            const float c = static_cast<float>(cache[cbase + d]);
            const float s = static_cast<float>(cache[cbase + half + d]);
            const out0_type y1 = out0_type(x1 * c - x2 * s);
            const out0_type y2 = out0_type(x2 * c + x1 * s);
            if (is_q) {
                out_q[head_off + d] = y1;
                out_q[head_off + d + half] = y2;
            } else {
                out_k[head_off + d] = y1;
                out_k[head_off + d + half] = y2;
            }
        } else if (d >= rotary_dim && d < head_dim) {
            const out0_type pass = out0_type(smem[d]);
            if (is_q) out_q[head_off + d] = pass;
            else out_k[head_off + d] = pass;
        }
        __syncthreads();
    }
}
const int64_t tokens = in1->shape[0];
const int q_heads = static_cast<int>(data["q_heads"]);
const int k_heads = static_cast<int>(data["k_heads"]);
const int head_dim = static_cast<int>(data["head_dim"]);
const int rotary_dim = static_cast<int>(data["rotary_dim"]);
const float eps = static_cast<float>(data["eps"]);
const int64_t total_heads = tokens * ((int64_t)q_heads + (int64_t)k_heads);
if (total_heads > 0) {
    const unsigned blocks = static_cast<unsigned>(
        total_heads < 262144LL ? total_heads : 262144LL);
    qk_rms_norm_rotary_kernel<<<blocks, %(threads)d>>>(
        in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p,
        tokens, q_heads, k_heads, head_dim, rotary_dim,
        in5->shape[0], in5->shape[1], eps, jittor::device_index_fault());
}
CHECK(0 == cudaGetLastError());
"""


@optional_kernel("nn.grouped_qk_rms_norm_rotary", "cuda",
                 supports=_qk_rms_norm_rotary_supported)
def _qk_rms_norm_rotary_cuda(
    positions,
    query,
    key,
    query_weight,
    key_weight,
    cos_sin_cache,
    head_size,
    rotary_dim,
    is_neox,
    eps,
):
    """Fused CUDA Q/K RMSNorm + NeoX RoPE in one kernel launch."""
    contract = _qk_rms_norm_rotary_contract(
        positions, query, key, query_weight, key_weight,
        cos_sin_cache, head_size, rotary_dim, is_neox, eps)
    if contract is None:
        return None
    toks, q_heads, k_heads, head_dim, rot_dim, eps_val = contract
    if toks == 0:
        return _stop_grad_outputs((
            jt.empty(query.shape, dtype=query.dtype),
            jt.empty(key.shape, dtype=key.dtype),
        ))
    threads = _block_threads_for_head(head_dim)
    cuda_src = cached_source(_QK_RMS_NORM_ROTARY_SRC, {"threads": threads})
    return _stop_grad_outputs(jt.code(
        [query.shape, key.shape],
        [query.dtype, key.dtype],
        [positions, query, key, query_weight, key_weight, cos_sin_cache],
        cuda_header=_QK_RMS_NORM_ROTARY_HEADER,
        cuda_src=cuda_src,
        data={
            "q_heads": float(q_heads),
            "k_heads": float(k_heads),
            "head_dim": float(head_dim),
            "rotary_dim": float(rot_dim),
            "eps": eps_val,
        },
        backend="cuda",
    ))


def _qkv_split_qk_rms_norm_rotary_contract(
    qkv,
    query_weight,
    key_weight,
    positions,
    cos_sin_cache,
    head_size,
    num_q_heads,
    num_kv_heads,
    rotary_dim,
    is_neox,
    eps,
    round_before_weight=False,
):
    tensors = (qkv, query_weight, key_weight, positions, cos_sin_cache)
    if not all(isinstance(v, jt.Var) for v in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if _autocast_active(qkv, query_weight, key_weight, cos_sin_cache):
        return None
    if not bool(is_neox):
        return None
    if not (
        _valid_int_dim(head_size)
        and _valid_int_dim(num_q_heads)
        and _valid_int_dim(num_kv_heads)
        and _valid_int_dim(rotary_dim)
        and _valid_eps(eps)
    ):
        return None
    if head_size <= 0 or head_size > 256 or num_q_heads <= 0 or num_kv_heads <= 0:
        return None
    if num_q_heads + 2 * num_kv_heads > 2147483647:
        return None
    if rotary_dim <= 0 or rotary_dim > head_size or (rotary_dim % 2) != 0:
        return None
    if _jittor_dtype_name(positions.dtype) not in _POS_DTYPES:
        return None
    qkv_dt = _jittor_dtype_name(qkv.dtype)
    if qkv_dt not in _FLOAT_DTYPES:
        return None
    if (_jittor_dtype_name(query_weight.dtype) not in _FLOAT_DTYPES
            or _jittor_dtype_name(key_weight.dtype) not in _FLOAT_DTYPES
            or _jittor_dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES):
        return None
    try:
        qkv_shape = tuple(int(s) for s in qkv.shape)
        qw_shape = tuple(int(s) for s in query_weight.shape)
        kw_shape = tuple(int(s) for s in key_weight.shape)
        c_shape = tuple(int(s) for s in cos_sin_cache.shape)
        toks = int(positions.numel())
    except Exception:
        return None
    if len(qkv_shape) < 2 or len(c_shape) != 2:
        return None
    leading = qkv_shape[:-1]
    if math.prod(leading) != toks:
        return None
    expected_width = (num_q_heads + 2 * num_kv_heads) * head_size
    if qkv_shape[-1] != expected_width:
        return None
    if qw_shape != (head_size,) or kw_shape != (head_size,):
        return None
    if c_shape[0] <= 0 or c_shape[1] < rotary_dim:
        return None
    return (
        leading,
        toks,
        num_q_heads,
        num_kv_heads,
        head_size,
        rotary_dim,
        float(eps),
        bool(round_before_weight),
    )


def _qkv_split_qk_rms_norm_rotary_supported(*args, **kwargs):
    return _qkv_split_qk_rms_norm_rotary_contract(*args, **kwargs) is not None


_QKV_SPLIT_BF16_VEC_BLOCK = r"""
__global__ __launch_bounds__(128) static void qkv_split_bf16_vec128(
        const in0_type* __restrict__ qkv,
        const in1_type* __restrict__ q_weight,
        const in2_type* __restrict__ k_weight,
        const in3_type* __restrict__ positions,
        const in4_type* __restrict__ cache,
        out0_type* __restrict__ out_q,
        out1_type* __restrict__ out_k,
        out2_type* __restrict__ out_v,
        int64_t tokens,
        int q_heads,
        int kv_heads,
        int64_t cache_rows,
        int64_t cache_stride,
        float eps,
        jittor::IndexFault* device_fault) {
    constexpr int D = 128;
    const int64_t slots = (int64_t)q_heads + 2LL * (int64_t)kv_heads;
    const int hw = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const unsigned mask16 = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int64_t total_heads = tokens * slots;
    const int64_t stride_heads = (int64_t)gridDim.x * 8LL;
    for (int64_t ghead = (int64_t)blockIdx.x * 8LL + hw;
            ghead < total_heads; ghead += stride_heads) {
        const int64_t tok = ghead / slots;
        const int h = (int)(ghead - tok * slots);
        const int64_t qkv_off = (tok * (int64_t)slots + h) * (int64_t)D;
        const uint4 raw = reinterpret_cast<const uint4*>(qkv + qkv_off)[lane16];
        if (h >= q_heads + kv_heads) {
            const int vh = h - q_heads - kv_heads;
            const int64_t v_off = (tok * (int64_t)kv_heads + vh) * (int64_t)D;
            reinterpret_cast<uint4*>(out_v + v_off)[lane16] = raw;
            continue;
        }
        const bool is_q = h < q_heads;
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p2[j]);
            vals[2 * j] = f.x;
            vals[2 * j + 1] = f.y;
            part = fmaf(f.x, f.x, part);
            part = fmaf(f.y, f.y, part);
        }
        part += __shfl_xor_sync(mask16, part, 8, 16);
        part += __shfl_xor_sync(mask16, part, 4, 16);
        part += __shfl_xor_sync(mask16, part, 2, 16);
        part += __shfl_xor_sync(mask16, part, 1, 16);
        const float inv = rsqrtf(part / 128.0f + eps);

        const uint4 w_raw = reinterpret_cast<const uint4*>(
            is_q ? q_weight : k_weight)[lane16];
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float nv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(wp2[j]);
            const __nv_bfloat162 r2 = __floats2bfloat162_rn(
                vals[2 * j] * inv * wf.x, vals[2 * j + 1] * inv * wf.y);
            const float2 rf = __bfloat1622float2(r2);
            nv[2 * j] = rf.x;
            nv[2 * j + 1] = rf.y;
        }

        const int64_t pos = jittor::bounded_index(
            static_cast<int64_t>(positions[tok]), cache_rows, 0, device_fault);
        const int half_lane = lane16 & 7;
        const in4_type* c_row = cache + pos * cache_stride;
        const uint4 c_raw = reinterpret_cast<const uint4*>(c_row)[half_lane];
        const uint4 s_raw = reinterpret_cast<const uint4*>(c_row + 64)[half_lane];
        const __nv_bfloat162* cp2 = reinterpret_cast<const __nv_bfloat162*>(&c_raw);
        const __nv_bfloat162* sp2 = reinterpret_cast<const __nv_bfloat162*>(&s_raw);

        uint4 out_raw;
        __nv_bfloat162* op2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        const bool is_left = lane16 < 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 cf = __bfloat1622float2(cp2[j]);
            const float2 sf = __bfloat1622float2(sp2[j]);
            const float x0 = nv[2 * j];
            const float x1 = nv[2 * j + 1];
            const float p0 = __shfl_xor_sync(mask16, x0, 8, 16);
            const float p1 = __shfl_xor_sync(mask16, x1, 8, 16);
            const float y0 = is_left ? (x0 * cf.x - p0 * sf.x) : (x0 * cf.x + p0 * sf.x);
            const float y1 = is_left ? (x1 * cf.y - p1 * sf.y) : (x1 * cf.y + p1 * sf.y);
            op2[j] = __floats2bfloat162_rn(y0, y1);
        }
        if (is_q) {
            const int64_t q_off = (tok * (int64_t)q_heads + h) * (int64_t)D;
            reinterpret_cast<uint4*>(out_q + q_off)[lane16] = out_raw;
        } else {
            const int kh = h - q_heads;
            const int64_t k_off = (tok * (int64_t)kv_heads + kh) * (int64_t)D;
            reinterpret_cast<uint4*>(out_k + k_off)[lane16] = out_raw;
        }
    }
}
"""

_QKV_SPLIT_GENERIC_SRC = r"""
__device__ __forceinline__ float qkv_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
%(bf16_vec_kernel)s
__global__ __launch_bounds__(%(threads)d) static void qkv_split_qk_rms_norm_rotary_kernel(
        const in0_type* __restrict__ qkv,
        const in1_type* __restrict__ q_weight,
        const in2_type* __restrict__ k_weight,
        const in3_type* __restrict__ positions,
        const in4_type* __restrict__ cache,
        out0_type* __restrict__ out_q,
        out1_type* __restrict__ out_k,
        out2_type* __restrict__ out_v,
        int64_t tokens,
        int q_heads,
        int kv_heads,
        int head_dim,
        int rotary_dim,
        int64_t cache_rows,
        int64_t cache_stride,
        float eps,
        jittor::IndexFault* device_fault) {
    constexpr int kWarps = %(threads)d / 32;
    __shared__ float warp_buf[kWarps];
    __shared__ float smem[256];
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int64_t slots = (int64_t)q_heads + 2LL * (int64_t)kv_heads;
    const int64_t total_heads = tokens * slots;
    const int half = rotary_dim >> 1;
    for (int64_t ghead = (int64_t)blockIdx.x; ghead < total_heads; ghead += gridDim.x) {
        const int64_t tok = ghead / slots;
        const int h = (int)(ghead - tok * slots);
        const int64_t qkv_off = (tok * slots + h) * (int64_t)head_dim;
        if (h >= q_heads + kv_heads) {
            if (d < head_dim) {
                const int vh = h - q_heads - kv_heads;
                const int64_t v_off = (tok * (int64_t)kv_heads + vh) * (int64_t)head_dim;
                out_v[v_off + d] = qkv[qkv_off + d];
            }
            continue;
        }
        const bool is_q = h < q_heads;
        float val = 0.0f;
        float sq = 0.0f;
        if (d < head_dim) {
            val = static_cast<float>(qkv[qkv_off + d]);
            sq = val * val;
        }
        sq = qkv_warp_sum(sq);
        if (lane == 0) warp_buf[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float total = (lane < kWarps) ? warp_buf[lane] : 0.0f;
            total = qkv_warp_sum(total);
            if (lane == 0) warp_buf[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv = warp_buf[0];
        if (d < head_dim) {
            float norm = val * inv;
            if (%(round_before_weight)d)
                norm = static_cast<float>(out0_type(norm));
            const float w = is_q
                ? static_cast<float>(q_weight[d])
                : static_cast<float>(k_weight[d]);
            smem[d] = static_cast<float>(out0_type(norm * w));
        }
        __syncthreads();
        if (d < half) {
            const int64_t pos = jittor::bounded_index(
                static_cast<int64_t>(positions[tok]), cache_rows, 0, device_fault);
            const int64_t cbase = pos * cache_stride;
            const float x1 = smem[d];
            const float x2 = smem[d + half];
            const float c = static_cast<float>(cache[cbase + d]);
            const float s = static_cast<float>(cache[cbase + half + d]);
            const out0_type y1 = out0_type(x1 * c - x2 * s);
            const out0_type y2 = out0_type(x2 * c + x1 * s);
            if (is_q) {
                const int64_t q_off = (tok * (int64_t)q_heads + h) * (int64_t)head_dim;
                out_q[q_off + d] = y1;
                out_q[q_off + d + half] = y2;
            } else {
                const int kh = h - q_heads;
                const int64_t k_off = (tok * (int64_t)kv_heads + kh) * (int64_t)head_dim;
                out_k[k_off + d] = y1;
                out_k[k_off + d + half] = y2;
            }
        } else if (d >= rotary_dim && d < head_dim) {
            const out0_type pass = out0_type(smem[d]);
            if (is_q) {
                const int64_t q_off = (tok * (int64_t)q_heads + h) * (int64_t)head_dim;
                out_q[q_off + d] = pass;
            } else {
                const int kh = h - q_heads;
                const int64_t k_off = (tok * (int64_t)kv_heads + kh) * (int64_t)head_dim;
                out_k[k_off + d] = pass;
            }
        }
        __syncthreads();
    }
}
const int q_heads = static_cast<int>(data["q_heads"]);
const int kv_heads = static_cast<int>(data["kv_heads"]);
const int head_dim = static_cast<int>(data["head_dim"]);
const int rotary_dim = static_cast<int>(data["rotary_dim"]);
const float eps = static_cast<float>(data["eps"]);
const int64_t tokens = in3->num;
const int64_t slots = (int64_t)q_heads + 2LL * (int64_t)kv_heads;
const int64_t total_heads = tokens * slots;
if (total_heads > 0) {
    %(bf16_vec_dispatch)s{
        const unsigned blocks = static_cast<unsigned>(
            total_heads < 262144LL ? total_heads : 262144LL);
        qkv_split_qk_rms_norm_rotary_kernel<<<blocks, %(threads)d>>>(
            in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p, out2_p,
            tokens, q_heads, kv_heads, head_dim, rotary_dim,
            in4->shape[0], in4->shape[1], eps, jittor::device_index_fault());
    }
}
CHECK(0 == cudaGetLastError());
"""

_QKV_SPLIT_BF16_DISPATCH = r"""
    const uintptr_t ptr_mask = (uintptr_t)in0_p | (uintptr_t)in1_p | (uintptr_t)in2_p
                             | (uintptr_t)in4_p | (uintptr_t)out0_p
                             | (uintptr_t)out1_p | (uintptr_t)out2_p;
    if (head_dim == 128 && rotary_dim == 128
            && ((ptr_mask & 15u) == 0) && ((in4->shape[1] & 7) == 0)) {
        const int64_t vec_blocks = (total_heads + 7LL) / 8LL;
        const unsigned blocks = static_cast<unsigned>(
            vec_blocks < 262144LL ? vec_blocks : 262144LL);
        qkv_split_bf16_vec128<<<blocks, 128>>>(
            in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p, out2_p,
            tokens, q_heads, kv_heads, in4->shape[0], in4->shape[1],
            eps, jittor::device_index_fault());
    } else
"""


@optional_kernel("nn.qkv_split_qk_rms_norm_rotary.inference", "cuda",
                 supports=_qkv_split_qk_rms_norm_rotary_supported)
def _qkv_split_qk_rms_norm_rotary_cuda(
    qkv,
    query_weight,
    key_weight,
    positions,
    cos_sin_cache,
    head_size,
    num_q_heads,
    num_kv_heads,
    rotary_dim,
    is_neox,
    eps,
    round_before_weight=False,
):
    """Fused CUDA QKV split + Q/K RMSNorm + NeoX RoPE in one kernel launch."""
    contract = _qkv_split_qk_rms_norm_rotary_contract(
        qkv, query_weight, key_weight, positions, cos_sin_cache,
        head_size, num_q_heads, num_kv_heads, rotary_dim, is_neox, eps,
        round_before_weight=round_before_weight)
    if contract is None:
        return None
    leading, toks, q_heads, kv_heads, head_dim, rot_dim, eps_val, rbw = contract
    q_shape = leading + (q_heads * head_dim,)
    k_shape = leading + (kv_heads * head_dim,)
    v_shape = leading + (kv_heads * head_dim,)
    if toks == 0:
        from jittor._core.var import device_scope_like
        with device_scope_like(qkv, prefer_reference=True):
            return _stop_grad_outputs((
                jt.empty(q_shape, dtype=qkv.dtype),
                jt.empty(k_shape, dtype=qkv.dtype),
                jt.empty(v_shape, dtype=qkv.dtype),
            ))
    use_bf16_vec = (
        not rbw
        and head_dim == 128
        and rot_dim == 128
        and _jittor_dtype_name(qkv.dtype) == "bfloat16"
        and _jittor_dtype_name(query_weight.dtype) == "bfloat16"
        and _jittor_dtype_name(key_weight.dtype) == "bfloat16"
        and _jittor_dtype_name(cos_sin_cache.dtype) == "bfloat16"
    )
    threads = _block_threads_for_head(head_dim)
    header = _QK_RMS_NORM_ROTARY_HEADER
    if use_bf16_vec:
        header = "#include <cuda_bf16.h>\n" + header
    cuda_src = cached_source(_QKV_SPLIT_GENERIC_SRC, {
        "threads": threads,
        "round_before_weight": int(rbw),
        "bf16_vec_kernel": _QKV_SPLIT_BF16_VEC_BLOCK if use_bf16_vec else "",
        "bf16_vec_dispatch": _QKV_SPLIT_BF16_DISPATCH if use_bf16_vec else "",
    })
    return _stop_grad_outputs(jt.code(
        [q_shape, k_shape, v_shape],
        [qkv.dtype, qkv.dtype, qkv.dtype],
        [qkv, query_weight, key_weight, positions, cos_sin_cache],
        cuda_header=header,
        cuda_src=cuda_src,
        data={
            "q_heads": float(q_heads),
            "kv_heads": float(kv_heads),
            "head_dim": float(head_dim),
            "rotary_dim": float(rot_dim),
            "eps": eps_val,
        },
        backend="cuda",
    ))


__all__ = ["packed_qkv_rms_rope_cuda"]
