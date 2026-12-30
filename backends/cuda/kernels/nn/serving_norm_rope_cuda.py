"""Private CUDA inference kernels for rotary_inv_freq, separate QK RMSNorm-RoPE, and exact RMSNorm."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source

_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INT_DTYPES = ("int32", "int64")

_SERVING_NORM_ROPE_HEADER = r"""
#include <math.h>
#include <stdint.h>

namespace jt_norm_rope {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem_warps[warp] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 8) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem_warps[0] = total;
        }
    }
    __syncthreads();
    const float result = smem_warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float warp_reduce_max_nan(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, val, offset);
        val = (isnan(val) || isnan(other)) ? NAN : fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    val = warp_reduce_max_nan(val);
    if (lane == 0) {
        smem_warps[warp] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 8) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_max_nan(total);
        if (lane == 0) {
            smem_warps[0] = total;
        }
    }
    __syncthreads();
    const float result = smem_warps[0];
    __syncthreads();
    return result;
}

__global__ void rotary_inv_freq_kernel(
        float* __restrict__ out,
        int64_t half_dim,
        float base) {
    const float rotary_dim_f = static_cast<float>(half_dim) * 2.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         i < half_dim; i += stride) {
        const float exp_v = (static_cast<float>(i) * 2.0f) / rotary_dim_f;
        out[i] = 1.0f / powf(base, exp_v);
    }
}

template <typename ValT, typename WtT, typename CsT, typename PosT, bool IS_NEOX>
__global__ void qk_rms_norm_rotary_one_kernel(
        const ValT* __restrict__ x,
        const WtT* __restrict__ weight,
        const CsT* __restrict__ cos_sin,
        const PosT* __restrict__ positions,
        ValT* __restrict__ out,
        int64_t tokens,
        int64_t heads,
        int64_t head_dim,
        int64_t rotary_dim,
        int64_t cs_cols,
        int64_t max_pos,
        float eps,
        float weight_offset) {
    __shared__ float smem_warps[8];
    const int64_t total_heads = tokens * heads;
    const int64_t half = rotary_dim >> 1;

    for (int64_t task = static_cast<int64_t>(blockIdx.x);
         task < total_heads; task += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok = task / heads;
        const ValT* x_row = x + task * head_dim;
        ValT* o_row = out + task * head_dim;

        float local_sq = 0.0f;
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < head_dim; d += static_cast<int64_t>(blockDim.x)) {
            const float v = static_cast<float>(x_row[d]);
            local_sq = fmaf(v, v, local_sq);
        }
        const float total_sq = block_reduce_sum_256(local_sq, smem_warps);
        const float var_eps = total_sq / static_cast<float>(head_dim) + eps;
        float row_scale = 1.0f;
        bool use_scaled = false;
        float inv_rms;
        if (isfinite(total_sq) && isfinite(var_eps) && var_eps > 1e-30f) {
            inv_rms = rsqrtf(var_eps);
        } else {
            float local_amax = 0.0f;
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < head_dim; d += static_cast<int64_t>(blockDim.x)) {
                const float av = fabsf(static_cast<float>(x_row[d]));
                local_amax = (isnan(av) || isnan(local_amax)) ? NAN : fmaxf(local_amax, av);
            }
            const float row_amax = block_reduce_max_256(local_amax, smem_warps);
            const float sqrt_eps = (eps > 0.0f) ? sqrtf(eps) : 0.0f;
            const float cand_scale = (sqrt_eps > 0.0f) ? fmaxf(row_amax, sqrt_eps) : row_amax;
            if (isfinite(row_amax) && cand_scale > 0.0f) {
                row_scale = cand_scale;
                use_scaled = true;
                float scaled_sq = 0.0f;
                for (int64_t d = static_cast<int64_t>(threadIdx.x);
                     d < head_dim; d += static_cast<int64_t>(blockDim.x)) {
                    const float sv = static_cast<float>(x_row[d]) / row_scale;
                    scaled_sq = fmaf(sv, sv, scaled_sq);
                }
                const float total_scaled_sq = block_reduce_sum_256(scaled_sq, smem_warps);
                const float eps_r = (sqrt_eps > 0.0f) ? (sqrt_eps / row_scale) : 0.0f;
                inv_rms = rsqrtf(total_scaled_sq / static_cast<float>(head_dim) + eps_r * eps_r);
            } else {
                inv_rms = rsqrtf(var_eps);
            }
        }

        const int64_t pos = static_cast<int64_t>(positions[tok]);
        const bool valid_pos = (pos >= 0 && pos < max_pos);
        const CsT* cs_row = valid_pos ? (cos_sin + pos * cs_cols) : nullptr;

        for (int64_t p = static_cast<int64_t>(threadIdx.x);
             p < half; p += static_cast<int64_t>(blockDim.x)) {
            const int64_t d1 = IS_NEOX ? p : (2 * p);
            const int64_t d2 = IS_NEOX ? (p + half) : (2 * p + 1);
            const float v1 = static_cast<float>(x_row[d1]);
            const float v2 = static_cast<float>(x_row[d2]);
            const float u1 = use_scaled ? ((v1 / row_scale) * inv_rms) : (v1 * inv_rms);
            const float u2 = use_scaled ? ((v2 / row_scale) * inv_rms) : (v2 * inv_rms);
            const float n1 = u1 * (static_cast<float>(weight[d1]) + weight_offset);
            const float n2 = u2 * (static_cast<float>(weight[d2]) + weight_offset);
            if (valid_pos) {
                const float c = static_cast<float>(cs_row[p]);
                const float s = static_cast<float>(cs_row[half + p]);
                o_row[d1] = static_cast<ValT>(n1 * c - n2 * s);
                o_row[d2] = static_cast<ValT>(n2 * c + n1 * s);
            } else {
                o_row[d1] = static_cast<ValT>(n1);
                o_row[d2] = static_cast<ValT>(n2);
            }
        }
        for (int64_t d = rotary_dim + static_cast<int64_t>(threadIdx.x);
             d < head_dim; d += static_cast<int64_t>(blockDim.x)) {
            const float vd = static_cast<float>(x_row[d]);
            const float ud = use_scaled ? ((vd / row_scale) * inv_rms) : (vd * inv_rms);
            const float nv = ud * (static_cast<float>(weight[d]) + weight_offset);
            o_row[d] = static_cast<ValT>(nv);
        }
    }
}

template <typename ValT, typename WtT, bool HAS_WEIGHT, bool BATCHED_WEIGHT,
          bool HAS_RESIDUAL, bool FP32_RESIDUAL>
__global__ void rms_norm_exact_kernel(
        const ValT* __restrict__ x,
        const WtT* __restrict__ weight,
        const ValT* __restrict__ residual,
        ValT* __restrict__ out,
        ValT* __restrict__ res_out,
        int64_t total_rows,
        int64_t rows_per_batch,
        int64_t hidden,
        float eps,
        float weight_offset) {
    __shared__ float smem_warps[8];

    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < total_rows; row += static_cast<int64_t>(gridDim.x)) {
        const ValT* x_row = x + row * hidden;
        ValT* o_row = out + row * hidden;
        const ValT* r_row = HAS_RESIDUAL ? (residual + row * hidden) : nullptr;
        ValT* ro_row = HAS_RESIDUAL ? (res_out + row * hidden) : nullptr;

        float local_sq = 0.0f;
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < hidden; d += static_cast<int64_t>(blockDim.x)) {
            float v = static_cast<float>(x_row[d]);
            if (HAS_RESIDUAL) {
                const float sum_f = v + static_cast<float>(r_row[d]);
                const ValT sum_q = static_cast<ValT>(sum_f);
                ro_row[d] = sum_q;
                v = FP32_RESIDUAL ? sum_f : static_cast<float>(sum_q);
            }
            local_sq = fmaf(v, v, local_sq);
        }
        const float total_sq = block_reduce_sum_256(local_sq, smem_warps);
        const float var_eps = total_sq / static_cast<float>(hidden) + eps;
        float row_scale = 1.0f;
        bool use_scaled = false;
        float inv_rms;
        if (isfinite(total_sq) && isfinite(var_eps) && var_eps > 1e-30f) {
            inv_rms = rsqrtf(var_eps);
        } else {
            float local_amax = 0.0f;
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < hidden; d += static_cast<int64_t>(blockDim.x)) {
                float v;
                if (HAS_RESIDUAL) {
                    v = FP32_RESIDUAL
                        ? (static_cast<float>(x_row[d]) + static_cast<float>(r_row[d]))
                        : static_cast<float>(ro_row[d]);
                } else {
                    v = static_cast<float>(x_row[d]);
                }
                const float av = fabsf(v);
                local_amax = (isnan(av) || isnan(local_amax)) ? NAN : fmaxf(local_amax, av);
            }
            const float row_amax = block_reduce_max_256(local_amax, smem_warps);
            const float sqrt_eps = (eps > 0.0f) ? sqrtf(eps) : 0.0f;
            const float cand_scale = (sqrt_eps > 0.0f) ? fmaxf(row_amax, sqrt_eps) : row_amax;
            if (isfinite(row_amax) && cand_scale > 0.0f) {
                row_scale = cand_scale;
                use_scaled = true;
                float scaled_sq = 0.0f;
                for (int64_t d = static_cast<int64_t>(threadIdx.x);
                     d < hidden; d += static_cast<int64_t>(blockDim.x)) {
                    float v;
                    if (HAS_RESIDUAL) {
                        v = FP32_RESIDUAL
                            ? (static_cast<float>(x_row[d]) + static_cast<float>(r_row[d]))
                            : static_cast<float>(ro_row[d]);
                    } else {
                        v = static_cast<float>(x_row[d]);
                    }
                    const float sv = v / row_scale;
                    scaled_sq = fmaf(sv, sv, scaled_sq);
                }
                const float total_scaled_sq = block_reduce_sum_256(scaled_sq, smem_warps);
                const float eps_r = (sqrt_eps > 0.0f) ? (sqrt_eps / row_scale) : 0.0f;
                inv_rms = rsqrtf(total_scaled_sq / static_cast<float>(hidden) + eps_r * eps_r);
            } else {
                inv_rms = rsqrtf(var_eps);
            }
        }

        const WtT* w_row = nullptr;
        if (HAS_WEIGHT) {
            if (BATCHED_WEIGHT) {
                const int64_t b_idx = row / rows_per_batch;
                w_row = weight + b_idx * hidden;
            } else {
                w_row = weight;
            }
        }

        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < hidden; d += static_cast<int64_t>(blockDim.x)) {
            float v;
            if (HAS_RESIDUAL) {
                v = FP32_RESIDUAL
                    ? (static_cast<float>(x_row[d]) + static_cast<float>(r_row[d]))
                    : static_cast<float>(ro_row[d]);
            } else {
                v = static_cast<float>(x_row[d]);
            }
            float y = use_scaled ? ((v / row_scale) * inv_rms) : (v * inv_rms);
            if (HAS_WEIGHT) {
                y = y * (static_cast<float>(w_row[d]) + weight_offset);
            }
            o_row[d] = static_cast<ValT>(y);
        }
    }
}

}  // namespace jt_norm_rope
"""


def _cuda_placement_ok(*tensors):
    dev_id = None
    for tensor in tensors:
        if not isinstance(tensor, jt.Var):
            return False
        placement = getattr(tensor, "placement_backend", -1)
        if placement not in (-1, 1):
            return False
        did = getattr(tensor, "device_id", -1)
        if did >= 0:
            if dev_id is None:
                dev_id = did
            elif dev_id != did:
                return False
    return True


def _ensure_contiguous(tensor):
    return tensor if tensor._storage_is_contiguous() else tensor.contiguous()


@optional_kernel(
    "nn.rotary_inv_freq_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float32"},
)
def _rotary_inv_freq_cuda(rotary_dim, base):
    half_dim = rotary_dim // 2
    if half_dim <= 0:
        with jt.flag_scope(amp_reg=0):
            return jt.empty((0,), dtype="float32").stop_grad()

    cuda_src = cached_source(
        r"""
        const int64_t half_dim = static_cast<int64_t>(out0_shape0);
        const float base = static_cast<float>(data["base"]);
        const int threads = 128;
        int64_t blocks = (half_dim + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_norm_rope::rotary_inv_freq_kernel<<<static_cast<int>(blocks), threads>>>(
                out0_p, half_dim, base);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {},
    )
    with jt.flag_scope(amp_reg=0):
        out = jt.code(
            (half_dim,),
            "float32",
            [],
            cuda_header=_SERVING_NORM_ROPE_HEADER,
            cuda_src=cuda_src,
            data={
                "base": float(base),
            },
        )
    return _stop_grad_outputs(out)


@optional_kernel(
    "nn.qk_rms_norm_rotary_separate_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "int32", "int64"},
)
def _qk_rms_norm_rotary_separate_cuda(
    query,
    key,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    *,
    eps=1e-6,
    rotary_dim=0,
    is_neox_style=True,
    weight_offset=0.0,
):
    if not _cuda_placement_ok(query, key, q_weight, k_weight, cos_sin_cache, positions):
        return None
    grad_deps = (
        (query, key, q_weight, k_weight, cos_sin_cache)
        if rotary_dim > 0
        else (query, key, q_weight, k_weight)
    )
    if _output_requires_grad(*grad_deps):
        return None

    dtype = _jittor_dtype_name(query.dtype)
    if (
        dtype not in _FLOAT_DTYPES
        or _jittor_dtype_name(key.dtype) != dtype
        or _jittor_dtype_name(q_weight.dtype) not in _FLOAT_DTYPES
        or _jittor_dtype_name(k_weight.dtype) not in _FLOAT_DTYPES
        or _jittor_dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES
        or _jittor_dtype_name(positions.dtype) not in _INT_DTYPES
    ):
        return None

    head_dim = int(q_weight.shape[0])
    q_shape = tuple(int(s) for s in query.shape)
    k_shape = tuple(int(s) for s in key.shape)
    tokens = q_shape[0]
    if tokens <= 0 or head_dim <= 0:
        return None
    q_heads = q_shape[1] if len(q_shape) == 3 else (q_shape[1] // head_dim)
    k_heads = k_shape[1] if len(k_shape) == 3 else (k_shape[1] // head_dim)
    max_pos = int(cos_sin_cache.shape[0])
    cs_cols = int(cos_sin_cache.shape[1])

    query = _ensure_contiguous(query)
    key = _ensure_contiguous(key)
    q_weight = _ensure_contiguous(q_weight)
    k_weight = _ensure_contiguous(k_weight)
    cos_sin_cache = _ensure_contiguous(cos_sin_cache)
    positions = _ensure_contiguous(positions)

    neox_s = "true" if is_neox_style else "false"
    cuda_src = cached_source(
        r"""
        const int64_t tokens = static_cast<int64_t>(data["tokens"]);
        const int64_t heads = static_cast<int64_t>(data["heads"]);
        const int64_t head_dim = static_cast<int64_t>(data["head_dim"]);
        const int64_t rotary_dim = static_cast<int64_t>(data["rotary_dim"]);
        const int64_t cs_cols = static_cast<int64_t>(data["cs_cols"]);
        const int64_t max_pos = static_cast<int64_t>(data["max_pos"]);
        const float eps = static_cast<float>(data["eps"]);
        const float weight_offset = static_cast<float>(data["weight_offset"]);
        int64_t blocks = tokens * heads;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_norm_rope::qk_rms_norm_rotary_one_kernel<
                in0_type, in1_type, in2_type, in3_type, %(neox)s>
                <<<static_cast<int>(blocks), 256>>>(
                    in0_p, in1_p, in2_p, in3_p, out0_p,
                    tokens, heads, head_dim, rotary_dim, cs_cols, max_pos,
                    eps, weight_offset);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {"neox": neox_s},
    )

    with jt.flag_scope(amp_reg=0):
        q_out = jt.code(
            q_shape,
            query.dtype,
            [query, q_weight, cos_sin_cache, positions],
            cuda_header=_SERVING_NORM_ROPE_HEADER,
            cuda_src=cuda_src,
            data={
                "tokens": tokens,
                "heads": q_heads,
                "head_dim": head_dim,
                "rotary_dim": int(rotary_dim),
                "cs_cols": cs_cols,
                "max_pos": max_pos,
                "eps": float(eps),
                "weight_offset": float(weight_offset),
            },
        )
        k_out = jt.code(
            k_shape,
            key.dtype,
            [key, k_weight, cos_sin_cache, positions],
            cuda_header=_SERVING_NORM_ROPE_HEADER,
            cuda_src=cuda_src,
            data={
                "tokens": tokens,
                "heads": k_heads,
                "head_dim": head_dim,
                "rotary_dim": int(rotary_dim),
                "cs_cols": cs_cols,
                "max_pos": max_pos,
                "eps": float(eps),
                "weight_offset": float(weight_offset),
            },
        )
    return _stop_grad_outputs(q_out), _stop_grad_outputs(k_out)


@optional_kernel(
    "nn.rms_norm_exact_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32"},
)
def _rms_norm_exact_cuda(
    x,
    *,
    weight=None,
    eps=1e-6,
    residual=None,
    weight_offset=0.0,
    fp32_residual=False,
    batch_invariant=False,
    batched_weight=False,
):
    tensors = [x]
    if weight is not None:
        tensors.append(weight)
    if residual is not None:
        tensors.append(residual)
    if not _cuda_placement_ok(*tensors):
        return None
    if _output_requires_grad(*tensors):
        return None

    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in _FLOAT_DTYPES:
        return None
    if weight is not None and _jittor_dtype_name(weight.dtype) not in _FLOAT_DTYPES:
        return None
    if residual is not None and _jittor_dtype_name(residual.dtype) != dtype:
        return None

    x_shape = tuple(int(s) for s in x.shape)
    hidden = x_shape[-1]
    total_rows = 1
    for dim in x_shape[:-1]:
        total_rows *= dim
    if total_rows <= 0 or hidden <= 0:
        return None
    rows_per_batch = total_rows // x_shape[0] if (batched_weight and len(x_shape) >= 2 and x_shape[0] > 0) else 1

    x = _ensure_contiguous(x)
    inputs = [x]
    has_w = weight is not None
    has_r = residual is not None
    if has_w:
        weight = _ensure_contiguous(weight)
        inputs.append(weight)
        w_t = "in1_type"
        w_p = "in1_p"
    else:
        w_t = "float"
        w_p = "static_cast<const float*>(nullptr)"

    if has_r:
        residual = _ensure_contiguous(residual)
        r_idx = len(inputs)
        inputs.append(residual)
        r_p = "in%d_p" % r_idx
        ro_p = "out1_p"
    else:
        r_p = "static_cast<const in0_type*>(nullptr)"
        ro_p = "static_cast<out0_type*>(nullptr)"

    cuda_src = cached_source(
        r"""
        const int64_t total_rows = static_cast<int64_t>(data["total_rows"]);
        const int64_t rows_per_batch = static_cast<int64_t>(data["rows_per_batch"]);
        const int64_t hidden = static_cast<int64_t>(data["hidden"]);
        const float eps = static_cast<float>(data["eps"]);
        const float weight_offset = static_cast<float>(data["weight_offset"]);
        int64_t blocks = total_rows;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_norm_rope::rms_norm_exact_kernel<
                in0_type, %(w_t)s, %(has_w)s, %(batched_w)s, %(has_r)s, %(fp32_r)s>
                <<<static_cast<int>(blocks), 256>>>(
                    in0_p, %(w_p)s, %(r_p)s, out0_p, %(ro_p)s,
                    total_rows, rows_per_batch, hidden, eps, weight_offset);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {
            "w_t": w_t,
            "w_p": w_p,
            "r_p": r_p,
            "ro_p": ro_p,
            "has_w": "true" if has_w else "false",
            "batched_w": "true" if batched_weight else "false",
            "has_r": "true" if has_r else "false",
            "fp32_r": "true" if fp32_residual else "false",
        },
    )

    data = {
        "total_rows": total_rows,
        "rows_per_batch": rows_per_batch,
        "hidden": hidden,
        "eps": float(eps),
        "weight_offset": float(weight_offset),
    }
    with jt.flag_scope(amp_reg=0):
        if has_r:
            y, r_out = jt.code(
                [x_shape, x_shape],
                [x.dtype, x.dtype],
                inputs,
                cuda_header=_SERVING_NORM_ROPE_HEADER,
                cuda_src=cuda_src,
                data=data,
            )
            return _stop_grad_outputs(y), _stop_grad_outputs(r_out)
        y = jt.code(
            x_shape,
            x.dtype,
            inputs,
            cuda_header=_SERVING_NORM_ROPE_HEADER,
            cuda_src=cuda_src,
            data=data,
        )
        return _stop_grad_outputs(y)
