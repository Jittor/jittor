"""Jittor-backed Neighborhood Attention (NATTEN 0.21-compatible) functional API.

Provides ``na1d``, ``na2d``, ``na3d``, and ``attention`` with exact NATTEN
window-clamping, stride, dilation, and causal semantics:

* On CUDA inference (``not requires_grad`` and no ``additional_keys``): runs
  fused warp-per-query online-softmax CUDA kernels via ``jt.code`` with O(1)
  auxiliary memory and support for arbitrary ``D_q != D_v`` and
  ``float32``/``float16``/``bfloat16``/``float64`` dtypes.
* On CPU, autograd (``requires_grad=True``), or with ``additional_keys`` /
  ``additional_values``: runs an exact differentiable implementation.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import jittor as jt
import torch
import torch.nn.functional as F

__all__ = ["na1d", "na2d", "na3d", "attention"]


def _normalize_tuple(val, ndim: int, name: str, elem_type=int) -> Tuple:
    if isinstance(val, (tuple, list)):
        if len(val) != ndim:
            raise ValueError(f"{name} must have length {ndim}, got {val!r}")
        return tuple(elem_type(v) for v in val)
    return (elem_type(val),) * ndim


def _check_na_args(
    spatial_shape: Tuple[int, ...],
    kernel_size: Tuple[int, ...],
    stride: Tuple[int, ...],
    dilation: Tuple[int, ...],
    is_causal: Tuple[bool, ...],
) -> None:
    for dim, (length, k, s, d, _c) in enumerate(
        zip(spatial_shape, kernel_size, stride, dilation, is_causal)
    ):
        if k < 1:
            raise ValueError(f"kernel_size[{dim}] must be >= 1, got {k}")
        if s < 1 or s > k:
            raise ValueError(f"stride[{dim}] must satisfy 1 <= stride <= kernel_size, got s={s}, k={k}")
        if d < 1:
            raise ValueError(f"dilation[{dim}] must be >= 1, got {d}")
        if k * d > length:
            raise ValueError(
                f"kernel_size[{dim}] * dilation[{dim}] ({k} * {d}) must be <= spatial length ({length})"
            )


def _window_bounds_1d(index: int, length: int, kernel_size: int, stride: int, dilation: int, is_causal: bool):
    """Exact NATTEN 1D neighborhood indices in original coordinate space."""
    r = index % dilation
    q = index // dilation
    sub_len = (length - 1 - r) // dilation + 1
    if is_causal:
        leader = min((q // stride) * stride + stride - 1, sub_len - 1)
        w_start = max(leader - kernel_size + 1, 0)
        w_end = min(q + 1, sub_len)
    else:
        r_left = kernel_size // 2
        r_right = (kernel_size // 2) + (kernel_size % 2) - 1
        leader = min((q // stride) * stride + (stride // 2), sub_len - 1)
        w_start = max(leader - r_left, 0)
        if leader + r_right >= sub_len:
            w_start += sub_len - r_right - leader - 1
        w_end = w_start + kernel_size
    return r, w_start, w_end


def _precompute_axis_gather(length: int, kernel_size: int, stride: int, dilation: int, is_causal: bool, device):
    """Return (idx [L, K], valid [L, K]) tensors for exact 1D neighborhood gather."""
    idx_rows = []
    valid_rows = []
    for i in range(length):
        r, w_start, w_end = _window_bounds_1d(i, length, kernel_size, stride, dilation, is_causal)
        row_idx = []
        row_val = []
        for t in range(kernel_size):
            pos = w_start + t
            if pos < w_end:
                row_idx.append(r + pos * dilation)
                row_val.append(True)
            else:
                row_idx.append(0)
                row_val.append(False)
        idx_rows.append(row_idx)
        valid_rows.append(row_val)
    idx_t = torch.tensor(idx_rows, dtype=torch.int64, device=device)
    valid_t = torch.tensor(valid_rows, dtype=torch.bool, device=device)
    return idx_t, valid_t


def _na_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    na_dim: int,
    kernel_size: Tuple[int, ...],
    stride: Tuple[int, ...],
    dilation: Tuple[int, ...],
    is_causal: Tuple[bool, ...],
    scale: float,
    additional_keys: Optional[torch.Tensor] = None,
    additional_values: Optional[torch.Tensor] = None,
    return_lse: bool = False,
):
    """Exact differentiable neighborhood attention for 1D/2D/3D (CPU & autograd)."""
    B = int(query.shape[0])
    spatial = tuple(int(s) for s in query.shape[1 : 1 + na_dim])
    H = int(query.shape[1 + na_dim])
    Dq = int(query.shape[2 + na_dim])
    Dv = int(value.shape[2 + na_dim])
    device = query.device
    orig_dtype = query.dtype

    # Build per-axis gather tables and Cartesian neighborhood coordinates
    axis_idx = []
    axis_valid = []
    for length, k, s, d, c in zip(spatial, kernel_size, stride, dilation, is_causal):
        idx_t, val_t = _precompute_axis_gather(length, k, s, d, c, device=device)
        axis_idx.append(idx_t)
        axis_valid.append(val_t)

    # Flatten spatial tokens: [B, S, H, D]
    S = 1
    for length in spatial:
        S *= length
    K_tot = 1
    for k in kernel_size:
        K_tot *= k

    # Compute flattened neighbor indices [S, K_tot] and mask [S, K_tot]
    if na_dim == 1:
        flat_idx = axis_idx[0]
        flat_valid = axis_valid[0]
    elif na_dim == 2:
        L0, L1 = spatial
        K0, K1 = kernel_size
        i0 = axis_idx[0][:, None, :, None]  # [L0, 1, K0, 1]
        i1 = axis_idx[1][None, :, None, :]  # [1, L1, 1, K1]
        flat_idx = (i0 * L1 + i1).reshape(S, K_tot)
        v0 = axis_valid[0][:, None, :, None]
        v1 = axis_valid[1][None, :, None, :]
        flat_valid = (v0 & v1).reshape(S, K_tot)
    else:
        L0, L1, L2 = spatial
        i0 = axis_idx[0][:, None, None, :, None, None]
        i1 = axis_idx[1][None, :, None, None, :, None]
        i2 = axis_idx[2][None, None, :, None, None, :]
        flat_idx = ((i0 * L1 + i1) * L2 + i2).reshape(S, K_tot)
        v0 = axis_valid[0][:, None, None, :, None, None]
        v1 = axis_valid[1][None, :, None, None, :, None]
        v2 = axis_valid[2][None, None, :, None, None, :]
        flat_valid = (v0 & v1 & v2).reshape(S, K_tot)

    q_f = query.reshape(B, S, H, Dq).float()
    k_f = key.reshape(B, S, H, Dq).float()
    v_f = value.reshape(B, S, H, Dv).float()

    # Gather neighbor keys and values: [B, S, K_tot, H, D]
    flat_idx_1d = flat_idx.reshape(-1)
    k_nb = k_f[:, flat_idx_1d].reshape(B, S, K_tot, H, Dq)
    v_nb = v_f[:, flat_idx_1d].reshape(B, S, K_tot, H, Dv)

    # Attention scores: [B, S, H, K_tot]
    scores = (q_f.unsqueeze(2) * k_nb).sum(dim=-1).permute(0, 1, 3, 2) * scale
    if not bool(flat_valid.all().item()):
        neg_inf = torch.tensor(-1e30, dtype=scores.dtype, device=device)
        scores = torch.where(flat_valid[None, :, None, :], scores, neg_inf)

    if additional_keys is not None and additional_values is not None:
        ak = additional_keys.float()  # [B, Sadd, H, Dq]
        av = additional_values.float()  # [B, Sadd, H, Dv]
        # [B, H, S, Dq] @ [B, H, Dq, Sadd] -> [B, H, S, Sadd] -> [B, S, H, Sadd]
        add_scores = torch.matmul(
            q_f.permute(0, 2, 1, 3), ak.permute(0, 2, 3, 1)
        ).permute(0, 2, 1, 3) * scale
        all_scores = torch.cat([scores, add_scores], dim=-1)
        lse = torch.logsumexp(all_scores, dim=-1)
        attn = torch.softmax(all_scores, dim=-1)
        attn_nb = attn[..., :K_tot]
        attn_add = attn[..., K_tot:]
        out_nb = (attn_nb.permute(0, 1, 3, 2).unsqueeze(-1) * v_nb).sum(dim=2)
        out_add = torch.matmul(
            attn_add.permute(0, 2, 1, 3), av.permute(0, 2, 1, 3)
        ).permute(0, 2, 1, 3)
        out = (out_nb + out_add).reshape(B, *spatial, H, Dv).to(orig_dtype)
    else:
        lse = torch.logsumexp(scores, dim=-1)
        attn = torch.softmax(scores, dim=-1)
        out = (attn.permute(0, 1, 3, 2).unsqueeze(-1) * v_nb).sum(dim=2)
        out = out.reshape(B, *spatial, H, Dv).to(orig_dtype)

    if return_lse:
        return out, lse.reshape(B, *spatial, H)
    return out


_CUDA_DTYPE_HEADER = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>

__device__ __forceinline__ float _na_to_f32(float x) { return x; }
__device__ __forceinline__ float _na_to_f32(double x) { return (float)x; }
__device__ __forceinline__ float _na_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float _na_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T _na_from_f32(float x);
template <>
__device__ __forceinline__ float _na_from_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ double _na_from_f32<double>(float x) { return (double)x; }
template <>
__device__ __forceinline__ __half _na_from_f32<__half>(float x) { return __float2half(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 _na_from_f32<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ void _na_win_1d(
    int index, int length, int k, int s, int d, int causal,
    int &r, int &w_start, int &w_end
) {
    r = index % d;
    int q = index / d;
    int sub_len = (length - 1 - r) / d + 1;
    if (causal) {
        int leader = (q / s) * s + s - 1;
        if (leader > sub_len - 1) leader = sub_len - 1;
        w_start = leader - k + 1;
        if (w_start < 0) w_start = 0;
        w_end = q + 1;
        if (w_end > sub_len) w_end = sub_len;
    } else {
        int r_left = k / 2;
        int r_right = (k / 2) + (k % 2) - 1;
        int leader = (q / s) * s + (s / 2);
        if (leader > sub_len - 1) leader = sub_len - 1;
        w_start = leader - r_left;
        if (w_start < 0) w_start = 0;
        if (leader + r_right >= sub_len) {
            w_start += sub_len - r_right - leader - 1;
        }
        w_end = w_start + k;
    }
}

template <typename T>
__global__ static void _natten_na2d_fused_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ OUT,
    float* __restrict__ LSE,
    int B, int H, int W, int NH, int Dq, int Dv,
    int kh, int kw, int sh, int sw, int dh, int dw, int ch, int cw, float scale
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long total = (long long)B * H * W * NH;
    if ((long long)warp_id >= total) return;

    int tmp = warp_id;
    const int head = tmp % NH; tmp /= NH;
    const int ow = tmp % W; tmp /= W;
    const int oh = tmp % H; tmp /= H;
    const int b = tmp;

    int rh, h_start, h_end;
    int rw, w_start, w_end;
    _na_win_1d(oh, H, kh, sh, dh, ch, rh, h_start, h_end);
    _na_win_1d(ow, W, kw, sw, dw, cw, rw, w_start, w_end);

    const long long q_base = ((((long long)b * H + oh) * W + ow) * NH + head) * Dq;
    const long long out_base = ((((long long)b * H + oh) * W + ow) * NH + head) * Dv;

    float q_reg[8];
    const bool cache_q = (Dq <= 256);
    if (cache_q) {
        for (int t = 0; t < 8; ++t) {
            int d = lane + (t << 5);
            q_reg[t] = (d < Dq) ? _na_to_f32(Q[q_base + d]) : 0.0f;
        }
    }

    float final_lse = -1e30f;
    for (int dv_tile = 0; dv_tile < Dv; dv_tile += 256) {
        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        float m_val = -1e30f;
        float l_val = 0.0f;

        for (int th = h_start; th < h_end; ++th) {
            const int ih = rh + th * dh;
            const long long row_k = ((long long)b * H + ih) * W;
            for (int tw = w_start; tw < w_end; ++tw) {
                const int iw = rw + tw * dw;
                const long long kv_idx = (row_k + iw) * NH + head;
                const long long k_base = kv_idx * Dq;

                float dot = 0.0f;
                if (cache_q) {
                    for (int t = 0; t < 8; ++t) {
                        int d = lane + (t << 5);
                        if (d < Dq) dot += q_reg[t] * _na_to_f32(K[k_base + d]);
                    }
                } else {
                    for (int d = lane; d < Dq; d += 32) {
                        dot += _na_to_f32(Q[q_base + d]) * _na_to_f32(K[k_base + d]);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffff, dot, off);
                }
                float score = __shfl_sync(0xffffffff, dot, 0) * scale;

                float m_new = fmaxf(m_val, score);
                float alpha = expf(m_val - m_new);
                float w = expf(score - m_new);
                l_val = l_val * alpha + w;
                m_val = m_new;

                const long long v_base = kv_idx * Dv + dv_tile;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int d = lane + (t << 5);
                    if (dv_tile + d < Dv) {
                        acc[t] = acc[t] * alpha + w * _na_to_f32(V[v_base + d]);
                    }
                }
            }
        }

        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int d = lane + (t << 5);
            if (dv_tile + d < Dv) {
                OUT[out_base + dv_tile + d] = _na_from_f32<T>(acc[t] * inv_l);
            }
        }
        if (dv_tile == 0) {
            final_lse = m_val + logf(fmaxf(l_val, 1e-38f));
        }
    }
    if (lane == 0) {
        LSE[warp_id] = final_lse;
    }
}

template <typename T>
__global__ static void _natten_na3d_fused_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ OUT,
    float* __restrict__ LSE,
    int B, int D, int H, int W, int NH, int Dq, int Dv,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int dd, int dh, int dw, int cd, int ch, int cw, float scale
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long total = (long long)B * D * H * W * NH;
    if ((long long)warp_id >= total) return;

    int tmp = warp_id;
    const int head = tmp % NH; tmp /= NH;
    const int ow = tmp % W; tmp /= W;
    const int oh = tmp % H; tmp /= H;
    const int od = tmp % D; tmp /= D;
    const int b = tmp;

    int rd, d_start, d_end;
    int rh, h_start, h_end;
    int rw, w_start, w_end;
    _na_win_1d(od, D, kd, sd, dd, cd, rd, d_start, d_end);
    _na_win_1d(oh, H, kh, sh, dh, ch, rh, h_start, h_end);
    _na_win_1d(ow, W, kw, sw, dw, cw, rw, w_start, w_end);

    const long long q_base = (((((long long)b * D + od) * H + oh) * W + ow) * NH + head) * Dq;
    const long long out_base = (((((long long)b * D + od) * H + oh) * W + ow) * NH + head) * Dv;

    float q_reg[8];
    const bool cache_q = (Dq <= 256);
    if (cache_q) {
        for (int t = 0; t < 8; ++t) {
            int d = lane + (t << 5);
            q_reg[t] = (d < Dq) ? _na_to_f32(Q[q_base + d]) : 0.0f;
        }
    }

    float final_lse = -1e30f;
    for (int dv_tile = 0; dv_tile < Dv; dv_tile += 256) {
        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        float m_val = -1e30f;
        float l_val = 0.0f;

        for (int td = d_start; td < d_end; ++td) {
            const int id = rd + td * dd;
            for (int th = h_start; th < h_end; ++th) {
                const int ih = rh + th * dh;
                const long long row_k = (((long long)b * D + id) * H + ih) * W;
                for (int tw = w_start; tw < w_end; ++tw) {
                    const int iw = rw + tw * dw;
                    const long long kv_idx = (row_k + iw) * NH + head;
                    const long long k_base = kv_idx * Dq;

                    float dot = 0.0f;
                    if (cache_q) {
                        for (int t = 0; t < 8; ++t) {
                            int d = lane + (t << 5);
                            if (d < Dq) dot += q_reg[t] * _na_to_f32(K[k_base + d]);
                        }
                    } else {
                        for (int d = lane; d < Dq; d += 32) {
                            dot += _na_to_f32(Q[q_base + d]) * _na_to_f32(K[k_base + d]);
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_down_sync(0xffffffff, dot, off);
                    }
                    float score = __shfl_sync(0xffffffff, dot, 0) * scale;

                    float m_new = fmaxf(m_val, score);
                    float alpha = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * alpha + w;
                    m_val = m_new;

                    const long long v_base = kv_idx * Dv + dv_tile;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        int d = lane + (t << 5);
                        if (dv_tile + d < Dv) {
                            acc[t] = acc[t] * alpha + w * _na_to_f32(V[v_base + d]);
                        }
                    }
                }
            }
        }

        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int d = lane + (t << 5);
            if (dv_tile + d < Dv) {
                OUT[out_base + dv_tile + d] = _na_from_f32<T>(acc[t] * inv_l);
            }
        }
        if (dv_tile == 0) {
            final_lse = m_val + logf(fmaxf(l_val, 1e-38f));
        }
    }
    if (lane == 0) {
        LSE[warp_id] = final_lse;
    }
}
"""


_NA2D_CUDA_SRC = r"""
const int B = in0_shape0, H = in0_shape1, W = in0_shape2, NH = in0_shape3, Dq = in0_shape4;
const int Dv = in2_shape4;
const long long total_warps = (long long)B * H * W * NH;
const int threads = 128;
const int warps_per_block = threads >> 5;
const int blocks = (int)((total_warps + warps_per_block - 1) / warps_per_block);
if (blocks > 0) {
    _natten_na2d_fused_kernel<in0_type><<<blocks, threads>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p,
        B, H, W, NH, Dq, Dv,
        (int)data["kh"], (int)data["kw"],
        (int)data["sh"], (int)data["sw"],
        (int)data["dh"], (int)data["dw"],
        (int)data["ch"], (int)data["cw"],
        (float)data["scale"]
    );
}
"""


_NA3D_CUDA_SRC = r"""
const int B = in0_shape0, D = in0_shape1, H = in0_shape2, W = in0_shape3, NH = in0_shape4, Dq = in0_shape5;
const int Dv = in2_shape5;
const long long total_warps = (long long)B * D * H * W * NH;
const int threads = 128;
const int warps_per_block = threads >> 5;
const int blocks = (int)((total_warps + warps_per_block - 1) / warps_per_block);
if (blocks > 0) {
    _natten_na3d_fused_kernel<in0_type><<<blocks, threads>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p,
        B, D, H, W, NH, Dq, Dv,
        (int)data["kd"], (int)data["kh"], (int)data["kw"],
        (int)data["sd"], (int)data["sh"], (int)data["sw"],
        (int)data["dd"], (int)data["dh"], (int)data["dw"],
        (int)data["cd"], (int)data["ch"], (int)data["cw"],
        (float)data["scale"]
    );
}
"""


def _na2d_cuda_fused(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
    dilation: Tuple[int, int],
    is_causal: Tuple[bool, bool],
    scale: float,
    return_lse: bool = False,
):
    """Fused warp-per-query online-softmax CUDA kernel for 2D Neighborhood Attention."""
    from jittor._core.dtypes import dtype_name as _jt_dtype_name
    from jittor.compat.torch.frontend import tensor_frontend

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    B, H_sp, W_sp, num_heads, _Dq = [int(s) for s in q.shape]
    Dv = int(v.shape[-1])
    kh, kw = kernel_size
    sh, sw = stride
    dh, dw = dilation
    ch, cw = int(is_causal[0]), int(is_causal[1])

    q_jt = q._jittor_var if hasattr(q, "_jittor_var") else q
    k_jt = k._jittor_var if hasattr(k, "_jittor_var") else k
    v_jt = v._jittor_var if hasattr(v, "_jittor_var") else v
    out_dtype = _jt_dtype_name(q_jt.dtype)

    with tensor_frontend(torch.Tensor, like=query, default_placement=False):
        out_jt, lse_jt = jt.code(
            [(B, H_sp, W_sp, num_heads, Dv), (B, H_sp, W_sp, num_heads)],
            [out_dtype, "float32"],
            [q_jt, k_jt, v_jt],
            data={
                "kh": kh, "kw": kw, "sh": sh, "sw": sw,
                "dh": dh, "dw": dw, "ch": ch, "cw": cw, "scale": float(scale),
            },
            cuda_header=_CUDA_DTYPE_HEADER,
            cuda_src=_NA2D_CUDA_SRC,
        )
    if return_lse:
        return out_jt, lse_jt
    return out_jt


def _na1d_cuda_fused(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Tuple[int],
    stride: Tuple[int],
    dilation: Tuple[int],
    is_causal: Tuple[bool],
    scale: float,
    return_lse: bool = False,
):
    """Fused 1D Neighborhood Attention implemented via na2d with W=1."""
    res = _na2d_cuda_fused(
        query.unsqueeze(2),
        key.unsqueeze(2),
        value.unsqueeze(2),
        kernel_size=(kernel_size[0], 1),
        stride=(stride[0], 1),
        dilation=(dilation[0], 1),
        is_causal=(is_causal[0], False),
        scale=scale,
        return_lse=return_lse,
    )
    if return_lse:
        return res[0].squeeze(2), res[1].squeeze(2)
    return res.squeeze(2)


def _na3d_cuda_fused(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    dilation: Tuple[int, int, int],
    is_causal: Tuple[bool, bool, bool],
    scale: float,
    return_lse: bool = False,
):
    """Fused warp-per-query online-softmax CUDA kernel for 3D Neighborhood Attention."""
    from jittor._core.dtypes import dtype_name as _jt_dtype_name
    from jittor.compat.torch.frontend import tensor_frontend

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    B, D_sp, H_sp, W_sp, num_heads, _Dq = [int(s) for s in q.shape]
    Dv = int(v.shape[-1])
    kd, kh, kw = kernel_size
    sd, sh, sw = stride
    dd, dh, dw = dilation
    cd, ch, cw = int(is_causal[0]), int(is_causal[1]), int(is_causal[2])

    q_jt = q._jittor_var if hasattr(q, "_jittor_var") else q
    k_jt = k._jittor_var if hasattr(k, "_jittor_var") else k
    v_jt = v._jittor_var if hasattr(v, "_jittor_var") else v
    out_dtype = _jt_dtype_name(q_jt.dtype)

    with tensor_frontend(torch.Tensor, like=query, default_placement=False):
        out_jt, lse_jt = jt.code(
            [(B, D_sp, H_sp, W_sp, num_heads, Dv), (B, D_sp, H_sp, W_sp, num_heads)],
            [out_dtype, "float32"],
            [q_jt, k_jt, v_jt],
            data={
                "kd": kd, "kh": kh, "kw": kw, "sd": sd, "sh": sh, "sw": sw,
                "dd": dd, "dh": dh, "dw": dw, "cd": cd, "ch": ch, "cw": cw,
                "scale": float(scale),
            },
            cuda_header=_CUDA_DTYPE_HEADER,
            cuda_src=_NA3D_CUDA_SRC,
        )
    if return_lse:
        return out_jt, lse_jt
    return out_jt


def _neighborhood_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    na_dim: int,
    kernel_size,
    stride=1,
    dilation=1,
    is_causal=False,
    scale: Optional[float] = None,
    additional_keys: Optional[torch.Tensor] = None,
    additional_values: Optional[torch.Tensor] = None,
    return_lse: bool = False,
):
    expected_ndim = na_dim + 3
    if query.ndim != expected_ndim or key.ndim != expected_ndim or value.ndim != expected_ndim:
        raise ValueError(
            f"na{na_dim}d expects {expected_ndim}D tensors [B, *spatial, H, D], "
            f"got q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}"
        )
    if query.shape != key.shape or value.shape[:-1] != query.shape[:-1]:
        raise ValueError(
            f"Shape mismatch: q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}"
        )

    ks = _normalize_tuple(kernel_size, na_dim, "kernel_size", int)
    st = _normalize_tuple(stride, na_dim, "stride", int)
    dl = _normalize_tuple(dilation, na_dim, "dilation", int)
    cs = _normalize_tuple(is_causal if is_causal is not None else False, na_dim, "is_causal", bool)
    spatial = tuple(int(s) for s in query.shape[1 : 1 + na_dim])
    _check_na_args(spatial, ks, st, dl, cs)

    if scale is None:
        scale = float(query.shape[-1]) ** -0.5
    else:
        scale = float(scale)

    needs_grad = bool(
        torch.is_grad_enabled()
        and (
            getattr(query, "requires_grad", False)
            or getattr(key, "requires_grad", False)
            or getattr(value, "requires_grad", False)
        )
    )
    use_cuda = (
        bool(getattr(jt.flags, "use_cuda", 0))
        and not query.is_cpu
        and not key.is_cpu
        and not value.is_cpu
        and not needs_grad
        and additional_keys is None
        and additional_values is None
    )

    if use_cuda:
        if na_dim == 1:
            return _na1d_cuda_fused(query, key, value, ks, st, dl, cs, scale, return_lse=return_lse)
        if na_dim == 2:
            return _na2d_cuda_fused(query, key, value, ks, st, dl, cs, scale, return_lse=return_lse)
        if na_dim == 3:
            return _na3d_cuda_fused(query, key, value, ks, st, dl, cs, scale, return_lse=return_lse)

    return _na_reference(
        query, key, value, na_dim, ks, st, dl, cs, scale,
        additional_keys=additional_keys,
        additional_values=additional_values,
        return_lse=return_lse,
    )


def na1d(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Union[int, Sequence[int]],
    stride: Union[int, Sequence[int]] = 1,
    dilation: Union[int, Sequence[int]] = 1,
    is_causal: Union[bool, Sequence[bool], None] = False,
    scale: Optional[float] = None,
    additional_keys: Optional[torch.Tensor] = None,
    additional_values: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    **kwargs,
):
    return _neighborhood_attention(
        query, key, value, 1, kernel_size, stride=stride, dilation=dilation,
        is_causal=is_causal, scale=scale,
        additional_keys=additional_keys, additional_values=additional_values,
        return_lse=return_lse,
    )


def na2d(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Union[int, Sequence[int]],
    stride: Union[int, Sequence[int]] = 1,
    dilation: Union[int, Sequence[int]] = 1,
    is_causal: Union[bool, Sequence[bool], None] = False,
    scale: Optional[float] = None,
    additional_keys: Optional[torch.Tensor] = None,
    additional_values: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    **kwargs,
):
    return _neighborhood_attention(
        query, key, value, 2, kernel_size, stride=stride, dilation=dilation,
        is_causal=is_causal, scale=scale,
        additional_keys=additional_keys, additional_values=additional_values,
        return_lse=return_lse,
    )


def na3d(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Union[int, Sequence[int]],
    stride: Union[int, Sequence[int]] = 1,
    dilation: Union[int, Sequence[int]] = 1,
    is_causal: Union[bool, Sequence[bool], None] = False,
    scale: Optional[float] = None,
    additional_keys: Optional[torch.Tensor] = None,
    additional_values: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    **kwargs,
):
    return _neighborhood_attention(
        query, key, value, 3, kernel_size, stride=stride, dilation=dilation,
        is_causal=is_causal, scale=scale,
        additional_keys=additional_keys, additional_values=additional_values,
        return_lse=return_lse,
    )


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool = False,
    scale: Optional[float] = None,
    return_lse: bool = False,
    **kwargs,
):
    """Standard multi-head attention with NATTEN heads-last [B, L, H, D] layout."""
    qh = query.permute(0, 2, 1, 3)
    kh = key.permute(0, 2, 1, 3)
    vh = value.permute(0, 2, 1, 3)
    if return_lse:
        s = float(query.shape[-1]) ** -0.5 if scale is None else float(scale)
        logits = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) * s
        if is_causal:
            L = logits.shape[-1]
            mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=query.device), diagonal=1)
            logits = logits.masked_fill(mask, float("-inf"))
        lse = torch.logsumexp(logits, dim=-1).permute(0, 2, 1)
        out = torch.matmul(torch.softmax(logits, dim=-1), vh.float()).to(query.dtype).permute(0, 2, 1, 3)
        return out, lse
    out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=bool(is_causal), scale=scale)
    return out.permute(0, 2, 1, 3)
