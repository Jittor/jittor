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

from typing import Optional, Tuple

import jittor as jt
import torch

__all__ = ["na1d", "na2d", "na3d", "attention"]


def _normalize_tuple(val, ndim: int, name: str, elem_type=int) -> Tuple:
    if val is None and name in ("stride", "dilation", "is_causal"):
        val = False if name == "is_causal" else 1
    if isinstance(val, (tuple, list)):
        if len(val) != ndim:
            raise ValueError(f"{name} must have length {ndim}, got {val!r}")
    else:
        val = (val,) * ndim
    if any(type(v) is not elem_type for v in val):
        raise ValueError(f"{name} must contain {elem_type.__name__} values")
    return tuple(val)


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

    dtype = _acc_dtype(query)
    q = query.reshape(B, S, H, Dq).to(dtype)
    k = key.reshape(B, S, H, Dq).to(dtype)
    v = value.reshape(B, S, H, Dv).to(dtype)
    ak = additional_keys.to(dtype) if additional_keys is not None else None
    av = additional_values.to(dtype) if additional_values is not None else None
    # Bound both gathers together. Recompute them during backward instead of
    # retaining every chunk's expanded keys and values on the autograd tape.
    width = K_tot * (Dq + Dv) + (ak.shape[1] if ak is not None else 0)
    chunk = max(1, _GATHER_BYTES // (max(B, 1) * H * width * (8 if dtype == torch.float64 else 4)))
    parts = []
    for start in range(0, S, chunk):
        rows = slice(start, start + chunk)
        args = (q[:, rows], k, v, flat_idx[rows], flat_valid[rows], ak, av, scale)
        if chunk < S and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            part = checkpoint(_na_chunk, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            part = _na_chunk(*args)
        parts.append(part)
    out, lse = (torch.cat(values, dim=1) for values in zip(*parts))
    out = out.reshape(B, *spatial, H, Dv).to(orig_dtype)
    return (out, lse.reshape(B, *spatial, H)) if return_lse else out


_GATHER_BYTES = 64 << 20


def _acc_dtype(query):
    return torch.float64 if query.dtype == torch.float64 else torch.float32


def _normalize_scores(scores):
    # Avoid -inf - -inf. A NaN score still participates in the sum and LSE.
    empty = (scores == -float("inf")).all(dim=-1, keepdim=True)
    safe = torch.where(empty, torch.zeros_like(scores), scores)
    probs = torch.softmax(safe, dim=-1)
    lse = torch.logsumexp(safe, dim=-1)
    return (torch.where(empty, torch.zeros_like(probs), probs),
            torch.where(empty.squeeze(-1), torch.full_like(lse, -float("inf")), lse))


def _na_chunk(q, k, v, idx, valid, ak, av, scale):
    B, rows, H, Dq = q.shape
    window = idx.shape[-1]
    flat = idx.reshape(-1)
    kn = k[:, flat].reshape(B, rows, window, H, Dq)
    vn = v[:, flat].reshape(B, rows, window, H, v.shape[-1])
    scores = (q.unsqueeze(2) * kn).sum(dim=-1).permute(0, 1, 3, 2) * scale
    scores = scores.masked_fill(~valid[None, :, None, :], -float("inf"))
    if ak is not None:
        extra = torch.matmul(q.transpose(1, 2), ak.permute(0, 2, 3, 1))
        scores = torch.cat([scores, extra.transpose(1, 2) * scale], dim=-1)
    probs, lse = _normalize_scores(scores)
    out = (probs[..., :window].transpose(2, 3).unsqueeze(-1) * vn).sum(dim=2)
    if av is not None:
        out = out + torch.matmul(probs[..., window:].transpose(1, 2), av.transpose(1, 2)).transpose(1, 2)
    return out, lse


_CUDA_DTYPE_HEADER = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>

__device__ __forceinline__ void _na_win_1d(
    long long index, long long length, long long k, long long s, long long d, long long causal,
    long long &r, long long &w_start, long long &w_end
) {
    r = index % d;
    long long q = index / d;
    long long sub_len = (length - 1 - r) / d + 1;
    if (causal) {
        long long leader = (q / s) * s + s - 1;
        if (leader > sub_len - 1) leader = sub_len - 1;
        w_start = leader - k + 1;
        if (w_start < 0) w_start = 0;
        w_end = q + 1;
        if (w_end > sub_len) w_end = sub_len;
    } else {
        long long r_left = k / 2;
        long long r_right = (k / 2) + (k % 2) - 1;
        long long leader = (q / s) * s + (s / 2);
        if (leader > sub_len - 1) leader = sub_len - 1;
        w_start = leader - r_left;
        if (w_start < 0) w_start = 0;
        if (leader + r_right >= sub_len) {
            w_start += sub_len - r_right - leader - 1;
        }
        w_end = w_start + k;
    }
}

template <typename T, typename AccT, int QDim, int VDim>
__global__ static void _natten_na3d_fused_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ OUT,
    AccT* __restrict__ LSE,
    long long B, long long D, long long H, long long W, long long NH, long long q_width, long long v_width,
    long long kd, long long kh, long long kw, long long sd, long long sh, long long sw,
    long long dd, long long dh, long long dw, long long cd, long long ch, long long cw, AccT scale
) {
    const long long Dq = QDim ? QDim : q_width;
    const long long Dv = VDim ? VDim : v_width;
    const long long warp_id = ((long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long total = (long long)B * D * H * W * NH;
    const long long step = (long long)gridDim.x * blockDim.x / 32;
    // Neighboring queries on one dilation lattice reuse almost the entire
    // K/V window. Group their warps by head and residue for wide values.
    // Unequal lattice sizes keep the ordinary flattened traversal.
    const bool grouped = Dv >= 64 && dh > 1 && dw > 1 && kh > 1 && kw > 1
        && H % dh == 0 && W % dw == 0;
    for (long long work = warp_id; work < total; work += step) {
        long long tmp = work;
        long long head, ow, oh, row;
        if (grouped) {
            const long long w = tmp % (W / dw); tmp /= W / dw;
            const long long h = tmp % (H / dh); tmp /= H / dh;
            ow = w * dw + tmp % dw; tmp /= dw;
            oh = h * dh + tmp % dh; tmp /= dh;
            head = tmp % NH; tmp /= NH;
            row = ((tmp * H + oh) * W + ow) * NH + head;
        } else {
            row = work;
            head = tmp % NH; tmp /= NH;
            ow = tmp % W; tmp /= W;
            oh = tmp % H; tmp /= H;
        }
        const long long od = tmp % D; tmp /= D;
        const long long b = tmp;

        long long rd, d_start, d_end;
        long long rh, h_start, h_end;
        long long rw, w_start, w_end;
        _na_win_1d(od, D, kd, sd, dd, cd, rd, d_start, d_end);
        _na_win_1d(oh, H, kh, sh, dh, ch, rh, h_start, h_end);
        _na_win_1d(ow, W, kw, sw, dw, cw, rw, w_start, w_end);

        const long long q_base = row * Dq;
        const long long out_base = row * Dv;

        AccT q_reg[8];
        const bool cache_q = (Dq <= 256);
        if (cache_q) {
            for (int t = 0; t < 8; ++t) {
                int d = lane + (t << 5);
                q_reg[t] = (d < Dq) ? AccT(Q[q_base + d]) : 0.0f;
            }
        }

        AccT final_lse = -INFINITY;
        for (long long dv_tile = 0; dv_tile < Dv; dv_tile += 256) {
            AccT acc[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
            AccT m_val = -INFINITY;
            AccT l_val = 0.0f;

            for (long long td = d_start; td < d_end; ++td) {
                const long long id = rd + td * dd;
                for (long long th = h_start; th < h_end; ++th) {
                    const long long ih = rh + th * dh;
                    const long long row_k = (((long long)b * D + id) * H + ih) * W;
                    for (long long tw = w_start; tw < w_end; ++tw) {
                        const long long iw = rw + tw * dw;
                        const long long kv_idx = (row_k + iw) * NH + head;
                        const long long k_base = kv_idx * Dq;

                        AccT dot = 0.0f;
                        if (cache_q) {
                            for (int t = 0; t < 8; ++t) {
                                int d = lane + (t << 5);
                                if (d < Dq) dot += q_reg[t] * AccT(K[k_base + d]);
                            }
                        } else {
                            for (long long d = lane; d < Dq; d += 32) {
                                dot += AccT(Q[q_base + d]) * AccT(K[k_base + d]);
                            }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            dot += __shfl_down_sync(0xffffffff, dot, off);
                        }
                        AccT score = __shfl_sync(0xffffffff, dot, 0) * scale;

                        if (score == -INFINITY) continue;
                        AccT m_new = score > m_val ? score : m_val;
                        AccT alpha = exp(m_val - m_new);
                        AccT w = exp(score - m_new);
                        l_val = l_val * alpha + w;
                        m_val = m_new;

                        const long long v_base = kv_idx * Dv + dv_tile;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            int d = lane + (t << 5);
                            if (dv_tile + d < Dv) {
                                acc[t] = acc[t] * alpha + w * AccT(V[v_base + d]);
                            }
                        }
                    }
                }
            }

            AccT inv_l = l_val == 0 ? 0 : AccT(1) / l_val;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int d = lane + (t << 5);
                if (dv_tile + d < Dv) {
                    OUT[out_base + dv_tile + d] = T(acc[t] * inv_l);
                }
            }
            if (dv_tile == 0) {
                final_lse = l_val == 0 ? -INFINITY : m_val + log(l_val);
            }
        }
        if (lane == 0) {
            LSE[row] = final_lse;
        }
    }
}
"""


_NA3D_CUDA_SRC = r"""
const long long B = in0_shape0, D = in0_shape1, H = in0_shape2, W = in0_shape3, NH = in0_shape4, Dq = in0_shape5;
const long long Dv = in2_shape5;
const long long total_warps = (long long)B * D * H * W * NH;
const long long threads = 128;
const long long warps_per_block = threads >> 5;
const long long needed = total_warps / warps_per_block + (total_warps % warps_per_block != 0);
const long long blocks = needed < 65535 ? needed : 65535;
if (blocks > 0) {
    // Compile the common warp-aligned heads together so changing widths
    // doesn't trigger another JIT. Other widths use the dynamic kernel.
    auto kernel = _natten_na3d_fused_kernel<in0_type, out1_type, 0, 0>;
    if (Dq == 64 && Dv == 64)
        kernel = _natten_na3d_fused_kernel<in0_type, out1_type, 64, 64>;
    else if (Dq == 64 && Dv == 256)
        kernel = _natten_na3d_fused_kernel<in0_type, out1_type, 64, 256>;
    else if (Dq == 256 && Dv == 256)
        kernel = _natten_na3d_fused_kernel<in0_type, out1_type, 256, 256>;
    kernel<<<blocks, threads>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p,
        B, D, H, W, NH, Dq, Dv,
        (long long)data["kd"], (long long)data["kh"], (long long)data["kw"],
        (long long)data["sd"], (long long)data["sh"], (long long)data["sw"],
        (long long)data["dd"], (long long)data["dh"], (long long)data["dw"],
        (long long)data["cd"], (long long)data["ch"], (long long)data["cw"],
        (out1_type)data["scale"]
    );
}
"""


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
            [out_dtype, "float64" if out_dtype == "float64" else "float32"],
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


def _validate_tensors(q, k, v, ak=None, av=None):
    if (ak is None) != (av is None):
        raise ValueError("additional_keys and additional_values must be supplied together")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("Unsupported attention dtype")
    if min(q.shape[-2], q.shape[-1], v.shape[-1]) < 1:
        raise ValueError("Heads and head dimensions must be positive")
    for tensor in (k, v, ak, av):
        if tensor is None:
            continue
        if tensor.dtype != q.dtype:
            raise ValueError("Attention tensors must have the same dtype")
        if (tensor.device.type, tensor.device.index) != (q.device.type, q.device.index):
            raise ValueError("Attention tensors must be on the same device and index")
    if ak is not None:
        if (ak.ndim != 4 or av.ndim != 4 or ak.shape[:3] != av.shape[:3]
                or ak.shape[0] != q.shape[0] or ak.shape[2:] != q.shape[-2:]
                or av.shape[-1] != v.shape[-1]):
            raise ValueError("Expected paired additional KV of shape [batch, length, heads, head_dim]")


def _check_config(backend, attention_kwargs, *options, neighborhood=True):
    # NAF explicitly requests CUTLASS FNA. Map this dispatch hint to the
    # equivalent Jittor neighborhood kernel without requiring libnatten.
    if backend is not None and not (neighborhood and backend == "cutlass-fna"):
        raise NotImplementedError(f"Unsupported NATTEN backend {backend!r}")
    if attention_kwargs is not None and attention_kwargs != {}:
        raise NotImplementedError("Unsupported NATTEN attention_kwargs")
    if any(option is not None for option in options):
        raise NotImplementedError("Custom NATTEN kernel configuration is unsupported")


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

    _validate_tensors(query, key, value, additional_keys, additional_values)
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
    from jittor._runtime.dispatch import dispatch_context

    if (not needs_grad and additional_keys is None and query.device.type == "cuda"
            and jt.flags.use_cuda and jt.introspection.capabilities.backend("cuda").enabled
            and dispatch_context(query, key, value).backend == "cuda"):
        # Unit leading axes let all ranks share one kernel and launch policy.
        pad = (1,) * (3 - na_dim)
        def expand(x):
            return x.reshape(x.shape[0], *pad, *x.shape[1:])
        result = _na3d_cuda_fused(
            expand(query), expand(key), expand(value), pad + ks, pad + st, pad + dl,
            (False,) * len(pad) + cs, scale, return_lse)
        shape = (*query.shape[:-1], value.shape[-1])
        if return_lse:
            return result[0].reshape(shape), result[1].reshape(shape[:-1])
        return result.reshape(shape)

    return _na_reference(
        query, key, value, na_dim, ks, st, dl, cs, scale,
        additional_keys=additional_keys,
        additional_values=additional_values,
        return_lse=return_lse,
    )


def na1d(
    query, key, value, kernel_size, stride=1, dilation=1, is_causal=False,
    scale=None, additional_keys=None, additional_values=None, attention_kwargs=None,
    backend=None, q_tile_shape=None, kv_tile_shape=None, backward_q_tile_shape=None,
    backward_kv_tile_shape=None, backward_kv_splits=None, backward_use_pt_reduction=False,
    run_persistent_kernel=True, kernel_schedule=None, torch_compile=False, *, return_lse=False,
):
    _check_config(backend, attention_kwargs, q_tile_shape, kv_tile_shape, backward_q_tile_shape,
                  backward_kv_tile_shape, backward_kv_splits, kernel_schedule,
                  True if backward_use_pt_reduction or not run_persistent_kernel or torch_compile else None)
    return _neighborhood_attention(
        query, key, value, 1, kernel_size, stride, dilation, is_causal, scale,
        additional_keys, additional_values, return_lse,
    )


def na2d(
    query, key, value, kernel_size, stride=1, dilation=1, is_causal=False,
    scale=None, additional_keys=None, additional_values=None, attention_kwargs=None,
    backend=None, q_tile_shape=None, kv_tile_shape=None, backward_q_tile_shape=None,
    backward_kv_tile_shape=None, backward_kv_splits=None, backward_use_pt_reduction=False,
    run_persistent_kernel=True, kernel_schedule=None, torch_compile=False, *, return_lse=False,
):
    _check_config(backend, attention_kwargs, q_tile_shape, kv_tile_shape, backward_q_tile_shape,
                  backward_kv_tile_shape, backward_kv_splits, kernel_schedule,
                  True if backward_use_pt_reduction or not run_persistent_kernel or torch_compile else None)
    return _neighborhood_attention(
        query, key, value, 2, kernel_size, stride, dilation, is_causal, scale,
        additional_keys, additional_values, return_lse,
    )


def na3d(
    query, key, value, kernel_size, stride=1, dilation=1, is_causal=False,
    scale=None, additional_keys=None, additional_values=None, attention_kwargs=None,
    backend=None, q_tile_shape=None, kv_tile_shape=None, backward_q_tile_shape=None,
    backward_kv_tile_shape=None, backward_kv_splits=None, backward_use_pt_reduction=False,
    run_persistent_kernel=True, kernel_schedule=None, torch_compile=False, *, return_lse=False,
):
    _check_config(backend, attention_kwargs, q_tile_shape, kv_tile_shape, backward_q_tile_shape,
                  backward_kv_tile_shape, backward_kv_splits, kernel_schedule,
                  True if backward_use_pt_reduction or not run_persistent_kernel or torch_compile else None)
    return _neighborhood_attention(
        query, key, value, 3, kernel_size, stride, dilation, is_causal, scale,
        additional_keys, additional_values, return_lse,
    )


def attention(
    query, key, value, scale=None, backend=None, q_tile_size=None, kv_tile_size=None,
    backward_q_tile_size=None, backward_kv_tile_size=None, backward_kv_splits=None,
    backward_use_pt_reduction=False, run_persistent_kernel=True, kernel_schedule=None,
    torch_compile=False, *, is_causal=False, return_lse=False,
):
    """Standard attention in heads-last [B, L, H, D] layout."""
    _check_config(backend, None, q_tile_size, kv_tile_size, backward_q_tile_size,
                  backward_kv_tile_size, backward_kv_splits, kernel_schedule,
                  True if backward_use_pt_reduction or not run_persistent_kernel or torch_compile else None,
                  neighborhood=False)
    if (query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or key.shape[:3] != value.shape[:3]
            or query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]):
        raise ValueError("Expected compatible attention tensors [batch, length, heads, head_dim]")
    _validate_tensors(query, key, value)
    dtype = _acc_dtype(query)
    q, k, v = (x.transpose(1, 2).to(dtype) for x in (query, key, value))
    scale = query.shape[-1] ** -0.5 if scale is None else float(scale)
    logits = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        mask = torch.triu(torch.ones(logits.shape[-2:], dtype=torch.bool, device=query.device), diagonal=1)
        logits = logits.masked_fill(mask, -float("inf"))
    probs, lse = _normalize_scores(logits)
    out = torch.matmul(probs, v).to(query.dtype).transpose(1, 2)
    return (out, lse.transpose(1, 2)) if return_lse else out
