"""Fused CUDA kernels for sequential linear-recurrence / selective state-space scans.

Detects lazy sequential linear-recurrence loops of the form::

    h = h0                                  # [B, D, N]
    ys = []
    for t in range(L):
        h = A[..., t, :] * h + U[..., t, :] # [B, D, N]
        y = matmul(h.to(dtype), C[:, t, :].unsqueeze(-1))[:, :, 0]
        ys.append(y)
    out = stack(ys, dim=-1)                 # [B, D, L] (or dim=1 -> [B, L, D])

and executes the entire L-step recurrence and projection in a single
register-resident CUDA kernel. When ``A`` and ``U`` are themselves unexecuted
lazy discretizations ``exp(A_param * dt)`` and ``(dt * B) * x``, the
discretization is fused inline so the 4-D ``[B, D, L, N]`` intermediates are
never materialized in global memory.
"""

from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like


_SSM_SCAN_HEADER = r"""
#include <cmath>
#include <cstdint>
#include <type/fp16_compute.h>

template <typename OutT, typename StateT, typename CT, int G, int CHUNK>
__global__ void _jt_linear_scan_4d_k(
    const StateT* __restrict__ a_p,
    const StateT* __restrict__ u_p,
    const CT* __restrict__ c_p,
    const StateT* __restrict__ h0_p,
    OutT* __restrict__ out_p,
    int64_t B, int64_t D, int64_t L, int64_t N,
    int64_t a_base, int64_t a_sb, int64_t a_sd, int64_t a_st,
    int64_t u_base, int64_t u_sb, int64_t u_sd, int64_t u_st,
    int64_t c_base, int64_t c_sb, int64_t c_st,
    int64_t h0_base, int64_t h0_sb, int64_t h0_sd,
    int out_dim_last
) {
    constexpr int CH_PER_BLK = 128 / G;
    const int tid = (int)threadIdx.x;
    const int ch_local = tid / G;
    const int lane = tid & (G - 1);
    const int64_t b = (int64_t)blockIdx.y;
    const int64_t d = (int64_t)blockIdx.x * CH_PER_BLK + ch_local;
    const bool valid_d = (d < D);
    const bool active = valid_d && (lane < N);

    __shared__ float sC[CHUNK * G];

    float h = 0.0f;
    if (active) {
        h = static_cast<float>(h0_p[h0_base + b * h0_sb + d * h0_sd + lane]);
    }

    const int64_t a_ch_off = a_base + b * a_sb + d * a_sd + lane;
    const int64_t u_ch_off = u_base + b * u_sb + d * u_sd + lane;
    const int64_t c_b_off = c_base + b * c_sb;

    for (int64_t t0 = 0; t0 < L; t0 += CHUNK) {
        const int t_len = (int)((L - t0) < CHUNK ? (L - t0) : CHUNK);
        const int total_c = t_len * G;
        for (int idx = tid; idx < total_c; idx += 128) {
            const int dt_i = idx / G;
            const int n_i = idx & (G - 1);
            sC[idx] = (n_i < N)
                ? static_cast<float>(c_p[c_b_off + (t0 + dt_i) * c_st + n_i])
                : 0.0f;
        }
        __syncthreads();

        for (int dt_i = 0; dt_i < t_len; ++dt_i) {
            const int64_t t = t0 + dt_i;
            float prod = 0.0f;
            if (active) {
                const float a_v = static_cast<float>(a_p[a_ch_off + t * a_st]);
                const float u_v = static_cast<float>(u_p[u_ch_off + t * u_st]);
                const float mul_v = static_cast<float>(static_cast<StateT>(a_v * h));
                h = static_cast<float>(static_cast<StateT>(mul_v + u_v));
                const float h_cast = static_cast<float>(static_cast<OutT>(h));
                prod = h_cast * sC[dt_i * G + lane];
            }
            #pragma unroll
            for (int off = G >> 1; off > 0; off >>= 1) {
                prod += __shfl_xor_sync(0xffffffffu, prod, off, G);
            }
            if (lane == 0 && valid_d) {
                const int64_t out_idx = out_dim_last
                    ? ((b * D + d) * L + t)
                    : ((b * L + t) * D + d);
                out_p[out_idx] = static_cast<OutT>(prod);
            }
        }
        __syncthreads();
    }
}

template <typename OutT, typename DtT, typename BT, typename XT, typename CT, typename H0T, int G, int CHUNK, int A_IS_LOG, int MUL_ORDER>
__global__ void _jt_selective_scan_fused_k(
    const float* __restrict__ a_param_p,
    const DtT* __restrict__ dt_p,
    const BT* __restrict__ b_p,
    const XT* __restrict__ x_p,
    const CT* __restrict__ c_p,
    const H0T* __restrict__ h0_p,
    OutT* __restrict__ out_p,
    int64_t B, int64_t D, int64_t L, int64_t N,
    int64_t dt_base, int64_t dt_sb, int64_t dt_sd, int64_t dt_st,
    int64_t b_base, int64_t b_sb, int64_t b_st,
    int64_t x_base, int64_t x_sb, int64_t x_sd, int64_t x_st,
    int64_t c_base, int64_t c_sb, int64_t c_st,
    int64_t h0_base, int64_t h0_sb, int64_t h0_sd,
    int out_dim_last
) {
    constexpr int CH_PER_BLK = 128 / G;
    const int tid = (int)threadIdx.x;
    const int ch_local = tid / G;
    const int lane = tid & (G - 1);
    const int64_t b = (int64_t)blockIdx.y;
    const int64_t d = (int64_t)blockIdx.x * CH_PER_BLK + ch_local;
    const bool valid_d = (d < D);
    const bool active = valid_d && (lane < N);

    __shared__ float sB[CHUNK * G];
    __shared__ float sC[CHUNK * G];

    float a_reg = 0.0f;
    float h = 0.0f;
    if (active) {
        float ap = a_param_p[d * N + lane];
        a_reg = A_IS_LOG ? -::expf(ap) : ap;
        h = static_cast<float>(h0_p[h0_base + b * h0_sb + d * h0_sd + lane]);
    }

    const int64_t dt_ch_off = dt_base + b * dt_sb + d * dt_sd;
    const int64_t x_ch_off = x_base + b * x_sb + d * x_sd;
    const int64_t b_b_off = b_base + b * b_sb;
    const int64_t c_b_off = c_base + b * c_sb;

    for (int64_t t0 = 0; t0 < L; t0 += CHUNK) {
        const int t_len = (int)((L - t0) < CHUNK ? (L - t0) : CHUNK);
        const int total_bc = t_len * G;
        for (int idx = tid; idx < total_bc; idx += 128) {
            const int dt_i = idx / G;
            const int n_i = idx & (G - 1);
            if (n_i < N) {
                sB[idx] = static_cast<float>(b_p[b_b_off + (t0 + dt_i) * b_st + n_i]);
                sC[idx] = static_cast<float>(c_p[c_b_off + (t0 + dt_i) * c_st + n_i]);
            } else {
                sB[idx] = 0.0f;
                sC[idx] = 0.0f;
            }
        }
        __syncthreads();

        for (int dt_i = 0; dt_i < t_len; ++dt_i) {
            const int64_t t = t0 + dt_i;
            float prod = 0.0f;
            if (active) {
                const float dt_v = static_cast<float>(dt_p[dt_ch_off + t * dt_st]);
                const float x_v = static_cast<float>(x_p[x_ch_off + t * x_st]);
                const float b_v = sB[dt_i * G + lane];
                const float dA = ::expf(a_reg * dt_v);
                const float dBu = (MUL_ORDER == 0) ? ((dt_v * b_v) * x_v)
                                : (MUL_ORDER == 1) ? ((dt_v * x_v) * b_v)
                                                   : ((b_v * x_v) * dt_v);
                h = dA * h + dBu;
                const float h_cast = static_cast<float>(static_cast<OutT>(h));
                prod = h_cast * sC[dt_i * G + lane];
            }
            #pragma unroll
            for (int off = G >> 1; off > 0; off >>= 1) {
                prod += __shfl_xor_sync(0xffffffffu, prod, off, G);
            }
            if (lane == 0 && valid_d) {
                const int64_t out_idx = out_dim_last
                    ? ((b * D + d) * L + t)
                    : ((b * L + t) * D + d);
                out_p[out_idx] = static_cast<OutT>(prod);
            }
        }
        __syncthreads();
    }
}
"""


_SAFE_VIEW_OPS = frozenset(("clone", "getitem", "reshape", "transpose", "squeeze", "unsqueeze"))


def _peel_singleton_views(v):
    """Peel element-preserving view ops (clone, reshape, singleton getitem)."""
    cur = v
    n = cur.numel()
    for _ in range(8):
        if cur.is_finished or not cur._producer_is_view():
            break
        op = cur._producer_op()
        if op not in ("clone", "getitem", "reshape", "squeeze", "unsqueeze"):
            break
        inps = cur._inputs()
        if len(inps) != 1 or inps[0].numel() != n:
            break
        cur = inps[0]
    return cur


def _storage_root_and_layout(v):
    """Return ``(root_var, elem_offset, strides_tuple)`` for a strided view of a base tensor."""
    cur = v
    for _ in range(12):
        if cur.is_finished or not cur._producer_is_view():
            break
        op = cur._producer_op()
        if op not in _SAFE_VIEW_OPS:
            return None
        inps = cur._inputs()
        if len(inps) != 1:
            return None
        cur = inps[0]
    if cur.is_finished:
        owner = cur._materialized_storage_base()
        if owner is not None:
            cur = owner
    if cur._storage_offset() != 0 or not cur._storage_is_contiguous():
        return None
    return cur, int(v._storage_offset()), tuple(int(s) for s in v._storage_strides())


def _projection_layout(v, first_root):
    if not v.is_finished:
        return _storage_root_and_layout(v)
    # A no-grad slice of an already materialized C can share storage without
    # retaining any getitem producer. Recover the allocation and check that
    # the complete projection lies inside the dense alias passed to jt.code.
    if not v._mem_ptr_now:
        return None
    root = v._storage_flat_view()
    if root.dtype != v.dtype or root._storage_offset() or not root._storage_is_contiguous():
        return None
    if first_root is not None:
        # Each flat alias has a fresh Var id. Require identical storage and
        # reuse only the first alias for the whole sequence.
        if not root._same_step_storage(first_root):
            return None
        root = first_root
    offset = int(v._storage_offset())
    strides = tuple(int(s) for s in v._storage_strides())
    if offset < 0 or any(s < 0 for s in strides):
        return None
    if offset + sum((n - 1) * s for n, s in zip(v.shape, strides)) >= root.numel():
        return None
    return root, offset, strides


def _peel_broadcast_4d(v, expected_shape):
    """Unwrap a broadcast_to (and optional reshape/getitem/cast) feeding a 4-D [B, D, L, N] op.

    Returns ``(var, kept_axes_mask)`` where ``kept_axes_mask`` is a 4-bit mask of
    which axes of ``[B, D, L, N]`` vary in ``var`` (non-broadcast axes), or None.
    """
    cur = v
    # Peel broadcast_to
    if not cur.is_finished and cur._producer_op() == "broadcast_to":
        inps = cur._inputs()
        if len(inps) != 1:
            return None
        cur = inps[0]
    # Peel optional float32 cast before view peeling (e.g. x[:, :, :, None].float())
    if not cur.is_finished and cur._producer_op() == "unary.cast":
        inps = cur._inputs()
        if len(inps) == 1 and _dtype_name(inps[0].dtype) in ("float32", "float16", "bfloat16"):
            cur = inps[0]
    # Walk reshapes / views to inspect non-singleton axes against expected_shape
    if cur.ndim == 4:
        sh = tuple(int(x) for x in cur.shape)
        mask = 0
        for ax in range(4):
            if sh[ax] == expected_shape[ax] and expected_shape[ax] > 1:
                mask |= (1 << ax)
            elif sh[ax] == 1:
                pass
            elif sh[ax] != expected_shape[ax]:
                return None
        # Peel views down to a lower-rank tensor if possible
        base = cur
        for _ in range(6):
            if base.is_finished or not base._producer_is_view():
                break
            op = base._producer_op()
            if op not in ("clone", "reshape", "getitem", "squeeze", "unsqueeze"):
                break
            inps = base._inputs()
            if len(inps) != 1 or inps[0].numel() != base.numel():
                break
            base = inps[0]
        # Peel optional float32 cast
        if not base.is_finished and base._producer_op() == "unary.cast":
            inps = base._inputs()
            if len(inps) == 1 and _dtype_name(inps[0].dtype) in ("float32", "float16", "bfloat16"):
                base = inps[0]
        return base, mask, sh
    return None


def _try_match_discretized(a_root, u_root, B, D, L, N):
    """Match ``a_root = exp(A[None,:,None,:] * dt[:,:,:,None])`` and
    ``u_root = (dt[:,:,:,None] * B[:,None,:,:]) * x[:,:,:,None]``.

    Returns dict of fused inputs/layouts or None.
    """
    if a_root.is_finished or u_root.is_finished:
        return None
    exp_shape = (B, D, L, N)
    if tuple(int(s) for s in a_root.shape) != exp_shape or tuple(int(s) for s in u_root.shape) != exp_shape:
        return None
    if _dtype_name(a_root.dtype) != "float32" or _dtype_name(u_root.dtype) != "float32":
        return None

    # 1. Match a_root = exp(mul(A_dn, dt_bdl))
    if a_root._producer_op() != "unary.exp":
        return None
    a_inps = a_root._inputs()
    if len(a_inps) != 1 or a_inps[0].is_finished or a_inps[0]._producer_op() != "binary.multiply":
        return None
    m_inps = a_inps[0]._inputs()
    if len(m_inps) != 2:
        return None
    p0 = _peel_broadcast_4d(m_inps[0], exp_shape)
    p1 = _peel_broadcast_4d(m_inps[1], exp_shape)
    if p0 is None or p1 is None:
        return None

    # Identify A_dn (shape (1, D, 1, N) -> (D, N)) and dt_bdl (shape (B, D, L, 1) -> (B, D, L))
    a_var = dt_var = None
    for var, _, sh4 in (p0, p1):
        if sh4 == (1, D, 1, N) and a_var is None:
            a_var = var
        elif (sh4 == exp_shape and a_var is None and var.is_finished
              and tuple(var.shape) == exp_shape and var._mem_ptr_now):
            # A completed broadcast can lose its producer. Recover A[d, n]
            # only if every batch and time step reads the same dense matrix.
            sb, sd, st, sn = var._storage_strides()
            if (var._storage_offset() == 0 and (B == 1 or sb == 0) and st == 0
                    and (D == 1 or sd == N) and (N == 1 or sn == 1)):
                # Slicing leaves zero singleton strides, which would change
                # the layout checked by step replay. Reshape an exact alias.
                flat = var._storage_flat_view()
                if (flat.dtype == var.dtype and flat.numel() == D * N
                        and flat._storage_is_contiguous() and flat._storage_offset() == 0):
                    a_var = flat.reshape((1, D, 1, N))
        elif sh4 == (B, D, L, 1) and dt_var is None:
            dt_var = var
    if a_var is None or dt_var is None:
        return None

    # Verify A_dn is contiguous [D, N] float32 (or -exp(A_log))
    if _dtype_name(a_var.dtype) != "float32" or a_var.numel() != D * N:
        return None
    a_is_log = False
    if not a_var.is_finished and a_var._producer_op() == "unary.negative":
        neg_inps = a_var._inputs()
        if len(neg_inps) == 1 and not neg_inps[0].is_finished and neg_inps[0]._producer_op() == "unary.exp":
            exp_inps = neg_inps[0]._inputs()
            if len(exp_inps) == 1:
                cand_log = exp_inps[0]
                if not cand_log.is_finished and cand_log._producer_op() == "unary.cast":
                    c_inps = cand_log._inputs()
                    if len(c_inps) == 1 and _dtype_name(c_inps[0].dtype) == "float32":
                        cand_log = c_inps[0]
                if (_dtype_name(cand_log.dtype) == "float32"
                        and tuple(int(s) for s in cand_log.shape) == (D, N)
                        and cand_log._storage_is_contiguous() and cand_log._storage_offset() == 0):
                    a_var = cand_log
                    a_is_log = True
    if not a_is_log:
        # A materialized singleton reshape has no producer to peel. Its
        # contiguous (1, D, 1, N) storage has the same linear d*N+n layout.
        if (tuple(int(s) for s in a_var.shape) not in ((D, N), (1, D, 1, N))
                or not a_var._storage_is_contiguous() or a_var._storage_offset() != 0):
            return None

    # Layout for dt_var [B, D, L]
    if tuple(int(s) for s in dt_var.shape) != (B, D, L):
        return None
    dt_layout = _storage_root_and_layout(dt_var)
    if dt_layout is None:
        return None
    dt_root, dt_base, dt_strides = dt_layout

    # 2. Match u_root = mul(mul(t1, t2), t3) where {t1, t2, t3} are {dt_bdl, B_bln, x_bdl}
    # Preserve the exact multiply tree association (which factor is outer).
    if u_root._producer_op() != "binary.multiply":
        return None
    u_inps = u_root._inputs()
    if len(u_inps) != 2:
        return None
    inner_pair = None
    outer_node = None
    for idx_u, node in enumerate(u_inps):
        if not node.is_finished and node._producer_op() == "binary.multiply":
            sub = node._inputs()
            if len(sub) == 2:
                if inner_pair is not None:
                    return None
                inner_pair = (sub[0], sub[1])
                outer_node = u_inps[1 - idx_u]
    if inner_pair is None or outer_node is None:
        return None
    factors = [inner_pair[0], inner_pair[1], outer_node]

    parsed = [_peel_broadcast_4d(f, exp_shape) for f in factors]
    if any(p is None for p in parsed):
        return None

    b_var = x_var = None
    matched_dt = False
    roles = []
    for var, _, sh4 in parsed:
        if sh4 == (B, 1, L, N) and b_var is None:
            b_var = var
            roles.append("B")
        elif sh4 == (B, D, L, 1):
            # Check if this is dt_var (same root/layout) or x_var
            if tuple(int(s) for s in var.shape) != (B, D, L):
                return None
            ly = _storage_root_and_layout(var)
            if ly is None:
                return None
            if not matched_dt and ly[0].id == dt_root.id and ly[1] == dt_base and ly[2] == dt_strides:
                matched_dt = True
                roles.append("dt")
            elif x_var is None:
                x_var = var
                roles.append("x")
            else:
                return None
        else:
            return None
    if not matched_dt or b_var is None or x_var is None:
        return None
    outer_role = roles[2]
    mul_order = 0 if outer_role == "x" else (1 if outer_role == "B" else 2)

    if tuple(int(s) for s in b_var.shape) != (B, L, N):
        return None
    b_layout = _storage_root_and_layout(b_var)
    x_layout = _storage_root_and_layout(x_var)
    if b_layout is None or x_layout is None:
        return None
    b_root, b_base, b_strides = b_layout
    x_root, x_base, x_strides = x_layout
    if b_strides[2] != 1:
        return None

    return {
        "a_param": a_var,
        "a_is_log": a_is_log,
        "mul_order": mul_order,
        "dt_root": dt_root,
        "dt_base": dt_base,
        "dt_strides": dt_strides,
        "b_root": b_root,
        "b_base": b_base,
        "b_strides": b_strides,
        "x_root": x_root,
        "x_base": x_base,
        "x_strides": x_strides,
    }


@lru_cache(maxsize=16)
def _scan_4d_launch(group_size):
    ch_per_blk = 128 // group_size
    return f"""
    const int64_t B = (int64_t)data["B"];
    const int64_t D = (int64_t)data["D"];
    const int64_t L = (int64_t)data["L"];
    const int64_t N = (int64_t)data["N"];
    if (B > 0 && D > 0 && L > 0 && N > 0) {{
        dim3 grid((unsigned)((D + {ch_per_blk} - 1) / {ch_per_blk}), (unsigned)B);
        _jt_linear_scan_4d_k<out0_type, in0_type, in2_type, {group_size}, 64><<<grid, 128>>>(
            in0_p, in1_p, in2_p, in3_p, out0_p,
            B, D, L, N,
            (int64_t)data["a_base"], (int64_t)data["a_sb"], (int64_t)data["a_sd"], (int64_t)data["a_st"],
            (int64_t)data["u_base"], (int64_t)data["u_sb"], (int64_t)data["u_sd"], (int64_t)data["u_st"],
            (int64_t)data["c_base"], (int64_t)data["c_sb"], (int64_t)data["c_st"],
            (int64_t)data["h0_base"], (int64_t)data["h0_sb"], (int64_t)data["h0_sd"],
            (int)data["out_dim_last"]
        );
        CHECK(0 == cudaGetLastError());
    }}
    """


@lru_cache(maxsize=32)
def _scan_fused_launch(group_size, a_is_log, mul_order):
    ch_per_blk = 128 // group_size
    log_flag = 1 if a_is_log else 0
    return f"""
    const int64_t B = (int64_t)data["B"];
    const int64_t D = (int64_t)data["D"];
    const int64_t L = (int64_t)data["L"];
    const int64_t N = (int64_t)data["N"];
    if (B > 0 && D > 0 && L > 0 && N > 0) {{
        dim3 grid((unsigned)((D + {ch_per_blk} - 1) / {ch_per_blk}), (unsigned)B);
        _jt_selective_scan_fused_k<out0_type, in1_type, in2_type, in3_type, in4_type, in5_type, {group_size}, 64, {log_flag}, {int(mul_order)}><<<grid, 128>>>(
            in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p,
            B, D, L, N,
            (int64_t)data["dt_base"], (int64_t)data["dt_sb"], (int64_t)data["dt_sd"], (int64_t)data["dt_st"],
            (int64_t)data["b_base"], (int64_t)data["b_sb"], (int64_t)data["b_st"],
            (int64_t)data["x_base"], (int64_t)data["x_sb"], (int64_t)data["x_sd"], (int64_t)data["x_st"],
            (int64_t)data["c_base"], (int64_t)data["c_sb"], (int64_t)data["c_st"],
            (int64_t)data["h0_base"], (int64_t)data["h0_sb"], (int64_t)data["h0_sd"],
            (int)data["out_dim_last"]
        );
        CHECK(0 == cudaGetLastError());
    }}
    """


def try_linear_scan_stack(values, dim):
    """Detect and fuse a stacked sequential linear-recurrence / selective scan on CUDA.

    Returns the stacked output ``Var`` of shape ``[B, D, L]`` (when ``dim == 2``)
    or ``[B, L, D]`` (when ``dim == 1``), or ``None`` if ``values`` does not match.
    """
    L = len(values)
    if (L < 4 or not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg
            or getattr(jt, "has_acl", False) or getattr(jt, "has_rocm", False)):
        return None
    last = values[-1]
    if not isinstance(last, jt.Var) or last.is_finished or last.ndim != 2:
        return None
    if last.placement_backend not in (-1, 1):
        return None
    out_dtype = _dtype_name(last.dtype)
    if out_dtype not in ("float32", "float16", "bfloat16"):
        return None
    norm_dim = dim + 3 if dim < 0 else dim
    if norm_dim not in (1, 2):
        return None
    B, D = int(last.shape[0]), int(last.shape[1])
    if B <= 0 or D <= 0 or B > 65535:
        return None

    # Quick O(1) check on the last element before scanning all L entries
    mm_last = _peel_singleton_views(last)
    if mm_last.is_finished or not mm_last._producer_is_plain_bmm():
        return None
    # Check that ALL L entries are unfinished (true during StepCapture and
    # whenever auto_flush_ops has not split the loop)
    if values[0].is_finished:
        return None

    # Parse all L steps
    states = [None] * L
    c_layouts = [None] * L
    N = None
    state_dtype = None
    for i in range(L):
        v = values[i]
        if (not isinstance(v, jt.Var) or v.is_finished or v.ndim != 2
                or int(v.shape[0]) != B or int(v.shape[1]) != D
                or v.dtype != last.dtype or v.placement_backend not in (-1, 1)):
            return None
        mm = _peel_singleton_views(v)
        if mm.is_finished or not mm._producer_is_plain_bmm():
            return None
        mm_inps = mm._inputs()
        if len(mm_inps) != 2:
            return None
        lhs, rhs = mm_inps[0], mm_inps[1]
        if lhs.ndim != 3 or rhs.ndim != 3:
            return None
        if int(lhs.shape[0]) != B or int(lhs.shape[1]) != D or int(rhs.shape[0]) != B or int(rhs.shape[2]) != 1:
            return None
        n_i = int(lhs.shape[2])
        if int(rhs.shape[1]) != n_i or n_i <= 0 or n_i > 32:
            return None
        if N is None:
            N = n_i
        elif n_i != N:
            return None

        # Unwrap optional cast on state
        st = lhs
        if not st.is_finished and st._producer_op() == "unary.cast":
            c_inps = st._inputs()
            if len(c_inps) == 1 and tuple(int(x) for x in c_inps[0].shape) == (B, D, N):
                st = c_inps[0]
        if st.is_finished or st._producer_op() != "binary.add":
            return None
        sdt = _dtype_name(st.dtype)
        if sdt not in ("float32", "float16", "bfloat16"):
            return None
        if state_dtype is None:
            state_dtype = sdt
        elif sdt != state_dtype:
            return None

        # Layout for C[:, i, :] (unwrap pending contiguous copy inserted by bmm for B>1 strided slices)
        rhs_src = rhs
        if not rhs_src.is_finished and rhs_src._producer_op() == "contiguous":
            rc_inps = rhs_src._inputs()
            if len(rc_inps) == 1 and tuple(int(s) for s in rc_inps[0].shape) == tuple(int(s) for s in rhs_src.shape):
                rhs_src = rc_inps[0]
        c_ly = _projection_layout(rhs_src, c_layouts[0][0] if i else None)
        if c_ly is None or c_ly[2][1] != 1:
            return None
        states[i] = st
        c_layouts[i] = c_ly

    # Verify C arithmetic progression across i = 0..L-1
    c_root = c_layouts[0][0]
    c_base = c_layouts[0][1]
    c_sb = c_layouts[0][2][0] if B > 1 else 0
    c_st = c_layouts[1][1] - c_base
    for i in range(1, L):
        r, off, strs = c_layouts[i]
        if r.id != c_root.id or off != c_base + i * c_st:
            return None
        if B > 1 and strs[0] != c_sb:
            return None

    # Verify recurrence chain: states[i] = a_i * states[i-1] + u_i
    a_layouts = [None] * L
    u_layouts = [None] * L
    h0 = None
    for i in range(L - 1, -1, -1):
        add_inps = states[i]._inputs()
        if len(add_inps) != 2:
            return None
        prev_target_id = states[i - 1].id if i > 0 else None
        matched_step = False
        for mul_cand, u_cand in ((add_inps[0], add_inps[1]), (add_inps[1], add_inps[0])):
            if mul_cand.is_finished or mul_cand._producer_op() != "binary.multiply":
                continue
            m_inps = mul_cand._inputs()
            if len(m_inps) != 2:
                continue
            u_ly = _storage_root_and_layout(u_cand)
            if u_ly is None or u_ly[2][2] != 1:
                continue
            if i > 0:
                if m_inps[0].id == prev_target_id:
                    a_cand = m_inps[1]
                elif m_inps[1].id == prev_target_id:
                    a_cand = m_inps[0]
                else:
                    continue
                a_ly = _storage_root_and_layout(a_cand)
                if a_ly is None or a_ly[2][2] != 1:
                    continue
                a_layouts[i] = a_ly
                u_layouts[i] = u_ly
                matched_step = True
                break
            else:
                # i == 0: disambiguate a_0 vs h0 using a_layouts[1]
                a1_root_id = a_layouts[1][0].id
                for a_cand, h0_cand in ((m_inps[0], m_inps[1]), (m_inps[1], m_inps[0])):
                    a_ly = _storage_root_and_layout(a_cand)
                    if a_ly is None or a_ly[0].id != a1_root_id or a_ly[2][2] != 1:
                        continue
                    if (tuple(int(x) for x in h0_cand.shape) == (B, D, N)
                            and _dtype_name(h0_cand.dtype) == state_dtype):
                        a_layouts[0] = a_ly
                        u_layouts[0] = u_ly
                        h0 = h0_cand
                        matched_step = True
                        break
                if matched_step:
                    break
        if not matched_step:
            return None

    # Verify A and U arithmetic progression across i = 0..L-1
    a_root, a_base, a_s0 = a_layouts[0]
    a_sb, a_sd = (a_s0[0] if B > 1 else 0), a_s0[1]
    a_st = a_layouts[1][1] - a_base
    u_root, u_base, u_s0 = u_layouts[0]
    u_sb, u_sd = (u_s0[0] if B > 1 else 0), u_s0[1]
    u_st = u_layouts[1][1] - u_base
    for i in range(1, L):
        ar, aoff, astr = a_layouts[i]
        ur, uoff, ustr = u_layouts[i]
        if (ar.id != a_root.id or aoff != a_base + i * a_st
                or astr[1] != a_sd or (B > 1 and astr[0] != a_sb)):
            return None
        if (ur.id != u_root.id or uoff != u_base + i * u_st
                or ustr[1] != u_sd or (B > 1 and ustr[0] != u_sb)):
            return None

    # Layout for h0 (materialize contiguous if broadcast/non-simple view)
    h0_ly = _storage_root_and_layout(h0)
    if h0_ly is None or h0_ly[2][2] != 1:
        h0_c = h0.contiguous()
        h0_root, h0_base, h0_sb, h0_sd = h0_c, 0, D * N, N
    else:
        h0_root, h0_base, h0_s = h0_ly
        h0_sb, h0_sd = (h0_s[0] if B > 1 else 0), h0_s[1]

    out_shape = [B, D, L] if norm_dim == 2 else [B, L, D]
    out_dim_last = 1 if norm_dim == 2 else 0
    group_size = 16 if N <= 16 else 32

    # Try zero-materialization discretization fusion when A_root and U_root are standard [B, D, L, N]
    fused = None
    if (a_base == 0 and a_st == N and a_sd == L * N and (B == 1 or a_sb == D * L * N)
            and u_base == 0 and u_st == N and u_sd == L * N and (B == 1 or u_sb == D * L * N)):
        fused = _try_match_discretized(a_root, u_root, B, D, L, N)

    with device_scope_like(last):
        if fused is not None:
            dt_s = fused["dt_strides"]
            b_s = fused["b_strides"]
            x_s = fused["x_strides"]
            out = jt.code(
                out_shape,
                last.dtype,
                [
                    fused["a_param"],
                    fused["dt_root"],
                    fused["b_root"],
                    fused["x_root"],
                    c_root,
                    h0_root,
                ],
                cuda_header=_SSM_SCAN_HEADER,
                cuda_src=_scan_fused_launch(group_size, fused["a_is_log"], fused["mul_order"]),
                data={
                    "B": float(B), "D": float(D), "L": float(L), "N": float(N),
                    "dt_base": float(fused["dt_base"]),
                    "dt_sb": float(dt_s[0] if B > 1 else 0),
                    "dt_sd": float(dt_s[1]),
                    "dt_st": float(dt_s[2]),
                    "b_base": float(fused["b_base"]),
                    "b_sb": float(b_s[0] if B > 1 else 0),
                    "b_st": float(b_s[1]),
                    "x_base": float(fused["x_base"]),
                    "x_sb": float(x_s[0] if B > 1 else 0),
                    "x_sd": float(x_s[1]),
                    "x_st": float(x_s[2]),
                    "c_base": float(c_base),
                    "c_sb": float(c_sb),
                    "c_st": float(c_st),
                    "h0_base": float(h0_base),
                    "h0_sb": float(h0_sb),
                    "h0_sd": float(h0_sd),
                    "out_dim_last": float(out_dim_last),
                },
            ).stop_grad()
            return out

        out = jt.code(
            out_shape,
            last.dtype,
            [a_root, u_root, c_root, h0_root],
            cuda_header=_SSM_SCAN_HEADER,
            cuda_src=_scan_4d_launch(group_size),
            data={
                "B": float(B), "D": float(D), "L": float(L), "N": float(N),
                "a_base": float(a_base), "a_sb": float(a_sb), "a_sd": float(a_sd), "a_st": float(a_st),
                "u_base": float(u_base), "u_sb": float(u_sb), "u_sd": float(u_sd), "u_st": float(u_st),
                "c_base": float(c_base), "c_sb": float(c_sb), "c_st": float(c_st),
                "h0_base": float(h0_base), "h0_sb": float(h0_sb), "h0_sd": float(h0_sd),
                "out_dim_last": float(out_dim_last),
            },
        ).stop_grad()
        return out
