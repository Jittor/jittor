"""Dense ROCm SDPA math inference, preserving the canonical FP32 opmath."""

import math
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.core_api import _stop_grad_outputs


_DTYPES = ("float32", "float16", "bfloat16")
_MAX_DIM = 2147483647
_WORKSPACE_LIMIT = 256 << 20
_FLOAT32_MAX = 3.4028234663852886e38


def _scale_factors(scale):
    # Mirrors _attention_scale_factors in the canonical math path *after*
    # half inputs have been widened to FP32.
    if type(scale) not in (int, float):
        return None
    try:
        scale = float(scale)
    except OverflowError:
        return None
    if not math.isfinite(scale):
        return None
    if abs(scale) > 1.0:
        root = math.sqrt(abs(scale))
        factors = (-root if scale < 0 else root), root
    else:
        factors = float(scale), 1.0
    if max(map(abs, factors)) > _FLOAT32_MAX:
        return None
    return factors


def _large_fp32_tile(query, key, value, qscale, kscale):
    # Reuse the native product planner for a bounded number of complete query
    # row tiles. Every tile still reads all keys and values, and the caller
    # concatenates compact results, so neither the score nor output stride
    # of a partial tile is mistaken for the full sequence stride.
    if (dtype_name(query.dtype) != 'float32'
            or jt.flags.float32_matmul_precision != 'highest'):
        return None
    b, h, lq, d = query.shape
    lk, dv = key.shape[-2], value.shape[-1]
    heads = b*h
    if not (8 <= heads <= 65535 and lk >= 256 and lq >= 256
            and 16 <= dv <= 128 and dv % 16 == 0):
        return None
    fixed = heads*lk*d if kscale != 1.0 else 0
    per_row = heads*(lk + (d if qscale != 1.0 else 0))
    if 4*(fixed + lq*per_row) <= _WORKSPACE_LIMIT:
        return None
    # Reserve the compact FP32 transpose workspace as part of the same
    # budget. Bound the tile count and avoid a very small tail, since tiny
    # products are outside the measured native planner's admission range.
    limit = min((_WORKSPACE_LIMIT//4-fixed)//(per_row+heads*dv),
                (16 << 20)//(4*heads*dv))
    if limit < 256:
        return None
    parts = (lq+limit-1)//limit
    if not 2 <= parts <= 4:
        return None
    tile = (lq+parts-1)//parts
    if lq-(parts-1)*tile < 256:
        return None
    from .triton_causal import _device_arch
    backend, device = jt.core.dispatch_context([query, key, value])
    return tile if backend == 'rocm' and device >= 0 and _device_arch(device) == 'gfx928' else None


def supported(query, key, value, *, attn_mask=None, dropout_p=0.0,
              is_causal=False, scale=None):
    if (not jt.flags.no_grad or jt.flags.amp_reg or dropout_p != 0
            or (is_causal and attn_mask is not None)
            or jt.core.graph_capture_active()
            or not all(isinstance(v, jt.Var) and v.ndim == 4 for v in (query, key, value))):
        return False
    dtype = dtype_name(query.dtype)
    if dtype not in _DTYPES or any(dtype_name(t.dtype) != dtype for t in (key, value)):
        return False
    b, h, lq, d = query.shape
    bk, hk, lk, dk = key.shape
    bv, hv, lv, dv = value.shape
    if ((b, h, d) != (bk, hk, dk) or (b, h, lk) != (bv, hv, lv)
            or not all(0 < n <= _MAX_DIM for n in (b,h,lq,lk,d,dv))
            or lk > 8192 or (is_causal and lq != lk)):
        return False
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    factors = _scale_factors(scale)
    if factors is None:
        return False
    qscale, kscale = factors
    counts = b*h*lq*d, b*h*lk*d, b*h*lk*dv, b*h*lq*dv
    if max(counts) > _MAX_DIM:
        return False
    qnum, knum, vnum, onum = counts
    low = dtype != "float32"
    fixed = ((qnum if low or qscale != 1.0 else 0)
             + (knum if low or kscale != 1.0 else 0)
             + (vnum + onum if low else 0))
    # Square causal math uses query tiles, but each score tile retains the
    # full key length for the old -1e30 mask and full-length PV semantics.
    tile = min(lq, 256) if is_causal else lq
    if is_causal and 4 * (fixed + b*h*tile*lk) > _WORKSPACE_LIMIT:
        tile = min(lq, 128)
    snum = b*h*tile*lk
    if snum > _MAX_DIM:
        return False
    scratch = fixed + snum
    if attn_mask is not None:
        # Read rank-four keep masks and additive biases in their own
        # broadcast geometry instead of materializing a scores-sized mask.
        if (not isinstance(attn_mask, jt.Var) or attn_mask.ndim != 4
                or dtype_name(attn_mask.dtype) not in (dtype, "float32", "bool")
                or any(int(s) not in (1, int(t)) for s, t in zip(attn_mask.shape, (b,h,lq,lk)))):
            return False
        if dtype_name(attn_mask.dtype) in ("float16", "bfloat16"):
            scratch += attn_mask.numel()
    fits = scratch * 4 <= _WORKSPACE_LIMIT
    if not fits and not is_causal and attn_mask is None and not low:
        fits = _large_fp32_tile(query, key, value, qscale, kscale) is not None
    return fits and hasattr(get_library_ops("hipblas"), "hipblas_sdpa_math")


def _token_major_view(t):
    # For B=1, the BLAS batch dimension is just the heads. A logical
    # [B,H,L,D] view of a dense [B,L,H,D] allocation gives disjoint row
    # matrices with a uniform head offset and a unit channel stride.
    b, h, _, d = t.shape
    strides = t._storage_strides()
    return b == 1 and tuple(strides[1:]) == (int(d), int(h) * int(d), 1)


def inference(query, key, value, *, attn_mask=None, dropout_p=0.0,
              is_causal=False, scale=None):
    if scale is None:
        scale = 1.0 / math.sqrt(int(query.shape[-1]))
    qscale, kscale = _scale_factors(scale)
    if not is_causal and attn_mask is None:
        tile = _large_fp32_tile(query, key, value, qscale, kscale)
        if tile is not None:
            parts = []
            for start in range(0, query.shape[-2], tile):
                parts.append(_inference_tile(query[..., start:start+tile, :], key, value,
                                             None, qscale, kscale, False))
            return _stop_grad_outputs(jt.concat(parts, dim=-2))
    return _inference_tile(query, key, value, attn_mask, qscale, kscale, is_causal)


def _inference_tile(query, key, value, attn_mask, qscale, kscale, is_causal):
    tensors = (query, key, value)
    dense = tuple(t._storage_is_contiguous() for t in tensors)
    # In strict FP32 math, the unscaled K/V (or Q) can be read directly
    # with their true leading dimensions. The native owner revalidates this
    # layout and packs the scaled operands in a single prepare launch.
    direct = (not all(dense) and not is_causal and dtype_name(query.dtype) == "float32"
              and query.shape[0] == 1
              and all(is_dense or _token_major_view(t) for t, is_dense in zip(tensors, dense)))
    q, k, v = tensors if direct else [t if is_dense else t.contiguous()
                                      for t, is_dense in zip(tensors, dense)]
    masks = [] if attn_mask is None else [attn_mask if attn_mask._storage_is_contiguous()
                                          else attn_mask.contiguous()]
    return _stop_grad_outputs(get_library_ops("hipblas").hipblas_sdpa_math(
        q, k, v, masks, qscale, kscale, bool(is_causal)))
