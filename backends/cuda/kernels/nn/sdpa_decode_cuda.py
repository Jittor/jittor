"""Precompiled FlashDecoding GQA CUDA kernel for single-token SDPA (`q_len == 1`)."""

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import register_kernel

_SDPA_DECODE_DTYPES = ("bfloat16", "float16", "float32")
_SDPA_DECODE_MASK_DTYPES = ("bool", "float32", "float16", "bfloat16")
_JT_FLAGS = None
_SDPA_DECODE_OP = None
_SDPA_DECODE_PROBED = False


def _unwrap_repeated_heads(tensor):
    """Unwrap ``x[:, :, None].expand(b, h, g, s, d).reshape(b, h * g, s, d)``."""
    producer_name = getattr(tensor, "_producer_name", None)
    if producer_name is None or producer_name() != "reshape":
        return None
    expanded = tensor._input(0)
    if expanded._producer_name() == "contiguous":
        expanded = expanded._input(0)
    if expanded._producer_name() != "broadcast_to":
        return None
    shape = tuple(int(s) for s in expanded.shape)
    t_shape = tuple(int(s) for s in tensor.shape)
    if len(shape) != 5 or t_shape != (shape[0], shape[1] * shape[2]) + shape[3:]:
        return None
    b, heads, group, length, dim = shape
    unsqueezed = expanded._input(0)
    if tuple(int(s) for s in unsqueezed.shape) != (b, heads, 1, length, dim):
        return None
    if unsqueezed._producer_name() == "getitem" and tuple(
        int(s) for s in unsqueezed._input(0).shape
    ) == (b, heads, length, dim):
        return unsqueezed._input(0), group
    return unsqueezed.reshape((b, heads, length, dim)), group


def _sdpa_decode_cuda(query, key, value, attn_mask=None, dropout_p=0.0,
                      is_causal=False, scale=None, enable_gqa=False):
    """Run single-token (`q_len == 1`) GQA decode attention through the
    precompiled CUDA `sdpa_decode` operator, or return None to decline."""
    global _JT_FLAGS, _SDPA_DECODE_OP, _SDPA_DECODE_PROBED
    if not _SDPA_DECODE_PROBED:
        import jittor as jt
        _JT_FLAGS = jt.flags
        _SDPA_DECODE_OP = getattr(jt.core.ops, "sdpa_decode", None)
        _SDPA_DECODE_PROBED = True
    if not _JT_FLAGS.no_grad or dropout_p:
        return None
    sdpa_op = _SDPA_DECODE_OP
    if sdpa_op is None:
        return None
    q_shape = query.shape
    if len(q_shape) != 4 or int(q_shape[2]) != 1:
        return None
    k_shape = key.shape
    v_shape = value.shape
    if len(k_shape) != 4 or len(v_shape) != 4:
        return None
    B, Hq, D = int(q_shape[0]), int(q_shape[1]), int(q_shape[3])
    Hkv, S = int(k_shape[1]), int(k_shape[2])
    if is_causal and S > 1:
        return None
    if B <= 0 or Hq <= 0 or Hkv <= 0 or S <= 0 or D <= 0 or D > 256:
        return None
    if int(k_shape[0]) != B or int(k_shape[3]) != D:
        return None
    if int(v_shape[0]) != B or int(v_shape[1]) != Hkv or int(v_shape[2]) != S or int(v_shape[3]) != D:
        return None
    if Hkv != Hq:
        if not enable_gqa or (Hq % Hkv) != 0:
            return None
    else:
        rk = _unwrap_repeated_heads(key)
        rv = _unwrap_repeated_heads(value)
        if rk is not None and rv is not None and rk[1] == rv[1]:
            key, value = rk[0], rv[0]
            Hkv = int(key.shape[1])
            if Hkv <= 0 or (Hq % Hkv) != 0:
                return None
    q_dt = _jittor_dtype_name(query.dtype)
    if q_dt not in _SDPA_DECODE_DTYPES:
        return None
    if _jittor_dtype_name(key.dtype) != q_dt or _jittor_dtype_name(value.dtype) != q_dt:
        return None
    if scale is not None:
        eff_scale = float(scale)
        if eff_scale == 0.0:
            return None
    else:
        eff_scale = 0.0
    if attn_mask is None:
        return sdpa_op(query, key, value, eff_scale)
    if _jittor_dtype_name(attn_mask.dtype) not in _SDPA_DECODE_MASK_DTYPES:
        return None
    m_shape = attn_mask.shape
    mnd = len(m_shape)
    if mnd < 1 or mnd > 4:
        return None
    ms = [1, 1, 1, 1]
    for i in range(mnd):
        ms[4 - mnd + i] = int(m_shape[i])
    if (ms[0] not in (1, B)) or (ms[1] not in (1, Hq)) or (ms[2] != 1) or (ms[3] not in (1, S)):
        return None
    return sdpa_op(query, key, value, attn_mask, eff_scale)


def _supports_sdpa_decode(query, key, value, attn_mask=None, dropout_p=0.0,
                          is_causal=False, scale=None, enable_gqa=False):
    q_shape = query.shape
    return (len(q_shape) == 4 and int(q_shape[2]) == 1
            and not dropout_p
            and _jittor_dtype_name(query.dtype) in _SDPA_DECODE_DTYPES)


register_kernel("nn.sdpa_decode", "cuda", _sdpa_decode_cuda,
                supports=_supports_sdpa_decode)
