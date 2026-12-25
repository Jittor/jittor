"""Precompiled FlashDecoding GQA CUDA kernel for single-token SDPA (`q_len == 1`)."""

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import register_kernel

_SDPA_DECODE_DTYPES = ("bfloat16", "float16", "float32")
_SDPA_DECODE_MASK_DTYPES = ("bool", "float32", "float16", "bfloat16")
_JT_FLAGS = None
_SDPA_DECODE_OP = None
_SDPA_DECODE_PROBED = False
_ALLOWED_DTYPES_SET = None
_ALLOWED_MASK_DTYPES_SET = None


def _skip_clones(var):
    while (
        getattr(var, "_producer_name", None) is not None
        and not var.is_finished
        and var._producer_name() == "clone"
    ):
        var = var._input(0)
    return var


def _unwrap_repeated_heads(tensor):
    """Unwrap ``x[:, :, None].expand(b, h, g, s, d).reshape(b, h * g, s, d)``."""
    tensor = _skip_clones(tensor)
    producer_name = getattr(tensor, "_producer_name", None)
    if producer_name is None or tensor.is_finished or producer_name() != "reshape":
        return None
    expanded = _skip_clones(tensor._input(0))
    if not expanded.is_finished and expanded._producer_name() == "contiguous":
        expanded = _skip_clones(expanded._input(0))
    if expanded.is_finished:
        shape = expanded.shape
        t_shape = tensor.shape
        if (len(shape) == 5 and len(t_shape) == 4
                and shape[0] == t_shape[0] and shape[1] * shape[2] == t_shape[1]
                and shape[2] > 1 and shape[3] == t_shape[2] and shape[4] == t_shape[3]):
            st = expanded._storage_strides()
            if len(st) == 5 and st[2] == 0 and all(s >= 0 for s in st):
                return expanded[:, :, 0, :, :], shape[2]
        return None
    if expanded._producer_name() != "broadcast_to":
        return None
    shape = expanded.shape
    if len(shape) != 5:
        return None
    b, heads, group, length, dim = shape
    t_shape = tensor.shape
    if (len(t_shape) != 4 or t_shape[0] != b or t_shape[1] != heads * group
            or t_shape[2] != length or t_shape[3] != dim):
        return None
    unsqueezed = _skip_clones(expanded._input(0))
    u_shape = unsqueezed.shape
    if (len(u_shape) != 5 or u_shape[0] != b or u_shape[1] != heads
            or u_shape[2] != 1 or u_shape[3] != length or u_shape[4] != dim):
        return None
    if (not unsqueezed.is_finished and unsqueezed._producer_name() == "getitem"
            and unsqueezed._producer_is_view()
            and len(unsqueezed._inputs()) == 1):
        src = _skip_clones(unsqueezed._input(0))
        s_shape = src.shape
        if (len(s_shape) == 4 and s_shape[0] == b and s_shape[1] == heads
                and s_shape[2] == length and s_shape[3] == dim
                and unsqueezed._storage_offset() == src._storage_offset()):
            u_st = unsqueezed._storage_strides()
            s_st = src._storage_strides()
            if ((b <= 1 or u_st[0] == s_st[0])
                    and (heads <= 1 or u_st[1] == s_st[1])
                    and (length <= 1 or u_st[3] == s_st[2])
                    and (dim <= 1 or u_st[4] == s_st[3])):
                return src, group
    return unsqueezed.reshape((b, heads, length, dim)), group


def _sdpa_decode_cuda(query, key, value, attn_mask=None, dropout_p=0.0,
                      is_causal=False, scale=None, enable_gqa=False):
    """Run single-token (`q_len == 1`) GQA decode attention through the
    precompiled CUDA `sdpa_decode` operator, or return None to decline."""
    global _JT_FLAGS, _SDPA_DECODE_OP, _SDPA_DECODE_PROBED
    global _ALLOWED_DTYPES_SET, _ALLOWED_MASK_DTYPES_SET
    if not _SDPA_DECODE_PROBED:
        import jittor as jt
        _JT_FLAGS = jt.flags
        _SDPA_DECODE_OP = getattr(jt.core.ops, "sdpa_decode", None)
        _ALLOWED_DTYPES_SET = (jt.bfloat16, jt.float16, jt.float32)
        _ALLOWED_MASK_DTYPES_SET = (jt.bool, jt.float32, jt.float16, jt.bfloat16)
        _SDPA_DECODE_PROBED = True
    if not _JT_FLAGS.no_grad or dropout_p:
        return None
    sdpa_op = _SDPA_DECODE_OP
    if sdpa_op is None:
        return None
    q_shape = query.shape
    if len(q_shape) != 4 or q_shape[2] != 1:
        return None
    k_shape = key.shape
    v_shape = value.shape
    if len(k_shape) != 4 or len(v_shape) != 4:
        return None
    B, Hq, _, D = q_shape
    kb, Hkv, S, kd = k_shape
    if is_causal and S > 1:
        return None
    if B <= 0 or Hq <= 0 or Hkv <= 0 or S <= 0 or D <= 0 or D > 256:
        return None
    if kb != B or kd != D:
        return None
    if v_shape[0] != B or v_shape[1] != Hkv or v_shape[2] != S or v_shape[3] != D:
        return None
    if Hkv != Hq:
        if not enable_gqa or (Hq % Hkv) != 0:
            return None
    else:
        rk = _unwrap_repeated_heads(key)
        if rk is not None:
            rv = _unwrap_repeated_heads(value)
            if rv is not None and rk[1] == rv[1]:
                key, value = rk[0], rv[0]
                Hkv = key.shape[1]
                if Hkv <= 0 or (Hq % Hkv) != 0:
                    return None
    q_dt = query.dtype
    if q_dt not in _ALLOWED_DTYPES_SET:
        if _jittor_dtype_name(q_dt) not in _SDPA_DECODE_DTYPES:
            return None
        if _jittor_dtype_name(key.dtype) != _jittor_dtype_name(q_dt) or _jittor_dtype_name(value.dtype) != _jittor_dtype_name(q_dt):
            return None
    elif key.dtype != q_dt or value.dtype != q_dt:
        return None
    if scale is not None:
        eff_scale = float(scale)
        if eff_scale == 0.0:
            return None
    else:
        eff_scale = 0.0
    if attn_mask is None:
        return sdpa_op(query, key, value, eff_scale)
    m_dt = attn_mask.dtype
    if m_dt not in _ALLOWED_MASK_DTYPES_SET and _jittor_dtype_name(m_dt) not in _SDPA_DECODE_MASK_DTYPES:
        return None
    m_shape = attn_mask.shape
    mnd = len(m_shape)
    if mnd < 1 or mnd > 4:
        return None
    if mnd == 4:
        if ((m_shape[0] != 1 and m_shape[0] != B)
                or (m_shape[1] != 1 and m_shape[1] != Hq)
                or m_shape[2] != 1
                or (m_shape[3] != 1 and m_shape[3] != S)):
            return None
    else:
        ms = [1, 1, 1, 1]
        for i in range(mnd):
            ms[4 - mnd + i] = m_shape[i]
        if (ms[0] not in (1, B)) or (ms[1] not in (1, Hq)) or (ms[2] != 1) or (ms[3] not in (1, S)):
            return None
    return sdpa_op(query, key, value, attn_mask, eff_scale)


register_kernel("nn.sdpa_decode", "cuda", _sdpa_decode_cuda)
