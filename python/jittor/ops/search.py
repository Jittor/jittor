"""Search tensor operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import numpy as np
from jittor_core import Var
from .._runtime.dispatch import backend_op, optional_kernel

_BACKEND_SEARCHSORTED = backend_op("searchsorted")

_ACL_SEARCHSORTED_LOOP_DTYPES = frozenset((
    "float16", "bfloat16", "float32",
    "int8", "int16", "int32", "int64",
    "uint8", "bool",
))


@optional_kernel("misc.searchsorted", "acl")
def _searchsorted_acl(sorted, values, right, out_dtype, out):
    import jittor as jt
    from .._runtime.dispatch import try_dispatch
    if not (isinstance(sorted, Var) and isinstance(values, Var)):
        return None
    fast = try_dispatch("tensor.searchsorted", sorted, values, bool(right), out_dtype == "int32")
    if fast is not None:
        if out is not None:
            out.assign(fast)
            return out
        return fast
    if (_jittor_dtype_name(sorted.dtype) not in _ACL_SEARCHSORTED_LOOP_DTYPES
            or _jittor_dtype_name(values.dtype) not in _ACL_SEARCHSORTED_LOOP_DTYPES
            or not 1 <= sorted.ndim <= 8 or values.ndim > 8):
        return None
    from jittor._core.var import _zeros_with_frontend
    if sorted.ndim == 1:
        s_len = int(sorted.shape[0])
    else:
        if sorted.ndim != values.ndim or tuple(sorted.shape[:-1]) != tuple(values.shape[:-1]):
            raise ValueError(
                "batched sorted and values must have the same rank and leading shape"
            )
        s_len = int(sorted.shape[-1])
    lo = _zeros_with_frontend(values, tuple(int(d) for d in values.shape), "int64")
    hi = lo + s_len
    for _ in range(s_len.bit_length()):
        mid = (lo + hi) // 2
        safe_mid = jt.minimum(mid, s_len - 1)
        mid_val = sorted[safe_mid] if sorted.ndim == 1 else jt.gather(sorted, -1, safe_mid)
        go_right = jt.logical_not(mid_val > values if right else mid_val >= values)
        active = lo < hi
        step_right = active & go_right
        step_left = active & jt.logical_not(go_right)
        lo = jt.ternary(step_right, mid + 1, lo)
        hi = jt.ternary(step_left, mid, hi)
    ret = lo.cast(out_dtype)
    if out is not None:
        out.assign(ret)
        return out
    return ret


def _validate_searchsorted_out(out, out_dtype, out_int32):
    if out is not None and _jittor_dtype_name(out.dtype) != out_dtype:
        raise RuntimeError(
            f"searchsorted(): output tensor's dtype is wrong, it can only be int32 or int64 "
            f"depending on whether out_int32 flag is True, but got {out.dtype} and out_int32={out_int32}"
        )


def _finalize_searchsorted_out(ret, out):
    if out is None:
        return ret
    if tuple(out.shape) != tuple(ret.shape) and hasattr(out, "resize_"):
        out.resize_(tuple(ret.shape))
    if hasattr(out, "copy_") and tuple(out.shape) == tuple(ret.shape):
        out.copy_(ret)
    else:
        out.assign(ret)
    return out


def searchsorted(sorted, values, right=False, out_int32=False, side=None, sorter=None, out=None):
    """
    Find the indices from the innermost dimension of `sorted` for each `values`.

Example::

    sorted = jt.array([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]])
    values = jt.array([[3, 6, 9], [3, 6, 9]])
    ret = jt.searchsorted(sorted, values)
    assert (ret == [[1, 3, 4], [1, 2, 4]]).all(), ret

    ret = jt.searchsorted(sorted, values, right=True)
    assert (ret == [[2, 3, 5], [1, 3, 4]]).all(), ret

    sorted_1d = jt.array([1, 3, 5, 7, 9])
    ret = jt.searchsorted(sorted_1d, values)
    assert (ret == [[1, 3, 4], [1, 3, 4]]).all(), ret

    """
    if side is not None:
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        right = side == "right"
    if sorter is not None:
        raise NotImplementedError("searchsorted sorter is not supported")
    out_dtype = "int32" if out_int32 else "int64"
    if out is not None:
        _validate_searchsorted_out(out, out_dtype, out_int32)
    already_probed = False
    if (isinstance(sorted, Var) and isinstance(values, Var)
            and sorted.ndim >= 1 and values.ndim >= 1
            and sorted.dtype == values.dtype):
        if sorted.ndim > 1:
            if values.ndim != sorted.ndim or tuple(sorted.shape[:-1]) != tuple(values.shape[:-1]):
                raise RuntimeError(
                    f"searchsorted(): sorted_sequence shape {tuple(sorted.shape)} and values shape {tuple(values.shape)} "
                    f"must have matching leading dimensions"
                )
        slen = int(sorted.shape[-1])
        if out_int32 and slen > 2147483647:
            raise RuntimeError(
                f"searchsorted(): sorted_sequence size ({slen}) exceeds INT32_MAX for out_int32=True"
            )
        if slen > 0 and int(values.numel()) > 0:
            already_probed = True
            ret = _BACKEND_SEARCHSORTED(sorted, values, bool(right), bool(out_int32))
            if ret is not None:
                return ret if out is None else _finalize_searchsorted_out(ret, out)
    import jittor as jt
    from jittor._core.var import device_scope_like
    if not isinstance(sorted, Var):
        sorted = jt.array(sorted)
    if sorted.ndim < 1:
        raise RuntimeError("searchsorted(): sorted_sequence must be at least 1D")
    scalar_value = (not isinstance(values, Var) and np.isscalar(values)) or (
        isinstance(values, Var) and values.ndim == 0
    )
    if not isinstance(values, Var):
        sorted_dn = _jittor_dtype_name(sorted.dtype)
        if isinstance(values, (float, np.floating)):
            target_dn = sorted_dn if sorted_dn in ("float16", "bfloat16", "float32", "float64") else "float32"
        elif isinstance(values, (int, np.integer)) and not isinstance(values, (bool, np.bool_)):
            if sorted_dn in ("float16", "bfloat16", "float32", "float64", "int64"):
                target_dn = sorted_dn
            elif sorted_dn == "int32" and -2147483648 <= int(values) <= 2147483647:
                target_dn = "int32"
            else:
                target_dn = "int64"
        else:
            target_dn = sorted_dn
        with device_scope_like(sorted, prefer_reference=True):
            values = jt.array(values, dtype=target_dn)
        if _jittor_dtype_name(sorted.dtype) != target_dn:
            sorted = sorted.cast(target_dn)
    elif _jittor_dtype_name(values.dtype) != _jittor_dtype_name(sorted.dtype):
        common_dtype = jt.binary_dtype_infer("add", sorted.dtype, values.dtype)
        common_dn = _jittor_dtype_name(common_dtype)
        if _jittor_dtype_name(sorted.dtype) != common_dn:
            sorted = sorted.cast(common_dn)
        if _jittor_dtype_name(values.dtype) != common_dn:
            values = values.cast(common_dn)
    orig_shape = () if scalar_value else tuple(int(s) for s in values.shape)
    if sorted.ndim > 1:
        if scalar_value or values.ndim != sorted.ndim or tuple(sorted.shape[:-1]) != tuple(values.shape[:-1]):
            raise RuntimeError(
                f"searchsorted(): sorted_sequence shape {tuple(sorted.shape)} and values shape {orig_shape} "
                f"must have matching leading dimensions"
            )
    slen = int(sorted.shape[-1])
    if out_int32 and slen > 2147483647:
        raise RuntimeError(
            f"searchsorted(): sorted_sequence size ({slen}) exceeds INT32_MAX for out_int32=True"
        )
    if slen == 0 or int(values.numel()) == 0:
        from jittor._core.var import _zeros_with_frontend
        ret = _zeros_with_frontend(values, orig_shape, out_dtype)
        return _finalize_searchsorted_out(ret, out)
    if scalar_value or values.ndim == 0:
        values = values.reshape((1,))
    if (not already_probed and isinstance(sorted, Var) and isinstance(values, Var)
            and sorted.ndim >= 1 and values.ndim >= 1
            and sorted.dtype == values.dtype
            and (sorted.ndim == 1 or tuple(sorted.shape[:-1]) == tuple(values.shape[:-1]))):
        ret = _BACKEND_SEARCHSORTED(sorted, values, bool(right), bool(out_int32))
        if ret is not None:
            if scalar_value:
                ret = ret.reshape(())
            return _finalize_searchsorted_out(ret, out)
    result = _searchsorted_acl(sorted, values, right, out_dtype, None)
    if result is not None:
        if scalar_value and result.ndim != 0:
            result = result.reshape(())
        return _finalize_searchsorted_out(result, out)
    out_ctype = "int32" if out_int32 else "int64"
    _searchsorted_header = f"""
namespace jittor {{

@python.jittor.auto_parallel(2)
inline static void searchsorted(
    int batch_num, int batch_id, int value_num, int value_id,
    int sorted_num, int batch_stride,
    {_jittor_dtype_name(sorted.dtype)}* __restrict__  sort_p, {_jittor_dtype_name(values.dtype)}* __restrict__  value_p,
    {out_ctype}* __restrict__ index_p) {{
    int32 l = batch_id * batch_stride;
    int32 r = l + sorted_num;
    auto v = value_p[batch_id * value_num + value_id];
    while (l < r) {{
        int32 m = (l + r) / 2;
        if (!(sort_p[m] {">" if right else ">="} v))
            l = m + 1;
        else
            r = m;
    }}
    index_p[batch_id * value_num + value_id] = ({out_ctype})(l - batch_id * batch_stride);
}}

}}
"""
    _searchsorted_src = """
    int value_num = in1->shape[in1->shape.size()-1];
    int sorted_num = in0->shape[in0->shape.size()-1];
    int32 batch_num = in0->num / sorted_num;
    int32 batch_num2 = in1->num / value_num;
    int32 batch_stride = batch_num == 1 ? 0 : sorted_num;
    CHECK(batch_num == batch_num2 || batch_num == 1);

    searchsorted(batch_num2, 0, value_num, 0, sorted_num, batch_stride, in0_p, in1_p, out0_p);
"""
    ret = jt.code(values.shape, out_dtype, [sorted, values],
        cpu_header=_searchsorted_header,
        cpu_src=_searchsorted_src,
        cuda_header=_searchsorted_header,
        cuda_src=_searchsorted_src)
    if scalar_value:
        ret = ret.reshape(())
    return _finalize_searchsorted_out(ret, out)
