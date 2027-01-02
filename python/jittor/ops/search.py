"""Search tensor operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import numpy as np
from jittor_core import Var
from .._runtime.dispatch import backend_op, optional_kernel

_BACKEND_SEARCHSORTED = backend_op("searchsorted")

@optional_kernel("misc.searchsorted", "acl")
def _searchsorted_acl(sorted, values, right, out_dtype, out):
    import jittor as jt
    from .._runtime.dispatch import try_dispatch
    fast = try_dispatch("tensor.searchsorted", sorted, values, bool(right), out_dtype == "int32")
    if fast is not None:
        if out is not None:
            out.assign(fast)
            return out
        return fast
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


_TORCH_SCALAR_TYPE_NAMES = {
    "bool": "Bool",
    "uint8": "Byte",
    "int8": "Char",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}


def _torch_scalar_type_name(dt):
    dn = _jittor_dtype_name(dt)
    return _TORCH_SCALAR_TYPE_NAMES.get(dn, dn)


def _var_device_key(v):
    if getattr(v, "_is_meta", False):
        return ("meta", 0)
    if getattr(v, "is_cuda", False):
        dev_id = getattr(v, "device_id", 0)
        return ("cuda", int(dev_id) if dev_id is not None and int(dev_id) >= 0 else 0)
    return ("cpu", 0)


def _var_device_label(v):
    kind, idx = _var_device_key(v)
    if kind == "cuda":
        return f"cuda:{idx}"
    return kind


def _check_searchsorted_dtype(sorted_var, values_var):
    dn = _jittor_dtype_name(sorted_var.dtype)
    if dn in ("bool", "complex64", "complex128"):
        is_cuda = bool(getattr(sorted_var, "is_cuda", False)) or bool(
            getattr(values_var, "is_cuda", False)
        )
        backend_name = "searchsorted_out_cuda" if is_cuda else "searchsorted_out_cpu"
        raise NotImplementedError(
            f'"{backend_name}" not implemented for {_torch_scalar_type_name(dn)!r}'
        )


def _validate_searchsorted_out(out, out_dtype, out_int32):
    if out is not None and _jittor_dtype_name(out.dtype) != out_dtype:
        raise RuntimeError(
            "torch.searchsorted(): output tensor's dtype is wrong, it can only be "
            "Int(int32) or Long(int64) depending on whether out_int32 flag is True, "
            f"but we got output tensor's dtype {_torch_scalar_type_name(out.dtype)} "
            f"and out_int32 flag is {bool(out_int32)}"
        )


def _finalize_searchsorted_out(ret, out):
    if out is None:
        return ret
    if getattr(out, "_is_meta", False):
        out.assign(ret)
        return out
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
        if not isinstance(side, str):
            raise TypeError(
                f"searchsorted(): side must be str or None, got {type(side).__name__}"
            )
        if side not in ("left", "right"):
            raise RuntimeError(
                f"torch.searchsorted(): side can only be 'left' or 'right' but got {side}"
            )
        if side == "left" and right:
            raise RuntimeError(
                "torch.searchsorted(): side and right can't be set to opposites, "
                "got side of left while right was True"
            )
        right = side == "right"
    if sorter is not None and not isinstance(sorter, Var):
        raise TypeError(
            f"searchsorted(): sorter must be a Tensor or None, got {type(sorter).__name__}"
        )
    if out is not None and not isinstance(out, Var):
        raise TypeError(
            f"searchsorted(): out must be a Tensor or None, got {type(out).__name__}"
        )
    out_dtype = "int32" if out_int32 else "int64"
    if out is not None:
        _validate_searchsorted_out(out, out_dtype, out_int32)

    is_meta = (
        (isinstance(sorted, Var) and getattr(sorted, "_is_meta", False))
        or (isinstance(values, Var) and getattr(values, "_is_meta", False))
        or (sorter is not None and getattr(sorter, "_is_meta", False))
        or (out is not None and getattr(out, "_is_meta", False))
    )
    if is_meta:
        import jittor as jt
        from jittor._core.var import _zeros_with_frontend, device_scope_like
        if isinstance(sorted, Var) and isinstance(values, Var):
            if _var_device_key(sorted) != _var_device_key(values):
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but got "
                    f"self is on {_var_device_label(values)}, different from other "
                    f"tensors on {_var_device_label(sorted)}"
                )
        if sorter is not None and isinstance(sorted, Var):
            if _var_device_key(sorter) != _var_device_key(sorted):
                raise RuntimeError(
                    "torch.searchsorted(): sorter and boundary tensors should have same device type, "
                    f"but got sorter tensor device type {_var_device_label(sorter)} "
                    f"and input value tensor device type {_var_device_label(sorted)}"
                )
            s_shape = [int(s) for s in sorted.shape]
            sorter_shape = [int(s) for s in sorter.shape]
            if sorter_shape != s_shape:
                raise RuntimeError(
                    "torch.searchsorted(): boundary and sorter must have the same size, "
                    f"but got boundary tensor {s_shape} and got sorter tensor {sorter_shape}"
                )
        if out is not None and isinstance(sorted, Var):
            if _var_device_key(out) != _var_device_key(sorted):
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but got "
                    f"sorted_sequence is on {_var_device_label(sorted)}, different from "
                    f"other tensors on {_var_device_label(out)}"
                )
        scalar_value = (not isinstance(values, Var) and np.isscalar(values)) or (
            isinstance(values, Var) and values.ndim == 0
        )
        orig_shape = () if scalar_value else tuple(int(s) for s in values.shape)
        if isinstance(sorted, Var) and sorted.ndim > 1:
            if (scalar_value or not isinstance(values, Var) or values.ndim != sorted.ndim
                    or tuple(int(s) for s in sorted.shape[:-1]) != tuple(int(s) for s in values.shape[:-1])):
                raise RuntimeError(
                    f"searchsorted(): sorted_sequence shape {tuple(sorted.shape)} and values shape {orig_shape} "
                    f"must have matching leading dimensions"
                )
        ref = values if isinstance(values, Var) else sorted
        with device_scope_like(ref, prefer_reference=True):
            ret = _zeros_with_frontend(ref, orig_shape, out_dtype)
        return _finalize_searchsorted_out(ret, out)

    if isinstance(sorted, Var):
        if isinstance(values, Var) and _var_device_key(sorted) != _var_device_key(values):
            raise RuntimeError(
                "Expected all tensors to be on the same device, but got "
                f"self is on {_var_device_label(values)}, different from other "
                f"tensors on {_var_device_label(sorted)}"
            )
        if sorter is not None and _var_device_key(sorter) != _var_device_key(sorted):
            raise RuntimeError(
                "torch.searchsorted(): sorter and boundary tensors should have same device type, "
                f"but got sorter tensor device type {_var_device_label(sorter)} "
                f"and input value tensor device type {_var_device_label(sorted)}"
            )
        if out is not None and _var_device_key(out) != _var_device_key(sorted):
            raise RuntimeError(
                "Expected all tensors to be on the same device, but got "
                f"sorted_sequence is on {_var_device_label(sorted)}, different from "
                f"other tensors on {_var_device_label(out)}"
            )

    already_probed = False
    if (sorter is None
            and isinstance(sorted, Var) and isinstance(values, Var)
            and sorted.ndim >= 1 and values.ndim >= 1
            and sorted.dtype == values.dtype):
        _check_searchsorted_dtype(sorted, values)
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
        raise RuntimeError(
            "torch.searchsorted(): boundaries tensor should have positive dimension, "
            "but got 0 dimension"
        )
    if sorter is not None:
        if _var_device_key(sorter) != _var_device_key(sorted):
            raise RuntimeError(
                "torch.searchsorted(): sorter and boundary tensors should have same device type, "
                f"but got sorter tensor device type {_var_device_label(sorter)} "
                f"and input value tensor device type {_var_device_label(sorted)}"
            )
        s_shape = [int(s) for s in sorted.shape]
        sorter_shape = [int(s) for s in sorter.shape]
        if sorter_shape != s_shape:
            raise RuntimeError(
                "torch.searchsorted(): boundary and sorter must have the same size, "
                f"but got boundary tensor {s_shape}and got sorter tensor {sorter_shape}"
            )
        if _jittor_dtype_name(sorter.dtype) != "int64":
            raise RuntimeError(
                "torch.searchsorted(): sorter must be a tensor of long dtype "
                f"but got dtype {_torch_scalar_type_name(sorter.dtype)}"
            )
    scalar_value = (not isinstance(values, Var) and np.isscalar(values)) or (
        isinstance(values, Var) and values.ndim == 0
    )
    if not isinstance(values, Var):
        sorted_dn = _jittor_dtype_name(sorted.dtype)
        if isinstance(values, (complex, np.complexfloating)):
            target_dn = "complex128" if sorted_dn in ("float64", "complex128") else "complex64"
        elif isinstance(values, (float, np.floating)):
            target_dn = sorted_dn if sorted_dn in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128") else "float32"
        elif isinstance(values, (int, np.integer)) and not isinstance(values, (bool, np.bool_)):
            if sorted_dn in ("float16", "bfloat16", "float32", "float64", "int64", "complex64", "complex128"):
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
    _check_searchsorted_dtype(sorted, values)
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
    if sorter is not None and slen > 0 and int(sorter.numel()) > 0:
        with device_scope_like(sorted, prefer_reference=True), jt.no_grad():
            oob = bool(((sorter < 0) | (sorter >= slen)).any().item())
            if oob:
                raise RuntimeError("torch.searchsorted(): sorter index out of range")
            if int(values.numel()) > 0:
                if sorted.ndim == 1:
                    sorted = sorted[sorter]
                else:
                    sorted = jt.gather(sorted, sorted.ndim - 1, sorter)
    if slen == 0 or int(values.numel()) == 0:
        from jittor._core.var import _zeros_with_frontend
        with device_scope_like(values, prefer_reference=True):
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
    with device_scope_like(sorted, prefer_reference=True), jt.no_grad():
        ret = jt.code(values.shape, out_dtype, [sorted, values],
            cpu_header=_searchsorted_header,
            cpu_src=_searchsorted_src,
            cuda_header=_searchsorted_header,
            cuda_src=_searchsorted_src)
    if scalar_value:
        ret = ret.reshape(())
    return _finalize_searchsorted_out(ret, out)
