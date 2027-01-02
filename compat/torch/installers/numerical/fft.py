"""Torch FFT argument binding and output handling around native FFT kernels."""
from functools import partial
import math
import operator
import warnings

import jittor as jt
from jittor._core.dtypes import dtype_name

from ...dtype_metadata import _torch_scalar_type_name
from ...types import _dtype_arg
from ..core import (
    _check_out_autograd,
    _write_deferred_grad_out,
    _write_tensor_out,
    get_default_dtype,
)


def _index(value):
    if isinstance(value, jt.Var):
        if value.ndim != 0 or not dtype_name(value.dtype).startswith(("int", "uint")):
            raise TypeError
        return int(value.item())
    if isinstance(value, bool):
        raise TypeError
    return operator.index(value)


def _integers(name, arg, value, *, sequence=False):
    try:
        if sequence:
            items = value if isinstance(value, (tuple, list)) else (value,)
            return tuple(_index(item) for item in items)
        return _index(value)
    except TypeError:
        kind = "tuple of ints" if sequence else "int"
        actual = "Tensor" if isinstance(value, jt.Var) else type(value).__name__
        position = " (position 1)" if name.endswith("freq") else ""
        raise TypeError(
            f"fft_{name}(): argument '{arg}'{position} must be {kind}, not {actual}"
        ) from None


def _fft_out_op_name(name, input=None):
    if name in ("fftfreq", "rfftfreq"):
        return f"aten::fft_{name}"
    family = name.rstrip("2n")
    if family in ("irfft", "hfft"):
        return "_fft_c2r"
    if family == "rfft":
        return "_fft_r2c"
    if name == "fft" and input is not None and not dtype_name(input.dtype).startswith("complex"):
        return "_fft_r2c"
    return "_fft_c2c"


def _write_out(op_name, out, result, *inputs):
    old = tuple(out.shape) if out.numel() else None
    _write_tensor_out(out, result, op_name, inputs=inputs)
    if old is not None and old != tuple(result.shape):
        warnings.warn(
            f"An output with one or more elements was resized since it had shape {list(old)}, "
            f"which does not match the required output shape {list(result.shape)}.",
            UserWarning, stacklevel=3,
        )
    return out


def _check_out(name, out):
    if not isinstance(out, jt.Var):
        raise TypeError(f"fft_{name}(): argument 'out' must be Tensor, not {type(out).__name__}")


def _frequency(name, n, d=1.0, *, out=None, dtype=None, requires_grad=False):
    n = _integers(name, "n", n)
    if requires_grad is not None and type(requires_grad) is not bool:
        raise TypeError(
            f"fft_{name}(): argument 'requires_grad' must be bool, not {type(requires_grad).__name__}"
        )
    dt = _dtype_arg(dtype, "fft_" + name) if dtype is not None else None
    if out is not None:
        _check_out(name, out)
        _check_out_autograd(_fft_out_op_name(name), out)
        if dt is not None and dt != dtype_name(out.dtype):
            raise RuntimeError("dtype does not match dtype of out parameter")
        dt = dtype_name(out.dtype)
    if dt is None:
        dt = dtype_name(get_default_dtype())
    if not dt.startswith(("float", "bfloat", "complex")):
        raise RuntimeError(f"{name} requires a floating point or complex dtype")
    # ATen divides signed lengths towards zero when counting the one-sided bins.
    count = n if name == "fftfreq" else 1 + (n // 2 if n >= 0 else -((-n) // 2))
    if count < 0:
        raise RuntimeError(f"Trying to create tensor with negative dimension {count}: [{count}]")
    bins = jt.arange(count, dtype="int64")
    if dt.startswith("complex"):
        raise NotImplementedError(
            f'"arange_{bins.device.type}" not implemented for \'{_torch_scalar_type_name(dt)}\''
        )
    if name == "fftfreq":
        bins = jt.where(bins < (n + 1) // 2, bins, bins - n)
    denominator = n * float(d)
    scale = 1.0 / denominator if denominator else math.copysign(math.inf, denominator)
    result = (bins.cast(dt) * jt.array(scale, dtype=dt)).stop_grad()
    if out is not None:
        result = _write_out(_fft_out_op_name(name), out, result)
    if requires_grad:
        result.requires_grad_(True)
    return result


def _check_dims(rank, dims):
    for axis in dims:
        if not -rank <= axis < rank:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], "
                f"but got {axis})"
            )
    if len(dims) > 1 and len({axis % rank for axis in dims}) != len(dims):
        raise RuntimeError("FFT dims must be unique")


def _transform(name, native):
    family = name.rstrip("2n")
    real_output = family in ("irfft", "hfft")
    # Hermitian transforms are conjugate real transforms with reversed scaling.
    kernel_family = {"hfft": "irfft", "ihfft": "rfft"}.get(family, family)
    kernel = getattr(native, kernel_family + name[len(family):])

    def apply(input, size, dim, norm, out):
        if norm not in (None, "backward", "forward", "ortho"):
            raise RuntimeError(f'Invalid normalization mode: "{norm}"')
        deferred_conj = (
            name in ("ifft", "ihfft")
            and not dtype_name(input.dtype).startswith("complex")
        )
        op_name = _fft_out_op_name(name, input)
        if out is not None:
            _check_out(name, out)
            if not deferred_conj:
                _check_out_autograd(op_name, out, inputs=(input,))
            dt = dtype_name(out.dtype)
            if not dt.startswith(("float", "bfloat") if real_output else "complex"):
                label = "floating point" if real_output else "complex"
                op = name.replace("2", "n")
                if op == "ifftn":
                    op = "fftn"
                raise RuntimeError(
                    f"{op} expects a {label} output tensor, but got {_torch_scalar_type_name(dt)}"
                )
        if family in ("hfft", "ihfft"):
            norm = {None: "forward", "backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]

        def _compute():
            value = input.conj().resolve_conj() if family == "hfft" else input
            res = kernel(value, size, dim, norm)
            # Native zero padding can introduce a grad-tracked temporary. Only the
            # signal can require gradients in Torch, including when out= is given.
            if size is not None and not input.requires_grad and res.requires_grad:
                res = res.detach()
            if family == "ihfft":
                res = res.conj().resolve_conj()
            return res

        if out is None:
            return _compute()
        if deferred_conj:
            return _write_deferred_grad_out(
                "conj_physical", out, _compute, inputs=(input,), exact_dtype=False
            )
        return _write_out(op_name, out, _compute(), input)

    if name == family:
        def transform(input, n=None, dim=-1, norm=None, *, out=None):
            if n is not None:
                n = _integers(name, "n", n)
                if n <= 0:
                    raise RuntimeError(f"Invalid number of data points ({n}) specified")
            dim = _integers(name, "dim", dim)
            _check_dims(input.ndim, (dim,))
            return apply(input, n, dim, norm, out)
    else:
        default_dim = (-2, -1) if name.endswith("2") else None

        def transform(input, s=None, dim=default_dim, norm=None, *, out=None):
            if s is not None:
                s = _integers(name, "s", s, sequence=True)
            if dim is None and default_dim is None:
                count = input.ndim if s is None else len(s)
                if count > input.ndim:
                    raise RuntimeError("Got shape with too many dimensions")
                dim = tuple(range(input.ndim - count, input.ndim))
            else:
                dim = _integers(name, "dim", dim, sequence=True)
            if s is not None and len(s) != len(dim):
                raise RuntimeError("When given, dim and shape arguments must have the same length")
            _check_dims(input.ndim, dim)
            if not dim and family not in ("fft", "ifft"):
                raise RuntimeError(f"{family}n must transform at least one axis")
            return apply(input, s, dim, norm, out)

    return transform


def fft_delegate(name, native):
    if name in ("fftfreq", "rfftfreq"):
        return partial(_frequency, name)
    if name in ("fftshift", "ifftshift"):
        return getattr(native, name)
    return _transform(name, native)
