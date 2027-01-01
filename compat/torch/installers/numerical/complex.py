"""Torch numerical complex operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

def complex(real, imag, **kwargs):
    """Construct a native complex tensor from real and imaginary parts."""
    from . import (
        jt,
    )
    return jt.nn.view_as_complex(jt.stack([real, imag], dim=-1))


def view_as_complex(input):
    """Interpret the trailing size-two dimension as a complex tensor."""
    from . import (
        jt,
    )
    return jt.nn.view_as_complex(input)


def view_as_real(input):
    """Expose native complex values as a trailing size-two real dimension."""
    from . import (
        jt,
    )
    if isinstance(input, jt.Var):
        if _tensor_is_conj(input):
            raise RuntimeError(
                "view_as_real doesn't work on unresolved conjugated tensors.  "
                "To resolve the conjugate tensor so you can view it as real, use "
                "self.resolve_conj(); however, be warned that the resulting tensor "
                "will NOT alias the original."
            )
        if input._has_conj_in_view():
            input._refresh_conj_if_stale()
    return jt.nn.view_as_real(input)


def _is_complex_value(value):
    from . import (
        jt,
    )
    complex_type = jt.nn.ComplexNumber
    return isinstance(value, complex_type) or (
        isinstance(value, jt.Var) and "complex" in _jittor_dtype_name(value.dtype)
    )


def is_complex(input):
    from . import (
        _is_complex_value,
    )
    return _is_complex_value(input)


def _real_imag_types():
    # jittor-core-gaps.md §3.4: a BatchedVar (native jt.vmap's wrapper,
    # python/jittor/vmap.py) is neither a ComplexNumber nor a jt.Var, so it
    # fell through to the "not complex" branch below -- `real(bv)` silently
    # returned `bv` itself unchanged (mislabeled as "the real part") and
    # `imag(bv)` silently returned an all-zero result even for a genuinely
    # complex bv. BatchedVar.real/.imag already delegate correctly
    # (vmap.py's _apply_real/_apply_imag); this was purely a recognition
    # gap in this compat alias, not a missing native batching rule.
    from . import jt
    from jittor.vmap import BatchedVar
    return (jt.nn.ComplexNumber, jt.Var, BatchedVar)


def _tensor_real_get(self):
    from . import jt
    if "complex" in _jittor_dtype_name(self.dtype):
        if self._has_conj_in_view():
            self._refresh_conj_if_stale()
        return jt.nn.view_as_real(self)[..., 0]
    return self


def _tensor_real_set(self, value):
    if "complex" in _jittor_dtype_name(self.dtype):
        _tensor_real_get(self).copy_(value)
        return
    self.copy_(value)


def _tensor_imag_get(self):
    from . import jt
    if "complex" in _jittor_dtype_name(self.dtype):
        if self._has_conj_in_view():
            self._refresh_conj_if_stale()
        return jt.nn.view_as_real(self)[..., 1]
    return jt.zeros_like(self)


def _tensor_imag_set(self, value):
    if "complex" in _jittor_dtype_name(self.dtype):
        _tensor_imag_get(self).copy_(value)
        return
    raise RuntimeError("imag is not implemented for tensors with non-complex dtypes.")


def _tensor_is_conj(self):
    if "complex" not in _jittor_dtype_name(self.dtype):
        return False
    return bool(self._is_conj_view())


def is_conj(input):
    from . import jt
    from jittor.vmap import BatchedVar
    if isinstance(input, BatchedVar):
        return is_conj(input.value)
    if isinstance(input, jt.Var):
        return _tensor_is_conj(input)
    fn = getattr(input, "is_conj", None)
    return bool(fn()) if callable(fn) else False


def _tensor_is_neg(self):
    return bool(self._is_neg_view())


def is_neg(input):
    from . import jt
    from jittor.vmap import BatchedVar
    if isinstance(input, BatchedVar):
        return is_neg(input.value)
    if isinstance(input, jt.Var):
        return _tensor_is_neg(input)
    fn = getattr(input, "is_neg", None)
    return bool(fn()) if callable(fn) else False


def _tensor_conj(self):
    if "complex" not in _jittor_dtype_name(self.dtype):
        return self
    return self._conj_view()


def resolve_conj(input):
    """Materialize a conjugated tensor if its conjugate bit is set, else return input."""
    from . import jt
    from jittor.vmap import BatchedVar
    if isinstance(input, BatchedVar):
        inner = resolve_conj(input.value)
        return input if inner is input.value else BatchedVar(inner, input.level)
    if isinstance(input, jt.Var) and _tensor_is_conj(input):
        input._refresh_conj_if_stale()
        return input.clone()
    return input


def resolve_neg(input):
    """Materialize a negated tensor if its negative bit is set, else return input."""
    from . import jt
    from jittor.vmap import BatchedVar
    if isinstance(input, BatchedVar):
        inner = resolve_neg(input.value)
        return input if inner is input.value else BatchedVar(inner, input.level)
    if isinstance(input, jt.Var) and _tensor_is_neg(input):
        input._refresh_conj_if_stale()
        return input.clone()
    return input


def real(input):
    return input.real if isinstance(input, _real_imag_types()) else input


def imag(input):
    from . import (
        jt,
    )
    return input.imag if isinstance(input, _real_imag_types()) else jt.zeros_like(input)


def conj(input):
    return input.conj() if isinstance(input, _real_imag_types()) else input


def angle(input):
    from . import (
        jt,
    )
    return input.angle() if isinstance(input, (jt.nn.ComplexNumber, jt.Var)) else jt.zeros_like(input)


_CE_UNARY_COMPLEX = None
_CE_COMPLEX_PROBED = False


def abs(input):
    global _CE_UNARY_COMPLEX, _CE_COMPLEX_PROBED
    from . import (
        _native_abs,
        jt,
    )
    if isinstance(input, jt.nn.ComplexNumber):
        return input.abs()
    if _jittor_dtype_name(input.dtype) == "bool" and getattr(input.device, "type", "cpu") == "cpu":
        raise NotImplementedError("abs_cpu is not implemented for Bool")
    if not _CE_COMPLEX_PROBED:
        _CE_UNARY_COMPLEX = getattr(jt.core, "_cuda_eager_unary", None)
        _CE_COMPLEX_PROBED = True
    if _CE_UNARY_COMPLEX is not None:
        res = _CE_UNARY_COMPLEX(input, 9)
        if res is not None:
            return res
    return _native_abs(input)


def polar(abs, angle, **kwargs):
    """Construct a native complex tensor from magnitude and phase."""
    from . import (
        jt,
    )
    return jt.nn.polar(abs, angle)
