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


def real(input):
    return input.real if isinstance(input, _real_imag_types()) else input


def imag(input):
    from . import (
        jt,
    )
    return input.imag if isinstance(input, _real_imag_types()) else jt.zeros_like(input)


def conj(input):
    from . import (
        jt,
    )
    return input.conj() if isinstance(input, (jt.nn.ComplexNumber, jt.Var)) else input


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
