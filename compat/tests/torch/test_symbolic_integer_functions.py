"""Torch shape helpers keep the shard symbol available to fake operators."""

import pickle

import pytest
import torch


def test_integer_shape_arithmetic():
    from torch.utils._sympy.functions import (
        CeilToInt, CleanDiv, FloorDiv, FloorToInt, Mod, ModularIndexing, RoundToInt, TruncToInt,
    )

    assert torch.utils._sympy.functions.FloorDiv is FloorDiv
    assert pickle.loads(pickle.dumps(FloorDiv)) is FloorDiv
    assert FloorDiv(-7, 3) == -3
    assert CleanDiv(12, 4) == 3
    assert Mod(17, 5) == 2
    assert ModularIndexing(23, 3, 4) == 3
    assert (CeilToInt(-1.25), FloorToInt(-1.25), TruncToInt(-1.25)) == (-1, -2, -1)
    assert (RoundToInt(2.5), RoundToInt(3.5)) == (2, 4)
    with pytest.raises(ZeroDivisionError):
        FloorDiv(1, 0)


def test_floor_div_preserves_symbol_and_factor_until_substitution():
    sympy = pytest.importorskip("sympy")
    from torch.utils._sympy.functions import FloorDiv, ModularIndexing

    size = sympy.Symbol("sequence", integer=True, positive=True)
    local = FloorDiv(size, 4)
    assert isinstance(local, FloorDiv)
    assert local.is_integer and local.args == (size, 4)
    assert (local.base, local.divisor) == local.args
    assert pickle.loads(pickle.dumps(local)) == local
    assert local.subs(size, 15) == 3
    assert FloorDiv(size, 1) == size
    assert ModularIndexing(size, 2, 4).subs(size, 19) == 1
    with pytest.raises(ZeroDivisionError):
        FloorDiv(size, 0)


def test_mod_and_floordiv_torch_symbolic_contracts():
    from torch.utils._sympy.functions import FloorDiv, Mod, ModularIndexing

    assert Mod(0, 5) == 0
    assert Mod(17, 1) == 0
    assert FloorDiv(0, 5) == 0
    with pytest.raises(AssertionError):
        Mod(-7, 3)
    with pytest.raises(AssertionError):
        Mod(7, -3)
    with pytest.raises(ZeroDivisionError):
        FloorDiv(1, 0.0)
    with pytest.raises(ZeroDivisionError):
        Mod(1, 0)

    sympy = pytest.importorskip("sympy")
    pos = sympy.Symbol("n", integer=True, positive=True)
    assert Mod(pos, 1) == 0
    assert Mod(pos, 4).is_nonnegative is True
    assert FloorDiv(pos, 4).is_nonnegative is True
    assert ModularIndexing(pos, 2, 1) == 0
    assert ModularIndexing(pos, 2, 4).is_nonnegative is True
    assert Mod(4 * pos, 4) == 0
    assert Mod(pos, pos) == 0
    assert FloorDiv(4 * pos, 4) == pos
    assert FloorDiv(pos, pos) == 1
    assert ModularIndexing(8 * pos + 1, 2, 4) == 0
    with pytest.raises(ZeroDivisionError):
        FloorDiv(pos, sympy.Float(0))
    with pytest.raises(ZeroDivisionError):
        Mod(pos, sympy.Float(0))


def test_polynomial_error_during_gcd_simplification_is_recorded(monkeypatch):
    import types
    from jittor.compat import diagnostics
    from jittor.compat.torch import _sympy_functions

    class _FakePolynomialError(Exception):
        pass

    class _FakeInteger:
        pass

    class _FakeAdd:
        pass

    class _FakeExpr:
        is_Integer = False
        is_integer = True
        is_zero = False

    def _raise_poly_error(*_args, **_kwargs):
        raise _FakePolynomialError("non-polynomial operand")

    fake_sympy = types.SimpleNamespace(
        PolynomialError=_FakePolynomialError,
        Integer=_FakeInteger,
        Add=_FakeAdd,
        gcd=_raise_poly_error,
    )
    monkeypatch.setattr(_sympy_functions, "sympy", fake_sympy)
    diagnostics.clear()
    base, divisor, modulus = _FakeExpr(), _FakeExpr(), _FakeExpr()
    assert _sympy_functions.FloorDiv.eval(base, divisor) is None
    assert _sympy_functions.ModularIndexing.eval(base, divisor, modulus) is None
    labels = [record.what for record in diagnostics.records("sympy.gcd")]
    assert "simplify FloorDiv via sympy.gcd" in labels
    assert "simplify ModularIndexing via sympy.gcd" in labels
