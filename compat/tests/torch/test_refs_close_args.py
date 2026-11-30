"""The official vLLM fp8_allclose helper relies on these real checks."""
import importlib

import pytest
import torch


def _check(a, b, rtol=1e-5, atol=1e-8):
    module = importlib.import_module("torch._refs")
    assert module is torch._refs
    return module._check_close_args("torch.allclose", a, b, rtol, atol)


def test_same_dtype_nonnegative_tolerances():
    a = torch.ones(2, dtype=torch.float32, device="cpu")
    assert _check(a, a) is None
    assert _check(a, a, 0., 0.) is None


def test_different_dtype_is_value_error():
    a = torch.ones(2, dtype=torch.float32, device="cpu")
    b = torch.ones(2, dtype=torch.float64, device="cpu")
    with pytest.raises(ValueError, match="different dtypes"):
        _check(a, b)


@pytest.mark.parametrize("rtol,atol,name", [(-1., 0., "rtol"), (0., -1., "atol"),
                                           (float("nan"), 0., "rtol")])
def test_invalid_tolerance_is_runtime_error(rtol, atol, name):
    a = torch.ones(2, dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError, match=name + " must be greater than or equal to zero"):
        _check(a, a, rtol, atol)


def test_unknown_reference_api_is_not_fabricated():
    module = importlib.import_module("torch._refs")
    with pytest.raises(AttributeError):
        module.this_is_not_a_reference_api()
