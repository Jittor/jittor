"""Cumulative operations validate dtype before modifying the supplied output."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("invalid", ["float64", "torch.float64", np.float64, np.dtype("float64"), object()])
def test_scan_rejects_non_torch_dtype_without_changing_out(op, invalid):
    x = torch.tensor([2, 3], dtype=torch.int32)
    out = torch.tensor([13., 17.], dtype=torch.float64)
    with pytest.raises(TypeError):
        getattr(torch, op)(x, 0, dtype=invalid, out=out)
    assert out.tolist() == [13., 17.]
    with pytest.raises(TypeError):
        getattr(x, op)(0, dtype=invalid)


@pytest.mark.parametrize("op,expected", [("cumsum", [2., 5.]), ("cumprod", [2., 6.])])
def test_scan_normalizes_scalar_types_before_out_validation(op, expected):
    x = torch.tensor([2, 3], dtype=torch.int32)
    out = torch.tensor([13., 17.], dtype=torch.float64)
    call = getattr(torch, op)
    with pytest.raises(RuntimeError):
        call(x, 0, dtype=torch.float32, out=out)
    assert out.tolist() == [13., 17.]
    assert call(x, 0, dtype=float, out=out) is out
    assert out.tolist() == expected
    assert call(x, 0).dtype == torch.int64
    assert getattr(x, op)(0, dtype=float).dtype == torch.float64
    assert getattr(x, op)(0, dtype=int).dtype == torch.int64


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("dtype", [bool, torch.bool])
def test_cpu_scan_rejects_explicit_boolean_accumulation(op, dtype):
    x = torch.tensor([1, 0], device="cpu")
    out = torch.zeros(2, dtype=torch.bool, device="cpu")
    call = getattr(torch, op)
    with pytest.raises(NotImplementedError):
        call(x, 0, dtype=dtype)
    with pytest.raises(NotImplementedError):
        getattr(x, op)(0, dtype=dtype)
    with pytest.raises(NotImplementedError):
        call(x, 0, out=out)
    assert out.tolist() == [False, False]
    with pytest.raises(RuntimeError):
        call(x, 0, dtype=torch.float32, out=out)


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 0)])
def test_cpu_scan_accepts_boolean_scalar_and_empty_outputs(op, shape):
    x = torch.ones(shape, device="cpu")
    out = torch.zeros(shape, device="cpu", dtype=torch.bool)
    call = getattr(torch, op)
    result = call(x, 0, dtype=torch.bool)
    assert call(x, 0, out=out) is out
    for value in (result, out):
        assert value.dtype == torch.bool
        assert tuple(value.shape) == shape
        assert value.tolist() == x.bool().tolist()
