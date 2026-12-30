"""Public reduction arguments follow the same contract on Tensor and torch."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("name", ["sum", "prod", "mean"])
@pytest.mark.parametrize("invalid", ["float64", "torch.float64", np.float64, np.dtype("float64")])
def test_invalid_dtype_leaves_output_untouched(name, invalid):
    x = torch.tensor([[2., 3.], [1., 4.]])
    out = torch.tensor([13., 17.], dtype=torch.float64)
    with pytest.raises(TypeError):
        getattr(torch, name)(x, dim=1, dtype=invalid, out=out)
    assert out.tolist() == [13., 17.]
    with pytest.raises(TypeError):
        getattr(x, name)(dim=1, dtype=invalid)


@pytest.mark.parametrize("name", ["sum", "prod", "mean"])
def test_first_argument_after_input_is_a_dimension(name):
    x = torch.tensor([2., 3.])
    for op, args in ((getattr(torch, name), (x,)), (getattr(x, name), ())):
        with pytest.raises(TypeError):
            op(*args, torch.float64)
        with pytest.raises(TypeError):
            op(*args, float)
        with pytest.raises(RuntimeError):
            op(*args, "float64")


@pytest.mark.parametrize("name,value", [("sum", 5.), ("prod", 6.), ("mean", 2.5)])
def test_reduction_dtype_is_validated_before_out_cast(name, value):
    x = torch.tensor([2, 3], dtype=torch.int32)
    out = torch.tensor(11., dtype=torch.float64)
    op = getattr(torch, name)
    with pytest.raises(RuntimeError):
        op(x, 0, dtype=torch.float32, out=out)
    assert out.item() == 11.
    assert op(x, 0, dtype=float, out=out) is out
    assert out.item() == value
    assert getattr(x, name)(0, dtype=float).dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64, torch.bool])
def test_integral_mean_requires_an_explicit_compute_dtype(dtype):
    x = torch.tensor([1, 0], dtype=dtype)
    out = torch.tensor(13., dtype=torch.float64)
    with pytest.raises(RuntimeError):
        x.mean()
    with pytest.raises(RuntimeError):
        torch.mean(x, out=out)
    assert out.item() == 13.
    assert torch.mean(x, dtype=torch.float64, out=out) is out
    assert out.item() == 0.5
    assert x.sum().dtype == x.prod().dtype == torch.int64


def test_mean_cannot_store_a_fraction_in_an_integral_output():
    x = torch.tensor([2., 3.])
    out = torch.tensor(13)
    with pytest.raises(RuntimeError):
        torch.mean(x, out=out)
    assert out.item() == 13
