"""Torch Tensor mutation, public dtype arguments and wide unsigned promotion."""
import operator

import jittor as jt
import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    with jt.flag_scope(backend_fallback="error", use_cuda=int(request.param == "cuda")):
        yield request.param


def test_requires_grad_strict_bool(device):
    x = torch.tensor([1.0], device=device)
    assert x.device.type == device
    for value in (1, 0, "yes", [], None, torch.tensor([True], device=device)):
        with pytest.raises(RuntimeError, match="requires_grad must be a bool"):
            x.requires_grad = value
        with pytest.raises(TypeError, match="must be bool, not " + type(value).__name__):
            x.requires_grad_(value)
        assert x.requires_grad is False
    x.requires_grad = True
    assert x.requires_grad is True
    x.requires_grad = False
    assert x.requires_grad is False
    assert x.requires_grad_() is x and x.requires_grad
    assert x.requires_grad_(False) is x and not x.requires_grad
    assert x.requires_grad_(True) is x and x.requires_grad
    old_graph = (x * 3).sum()
    x.requires_grad_(requires_grad=False)
    x.requires_grad_(requires_grad=True)
    old_graph.backward()
    assert x.grad.tolist() == [3.0]
    integer = torch.tensor([1, 2], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="only Tensors of floating point and complex dtype"):
        integer.requires_grad = True


def test_data_rejects_non_tensor_without_mutating_storage(device):
    x = torch.tensor([1.0, 2.0], device=device)
    before = x.data_ptr()
    for value, name in ((5.0, "float"), ([5.0, 6.0], "list"),
                        (np.array([5.0, 6.0], dtype=np.float32), "numpy.ndarray"),
                        (None, "NoneType")):
        with pytest.raises(TypeError, match="Variable data has to be a tensor, but got " + name):
            x.data = value
    with pytest.raises(RuntimeError, match="Deleting tensor data is not allowed. Delete tensor instead!"):
        del x.data
    assert x.data_ptr() == before and x.tolist() == [1.0, 2.0]
    assert x.dtype is torch.float32 and x.device.type == device
    x.data = torch.tensor([5, 6], device=device)
    assert x.dtype is torch.int64 and x.tolist() == [5, 6]
    param = torch.nn.Parameter(torch.tensor([[3.0]], device=device))
    x.data = param
    assert x.shape == (1, 1) and x.dtype is torch.float32
    assert x.data_ptr() == param.data_ptr() and x.tolist() == [[3.0]]
    assert not x.requires_grad and param.requires_grad


def test_public_dtype_arguments(device):
    x = torch.tensor([1.0], device=device)
    for bad in ("float32", "float64", "int32", 123, 1.5, x, None):
        for fn in (torch.promote_types, torch.can_cast):
            with pytest.raises(TypeError, match="position 1.*must be torch.dtype"):
                fn(bad, torch.float32)
            with pytest.raises(TypeError, match="position 2.*must be torch.dtype"):
                fn(torch.float32, bad)
        for fn in (torch.finfo, torch.iinfo):
            with pytest.raises(TypeError, match="must be torch.dtype"):
                fn(bad)
    for bad in ("float32", "bogus", torch.float32, float, None, [1]):
        for args in ((x, bad), (bad, x)):
            with pytest.raises(TypeError, match="invalid combination of arguments"):
                torch.result_type(*args)
    assert torch.result_type(x, torch.tensor([1], device=device)) is torch.float32
    assert torch.result_type(x, 1.5) is torch.float32
    assert torch.result_type(2, 1.5) is torch.float32


def test_dtype_and_range_controls():
    assert torch.promote_types(torch.float32, torch.float64) is torch.float64
    assert torch.promote_types(torch.float32, int) is torch.float32
    assert torch.promote_types(float, bool) is torch.float64
    assert torch.promote_types(int, complex) is torch.complex128
    assert torch.can_cast(torch.float32, torch.float64)
    assert not torch.can_cast(torch.float32, int)
    assert torch.finfo().bits == torch.finfo(torch.get_default_dtype()).bits
    assert torch.finfo(torch.float32).bits == 32
    assert torch.finfo(torch.complex64).bits == 32
    assert torch.finfo(complex).bits == torch.finfo(float).bits == 64
    assert torch.finfo(torch.float8_e4m3fn).bits == 8
    assert torch.iinfo(torch.int32).max == 2147483647
    assert torch.iinfo(int).bits == torch.iinfo(torch.uint64).bits == 64
    for dtype in (torch.int32, torch.uint16, torch.bool):
        with pytest.raises(TypeError, match="requires a floating point input type"):
            torch.finfo(dtype)
    for dtype in (torch.float32, torch.complex128):
        with pytest.raises(TypeError, match="requires an integer input type"):
            torch.iinfo(dtype)
    with pytest.raises(TypeError, match="torch.bool is not supported"):
        torch.iinfo(torch.bool)


@pytest.mark.parametrize("method,args", [
    ("new_ones", (2,)), ("new_zeros", (2,)), ("new_full", ((2,), 1)),
    ("new_empty", (2,)), ("new_tensor", ([1.5],)),
])
def test_new_dtype(device, method, args):
    x = torch.tensor([1.0], device=device, dtype=torch.float64)
    factory = getattr(x, method)
    for invalid in ("int32", "float32", 123, x):
        with pytest.raises(TypeError, match=method + ".*'dtype' must be torch.dtype"):
            factory(*args, dtype=invalid)
    for dtype, expected in ((None, x.dtype), (torch.float32, torch.float32), (int, torch.int64)):
        out = factory(*args, dtype=dtype)
        assert out.dtype is expected and out.device.type == device


_WIDE = (torch.uint16, torch.uint32, torch.uint64)
_FLOAT = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_OTHER = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
          torch.complex64, torch.complex128)


@pytest.mark.parametrize("wide", _WIDE)
def test_wide_unsigned_promotion_matrix(device, wide):
    for peer in _WIDE + _FLOAT + _OTHER:
        expected = peer if peer in _FLOAT or peer is wide else None
        for left, right in ((wide, peer), (peer, wide)):
            if expected is None:
                with pytest.raises(RuntimeError, match="Promotion for uint16, uint32, uint64"):
                    torch.promote_types(left, right)
            else:
                assert torch.promote_types(left, right) is expected
            for value in (1, [1]):
                a = torch.tensor(value, dtype=left, device=device)
                b = torch.tensor(value, dtype=right, device=device)
                assert a.device.type == b.device.type == device
                if expected is None:
                    with pytest.raises(RuntimeError, match="Promotion for uint16, uint32, uint64"):
                        torch.result_type(a, b)
                else:
                    assert torch.result_type(a, b) is expected
    assert torch.can_cast(wide, torch.int8)
    scalar = torch.tensor(1, dtype=wide, device=device)
    narrow = torch.tensor([1], dtype=torch.int8, device=device)
    assert torch.result_type(scalar, narrow) is torch.int8
    assert torch.result_type(narrow, scalar) is torch.int8
    vector = torch.tensor([1], dtype=wide, device=device)
    assert torch.result_type(vector, torch.tensor(1j, device=device)) is torch.complex64


@pytest.mark.parametrize("left,right,a,b,names", [
    (torch.uint16, torch.int8, 200, 100, "UInt16 and Char"),
    (torch.uint32, torch.int64, 7, 2, "UInt32 and Long"),
    (torch.uint64, torch.int64, 4, 5, "UInt64 and Long"),
])
def test_wide_unsigned_binary_rejects_mixed_integers(device, left, right, a, b, names):
    x = torch.tensor([a], dtype=left, device=device)
    y = torch.tensor([b], dtype=right, device=device)
    for op in (operator.add, operator.mul, operator.truediv, torch.add, torch.mul, torch.div,
               torch.Tensor.add, torch.Tensor.mul, torch.Tensor.div):
        with pytest.raises(RuntimeError, match="attempted to promote " + names):
            op(x, y)
    for rounding in ("floor", "trunc"):
        with pytest.raises(RuntimeError, match="attempted to promote " + names):
            torch.div(x, y, rounding_mode=rounding)


def test_wide_unsigned_binary_controls(device):
    x = torch.tensor([200], dtype=torch.uint16, device=device)
    out = x + torch.tensor([1.5], dtype=torch.float32, device=device)
    assert out.device.type == device and out.dtype is torch.float32
    assert out.tolist() == [201.5]
    divisor = torch.tensor([2.0], dtype=torch.float32, device=device)
    assert x.add(divisor).tolist() == [202.0]
    assert x.div(divisor).tolist() == [100.0]
    values = torch.tensor([7], dtype=torch.uint32, device=device)
    assert torch.result_type(values, 2) is torch.uint32
    # PyTorch 2.11 only implements the UInt32 multiplication kernel on CPU.
    if device == "cpu":
        out = values * 2
        assert out.dtype is torch.uint32 and out.tolist() == [14]
