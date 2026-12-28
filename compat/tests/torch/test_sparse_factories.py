"""Legacy COO constructors and value type identity."""
import importlib
import pickle

import pytest
import torch


@pytest.mark.parametrize("name, dtype", [
    ("HalfTensor", torch.float16),
    ("DoubleTensor", torch.float64),
])
def test_sparse_factories(name, dtype):
    make = getattr(torch.sparse, name)
    assert getattr(importlib.import_module("torch.sparse"), name) is make
    assert pickle.loads(pickle.dumps(make)) is make
    indices = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    values = torch.tensor([1.5, -2.0], dtype=dtype)
    matrix = make(indices, values, torch.Size([2, 3]))
    assert matrix.is_sparse and matrix.dtype == dtype
    assert tuple(matrix.shape) == (2, 3)
    assert matrix._nnz() == 2
    assert matrix.to_dense().tolist() == [[0., 1.5, 0.], [0., 0., -2.]]
    assert isinstance(matrix, make)
    assert not isinstance(values, make)
    empty = make(2, 3)
    assert empty.is_sparse and empty.dtype == dtype
    assert tuple(empty.shape) == (2, 3) and empty._nnz() == 0
    assert tuple(make(indices, values).shape) == (2, 3)


@pytest.mark.parametrize("name", ["HalfTensor", "DoubleTensor"])
def test_explicit_sparse_values_preserve_precision(name):
    index = torch.tensor([[0], [0]], dtype=torch.int64)
    value = torch.tensor([1.0000000001], dtype=torch.float64)
    result = getattr(torch.sparse, name)(index, value, (1, 1))
    assert isinstance(result, torch.sparse.DoubleTensor)
    assert not isinstance(result, torch.sparse.HalfTensor)
    assert result.dtype == value.dtype
    assert result.to_dense().item() == value.item()


@pytest.mark.parametrize("name", ["HalfTensor", "DoubleTensor"])
def test_sparse_size_signature(name):
    make = getattr(torch.sparse, name)
    assert tuple(make().shape) == (0,)
    assert tuple(make(torch.Size([2, 3])).shape) == (2, 3)
    with pytest.raises(TypeError):
        make((2, 3))
    with pytest.raises(TypeError):
        make(2, 3, dtype=torch.float32)


@pytest.mark.parametrize("name", ["HalfTensor", "DoubleTensor"])
def test_sparse_constructor_keywords(name):
    make = getattr(torch.sparse, name)
    index = torch.tensor([[0], [0]], dtype=torch.int64)
    values = torch.tensor([2.0])
    assert tuple(make(size=(1, 2), device="cpu").shape) == (1, 2)
    result = make(indices=index, values=values, size=(1, 2))
    assert result.dtype == values.dtype
    assert result.to_dense().tolist() == [[2., 0.]]
    assert tuple(make(index, values=values).shape) == (1, 1)
    with pytest.raises(TypeError):
        make(index, values, (1, 2), size=(1, 2))
    with pytest.raises(TypeError):
        make(index, values, requires_grad=True)
    with pytest.raises(TypeError):
        make(2, 3, unknown=True)
    with pytest.raises(TypeError):
        make([[0], [0]], [2.])
    with pytest.raises(RuntimeError):
        make(2, -1)
    with pytest.raises(RuntimeError):
        make(2, 3, device="cuda")
