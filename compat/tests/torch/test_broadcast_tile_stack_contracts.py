"""Regression tests for broadcast_to, broadcast_tensors, broadcast_shapes, tile/repeat, and stack/hstack/vstack contracts."""
import pytest
import torch


def test_broadcast_to_function_and_method_signatures():
    x = torch.ones(1, 3)

    assert x.broadcast_to(2, 3).shape == torch.Size([2, 3])
    assert x.broadcast_to((2, 3)).shape == torch.Size([2, 3])
    assert x.broadcast_to(size=(2, 3)).shape == torch.Size([2, 3])
    assert torch.broadcast_to(x, (2, 3)).shape == torch.Size([2, 3])
    assert torch.broadcast_to(x, size=(2, 3)).shape == torch.Size([2, 3])
    assert torch.broadcast_to(input=x, size=(2, 3)).shape == torch.Size([2, 3])
    assert torch.tensor(1.0).broadcast_to(()).shape == torch.Size([])

    with pytest.raises(TypeError, match='size'):
        x.broadcast_to(shape=(2, 3))
    with pytest.raises(TypeError, match='size'):
        x.broadcast_to()
    with pytest.raises(TypeError, match='size'):
        torch.broadcast_to(x, shape=(2, 3))
    with pytest.raises(TypeError):
        torch.broadcast_to(x, 2, 3)
    with pytest.raises(TypeError, match='size'):
        torch.broadcast_to(x, 3)
    with pytest.raises(TypeError, match='size'):
        x.broadcast_to(size=3)


def test_broadcast_tensors_and_broadcast_shapes_contracts():
    x = torch.ones(1, 3)
    y = torch.ones(2, 3)

    two = torch.broadcast_tensors(x, y)
    assert type(two) is tuple
    assert len(two) == 2
    assert [tuple(t.shape) for t in two] == [(2, 3), (2, 3)]

    one = torch.broadcast_tensors(x)
    assert type(one) is tuple
    assert len(one) == 1
    assert tuple(one[0].shape) == (1, 3)

    empty = torch.broadcast_tensors()
    assert type(empty) is tuple
    assert empty == ()

    with pytest.raises(TypeError, match="expected Tensor as element 0"):
        torch.broadcast_tensors((x, y))
    with pytest.raises(TypeError, match="expected Tensor as element 0"):
        torch.broadcast_tensors([x, y])

    assert torch.broadcast_shapes((2, 1), (3,)) == torch.Size([2, 3])
    assert torch.broadcast_shapes() == torch.Size([])
    with pytest.raises(RuntimeError, match="Attempting to broadcast a dimension of length 3 at -1"):
        torch.broadcast_shapes((2,), (3,))
    with pytest.raises(ValueError, match="negative length"):
        torch.broadcast_shapes((2, -1), (2, 3))


def test_tile_and_repeat_argument_contracts():
    a = torch.tensor([1, 2])
    s0 = torch.tensor(5)

    with pytest.raises(TypeError, match='dims'):
        a.tile()
    with pytest.raises(TypeError, match='dims'):
        torch.tile(a)
    with pytest.raises(TypeError, match='repeats'):
        a.repeat()
    with pytest.raises(TypeError, match="argument 'dims'"):
        torch.tile(a, None)
    with pytest.raises(TypeError, match="argument 'dims'"):
        a.tile(None)
    with pytest.raises(TypeError, match="argument 'dims'"):
        torch.tile(a, 2)
    with pytest.raises(TypeError):
        torch.tile(a, 2, 3)
    with pytest.raises(TypeError, match="argument 'repeats'"):
        a.repeat(None)
    with pytest.raises(RuntimeError, match="Number of dimensions of repeat dims"):
        a.repeat(())

    t_empty = a.tile(())
    assert t_empty.shape == torch.Size([2])
    assert t_empty.tolist() == [1, 2]
    assert t_empty.data_ptr() != a.data_ptr()
    assert torch.tile(a, ()).tolist() == [1, 2]
    assert a.tile(2).tolist() == [1, 2, 1, 2]
    assert a.tile((2,)).tolist() == [1, 2, 1, 2]
    assert a.tile([2]).tolist() == [1, 2, 1, 2]
    assert a.tile(dims=(2,)).tolist() == [1, 2, 1, 2]
    assert torch.tile(a, dims=(2,)).tolist() == [1, 2, 1, 2]
    assert a.tile(2, 3).shape == torch.Size([2, 6])
    assert a.repeat(2, 3).shape == torch.Size([2, 6])
    assert a.repeat(repeats=(2,)).tolist() == [1, 2, 1, 2]
    assert s0.repeat(()).shape == torch.Size([])


def test_stack_hstack_vstack_dstack_column_stack_contracts():
    f = torch.ones(2, 3)
    g = torch.zeros(2, 3)

    for name, fn in [
        ("stack", torch.stack),
        ("hstack", torch.hstack),
        ("vstack", torch.vstack),
        ("dstack", torch.dstack),
        ("column_stack", torch.column_stack),
    ]:
        with pytest.raises(TypeError, match="must be tuple of Tensors, not generator"):
            fn(t for t in (f, g))
        with pytest.raises(RuntimeError, match="non-empty TensorList"):
            fn([])
        with pytest.raises(TypeError, match="expected Tensor as element 1"):
            fn([f, [1.0, 2.0]])

    with pytest.raises(TypeError, match="argument 'dim' must be int, not float"):
        torch.stack([f, g], dim=1.5)
    with pytest.raises(TypeError, match="argument 'dim' must be int, not bool"):
        torch.stack([f, g], dim=True)

    assert torch.stack((f, g)).shape == torch.Size([2, 2, 3])
    assert torch.hstack((f, g)).shape == torch.Size([2, 6])
    assert torch.vstack((f, g)).shape == torch.Size([4, 3])
    assert torch.dstack((f, g)).shape == torch.Size([2, 3, 2])
    assert torch.column_stack((f, g)).shape == torch.Size([2, 6])
