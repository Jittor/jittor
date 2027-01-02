"""Regression tests for swapaxes/movedim, reshape/view keywords, unflatten, atleast_Nd, and flatten contracts."""
import pytest
import torch


def test_swapaxes_swapdims_and_movedim_validation():
    x = torch.arange(6.0).reshape(2, 3)
    y = torch.arange(24.0).reshape(2, 3, 4)
    s0 = torch.tensor(1.0)

    for fn in (torch.swapaxes, torch.swapdims, lambda t, a, b: t.swapaxes(a, b), lambda t, a, b: t.swapdims(a, b)):
        with pytest.raises(IndexError, match="Dimension out of range"):
            fn(x, 2, 0)
        with pytest.raises(IndexError, match="Dimension out of range"):
            fn(x, -3, 0)
        with pytest.raises(IndexError, match="Dimension out of range"):
            fn(s0, 1, 0)
        with pytest.raises(TypeError, match="must be int"):
            fn(x, 1.5, 0)
        with pytest.raises(TypeError, match="must be int"):
            fn(x, True, 0)
        assert fn(x, 0, 1).shape == torch.Size([3, 2])
        assert fn(s0, 0, -1).shape == torch.Size([])

    for fn in (torch.movedim, torch.moveaxis, lambda t, s, d: t.movedim(s, d), lambda t, s, d: t.moveaxis(s, d)):
        with pytest.raises(TypeError):
            fn(x, 1.5, 0)
        with pytest.raises(TypeError):
            fn(y, True, 0)
        with pytest.raises(TypeError):
            fn(y, (0, 1), 0)
        with pytest.raises(RuntimeError, match="repeated dim"):
            fn(y, (0, 0), (1, 2))
        with pytest.raises(RuntimeError, match="repeated dim"):
            fn(y, (0, 1), (2, 2))
        with pytest.raises(RuntimeError, match="same number of dims"):
            fn(y, (0, 1), (2,))
        with pytest.raises(IndexError, match="Dimension out of range"):
            fn(s0, 1, 0)
        assert fn(y, (0, 1), (2, 0)).shape == torch.Size([3, 4, 2])
        assert fn(y, (), ()).shape == torch.Size([2, 3, 4])


def test_reshape_and_view_keyword_and_bitcast_contracts():
    x = torch.arange(6.0).reshape(2, 3)

    assert x.reshape(shape=(3, 2)).shape == torch.Size([3, 2])
    assert torch.reshape(x, (3, 2)).shape == torch.Size([3, 2])
    assert torch.reshape(x, shape=(3, 2)).shape == torch.Size([3, 2])
    assert torch.reshape(input=x, shape=(3, 2)).shape == torch.Size([3, 2])

    with pytest.raises(TypeError, match='shape'):
        x.reshape()
    with pytest.raises(TypeError, match='shape'):
        x.reshape(size=(3, 2))
    with pytest.raises(TypeError, match='shape'):
        x.reshape(dtype=torch.int32)
    with pytest.raises(TypeError, match="unexpected keyword argument 'dtype'"):
        x.reshape((3, 2), dtype=torch.int32)
    with pytest.raises(TypeError):
        x.reshape(torch.int32)
    with pytest.raises(TypeError, match='shape'):
        torch.reshape(x, size=(3, 2))
    with pytest.raises(TypeError, match='shape'):
        torch.reshape(x, dtype=torch.int32)
    with pytest.raises(TypeError, match="unexpected keyword argument 'dtype'"):
        torch.reshape(x, (3, 2), dtype=torch.int32)

    assert x.view(size=(6,)).shape == torch.Size([6])
    v_pos = x.view(torch.int32)
    v_kw = x.view(dtype=torch.int32)
    assert v_pos.shape == torch.Size([2, 3]) and v_pos.dtype == torch.int32
    assert v_kw.shape == torch.Size([2, 3]) and v_kw.dtype == torch.int32
    assert v_pos.tolist() == v_kw.tolist()

    with pytest.raises(TypeError):
        x.view()
    with pytest.raises(TypeError):
        x.view(shape=(6,))
    with pytest.raises(TypeError):
        x.view(size=(6,), dtype=torch.int32)
    with pytest.raises(TypeError):
        x.view((6,), dtype=torch.int32)


def test_unflatten_rejects_non_int_dim_and_sizes():
    u = torch.arange(6.0).reshape(2, 3)

    for fn in (torch.unflatten, lambda t, d, s: t.unflatten(d, s)):
        assert fn(u, 1, [1, 3]).shape == torch.Size([2, 1, 3])
        assert fn(u, 1, [-1, 1]).shape == torch.Size([2, 3, 1])

        with pytest.raises(TypeError, match="argument 'dim'.*must be int, not float"):
            fn(u, 1.5, [1, 3])
        with pytest.raises(TypeError, match="argument 'dim'.*must be int, not bool"):
            fn(u, True, [1, 3])
        with pytest.raises(TypeError, match="argument 'sizes'.*found element of type float at pos 0"):
            fn(u, 1, [1.5, 3])
        with pytest.raises(TypeError, match="argument 'sizes'.*found element of type bool at pos 0"):
            fn(u, 1, [True, 3])
        with pytest.raises(TypeError, match="argument 'sizes'.*must be tuple of ints, not int"):
            fn(u, 1, 3)


def test_atleast_1d_2d_3d_reject_non_tensor_inputs():
    x = torch.arange(6.0).reshape(2, 3)
    s0 = torch.tensor(1.0)
    t1 = torch.tensor([2.0])

    assert torch.atleast_1d() == ()
    assert torch.atleast_2d() == ()
    assert torch.atleast_3d() == ()

    pair = torch.atleast_1d(s0, t1)
    assert type(pair) is tuple and [tuple(t.shape) for t in pair] == [(1,), (1,)]
    listed = torch.atleast_1d([s0, t1])
    assert type(listed) is tuple and [tuple(t.shape) for t in listed] == [(1,), (1,)]
    single_list = torch.atleast_1d([s0])
    assert type(single_list) is tuple and len(single_list) == 1 and single_list[0].shape == torch.Size([1])
    assert torch.atleast_3d(x).shape == torch.Size([2, 3, 1])

    for fn in (torch.atleast_1d, torch.atleast_2d, torch.atleast_3d,
               torch.functional.atleast_1d, torch.functional.atleast_2d, torch.functional.atleast_3d):
        with pytest.raises(TypeError):
            fn(5)
        with pytest.raises(TypeError, match="expected Tensor as element 0"):
            fn([1, 2])
        with pytest.raises(TypeError, match="expected Tensor as element 1"):
            fn(s0, 5)


def test_flatten_error_and_type_contracts():
    y = torch.arange(24.0).reshape(2, 3, 4)
    s0 = torch.tensor(1.0)

    for fn in (torch.flatten, lambda t, s, e: t.flatten(s, e)):
        assert fn(y, 1, 2).shape == torch.Size([2, 12])
        with pytest.raises(RuntimeError, match="start_dim cannot come after end_dim"):
            fn(y, 2, 1)
        with pytest.raises(IndexError, match="Dimension out of range"):
            fn(y, 3, 3)
        with pytest.raises(TypeError):
            fn(y, 1.5, 2)
        with pytest.raises(TypeError):
            fn(y, True, 2)
        with pytest.raises(TypeError):
            fn(s0, 0.5, -1)
