"""Regression tests for torch.cat / concat / concatenate validation, aliasing, and out= contracts."""
import pytest
import torch


def test_cat_rejects_mixed_rank_including_leading_singleton_dims():
    a13 = torch.ones(1, 3)
    a3 = torch.ones(3)
    a23 = torch.ones(2, 3)
    a123 = torch.ones(1, 2, 3)

    for pair, expected in [
        ([a13, a3], "got 2 and 1"),
        ([a3, a13], "got 1 and 2"),
        ([a123, a23], "got 3 and 2"),
        ([a23, a123], "got 2 and 3"),
        ([a23, a3], "got 2 and 1"),
    ]:
        with pytest.raises(RuntimeError, match=expected):
            torch.cat(pair, 0)

    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.cat([a3, a13], 1)

    same = torch.cat([a13, a13], 0)
    assert same.shape == torch.Size([2, 3])
    assert same.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]

    # PyTorch ignores 1-D empty (0,) tensors when concatenating higher-rank tensors,
    # while rejecting non-(0,) empty tensors with mismatched sizes.
    with_empty0 = torch.cat([a23, torch.empty(0)], 0)
    assert with_empty0.shape == torch.Size([2, 3])
    assert with_empty0.data_ptr() != a23.data_ptr()
    with pytest.raises(RuntimeError, match="Sizes of"):
        torch.cat([a23, torch.empty(0, 4)], 0)


def test_cat_single_element_returns_independent_tensor_with_autograd_and_aliases():
    a = torch.arange(4.0).reshape(2, 2)
    b = torch.cat([a])
    assert b is not a
    assert b.data_ptr() != a.data_ptr()
    b[0, 0] = 99.0
    assert a.tolist() == [[0.0, 1.0], [2.0, 3.0]]
    a[0, 1] = 77.0
    assert b.tolist() == [[99.0, 1.0], [2.0, 3.0]]

    ag = torch.tensor([1.0, 2.0], requires_grad=True)
    bg = torch.cat([ag])
    assert bg is not ag
    assert bg.requires_grad is True
    assert bg.is_leaf is False
    assert bg.grad_fn is not None
    bg.sum().backward()
    assert ag.grad.tolist() == [1.0, 1.0]

    for fn in (torch.concat, torch.concatenate):
        aa = torch.tensor([1.0, 2.0])
        bb = fn([aa])
        assert bb is not aa
        assert bb.data_ptr() != aa.data_ptr()


def test_cat_single_element_validates_dim():
    a23 = torch.ones(2, 3)
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.cat([a23], 2)
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.cat([a23], -3)
    with pytest.raises(TypeError):
        torch.cat([a23], 1.5)
    with pytest.raises(TypeError):
        torch.cat([a23], True)
    with pytest.raises(RuntimeError):
        torch.cat([a23], "0")
    with pytest.raises(RuntimeError):
        torch.cat([a23], None)

    ok = torch.cat([a23], 1)
    assert ok.shape == torch.Size([2, 3])
    assert ok.data_ptr() != a23.data_ptr()


def test_cat_out_resizes_mismatched_and_transposed_buffers():
    f = torch.arange(6.0).reshape(2, 3)
    g = torch.arange(6.0, 12.0).reshape(2, 3)
    a23 = torch.ones(2, 3)

    out_shrink = torch.empty(3, 3)
    res_shrink = torch.cat([f, g], 0, out=out_shrink)
    assert res_shrink is out_shrink
    assert out_shrink.shape == torch.Size([4, 3])
    assert out_shrink.tolist() == [
        [0.0, 1.0, 2.0],
        [3.0, 4.0, 5.0],
        [6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0],
    ]

    out_grow = torch.empty(8, 3)
    res_grow = torch.cat([f, g], 0, out=out_grow)
    assert res_grow is out_grow
    assert out_grow.shape == torch.Size([4, 3])

    out_single = torch.empty(3, 2)
    res_single = torch.cat([a23], 0, out=out_single)
    assert res_single is out_single
    assert out_single.shape == torch.Size([2, 3])
    assert out_single.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]

    out_view = torch.empty(4, 3).t()
    res_view = torch.cat([a23, a23], 0, out=out_view)
    assert res_view is out_view
    assert out_view.shape == torch.Size([4, 3])

    out_exact = torch.empty(4, 3)
    res_exact = torch.cat([a23, a23], 0, out=out_exact)
    assert res_exact is out_exact
    assert out_exact.shape == torch.Size([4, 3])


def test_cat_empty_0d_generator_and_non_tensor_error_contracts():
    a3 = torch.ones(3)
    a23 = torch.ones(2, 3)

    with pytest.raises(ValueError, match="non-empty"):
        torch.cat([])
    with pytest.raises(ValueError, match="non-empty"):
        torch.cat(())
    with pytest.raises(RuntimeError, match="zero-dimensional tensor.*position 0"):
        torch.cat([torch.tensor(1.0), torch.tensor(2.0)])
    with pytest.raises(RuntimeError, match="zero-dimensional tensor.*position 0"):
        torch.cat([torch.tensor(1.0)])
    with pytest.raises(RuntimeError, match="zero-dimensional tensor.*position 1"):
        torch.cat([a23, torch.tensor(1.0)])
    with pytest.raises(TypeError):
        torch.cat((t for t in (a3, a3)), 0)
    with pytest.raises(TypeError, match="expected Tensor as element 1"):
        torch.cat([a23, [1.0, 2.0]], 0)
    with pytest.raises(TypeError, match="expected Tensor as element 1"):
        torch.cat([a23, None], 0)
    with pytest.raises(RuntimeError, match="Sizes of"):
        torch.cat([a23, torch.ones(3, 2)], 0)
