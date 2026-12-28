"""Behavior of tensor constraints over additional event axes."""
import pickle
import pytest
import torch
from torch.distributions import constraints as c


def test_independent_positive():
    constraint = c.independent(c.positive, 2)
    assert constraint.base_constraint is c.positive
    assert constraint.reinterpreted_batch_ndims == 2
    assert constraint.event_dim == 2 and not constraint.is_discrete
    data = torch.tensor([[[1., 2.], [3., 4.]], [[2., 1.], [3., 0.]]])
    result = pickle.loads(pickle.dumps(constraint)).check(data)
    assert result.dtype == torch.bool and result.tolist() == [True, False]
    assert c.independent(c.positive, 0).check(data).tolist() == (data > 0).tolist()


def test_independent_one_hot():
    constraint = c.independent(c.one_hot, 1)
    assert constraint.event_dim == 2 and constraint.is_discrete
    values = torch.tensor([[[1., 0.], [0., 1.]], [[1., 1.], [0., 1.]]])
    assert constraint.check(values).tolist() == [True, False]
    with pytest.raises(ValueError):
        constraint.check(torch.tensor([1., 0.]))


def test_invalid_independent_arguments():
    for constraint, dims in ((None, 1), (c.real, -1), (c.positive, 1.0)):
        with pytest.raises(AssertionError):
            c.independent(constraint, dims)
