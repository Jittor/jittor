"""Public distribution checks shared with an independent Torch interpreter."""
import pytest
import torch
from torch.distributions import constraints as c


def test_dependent_metadata_and_property():
    assert {"is_dependent", "one_hot", "multinomial"} <= set(c.__all__)
    assert c.is_dependent(c.dependent)
    assert not c.is_dependent(c.real)
    assert c.is_dependent(c.dependent_property(lambda self: c.real))
    with pytest.raises(NotImplementedError):
        _ = c.dependent.is_discrete
    with pytest.raises(NotImplementedError):
        _ = c.dependent.event_dim
    with pytest.raises(ValueError):
        c.dependent.check(torch.tensor(0.))
    typed = c.dependent(is_discrete=True, event_dim=1)
    assert typed.is_discrete and typed.event_dim == 1
    assert typed(event_dim=2).is_discrete
    assert typed.event_dim == 1


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_categorical_constraints_reduce_only_the_event_dimension(device):
    x = torch.tensor([[[0., 1.], [1., 0.], [.5, .5], [0., 0.]],
                      [[-1., 2.], [1., 1.], [2., 1.], [0., 2.]]], device=device)
    for constraint, expected in (
        (c.one_hot, [[True, True, False, False], [False, False, False, False]]),
        (c.multinomial(2), [[True, True, True, True], [False, True, False, True]]),
    ):
        assert constraint.is_discrete and constraint.event_dim == 1
        result = constraint.check(x)
        assert result.device == x.device and result.dtype == torch.bool
        assert tuple(result.shape) == (2, 4)
        assert result.tolist() == expected
