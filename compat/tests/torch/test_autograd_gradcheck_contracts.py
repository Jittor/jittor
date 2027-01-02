"""Regression tests for ``torch.autograd.gradcheck`` and ``gradgradcheck`` contracts."""

import pytest
import torch
from torch.autograd import GradcheckError, gradcheck, gradgradcheck


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _x(device):
    return torch.tensor([1.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)


def _cubic(t):
    return (t * t * t).sum()


def _two(t):
    return (t * t * t).sum(), (t * t).sum()


class _DetachedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        ctx.save_for_backward(t)
        return (t * t).sum()

    @staticmethod
    def backward(ctx, g):
        (t,) = ctx.saved_tensors
        return 2 * t.detach() * g


class _NoisyBackward(torch.autograd.Function):
    calls = 0

    @staticmethod
    def forward(ctx, t):
        ctx.save_for_backward(t)
        return t * t

    @staticmethod
    def backward(ctx, g):
        (t,) = ctx.saved_tensors
        _NoisyBackward.calls += 1
        noise = 1e-8 * _NoisyBackward.calls
        return (2 * t * g) * (1.0 + noise)


@pytest.mark.parametrize("device", _DEVICES)
def test_gradcheck_nondet_tol_reentrancy_and_no_numerical_masking(device):
    x = _x(device)

    # Wrong analytic gradient must fail even with huge nondet_tol.
    fn_wrong = lambda t: (t * t).sum() + (t * t).detach().sum()
    assert gradcheck(fn_wrong, (x,), nondet_tol=100.0, raise_exception=False) is False
    with pytest.raises(GradcheckError):
        gradcheck(fn_wrong, (x,), nondet_tol=100.0)

    # Non-reentrant backward fails at nondet_tol=0.0 and passes at nondet_tol=1e-6.
    _NoisyBackward.calls = 0
    assert gradcheck(_NoisyBackward.apply, (_x(device),), nondet_tol=0.0, raise_exception=False) is False
    _NoisyBackward.calls = 0
    with pytest.raises(GradcheckError, match="not reentrant"):
        gradcheck(_NoisyBackward.apply, (_x(device),), nondet_tol=0.0, raise_exception=True)
    _NoisyBackward.calls = 0
    assert gradcheck(_NoisyBackward.apply, (_x(device),), nondet_tol=1e-6, raise_exception=False) is True

    # Negative nondet_tol fails reentrancy check.
    assert gradcheck(lambda t: (t * t).sum(), (_x(device),), nondet_tol=-1.0, raise_exception=False) is False

    # Same contract holds for gradgradcheck.
    assert gradgradcheck(_DetachedBackward.apply, (_x(device),), nondet_tol=100.0, raise_exception=False) is False
    with pytest.raises(GradcheckError):
        gradgradcheck(_DetachedBackward.apply, (_x(device),), nondet_tol=100.0)


@pytest.mark.parametrize("device", _DEVICES)
def test_gradcheck_tolerance_validation(device):
    x = _x(device)
    quad = lambda t: (t * t).sum()

    for raise_exc in (False, True):
        with pytest.raises(RuntimeError, match=r"^atol must be greater than or equal to zero, but got -1$"):
            gradcheck(quad, (x,), atol=-1.0, raise_exception=raise_exc)
        with pytest.raises(RuntimeError, match=r"^rtol must be greater than or equal to zero, but got -1$"):
            gradcheck(quad, (x,), rtol=-1.0, raise_exception=raise_exc)

    with pytest.raises(RuntimeError, match=r"^atol must be greater than or equal to zero, but got nan$"):
        gradcheck(quad, (x,), atol=float("nan"), raise_exception=False)
    with pytest.raises(RuntimeError, match=r"^rtol must be greater than or equal to zero, but got nan$"):
        gradcheck(quad, (x,), rtol=float("nan"), raise_exception=False)

    with pytest.raises(RuntimeError, match=r"^atol must be greater than or equal to zero, but got -1$"):
        gradgradcheck(_cubic, (x,), atol=-1.0, raise_exception=False)
    with pytest.raises(RuntimeError, match=r"^rtol must be greater than or equal to zero, but got -1$"):
        gradgradcheck(_cubic, (x,), rtol=-1.0, raise_exception=False)

    # Controls: zero tolerances fail mismatch, inf passes.
    assert gradcheck(quad, (x,), atol=0.0, rtol=0.0, raise_exception=False) is False
    assert gradcheck(quad, (x,), atol=float("inf"), raise_exception=False) is True


@pytest.mark.parametrize("device", _DEVICES)
def test_gradgradcheck_grad_outputs_validation(device):
    x = _x(device)
    one = torch.tensor(1.0, dtype=torch.float64, device=device)
    two_seeds = [one, torch.tensor(2.0, dtype=torch.float64, device=device)]

    # Valid controls: exact, extra, scalar, int seed.
    assert gradgradcheck(_two, (x,), grad_outputs=two_seeds) is True
    assert gradgradcheck(_two, (x,), grad_outputs=two_seeds + [one]) is True
    assert gradgradcheck(_cubic, (x,), grad_outputs=[one, one]) is True
    assert gradgradcheck(_cubic, (x,), grad_outputs=[torch.tensor(1, device=device)]) is True

    # Fewer seeds than outputs raises engine RuntimeError.
    with pytest.raises(RuntimeError, match=r"^got 2 tensors and 1 gradients$"):
        gradgradcheck(_two, (x,), grad_outputs=[one])

    # None and non-Tensor elements raise AttributeError on .requires_grad.
    for bad in ([None], [None, one], [one, None]):
        fn = _cubic if len(bad) == 1 else _two
        with pytest.raises(AttributeError, match=r"'NoneType' object has no attribute 'requires_grad'"):
            gradgradcheck(fn, (x,), grad_outputs=bad)

    with pytest.raises(AttributeError, match=r"'float' object has no attribute 'requires_grad'"):
        gradgradcheck(_cubic, (x,), grad_outputs=[1.0])

    # Empty grad_outputs triggers missing input argument error.
    with pytest.raises(TypeError, match=r"missing 1 required positional argument"):
        gradgradcheck(_cubic, (x,), grad_outputs=[])


@pytest.mark.parametrize("device", _DEVICES)
def test_gradcheck_option_combination_assertions_precede_not_implemented(device):
    x = _x(device)
    quad = lambda t: (t * t).sum()

    with pytest.raises(
        AssertionError,
        match=r"Expected at least one of check_forward_ad or check_backward_ad to be True",
    ):
        gradcheck(quad, (x,), check_forward_ad=False, check_backward_ad=False)

    with pytest.raises(
        AssertionError,
        match=r"Setting check_batched_forward_grad=True requires check_forward_ad to be True",
    ):
        gradcheck(quad, (x,), check_batched_forward_grad=True, check_forward_ad=False)

    with pytest.raises(
        AssertionError,
        match=r"Expected at least one of check_fwd_over_rev or check_rev_over_rev to be True",
    ):
        gradgradcheck(_cubic, (x,), check_fwd_over_rev=False, check_rev_over_rev=False)
