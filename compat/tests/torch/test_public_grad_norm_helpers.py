"""Public two-stage gradient clipping used by optimizer integrations."""
import importlib
import math

import numpy as np
import pytest
import torch


def test_public_norm_imports_share_clip_grad_implementation():
    from torch.nn.utils import clip_grads_with_norm_, get_total_norm
    private = importlib.import_module("torch.nn.utils.clip_grad")
    assert get_total_norm is private._get_total_norm
    assert clip_grads_with_norm_ is private._clip_grads_with_norm_


@pytest.mark.parametrize("foreach", [None, False, True])
@pytest.mark.parametrize("kind", ["single", "sequence", "generator"])
@pytest.mark.parametrize("norm_type", [1., 2., float("inf")])
def test_public_total_norm_values_and_no_grad(foreach, kind, norm_type):
    tensors = [torch.tensor([3., 4.], requires_grad=True)]
    if kind != "single":
        tensors.append(torch.tensor([0., -3.], requires_grad=True))
    value = tensors[0] if kind == "single" else tensors
    if kind == "generator":
        value = (x for x in tensors)
    with torch.enable_grad():
        total = torch.nn.utils.get_total_norm(value, norm_type, foreach=foreach)
        assert torch.is_grad_enabled()
    expected = np.linalg.norm(np.concatenate([x.detach().cpu().numpy() for x in tensors]), ord=norm_type)
    assert not total.requires_grad
    assert float(total.item()) == pytest.approx(float(expected), rel=2e-6)
    assert all(x.requires_grad for x in tensors)


@pytest.mark.parametrize("foreach", [None, False, True])
def test_empty_norm_and_parameters(foreach):
    total = torch.nn.utils.get_total_norm(iter(()), foreach=foreach)
    assert float(total.item()) == 0.
    assert not total.requires_grad
    assert torch.nn.utils.clip_grads_with_norm_(iter(()), 1., total, foreach=foreach) is None
    parameter = torch.nn.Parameter(torch.tensor([2., -1.]))
    assert parameter.grad is None
    assert torch.nn.utils.clip_grads_with_norm_([parameter], 1., total, foreach=foreach) is None
    assert parameter.grad is None
    np.testing.assert_array_equal(parameter.detach().cpu().numpy(), [2., -1.])


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
@pytest.mark.parametrize("foreach", [None, False, True])
def test_nonfinite_total_norm_contract(value, foreach):
    tensor = torch.tensor([1., value], requires_grad=True)
    with pytest.raises(RuntimeError, match="non-finite"):
        torch.nn.utils.get_total_norm([tensor], error_if_nonfinite=True, foreach=foreach)
    total = torch.nn.utils.get_total_norm([tensor], error_if_nonfinite=False, foreach=foreach)
    assert not math.isfinite(float(total.item()))
    assert not total.requires_grad
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("foreach", [None, False, True])
@pytest.mark.parametrize("kind", ["single", "generator"])
@pytest.mark.parametrize("max_norm", [1., 10.])
def test_clip_precomputed_norm_in_place_with_partial_gradients(foreach, kind, max_norm):
    p = torch.nn.Parameter(torch.tensor([2., -1.]))
    p.grad = torch.tensor([3., 4.], requires_grad=True)
    original_grad = p.grad
    missing = torch.nn.Parameter(torch.tensor([9.]))
    parameters = p if kind == "single" else (x for x in [p, missing])
    total = torch.nn.utils.get_total_norm([p.grad], foreach=foreach)
    with torch.enable_grad():
        result = torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total, foreach=foreach)
        assert torch.is_grad_enabled()
    assert result is None
    assert p.grad is original_grad
    assert p.grad.grad_fn is None
    assert missing.grad is None
    np.testing.assert_array_equal(p.detach().cpu().numpy(), [2., -1.])
    expected = np.array([3., 4.]) * min(max_norm / (5. + 1e-6), 1.)
    np.testing.assert_allclose(p.grad.detach().cpu().numpy(), expected, rtol=2e-6, atol=1e-7)


def test_two_stage_clipping_before_optimizer_step():
    p = torch.nn.Parameter(torch.tensor([2., -1.]))
    optimizer = torch.optim.SGD([p], lr=.1)
    (p * torch.tensor([3., 4.])).sum().backward()
    total = torch.nn.utils.get_total_norm([p.grad])
    torch.nn.utils.clip_grads_with_norm_([p], 1., total)
    optimizer.step()
    np.testing.assert_allclose(p.detach().cpu().numpy(), [1.940000012, -1.079999984], rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("name", ["clip_grad_norm_", "clip_grad_value_"])
def test_public_clip_aliases_accept_positional_foreach(name):
    utils = torch.nn.utils
    fn = getattr(utils, name)
    assert fn is getattr(importlib.import_module("torch.nn.utils.clip_grad"), name)
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.tensor([3., -4.])
    if name == "clip_grad_norm_":
        assert fn(param, 2.5, 2., False, False).item() == pytest.approx(5.)
        expected = [1.5, -2.]
    else:
        assert fn(param, 2.5, False) is None
        expected = [2.5, -2.5]
    np.testing.assert_allclose(param.grad.detach().cpu().numpy(), expected, rtol=2e-6, atol=1e-7)
