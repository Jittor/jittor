"""An optimizer must continue to publish and modify the caller's gradient."""
import os

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("action", ["accumulate", "zero", "zero_and_accumulate"])
def test_optimizer_preserves_external_grad_storage(action):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    p = torch.nn.Parameter(torch.tensor([1., 2., 3.], device=device))
    opt = torch.optim.SGD([p], lr=0.01)
    owner = torch.tensor([11., 13., 17.], device=device)
    live = torch.from_dlpack(owner)
    p.grad = live
    saved = live + 2
    version = live._version
    if "zero" in action:
        opt.zero_grad(set_to_none=False)
        assert p.grad is live and p.grad.data_ptr() == owner.data_ptr()
        np.testing.assert_array_equal(owner.cpu().numpy(), [0., 0., 0.])
    if "accumulate" in action:
        (p * p).sum().backward()
        expected = [2., 4., 6.] if "zero" in action else [13., 17., 23.]
        np.testing.assert_array_equal(owner.cpu().numpy(), expected)
    assert p.grad is live and live.data_ptr() == owner.data_ptr()
    assert live._version > version
    np.testing.assert_array_equal(saved.cpu().numpy(), [13., 15., 19.])


def test_overlapping_gradients_keep_pending_readers_across_groups():
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    params = [torch.nn.Parameter(torch.ones(8, device=device)) for _ in range(2)]
    opt = torch.optim.SGD([{"params": [p]} for p in params], lr=0.5)
    owner = torch.ones(12, device=device)
    grads = [torch.from_dlpack(owner[i:i + 8]) for i in (0, 4)]
    for p, grad in zip(params, grads):
        p.grad = grad
    pending = grads[1] + 2
    opt.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(pending.cpu().numpy(), np.full(8, 3.))
    np.testing.assert_array_equal(owner.cpu().numpy(), np.zeros(12))
    assert all(p.grad is grad for p, grad in zip(params, grads))


def test_two_steps_reuse_the_preserved_gradient():
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    p = torch.nn.Parameter(torch.tensor([4., 8.], device=device))
    opt = torch.optim.SGD([p], lr=0.25)
    owner = torch.ones_like(p, requires_grad=False)
    grad = torch.from_dlpack(owner)
    p.grad = grad
    for expected in ([2., 4.], [1., 2.]):
        opt.zero_grad(set_to_none=False)
        (p * p).sum().backward()
        assert p.grad is grad and grad.data_ptr() == owner.data_ptr()
        opt.step()
        np.testing.assert_array_equal(p.detach().cpu().numpy(), expected)
    opt.zero_grad(set_to_none=True)
    assert p.grad is None


def test_optimizer_zeroing_updates_shared_parameters_without_clearing_peers():
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    p = torch.nn.Parameter(torch.tensor([2., 4.], device=device))
    q = torch.nn.Parameter(torch.tensor([3., 5.], device=device))
    first = torch.optim.SGD([p], lr=.5)
    second = torch.optim.SGD([p, q], lr=.5)
    (p.square().sum() + q.square().sum()).backward()
    shared, other = p.grad, q.grad
    first.zero_grad(set_to_none=False)
    assert p.grad is shared and q.grad is other
    np.testing.assert_array_equal(shared.cpu().numpy(), [0., 0.])
    np.testing.assert_array_equal(other.cpu().numpy(), [6., 10.])
    p.sum().backward()
    assert p.grad is shared
    np.testing.assert_array_equal(shared.cpu().numpy(), [1., 1.])
    first.zero_grad(set_to_none=True)
    assert p.grad is None and q.grad is other
    second.step()
    np.testing.assert_array_equal(p.detach().cpu().numpy(), [2., 4.])
    np.testing.assert_array_equal(q.detach().cpu().numpy(), [0., 0.])


@pytest.mark.parametrize("set_to_none", [True, False])
def test_module_zero_grad_sees_optimizer_only_gradients(set_to_none):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    module = torch.nn.Module()
    p = module.weight = torch.nn.Parameter(torch.ones(2, device=device))
    other = torch.nn.Parameter(torch.ones(2, device=device))
    opt = torch.optim.SGD([p, other], lr=.25)
    other.grad = keep = torch.full_like(other, 4.)
    slots = opt.param_groups[0]["grads"]
    slots[0] = saved = torch.full_like(p, 3.)
    assert getattr(p, "_torch_grad", None) is None
    assert p.grad is saved
    module.zero_grad(set_to_none=set_to_none)
    assert slots[1] is keep and other.grad is keep
    if set_to_none:
        assert p.grad is None and slots[0] is None
        np.testing.assert_array_equal(saved.cpu().numpy(), [3., 3.])
    else:
        assert p.grad is saved and slots[0] is saved
        np.testing.assert_array_equal(saved.cpu().numpy(), [0., 0.])
    opt.step()
    np.testing.assert_array_equal(p.detach().cpu().numpy(), [1., 1.])
    np.testing.assert_array_equal(other.detach().cpu().numpy(), [0., 0.])
