"""Gradient clipping over a mix of optimized, frozen and independent leaves."""

import torch
import pytest

from jittor.compat.torch.tensor_state import get_tensor_state


@pytest.fixture(autouse=True)
def single_optimizer(monkeypatch):
    # Live optimizers from other tests would disable the shortcut under test.
    monkeypatch.setattr(get_tensor_state(torch), "active_optimizers", [])


def test_clip_grad_norm_scans_groups_once(monkeypatch):
    p = torch.nn.Parameter(torch.ones(1))
    unused = torch.nn.Parameter(torch.ones(1))
    other = torch.nn.Parameter(torch.ones(1))
    frozen = [torch.nn.Parameter(torch.ones(1), requires_grad=False) for _ in range(10)]
    opt = torch.optim.AdamW([p, unused])
    (3 * p + 4 * other).sum().backward()
    scans = []
    build = opt._build_grad_map

    def counted():
        scans.append(True)
        build()

    monkeypatch.setattr(opt, "_build_grad_map", counted)
    norm = torch.nn.utils.clip_grad_norm_([p, *frozen, unused, other], 2.5)
    assert norm.item() == pytest.approx(5.)
    assert len(scans) <= 1
    assert p.grad.item() == pytest.approx(1.5)
    assert other.grad.item() == pytest.approx(2.)
    assert unused.grad is None

    # A miss must not survive a subsequent mutation of optimizer groups.
    opt.param_groups[0]["params"][1] = frozen[0]
    opt.param_groups[0]["grads"][1] = torch.full((1,), 2.)
    assert torch.nn.utils.clip_grad_norm_(frozen, 1.).item() == pytest.approx(2.)


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_clip_removed_parameter_uses_current_grad(clear, batch):
    a, b, c = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    opt = torch.optim.AdamW([a, b, c])
    a.grad = old = torch.tensor([3.])
    b.grad = torch.tensor([4.])
    c.grad = torch.tensor([5.])
    clip = torch.nn.utils.clip_grad_norm_
    assert clip([a], 100.).item() == 3.
    group = opt.param_groups[0]
    group["params"].pop(0)
    group["grads"].pop(0)
    a.grad = None if clear else torch.tensor([9.])
    if batch:
        assert clip([b, c], 100.).item() == pytest.approx(41 ** 0.5)
    assert clip([a], 1.).item() == (0. if clear else 9.)
    assert old.item() == 3.
    if clear:
        assert a.grad is None
    else:
        assert a.grad.item() == pytest.approx(1.)


def test_clip_live_slots_discard_removed_optimizer_entries():
    a, b, c = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    opt = torch.optim.AdamW([a, b, c])
    b.grad = torch.tensor([4.])
    c.grad = torch.tensor([5.])
    group = opt.param_groups[0]
    # An optimizer-only gradient has no published .grad to write through.
    group["grads"][0] = old = torch.tensor([3.])
    clip = torch.nn.utils.clip_grad_norm_
    assert clip([a], 100.).item() == 3.
    group["params"].pop(0)
    group["grads"].pop(0)
    clip([b, c], 100.).item()
    assert clip([a], 1.).item() == 0.
    assert old.item() == 3.


def test_clip_matching_tracked_slots_uses_the_published_gradients(monkeypatch):
    p, q = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    opt = torch.optim.SGD([p, q], lr=.1)
    p.grad = torch.tensor([3.])
    q.grad = torch.tensor([4.])

    def unexpected_rebuild():
        pytest.fail("matching ordered slots must not trigger a second parameter walk")

    monkeypatch.setattr(opt, "_build_grad_map", unexpected_rebuild)
    assert torch.nn.utils.clip_grad_norm_([p, q], 2.5).item() == pytest.approx(5.)
    assert p.grad.item() == pytest.approx(1.5)
    assert q.grad.item() == pytest.approx(2.)
