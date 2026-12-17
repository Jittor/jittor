"""Gradient clipping over a mix of optimized, frozen and independent leaves."""

import torch
import pytest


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
