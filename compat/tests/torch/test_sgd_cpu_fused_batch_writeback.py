"""Torch-compat CPU SGD uses fused batched writeback and preserves aliases."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
import jittor as jt


def test_torch_sgd_cpu_single_batch_writeback_and_alias_preservation():
    params = [
        torch.nn.Parameter(torch.full((16,), float(i + 1) * 0.1, dtype=torch.float32))
        for i in range(32)
    ]
    aliases = [p.detach() for p in params]
    ptrs = [p.data_ptr() for p in params]
    versions = [p._autograd_version() for p in params]
    opt = torch.optim.SGD(params, lr=0.01, momentum=0.5, weight_decay=1e-3)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = sum((p * p).sum() for p in params)
        loss.backward()
        opt.step()
        jt.sync_all(True)

    for _ in range(2):
        step()

    with jt.profile(device=False, memory=False, python=False, shapes=False, sync=True, nvml=False) as prof:
        opt.zero_grad(set_to_none=True)
        loss = sum((p * p).sum() for p in params)
        loss.backward()
        jt.sync_all(True)
        batches_before = len(prof._batches) if hasattr(prof, "_batches") else None
        opt.step()
        jt.sync_all(True)

    # Without batched fused CPU SGD, 32 parameters created >= 32 executor batches.
    assert len(prof.batches) <= 10
    assert sum(r["compile_ns"] for r in prof.op_records) == 0
    for p, alias, ptr, ver in zip(params, aliases, ptrs, versions):
        assert p.data_ptr() == alias.data_ptr() == ptr
        assert p._autograd_version() == alias._autograd_version() == ver + 3
        np.testing.assert_array_equal(p.detach().numpy(), alias.numpy())


def test_torch_sgd_cpu_respects_monkeypatched_optimizer_update():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
    opt = torch.optim.SGD([p], lr=0.1)
    original = type(p)._optimizer_update
    observed = []

    def custom_writer(target, value):
        observed.append(target)
        return original(target, value)

    with patch.object(type(p), "_optimizer_update", custom_writer):
        opt.zero_grad(set_to_none=True)
        (p * p).sum().backward()
        opt.step()

    assert observed == [p]
    np.testing.assert_allclose(p.detach().numpy(), [0.8, 1.6], rtol=1e-6, atol=1e-6)
