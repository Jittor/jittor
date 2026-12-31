"""Batch zeroing only resolves reads affected by the writes."""

import os

import numpy as np
import pytest
import torch

import jittor as jt
from jittor.compat.torch.installers.tensor import method_api


@pytest.fixture
def device():
    return os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


def test_zero_preserves_overlapping_readers_and_leaves_unrelated_work_pending(device):
    layer = torch.nn.Module()
    layer.a = torch.nn.Parameter(torch.ones(8, device=device))
    layer.b = torch.nn.Parameter(torch.ones(8, device=device))
    owner = torch.ones(12, device=device)
    layer.a.grad = torch.from_dlpack(owner[:8])
    layer.b.grad = torch.from_dlpack(owner[4:])

    seed = torch.ones(41, device=device)
    seed.sync()
    with jt.flag_scope(lazy_execution=1):
        saved = layer.b.grad + 5
        unrelated = seed * 7
        assert not unrelated._mem_ptr_now
        layer.zero_grad(set_to_none=False)
        assert not unrelated._mem_ptr_now
    np.testing.assert_array_equal(saved.cpu().numpy(), np.full(8, 6.))
    np.testing.assert_array_equal(owner.cpu().numpy(), np.zeros(12))
    np.testing.assert_array_equal(unrelated.cpu().numpy(), np.full(41, 7.))


@pytest.mark.parametrize("replay", [False, True])
def test_captured_fill_is_issued_once(device, monkeypatch, replay):
    tensor = torch.ones(6, device=device)
    tensor.sync()
    writes = []

    def fill(target, value):
        writes.append((id(target), value))
        return True

    monkeypatch.setattr(method_api, "_fill_captured_state", fill)
    monkeypatch.setattr(method_api, "_in_replay_or_capture", lambda: replay)
    method_api._api_zero_batch([tensor])
    assert writes == [(id(tensor), 0)]


@pytest.mark.parametrize("source", ["owner", "independent", "temporary", "exported", "data"])
def test_zero_preserves_external_readers_outside_optimizer(device, source):
    param = torch.nn.Parameter(torch.ones(8, device=device))
    optimizer = torch.optim.SGD([param], lr=.01)
    owner = torch.ones(12, device=device)
    if source == "data":
        # Independent version counters, but no DLPack import. Native aliases
        # still share the storage ring used to find pending readers.
        owner.sync()
        param.grad = owner.data[:8]
        alias = owner[4:]
    else:
        param.grad = owner[:8] if source == "exported" else torch.from_dlpack(owner[:8])
        alias = owner[4:] if source == "owner" else torch.from_dlpack(owner[4:])
    seed = torch.ones(41, device=device)
    seed.sync()
    with jt.flag_scope(lazy_execution=1):
        saved = alias + 5
        if source == "temporary":
            del alias
        unrelated = seed * 7
        assert not unrelated._mem_ptr_now
        optimizer.zero_grad(set_to_none=False)
        assert not unrelated._mem_ptr_now
    np.testing.assert_array_equal(saved.cpu().numpy(), np.full(8, 6.))
    np.testing.assert_array_equal(owner.cpu().numpy(), [0.] * 8 + [1.] * 4)
    np.testing.assert_array_equal(unrelated.cpu().numpy(), np.full(41, 7.))


def test_zero_distinguishes_nested_and_adjacent_external_ranges(device):
    owner = torch.ones(24, device=device)
    params = [torch.nn.Parameter(torch.ones(n, device=device)) for n in (16, 2)]
    optimizer = torch.optim.SGD(params, lr=.01)
    params[0].grad = torch.from_dlpack(owner[:16])
    params[1].grad = torch.from_dlpack(owner[4:6])
    inside = torch.from_dlpack(owner[8:12])
    adjacent = torch.from_dlpack(owner[16:])
    with jt.flag_scope(lazy_execution=1):
        saved = inside + 5
        unrelated = adjacent * 7
        assert not unrelated._mem_ptr_now
        optimizer.zero_grad(set_to_none=False)
        assert not unrelated._mem_ptr_now
    np.testing.assert_array_equal(saved.cpu().numpy(), np.full(4, 6.))
    np.testing.assert_array_equal(owner.cpu().numpy(), [0.] * 16 + [1.] * 8)
    np.testing.assert_array_equal(unrelated.cpu().numpy(), np.full(8, 7.))


def test_zero_grad_rejects_late_inference_before_zeroing(device):
    p, q = [torch.nn.Parameter(torch.ones(4, device=device)) for _ in range(2)]
    opt = torch.optim.AdamW([p, q])
    p.grad = torch.ones_like(p)
    with torch.inference_mode():
        q.grad = torch.ones_like(q)
    grads = [p.grad, q.grad]
    before = [g._saved_storage_version() for g in grads]
    with pytest.raises(RuntimeError, match="Inplace update to inference tensor"):
        opt.zero_grad(set_to_none=False)
    assert [g._saved_storage_version() for g in grads] == before
    for g in grads:
        np.testing.assert_array_equal(g.cpu().numpy(), np.ones(4))
    with torch.inference_mode():
        opt.zero_grad(set_to_none=False)
    for g in grads:
        np.testing.assert_array_equal(g.cpu().numpy(), np.zeros(4))
