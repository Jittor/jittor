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
