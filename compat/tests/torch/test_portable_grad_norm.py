"""The portable norm reduces tensors on their device without packing the full model."""
import math
import os

import numpy as np
import pytest

import jittor as jt
import torch
from jittor.compat.torch.grad import _portable_total_norm


def _device():
    return os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


def _no_pack(*args, **kwargs):
    pytest.fail("portable gradient reduction packed the inputs")


@pytest.mark.parametrize("order", [0., 1., 2., 3.5, -2., math.inf, -math.inf])
def test_portable_norm_reduces_strided_gradients_to_scalars(monkeypatch, order):
    device = _device()
    grads = [torch.tensor([2., 0., -4., 0.], dtype=torch.float16, device=device)[::2],
             torch.tensor([-5.], dtype=torch.float32, device=device),
             torch.tensor([3., 8.], dtype=torch.bfloat16, device=device)]
    records = []

    def across(value, how):
        assert value.numel() == 1
        records.append(how)
        return value

    monkeypatch.setattr(jt, "concat", _no_pack)
    total = _portable_total_norm(grads, order, across, "float32")
    assert total.device.type == device and total.dtype == torch.float32
    assert total.numel() == 1
    expected = 3. if order == 0. else np.linalg.norm([2., -4., -5., 3., 8.], ord=order)
    assert total.item() == pytest.approx(expected, rel=1e-5)
    assert records == {0.: ["max"] * 3, math.inf: ["max"], -math.inf: ["min"]}.get(order, ["sum"])


def test_portable_norm_merges_shard_squares_before_sqrt(monkeypatch):
    device = _device()
    grads = [torch.tensor([v], device=device) for v in (3., 4.)]

    def across(value, how):
        assert how == "sum" and value.item() == 25.
        return value + 144.

    monkeypatch.setattr(jt, "concat", _no_pack)
    total = _portable_total_norm(grads, 2., across, "float32")
    assert total.item() == pytest.approx(13.)


@pytest.mark.parametrize("order", [0., 1., 2., math.inf])
def test_portable_norm_zero_length_and_zero_contributions(monkeypatch, order):
    device = _device()
    empty = torch.empty(0, device=device)
    zeros = torch.zeros(8, device=device)
    nonzero = torch.tensor([5.], device=device)
    monkeypatch.setattr(jt, "concat", _no_pack)
    for grads, target in (([empty, empty], 0.), ([empty, nonzero, zeros], 1. if order == 0 else 5.)):
        value = _portable_total_norm(grads, order, lambda x, how: x, "float32")
        assert value.device.type == device
        assert value.item() == target
