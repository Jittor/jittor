"""Regression tests for CUDA fill_/zero_ fast path (#18165) and factory fast path (#18166)."""

from contextlib import nullcontext
import math
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch


_TEST_DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


def _assert_cuda_resident(device, *tensors):
    if device != "cuda":
        return
    for tensor in tensors:
        tensor.sync()
        assert tensor.location() == "device"


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int32, torch.int64, torch.bool])
def test_18165_fill_zero_and_bool_preserve_storage_version_and_readers(device, dtype):
    ctx = forbid_backend_fallbacks() if device == "cuda" else nullcontext()
    with ctx:
        if dtype is torch.bool:
            base = torch.tensor([True, False, True, False], dtype=dtype, device=device)
        else:
            base = torch.tensor([1, 2, 3, 4], dtype=dtype, device=device)
        view = base[1:3]
        base.sync()
        ptr = base.data_ptr()
        ver = base._version
        before = view.clone() if dtype is torch.bool else (view + 1)

        # Runs under default auto_graph_replay=1 without requiring explicit opt-out.
        assert view.fill_(0) is view
        assert base.data_ptr() == ptr
        assert base._version == ver + 1
        _assert_cuda_resident(device, base, before)

        if dtype is torch.bool:
            np.testing.assert_array_equal(base.cpu().numpy(), [True, False, False, False])
            np.testing.assert_array_equal(before.cpu().numpy(), [False, True])
            assert view.fill_(True) is view
            assert base._version == ver + 2
            np.testing.assert_array_equal(base.cpu().numpy(), [True, True, True, False])
        else:
            np.testing.assert_array_equal(base.cpu().numpy(), [1, 0, 0, 4])
            np.testing.assert_array_equal(before.cpu().numpy(), [3, 4])
            assert base.zero_() is base
            assert base.data_ptr() == ptr
            assert base._version == ver + 2
            np.testing.assert_array_equal(base.cpu().numpy(), [0, 0, 0, 0])


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_18165_fill_negative_zero_preserves_sign_bit_and_autograd_guards(device):
    ctx = forbid_backend_fallbacks() if device == "cuda" else nullcontext()
    with ctx:
        x = torch.ones((4,), dtype=torch.float32, device=device)
        x.fill_(-0.0)
        _assert_cuda_resident(device, x)
        arr = x.cpu().numpy()
        assert all(v == 0.0 and math.copysign(1.0, float(v)) < 0.0 for v in arr)

        leaf = torch.ones((3,), dtype=torch.float32, device=device, requires_grad=True)
        with pytest.raises(RuntimeError):
            leaf.fill_(0)
        with pytest.raises(RuntimeError):
            leaf.zero_()

        non_leaf = leaf * 2.0
        non_leaf.zero_()
        (g,) = torch.autograd.grad(non_leaf.sum(), leaf)
        _assert_cuda_resident(device, g)
        np.testing.assert_array_equal(g.cpu().numpy(), [0.0, 0.0, 0.0])


@pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")
def test_18165_cuda_fill_zero_does_not_call_sync_all(monkeypatch):
    x = torch.ones((8, 1024), dtype=torch.float32, device="cuda")
    xb = torch.zeros((8, 1024), dtype=torch.bool, device="cuda")
    x.sync()
    xb.sync()

    calls = []
    orig_sync_all = jt.sync_all

    def spy_sync_all(*args, **kwargs):
        calls.append((args, kwargs))
        return orig_sync_all(*args, **kwargs)

    monkeypatch.setattr(jt, "sync_all", spy_sync_all)
    with forbid_backend_fallbacks():
        for _ in range(10):
            x.fill_(0)
            x.zero_()
            xb.fill_(True)
            xb.fill_(False)
    assert calls == []
    x.sync()
    xb.sync()
    assert x.location() == "device" and xb.location() == "device"
    assert float(x.abs().max().item()) == 0.0
    assert not bool(xb.any().item())


@pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")
def test_18166_cuda_fast_zeros_and_empty_default_and_explicit_dtypes():
    prev_default = torch.get_default_dtype()
    try:
        with forbid_backend_fallbacks():
            z_default = torch.zeros(8, 1024, device="cuda")
            z_tuple = torch.zeros((4, 16), dtype=torch.int32, device="cuda:0")
            z_bf16 = torch.zeros(6, dtype=torch.bfloat16, device="cuda")
            e_default = torch.empty(8, 1024, device="cuda")
            z_grad = torch.zeros(4, device="cuda", requires_grad=True)
            z_empty = torch.zeros(0, 4, device="cuda")

            _assert_cuda_resident("cuda", z_default, z_tuple, z_bf16, e_default, z_grad, z_empty)

            assert z_default.dtype == prev_default and tuple(z_default.shape) == (8, 1024)
            assert float(z_default.abs().max().item()) == 0.0
            assert z_tuple.dtype == torch.int32 and tuple(z_tuple.shape) == (4, 16)
            assert int(z_tuple.abs().max().item()) == 0
            assert z_bf16.dtype == torch.bfloat16 and tuple(z_bf16.shape) == (6,)
            assert float(z_bf16.float().abs().max().item()) == 0.0
            assert e_default.dtype == prev_default and tuple(e_default.shape) == (8, 1024)
            assert z_grad.requires_grad
            assert tuple(z_empty.shape) == (0, 4)

            torch.set_default_dtype(torch.float64)
            z_f64 = torch.zeros(4, 4, device="cuda")
            e_f64 = torch.empty(4, 4, device="cuda")
            _assert_cuda_resident("cuda", z_f64, e_f64)
            assert z_f64.dtype == torch.float64
            assert e_f64.dtype == torch.float64
            assert float(z_f64.abs().max().item()) == 0.0

        # Meta and CPU fallbacks remain exact
        z_meta = torch.zeros(4, device="meta")
        assert z_meta.device == torch.device("meta")
        z_cpu = torch.zeros(4, device="cpu")
        assert z_cpu.device == torch.device("cpu")
    finally:
        torch.set_default_dtype(prev_default)
