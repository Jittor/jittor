"""Repeated placement scopes retain reset tokens and context isolation."""
from contextvars import Context, copy_context

import jittor as jt
import numpy as np
import pytest
import torch

from _rng_init_support import require_rng_device


def test_python_frontend_scope_restores_state_after_placement_error():
    from jittor.compat.torch.frontend import tensor_frontend

    class InvalidDevice:
        @property
        def type(self):
            raise ValueError("invalid placement")

    prior_placement = jt.core._current_tensor_placement()
    prior_policy = jt.core._get_autograd_policy()
    prior_type = type(jt.ones(1))
    with pytest.raises(ValueError, match="invalid placement"):
        with tensor_frontend(torch.Tensor, device=InvalidDevice()):
            pytest.fail("placement failed before entering the body")
    assert jt.core._current_tensor_placement() == prior_placement
    assert jt.core._get_autograd_policy() == prior_policy
    assert type(jt.ones(1)) is prior_type


def test_same_placement_token_restores_changes_made_inside_the_scope():
    before = jt.core._current_tensor_placement()
    outer = jt.core._set_tensor_placement(0, 0)
    try:
        # CPU indices normalize to zero, including an equal-value nested entry.
        same = jt.core._set_tensor_placement(0, 9)
        try:
            assert jt.core._current_tensor_placement() == (0, 0)
            # Metadata only: no CUDA operation or hardware claim in this case.
            jt.core._set_tensor_placement(1, 0)
            assert jt.core._current_tensor_placement() == (1, 0)
        finally:
            jt.core._reset_tensor_placement(same)
        assert jt.core._current_tensor_placement() == (0, 0)

        inherited = copy_context()
        independent = Context()

        def changed_context(expected):
            assert jt.core._current_tensor_placement() == expected
            token = jt.core._set_tensor_placement(0, 0)
            try:
                assert jt.core._current_tensor_placement() == (0, 0)
                jt.core._set_tensor_placement(1, 0)
            finally:
                jt.core._reset_tensor_placement(token)
            assert jt.core._current_tensor_placement() == expected

        inherited.run(changed_context, (0, 0))
        independent.run(changed_context, None)
        assert jt.core._current_tensor_placement() == (0, 0)
    finally:
        jt.core._reset_tensor_placement(outer)
    assert jt.core._current_tensor_placement() == before


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fail", [False, True])
def test_nested_module_restores_placement_after_body_changes_it(device, fail):
    require_rng_device(device)
    expected = (0 if device == "cpu" else 1, 0)
    before = jt.core._current_tensor_placement()

    class Inner(torch.nn.Module):
        def forward(self, value):
            assert jt.core._current_tensor_placement() == expected
            result = value * 2
            # A native caller can change its construction scope. The module's
            # own token must restore it on both return and exception paths.
            jt.core._set_tensor_placement(1 - expected[0], 0)
            jt.core._set_tensor_frontend_type(jt.Var)
            if fail:
                raise ValueError("changed placement")
            return result

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def forward(self, value):
            if fail:
                with pytest.raises(ValueError, match="changed placement"):
                    self.inner(value)
                result = value * 3
            else:
                result = self.inner(value)
            assert jt.core._current_tensor_placement() == expected
            assert type(jt.ones(1)) is torch.Tensor
            return result + 1

    with jt.flag_scope(auto_graph_replay=0):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        result = Outer()(value)
        gradient, = torch.autograd.grad(result.sum(), value)
        for tensor in (result, gradient):
            tensor.sync()
            assert tensor.device.type == device
            assert tensor.location() == ("cpu" if device == "cpu" else "device")
        factor = 3 if fail else 2
        np.testing.assert_array_equal(result.detach().cpu().numpy(), [2 * factor + 1, 3 * factor + 1])
        np.testing.assert_array_equal(gradient.cpu().numpy(), [factor, factor])
    assert jt.core._current_tensor_placement() == before


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_variable_factories_follow_source_before_conversion(device):
    require_rng_device(device)

    class DeviceType(torch.nn.Module):
        def forward(self, value):
            return value.device.type

    with jt.flag_scope(use_cuda=int(device == "cuda"), backend_fallback="error"):
        data = np.array([1., 2.], dtype=np.float32)
        native = jt.array(data)
        assert type(native) is jt.Var and isinstance(native.device, str)
        alias = torch.as_tensor(native)
        assert type(alias) is torch.Tensor and DeviceType()(alias) == device
        alias.sync()
        assert alias.location() == ("device" if device == "cuda" else "cpu")
        assert alias.data_ptr() == native._mem_ptr_now
        assert torch.as_tensor(alias) is alias
        for factory in (torch.Tensor, torch.asarray):
            assert factory(native).data_ptr() == alias.data_ptr()
        for copied in (torch.tensor(native), torch.asarray(native, copy=True)):
            assert copied.device == alias.device and copied.data_ptr() != alias.data_ptr()
        assert isinstance(native.device, str)
        if device == "cuda":
            for source, target in ((native, "cpu"), (native.cpu(), "cuda")):
                for factory in (torch.as_tensor, torch.asarray, torch.tensor, torch.Tensor):
                    result = factory(source, dtype=torch.float64, device=target)
                    assert result.device.type == target and result.dtype == torch.float64
                    np.testing.assert_array_equal(result.detach().cpu().numpy(), data)
                with pytest.raises(ValueError, match="avoid copy"):
                    torch.asarray(source, device=target, copy=False)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_inverse_follows_explicit_tensor_device(device):
    from unittest.mock import patch
    from contextlib import nullcontext

    require_rng_device(device)
    data = np.array([[[2, 0, 4], [0, 3, 6], [0, 0, 1]]], np.float32)
    guard = (patch.object(jt, "numpy_code", side_effect=AssertionError("CUDA callback"))
             if device == "cuda" else nullcontext())
    with guard:
        x = torch.tensor(data, device=device, requires_grad=True)
        for inverse in (torch.inverse, torch.linalg.inv):
            result = inverse(x)
            assert result.device == x.device and result.dtype == x.dtype
            np.testing.assert_allclose(result.detach().cpu().numpy(), np.linalg.inv(data), atol=1e-6)


def test_asarray_current_cuda_no_copy(monkeypatch):
    from jittor.compat.torch import frontend

    require_rng_device("cuda")
    with jt.flag_scope(use_cuda=1):
        x = jt.array([1., 2.])
        x.sync()
        for target in (None, "cuda", f"cuda:{jt.current_device()}"):
            assert torch.asarray(x, device=target, copy=False).data_ptr() == x._mem_ptr_now
        with pytest.raises(ValueError, match="avoid copy"):
            torch.asarray(x, device="cpu", copy=False)

        # Exercise both cross-index comparisons on single-GPU builders.
        alias = torch.as_tensor(x)
        other = jt.current_device() + 1
        monkeypatch.setattr(frontend, "_backend_accel_info",
                            lambda core: ({"cuda"}, "cuda", {"cuda": other + 1}))
        with pytest.raises(ValueError, match="avoid copy"):
            torch.asarray(alias, device=f"cuda:{other}", copy=False)
        monkeypatch.setattr(jt.core, "current_device", lambda: other)
        with pytest.raises(ValueError, match="avoid copy"):
            torch.asarray(alias, device="cuda", copy=False)
        assert torch.asarray(alias, device=alias.device, copy=False).data_ptr() == alias.data_ptr()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_asarray_copy_preserves_history(device):
    require_rng_device(device)
    x = torch.tensor([1.], device=device, requires_grad=True)
    for target, dtype in [(device, x.dtype), ("cpu", torch.float64)]:
        y = torch.asarray(x * 2, dtype=dtype, device=target, copy=True, requires_grad=True)
        assert y.device.type == target and y.dtype == dtype
        assert torch.autograd.grad(y.sum(), x)[0].item() == 2
    assert not torch.asarray(x * 2, copy=True).requires_grad
