"""Numerical and storage contracts for multi-tensor gradient clipping."""

from contextlib import nullcontext
import math

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch
from _device_assertions import DEVICES, require_physical_device, require_residency


@pytest.fixture(params=DEVICES)
def device(request):
    physical_device = require_physical_device(request.param)
    accelerator = physical_device != "cpu"
    guard = forbid_backend_fallbacks() if accelerator else nullcontext()
    with jt.flag_scope(use_cuda=int(accelerator)), guard:
        yield physical_device
        jt.sync_all(True)


@pytest.mark.parametrize("order", [1., 2., math.inf, 3.5])
def test_clip_many_gradients(device, order, monkeypatch):
    # Cross multiple CUDA launch boundaries and leave a missing gradient.
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    params = [torch.nn.Parameter(torch.zeros(7, device=device, dtype=dtypes[i % 3]))
              for i in range(323)]
    opt = torch.optim.AdamW(params)
    values = np.arange(322 * 7).reshape(322, 7) % 11 - 5
    grads = []
    for p, row in zip(params, values):
        p.grad = torch.tensor(row.tolist(), device=device, dtype=p.dtype)
        grads.append(p.grad)
    jt.sync_all(True)
    expected = np.linalg.norm(values.ravel(), ord=order)
    limit = expected * 0.375
    if device != "cpu" and order != 3.5:
        def reject_concat(*args, **kwargs):
            pytest.fail("batch clipping concatenated the gradients")
        monkeypatch.setattr(jt, "concat", reject_concat)

    norm = torch.nn.utils.clip_grad_norm_(iter(params), limit, norm_type=order)
    assert isinstance(norm, torch.Tensor) and norm.dtype == torch.float32
    require_residency(norm, device)
    for grad in grads:
        require_residency(grad, device)
    assert norm.item() == pytest.approx(expected, rel=2e-5)
    assert params[-1].grad is None
    assert all(p.grad is g is slot for p, g, slot in
               zip(params, grads, opt.param_groups[0]["grads"]))
    actual = np.stack([g.detach().float().cpu().numpy() for g in grads])
    np.testing.assert_allclose(actual, values * (limit / (expected + 1e-6)), atol=2e-5)


@pytest.mark.parametrize("order", [1., 2., math.inf])
def test_clip_strided_gradient_and_pending_read(device, order):
    base = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device=device)
    grads = [torch.tensor([3.], device=device), base.t(), torch.tensor([-4.], device=device)]
    params = [torch.nn.Parameter(torch.zeros_like(g)) for g in grads]
    for p, g in zip(params, grads):
        p.grad = g
    assert not grads[1].is_contiguous()
    pending = grads[0] * 2
    expected = np.linalg.norm([3, 1, 2, 3, 4, 5, 6, -4], ord=order)
    total = torch.nn.utils.clip_grad_norm_(params, 2., order, error_if_nonfinite=True)
    assert total.item() == pytest.approx(expected)
    assert pending.item() == 6
    assert all(p.grad is g for p, g in zip(params, grads))
    factor = 2. / (expected + 1e-6)
    np.testing.assert_allclose(base.cpu().numpy(), np.arange(1, 7).reshape(2, 3) * factor, rtol=1e-5)
    assert grads[0].item() == pytest.approx(3 * factor)
    assert grads[2].item() == pytest.approx(-4 * factor)


@pytest.mark.parametrize("order", [1., 2., math.inf])
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_clip_nonfinite_before_write(device, order, bad):
    a, b = [torch.nn.Parameter(torch.zeros(2, device=device)) for _ in range(2)]
    a.grad = torch.tensor([3., 4.], device=device)
    b.grad = torch.tensor([bad, 1.], device=device)
    jt.sync_all(True)
    with pytest.raises(RuntimeError, match="non-finite"):
        torch.nn.utils.clip_grad_norm_([a, b], 1., order, error_if_nonfinite=True)
    np.testing.assert_array_equal(a.grad.cpu().numpy(), [3., 4.])
    total = torch.nn.utils.clip_grad_norm_([a, b], 1., order)
    if math.isnan(bad):
        assert math.isnan(total.item())
        assert np.isnan(a.grad.cpu().numpy()).all()
    else:
        assert total.item() == math.inf
        np.testing.assert_array_equal(a.grad.cpu().numpy(), [0., 0.])


def test_clip_zero_and_empty(device):
    assert torch.nn.utils.clip_grad_norm_([], 1.).item() == 0
    p = torch.nn.Parameter(torch.zeros(3, device=device))
    p.grad = g = torch.zeros_like(p)
    assert torch.nn.utils.clip_grad_norm_(p, 1.).item() == 0
    assert p.grad is g
    np.testing.assert_array_equal(g.cpu().numpy(), [0., 0., 0.])


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA unavailable")
@pytest.mark.parametrize("order, expected", [(1., 7.), (2., 5.), (math.inf, 4.)])
def test_clip_cpu_and_cuda(order, expected):
    with jt.flag_scope(use_cuda=1):
        params = []
        for device, value in (("cpu", 3.), ("cuda", 4.)):
            p = torch.nn.Parameter(torch.zeros(1, device=device))
            p.grad = torch.tensor([value], device=device)
            params.append(p)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., order)
        assert norm.device.type == "cpu"
        assert norm.item() == pytest.approx(expected)
        for p, value in zip(params, [3., 4.]):
            assert p.grad.device == p.device
            assert p.grad.item() == pytest.approx(value / (expected + 1e-6))


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA unavailable")
@pytest.mark.parametrize("order, expected", [(1., 12.), (math.inf, 4.)])
def test_clip_compiled_cuda(order, expected):
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        params = [torch.zeros(2, device="cuda") for _ in range(2)]
        for p in params:
            p.grad = torch.zeros_like(p)

        def step():
            params[0].grad.fill_(2.)
            params[1].grad.fill_(4.)
            return torch.nn.utils.clip_grad_norm_(params, 1., order)

        compiled = torch.compile(step, mode="reduce-overhead")
        for _ in range(4):
            assert compiled().item() == pytest.approx(expected)
            assert params[1].grad[0].item() == pytest.approx(4. / (expected + 1e-6))


def test_clip_half_l1_overflow(device):
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16, device=device))
    p.grad = torch.tensor([40000., 40000.], dtype=torch.float16, device=device)
    jt.sync_all(True)
    norm = torch.nn.utils.clip_grad_norm_(p, 40000., 1.)
    assert norm.dtype == torch.float16 and norm.item() == math.inf
    np.testing.assert_array_equal(p.grad.float().cpu().numpy(), [0., 0.])


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA unavailable")
@pytest.mark.parametrize("order, expected", [(1., 4096.), (2., 64.), (math.inf, 1.)])
@pytest.mark.parametrize("strict", [False, True])
def test_clip_overlapping_dlpack_gradients(order, expected, strict):
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks(), torch.no_grad():
        owner = torch.ones(2052, device="cuda")
        # Each import has its own storage identity and zero storage offset.
        grads = [torch.from_dlpack(owner[i:i + 2048], copy=False) for i in (0, 4)]
        params = [torch.nn.Parameter(torch.zeros_like(g)) for g in grads]
        for p, g in zip(params, grads):
            p.grad = g
        jt.sync_all(True)
        pointers = [owner.data_ptr(), owner.data_ptr() + 16]
        assert [g.data_ptr() for g in grads] == pointers
        limit = expected / 2
        total = torch.nn.utils.clip_grad_norm_(
            params, limit, order, error_if_nonfinite=strict)
        jt.sync_all(True)
        assert total.item() == pytest.approx(expected)
        assert [p.grad.data_ptr() for p in params] == pointers
        reference = np.ones(2052, dtype=np.float32)
        for i in (0, 4):
            reference[i:i + 2048] *= limit / (expected + 1e-6)
        np.testing.assert_allclose(owner.cpu().numpy(), reference, rtol=1e-6)


def test_unified_eager_adamw_and_clip_reject_proxy_and_dispatch_mode(device):
    from torch.utils._python_dispatch import TorchDispatchMode
    from jittor._runtime.dispatch import override_kernel
    from jittor.backends.cuda.kernels.optim import fused_adamw_cuda
    from jittor.optim.algorithms import adam as native_adam

    class _ProxyProvider:
        def __init__(self, target):
            self._target = target
            self.calls = 0

        def __getattr__(self, name):
            return getattr(self._target, name)

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return self._target(*args, **kwargs)

    class _NoopDispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    p = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float32, device=device))
    g = torch.tensor([0.6, 0.8], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW([p], lr=1e-2, weight_decay=0.01)
    p.grad = g
    opt.step()
    jt.sync_all(True)
    state = opt.state[p]
    entries = [(p, state["exp_avg"], state["exp_avg_sq"], g, 1)]

    is_acl = (jt.core.dispatch_context([p])[0] == "acl")
    builtin = (
        native_adam._acl_fused_adamw_updates
        if is_acl
        else fused_adamw_cuda._cuda_fused_adamw_updates
    )
    assert (
        native_adam._acl_fused_adamw_updates._builtin_acl_fused_adamw_identity
        is native_adam._acl_fused_adamw_updates
    )
    proxy = _ProxyProvider(builtin)

    with torch.no_grad():
        if device != "cpu" and not jt.compiler.has_rocm:
            assert jt.core._try_eager_fused_adamw(
                entries, 1e-2, 0.9, 0.999, 0.01, 1e-8, False, False, builtin)
            assert jt.core._try_eager_clip_grad_norm(
                [g], 2.5, 1e-6, type(g), 2.0) is not None

        assert not jt.core._try_eager_fused_adamw(
            entries, 1e-2, 0.9, 0.999, 0.01, 1e-8, False, False, proxy)

        with _NoopDispatchMode():
            assert not jt.core._try_eager_fused_adamw(
                entries, 1e-2, 0.9, 0.999, 0.01, 1e-8, False, False, builtin)
            assert jt.core._try_eager_clip_grad_norm(
                [g], 2.5, 1e-6, type(g), 2.0) is None

    if device != "cpu" and not jt.compiler.has_rocm:
        backend_name = "acl" if is_acl else "cuda"
        supports_fn = native_adam._supports_acl_fused_adamw if is_acl else fused_adamw_cuda._supports
        with override_kernel("optim.adamw_fused", backend_name, proxy, supports=supports_fn):
            p.grad = torch.tensor([0.6, 0.8], dtype=torch.float32, device=device)
            jt.sync_all(True)
            opt.step()
            jt.sync_all(True)
        assert proxy.calls == 1
