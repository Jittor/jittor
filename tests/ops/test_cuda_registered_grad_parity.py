"""Registered generic CUDA gradients match the same graph run on CPU."""
import numpy as np
import pytest
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

import jittor.backends.cuda.kernels.nn.resize_cuda as resize_cuda
import jittor.backends.cuda.kernels.pooling.avg_pool_cuda as avg_pool_cuda


def _run_pair(monkeypatch, module, gradient_name, x_np, apply, weight_np):
    # CPU reference: the same public Jittor operation and exact input graph.
    with jt.flag_scope(use_cuda=0, no_grad=0), forbid_backend_fallbacks():
        x_cpu = jt.array(x_np)
        x_cpu.start_grad()
        y_cpu = apply(x_cpu)
        g_cpu = jt.grad((y_cpu * jt.array(weight_np)).sum(), x_cpu)
        y_cpu.sync()
        g_cpu.sync()
        y_ref = y_cpu.numpy()
        g_ref = g_cpu.numpy()

    seen = []
    real_gradient_class = getattr(module, gradient_name)

    def observed_gradient_factory(*args, **kwargs):
        seen.append((args, kwargs))
        return real_gradient_class(*args, **kwargs)

    # The optional fused path must decline so the registered generic kernel runs.
    # This remains a callable because the production wrapper invokes it directly.
    if module is avg_pool_cuda:
        monkeypatch.setattr(module, "_BACKEND_AVG_POOL", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, gradient_name, observed_gradient_factory)

    with jt.flag_scope(use_cuda=1, no_grad=0), forbid_backend_fallbacks():
        x_cuda = jt.array(x_np)
        x_cuda.start_grad()
        y_cuda = apply(x_cuda)
        g_cuda = jt.grad((y_cuda * jt.array(weight_np)).sum(), x_cuda)
        y_cuda.sync()
        g_cuda.sync()
        assert y_cuda.location() == "device"
        assert g_cuda.location() == "device"
        np.testing.assert_allclose(y_cuda.numpy(), y_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g_cuda.numpy(), g_ref, rtol=1e-12, atol=1e-12)
    assert len(seen) == 1, "%s callback was not reached exactly once" % gradient_name


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_adaptive_avg_pool2d_backward_matches_cpu(monkeypatch):
    x = (np.arange(15, dtype=np.float64).reshape(1, 1, 3, 5) - 4.0) / 7.0
    weight = (np.arange(6, dtype=np.float64).reshape(1, 1, 2, 3) + 1.0) / 5.0
    _run_pair(
        monkeypatch, avg_pool_cuda, "_AdaptiveAvgPool2dBwdCuda", x,
        lambda value: jt.nn.adaptive_avg_pool2d(value, (2, 3)), weight,
    )


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_avg_pool2d_backward_matches_cpu(monkeypatch):
    x = (np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4) - 6.0) / 9.0
    weight = (np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4) - 2.0) / 8.0
    _run_pair(
        monkeypatch, avg_pool_cuda, "_AvgPool2dBwdCuda", x,
        lambda value: jt.nn.avg_pool2d(
            value, kernel_size=3, stride=1, padding=1, count_include_pad=False
        ),
        weight,
    )


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_avg_pool3d_backward_matches_cpu(monkeypatch):
    x = (np.arange(64, dtype=np.float64).reshape(1, 1, 4, 4, 4) - 25.0) / 13.0
    weight = (np.arange(8, dtype=np.float64).reshape(1, 1, 2, 2, 2) - 3.0) / 17.0
    _run_pair(
        monkeypatch, avg_pool_cuda, "_AvgPool3dBwdCuda", x,
        lambda value: jt.nn.avg_pool3d(
            value, kernel_size=3, stride=2, padding=1, count_include_pad=False
        ),
        weight,
    )


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_bilinear_resize_backward_matches_cpu(monkeypatch):
    x = (np.arange(4, dtype=np.float64).reshape(1, 1, 2, 2) - 1.0) / 3.0
    weight = (np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4) - 5.0) / 11.0
    _run_pair(
        monkeypatch, resize_cuda, "_ResizeBilinear2dBwdCuda", x,
        lambda value: jt.nn.resize(
            value, (4, 4), mode="bilinear", align_corners=False
        ),
        weight,
    )
