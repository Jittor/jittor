"""Native domain dispatch follows the runtime target and keeps kernel identities."""

from _helpers import capability as _test_capability

import importlib
import math
from types import SimpleNamespace

import jittor as jt
import numpy as np
import pytest

from jittor._runtime.dispatch import dispatch_context, select_kernel


def test_gamma_legacy_accelerators_keep_typed_kernel_registration(monkeypatch):
    gamma = importlib.import_module("jittor.math_util.gamma")
    dispatch = importlib.import_module("jittor._runtime.dispatch")
    # CUDA's typed fast wrappers retain their original kernel when the
    # extension declines. The two legacy backends keep their own typed route.
    # Float64 remains native; polygamma has only a float32 device kernel.
    composite = (gamma._lgamma_composite, gamma._digamma_composite,
                 gamma._polygamma_composite)
    legacy_rows = {
        "float32": (gamma._gamma_cuda, gamma._digamma_cuda, gamma._polygamma_cuda),
        "float64": (gamma._gamma_cuda, gamma._digamma_cuda, gamma._polygamma_composite),
        "float16": composite,
        "bfloat16": composite,
    }
    fast = gamma._cuda_gamma
    cuda_rows = {
        "float32": (fast._fast_lgamma_cuda, fast._fast_digamma_cuda, gamma._polygamma_cuda),
        "float64": legacy_rows["float64"],
        "float16": (fast._fast_lgamma_cuda, fast._fast_digamma_cuda, gamma._polygamma_composite),
        "bfloat16": (fast._fast_lgamma_cuda, fast._fast_digamma_cuda, gamma._polygamma_composite),
    }
    for backend in ("cuda", "rocm_legacy", "corex_legacy"):
        rows = cuda_rows if backend == "cuda" else legacy_rows
        for dtype, expected in rows.items():
            context = dispatch.DispatchContext(backend, 0, (dtype,))
            monkeypatch.setattr(dispatch, "dispatch_context", lambda *args, **kwargs: context)
            for operation, kernel in zip(("lgamma", "digamma", "polygamma"), expected):
                assert dispatch.select_kernel("math." + operation) is kernel, (backend, dtype, operation)


def test_legacy_accelerators_share_misc_raw_kernels_and_fft_mode_guard(monkeypatch):
    tensor_ops = importlib.import_module("jittor.misc.tensor_ops")
    legacy = importlib.import_module("jittor.nn.legacy_complex")
    dispatch = importlib.import_module("jittor._runtime.dispatch")
    implementations = {
        "misc.repeat_interleave_dim0": tensor_ops._repeat_interleave_dim0_cuda.__wrapped__,
        "misc.stack_no_grad": tensor_ops._stack_no_grad_cuda_fast.__wrapped__,
        "misc.unbind_no_grad": tensor_ops._unbind_no_grad_cuda_fast.__wrapped__,
        "misc.unique_code": tensor_ops._unique_code_cuda,
        "misc.scan_2d": tensor_ops._scan_2d_cuda,
        "nn.legacy_fft2": legacy._fft2_cuda,
    }
    for backend in ("cuda", "rocm_legacy", "corex_legacy"):
        for operation, implementation in implementations.items():
            assert dispatch.registered_kernel(operation, backend) is implementation
        context = dispatch.DispatchContext(backend, 0, ("float32",))
        monkeypatch.setattr(dispatch, "dispatch_context", lambda *args, **kwargs: context)
        runtime = SimpleNamespace(use_cuda=1)
        monkeypatch.setattr(jt, "runtime", runtime)
        assert dispatch.select_kernel("nn.legacy_fft2", None) is legacy._fft2_cuda
        runtime.use_cuda = 2
        assert dispatch.select_kernel("nn.legacy_fft2", None) is None


def test_cpu_domain_kernel_choices_and_values():
    gamma = importlib.import_module("jittor.math_util.gamma")
    tensor_ops = importlib.import_module("jittor.misc.tensor_ops")
    with jt.flag_scope(use_cuda=0):
        x = jt.array([0.5, 1.5, 3.0], dtype="float32")
        assert dispatch_context(x).backend == "cpu"
        assert select_kernel("math.lgamma", x) is gamma._gamma_cpu
        assert select_kernel("misc.scan_2d", x, False) is tensor_ops._scan_2d_cpu
        assert select_kernel("misc.stack_no_grad", (x, x), 0) is None
        np.testing.assert_allclose(
            gamma.lgamma.apply(x).numpy(), [math.lgamma(v) for v in (0.5, 1.5, 3.0)],
            rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(jt.cumsum(x, 0).numpy(), [0.5, 2.0, 5.0])


def test_fft_cache_uses_tensor_device_and_reuses_matrices():
    fft = importlib.import_module("jittor.fft")
    with jt.flag_scope(use_cuda=0):
        x = jt.array([1.0, 2.0, 3.0, 4.0])
        first = fft._dft_mats(4, False, x)
        second = fft._dft_mats(4, False, x)
        assert first is second
        context = dispatch_context(x)
        assert (4, False, str(x.dtype), context.backend, context.device_id) in fft._dft_mat_cache
        double = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float64")
        double_first = fft._dft_mats(4, False, double)
        assert double_first is fft._dft_mats(4, False, double)
        assert double_first is not first
        assert (4, False, str(double.dtype), context.backend, context.device_id) in fft._dft_mat_cache
        assert fft._dft_mats(4, False, x) is first
        assert all(str(value.dtype) == "float64" for value in double_first)
        actual = fft.fft(x)
        np.testing.assert_allclose(actual.real.numpy(), np.fft.fft([1, 2, 3, 4]).real,
                                   atol=1e-5)
        np.testing.assert_allclose(actual.imag.numpy(), np.fft.fft([1, 2, 3, 4]).imag,
                                   atol=1e-5)


@pytest.mark.skipif(not _test_capability.check_accelerator('cuda', backend=jt).enabled or not jt.compiler.is_cuda, reason="requires CUDA")
def test_cpu_tensor_can_feed_the_cuda_runtime_target():
    gamma = importlib.import_module("jittor.math_util.gamma")
    tensor_ops = importlib.import_module("jittor.misc.tensor_ops")
    with jt.flag_scope(use_cuda=0):
        x = jt.array([1.0, 2.0, 3.0])
        x.sync()
        assert x.location() == "cpu"
    with jt.flag_scope(use_cuda=1):
        assert dispatch_context(x).backend == "cuda"
        assert select_kernel("math.lgamma", x) is gamma._cuda_gamma._fast_lgamma_cuda
        assert select_kernel("misc.scan_2d", x, False) is tensor_ops._scan_2d_cuda
        result = jt.cumsum(x, 0)
        result.sync()
        assert result.location() == "device"
        np.testing.assert_allclose(result.numpy(), [1.0, 3.0, 6.0])


@pytest.mark.skipif(not _test_capability.check_accelerator('cuda', backend=jt).enabled or not jt.compiler.is_cuda, reason="requires CUDA")
def test_cuda_gamma_kernels_follow_the_element_type():
    gamma = importlib.import_module("jittor.math_util.gamma")
    with jt.flag_scope(use_cuda=1):
        single = jt.array([0.5, 1.5, 3.0], dtype="float32")
        double = single.float64()
        assert dispatch_context(single).backend == "cuda"
        assert select_kernel("math.lgamma", single) is gamma._cuda_gamma._fast_lgamma_cuda
        # lgamma/digamma follow the Var's width (37256905); polygamma's CUDA
        # kernel is still a `float*` one, so a double Var keeps the composite.
        assert select_kernel("math.lgamma", double) is gamma._gamma_cuda
        assert select_kernel("math.digamma", double) is gamma._digamma_cuda
        assert select_kernel("math.polygamma", double) is gamma._polygamma_composite
        np.testing.assert_allclose(
            gamma.lgamma.apply(single).numpy(), [math.lgamma(v) for v in (0.5, 1.5, 3.0)],
            rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            gamma.lgamma.apply(double).numpy(), [math.lgamma(v) for v in (0.5, 1.5, 3.0)],
            rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name,operation,original", [
    ("_fast_lgamma_cuda", 25, "_gamma_cuda"),
    ("_fast_digamma_cuda", 26, "_digamma_cuda"),
])
def test_gamma_cuda_fast_wrappers_preserve_provider_and_decline_route(monkeypatch, name, operation, original):
    backend = importlib.import_module("jittor.backends.cuda.kernels.math.gamma")
    owner, value, fast_result, original_result = object(), object(), object(), object()
    calls = []
    def fast(x, op, p0, p1, flag):
        calls.append((x, op, p0, p1, flag))
        return fast_result
    def typed(previous_owner, x):
        assert previous_owner is owner and x is value
        calls.append("typed")
        return original_result
    monkeypatch.setattr(backend, "_BACKEND_UNARY_EXT", fast)
    monkeypatch.setattr(backend, original, typed)
    function = getattr(backend, name)
    assert function(owner, value) is fast_result
    assert calls == [(value, operation, 0.0, 0.0, 0)]
    monkeypatch.setattr(backend, "_BACKEND_UNARY_EXT", lambda *args: None)
    assert function(owner, value) is original_result
    assert calls[-1] == "typed"
