"""Medium CUDA products keep ordinary Linear values and every derivative."""
import cProfile
import importlib
from unittest import mock

import numpy as np
import pytest
import torch
import jittor as jt


def _count_native_linear_frames(fn):
    owner = importlib.import_module("jittor.nn.functional.linear")
    profile = cProfile.Profile()
    profile.enable()
    try:
        result = fn()
    finally:
        profile.disable()
    count = sum(
        entry.callcount
        for entry in profile.getstats()
        if entry.code is owner._NATIVE_LINEAR_FUNCTION.__code__
    )
    return result, count


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("features", [(768, 768), (768, 3072)])
def test_medium_product_avoids_the_tuner_context_and_keeps_all_gradients(bias, features):
    if not torch.cuda.is_available() or not getattr(jt.compiler, "is_cuda", False):
        pytest.skip("CUDA kernel-selection policy requires an allocated CUDA build")
    rng = np.random.default_rng(73)
    cin, cout = features
    # A medium product above the former floor, below the tuned-route floor.
    # Binary fractions keep the independent FP64 oracle well-conditioned.
    values = rng.integers(-2, 3, (1024, cin)).astype("float32") / 32
    weights = rng.integers(-2, 3, (cout, cin)).astype("float32") / 32
    cotangent = rng.integers(-2, 3, (1024, cout)).astype("float32") / 32
    offset = rng.integers(-2, 3, (cout,)).astype("float32") / 32
    lt = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    with jt.flag_scope(auto_graph_replay=0, backend_fallback="error",
                       float32_matmul_precision="highest"):
        layer = torch.nn.Linear(cin, cout, bias=bias).to("cuda")
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(weights, device="cuda"))
            if bias:
                layer.bias.copy_(torch.tensor(offset, device="cuda"))
        x = torch.tensor(values, device="cuda", requires_grad=True)
        outer = torch.nn.Sequential(layer)
        with mock.patch.object(lt._LtLinearProduct, "apply",
                side_effect=AssertionError("Medium product entered the costly tuner context")):
            output = outer(x)
            target = (output * torch.tensor(cotangent, device="cuda")).sum()
            targets = [x, layer.weight] + ([layer.bias] if bias else [])
            gradients = torch.autograd.grad(target, targets)
            jt.sync_all(True)
        v, w, g = (a.astype("float64") for a in (values, weights, cotangent))
        expected = [v @ w.T + (offset if bias else 0), g @ w, g.T @ v]
        if bias:
            expected.append(g.sum(axis=0))
        for actual, reference in zip([output, *gradients], expected):
            actual.sync()
            assert actual.device.type == "cuda" and actual.location() == "device"
            np.testing.assert_allclose(actual.detach().cpu().numpy(), reference,
                                       rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_functional_linear_bias_at_training_threshold(dtype):
    if not torch.cuda.is_available() or not getattr(jt.compiler, "is_cuda", False):
        pytest.skip("requires CUDA")
    # At 64 rows and 512 features, a biased FP32 product can use the fused
    # constructor. Half products must keep their own forward and VJP paths.
    rng = np.random.default_rng(34)

    def values(shape):
        return rng.integers(-1, 2, shape).astype("float32") / 8

    x, w, b, g = values((64, 512)), values((512, 512)), values(512), values((64, 512))
    with jt.flag_scope(auto_graph_replay=0, backend_fallback="error",
                       float32_matmul_precision="highest"):
        inputs = [torch.tensor(v, device="cuda", dtype=dtype, requires_grad=True)
                  for v in (x, w, b)]
        result = torch.nn.functional.linear(*inputs)
        seed = torch.tensor(g, device="cuda", dtype=dtype)
        grads = torch.autograd.grad((result * seed).sum(), inputs)
        jt.sync([result, *grads], True)
        expected = [x @ w.T + b, g @ w, g.T @ x, g.sum(axis=0)]
        for tensor, reference in zip([result, *grads], expected):
            assert tensor.dtype == dtype
            assert tensor.device.type == "cuda" and tensor.location() == "device"
            np.testing.assert_array_equal(tensor.detach().float().cpu().numpy(), reference)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("mode", ["module", "functional"])
def test_medium_fp32_product_hits_native_cpp_training_fastpath(bias, mode):
    """Medium FP32 products (2^28 <= rows*cin*cout < 2^32) must stay on the
    native C++ dispatch path instead of falling back to Python linear()."""
    if not torch.cuda.is_available() or not getattr(jt.compiler, "is_cuda", False):
        pytest.skip("CUDA build and allocated CUDA device required")
    rng = np.random.default_rng(91)
    cin, cout = 768, 3072  # 1024 * 768 * 3072 = 2.42e9 (between 2^28 and 2^32)
    values = rng.integers(-2, 3, (1024, cin)).astype("float32") / 32
    weights = rng.integers(-2, 3, (cout, cin)).astype("float32") / 32
    offset = rng.integers(-2, 3, (cout,)).astype("float32") / 32
    cotangent = rng.integers(-2, 3, (1024, cout)).astype("float32") / 32

    with jt.flag_scope(auto_graph_replay=0, backend_fallback="error",
                       float32_matmul_precision="highest"):
        x = torch.tensor(values, device="cuda", requires_grad=True)
        if mode == "module":
            layer = torch.nn.Linear(cin, cout, bias=bias).to("cuda")
            with torch.no_grad():
                layer.weight.copy_(torch.tensor(weights, device="cuda"))
                if bias:
                    layer.bias.copy_(torch.tensor(offset, device="cuda"))
            outer = torch.nn.Sequential(layer)
            # Warm up once so the module is published onto the native C++ call path.
            outer(x).sum().item()
            w_ref = layer.weight
            b_ref = layer.bias if bias else None
            output, frames = _count_native_linear_frames(lambda: outer(x))
        else:
            w_ref = torch.tensor(weights, device="cuda", requires_grad=True)
            b_ref = torch.tensor(offset, device="cuda", requires_grad=True) if bias else None
            output, frames = _count_native_linear_frames(
                lambda: torch.nn.functional.linear(x, w_ref, b_ref)
            )
        assert frames == 0, f"Expected 0 Python linear frames for {mode} (bias={bias}), got {frames}"

        targets = [x, w_ref] + ([b_ref] if bias else [])
        grads = torch.autograd.grad(
            (output * torch.tensor(cotangent, device="cuda")).sum(), targets
        )
        jt.sync([output, *grads], True)
        v, w, g = (a.astype("float64") for a in (values, weights, cotangent))
        expected = [v @ w.T + (offset if bias else 0), g @ w, g.T @ v]
        if bias:
            expected.append(g.sum(axis=0))
        for actual, reference in zip([output, *grads], expected):
            np.testing.assert_allclose(actual.detach().cpu().numpy(), reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mode", ["module", "functional"])
def test_medium_bf16_nobias_product_hits_native_cpp_training_fastpath(mode):
    """Medium bias-free BF16 products (2^28 <= rows*cin*cout < 2^33) stay on C++ fastpath."""
    if not torch.cuda.is_available() or not getattr(jt.compiler, "is_cuda", False):
        pytest.skip("CUDA build and allocated CUDA device required")
    rng = np.random.default_rng(92)
    cin, cout = 768, 3072  # 1024 * 768 * 3072 = 2.42e9 (between 2^28 and 2^33)
    values = rng.integers(-2, 3, (1024, cin)).astype("float32") / 16
    weights = rng.integers(-2, 3, (cout, cin)).astype("float32") / 16

    with jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
        x = torch.tensor(values, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        if mode == "module":
            layer = torch.nn.Linear(cin, cout, bias=False).to(device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                layer.weight.copy_(torch.tensor(weights, device="cuda", dtype=torch.bfloat16))
            outer = torch.nn.Sequential(layer)
            outer(x).sum().item()
            w_ref = layer.weight
            output, frames = _count_native_linear_frames(lambda: outer(x))
        else:
            w_ref = torch.tensor(weights, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            output, frames = _count_native_linear_frames(
                lambda: torch.nn.functional.linear(x, w_ref, None)
            )
        assert frames == 0, f"Expected 0 Python linear frames for bf16 nobias {mode}, got {frames}"
        gx, gw = torch.autograd.grad(output.float().sum(), [x, w_ref])
        jt.sync([output, gx, gw], True)
        assert output.dtype == torch.bfloat16 and gx.dtype == torch.bfloat16 and gw.dtype == torch.bfloat16


def test_patching_lt_linear_product_thresholds_invalidates_cpp_shortcut(monkeypatch):
    """Patching _MIN_PRODUCT_FP32 or _MIN_PRODUCT_BF16_NO_BIAS at runtime must
    invalidate standard_linear_bindings so the C++ shortcut falls back to Python."""
    if not torch.cuda.is_available() or not getattr(jt.compiler, "is_cuda", False):
        pytest.skip("CUDA build and allocated CUDA device required")
    lt = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    with jt.flag_scope(auto_graph_replay=0, backend_fallback="error",
                       float32_matmul_precision="highest"):
        for dtype, bias, attr in (
            (torch.float32, True, "_MIN_PRODUCT_FP32"),
            (torch.bfloat16, False, "_MIN_PRODUCT_BF16_NO_BIAS"),
        ):
            layer = torch.nn.Linear(768, 3072, bias=bias).to(device="cuda", dtype=dtype)
            outer = torch.nn.Sequential(layer)
            x = torch.ones((1024, 768), device="cuda", dtype=dtype, requires_grad=True)
            outer(x).float().sum().item()
            _, frames_fast = _count_native_linear_frames(lambda: outer(x))
            assert frames_fast == 0
            with monkeypatch.context() as m:
                m.setattr(lt, attr, 1 << 28)
                _, frames_patched = _count_native_linear_frames(lambda: outer(x))
                assert frames_patched == 1, f"Patching {attr} failed to invalidate C++ shortcut"
            _, frames_restored = _count_native_linear_frames(lambda: outer(x))
            assert frames_restored == 0
