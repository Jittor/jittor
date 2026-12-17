"""CUDA source reuse across changing attention and vocabulary shapes."""

from pathlib import Path

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor.backends.cuda.kernels.nn import softmax_cuda as sm


WIDTHS = (17, 31, 33, 63, 64, 65, 113, 125, 127, 128, 129, 240, 250, 251, 255,
          256, 257, 262, 273, 384, 509, 512, 513, 750, 768, 1000, 1021, 1024)


def _check(rng, cls, shape, dtype, log, zero):
    raw = rng.standard_normal(shape, dtype=np.float32)
    raw[0] = -np.inf
    raw[1, ::3] = -np.inf
    x = jt.array(raw).cast(dtype)
    g = jt.array(rng.standard_normal(shape, dtype=np.float32)).cast(dtype)
    # Exercise the generated kernels even when the native fast op is eligible.
    op = cls()
    y = op.execute(x)
    dx = op.grad(g)
    dx.sync()
    assert y.location() == dx.location() == "device"
    a, b, out, grad = [v.float32().numpy().astype(np.float64) for v in (x, g, y, dx)]
    with np.errstate(invalid="ignore"):
        shifted = a - a.max(-1, keepdims=True)
        total = np.exp(shifted).sum(-1, keepdims=True)
        expected = shifted - np.log(total) if log else np.exp(shifted) / total
    if zero and not log:
        expected[0] = 0
    # Backward consumes the rounded saved tensor, including for low-precision log.
    if log:
        derivative = b - np.exp(out) * b.sum(-1, keepdims=True)
    else:
        derivative = out * (b - (out * b).sum(-1, keepdims=True))
    tol = {"float32": 2e-6, "float16": 1e-3, "bfloat16": 8e-3}[dtype]
    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol if log else tol / shape[-1])
    np.testing.assert_allclose(grad, derivative, rtol=tol, atol=2e-6 if log else 2e-7)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("log,zero", [(False, True), (False, False), (True, False)])
def test_dynamic_attention(dtype, log, zero):
    require_accelerator("cuda")
    rng = np.random.default_rng(753)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        jit = Path(jt.compiler.cache_path) / "jit"
        cls = sm._softmax_v1_cls(WIDTHS[0], log, zero)
        for i, width in enumerate(WIDTHS):
            assert sm._softmax_v1_cls(width, log, zero) is cls
            rows = 4097 if width in (17, 63, 113, 240) else 3 + i
            _check(rng, cls, (rows, width), dtype, log, zero)
            if i == 0:
                warm = set(jit.glob("code__*.so"))
                assert warm
        assert not set(jit.glob("code__*.so")) - warm
        # A wider scalar register bucket also tolerates partial final groups.
        wide = sm._softmax_v1_cls(1025, log, zero)
        assert sm._softmax_v1_cls(1531, log, zero) is wide
        _check(rng, wide, (7, 1025), dtype, log, zero)


@pytest.mark.parametrize("log", [False, True])
def test_dynamic_vocabulary_rows(log):
    require_accelerator("cuda")
    rng = np.random.default_rng(121)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        jit = Path(jt.compiler.cache_path) / "jit"
        cls = sm._softmax_streaming_cls(512, log)
        for rows in (9, 13, 17):
            _check(rng, cls, (rows, 151936), "float32", log, False)
            if rows == 9:
                warm = set(jit.glob("code__*.so"))
                assert warm
        assert not set(jit.glob("code__*.so")) - warm


def test_scaled_inference():
    require_accelerator("cuda")
    rng = np.random.default_rng(241)
    with jt.flag_scope(use_cuda=1, backend_fallback="error", no_grad=1):
        for width, scale in ((240, 0.5), (257, -0.25), (512, 0.125), (1021, 1.5)):
            values = rng.standard_normal((13, width), dtype=np.float32)
            x = jt.array(values).sync()
            cls = sm._softmax_v1_cls(width)
            actual = cls.inference(x * scale)
            expected = cls.inference(jt.array(values * scale).sync())
            actual.sync()
            assert actual.location() == "device"
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
