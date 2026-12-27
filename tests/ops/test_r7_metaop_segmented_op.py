"""Packed forward, native adjoints, and independent numerical references."""

import os

import jittor as jt
import numpy as np
import pytest

from _helpers import capability, torch_runtime
from jittor._runtime.fallback import forbid_backend_fallbacks


MODES = ("sum", "mean", "max", "min", "softmax")
DTYPES = ("float32", "float16", "bfloat16", "float64")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda")), forbid_backend_fallbacks():
        yield request.param


def _read(x, device):
    x.sync()
    if x.numel():
        assert x.location() == ("device" if device == "cuda" else "cpu")
    return (x.float32() if str(x.dtype) == "bfloat16" else x).numpy()


def _reference(a, offsets, mode):
    if mode == "softmax":
        out = np.empty_like(a)
    else:
        out = np.empty((len(offsets) - 1,) + a.shape[1:], a.dtype)
    for s, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        part = a[lo:hi]
        if not len(part):
            if mode != "softmax":
                out[s] = {"max": -np.inf, "min": np.inf}.get(mode, 0)
        elif mode == "softmax":
            z = np.exp(part - part.max(axis=0))
            out[lo:hi] = z / z.sum(axis=0)
        else:
            out[s] = getattr(part, mode)(axis=0)
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("index", ["int32", "int64"])
@pytest.mark.parametrize("shape", [(), (7,), (16,), (8, 8), (128,), (768,), (4096,)])
def test_skewed(device, dtype, index, shape):
    offsets = np.cumsum([0, 0, 1, 3, 0, 17, 128, 2048, 0], dtype=index)
    # Dyadic inputs make the long sums exact in float32, including cancellation.
    data = np.random.default_rng(42).integers(
        -120, 121, (int(offsets[-1]),) + shape, dtype=np.int16
    ).astype(np.float64 if dtype == "float64" else np.float32) / 8
    x, off = jt.array(data, dtype=dtype), jt.array(offsets, dtype=index)
    assert str(off.dtype) == index
    for mode in MODES:
        result = getattr(jt, "segmented_" + mode)(x, off)
        assert str(result.dtype) == dtype
        expected = _reference(data, offsets, mode)
        tol = {"float32": 8e-6, "float64": 2e-13, "float16": 1e-3, "bfloat16": 6e-3}[dtype]
        np.testing.assert_allclose(_read(result, device), expected, rtol=tol,
                                   atol=6e-8 if dtype == "float16" else 1e-14)


@pytest.mark.parametrize("offsets", [[0], [0, 0, 0]])
@pytest.mark.parametrize("dtype", DTYPES)
def test_no_tokens(device, offsets, dtype):
    a = np.empty((0, 2, 3), np.float32)
    for mode in MODES:
        x = jt.array(a, dtype=dtype)
        out = getattr(jt, "segmented_" + mode)(x, jt.array(offsets))
        dx = jt.grad(out.sum(), x)
        np.testing.assert_array_equal(_read(out, device), _reference(a, offsets, mode))
        assert _read(dx, device).shape == a.shape


@pytest.mark.parametrize("dtype", DTYPES)
def test_nan_ties_and_extreme_logits(device, dtype):
    x = jt.array([[2, np.nan, 8000], [2, 0, -8000], [1, np.nan, 0]], dtype=dtype)
    offsets = jt.array([0, 3])
    for mode in MODES:
        out = getattr(jt, "segmented_" + mode)(x, offsets)
        actual = _read(out, device)
        assert np.isnan(actual[:, 1]).all()
        if mode == "softmax":
            np.testing.assert_array_equal(actual[:, 2], [1, 0, 0])
        if mode in ("max", "min"):
            dx = _read(jt.grad(out.sum(), x), device)
            np.testing.assert_array_equal(dx[:, 1], [.5, 0, .5])
            np.testing.assert_array_equal(dx[:, 0], [.5, .5, 0] if mode == "max" else [0, 0, 1])


@pytest.mark.parametrize("mode", MODES)
def test_finite_difference(device, mode):
    a = np.array([[1., 4.], [-2., .5], [3., -2.], [8., 5.]], np.float64)
    off = jt.array([0, 3, 4], dtype="int64")
    x = jt.array(a, dtype="float64")
    op = getattr(jt, "segmented_" + mode)
    out = op(x, off)
    w = np.random.default_rng(7).normal(size=tuple(out.shape))
    dx = jt.grad((out * jt.array(w, dtype="float64")).sum(), x)
    actual = _read(dx, device)
    expected = np.empty_like(a)
    for i in np.ndindex(a.shape):
        step = np.zeros_like(a)
        step[i] = 1e-5
        plus = _read(op(jt.array(a + step, dtype="float64"), off), device)
        minus = _read(op(jt.array(a - step, dtype="float64"), off), device)
        expected[i] = np.sum((plus - minus) * w) / 2e-5
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-8)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", [1, 7, 16, 128])
def test_torch_adjoint(device, mode, dtype, width):
    if not os.environ.get("REAL_TORCH_SITE"):
        pytest.skip("requires independent PyTorch via REAL_TORCH_SITE")
    torch, = torch_runtime.import_torch_modules("torch")
    offsets = [0, 0, 1, 4, 21, 21, 149, 2197]
    shape = (offsets[-1], width) if width > 1 else (offsets[-1],)
    rng = np.random.default_rng(567)
    data = rng.integers(-64, 65, shape) / 16
    t = torch.tensor(data, dtype=getattr(torch, dtype), requires_grad=True)
    refs = []
    for lo, hi in zip(offsets, offsets[1:]):
        part = t[lo:hi]
        if mode == "softmax":
            refs.append(part.softmax(0))
        elif hi == lo:
            refs.append(t.new_full(shape[1:], {"min": np.inf, "max": -np.inf}.get(mode, 0)))
        else:
            refs.append(getattr(part, {"min": "amin", "max": "amax"}.get(mode, mode))(0))
    ref = torch.cat(refs) if mode == "softmax" else torch.stack(refs)
    w = rng.integers(-32, 33, tuple(ref.shape)) / 16
    ref.backward(torch.tensor(w, dtype=t.dtype))
    x = jt.array(data, dtype=dtype)
    out = getattr(jt, "segmented_" + mode)(x, jt.array(offsets, dtype="int64"))
    dx = jt.grad((out * jt.array(w, dtype=dtype)).sum(), x)
    tol = {"float16": 1e-3, "bfloat16": 8e-3, "float32": 5e-6, "float64": 2e-12}[dtype]
    assert str(out.dtype) == str(dx.dtype) == dtype
    actual, grad = _read(out, device), _read(dx, device)
    np.testing.assert_allclose(actual, ref.detach().double().numpy(), rtol=tol, atol=tol * .01)
    atol = tol * .01
    if mode == "softmax" and dtype != "float64":
        # Reduction order and rounding of the dot product affect cancellation.
        # Check the FP32 dot contract separately using the stored probabilities.
        atol = torch.finfo(t.dtype).eps * (2 if dtype == "float32" else .5)
        expected = np.empty_like(grad, dtype=np.float32)
        for lo, hi in zip(offsets, offsets[1:]):
            prob = actual[lo:hi].astype(np.float32)
            dy = w[lo:hi].astype(np.float32)
            expected[lo:hi] = prob * (dy - (prob * dy).sum(axis=0))
        np.testing.assert_allclose(grad, expected, rtol=tol, atol=2e-7)
    np.testing.assert_allclose(grad, t.grad.double().numpy(), rtol=tol, atol=atol)


def test_validation_and_views(device):
    x = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4)).transpose(0, 1)
    with pytest.raises(TypeError, match="int32 or int64"):
        jt.segmented_sum(x, jt.array([0., 4.]))
    with pytest.raises(ValueError, match="offsets"):
        jt.segmented_sum(x, jt.array([[0, 4]]))
    with pytest.raises(ValueError, match="offsets"):
        jt.segmented_sum(x, jt.empty((0,), dtype="int32"))
    off = jt.array([0, -1, 2, -1, 4])[::2]
    out = jt.segmented_sum(x, off)
    np.testing.assert_array_equal(_read(out, device), [[1, 9, 17], [5, 13, 21]])


def test_deferred_adjoint(device):
    def build():
        x = jt.array([1., 4., 3., 3.])
        y = jt.segmented_max(x, jt.array([0, 2, 4]))
        return jt.grad(y.sum(), x, retain_graph=False)

    np.testing.assert_array_equal(_read(build(), device), [0., 1., .5, .5])


@pytest.mark.parametrize("width", [1, 7, 32, 129])
def test_many_short_segments(device, width):
    offsets = np.tile([0, 1, 3, 17], 160).cumsum()
    a = np.random.default_rng(13).normal(size=(offsets[-1], width)).astype(np.float32)
    x, off = jt.array(a), jt.array(offsets, dtype="int32")
    for mode in MODES:
        y = getattr(jt, "segmented_" + mode)(x, off)
        np.testing.assert_allclose(_read(y, device), _reference(a, offsets, mode),
                                   rtol=5e-6, atol=2e-6)


def test_long_and_singleton(device):
    data = np.random.default_rng(19).normal(size=(4097, 129)).astype(np.float32)
    offsets = [0, 1, 1, 4097]
    # A one-element displacement also exercises unaligned packed inputs.
    x = jt.array(data.ravel())[1:1 + 4097 * 128].reshape((4097, 128))
    a = data.ravel()[1:1 + 4097 * 128].reshape(4097, 128)
    y = jt.segmented_softmax(x, jt.array(offsets))
    dx = jt.grad((y * jt.array(a)).sum(), x)
    prob = _reference(a, offsets, "softmax")
    expected = prob * (a - np.repeat(_reference(prob * a, offsets, "sum"),
                                     np.diff(offsets), axis=0))
    np.testing.assert_allclose(_read(y, device), prob, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(_read(dx, device), expected, rtol=2e-5, atol=1e-7)
