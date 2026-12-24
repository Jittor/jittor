"""Exercise the CUDA row kernel and the dim=0 parameter hook on device."""

from pathlib import Path

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from _helpers.torch_runtime import import_torch_modules, modules_available
from jittor.backends.cuda.kernels.nn.weight_norm_cuda import weight_norm_rows
from jittor.nn.utils.weight_norm import _normalized_weight, weight_norm


_DTYPES = ("float32", "float16", "bfloat16")
_SHAPES = ((1, 1), (7, 37), (65, 64), (9, 128), (11, 129), (16, 256),
           (19, 512), (17, 513), (11, 64, 3, 3), (9, 3, 17), (23, 1023), (31, 1024),
           (13, 1025), (8, 2304), (7, 4096), (5, 8192), (3, 8193),
           (5, 16384), (8, 16385), (7, 32768), (256, 16388))


@pytest.fixture(autouse=True)
def cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled or not capability.device_count(
            "cuda", backend=jt):
        pytest.skip("requires CUDA")
    with jt.flag_scope(use_cuda=1, amp_reg=0, backend_fallback="error"):
        yield


def _inputs(shape, dtype):
    rng = np.random.default_rng(51)
    gain_shape = (shape[0],) + (1,) * (len(shape) - 1)
    return [jt.array(rng.normal(size=s).astype("float32")).cast(dtype)
            for s in (shape, gain_shape, shape)]


def _array(x):
    x.sync()
    assert x.location() == "device"
    return x.float32().numpy()


def _run(v, g):
    with jt.no_grad():
        result = weight_norm_rows(v, g)
        assert result is not None and result.dtype == v.dtype
        return _array(result)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_row_kernels_and_dynamic_shapes(dtype):
    def binaries():
        return set((Path(jt.compiler.cache_path) / "jit").glob("code*.so"))

    for shape in _SHAPES:
        inputs = _inputs(shape, dtype)
        actual = _run(*inputs[:2])
        v, g = (_array(x).astype("float64") for x in inputs[:2])
        axes = tuple(range(1, len(shape)))
        norm = np.sqrt((v * v).sum(axes, keepdims=True))
        unit = v / norm
        rtol = {"float32": 1e-5, "float16": 1e-3, "bfloat16": 8e-3}[dtype]
        np.testing.assert_allclose(actual, unit * g, rtol=rtol, atol=2e-6)
        if shape == _SHAPES[0]:
            warm = binaries()
        else:
            assert binaries() == warm


@pytest.mark.parametrize("dtype", _DTYPES)
def test_torch_cuda_rounding_and_extremes(dtype):
    if not modules_available("torch"):
        pytest.skip("independent PyTorch not preloaded")
    torch, = import_torch_modules("torch")
    if not torch.cuda.is_available():
        pytest.skip("independent CUDA PyTorch required")
    for shape in _SHAPES[1:]:
        inputs = _inputs(shape, dtype)
        if shape in ((65, 64), (19, 512), (7, 4096), (7, 32768), (256, 16388)):
            # The half square overflows at 1000, but the FP32 norm is finite.
            data = _array(inputs[0])
            data[:7] = np.array([0, 1e-20, 1e-5, 1000, 1e20, 1e-23, 1e-18])[:, None]
            inputs[0] = jt.array(data).cast(dtype)
        v, g = [torch.tensor(_array(x), device="cuda", dtype=getattr(torch, dtype))
                for x in inputs[:2]]
        y = torch._weight_norm(v, g, 0)
        np.testing.assert_array_equal(_run(*inputs[:2]), y.float().cpu().numpy())


@pytest.mark.parametrize("dtype", _DTYPES)
def test_torch_training_gradients(dtype):
    if not modules_available("torch"):
        pytest.skip("independent PyTorch not preloaded")
    torch, = import_torch_modules("torch")
    if not torch.cuda.is_available():
        pytest.skip("independent CUDA PyTorch required")
    # The ordinary training path rounds intermediate values in the input
    # dtype. Compare its gradients on well-scaled data, separately from the
    # bit-exact inference contract.
    v, g, dy = _inputs((16, 64), dtype)
    x, scale, grad = [torch.tensor(_array(t), device="cuda", dtype=getattr(torch, dtype))
                      for t in (v, g, dy)]
    weight = torch._weight_norm(x.requires_grad_(), scale.requires_grad_(), 0)
    expected = torch.autograd.grad(weight, (x, scale), grad)
    v.start_grad()
    g.start_grad()
    got = jt.grad((_normalized_weight(v, g, 0) * dy).sum(), [v, g])
    tol = {"float32": 2e-6, "float16": 2e-3, "bfloat16": 2e-2}[dtype]
    for actual, ref in zip(got, expected):
        np.testing.assert_allclose(_array(actual), ref.float().cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_public_weight_norm_hook(dtype):
    class Module(jt.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.weight = value

        def execute(self, x):
            return self.weight * x

    v, g, dy = _inputs((8, 16, 3, 3), dtype)
    module = weight_norm(Module(v), "weight", 0)
    module.weight_g.assign(g)
    with jt.no_grad():
        _array(module(dy))
        np.testing.assert_array_equal(_array(module.weight), _run(v, g))

    # The parameter hook must resume building the ordinary differentiable
    # graph once grad mode is restored, with both inputs trainable.
    out = module(dy)
    grads = jt.grad(out.sum(), [module.weight_v, module.weight_g])
    v.start_grad()
    g.start_grad()
    assert weight_norm_rows(v, g) is None
    expected = v * (g / jt.sqrt((v * v).sum((1, 2, 3), keepdims=True)))
    for actual, ref in zip(grads, jt.grad((expected * dy).sum(), [v, g])):
        np.testing.assert_array_equal(_array(actual), _array(ref))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_unaligned_contiguous_input(dtype):
    # An aligned width alone does not guarantee a vector-aligned row start.
    rng = np.random.default_rng(8)
    base = jt.array(rng.normal(size=1 + 7 * 512).astype("float32")).cast(dtype)
    v = base[1:].reshape(7, 512)
    assert v._storage_is_contiguous() and v._storage_offset() == 1
    _, g, _ = _inputs(v.shape, dtype)
    aligned = jt.array(_array(v)).cast(dtype)
    np.testing.assert_array_equal(_run(v, g), _run(aligned, g))


@jt.no_grad()
def test_dispatch_guards():
    v, g, _ = _inputs((8, 8), "float32")
    with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
        assert weight_norm_rows(v, g) is None
    assert weight_norm_rows(v, g.float16()) is None
    assert weight_norm_rows(v, g.reshape(-1)) is None
    assert weight_norm_rows(v._storage_permute((1, 0)), g) is None


def test_second_derivative():
    v, g, dy = _inputs((5, 37), "float32")

    def derivatives(public):
        x, s = v.clone().start_grad(), g.clone().start_grad()
        y = _normalized_weight(x, s, 0) if public else x * (s / jt.sqrt((x * x).sum(1, keepdims=True)))
        dx, ds = jt.grad((y * dy).sum(), [x, s])
        return [_array(t) for t in jt.grad((dx * dy).sum() + ds.sum(), [x, s])]

    for actual, ref in zip(derivatives(True), derivatives(False)):
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=2e-6)
