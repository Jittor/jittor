"""Native structural scans, checked against NumPy and independent PyTorch."""
import itertools
import sys

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.capability import require_accelerator
from _helpers import torch_runtime


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), auto_convert_64_to_32=0,
                       amp_reg=0), forbid_backend_fallbacks():
        yield request.param
        jt.sync_all(True)


def read(x, device):
    x.sync()
    if x.numel():
        assert x.location() == ("device" if device == "cuda" else "cpu")
    if str(x.dtype) == "bfloat16":
        x = x.float32()
    return x.numpy()


def torch_oracle():
    if "torch" not in sys.modules:
        pytest.skip("Set REAL_TORCH_SITE to enable independent PyTorch checks")
    return torch_runtime.import_torch_modules("torch")[0]


OPS = dict(add=np.add, mul=np.multiply, max=np.maximum, min=np.minimum)
LENGTHS = (0, 1, 7, 32, 33, 255, 256, 1024, 2048, 4097, 32768, 65536, 131072)


def reference(x, dim, op, rev, excl):
    x = np.moveaxis(x, dim, -1)
    if rev:
        x = x[..., ::-1]
    y = OPS[op].accumulate(x, axis=-1, dtype=x.dtype)
    if excl and y.shape[-1]:
        y = np.roll(y, 1, -1)
        hi, lo = (np.inf, -np.inf) if x.dtype.kind == "f" else (
            np.iinfo(x.dtype).max, np.iinfo(x.dtype).min)
        y[..., 0] = dict(add=0, mul=1, max=lo, min=hi)[op]
    return np.moveaxis(y[..., ::-1] if rev else y, -1, dim)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64", "int32", "int64"])
def test_scan_matrix(device, dtype):
    # Small, exactly representable values keep even the longest scans
    # comparable bit for bit regardless of parallel regrouping.
    np_type = "float32" if dtype in ("float16", "bfloat16") else dtype
    for n, dim in itertools.product(LENGTHS, (0, 1, -1)):
        pattern = np.resize(np.array([1, -1, -1, 1, 1, 1, -1, -1], np_type), n)
        data = np.moveaxis(np.stack((pattern, -pattern))[None], -1, dim).copy()
        x = jt.array(data, dtype=dtype)
        for rev, excl, op in itertools.product((False, True), (False, True), OPS):
            y = jt.associative_scan(x, dim, op, rev, excl)
            assert str(y.dtype) == dtype
            np.testing.assert_array_equal(read(y, device), reference(data, dim, op, rev, excl))
        if np.dtype(np_type).kind == "f":
            a = jt.array(np.ones_like(data), dtype=dtype)
            for rev in (False, True):
                y = jt.affine_scan(a, x, dim, rev)
                np.testing.assert_array_equal(read(y, device), reference(data, dim, "add", rev, False))


@pytest.mark.parametrize("dim", [1, -1])
@pytest.mark.parametrize("rev", [False, True])
def test_affine_grad(device, dim, rev):
    torch = torch_oracle()
    rng = np.random.default_rng(534)
    shape = (2, 137, 35) if dim == 1 else (2, 3, 4097)
    aa, bb, weights = [rng.uniform(-.9, .9, shape).astype("float32") for _ in range(3)]
    a, b = jt.array(aa), jt.array(bb)
    out = jt.affine_scan(a, b, dim, rev)
    da, db = jt.grad((out * jt.array(weights)).sum(), [a, b])
    ta, tb = (torch.tensor(v, requires_grad=True) for v in (aa, bb))
    left, right = ta.unbind(dim), tb.unbind(dim)
    state = torch.zeros_like(right[0])
    states = []
    for i in (reversed(range(len(left))) if rev else range(len(left))):
        coeff = left[i + 1] if rev and states else left[i]
        state = coeff * state + right[i]
        states.append(state)
    expected = torch.stack(states[::-1] if rev else states, dim)
    expected.backward(torch.tensor(weights))
    for actual, ref in ((out, expected), (da, ta.grad), (db, tb.grad)):
        np.testing.assert_allclose(read(actual, device), ref.detach().numpy(), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("op", OPS)
def test_unary_grad(device, op):
    torch = torch_oracle()
    values = np.array([[2, 0, -3, -3, 0, 4, 4], [0, 2, 2, -1, 1, 1, 3]], "float32")
    weights = np.arange(1, values.size + 1, dtype="float32").reshape(values.shape)
    for rev, excl in itertools.product((False, True), repeat=2):
        x = jt.array(values)
        out = jt.associative_scan(x, -1, op, rev, excl)
        dx = jt.grad((out * jt.array(weights)).sum(), x)
        u = torch.tensor(values, requires_grad=True)
        z = u.flip(-1) if rev else u
        if op in ("min", "max"):
            r = getattr(z, "cum" + op)(-1).values
        else:
            r = z.cumsum(-1) if op == "add" else z.cumprod(-1)
        if excl:
            r = torch.cat([torch.zeros_like(r[:, :1]), r[:, :-1]], -1)
        (r.flip(-1) if rev else r).backward(torch.tensor(weights))
        np.testing.assert_array_equal(read(dx, device), u.grad.numpy())


def test_noncontiguous_nan_and_bounds(device):
    data = np.array([[1, 0, np.nan, 3, np.nan], [1, -2, 4, -5, 3]], np.float32)
    x = jt.array(data).transpose(0, 1)
    for op in OPS:
        np.testing.assert_array_equal(read(jt.associative_scan(x, 0, op), device),
                                      reference(data.T, 0, op, False, False))
    a = jt.array(np.ones_like(data)).transpose(0, 1)
    np.testing.assert_array_equal(read(jt.affine_scan(a, x, 0), device), data.T.cumsum(0))
    assert jt.affine_scan is jt.selective_scan_affine
    with pytest.raises(ValueError):
        jt.associative_scan(x, op="sub")
    with pytest.raises((RuntimeError, ValueError, IndexError)):
        jt.associative_scan(x, -3)
    with pytest.raises((RuntimeError, ValueError)):
        jt.affine_scan(a, jt.array(data))


@pytest.mark.parametrize("rev", [False, True])
def test_finite_differences(device, rev):
    a = np.array([.2, -.1, 0., .5, .7], "float64")
    b = np.array([.5, .3, .1, -.8, .2], "float64")
    w = np.arange(1., 6.)
    for op in ("mul", "affine"):
        args = [jt.array(a), jt.array(b)] if op == "affine" else [jt.array(a)]

        def fn(inputs):
            if op == "affine":
                return jt.affine_scan(*inputs, reverse=rev)
            return jt.associative_scan(inputs[0], op=op, reverse=rev)

        grads = jt.grad((fn(args) * jt.array(w)).sum(), args)
        for j, grad in enumerate(grads):
            numeric = []
            for i in range(len(a)):
                def loss(delta):
                    inputs = [a.copy(), b.copy()]
                    inputs[j][i] += delta
                    return read(fn([jt.array(v) for v in inputs]), device) @ w
                numeric.append((loss(1e-5) - loss(-1e-5)) / 2e-5)
            np.testing.assert_allclose(read(grad, device), numeric, atol=1e-8)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_wide_accumulator_and_grad(device, dtype):
    # A narrow accumulator would stop incrementing at 256 or 2048.
    values = np.ones((2, 4096), dtype=np.float32)
    a = jt.array(values, dtype=dtype)
    b = jt.array(values, dtype=dtype)
    y = jt.affine_scan(a, b)
    da, db = jt.grad(y.float32().sum(), [a, b])
    np.testing.assert_array_equal(read(y, device)[:, -1], [4096, 4096])
    np.testing.assert_array_equal(read(db, device)[:, 0], [4096, 4096])
    np.testing.assert_array_equal(read(da, device)[:, :1], np.zeros((2, 1)))
    np.testing.assert_array_equal(read(jt.associative_scan(b), device)[:, -1], [4096, 4096])


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_modular_arithmetic(device, dtype):
    limits = np.iinfo(dtype)
    data = np.array([limits.max, 2, 3, limits.min, -1, 7], dtype=dtype)
    for op in OPS:
        y = jt.associative_scan(jt.array(data), op=op)
        np.testing.assert_array_equal(read(y, device), reference(data, -1, op, False, False))


@pytest.mark.parametrize("op", ["max", "min"])
def test_latest_nan_wins(device, op):
    values = np.array([1, 1, np.nan, 8, np.nan, 0, 1], np.float32)
    x = jt.array(values)
    y = jt.associative_scan(x, op=op)
    np.testing.assert_array_equal(read(jt.grad(y.sum(), x), device), [1, 1, 2, 0, 3, 0, 0])


@pytest.mark.cuda
def test_scan_user_stream():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        dev = jt.current_device()
        prev = jt.core._cuda_user_stream_get_current(dev)
        stream = jt.core._cuda_user_stream_create(dev)
        try:
            jt.core._cuda_user_stream_set_current(dev, stream)
            x = jt.ones((2, 4097, 32))
            y = jt.affine_scan(x, x, dim=1)
            y.sync()
            assert y.location() == "device"
            jt.core._cuda_user_stream_synchronize(dev, stream)
        finally:
            jt.core._cuda_user_stream_set_current(dev, prev)
            jt.core._cuda_user_stream_destroy(dev, stream)
        np.testing.assert_array_equal(y.numpy(), np.ones(y.shape).cumsum(1))
