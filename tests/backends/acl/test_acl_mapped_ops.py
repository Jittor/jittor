"""Ascend 910B standalone operator values, vector-Jacobian products and replay."""
import itertools

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels._soc import soc_name


FLOATS = ("float32", "float16", "bfloat16")
ACTIVATIONS = ("hardsigmoid", "hardswish", "hardtanh", "log_softmax")


@pytest.fixture(autouse=True)
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled or not soc_name().startswith("Ascend910B"):
        pytest.skip("requires Ascend910B")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, amp_reg=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == 0


def tensor(values, dtype):
    return jt.array(np.ascontiguousarray(values), dtype=dtype)


def check(value, reference, dtype, *, signed=False):
    value.sync(True)
    assert value.location() == "device" and str(value.dtype) == dtype
    actual = (value.float32() if dtype == "bfloat16" else value).numpy()
    assert actual.shape == reference.shape
    if dtype in FLOATS:
        tol = {"float32": 3e-5, "float16": .003, "bfloat16": .025}[dtype]
        np.testing.assert_allclose(actual, reference, rtol=tol, atol=tol)
        if signed:
            zero = (actual == 0) & (reference == 0)
            np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(reference[zero]))
    else:
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("dtype", (*FLOATS, "int32", "int64", "bool"))
@pytest.mark.parametrize("upper", (True, False))
def test_triangle(dtype, upper):
    a = np.arange(42).reshape(2, 7, 3)
    if dtype in FLOATS:
        a = a.astype("float32")
        a.flat[:4] = [np.nan, -0., np.inf, -np.inf]
    elif dtype == "int64":
        a += 2**52
    elif dtype == "bool":
        a = a % 2 == 1
    x = tensor(a, dtype)._storage_permute((0, 2, 1))
    src = a.swapaxes(-1, -2)
    fn, ref = (jt.triu, np.triu) if upper else (jt.tril, np.tril)
    cot = np.arange(src.size, dtype="float32").reshape(src.shape) / 8
    for offset in (-(1 << 58), -1, 0, 2, 1 << 58):
        y = fn(x, offset)
        if dtype in FLOATS:
            g = jt.grad((y * tensor(cot, dtype)).sum(), x)
            check(g, ref(cot, offset), dtype)
        check(y, ref(src, offset), dtype, signed=True)


@pytest.mark.parametrize("dtype", (*FLOATS, "int64", "int32", "int16", "int8", "uint8"))
@pytest.mark.parametrize("shape,axis", [((3,), 0), ((2, 3, 4), -2), ((3, 2, 1, 2), 0)])
def test_cross(dtype, shape, axis):
    rng = np.random.RandomState(17)
    def operand():
        a = rng.randint(0, 8, shape).astype("float32" if dtype in FLOATS else dtype)
        base = a.T.copy()
        v = tensor(base, dtype)._storage_permute(tuple(reversed(range(a.ndim))))
        return a, v
    a, x = operand()
    b, z = operand()
    cot, w = operand()
    y = jt.cross(x, z, dim=axis)
    if dtype in FLOATS:
        dx, dz = jt.grad((y * w).sum(), [x, z])
        check(dx, np.cross(b, cot, axis=axis), dtype)
        check(dz, np.cross(cot, a, axis=axis), dtype)
    check(y, np.cross(a, b, axis=axis), dtype)


def activation(kind, x):
    if kind == "log_softmax":
        return jt.nn.log_softmax(x, 0)
    if kind == "hardtanh":
        return jt.nn.hardtanh(x, -.5, 2.)
    return getattr(jt.nn, kind)(x)


def activation_ref(kind, x, g):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if kind == "log_softmax":
            y = x - np.logaddexp.reduce(x, axis=0, keepdims=True)
            return y, g - np.exp(y) * g.sum(axis=0, keepdims=True)
        if kind == "hardtanh":
            return np.clip(x, -.5, 2.), np.where((x <= -.5) | (x >= 2.), 0., g)
        if kind == "hardsigmoid":
            return np.clip(x+3, 0, 6)/6, np.where((x > -3) & (x < 3), g/6, 0.)
        if kind == "hardswish":
            return x * np.clip(x+3, 0, 6)/6, np.where(x <= -3, 0, np.where(x < 3, g*(x/3+.5), g))
        raise ValueError(kind)


@pytest.mark.parametrize("kind,dtype", itertools.product(ACTIVATIONS, FLOATS))
def test_activation(kind, dtype):
    a = np.array([-7., -3., -2., -.5, -0., .5, 1., 2., 3., 7., 18., 32.], "float32").reshape(3, 4)
    x = tensor(a, dtype)._storage_permute((1, 0))
    cot = np.arange(12, dtype="float32").reshape(4, 3) / 8
    y = activation(kind, x)
    dx = jt.grad((y * tensor(cot, dtype)).sum(), x)
    ref, grad = activation_ref(kind, a.T.astype("float64"), cot)
    check(y, ref, dtype, signed=True)
    check(dx, grad, dtype)


@pytest.mark.parametrize("dtype", FLOATS)
def test_atan2(dtype):
    a = np.array([-np.inf, -2., -0., 0., 2., np.inf, np.nan], "float32")
    y = jt.atan2(tensor(a[:, None], dtype), tensor(a[None, :], dtype))
    check(y, np.arctan2(a[:, None], a[None, :]), dtype, signed=True)
    x = np.array([[-1.], [2.], [4.]], "float32")
    z = np.array([[.25, -2., 1., 4.]], "float32")
    xv, zv = tensor(x, dtype), tensor(z, dtype)
    cot = np.arange(12, dtype="float32").reshape(3, 4)/8
    dx, dz = jt.grad((jt.atan2(xv, zv)*tensor(cot, dtype)).sum(), [xv, zv])
    check(dx, (cot*z/(x*x+z*z)).sum(1, keepdims=True), dtype)
    check(dz, (-cot*x/(x*x+z*z)).sum(0, keepdims=True), dtype)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("axes,keep", [((-1, 0), True), ((0, 2), False), (1, False)])
def test_logsumexp(dtype, axes, keep):
    a = np.arange(30, dtype="float32").reshape(2, 3, 5)/8
    a[:, 0, :] = -np.inf
    a[:, 1, 0] = np.inf
    a[0, 2, 1] = np.nan
    x = tensor(a.T.copy(), dtype)._storage_permute((2, 1, 0))
    y = jt.logsumexp(x, axes, keepdims=keep)
    with np.errstate(invalid="ignore"):
        ref = np.logaddexp.reduce(a, axis=axes, keepdims=True)
        grad = np.exp(a - ref)
    dx = jt.grad(y.sum(), x)
    check(y, ref if keep else ref.squeeze(axis=axes), dtype)
    check(dx, grad, dtype)


@pytest.mark.parametrize("mode", ["constant", "reflect", "replicate"])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("dims,batched", [(1, False), (2, True), (3, False)])
def test_pad(mode, dtype, dims, batched):
    shape = (2,)*(1+int(batched)) + (3,)*dims
    widths = (1, 2)*dims
    pp = [(0, 0)]*(len(shape)-dims) + [(1, 2)]*dims
    src = np.arange(np.prod(shape), dtype="float32").reshape(shape)/8
    x = tensor(src.T.copy(), dtype)._storage_permute(tuple(reversed(range(len(shape)))))
    arg = {"constant": "constant", "reflect": "reflect", "replicate": "edge"}[mode]
    ref = np.pad(src, pp, mode=arg, **({"constant_values": -2.5} if mode == "constant" else {}))
    y = jt.nn.pad(x, widths, mode, -2.5 if mode == "constant" else 0)
    cot = (np.arange(ref.size, dtype="float32").reshape(ref.shape) % 11 - 5)/8
    # Route each output weight to its source linear index. Constant fill has no source.
    labels = np.arange(src.size).reshape(shape)
    ids = np.pad(labels, pp, mode=arg, **({"constant_values": -1} if mode == "constant" else {}))
    grad = np.bincount(ids[ids>=0], weights=cot[ids>=0], minlength=src.size).reshape(shape)
    dx = jt.grad((y * tensor(cot, dtype)).sum(), x)
    check(y, ref, dtype)
    check(dx, grad, dtype)


@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("ceil,include", itertools.product((True, False), repeat=2))
def test_pool(rank, dtype, ceil, include):
    shape = (3, 1, 6) if rank == 1 else (1, 2, 3, 5, 6)
    kernel = (3,) if rank == 1 else (2, 3, 3)
    stride = (2,)*rank
    pad = (1,)*rank
    a = ((np.arange(np.prod(shape)).reshape(shape) % 13)-6).astype("float32")/8
    x = tensor(a.T.copy(), dtype)._storage_permute(tuple(reversed(range(len(shape)))))
    if rank == 1:
        y = jt.nn.AvgPool1d(3, 2, 1, ceil, include)(x)
    else:
        y = jt.nn.avg_pool3d(x, kernel, stride, pad, ceil, include)
    starts = []
    for size,k,s,p in zip(shape[2:],kernel,stride,pad):
        starts.append(range(-p, min(size, size+p-k+1+(s-1 if ceil else 0)), s))
    ref = np.empty(shape[:2]+tuple(map(len, starts)))
    cot = np.arange(ref.size, dtype="float32").reshape(ref.shape)%5/4
    grad = np.zeros_like(a)
    for index in np.ndindex(ref.shape[2:]):
        start = [r[i] for r,i in zip(starts,index)]
        window = (slice(None),slice(None),*(slice(max(0,t),min(n,t+k)) for t,n,k in zip(start,shape[2:],kernel)))
        count = np.prod([min(n+(p if include else 0),t+k)-max(-p if include else 0,t)
                         for t,n,k,p in zip(start,shape[2:],kernel,pad)])
        idx = (slice(None), slice(None), *index)
        ref[idx] = a[window].sum(axis=tuple(range(2,2+rank)))/count
        grad[window] += (cot[idx]/count).reshape(shape[:2]+(1,)*rank)
    dx = jt.grad((y*tensor(cot, dtype)).sum(), x)
    check(y, ref, dtype)
    check(dx, grad, dtype)


def replay_op(kind, a, b):
    if kind in ACTIVATIONS:
        return activation(kind, a)
    if kind.startswith("pad:"):
        return jt.nn.pad(a, (1, 2), kind.split(":")[1], 0)
    if kind == "atan2":
        return jt.atan2(a, b)
    if kind == "cross":
        return jt.cross(a, b, 1)
    if kind == "logsumexp":
        return jt.logsumexp(a, -1)
    if kind == "max_pool1d":
        return jt.nn.MaxPool1d(3, 2)(a)
    if kind == "max_pool3d":
        return jt.nn.max_pool3d(a.reshape(1, 1, *a.shape), 2)
    if kind == "avg_pool1d":
        return jt.nn.AvgPool1d(3, 2)(a)
    if kind == "avg_pool3d":
        return jt.nn.avg_pool3d(a.reshape(1, 1, *a.shape), 2)
    return getattr(jt, kind)(a, -1)


@pytest.mark.parametrize("kind", (*ACTIVATIONS, "cross", "atan2", "logsumexp", "triu", "tril",
                                  "pad:constant", "pad:reflect", "pad:replicate", "avg_pool1d", "avg_pool3d", "max_pool1d", "max_pool3d"))
@pytest.mark.parametrize("training", (True, False))
def test_replay(kind, training):
    class Model(jt.Module):
        def execute(self, a, b):
            return replay_op(kind, a, b)

    def step(a, b):
        y = replay_op(kind, a, b)
        return y, jt.grad(y.sqr().sum(), a)

    rng = np.random.RandomState(671)
    with jt.flag_scope(no_grad=int(not training)):
        run = jt.capture_step(step) if training else jt.graph_replay(Model())
        try:
            for _ in range(7):
                values = [rng.uniform(-2, 2, (2, 3, 5)).astype("float32") for _ in range(2)]
                ref = step(*map(jt.array, values)) if training else (replay_op(kind, *map(jt.array, values)),)
                expected = [v.numpy().copy() for v in ref]
                out = run(*map(jt.array, values))
                for actual, want in zip(out if training else (out,), expected):
                    check(actual, want, "float32")
            assert run.stats["graph"] > 0
        finally:
            run.invalidate()


@pytest.mark.parametrize("kind", (*ACTIVATIONS, "cross", "tril", "triu", "atan2", "logsumexp"))
def test_empty(kind):
    x = jt.empty((0, 3, 5))
    y = replay_op(kind, x, x)
    assert tuple(y.shape) == ((0, 3) if kind == "logsumexp" else (0, 3, 5))
    y.sync(True)


def test_empty_reduction_and_negative_padding():
    x = jt.empty((2, 0, 3))
    check(jt.logsumexp(x, 1), np.full((2, 3), -np.inf), "float32")
    a = np.arange(12, dtype="float32").reshape(2, 6)
    for mode in ("constant", "reflect", "replicate"):
        x = jt.array(a)
        y = jt.nn.pad(x, (-2, 1), mode)
        indices = [2, 3, 4, 5, {"reflect": 4, "replicate": 5, "constant": -1}[mode]]
        ref = a[:, indices].copy()
        if mode == "constant":
            ref[:, -1] = 0
        dx = jt.grad(y.sum(), x)
        check(y, ref, "float32")
        check(dx, np.broadcast_to(np.bincount([i for i in indices if i >= 0], minlength=6), a.shape), "float32")


def test_invalid_geometry():
    x = jt.ones((2, 3))
    with pytest.raises(ValueError):
        jt.cross(x, x, 0)
    with pytest.raises((RuntimeError, ValueError)):
        jt.nn.pad(x, (3, 0), "reflect").sync()
    with pytest.raises(IndexError):
        jt.logsumexp(x, 2)


@pytest.mark.parametrize("kind", ACTIVATIONS)
def test_activation_double_backward(kind):
    a = np.linspace(-2.8, 2.8, 24, dtype="float32").reshape(2, 3, 4)
    g = np.linspace(1., -1., a.size, dtype="float32").reshape(a.shape)
    h = np.linspace(-.5, .75, a.size, dtype="float32").reshape(a.shape)
    x, upstream = jt.array(a), jt.array(g)
    first = jt.grad((activation(kind, x)*upstream).sum(), x, retain_graph=True)
    with jt.flag_scope(missing_grad_error=1):
        dx, dg = jt.grad((first*jt.array(h)).sum(), [x, upstream])
    # Differentiate the independent weighted VJP with respect to each argument.
    def contraction(x, seed):
        return (activation_ref(kind, x, seed)[1]*h).sum()
    refs = []
    x64, g64 = a.astype("float64"), g.astype("float64")
    for arg in (x64, g64):
        ref = np.empty_like(arg)
        for idx in np.ndindex(arg.shape):
            old = arg[idx]
            arg[idx] = old + 1e-5
            plus = contraction(x64, g64)
            arg[idx] = old - 1e-5
            ref[idx] = (plus-contraction(x64, g64))/2e-5
            arg[idx] = old
        refs.append(ref)
    check(dx, refs[0], "float32")
    check(dg, refs[1], "float32")


def test_unbatched_avg_pool_and_empty_batch():
    a = np.arange(20, dtype="float32").reshape(4, 5)
    y = jt.nn.AvgPool1d(2, 2)(jt.array(a))
    check(y, (a[:, 0:4:2]+a[:, 1:4:2])/2, "float32")
    for shape in [(0, 3, 7), (0, 3, 5, 7, 3)]:
        x = jt.empty(shape)
        y = jt.nn.AvgPool1d(2)(x) if len(shape) == 3 else jt.nn.avg_pool3d(x, 2)
        assert tuple(y.shape) == shape[:2] + tuple(n//2 for n in shape[2:])
        y.sync(True)


@pytest.mark.parametrize("kind", ("tril", "triu", "cross", "atan2", "logsumexp", *ACTIVATIONS, "pad:constant"))
@pytest.mark.parametrize("strided", [False, True])
def test_high_rank(kind, strided):
    shape = (2, 3, 1, 2, 1, 2, 1, 2, 3)
    a = (np.arange(np.prod(shape), dtype="float32").reshape(shape) % 31)/8 + .25
    x = jt.array(a.T.copy())._storage_permute(tuple(reversed(range(a.ndim)))) if strided else jt.array(a)
    y = replay_op(kind, x, x)
    if kind.startswith("pad:"):
        ref = np.pad(a, [(0, 0)]*8+[(1, 2)])
    elif kind in ("triu", "tril"):
        ref = getattr(np, kind)(a, -1)
    elif kind == "cross":
        ref = np.cross(a, a, axis=1)
    elif kind == "logsumexp":
        ref = np.logaddexp.reduce(a, axis=-1)
    elif kind == "atan2":
        ref = np.arctan2(a, a)
    else:
        ref = activation_ref(kind, a, np.ones_like(a))[0]
    check(y, ref, "float32")


@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("ceil", [True, False])
def test_max_pool_indices_and_scatter(rank, dtype, ceil):
    spatial = (11,) if rank == 1 else (3, 5, 7)
    kernel, stride, pad = (3,)*rank, (2,)*rank, (1,)*rank
    a = np.resize(np.array([-np.inf, np.nan, 4., np.nan, -0., 0., -np.inf, 0., -1.], "float32"),
                  (2, 2, *spatial))
    x = tensor(a.T.copy(), dtype)._storage_permute(tuple(reversed(range(a.ndim))))
    if rank == 1:
        y, idx = jt.nn.MaxPool1d(3, 2, 1, return_indices=True, ceil_mode=ceil)(x)
    else:
        y, idx = jt.nn.max_pool3d(x, kernel, stride, pad, return_indices=True, ceil_mode=ceil)
    starts = [range(-p, min(n, n+p-k+1+(s-1 if ceil else 0)), s)
              for n, k, s, p in zip(spatial, kernel, stride, pad)]
    ref = np.empty((2, 2, *map(len, starts)), "float32")
    winners = np.empty(ref.shape, "int64")
    grad = np.zeros_like(a)
    cot = ((np.arange(ref.size).reshape(ref.shape) % 13)-6)/8
    for index in np.ndindex(ref.shape):
        nc, window = index[:2], index[2:]
        cells = list(itertools.product(*(range(max(r[i], 0), min(r[i]+k, n))
                                         for n, r, i, k in zip(spatial, starts, window, kernel))))
        values = np.array([a[nc+pos] for pos in cells])
        nan = np.flatnonzero(np.isnan(values))
        win = cells[nan[-1] if nan.size else values.argmax()]
        winners[index] = np.ravel_multi_index(win, spatial)
        ref[index] = a[nc+win]
        grad[nc+win] += cot[index]
    g = tensor(cot, dtype)
    dx = jt.grad((y*g).sum(), x, retain_graph=True)
    check(y, ref, dtype, signed=True)
    check(idx, winners, "int64")
    check(dx, grad, dtype)
    h = (np.arange(a.size).reshape(a.shape)%31)/8
    dg = jt.grad((dx*tensor(h, dtype)).sum(), g)
    picked = np.take_along_axis(h.reshape(2, 2, -1), winners.reshape(2, 2, -1), axis=-1)
    check(dg, picked.reshape(ref.shape), dtype)


@pytest.mark.parametrize("mode", ["constant", "reflect", "replicate"])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_integer_pad(mode, dtype):
    a = np.arange(30, dtype=dtype).reshape(2, 3, 5) + (2**54 if dtype == "int64" else 2**25)
    fill = int(a.flat[-1]) + 4
    y = jt.nn.pad(tensor(a, dtype), (1, 2), mode, fill if mode == "constant" else 0)
    ref = np.pad(a, [(0, 0), (0, 0), (1, 2)], mode={"replicate": "edge"}.get(mode, mode),
                 **({"constant_values": fill} if mode == "constant" else {}))
    check(y, ref, dtype)


def test_cross_wide_integer_products():
    a = np.array([[2**37+1, -7, 2**34+7], [2**25+1, 3, -2**33]], dtype="int64")
    b = np.array([[0, 2**12, 1001], [-99, 2**28+7, 2**17]], dtype="int64")
    check(jt.cross(tensor(a, "int64"), tensor(b, "int64")), np.cross(a, b), "int64")


@pytest.mark.parametrize("dtype", FLOATS)
def test_saturated_gradients(dtype):
    a = np.array([-np.inf, -4., -3., -1., -0., 0., 1., 3., 4., np.inf, np.nan], "float32")
    cot = np.array([np.nan, np.inf, -np.inf, -0., -1., 2., np.inf, -0., -np.inf, np.nan, 3.], "float32")
    for kind in ("hardtanh", "hardswish", "hardsigmoid"):
        x = tensor(a, dtype)
        y = activation(kind, x)
        dx = jt.grad((y*tensor(cot, dtype)).sum(), x)
        ref, grad = activation_ref(kind, a.astype("float64"), cot)
        check(dx, grad, dtype, signed=True)


@pytest.mark.parametrize("left,right,result", [
    ("int32", "int64", "float32"), ("int64", "float16", "float16"),
    ("bfloat16", "float16", "float32"), ("float32", "bfloat16", "float32"),
])
def test_atan2_promotion(left, right, result):
    y = np.array([[-2], [0], [3]], "float32")
    x = np.array([4, -1], "float32")
    check(jt.atan2(tensor(y, left), tensor(x, right)), np.arctan2(y, x), result)


def test_scalar_and_integer_reductions():
    for dtype in ("int32", "int64", "bool"):
        x = np.array([[0, 0], [1, 0]], dtype=dtype)
        check(jt.logsumexp(tensor(x, dtype), -1), np.logaddexp.reduce(x.astype("float32"), axis=-1), "float32")
    for n in (np.inf, -np.inf, .75):
        x = jt.array(n, dtype="float32").reshape(())
        y = jt.logsumexp(x, 0)
        check(y, np.array(n), "float32")
        check(jt.grad(y, x), np.array(1. if np.isfinite(n) else np.nan), "float32")
    y = jt.array(1., dtype="float32").reshape(())
    z = np.array([-2., .5], "float16")
    check(jt.atan2(y, tensor(z, "float16")), np.arctan2(1., z), "float16")


def test_unbatched_max_pool_and_integer_fill_errors():
    a = np.arange(14, dtype="float32").reshape(2, 7)
    values, indices = jt.nn.MaxPool1d((3,), (2,), (0,), return_indices=True)(jt.array(a))
    check(values, a[:, 2::2], "float32")
    check(indices, np.broadcast_to(np.array([2, 4, 6]), values.shape), "int64")
    with pytest.raises(RuntimeError, match="overflows"):
        jt.nn.pad(tensor(a, "int32"), (1, 2), value=2**36)


def test_torch_linalg_cross_broadcast():
    from jittor.compat.torch.installers.numerical.linalg import cross
    a = np.arange(6, dtype="float32").reshape(2, 1, 3)
    b = np.arange(12, dtype="float32").reshape(1, 4, 3)
    x, y = jt.array(a), jt.array(b)
    z = cross(x, y)
    check(z, np.cross(a, b), "float32")
    dx, dy = jt.grad(z.sum(), [x, y])
    ones = np.ones((2, 4, 3), "float32")
    check(dx, np.cross(b, ones).sum(1, keepdims=True), "float32")
    check(dy, np.cross(ones, a).sum(0, keepdims=True), "float32")


@pytest.mark.parametrize("mode", ("reflect", "replicate"))
def test_spatial_pad_empty_and_fill_contract(mode):
    x = jt.ones((1, 3))
    with pytest.raises(RuntimeError):
        jt.nn.pad(x, (-1, -2), mode)
    with pytest.raises(RuntimeError):
        jt.nn.pad(x, (1, 0), mode, 2)
    check(jt.nn.pad(x, (1, 0), mode, None), np.ones((1, 4)), "float32")
    check(jt.nn.pad(jt.empty((0, 2, 3)), (1, 2), mode), np.empty((0, 2, 6)), "float32")


def test_constant_pad_empty_input_and_output():
    check(jt.nn.pad(jt.empty((1, 0)), (2, 1), value=-2.5), np.full((1, 3), -2.5), "float32")
    x = jt.ones((1, 3))
    y = jt.nn.pad(x, (-1, -2), value=None)
    check(y, np.empty((1, 0)), "float32")
    check(jt.grad(y.sum(), x), np.zeros((1, 3)), "float32")


@pytest.mark.parametrize("dtype", FLOATS)
def test_scalar_activations(dtype):
    for kind in ACTIVATIONS:
        x = tensor([.75], dtype).reshape(())
        y = activation(kind, x)
        z = np.array([.75], "float32")
        ref, dx = activation_ref(kind, z, np.ones_like(z))
        check(y, ref.reshape(()), dtype)
        check(jt.grad(y, x), dx.reshape(()), dtype)


@pytest.mark.parametrize("mode", ("reflect", "replicate"))
@pytest.mark.parametrize("shape,widths", [
    ((1, 3, 3), (-1, -2, 0, 1)), ((1, 2, 3, 3), (0, 1, -1, -2, 0, 0)),
])
def test_spatial_pad_empty_axis_adjoint(mode, shape, widths):
    x = jt.ones(shape)
    y = jt.nn.pad(x, widths, mode)
    assert y.numel() == 0
    check(jt.grad(y.sum(), x), np.zeros(shape), "float32")
