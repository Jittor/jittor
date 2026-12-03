"""Ascend 910B mapped linear, transpose convolution, SiLU and optimizer updates."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from _helpers.spatial_reference import conv_transpose2d
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels._soc import soc_name


@pytest.fixture(autouse=True)
def device():
    if not capability.check_accelerator("acl", backend=jt).enabled or not soc_name().startswith("Ascend910B"):
        pytest.skip("requires Ascend910B")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, acl_allow_hf32=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == 0


def compare(var, expected, *, exact=False):
    var.sync(True)
    if expected.size:
        assert var.location() == "device"
    actual = (var.float32() if str(var.dtype) == "bfloat16" else var).numpy()
    assert actual.shape == expected.shape
    if exact:
        np.testing.assert_array_equal(actual, expected)
        if actual.dtype.kind == "f":
            zeros = expected == 0
            np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(expected[zeros]))
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 3, 5), (2, 1, 3, 5), (1, 2, 3, 1, 5)])
def test_linear_gradients(shape):
    rng = np.random.RandomState(319)
    a, w, b, g = [rng.uniform(-1, 1, s).astype("float32")
                  for s in (shape, (7, 5), (7,), shape[:-1]+(7,))]
    x, weight, bias = map(jt.array, (a, w, b))
    y = jt.nn.linear(x, weight, bias)
    assert y._producer_name() == "mapped_matmul"
    dx, dw, db = jt.grad((y * jt.array(g)).sum(), [x, weight, bias])
    compare(y, a @ w.T + b)
    compare(dx, g @ w)
    compare(dw, g.reshape(-1, 7).T @ a.reshape(-1, 5))
    compare(db, g.reshape(-1, 7).sum(0))


def test_provider_override_and_shape_errors():
    x, w, b = jt.ones((2, 3, 5)), jt.ones((5, 5)), jt.ones(5)
    with override_kernel("linear_bias_accumulator", "acl", lambda x, w, b: x + 2):
        compare(jt.nn.linear(x, w, b), np.full((2, 3, 5), 3.))
    with pytest.raises(jt.JittorShapeError):
        jt.nn.linear(x, jt.ones((5, 2)), b)


@pytest.mark.parametrize("training", [False, True])
def test_linear_silu_replay(training):
    class Model(jt.Module):
        def execute(self, x, w, b):
            return jt.nn.silu(jt.nn.linear(x, w, b))

    model = Model()
    def step(x, w, b):
        y = model(x, w, b)
        return y, jt.grad(y.sum(), x)
    rng = np.random.RandomState(132)
    with jt.flag_scope(no_grad=int(not training)):
        replay = jt.capture_step(step) if training else jt.graph_replay(model)
        try:
            for _ in range(7):
                a, w, b = [rng.rand(*s).astype("float32") for s in [(3, 4, 5), (7, 5), (7,)]]
                result = replay(*map(jt.array, (a, w, b)))
                z = a @ w.T + b
                sig = 1 / (1 + np.exp(-z))
                want = z * sig
                compare(result[0] if training else result, want)
                if training:
                    compare(result[1], (sig * (1 + z * (1 - sig))) @ w)
            assert replay.stats["graph"] > 0
        finally:
            replay.invalidate()


@pytest.mark.parametrize("count", [1, 8, 53, 65, 200])
def test_sgd_pointer_lists(count):
    from jittor.backends.acl.kernels.ops.fused_sgd_op import fused_sgd_acl
    rng = np.random.RandomState(159)
    src = [[rng.uniform(-1, 1, n % 17 + 1).astype("float32") for n in range(count)] for _ in range(3)]
    ps, vs, gs = [list(map(jt.array, values)) for values in src]
    result = fused_sgd_acl(ps, vs, gs, .125, .5, .25, 0., False, step=2)
    for n, (p, v, g) in enumerate(zip(*src)):
        want = v*.5 + g + .25*p
        compare(result[0][n], p-.125*want)
        compare(result[1][n], want)


def adamw_expected(p, m, v, g, step, lr, beta1, beta2, decay, eps):
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * (g * g)
    update = (m / (1 - beta1 ** step)) / (np.sqrt(v / (1 - beta2 ** step)) + eps)
    return p * (1 - lr * decay) - lr * update, m, v


@pytest.mark.parametrize("count,step,config", [
    (8, 1, (.001, .9, .999, .01, 1e-8)),
    (16, 3, (.0125, 0., .75, 0., .001)),
    (53, 5, (.0625, .5, 0., .125, .03125)),
    (200, 2, (.01, .875, .95, .2, 1e-5)),
])
def test_fused_adamw_tensor_lists(count, step, config):
    from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl

    rng = np.random.RandomState(278)
    groups = [[], [], [], []]
    expected = []
    for i in range(count):
        n = 1 + i % 37
        p, m, g = rng.uniform(-1, 1, (3, n)).astype(np.float32)
        v = rng.uniform(.125, 1, n).astype(np.float32)
        for group, value in zip(groups, (p, m, v, g)):
            group.append(jt.array(value))
        expected.append(adamw_expected(p, m, v, g, step, *config))
    # The fused ABI receives the number of already completed updates.
    completed = jt.array([step - 1], dtype="float32")
    outputs = fused_adamw_acl(*groups, completed, *config)
    for result, reference in zip(zip(*outputs), expected):
        for var, value in zip(result, reference):
            compare(var, value)


def test_fused_adamw_capture_with_changing_step():
    from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl

    config = (.03125, .5, .875, .125, .001)
    p = np.linspace(-1, 1, 17, dtype=np.float32)
    m, v = np.zeros_like(p), np.zeros_like(p)
    state = [jt.array(value) for value in (p, m, v)]

    def update(gradient, step):
        outputs = fused_adamw_acl(*([var] for var in state), [gradient], step, *config)
        for var, (new,) in zip(state, outputs):
            var.update(new)
        return tuple(group[0].clone() for group in outputs)

    captured = jt.capture_step(update)
    try:
        for i in range(1, 9):
            gradient = np.cos(np.arange(p.size, dtype=np.float32) + i)
            p, m, v = adamw_expected(p, m, v, gradient, i, *config)
            got = captured(jt.array(gradient), jt.array([i - 1], dtype="float32"))
            for var, reference in zip(got, (p, m, v)):
                compare(var, reference)
        assert captured.stats["graph"] > 0
    finally:
        captured.invalidate()


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_conv_transpose_corners(dtype):
    # Disjoint windows make each nonfinite contribution independently visible.
    a = np.array([0., -0., np.inf, -np.inf, np.nan, -2.], dtype=dtype).reshape(1, 1, 2, 3)
    w = np.ones((1, 1, 2, 2), dtype=dtype)
    x, weight = jt.array(a), jt.array(w)
    out = jt.nn.conv_transpose2d(x, weight, stride=2)
    g = np.arange(24, dtype=dtype).reshape(1, 1, 4, 6)
    dx = jt.grad((out * jt.array(g)).sum(), x)
    compare(dx, g.reshape(1, 1, 2, 2, 3, 2).sum((3, 5)), exact=True)
    compare(out, np.repeat(np.repeat(a, 2, -2), 2, -1) + np.array(0., dtype=dtype), exact=True)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_silu_strides_edges_and_empty(dtype):
    data = np.array([[-np.inf, -0., 0., np.inf], [-1., 1., np.nan, 2.]], dtype="float32")
    x = jt.array(data, dtype=dtype)._storage_permute((1, 0))
    g = np.array([[-1., 2., -0., 1.], [0., -1., 2., -2.]], dtype="float32").T
    y = jt.nn.silu(x)
    assert y._producer_name() == "mapped_activation"
    dx = jt.grad((y * jt.array(g.copy(), dtype=dtype)).sum(), x)
    with np.errstate(invalid="ignore"):
        s = 1 / (1 + np.exp(-data.T))
        expected = data.T * s
        slope = g * (s * (1 + data.T * (1 - s)))
    for var, ref in [(y, expected), (dx, slope)]:
        var.sync(True)
        assert var.location() == "device"
        got = (var.float32() if dtype == "bfloat16" else var).numpy()
        tol = {"float32": 2e-6, "float16": 1e-3, "bfloat16": 8e-3}[dtype]
        np.testing.assert_allclose(got, ref, rtol=tol, atol=0, equal_nan=True)
        zero = ref == 0
        np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(ref[zero]))
    empty = jt.empty((2, 0, 5), dtype)
    compare(jt.nn.silu(empty), np.empty((2, 0, 5)), exact=True)


def test_silu_second_derivative_and_high_rank():
    a = np.linspace(-4., 4., 32, dtype="float32").reshape((2, 1, 2, 1, 2, 1, 2, 1, 2))
    x = jt.array(a)
    g = jt.grad(jt.nn.silu(x).sum(), x, retain_graph=True)
    s = 1 / (1 + np.exp(-a))
    compare(g, s * (1 + a * (1 - s)))
    compare(jt.grad(g.sum(), x), s * (1 - s) * (2 + a * (1 - 2 * s)))


def test_transpose_convolution_inference_only_runner(monkeypatch):
    from jittor.backends.acl.kernels.ops import conv_op

    # Exercise the retained CodeOp on the available device while selecting
    # the inference-only branch explicitly. The 310P suite owns SoC admission.
    monkeypatch.setattr(conv_op, "soc_name", lambda: "Ascend310P")
    data = np.arange(12, dtype="float32").reshape(1, 2, 2, 3)
    kernel = np.arange(8, dtype="float32").reshape(2, 1, 2, 2)
    bias = np.array([.5, -1.], dtype="float32")
    geometry = ((2, 2), (0, 1), (1, 0), (1, 1), 2)
    args = (*map(jt.array, (data, kernel, bias)), *geometry)
    operation = conv_op.ConvTranspose2dACL()
    with pytest.raises(RuntimeError, match="gradients require Ascend910B"):
        operation(*args)
    with jt.no_grad():
        compare(operation(*args), conv_transpose2d(data, kernel, bias, *geometry), exact=True)


def test_stacked_linear_strided_input():
    rng = np.random.RandomState(98)
    a, w, b = [rng.randn(*shape).astype("float32") for shape in [(3, 2, 5), (7, 5), (7,)]]
    x = jt.array(a)._storage_permute((1, 0, 2))
    weight, bias = jt.array(w), jt.array(b)
    y = jt.nn.linear(x, weight, bias)
    compare(y, a.transpose(1, 0, 2) @ w.T + b)
    dx, dw = jt.grad(y.sum(), [x, weight])
    compare(dx, np.broadcast_to(w.sum(0), (2, 3, 5)))
    compare(dw, np.broadcast_to(a.sum((0, 1)), w.shape))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_silu_double_backward_saturation(dtype):
    x = jt.array([-100., 90., np.inf, -np.inf, -18.], dtype=dtype)
    seed = jt.ones_like(x).start_grad()
    first = jt.grad((jt.nn.silu(x) * seed).sum(), x, retain_graph=True)
    curvature, slope = jt.grad(first.sum(), [x, seed])
    # CPU torch.autograd differentiates the saved, dtype-rounded sigmoid.
    # At -18 this rounds to zero in FP16 even though the first fused SiLU
    # derivative itself has a representable subnormal result.
    for var, ref in [(curvature, [0., 0., np.nan, np.nan]),
                     (slope, [-0., 1., np.nan, np.nan])]:
        compare(var[:4], np.asarray(ref, dtype="float32"), exact=True)
    if dtype == "float16":
        compare(curvature[4:], np.array([0.], dtype="float32"), exact=True)
        compare(slope[4:], np.array([-0.], dtype="float32"), exact=True)


@pytest.mark.parametrize("groups", [1, 2])
def test_transpose_convolution_empty_batch(groups):
    x = jt.empty((0, 2, 3, 4))
    w = jt.ones((2, 3, 2, 2))
    b = jt.ones(3 * groups)
    y = jt.nn.conv_transpose2d(x, w, b, stride=2, groups=groups)
    compare(y, np.empty((0, 3 * groups, 6, 8)), exact=True)
    for grad, source in zip(jt.grad(y.sum(), [x, w, b]), (x, w, b)):
        compare(grad, np.zeros(tuple(source.shape), dtype="float32"), exact=True)


@pytest.mark.parametrize("shape", [(0,), (3, 0), (2, 3, 0), (0, 2, 5), (2, 0, 5)])
def test_linear_empty_rows_and_contractions(shape):
    bias = np.array([-0., 0., np.nan, -np.inf, 3.], dtype="float32")
    x, w, b = jt.empty(shape), jt.empty((5, shape[-1])), jt.array(bias)
    y = jt.nn.linear(x, w, b)
    compare(y, np.broadcast_to(bias, shape[:-1] + (5,)), exact=True)
    dx, dw, db = jt.grad(y.sum(), [x, w, b])
    compare(dx, np.zeros(shape, dtype="float32"), exact=True)
    compare(dw, np.zeros((5, shape[-1]), dtype="float32"), exact=True)
    compare(db, np.full(5, np.prod(shape[:-1]), dtype="float32"), exact=True)
