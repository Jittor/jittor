"""Native neural nodes and the ACL foreach SGD boundary on a real device."""
import math

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels._soc import soc_name
from jittor.backends.acl.kernels.ops.conv_op import ConvACL
from jittor.backends.acl.kernels.ops.embedding_op import EmbeddingACL
from jittor.backends.acl.kernels.ops.fused_sgd_op import fused_sgd_acl
from jittor.backends.acl.kernels.ops.gelu_op import GeluACL
from jittor.backends.acl.kernels.ops.norms_op import BatchNormACL, LayerNormACL
from jittor.backends.acl.kernels.ops.pool_op import PoolACL
from jittor.backends.acl.kernels.ops.relu_op import ReLUACL
from jittor.backends.acl.kernels.ops.softmax_op import SoftmaxACL


@pytest.fixture(autouse=True)
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires an ACL device")
    if not soc_name().startswith("Ascend910B"):
        pytest.skip("910B neural runner acceptance")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, amp_reg=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == 0


def tensor(values, dtype):
    return jt.array(values.astype(np.float32)).cast(dtype)


def check(value, expected, dtype):
    value.sync()
    assert str(value.dtype) == dtype and value.location() == "device"
    tol = {"float32": 2e-5, "float16": 3e-3, "bfloat16": 2e-2}[dtype]
    np.testing.assert_allclose(value.float32().numpy(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["relu", "none", "tanh", "softmax"])
def test_activation_strided_vjp(dtype, kind):
    base = np.arange(-15, 15).reshape(2, 3, 5) / 8
    src = base.transpose(2, 0, 1)
    cot = np.random.RandomState(19).randint(-8, 9, src.shape) / 8
    x = tensor(base, dtype)._storage_permute((2, 0, 1))
    assert not x._storage_is_contiguous()
    if kind == "relu":
        y = ReLUACL()(x)
        ref, grad = np.maximum(src, 0), cot * (src > 0)
    elif kind == "softmax":
        y = SoftmaxACL()(x, 1)
        e = np.exp(src - src.max(axis=1, keepdims=True))
        ref = e / e.sum(axis=1, keepdims=True)
        grad = ref * (cot - (cot * ref).sum(axis=1, keepdims=True))
    elif kind == "tanh":
        y = GeluACL()(x, kind)
        k = math.sqrt(2 / math.pi)
        t = np.tanh(k * (src + 0.044715 * src**3))
        ref = src * (1 + t) / 2
        grad = cot * (1 + t + src * (1 - t*t) * k * (1 + 3 * 0.044715 * src**2)) / 2
    else:
        y = GeluACL()(x, kind)
        cdf = (1 + np.vectorize(math.erf)(src / math.sqrt(2))) / 2
        ref = src * cdf
        grad = cot * (cdf + src * np.exp(-src**2/2) / math.sqrt(2*math.pi))
    assert y._producer_op() == "mapped_activation"
    dx = jt.grad((y * tensor(cot, dtype)).sum(), x)
    check(y, ref, dtype)
    check(dx, grad, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["layer", "batch-train", "batch-eval"])
def test_normalization_affine_vjp(dtype, kind):
    rng = np.random.RandomState(27)
    shape = (2, 3, 5, 2)
    layer = kind == "layer"
    src = rng.randint(-12, 20, shape) / 8
    cot = rng.randint(-6, 9, shape) / 8
    affine = shape[-2:] if layer else shape[1:2]
    w, b = rng.randint(3, 12, affine)/8, rng.randint(-3, 4, affine)/8
    x, weight, bias = (tensor(v, dtype) for v in (src, w, b))
    axes = (2, 3) if layer else (0, 2, 3)
    parameter_axes = (0, 1) if layer else axes
    view = (1, 1) + affine if layer else (1, 3, 1, 1)
    eps = 0.0125
    if layer:
        y = LayerNormACL(affine, eps)(x, weight, bias)
    else:
        mean0, var0 = np.arange(3)/4, 1+np.arange(3)/8
        running_mean, running_var = (tensor(v, dtype) for v in (mean0, var0))
        y = BatchNormACL(eps, 0.25, kind == "batch-train")(x, weight, bias, running_mean, running_var)
    if kind == "batch-eval":
        mean, var = mean0.reshape(view), var0.reshape(view)
    else:
        mean, var = src.mean(axis=axes, keepdims=True), src.var(axis=axes, keepdims=True)
    inv = 1 / np.sqrt(var + eps)
    norm = (src - mean) * inv
    slope = cot * w.reshape(view)
    dx = inv * slope if kind == "batch-eval" else inv * (
        slope - slope.mean(axis=axes, keepdims=True) - norm * (norm*slope).mean(axis=axes, keepdims=True))
    grads = jt.grad((y*tensor(cot, dtype)).sum(), [x, weight, bias])
    check(y, norm*w.reshape(view) + b.reshape(view), dtype)
    for v, ref in zip(grads, (dx, (cot*norm).sum(axis=parameter_axes), cot.sum(axis=parameter_axes))):
        check(v, ref, dtype)
    if kind == "batch-train":
        count = src.size // shape[1]
        check(running_mean, 0.75*mean0 + 0.25*mean.reshape(-1), dtype)
        check(running_var, 0.75*var0 + 0.25*var.reshape(-1)*count/(count-1), dtype)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("biased", [True, False])
def test_grouped_dilated_conv2d(dtype, biased):
    rng = np.random.RandomState(9)
    src = rng.randint(-4, 5, (2, 4, 6, 7)) / 8
    weights = rng.randint(-3, 4, (6, 2, 2, 3)) / 8
    biases = np.arange(6) / 8
    padded = np.pad(src, ((0, 0), (0, 0), (1, 1), (0, 0)))
    ref = np.zeros((2, 6, 3, 5))
    cot = rng.randint(-4, 5, ref.shape) / 8
    dx, dw = np.zeros_like(padded), np.zeros_like(weights)
    for oc, ic, h, w in np.ndindex(*weights.shape):
        channel = oc // 3 * 2 + ic
        window = (slice(None), channel, slice(2*h, 2*h+6, 2), slice(w, w+5))
        ref[:, oc] += padded[window] * weights[oc, ic, h, w]
        dx[window] += cot[:, oc] * weights[oc, ic, h, w]
        dw[oc, ic, h, w] = (padded[window] * cot[:, oc]).sum()
    x, weight, bias = (tensor(v, dtype) for v in (src, weights, biases))
    y = ConvACL()(x, weight, bias if biased else None, (2, 1), (1, 0), (2, 1), 2)
    grads = jt.grad((y*tensor(cot, dtype)).sum(), [x, weight, bias] if biased else [x, weight])
    check(y, ref + (biases.reshape(1, 6, 1, 1) if biased else 0), dtype)
    for g, r in zip(grads, (dx[:, :, 1:-1], dw, cot.sum(axis=(0, 2, 3)))):
        check(g, r, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_pool_indices_and_embedding_repeated_rows(dtype):
    src = np.array([[[[0, 5, 2, 4], [3, 1, 8, 7]]]])
    x = tensor(src, dtype)
    value, index = PoolACL(2, 2, return_indices=True)(x)
    check(value, [[[[5, 8]]]], dtype)
    np.testing.assert_array_equal(index.numpy(), [[[[1, 6]]]])
    check(jt.grad(value.sum(), x), [[[[0, 1, 0, 0], [0, 0, 1, 0]]]], dtype)
    ids = np.array([[3, 1, 3], [2, 0, 3]], np.int32)
    rows = np.arange(25).reshape(5, 5)/4
    table = tensor(rows, dtype)
    out = EmbeddingACL(padding_idx=1)(jt.array(ids), table)
    check(out, rows[ids], dtype)
    check(jt.grad(out.sum(), table), np.broadcast_to([[1], [0], [1], [3], [0]], rows.shape), dtype)


def test_softmax_graph_replays_new_input():
    class Model(jt.Module):
        def execute(self, x):
            return SoftmaxACL()(ReLUACL()(x), 1)
    with jt.no_grad():
        model = jt.graph_replay(Model())
        try:
            for step in range(9):
                a = np.roll(np.arange(24).reshape(2, 3, 4)/4-2, step, axis=1)
                e = np.exp(np.maximum(a, 0))
                check(model(tensor(a, "float32")), e/e.sum(axis=1, keepdims=True), "float32")
            assert model.stats["graph"] > 0
        finally:
            model.invalidate()


def test_sgd_validation_and_broadcast_velocity():
    def update(p, v, g, **kwargs):
        return fused_sgd_acl(p, v, g, 0.25, kwargs.get("momentum", 0.5), 0.5, 0.2, True)
    p, v, g = jt.ones((2, 3)), jt.zeros((2, 3)), jt.ones((2, 3))
    for args, error, message in [
        (([], [], []), ValueError, "TensorLists"),
        (([p], [], [g]), ValueError, "TensorLists"),
        (([p], [v.reshape(3, 2)], [g]), ValueError, "shapes"),
        (([p], [v], [g.float16()]), TypeError, "identical dtypes"),
        (([p.float16()], [v.float16()], [g.float16()]), TypeError, "float32"),
    ]:
        with pytest.raises(error, match=message):
            update(*args)
    params, velocity = update([p], [v], [g])
    check(params[0], np.full((2, 3), 1-0.25*2.25), "float32")
    check(velocity[0], np.full((2, 3), 1.5), "float32")
    p = jt.ones((2, 3))
    params, velocity = update([p], [v], [g], momentum=0)
    assert velocity[0] is v
    check(params[0], np.full((2, 3), 1-0.25*1.5), "float32")


def test_invalid_geometry_and_activation():
    x = jt.ones((2, 3, 4))
    with pytest.raises(ValueError, match="approximation"):
        GeluACL()(x, "other")
    with pytest.raises(TypeError):
        ReLUACL()(x.int32())
    with pytest.raises(RuntimeError, match="dimension"):
        SoftmaxACL()(x, 3)
    with pytest.raises(ValueError, match="matching"):
        ConvACL()(x, x)
    with pytest.raises(ValueError, match="dilation"):
        PoolACL(2, dilation=2)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_average_pool_overlapping_low_precision_windows(dtype):
    src = np.arange(30).reshape(1, 1, 5, 6)/8
    x = tensor(src, dtype)
    y = PoolACL((3, 2), (2, 2), (1, 0), ceil_mode=True, count_include_pad=False, op="mean")(x)
    cot = np.arange(9).reshape(1, 1, 3, 3)/4
    ref, grad = np.empty_like(cot), np.zeros_like(src)
    for i, j in np.ndindex(3, 3):
        window = (0, 0, slice(max(0, 2*i-1), min(5, 2*i+2)), slice(2*j, 2*j+2))
        ref[0, 0, i, j] = src[window].mean()
        grad[window] += cot[0, 0, i, j]/src[window].size
    check(y, ref, dtype)
    check(jt.grad((y*tensor(cot, dtype)).sum(), x), grad, dtype)


def test_capture_sgd_guards_and_first_momentum_step():
    p = jt.ones((2, 5)).start_grad()
    opt = jt.nn.SGD([p], lr=0.125, momentum=0.5, weight_decay=0.25, dampening=0.25, nesterov=True)
    def step(x):
        opt.step((p*x).sum())
    captured = jt.capture_step(step)
    rate = jt.ones((2, 5))
    ref, velocity = 1., 0.
    try:
        for i in range(16):
            if i == 9:
                opt.lr = 0.0625
            if i == 12:
                opt.momentum = 0.
            dp = 1. + 0.25*ref
            if opt.momentum:
                velocity = dp if i == 0 else 0.5*velocity + 0.75*dp
            ref -= opt.lr*(dp + opt.momentum*velocity)
            captured(rate)
            check(p, np.full((2, 5), ref), "float32")
        assert captured.stats["graph"] > 0
    finally:
        captured.invalidate()


def test_sgd_leaves_unused_and_frozen_parameters_alone():
    a, b = (jt.ones((2, 3)).start_grad() for _ in range(2))
    frozen = jt.ones(3).stop_grad()
    opt = jt.nn.SGD([a, b, frozen], lr=0.125, momentum=0.5, weight_decay=0.25, dampening=0.25)
    with pytest.warns(UserWarning, match="receives no gradient"):
        opt.step(a.sum())
    check(a, np.full((2, 3), 1-0.125*1.25), "float32")
    check(b, np.ones((2, 3)), "float32")
    opt.step((a+b+frozen).sum())
    check(b, np.full((2, 3), 1-0.125*1.25), "float32")
    check(frozen, np.ones(3), "float32")


def test_batch_norm_storage_strides():
    base = np.arange(60).reshape(2, 3, 5, 2)/8
    x = tensor(base, "float32")._storage_permute((0, 1, 3, 2))
    assert not x._storage_is_contiguous()
    src = base.transpose(0, 1, 3, 2)
    w = np.array([0.5, -1., 2.])
    y = BatchNormACL(0.125, is_train=False)(
        x, tensor(w, "float32"), jt.zeros(3), jt.zeros(3), jt.ones(3))
    ref = src * w.reshape(1, 3, 1, 1) / math.sqrt(1.125)
    cot = np.arange(src.size).reshape(src.shape)/8
    dx = jt.grad((y*tensor(cot, "float32")).sum(), x)
    check(y, ref, "float32")
    check(dx, cot * w.reshape(1, 3, 1, 1) / math.sqrt(1.125), "float32")


@pytest.mark.parametrize("label_dtype", [np.int32, np.int64])
def test_cross_entropy_ignored_and_out_of_range_rows(label_dtype):
    logits = np.arange(24).reshape(4, 6)/8
    labels = np.array([3, 1, 6, -2], dtype=label_dtype)
    x = tensor(logits, "float32")
    y = jt.nn.cross_entropy_loss(x, jt.array(labels), ignore_index=1, reduction="none")
    prob = np.exp(logits[0] - logits[0].max())
    prob /= prob.sum()
    ref = np.zeros_like(logits)
    ref[0] = prob
    ref[0, 3] -= 1.
    check(y, [-np.log(prob[3]), 0., 0., 0.], "float32")
    check(jt.grad(y.sum(), x), ref, "float32")


@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_pool_capture_tracks_inputs_and_running_stats(training):
    mean = jt.array(np.zeros(3, np.float32)).stop_grad()
    variance = jt.array(np.ones(3, np.float32)).stop_grad()
    w = jt.array(np.array([0.5, 1., 1.5], np.float32))
    b = jt.array(np.array([0.25, -0.25, 0.5], np.float32))
    norm = BatchNormACL(0.125, momentum=0.25, is_train=training)
    pool = PoolACL(2, 2, op="mean")

    def step(x):
        return pool(norm(x, w, b, mean, variance))

    captured = jt.capture_step(step)
    ref_mean, ref_var = np.zeros(3), np.ones(3)
    try:
        for i in range(9):
            src = (np.arange(96).reshape(2, 3, 4, 4) * (1 + i/16) + i)/32
            if training:
                m, v = src.mean(axis=(0, 2, 3)), src.var(axis=(0, 2, 3))
                ref_mean = 0.75*ref_mean + 0.25*m
                ref_var = 0.75*ref_var + 0.25*v*32/31
            else:
                m, v = ref_mean, ref_var
            scale = np.array([0.5, 1., 1.5]) / np.sqrt(v + 0.125)
            y = (src - m[None, :, None, None]) * scale[None, :, None, None]
            y += np.array([0.25, -0.25, 0.5])[None, :, None, None]
            pooled = y.reshape(2, 3, 2, 2, 2, 2).mean(axis=(3, 5))
            check(captured(tensor(src, "float32")), pooled, "float32")
            check(mean, ref_mean, "float32")
            check(variance, ref_var, "float32")
        assert captured.stats["graph"] > 0
    finally:
        captured.invalidate()
