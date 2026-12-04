"""Single-pass 910B SGD, including the by-value launch arguments under replay."""
import itertools

import jittor as jt
import numpy as np
import pytest

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels._soc import soc_name


@pytest.fixture(autouse=True)
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires an ACL device")
    if not soc_name().startswith("Ascend910B"):
        pytest.skip("requires Ascend910B")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == 0


def expected(p, v, g, lr, momentum, decay, dampening, nesterov, maximize, first):
    # Binary-fraction coefficients allow an exact, independently computed
    # reference for the grouped Foreach products and sums.
    sign = -1 if maximize else 1
    if not momentum:
        return p * (1 - lr * decay) - lr * sign * g, v
    retained = 1 if first else 1 - dampening
    velocity = sign * g if first else momentum * v + retained * sign * g
    if decay:
        velocity = velocity + retained * decay * p
    if nesterov:
        result = p * (1 - lr * decay) - lr * sign * g - (lr * momentum) * velocity
    else:
        result = p - lr * velocity
    return result, velocity


def check(values, reference):
    jt.sync(values)
    for result, wanted in zip(values, reference):
        assert result.location() == "device"
        np.testing.assert_array_equal(result.numpy(), wanted)


@pytest.mark.parametrize("config", itertools.product(
    (0., 0.5), (0., 0.125), (0., 0.25), (False, True), (False, True), (False, True)))
def test_sgd_update_rule(config):
    rng = np.random.RandomState(91)
    p, v, g = [rng.normal(size=(5, 11)).astype(np.float32) for _ in range(3)]
    lr = 0.0625
    pv, vv, gv = map(jt.array, (p, v, g))
    results = jt.fused_sgd([pv], [vv], [gv], lr, *config)
    check(results, expected(p, v, g, lr, *config))


@pytest.mark.parametrize("count", [1, 8, 16, 53, 64, 65, 200])
def test_list_boundaries_and_tails(count):
    sizes = (1, 3, 127, 4095, 4096, 4097, 8197)
    rng = np.random.RandomState(37)
    data = [[rng.normal(size=sizes[i % len(sizes)]).astype(np.float32)
             for i in range(count)] for _ in range(3)]
    args = (0.03125, 0.5, 0.125, 0.25, True, True, False)
    references = [expected(*tensors, *args) for tensors in zip(*data)]
    p, v, g = [[jt.array(x) for x in group] for group in data]
    results = jt.fused_sgd(p, v, g, *args)
    check(results, [pair[side] for side in (0, 1) for pair in references])


def test_first_step_ignores_uninitialized_velocity():
    p = np.array([1., -2., 3., 4.], np.float32)
    v = np.array([np.nan, np.inf, -np.inf, -0.], np.float32)
    g = np.array([-0., 1., -2., -0.], np.float32)
    config = (0.25, 0.5, 0., 0.75, False, False, True)
    pv, vv, gv = map(jt.array, (p, v, g))
    out = jt.fused_sgd([pv], [vv], [gv], *config)
    check(out, expected(p, v, g, *config))
    np.testing.assert_array_equal(np.signbit(out[1].numpy()), np.signbit(g))


def test_device_rate_and_changing_gradient_replay():
    p = np.array([2., 4., 6.], np.float32)
    v = np.zeros_like(p)
    pv, vv = jt.array(p), jt.array(v)

    def step(gradient, rate):
        result = jt.fused_sgd([pv], [vv], [gradient], 0., 0.5, 0., 0.,
                              False, False, False, [rate])
        pv.update(result[0])
        vv.update(result[1])
        return result[0].clone(), result[1].clone()

    captured = jt.capture_step(step)
    try:
        for i in range(12):
            lr = (i + 1) / 128
            g = np.array([i, 1 - i, -2.], np.float32)
            p, v = expected(p, v, g, lr, 0.5, 0., 0., False, False, False)
            out = captured(jt.array(g), jt.array(np.array([lr], np.float32)))
            check(out, (p, v))
        assert captured.stats["graph"] > 0
    finally:
        captured.invalidate()


@pytest.mark.parametrize("dtype", [
    "float16", "bfloat16", "float32", "float64", "int8", "uint8", "int16",
    "uint16", "int32", "uint32", "int64", "uint64", "bool",
])
def test_optimizer_tensor_rate_coercion_under_replay(dtype):
    from jittor.backends.acl.kernels.ops.fused_sgd_op import fused_sgd_acl

    p, v, g = (jt.array([x]) for x in (16., 0., 2.))

    def step(rate):
        params, velocities = fused_sgd_acl([p], [v], [g], rate, .5, 0., 0., False, step=2)
        p.update(params[0])
        v.update(velocities[0])
        return params[0].clone()

    captured = jt.capture_step(step)
    expected_p, expected_v = 16., 0.
    try:
        for i in range(8):
            if dtype == "bool":
                rate = bool(i % 2)
            elif "int" in dtype:
                rate = i % 3
            else:
                rate = (i + 1) / 32
            expected_v = .5 * expected_v + 2.
            expected_p -= rate * expected_v
            result = captured(jt.array([rate], dtype=dtype))
            check([result], [np.array([expected_p], np.float32)])
        if dtype in ("float64", "int64", "uint64"):
            assert captured.stats["graph"] == 0  # the scalar readback rejects capture
        else:
            assert captured.stats["graph"] > 0
    finally:
        captured.invalidate()


def test_foreach_graph_rate_survives_device_slot_reuse():
    parameter, velocity, gradient = (jt.array([v]) for v in (8., 0., 1.))

    def step(g):
        result = jt.fused_sgd([parameter], [velocity], [g], .25, 0., 0., 0.,
                              False, False, False)
        parameter.update(result[0])
        return result[0].clone()

    captured = jt.capture_step(step)
    try:
        for _ in range(7):
            captured(gradient).sync()
        before = float(parameter.item())
        other = jt.array([32.])
        # Retire every slot while the old graph is still alive.
        for _ in range(520):
            result = jt.fused_sgd([other], [velocity], [gradient], .03125, 0., 0., 0.,
                                  False, False, False)
            other.update(result[0])
            result[0].sync()
        launches = captured.stats["graph"]
        assert float(captured(gradient).item()) == before - .25
        assert captured.stats["graph"] == launches + 1
    finally:
        captured.invalidate()


@pytest.mark.parametrize("momentum,nesterov", [(0., False), (.5, False), (.5, True)])
def test_foreach_live_rate_with_aliased_gradient(momentum, nesterov):
    # A gradient alias requires Foreach pass ordering. Nesterov and plain SGD
    # scale p first, so the later gradient read sees that scaled parameter.
    from jittor.backends.acl.kernels.ops.fused_sgd_op import fused_sgd_acl

    p = np.array([2., -4., 8.], np.float32)
    v = np.array([3., 5., -7.], np.float32)
    lr, decay = .125, .25
    pv, vv = jt.array(p), jt.array(v)
    params, velocities = fused_sgd_acl([pv], [vv], [pv], jt.array([lr]),
                                       momentum, decay, 0., nesterov, step=2)
    new_v = momentum * v + p + decay * p if momentum else v
    scaled = p * (1 - lr * decay)
    new_p = scaled - lr * scaled if not momentum or nesterov else p - lr * new_v
    if nesterov:
        new_p -= lr * momentum * new_v
    check([*params, *velocities], (new_p, new_v))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape,axes", [((13, 17), (0,)), ((2, 7, 9, 13), (0, 1)),
                                       ((64, 192), (0,))])
@pytest.mark.parametrize("keepdims", [False, True])
def test_outer_sum_graph_gradient(dtype, shape, axes, keepdims):
    def step(x, cotangent):
        out = x.sum(axes, keepdims=keepdims)
        return out, jt.grad((out * cotangent).sum(), x)

    run = jt.capture_step(step)
    rng = np.random.RandomState(17)
    try:
        for _ in range(7):
            # Representable samples and bounded integer sums make all three
            # precisions directly comparable to the independent FP32 sum.
            a = rng.randint(-2, 3, size=shape).astype(np.float32)
            value = a.sum(axis=axes, keepdims=keepdims)
            g = rng.randint(-4, 5, size=value.shape).astype(np.float32)
            ref_grad = np.broadcast_to(g.reshape((1,) * len(axes) + shape[len(axes):]), shape)
            out, grad = run(jt.array(a).cast(dtype), jt.array(g).cast(dtype))
            check([out.float32(), grad.float32()], [value, ref_grad])
        assert run.stats["graph"] > 0
    finally:
        run.invalidate()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("ignore", [None, -100, 2, 9])
def test_cross_entropy_mask_replay(dtype, reduction, ignore):
    def step(x, labels):
        loss = jt.nn.cross_entropy_loss(x, labels, reduction=reduction, ignore_index=ignore)
        return loss, jt.grad(loss.sum(), x)

    captured = jt.capture_step(step)
    rng = np.random.RandomState(23)
    try:
        for i in range(8):
            a = rng.randn(7, 5).astype(np.float32)
            labels = np.roll(np.array([0, 2, 3, -100, 5, np.iinfo(dtype).max, np.iinfo(dtype).min], dtype=dtype), i)
            if i == 7:
                labels.fill(-100)
            valid = (labels >= 0) & (labels < 5)
            if ignore is not None:
                valid &= labels != ignore
            prob = np.exp(a - a.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            loss = np.zeros(7, np.float32)
            loss[valid] = -np.log(prob[valid, labels[valid]])
            grad = prob.copy()
            grad[valid, labels[valid]] -= 1
            grad[~valid] = 0
            if reduction == "sum":
                loss = loss.sum()
            elif reduction == "mean":
                loss = loss.sum() / valid.sum() if valid.any() else np.nan
                if valid.any():
                    grad /= valid.sum()
                else:
                    grad.fill(np.nan)
            target = jt.array(labels, dtype=labels.dtype.name)
            assert str(target.dtype) == labels.dtype.name
            got_loss, got_grad = captured(jt.array(a), target)
            for result, ref in ((got_loss, loss), (got_grad, grad)):
                result.sync()
                assert result.location() == "device"
                np.testing.assert_allclose(result.numpy(), ref, rtol=1e-5, atol=1e-6, equal_nan=True)
        assert captured.stats["graph"] > 0
    finally:
        captured.invalidate()


def test_capture_retains_all_sgd_argument_batches():
    # Each descriptor batch has a distinct set of addresses. Overwriting the
    # first launch's host arguments during capture would update the last group twice.
    count = 67
    initial = [np.full((i % 5 + 1,), i + 1., dtype=np.float32) for i in range(count)]
    params = list(map(jt.array, initial))
    velocities = [jt.array(np.zeros_like(x)) for x in initial]
    gradients = [jt.array(np.full_like(x, 1. + i % 3)) for i, x in enumerate(initial)]

    def step(rate):
        updated = jt.fused_sgd(params, velocities, gradients, 0., .5, 0., 0.,
                               False, False, False, [rate])
        for dst, src in zip(params + velocities, updated):
            dst.update(src)
        return updated[0].clone()

    run = jt.capture_step(step)
    try:
        refs = initial
        vrefs = [np.zeros_like(x) for x in refs]
        for i in range(8):
            lr = (i + 1) / 128
            run(jt.array([lr])).sync()
            vrefs = [.5 * v + (1. + j % 3) for j, v in enumerate(vrefs)]
            refs = [p - lr * v for p, v in zip(refs, vrefs)]
        check(params + velocities, refs + vrefs)
        assert run.stats["graph"] > 0
    finally:
        run.invalidate()
