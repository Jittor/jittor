"""CUDA BatchNorm dispatch, graph reuse and source-identity regressions."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability
from jittor.backends.cuda.kernels.nn import batch_norm_training_cuda as bn
from jittor.nn.functional._layout import channels_last_source, channels_last_view


@pytest.fixture(autouse=True)
def cuda():
    if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("needs CUDA")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        yield


@pytest.mark.parametrize("shape, layout, mode", [
    ((16, 8, 1, 1), "nchw", "plain"),       # segmented, scalar
    ((2, 8, 4, 4), "nchw", "relu"),          # segmented, float4
    ((16, 32, 1, 1), "nchw", "relu"),        # single stats + L2, scalar
    ((2, 32, 4, 4), "nchw", "residual"),     # single stats + L2, float4
    ((4, 32, 256, 256), "nchw", "plain"),    # segmented stats + L2
    ((2, 32, 4, 4), "nhwc", "plain"),
    ((2, 32, 4, 4), "nhwc", "relu"),
    ((2, 32, 4, 4), "nhwc", "residual"),
    ((16, 32, 1, 1), "nchw", "eval"),
    ((2, 32, 4, 4), "nchw", "eval"),
])
def test_cuda_sources_and_gradients(shape, layout, mode):
    # Balanced +/- 0.5 with eps=0.75 makes rstd exactly one. Binary fractions
    # and power-of-two counts allow exact checks including the reductions.
    n, c, h, w = shape
    index = np.arange(n * h * w).reshape(n, 1, h, w)
    x_np = np.broadcast_to((index % 2 - 0.5).astype("float32"), shape)
    dy_np = np.broadcast_to(((index // 2) % 2).astype("float32"), shape)

    def tensor(a):
        if layout == "nhwc":
            return channels_last_view(jt.array(a.transpose(0, 2, 3, 1).copy()))
        return jt.array(a.copy())

    def step():
        x, dy = tensor(x_np), tensor(dy_np)
        weight, bias = jt.ones(c) * 2, jt.ones(c) * 0.25
        inputs = [x, weight, bias]
        if mode == "eval":
            mean, var = jt.zeros(c).stop_grad(), (jt.ones(c) * 0.25).stop_grad()
            y = bn._batch_norm_eval_cuda(x, weight, bias, mean, var, 0.75)
        else:
            raw, mean, var = bn._batch_norm_cuda_statistics(x, weight, bias, 0.75)
            y = raw
            if mode == "residual":
                r = tensor(np.full(shape, 1.5, dtype="float32"))
                inputs.append(r)
                y = raw + r
            if mode != "plain":
                y = jt.nn.relu(y)
        if layout == "nhwc":
            assert channels_last_source(y) is not None
        grads = jt.grad((y * dy).sum(), inputs)
        values = [y, mean, var, *grads]
        if mode in ("relu", "residual"):
            # A second consumer must still see the original lazy output.
            values.append(raw)
        assert jt.core.dispatch_context(values)[0] == "cuda"
        return jt.fetch_sync(values)

    step()
    hits, misses = jt.core._code_source_cache_stats()
    factory = bn._batch_norm_nhwc_cls if layout == "nhwc" else bn._batch_norm_cuda_cls
    if mode == "eval":
        factory = bn._batch_norm_eval_cuda_cls
    before = factory.cache_info()
    got = step()
    after = factory.cache_info()
    assert after.misses == before.misses
    assert after.hits - before.hits == (2 if mode in ("relu", "residual") else 1)
    after_hits, after_misses = jt.core._code_source_cache_stats()
    expected_calls = {"plain": 3, "relu": 4, "residual": 4, "eval": 2}
    # The loss reduction can also use jt.code, depending on the input size.
    assert after_hits - hits >= expected_calls[mode]
    assert after_misses == misses

    raw = 2 * x_np + 0.25
    y = raw + 1.5 if mode == "residual" else raw
    g = dy_np
    if mode in ("relu", "residual"):
        g = g * (y > 0)
        y = np.maximum(y, 0)
    dw = (g * x_np).sum((0, 2, 3))
    db = g.sum((0, 2, 3))
    dx = 2 * g
    if mode != "eval":
        dx = 2 * (g - (db[:, None, None] + x_np * dw[:, None, None]) / (n * h * w))
    expected = [y, np.zeros(c), np.full(c, 0.25), dx, dw, db]
    if mode == "residual":
        expected.append(g)
    if mode in ("relu", "residual"):
        expected.append(raw)
    assert len(got) == len(expected)
    for actual, reference in zip(got, expected):
        np.testing.assert_array_equal(actual, reference)


def test_frozen_and_unsupported_inputs():
    x, w, b = jt.ones((2, 8, 4, 4)), jt.ones(8), jt.zeros(8)
    with jt.no_grad():
        y, mean, var = bn._batch_norm_cuda_statistics(x, w, b, 1e-5)
        assert all(t.is_stop_grad() for t in (y, mean, var))
        np.testing.assert_array_equal(y.numpy(), 0)
        np.testing.assert_array_equal(mean.numpy(), 1)
        np.testing.assert_array_equal(var.numpy(), 0)
        assert not bn._supports_batch_norm_eval(x, w, b, b, w, 1e-5)
    for eps in (0, -1, float("nan"), float("inf")):
        assert not bn._supports_batch_norm_training(x, w, b, eps)
        assert not bn._supports_batch_norm_eval(x, w, b, b, w, eps)
    for a, weight, bias in (
            (x, None, b), (x, w, 0), (x, jt.ones(7), b), (x, w, jt.zeros(9)),
            (jt.ones((2, 8)), w, b), (jt.zeros((0, 8, 4, 4)), w, b),
            (jt.zeros((2, 8, 0, 4, 4)), w, b)):
        assert not bn._supports_batch_norm_training(a, weight, bias, 1e-5)
        assert not bn._supports_batch_norm_eval(a, weight, bias, b, w, 1e-5)
    assert bn._supports_batch_norm_training(jt.ones((2, 8, 4)), w, b, 1e-5)
    assert bn._supports_batch_norm_training(jt.ones((2, 8, 3, 4, 4)), w, b, 1e-5)
    assert not bn._supports_batch_norm_training(jt.ones((2, 8, 3, 4, 4)).transpose(0, 2, 1, 3, 4), w, b, 1e-5)
    assert not bn._supports_batch_norm_eval(x, w, b, b, jt.ones(7), 1e-5)
    assert not bn._supports_batch_norm_eval(x, w, b, None, w, 1e-5)
    assert bn._nhwc_source(channels_last_view(jt.ones((2, 4, 4, 7)))) is None
    view = channels_last_view(jt.ones((2, 4, 4, 8)))
    assert bn._nhwc_source(view.float16()) is None
    assert bn._batch_norm_eval_cuda(view, w, b, b, w, 1e-5) is None


@pytest.mark.parametrize("shape", [(2, 8, 16), (2, 8, 4, 6, 6)])
@pytest.mark.parametrize("mode", ["plain", "relu", "residual"])
def test_nd_batch_norm_training_and_eval_parity(shape, mode):
    rng = np.random.default_rng(17)
    x_np = rng.standard_normal(shape).astype(np.float32)
    r_np = rng.standard_normal(shape).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(shape[1],)).astype(np.float32)
    b_np = rng.standard_normal(shape[1]).astype(np.float32)
    dy_np = rng.standard_normal(shape).astype(np.float32)

    def run(use_fast):
        x = jt.array(x_np)
        r = jt.array(r_np)
        w = jt.array(w_np)
        b = jt.array(b_np)
        dy = jt.array(dy_np)
        if use_fast:
            y, mean, var = bn._batch_norm_cuda_statistics(x, w, b, 1e-5)
        else:
            dims = (0,) + tuple(range(2, len(shape)))
            mean = x.mean(dims, keepdims=True)
            var = ((x - mean) * (x - mean)).mean(dims, keepdims=True)
            view_shape = (1, shape[1]) + (1,) * (len(shape) - 2)
            y = (x - mean) * jt.rsqrt(var + 1e-5) * w.reshape(view_shape) + b.reshape(view_shape)
            mean, var = mean.reshape((-1,)), var.reshape((-1,))
        if mode == "relu":
            out = jt.nn.relu(y)
        elif mode == "residual":
            out = jt.nn.relu(y + r)
        else:
            out = y
        inputs = [x, w, b] + ([r] if mode == "residual" else [])
        grads = jt.grad((out * dy).sum(), inputs)
        return [t.numpy() for t in (out, mean, var, *grads)]

    with jt.flag_scope(backend_fallback="error"):
        fast_out = run(True)
        ref_out = run(False)
    for got, exp in zip(fast_out, ref_out):
        np.testing.assert_allclose(got, exp, atol=2e-5, rtol=2e-5)

    # Eval mode with gradient enabled
    rm_np = rng.standard_normal(shape[1]).astype(np.float32)
    rv_np = rng.uniform(0.5, 2.0, size=(shape[1],)).astype(np.float32)
    with jt.flag_scope(backend_fallback="error"):
        xe, we, be = jt.array(x_np), jt.array(w_np), jt.array(b_np)
        rme, rve = jt.array(rm_np), jt.array(rv_np)
        ye = bn._batch_norm_eval_cuda(xe, we, be, rme, rve, 1e-5)
        gxe, gwe, gbe = jt.grad((ye * jt.array(dy_np)).sum(), [xe, we, be])
        view_shape = (1, shape[1]) + (1,) * (len(shape) - 2)
        xr, wr, br = jt.array(x_np), jt.array(w_np), jt.array(b_np)
        yr = (xr - jt.array(rm_np).reshape(view_shape)) * jt.rsqrt(
            jt.array(rv_np).reshape(view_shape) + 1e-5
        ) * wr.reshape(view_shape) + br.reshape(view_shape)
        gxr, gwr, gbr = jt.grad((yr * jt.array(dy_np)).sum(), [xr, wr, br])
        for got, exp in zip((ye, gxe, gwe, gbe), (yr, gxr, gwr, gbr)):
            np.testing.assert_allclose(got.numpy(), exp.numpy(), atol=2e-5, rtol=2e-5)


def test_training_fastpath_honors_kernel_overrides_and_selectors(monkeypatch):
    from types import SimpleNamespace
    from jittor._runtime.dispatch import override_kernel, register_kernel, unregister_kernel
    from jittor.nn.functional import normalization as norm

    x = jt.randn((2, 8, 4, 4)).contiguous().sync()
    w = jt.ones(8).start_grad()
    b = jt.zeros(8).start_grad()
    rm = jt.zeros(8).stop_grad()
    rv = jt.ones(8).stop_grad()
    sentinel = x + 7.0

    # 1. Registry overrides on training, training_statistics, and training.statistics
    for backend in ("cuda", "*"):
        seen = []

        def custom_stats(inp, weight, bias, eps, **_kw):
            seen.append(("stats", backend))
            return sentinel, jt.zeros(8).stop_grad(), jt.ones(8).stop_grad()

        register_kernel("nn.batch_norm.training.statistics", backend, custom_stats, priority=100)
        try:
            out = norm.batch_norm(x, rm, rv, w, b, training=True, eps=1e-5)
            assert out is sentinel and seen == [("stats", backend)]
        finally:
            unregister_kernel("nn.batch_norm.training.statistics", backend, custom_stats)

        seen.clear()
        with override_kernel("nn.batch_norm.training", backend, lambda *a: (seen.append(("train", backend)) or sentinel), priority=100):
            out = norm.batch_norm(x, rm, rv, w, b, training=True, eps=1e-5)
            assert out is sentinel and seen == [("train", backend)]

        seen.clear()
        with override_kernel("nn.batch_norm.training_statistics", backend, lambda *a, **kw: (seen.append(("tstats", backend)) or (sentinel, jt.zeros(8).stop_grad(), jt.ones(8).stop_grad())), priority=100):
            out = norm.batch_norm(x, rm, rv, w, b, training=True, eps=1e-5)
            assert out is sentinel and seen == [("tstats", backend)]

    # 2. Disabling batch_norm_cuda via _backend_hooks replacement falls back cleanly
    seen = []
    monkeypatch.setattr(norm, "_backend_hooks", SimpleNamespace(batch_norm_cuda=None))
    orig_bn_stats = norm._batch_statistics

    def spy_stats(*args, **kwargs):
        seen.append("generic")
        return orig_bn_stats(*args, **kwargs)

    monkeypatch.setattr(norm, "_batch_statistics", spy_stats)
    out = norm.batch_norm(x, rm, rv, w, b, training=True, eps=1e-5)
    out.sync()
    assert seen == ["generic"]
    monkeypatch.undo()

    # 3. Patched _dispatch.select_kernel & _dispatch.dispatch_context are respected
    seen.clear()
    orig_select = norm._dispatch.select_kernel

    def spy_select(op, *args, **kwargs):
        seen.append(op)
        return orig_select(op, *args, **kwargs)

    monkeypatch.setattr(norm._dispatch, "select_kernel", spy_select)
    monkeypatch.setattr(norm, "_select_kernel", spy_select)
    norm.batch_norm(x, rm, rv, w, b, training=True, eps=1e-5).sync()
    assert "nn.batch_norm.training" in seen
    monkeypatch.undo()

    # 4. Explicit CPU tensors under use_cuda=1 stay on CPU and never hit CUDA BN
    with jt.flag_scope(use_cuda=0):
        x_cpu = jt.randn((2, 8, 4, 4)).cpu().sync()
        w_cpu = jt.ones(8).cpu().start_grad()
        b_cpu = jt.zeros(8).cpu().start_grad()
        rm_cpu = jt.zeros(8).cpu().stop_grad()
        rv_cpu = jt.ones(8).cpu().stop_grad()
    out_cpu = norm.batch_norm(x_cpu, rm_cpu, rv_cpu, w_cpu, b_cpu, training=True, eps=1e-5)
    out_cpu.sync()
    assert out_cpu.location() == "cpu"
