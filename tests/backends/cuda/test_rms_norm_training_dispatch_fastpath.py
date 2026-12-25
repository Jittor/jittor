"""Exercise the CUDA training dispatch and the Python source-identity cache."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor.backends.cuda.kernels.nn import rms_norm_training_cuda as rms


@pytest.fixture(autouse=True)
def cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA is required")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_graph_replay=0):
        yield


def _check_warm_calls(step, expected):
    # Warm the exact launch geometry first. Also require hits so bypassing
    # the source cache altogether cannot satisfy the zero-miss check.
    jt.sync(step())
    hits, misses = jt.core._code_source_cache_stats()
    outputs = step()
    warm_hits, warm_misses = jt.core._code_source_cache_stats()
    # The FP32 loss reduction may itself use a cached jt.code kernel.
    assert warm_hits >= hits + 2
    assert warm_misses == misses
    jt.sync(outputs)
    assert len(outputs) == len(expected)
    for tensor, value in zip(outputs, expected):
        assert tensor.device_id >= 0
        got = tensor.float32().numpy()
        np.testing.assert_array_equal(got.view(np.uint32), np.full_like(got, value).view(np.uint32))


# 8192 still fits 16 elements per thread. Exercise the segmented fallback too.
@pytest.mark.parametrize("hidden,dtype", [
    (256, "float16"), (512, "bfloat16"), (2048, "float32"),
    (6144, "float16"), (8192, "bfloat16"), (12288, "float32"),
])
@pytest.mark.parametrize("single_round", [False, True])
@pytest.mark.parametrize("weight_grad", [False, True])
def test_rms_training(hidden, dtype, single_round, weight_grad):
    rows = 128
    # x = 1, gamma = 2, eps = 3 and dy = 1 give exactly representable
    # rstd = 1/2, y = 1, dx = 3/4 and dgamma = rows/2 in all three dtypes.
    x = jt.ones((rows, hidden), dtype=dtype).start_grad()
    gamma = jt.full((hidden,), 2, dtype=dtype)
    gamma = gamma.start_grad() if weight_grad else gamma.stop_grad()
    kernel = rms._rms_norm_single_round_training_cuda if single_round else rms._rms_norm_training_cuda

    def step():
        y = kernel(x, gamma, 3.0)
        grads = jt.grad(y.sum(), [x, gamma] if weight_grad else [x])
        return [y, *grads]

    _check_warm_calls(step, [1, 0.75] + ([rows / 2] if weight_grad else []))


@pytest.mark.parametrize("hidden,dtype", [(512, "bfloat16"), (2048, "float16"), (12288, "float32")])
@pytest.mark.parametrize("mode", ["none", "pending", "concrete"])
def test_add_training(hidden, dtype, mode):
    rows = 128
    x = jt.full((rows, hidden), 0.25, dtype=dtype).sync()
    gamma = jt.full((hidden,), 2, dtype=dtype).sync()
    dy = jt.ones_like(x).sync()
    cls = rms._add_rms_norm_training_cuda_cls(hidden, 0.75, dtype)

    def step():
        ctx = cls()
        y, total = ctx.execute(x, x, gamma)
        gt = None if mode == "none" else (x + x if mode == "pending" else dy)
        if gt is not None:
            assert rms._can_fuse_residual_grad_externally(gt) == (mode == "pending")
        return [y, total, *ctx.grad(dy, gt)]

    dx = {"none": 1.5, "pending": 2.0, "concrete": 2.5}[mode]
    _check_warm_calls(step, [1, 0.5, dx, dx, rows / 2])


@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("dy_dtype", ["float16", "float32"])
def test_strided_inputs_and_grad_cast(add, dy_dtype):
    hidden = 512
    rng = np.random.default_rng(123)

    def pair(shape, dtype):
        data = rng.standard_normal(shape).astype(np.float32)
        padded = np.stack([data, np.full_like(data, np.nan)], axis=-1)
        base = jt.array(padded).cast(dtype).sync()
        strides = (hidden * 2, 2) if len(shape) == 2 else (2,)
        view = base._strided_view(shape, strides, 0).sync()
        assert not view._storage_is_contiguous()
        return view, jt.array(data).cast(dtype).sync()

    def run(x, gamma, dy):
        if add:
            ctx = rms._add_rms_norm_training_cuda_cls(hidden, 1e-6, "float16")()
            y, total = ctx.execute(x, x, gamma)
            return [y, total, *ctx.grad(dy, dy)]
        ctx = rms._rms_norm_training_cuda_cls(hidden)()
        y = ctx.execute(x, gamma, 1e-6)
        dx, dg, _ = ctx.grad(dy)
        return [y, dx, dg]

    x, dense_x = pair((128, hidden), "float16")
    gamma, dense_gamma = pair((hidden,), "float16")
    dy, dense_dy = pair((128, hidden), dy_dtype)
    # Materialize the cast so both residual gradients use the concrete-input
    # kernel. A pending cast may instead fuse with an external addition.
    reference = run(dense_x, dense_gamma, dense_dy.float16().sync())
    actual = run(x, gamma, dy)
    for got, ref in zip(actual, reference):
        assert got.float32().numpy().tobytes() == ref.float32().numpy().tobytes()


def test_epsilon_is_runtime_data():
    x = jt.ones((128, 512)).start_grad()
    gamma = jt.ones((512,)).start_grad()
    kernel = rms._rms_norm_training_cuda
    first = kernel(x, gamma, 3.0).sync()
    hits, misses = jt.core._code_source_cache_stats()
    second = kernel(x, gamma, 15.0).sync()
    assert tuple(jt.core._code_source_cache_stats()) == (hits + 1, misses)
    np.testing.assert_array_equal(first.numpy(), 0.5)
    np.testing.assert_array_equal(second.numpy(), 0.25)


def test_support_guards(monkeypatch):
    x = jt.ones((4, 512)).start_grad()
    gamma = jt.ones((512,)).start_grad()

    def check(expected, value=x, weight=gamma, eps=1e-6):
        assert rms._supports_rms_norm_training(value, weight, eps) == expected
        assert rms._supports_add_rms_norm_training(value, value, weight, eps) == expected

    check(True)
    check(True, eps="0.25")
    for eps in (0, -1, np.nan, np.inf, -np.inf, None, "invalid", 10**400):
        check(False, eps=eps)
    for shape in ((), (0, 512), (-1, 512), (4, 16385)):
        assert not rms._valid_rms_norm_args(shape, gamma, 1e-6)
    check(False, weight=jt.ones((1, 512)))
    check(False, weight=jt.ones((256,)))
    check(False, weight=gamma.float16())
    check(False, value=None)
    assert not rms._supports_add_rms_norm_training(x, x.float16(), gamma)
    assert not rms._supports_add_rms_norm_training(x, jt.ones((2, 512)), gamma)
    with jt.no_grad():
        check(False)
    monkeypatch.setattr(rms, "_autocast_enabled", lambda: True)
    check(False)
