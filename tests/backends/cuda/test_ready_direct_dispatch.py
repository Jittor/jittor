"""Regression tests for Phase 4 Ready-Input Direct Dispatch & Lightweight Op."""

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import backend_op


pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")


def _with_eager_flag(val):
    return jt.flag_scope(use_cuda=1, eager_other_op_dispatch=val)


def _cuda_var(np_arr, grad=True):
    # Ensure storage is materialized on CUDA (plain jt.array stays on CPU until first GPU op,
    # and start_grad() wraps a fresh DetachOp so it must precede sync()).
    v = jt.array(np_arr)
    if np_arr.dtype.kind == "f":
        v = v + 0.0
    else:
        v = v + 0
    v = v.start_grad() if grad else v.stop_grad()
    v.sync(device_sync=True)
    return v


def test_eager_other_dispatch_fires_and_preserves_producer_and_grad():
    np.random.seed(42)
    x_np = np.random.randn(8, 64).astype(np.float32)
    y_np = np.random.randn(8, 64).astype(np.float32)
    g_np = np.random.randn(8, 64).astype(np.float32)
    idx_np = np.random.randint(0, 64, size=(8, 16), dtype=np.int64)

    fast_silu = backend_op("silu")
    fast_softmax = backend_op("softmax")
    fast_gather = backend_op("gather")
    fast_uext = backend_op("unary_ext")
    fast_bext = backend_op("binary_ext")

    def run_all(eager_mode):
        with _with_eager_flag(eager_mode):
            x = _cuda_var(x_np, grad=True)
            y = _cuda_var(y_np, grad=True)
            g = _cuda_var(g_np, grad=False)
            idx = _cuda_var(idx_np, grad=False)

            before = jt.core._eager_other_dispatch_count()

            s = fast_silu(x)
            if eager_mode == 1:
                assert s.is_finished and not s.is_backward_leaf
            else:
                assert s._producer_name() == "fast_silu" and not s.is_finished

            sm = fast_softmax(s, -1, False)
            if eager_mode == 1:
                assert sm.is_finished and not sm.is_backward_leaf
            else:
                assert sm._producer_name() == "fast_softmax"

            ga = fast_gather(sm, idx, 1, 0)
            if eager_mode == 1:
                assert ga.is_finished and not ga.is_backward_leaf
            else:
                assert ga._producer_name() == "fast_gather"

            ue = fast_uext(x, 35, 0.0, 0.0)  # Mish
            if eager_mode == 1:
                assert ue.is_finished and not ue.is_backward_leaf
            else:
                assert ue._producer_name() == "fast_unary_ext"

            be = fast_bext(ue, y, 1)  # Atan2
            if eager_mode == 1:
                assert be.is_finished and not be.is_backward_leaf
            else:
                assert be._producer_name() == "fast_binary_ext"

            after = jt.core._eager_other_dispatch_count()
            if eager_mode == 1:
                assert after - before >= 5, f"expected >=5 eager dispatches, got {after - before}"
            else:
                assert after == before

            loss = (be * g).sum() + ga.sum()
            dx, dy = jt.grad(loss, [x, y])
            return (
                be.numpy().copy(),
                ga.numpy().copy(),
                dx.numpy().copy(),
                dy.numpy().copy(),
            )

    ref = run_all(0)
    got = run_all(1)
    for r, g_arr in zip(ref, got):
        np.testing.assert_allclose(g_arr, r, rtol=1e-5, atol=1e-5)


def test_first_and_second_order_autograd_and_retain_graph():
    np.random.seed(7)
    x_np = np.random.randn(4, 32).astype(np.float32)
    fast_silu = backend_op("silu")
    fast_softmax = backend_op("softmax")

    def run_autograd(eager_mode):
        with _with_eager_flag(eager_mode):
            x = _cuda_var(x_np, grad=True)

            y = fast_silu(x)
            z = fast_softmax(y, -1, False)
            if eager_mode == 1:
                assert y.is_finished and z.is_finished
            loss1 = (z * z).sum()
            loss2 = (y * 0.5).sum()

            # retain_graph=True multi-backward
            g1 = jt.grad(loss1, x, retain_graph=True)
            g2 = jt.grad(loss2, x, retain_graph=False)

            # Second-order derivative (d/dx of sum(grad(sum(y^2), x)))
            x2 = _cuda_var(x_np, grad=True)
            y2 = fast_silu(x2)
            dx2 = jt.grad((y2 * y2).sum(), x2, retain_graph=True)
            d2x2 = jt.grad(dx2.sum(), x2)
            return g1.numpy().copy(), g2.numpy().copy(), dx2.numpy().copy(), d2x2.numpy().copy()

    ref = run_autograd(0)
    got = run_autograd(1)
    for r, g_arr in zip(ref, got):
        np.testing.assert_allclose(g_arr, r, rtol=1e-4, atol=1e-4)


def test_saved_storage_version_and_exact_grad_after_eager_dispatch():
    np.random.seed(11)
    x_np = np.random.randn(4, 16).astype(np.float32)
    fast_silu = backend_op("silu")

    with _with_eager_flag(1):
        x = _cuda_var(x_np, grad=True)
        before = jt.core._eager_other_dispatch_count()
        y = fast_silu(x)
        after = jt.core._eager_other_dispatch_count()
        assert after == before + 1
        assert y.is_finished
        assert not y.is_backward_leaf
        loss = y.sum()
        g = jt.grad(loss, x)
        sig = 1.0 / (1.0 + np.exp(-x_np))
        expected = sig * (1.0 + x_np * (1.0 - sig))
        np.testing.assert_allclose(g.numpy(), expected, rtol=1e-5, atol=1e-5)


def test_multi_output_dropped_sibling_and_keep_graph_fallback():
    np.random.seed(19)
    x_np = np.random.randn(2, 4, 8, 8).astype(np.float32)
    fast_max_pool = backend_op("max_pool")
    fast_silu = backend_op("silu")

    def run_pool(eager_mode):
        with _with_eager_flag(eager_mode):
            x = _cuda_var(x_np, grad=True)
            # Multi-output op: drop indices sibling immediately
            out, _indices = fast_max_pool(x, (2, 2), (2, 2), (0, 0), (4, 4), False, False)
            if eager_mode == 1:
                assert out.is_finished
            del _indices
            loss = out.sum()
            dx = jt.grad(loss, x)
            return out.numpy().copy(), dx.numpy().copy()

    r_out, r_dx = run_pool(0)
    g_out, g_dx = run_pool(1)
    np.testing.assert_allclose(g_out, r_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_dx, r_dx, rtol=1e-5, atol=1e-5)

    # Under keep_graph=1, eager_other_op_dispatch must safely defer to graph
    with jt.flag_scope(use_cuda=1, eager_other_op_dispatch=1, keep_graph=1):
        x = _cuda_var(x_np, grad=True)
        before = jt.core._eager_other_dispatch_count()
        y = fast_silu(x)
        after = jt.core._eager_other_dispatch_count()
        assert after == before
        assert not y.is_finished
        y.sync(device_sync=True)


def test_training_pipeline_end_to_end_parity():
    np.random.seed(23)
    x_np = np.random.randn(4, 16, 8, 8).astype(np.float32)
    w_np = np.random.randn(16, 16, 3, 3).astype(np.float32) * 0.1
    ln_w_np = np.ones((16,), dtype=np.float32)
    ln_b_np = np.zeros((16,), dtype=np.float32)
    grid_np = np.random.uniform(-0.8, 0.8, size=(4, 4, 4, 2)).astype(np.float32)
    tgt_np = np.random.randint(0, 16, size=(4,), dtype=np.int64)

    fast_silu = backend_op("silu")
    fast_avg_pool = backend_op("avg_pool")
    fast_grid_sample = backend_op("grid_sample")
    fast_softmax = backend_op("softmax")
    fast_nll = backend_op("nll_loss")

    def run_step(eager_mode):
        with _with_eager_flag(eager_mode):
            x = _cuda_var(x_np, grad=True)
            w = _cuda_var(w_np, grad=True)
            ln_w = _cuda_var(ln_w_np, grad=True)
            ln_b = _cuda_var(ln_b_np, grad=True)
            grid = _cuda_var(grid_np, grad=True)
            tgt = _cuda_var(tgt_np, grad=False)

            h = jt.nn.conv2d(x, w, padding=1)
            h = fast_silu(h)
            h = fast_avg_pool(h, (2, 2), (2, 2), (0, 0), (4, 4), True, 0)
            h = fast_grid_sample(h, grid, 0, 0, False)
            pooled = h.mean(dims=[2, 3])
            normed = jt.nn.layer_norm(pooled, [16], ln_w, ln_b, 1e-5)
            logp = fast_softmax(normed, -1, True)
            loss = fast_nll(logp, tgt, -100, 2)

            grads = jt.grad(loss, [x, w, ln_w, ln_b, grid])
            return [loss.numpy().copy()] + [g.numpy().copy() for g in grads]

    ref = run_step(0)
    got = run_step(1)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)
