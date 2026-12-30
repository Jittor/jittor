"""Physical CPU rows must retain storage and the training gradient path."""
import numpy as np

import jittor as jt
from jittor.nn.functional._layout import physical_row_order


def test_rms_norm_reuses_storage_for_a_dense_permutation():
    rng = np.random.default_rng(31)
    with jt.flag_scope(use_cuda=0), jt.no_grad():
        source = jt.array(rng.normal(size=(2, 7, 3, 64)).astype(np.float32))
        weight = jt.array(rng.uniform(0.5, 1.5, size=64).astype(np.float32))
        view = source._storage_permute((0, 2, 1, 3))
        rows, _ = physical_row_order(view)
        view.sync()
        rows.sync()
        assert rows._mem_ptr_now and rows._mem_ptr_now == view._mem_ptr_now
        result = jt.nn.rms_norm(view, weight)
        reference = jt.nn.rms_norm(source, weight)
        np.testing.assert_array_equal(result.numpy(), reference.numpy().transpose(0, 2, 1, 3))


def test_dense_rms_norm_gradients_follow_the_logical_rows():
    rng = np.random.default_rng(31)
    raw = rng.normal(size=(2, 7, 3, 64)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, size=64).astype(np.float32)
    seed = rng.normal(size=(2, 3, 7, 64)).astype(np.float32)
    eps = 1e-6
    x = raw.astype(np.float64).transpose(0, 2, 1, 3)
    inv = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    upstream = seed.astype(np.float64) * gamma
    dx = upstream * inv - x * (upstream * x).mean(-1, keepdims=True) * inv ** 3
    dw = (seed * x * inv).sum((0, 1, 2))

    with jt.flag_scope(use_cuda=0), jt.enable_grad():
        source = jt.array(raw).start_grad()
        weight = jt.array(gamma).start_grad()
        view = source._storage_permute((0, 2, 1, 3))
        result = jt.nn.rms_norm(view, weight, eps)
        ds, dg = jt.grad((result * jt.array(seed)).sum(), [source, weight])
        for actual, expected in ((result, x * inv * gamma), (ds, dx.transpose(0, 2, 1, 3)), (dg, dw)):
            np.testing.assert_allclose(actual.numpy(), expected, rtol=5e-5, atol=5e-6)
