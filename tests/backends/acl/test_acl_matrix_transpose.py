"""Logical transpose operands stay differentiable through a native Ascend GEMM."""

import numpy as np
import pytest
import jittor as jt

from _helpers import capability


@pytest.fixture(params=[False, True], ids=["fp32", "hf32"])
def cube(request):
    capability.require_accelerator("acl")
    from jittor.backends.acl.kernels._soc import supports_fp32_cube
    from jittor._runtime.fallback import forbid_backend_fallbacks

    if not request.param and not supports_fp32_cube():
        pytest.skip("requires full FP32 cube math")
    with jt.flag_scope(use_cuda=1, acl_allow_hf32=int(request.param),
                       missing_grad_error=1), forbid_backend_fallbacks():
        yield 1e-2 if request.param else 2e-5


def check(values, expected, tolerance):
    jt.sync(values)
    for actual, reference in zip(values, expected):
        assert actual.location() == "device"
        assert tuple(actual.shape) == reference.shape
        np.testing.assert_allclose(actual.numpy(), reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
@pytest.mark.parametrize("ta,tb", [(True, False), (False, True), (True, True)])
def test_matrix_flags_and_native_adjoints(cube, batch, ta, tb):
    from jittor.backends.acl.kernels.neural import matmul_acl, bmm_acl

    rng = np.random.RandomState(417)
    a = rng.randn(*(batch + (5, 7))).astype("float32")
    b = rng.randn(*(batch + (7, 4))).astype("float32")
    seed = rng.randn(*(batch + (5, 4))).astype("float32")
    left = jt.array(a.swapaxes(-1, -2).copy() if ta else a)
    right = jt.array(b.swapaxes(-1, -2).copy() if tb else b)
    out = (bmm_acl if batch else matmul_acl)(left, right, ta, tb)
    ga, gb = jt.grad((out * jt.array(seed)).sum(), [left, right])
    da, db = seed @ b.swapaxes(-1, -2), a.swapaxes(-1, -2) @ seed
    check([out, ga, gb], [a @ b, da.swapaxes(-1, -2) if ta else da,
                           db.swapaxes(-1, -2) if tb else db], cube)


def test_broadcast_views_and_mixed_derivative(cube):
    rng = np.random.RandomState(349)
    a = rng.uniform(-1, 1, (1, 3, 7, 5)).astype("float32")
    b = rng.uniform(-1, 1, (2, 1, 4, 7)).astype("float32")
    seed = rng.uniform(-1, 1, (2, 3, 5, 4)).astype("float32")
    left, right = jt.array(a), jt.array(b)
    x, y = left.transpose(-1, -2), right.transpose(-1, -2)
    z = jt.matmul(x, y)
    gx, gy, gl, gr = jt.grad((z * jt.array(seed)).sum(), [x, y, left, right])
    hx, hr = jt.grad(gx.sum(), [y, right])
    dx = (seed @ b).sum(0, keepdims=True)
    dy = (a @ seed).sum(1, keepdims=True)
    h = (np.ones_like(a) @ seed).sum(1, keepdims=True)
    check([z, gx, gy, gl, gr, hx, hr],
          [a.swapaxes(-1, -2) @ b.swapaxes(-1, -2), dx, dy,
           dx.swapaxes(-1, -2), dy.swapaxes(-1, -2), h, h.swapaxes(-1, -2)], cube)


def test_graph_reuses_transposed_inputs(cube):
    class Product(jt.nn.Module):
        def execute(self, x, y):
            return jt.matmul(x.transpose(-1, -2), y.transpose(-1, -2))

    rng = np.random.RandomState(811)
    with jt.no_grad():
        graph = jt.graph_replay(Product())
        for _ in range(8):
            a = rng.randn(2, 3, 7, 5).astype("float32")
            b = rng.randn(2, 3, 4, 7).astype("float32")
            result = graph(jt.array(a), jt.array(b))
            check([result], [a.swapaxes(-1, -2) @ b.swapaxes(-1, -2)], cube)
        assert graph.stats["graph"] > 0
        graph.invalidate()


@pytest.mark.parametrize("batch", [(), (3,)], ids=["matrix", "shared-weight"])
def test_materialized_weight_view_preserves_gradients_without_tape(cube, batch, monkeypatch):
    from jittor.nn.functional import matrix

    def unexpected_tape(*args):
        pytest.fail("A GEMM of a physical transpose view needed a Python gradient tape")

    monkeypatch.setattr(matrix._ProductOfOperands, "execute", unexpected_tape)
    rng = np.random.RandomState(51)
    a = rng.uniform(-1, 1, batch + (5, 7)).astype("float32")
    b = rng.uniform(-1, 1, (4, 7)).astype("float32")
    seed = rng.uniform(-1, 1, batch + (5, 4)).astype("float32")
    left, weight = jt.array(a), jt.array(b)
    view = weight.transpose(1, 0)
    view.sync()
    result = jt.matmul(left, view)
    grads = jt.grad((result * jt.array(seed)).sum(), [left, view, weight])
    db = a.reshape(-1, 7).T @ seed.reshape(-1, 4)
    check([result, *grads], [a @ b.T, seed @ b, db, db.T], cube)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_transpose_views(dtype):
    capability.require_accelerator("acl")
    from jittor.backends.acl.kernels._soc import supports_bfloat16
    from jittor._runtime.fallback import forbid_backend_fallbacks

    if dtype == "bfloat16" and not supports_bfloat16():
        pytest.skip("requires a BF16 cube kernel")
    rng = np.random.RandomState(861)
    # Integer multiples of 1/4 keep the fixture and its short dot products
    # exactly representable in both input dtypes.
    a = rng.randint(-2, 3, (2, 5, 3)).astype("float32") / 4
    b = rng.randint(-2, 3, (2, 4, 5)).astype("float32") / 4
    seed = rng.randint(-2, 3, (2, 3, 4)).astype("float32") / 4
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        left = jt.array(a).cast(dtype)
        right = jt.array(b).cast(dtype)
        x, y = left.transpose(-1, -2), right.transpose(-1, -2)
        z = jt.matmul(x, y)
        gx, gr = jt.grad((z * jt.array(seed).cast(dtype)).sum(), [x, right])
        assert str(z.dtype) == str(gx.dtype) == str(gr.dtype) == dtype
        check([z.float(), gx.float(), gr.float()],
              [a.swapaxes(-1, -2) @ b.swapaxes(-1, -2), seed @ b,
               (a @ seed).swapaxes(-1, -2)], 0)


def test_pending_transpose_can_feed_gemm_and_a_dense_reader(cube, monkeypatch):
    from jittor.nn.functional import matrix

    def unexpected_tape(*args):
        pytest.fail("A pending ACL transpose needed a Python gradient tape")

    monkeypatch.setattr(matrix._ProductOfOperands, "execute", unexpected_tape)
    rng = np.random.RandomState(93)
    a = rng.uniform(-1, 1, (2, 3, 4, 7)).astype("float32")
    b = rng.uniform(-1, 1, (2, 3, 4, 5)).astype("float32")
    seed = rng.uniform(-1, 1, (2, 3, 7, 5)).astype("float32")
    left, right = jt.array(a), jt.array(b)
    with jt.flag_scope(transpose_storage_view=0):
        view = left.transpose(-1, -2)
        product = jt.matmul(view, right)
        product.sync(weak_sync=True)
        assert not view.is_finished
        assert view._storage_is_contiguous()
        loss = (product * jt.array(seed)).sum() + view.sum()
        gv, gl = jt.grad(loss, [view, left])
    dv = seed @ b.swapaxes(-1, -2) + 1
    check([view, product, gv, gl],
          [a.swapaxes(-1, -2), a.swapaxes(-1, -2) @ b, dv, dv.swapaxes(-1, -2)], cube)
