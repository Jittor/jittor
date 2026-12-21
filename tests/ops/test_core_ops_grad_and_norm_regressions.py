"""Regression tests for native core op gradients, split/GLU, norms, and std (#18520, #18521)."""

from contextlib import nullcontext
import math
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


def _devices():
    return ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


def _guard(device):
    return forbid_backend_fallbacks() if device == "cuda" else nullcontext()


def _to_device(var, device):
    return var.cuda() if device == "cuda" else var


def _assert_resident(device, tensor):
    tensor.sync()
    assert tensor.location() == ("device" if device == "cuda" else "cpu")


@pytest.mark.parametrize("device", _devices())
def test_log_sigmoid_stable_forward_and_grad(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([-120.0, -100.0, -2.0, 0.0, 100.0], dtype="float32"), device).start_grad()
        y = jt.nn.log_sigmoid(x)
        g = jt.grad(y.sum(), x)
        gg = jt.grad(g.sum(), x)
        _assert_resident(device, gg)
        _assert_resident(device, y)
        _assert_resident(device, g)

        expected_y = np.array(
            [-120.0, -100.0, -math.log1p(math.exp(2.0)), -math.log(2.0), 0.0],
            dtype=np.float32,
        )
        expected_g = np.array(
            [1.0, 1.0, 1.0 / (1.0 + math.exp(-2.0)), 0.5, 0.0],
            dtype=np.float32,
        )
        np.testing.assert_allclose(y.numpy(), expected_y, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g.numpy(), expected_g, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gg.numpy(), -expected_g * (1 - expected_g), atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_prelu_zero_point_grad_no_double_count(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        for w_val in (1.0, 0.25):
            x = _to_device(jt.array([0.0, 1.0, -1.0], dtype="float32"), device).start_grad()
            w = _to_device(jt.array([w_val], dtype="float32"), device).start_grad()
            y = jt.nn.prelu(x, w)
            gx, gw = jt.grad(y.sum(), [x, w])
            _assert_resident(device, gx)
            _assert_resident(device, gw)
            np.testing.assert_allclose(gx.numpy(), [w_val, 1.0, w_val], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gw.numpy(), [-1.0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_prelu_channel_slopes_at_zero(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([[[0., -2.], [0., 3.]]]), device).start_grad()
        w = _to_device(jt.array([0.25, 0.5]), device).start_grad()
        gx, gw = jt.grad(jt.nn.prelu(x, w).sum(), [x, w])
        _assert_resident(device, gx)
        _assert_resident(device, gw)
        np.testing.assert_array_equal(gx.numpy(), [[[0.25, 0.25], [0.5, 1.]]])
        np.testing.assert_array_equal(gw.numpy(), [-2., 0.])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("values", [[[2., 4.], [1., 0.]], [[1., -3.], [2., 1.]]])
def test_glu_dim_zero_gradients(device, values):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array(values, dtype="float32"), device).start_grad()
        y = jt.nn.glu(x, dim=0)
        g = jt.grad(y.sum(), x)
        _assert_resident(device, y)
        _assert_resident(device, g)
        a, b = np.asarray(values)
        gate = 1 / (1 + np.exp(-b))
        np.testing.assert_allclose(y.numpy(), [a * gate], rtol=1e-5)
        np.testing.assert_allclose(g.numpy(), [gate, a * gate * (1 - gate)], rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_split_unused_chunks_have_zero_gradient(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        # Split where only the trailing chunk contributes to loss must zero-fill earlier chunks.
        xs = _to_device(jt.array([[2.0, 4.0], [1.0, 0.0], [3.0, 5.0]], dtype="float32"), device).start_grad()
        _, _, last = jt.split(xs, [1, 1, 1], dim=0)
        gs = jt.grad(last.sum(), xs)
        _assert_resident(device, gs)
        np.testing.assert_allclose(gs.numpy(), [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_hypot_equal_magnitude_tie_grad(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([1.0, 2.0, -3.0, 0.0], dtype="float32"), device).start_grad()
        y = _to_device(jt.array([1.0, 1.0, 3.0, 0.0], dtype="float32"), device).start_grad()
        out = jt.hypot(x, y)
        gx, gy = jt.grad(out.sum(), [x, y])
        _assert_resident(device, out)
        _assert_resident(device, gx)
        _assert_resident(device, gy)

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt5 = 1.0 / math.sqrt(5.0)
        np.testing.assert_allclose(
            gx.numpy(), [inv_sqrt2, 2.0 * inv_sqrt5, -inv_sqrt2, 0.0], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            gy.numpy(), [inv_sqrt2, inv_sqrt5, inv_sqrt2, 0.0], rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("device", _devices())
def test_hypot_broadcast_ties_accumulate_signed_gradients(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([[3.], [-3.]]), device).start_grad()
        y = _to_device(jt.array([3., -3.]), device).start_grad()
        gx, gy = jt.grad(jt.hypot(x, y).sum(), [x, y])
        _assert_resident(device, gx)
        _assert_resident(device, gy)
        expected = np.array([math.sqrt(2.), -math.sqrt(2.)])
        np.testing.assert_allclose(gx.numpy(), expected[:, None], rtol=1e-6)
        np.testing.assert_allclose(gy.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("reduction", ["prod", "reindex_reduce"])
def test_product_second_derivative_zero_counts(device, reduction):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        v = _to_device(
            jt.array(
                [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
                dtype="float32",
            ),
            device,
        )
        x = _to_device(
            jt.array(
                [
                    [2.0, 3.0, 4.0],  # 0 zeros
                    [2.0, 0.0, 3.0],  # 1 zero
                    [4.0, 0.0, 5.0],  # 1 zero
                    [2.0, 0.0, 0.0],  # 2 zeros
                    [0.0, 0.0, 0.0],  # 3 zeros
                ],
                dtype="float32",
            ),
            device,
        ).start_grad()
        if reduction == "prod":
            product = x.prod(-1)
        else:
            product = x.reindex_reduce("multiply", [5], ["i0"])
        g = jt.grad(product.sum(), x)
        hv = jt.grad((g * v).sum(), x)
        _assert_resident(device, g)
        _assert_resident(device, hv)

        expected_g = np.array(
            [
                [12.0, 8.0, 6.0],
                [0.0, 6.0, 0.0],
                [0.0, 20.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        expected_hv = np.array(
            [
                [17.0, 10.0, 7.0],
                [6.0, 9.0, 4.0],
                [10.0, 17.0, 8.0],
                [0.0, 6.0, 4.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(g.numpy(), expected_g, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(hv.numpy(), expected_hv, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_reindexed_product_mixed_partials_exclude_masked_inputs(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([[0., 2.], [-4., 0.], [3., 0.], [0., 7.]]), device).start_grad()
        v = _to_device(jt.array([[1., 4.], [2., 5.], [3., 6.], [7., 8.]]), device)
        weights = _to_device(jt.array([2., -1.]), device)
        product = x.reindex_reduce("multiply", [2], ["i1"], ["i0 == 3"])
        g = jt.grad((product * weights).sum(), x)
        hv = jt.grad((g * v).sum(), x)
        _assert_resident(device, g)
        _assert_resident(device, hv)
        np.testing.assert_array_equal(g.numpy(), [[-24., 0.], [0., 0.], [0., 0.], [0., 0.]])
        np.testing.assert_array_equal(hv.numpy(), [[-12., 0.], [6., -12.], [-8., -10.], [0., 0.]])


@pytest.mark.parametrize("device", _devices())
def test_reindexed_product_zero_gradients_survive_nonzero_product_overflow(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        values = [[0., 0., 1e30, 1e30], [0., 1., 1e30, 1e30]]
        x = _to_device(jt.array(values, dtype="float32"), device).start_grad()
        product = x.reindex_reduce("multiply", [2], ["i0"])
        g = jt.grad(product.sum(), x)
        _assert_resident(device, g)
        np.testing.assert_array_equal(g.numpy(), [[0., 0., 0., 0.], [np.inf, 0., 0., 0.]])


@pytest.mark.parametrize("device", _devices())
def test_linalg_norm_keepdim_dim_none(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x1 = _to_device(jt.array([3.0, 4.0], dtype="float32"), device)
        x2 = _to_device(jt.array([[3.0, 0.0], [0.0, 4.0]], dtype="float32"), device)
        x3 = _to_device(jt.ones((2, 3, 4), dtype="float32"), device)

        n1 = jt.linalg.norm(x1, keepdim=True)
        n2 = jt.linalg.norm(x2, keepdim=True)
        n3 = jt.linalg.norm(x3, keepdim=True)
        n3_l1 = jt.linalg.norm(x3, ord=1, keepdim=True)
        for out in (n1, n2, n3, n3_l1):
            _assert_resident(device, out)

        assert tuple(n1.shape) == (1,)
        assert tuple(n2.shape) == (1, 1)
        assert tuple(n3.shape) == (1, 1, 1)
        assert tuple(n3_l1.shape) == (1, 1, 1)
        np.testing.assert_allclose(n3.numpy(), [[[math.sqrt(24.)]]], rtol=1e-5)
        np.testing.assert_allclose(n2.numpy(), [[5.0]], rtol=1e-5)
        np.testing.assert_allclose(n3_l1.numpy(), [[[24.0]]], rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_normalize_neg_inf_and_zero_norm(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x_pos = _to_device(jt.array([[2.0, 4.0]], dtype="float32"), device)
        x_neg = _to_device(jt.array([[-3.0, 6.0]], dtype="float32"), device)
        out_pos = jt.nn.normalize(x_pos, p=float("-inf"), dim=1)
        out_neg = jt.nn.normalize(x_neg, p=float("-inf"), dim=1)
        _assert_resident(device, out_pos)
        _assert_resident(device, out_neg)
        np.testing.assert_allclose(out_pos.numpy(), [[1.0, 2.0]], rtol=1e-5)
        np.testing.assert_allclose(out_neg.numpy(), [[-1.0, 2.0]], rtol=1e-5)

        x_z1 = _to_device(jt.array([[2.0, 0.0, 4.0]], dtype="float32"), device)
        x_z2 = _to_device(jt.array([[-3.0, 7.0, 8.0]], dtype="float32"), device)
        out_z1 = jt.nn.normalize(x_z1, p=0.0, dim=1)
        out_z2 = jt.nn.normalize(x_z2, p=0.0, dim=1)
        _assert_resident(device, out_z1)
        _assert_resident(device, out_z2)
        np.testing.assert_allclose(out_z1.numpy(), [[1.0, 0.0, 2.0]], rtol=1e-5)
        np.testing.assert_allclose(out_z2.numpy(), [[-1.0, 7.0 / 3.0, 8.0 / 3.0]], rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_pairwise_distance_zero_and_neg_inf(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        a0 = _to_device(jt.array([[1.0, 0.0, -3.0], [0.0, 5.0, 0.0]], dtype="float32"), device)
        b0 = jt.zeros_like(a0)
        d0 = jt.nn.pairwise_distance(a0, b0, p=0.0, eps=0.0)
        d0_k = jt.nn.pairwise_distance(a0, b0, p=0.0, eps=0.0, keepdim=True)
        _assert_resident(device, d0)
        np.testing.assert_allclose(d0.numpy(), [2.0, 1.0], rtol=1e-5)
        _assert_resident(device, d0_k)
        np.testing.assert_array_equal(d0_k.numpy(), [[2.0], [1.0]])

        ai = _to_device(jt.array([[2.0, 4.0], [-3.0, 7.0]], dtype="float32"), device)
        bi = jt.zeros_like(ai)
        di = jt.nn.pairwise_distance(ai, bi, p=float("-inf"), eps=0.0)
        _assert_resident(device, di)
        np.testing.assert_allclose(di.numpy(), [2.0, 3.0], rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_cosine_similarity_clamps_each_broadcast_norm(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([[2e-5, 0.]]), device)
        y = _to_device(jt.array([[-2e-5, 0.], [2e-5, 0.], [5e-9, 0.]]), device)
        for a, b in ((x, y), (y, x)):
            sim = jt.nn.cosine_similarity(a, b, dim=1)
            _assert_resident(device, sim)
            np.testing.assert_allclose(sim.numpy(), [-1., 1., 0.5], rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_cosine_similarity_small_norms_broadcast_strided_and_grad(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        # Broadcast path
        a = _to_device(jt.array([[1e-5, 0.0]], dtype="float32"), device).start_grad()
        b = _to_device(jt.array([[1e-5, 0.0], [1e-5, 0.0]], dtype="float32"), device).start_grad()
        sim = jt.nn.cosine_similarity(a, b, dim=1)
        _assert_resident(device, sim)
        np.testing.assert_allclose(sim.numpy(), [1.0, 1.0], rtol=1e-5, atol=1e-5)
        ga, gb = jt.grad(sim.sum(), [a, b])
        np.testing.assert_allclose(ga.numpy(), [[0.0, 0.0]], atol=1e-3)
        np.testing.assert_allclose(gb.numpy(), [[0.0, 0.0], [0.0, 0.0]], atol=1e-3)

        # Same-shape last-dim path (exercises CUDA fast_cosine_sim lastdim warp kernel)
        a_s = _to_device(jt.array([[1e-5, 0.0], [0.0, 1e-5]], dtype="float32"), device).start_grad()
        b_s = _to_device(jt.array([[1e-5, 0.0], [1e-5, 0.0]], dtype="float32"), device).start_grad()
        sim_s = jt.nn.cosine_similarity(a_s, b_s, dim=1)
        _assert_resident(device, sim_s)
        np.testing.assert_allclose(sim_s.numpy(), [1.0, 0.0], rtol=1e-5, atol=1e-5)
        ga_s, gb_s = jt.grad(sim_s.sum(), [a_s, b_s])
        np.testing.assert_allclose(ga_s.numpy(), [[0.0, 0.0], [1e5, 0.0]], rtol=1e-4, atol=1e-2)
        np.testing.assert_allclose(gb_s.numpy(), [[0.0, 0.0], [0.0, 1e5]], rtol=1e-4, atol=1e-2)

        # Same-shape non-last-dim path (exercises CUDA fast_cosine_sim strided kernel)
        a_t = _to_device(jt.array([[1e-5, 0.0], [0.0, 1e-5]], dtype="float32"), device)
        b_t = _to_device(jt.array([[1e-5, 1e-5], [0.0, 0.0]], dtype="float32"), device)
        sim_t = jt.nn.cosine_similarity(a_t, b_t, dim=0)
        _assert_resident(device, sim_t)
        np.testing.assert_allclose(sim_t.numpy(), [1.0, 0.0], rtol=1e-5, atol=1e-5)

        # Zero vector must yield finite gradients (no 0 * inf NaN)
        az = _to_device(jt.array([[0.0, 0.0]], dtype="float32"), device).start_grad()
        bz = _to_device(jt.array([[1e-5, 0.0]], dtype="float32"), device).start_grad()
        gaz, gbz = jt.grad(jt.nn.cosine_similarity(az, bz, dim=1).sum(), [az, bz])
        assert np.isfinite(gaz.numpy()).all()
        assert np.isfinite(gbz.numpy()).all()


@pytest.mark.parametrize("device", _devices())
def test_var_std_no_hardcoded_floor_and_zero_grad_safe(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        c = _to_device(jt.array([3.0, 3.0], dtype="float32"), device).start_grad()
        sc = c.std()
        gc = jt.grad(sc, c)
        _assert_resident(device, sc)
        _assert_resident(device, gc)
        np.testing.assert_allclose(sc.numpy(), 0.0, atol=1e-7)
        np.testing.assert_allclose(gc.numpy(), [0.0, 0.0], atol=1e-7)

        tiny = _to_device(jt.array([0.0, 0.0002], dtype="float32"), device)
        st = tiny.std()
        _assert_resident(device, st)
        np.testing.assert_allclose(st.numpy(), 0.0002 / math.sqrt(2.0), rtol=1e-5, atol=1e-7)

        mat = _to_device(jt.array([[3.0, 3.0], [0.0, 0.0002]], dtype="float32"), device)
        sm = mat.std(dim=1)
        _assert_resident(device, sm)
        np.testing.assert_allclose(sm.numpy(), [0.0, 0.0002 / math.sqrt(2.0)], rtol=1e-5, atol=1e-7)

        grad = jt.grad(sm.sum(), mat)
        _assert_resident(device, grad)
        np.testing.assert_allclose(grad.numpy(), np.array([[0., 0.], [-1., 1.]]) / math.sqrt(2.), rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_std_full_reduction_keeps_all_axes(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([[[0., 0.0002]]]), device)
        for value in (x.std(keepdim=True), jt.std(x, keepdims=True)):
            _assert_resident(device, value)
            assert tuple(value.shape) == (1, 1, 1)
            np.testing.assert_allclose(value.numpy(), 0.0002 / math.sqrt(2.), rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("order,last", [(-math.inf, 2.), (math.inf, 0.5)])
def test_vector_norm_inf_tie_grad(device, order, last):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        value = _to_device(jt.array([[1., -1.], [1., last]]), device).start_grad()
        result = jt.linalg.vector_norm(value, ord=order, dim=(0, 1), keepdim=True)
        grad = jt.grad(result.sum(), value)
        _assert_resident(device, result)
        _assert_resident(device, grad)
        assert tuple(result.shape) == (1, 1)
        np.testing.assert_allclose(grad.numpy(), [[1/3, -1/3], [1/3, 0.]])


@pytest.mark.parametrize("device", _devices())
def test_zero_order_vector_norm_preserves_dtype(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(jt.array([[0., 2.], [-3., 4.]]).float64(), device)
        out = jt.linalg.vector_norm(x, ord=0, dim=-1, keepdim=True)
        _assert_resident(device, out)
        assert out.dtype == x.dtype
        np.testing.assert_array_equal(out.numpy(), [[1.], [2.]])
