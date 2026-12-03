"""Regression tests for C++ ops, autograd math, CUDA kernels, Gloo, native DDP, and Dataset."""

import math
import numpy as np
import pytest
import jittor as jt
from jittor import nn


DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


@pytest.mark.parametrize("device", DEVICES)
def test_bool_mean_returns_floating_point_mean(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array([True, True], dtype="bool")
        m = x.mean()
        assert float(m.item()) == pytest.approx(1.0)
        x2 = jt.array([True, False, True, False], dtype="bool")
        assert float(x2.mean().item()) == pytest.approx(0.5)


@pytest.mark.parametrize("device", DEVICES)
def test_complex_prod_and_reindex_reduce_prod_backward_conjugation(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        z = jt.array(np.array([1j, 2.0 + 0.0j], dtype=np.complex64))
        z.start_grad()
        g = jt.grad(z.prod().real.sum(), z).numpy()
        np.testing.assert_allclose(g, np.array([2.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex64), rtol=1e-5)

        z2 = jt.array(np.array([1j, 2.0 + 0.0j], dtype=np.complex64))
        z2.start_grad()
        rr = z2.reindex_reduce("multiply", [1], ["0"])
        g2 = jt.grad(rr.real.sum(), z2).numpy()
        np.testing.assert_allclose(g2, np.array([2.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex64), rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_real_pow_backward_at_zero_base_positive_exponent_is_zero(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array([0.0], dtype="float32")
        y = jt.array([2.0], dtype="float32")
        y.start_grad()
        g = jt.grad((x ** y).sum(), y).numpy()
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, [0.0], atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_reindex_reduce_max_min_float64_preserves_tiny_gradient(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array(np.array([3.0], dtype=np.float64), dtype="float64")
        x.start_grad()
        y = x.reindex_reduce("maximum", [1], ["0"])
        scale = jt.array(np.array([2.0 ** -200], dtype=np.float64), dtype="float64").stop_grad()
        g = jt.grad((y * scale).sum(), x).numpy()
        np.testing.assert_allclose(g, np.array([2.0 ** -200], dtype=np.float64), rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_signed_unsigned_integer_comparisons(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        s = jt.array(np.array([-1, 0, 5], dtype=np.int64), dtype="int64")
        u = jt.array(np.array([1, 0, 5], dtype=np.uint64), dtype="uint64")
        np.testing.assert_array_equal((s < u).numpy(), [True, False, False])
        np.testing.assert_array_equal((s <= u).numpy(), [True, True, True])
        np.testing.assert_array_equal((s > u).numpy(), [False, False, False])
        np.testing.assert_array_equal((s >= u).numpy(), [False, True, True])
        np.testing.assert_array_equal((s == u).numpy(), [False, True, True])
        np.testing.assert_array_equal((s != u).numpy(), [True, False, False])
        # Symmetric operand order: uint64 op int64
        np.testing.assert_array_equal((u > s).numpy(), [True, False, False])
        np.testing.assert_array_equal((u < s).numpy(), [False, False, False])
        # int64(-1) != uint64(2**64 - 1)
        u_max = jt.array(np.array([(1 << 64) - 1], dtype=np.uint64), dtype="uint64")
        s_neg = jt.array(np.array([-1], dtype=np.int64), dtype="int64")
        assert bool((s_neg == u_max).item()) is False
        assert bool((s_neg < u_max).item()) is True


@pytest.mark.parametrize("device", DEVICES)
def test_rank0_scalar_reindex_and_reindex_reduce(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        s = jt.array(7.0, dtype="float32")
        out = s.reindex([2], [])
        np.testing.assert_allclose(out.numpy(), [7.0, 7.0])
        rr = s.reindex_reduce("add", [1], ["0"])
        np.testing.assert_allclose(rr.numpy(), [7.0])


@pytest.mark.parametrize("device", DEVICES)
def test_divide_and_asinh_backward_avoid_square_overflow(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        val = float(2.0 ** 70)
        x = jt.array([val], dtype="float32")
        y = jt.array([val], dtype="float32")
        y.start_grad()
        gy = jt.grad((x / y).sum(), y).numpy()
        np.testing.assert_allclose(gy, [-float(2.0 ** -70)], rtol=1e-5)

        a = jt.array([val], dtype="float32")
        a.start_grad()
        ga = jt.grad(jt.asinh(a).sum(), a).numpy()
        np.testing.assert_allclose(ga, [float(2.0 ** -70)], rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_argsort_normalizes_all_negative_axes(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array([[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]], dtype="float32")
        idx, vals = jt.argsort(x, dim=-2)
        np.testing.assert_array_equal(idx.numpy(), [[1, 0, 0], [0, 1, 1]])
        np.testing.assert_allclose(vals.numpy(), [[0.0, 1.0, 2.0], [3.0, 5.0, 4.0]])


@pytest.mark.parametrize("device", DEVICES)
def test_separated_advanced_indexing_places_broadcast_dims_first(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        raw = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
        idx_np = np.array([0, 1, 2], dtype=np.int32)
        x = jt.array(raw)
        idx = jt.array(idx_np)
        out = x[:, idx, :, idx]
        expected = raw[:, idx_np, :, idx_np]
        assert tuple(out.shape) == expected.shape
        np.testing.assert_allclose(out.numpy(), expected)

        # Matching setitem assignment shape (3, 2, 4)
        dst = jt.zeros((2, 3, 4, 5), dtype="float32")
        vals = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4) + 1.0
        dst[:, idx, :, idx] = jt.array(vals)
        ref = np.zeros((2, 3, 4, 5), dtype=np.float32)
        ref[:, idx_np, :, idx_np] = vals
        np.testing.assert_allclose(dst.numpy(), ref)


def test_empty_native_sampler_yields_zero_batches():
    class _SimpleDS(jt.dataset.Dataset):
        def __init__(self):
            super().__init__()
            self.set_attrs(total_len=4, batch_size=1)

        def __getitem__(self, idx):
            return idx

    ds = _SimpleDS().set_attrs(sampler=range(0), batch_size=1)
    assert list(ds) == []


def test_gloo_host_numpy_to_var_preserves_64bit_values():
    from jittor.distributed.gloo import _host_numpy_to_var

    with jt.flag_scope(use_cuda=0):
        val = (1 << 32) + 1
        out_i64 = _host_numpy_to_var(np.array([val], dtype=np.int64), "int64", False)
        assert str(out_i64.dtype) == "int64"
        assert int(out_i64.numpy()[0]) == val

        fval = 1.0 + 1e-12
        out_f64 = _host_numpy_to_var(np.array([fval], dtype=np.float64), "float64", False)
        assert str(out_f64.dtype) == "float64"
        assert float(out_f64.numpy()[0]) == pytest.approx(fval, rel=1e-15, abs=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_fp16_clip_grad_norm_does_not_underflow_representable_grad(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        p = jt.array([1.0], dtype="float16")
        opt = jt.optim.SGD([p], lr=0.1)
        opt._Optimizer__zero_grad = False
        opt.param_groups[0]["grads"] = [jt.array([60000.0], dtype="float16")]
        opt.clip_grad_norm(1e-3, 2)
        clipped = float(opt.param_groups[0]["grads"][0].float32().item())
        assert clipped == pytest.approx(1e-3, rel=5e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_adaptive_max_pool2d_routes_tied_gradient_to_winning_index(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array([[[[1.0, 1.0]]]], dtype="float32")
        x.start_grad()
        y = nn.AdaptiveMaxPool2d(1)(x)
        g = jt.grad(y.sum(), x).numpy()
        np.testing.assert_allclose(g, [[[[1.0, 0.0]]]], atol=1e-6)


def test_projected_lstm_default_state_and_stacked_rnn_dropout_training_flag():
    with jt.flag_scope(use_cuda=0):
        lstm = nn.LSTM(3, 4, proj_size=2)
        out, (hn, cn) = lstm(jt.ones((1, 1, 3), dtype="float32"))
        assert tuple(out.shape) == (1, 1, 2)
        assert tuple(hn.shape) == (1, 1, 2)
        assert tuple(cn.shape) == (1, 1, 4)

        gru = nn.GRU(3, 4, num_layers=2, dropout=1.0)
        gru.train()
        # With dropout=1.0 between layer 0 and layer 1, layer 1 input is zeroed,
        # so layer 0 weight_ih_l0 must receive zero gradient.
        x = jt.ones((2, 1, 3), dtype="float32")
        y, _ = gru(x)
        g = jt.grad(y.sum(), gru.weight_ih_l0).numpy()
        np.testing.assert_allclose(g, np.zeros_like(g), atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_native_fftn_and_ifftn_default_transform_all_axes(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.ones((2, 2, 2), dtype="float32")
        y = jt.fft.fftn(x)
        expected = np.fft.fftn(np.ones((2, 2, 2), dtype=np.float32))
        np.testing.assert_allclose(y.numpy(), expected, rtol=1e-4, atol=1e-4)
        inv = jt.fft.ifftn(y)
        np.testing.assert_allclose(inv.real.numpy(), np.ones((2, 2, 2)), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_native_ddp_accepts_valid_cuda_device_id():
    with jt.flag_scope(use_cuda=1):
        mod = nn.Linear(2, 2).cuda(0)
        ddp = nn.parallel.DistributedDataParallel(mod, device_ids=[0])
        assert ddp.device_ids == [0]


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_cublas_bias_bmm_alpha_stride_and_flattened_grad_shapes():
    with jt.flag_scope(use_cuda=1):
        # 1. FP32 tiny-matmul and single-row linear with non-zero bias
        for rows in (1, 256):
            a = jt.zeros((rows, 1), dtype="float32")
            w = jt.ones((1, 1), dtype="float32")
            b = jt.array([7.0], dtype="float32")
            with jt.no_grad():
                out = nn.linear(a, w, b).numpy()
            np.testing.assert_allclose(out, np.full((rows, 1), 7.0, dtype=np.float32), atol=1e-5)

        # 2. Flattened rank-3 cublas_matmul backward preserves operand shapes
        a3 = jt.ones((2, 3, 4), dtype="float32")
        b2 = jt.ones((6, 1), dtype="float32")
        a3.start_grad()
        b2.start_grad()
        c = jt.compile_extern.cublas_ops.cublas_matmul(a3, b2, True, False)
        da, db = jt.grad(c.sum(), [a3, b2])
        assert tuple(da.shape) == (2, 3, 4)
        assert tuple(db.shape) == (6, 1)

        # 3. Tiny batched GEMM with alpha=2.0 and strided pitch
        backing = jt.zeros((1, 1, 1024, 257), dtype="float32")
        backing[:, :, :, :256] = 1.0
        a_strided = backing[:, :, :, :256]
        b_small = jt.ones((1, 1, 256, 1), dtype="float32")
        out_bmm = jt.compile_extern.cublas_ops.cublas_batched_matmul(
            a_strided, b_small, False, False, 2.0
        ).numpy()
        np.testing.assert_allclose(out_bmm, np.full((1, 1, 1024, 1), 512.0, dtype=np.float32), rtol=1e-4)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_loss_softmax_cdist_and_cudnn_bias_sentinel():
    with jt.flag_scope(use_cuda=1):
        # 1. Cross-entropy with masked -inf logits produces finite 0 loss and grad
        logits = jt.array(np.array([[-np.inf, 0.0, -np.inf]], dtype=np.float64), dtype="float64")
        logits.start_grad()
        target = jt.array([1], dtype="int64")
        loss = nn.cross_entropy_loss(logits, target)
        assert float(loss.item()) == pytest.approx(0.0, abs=1e-6)
        g = jt.grad(loss, logits).numpy()
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, [[0.0, 0.0, 0.0]], atol=1e-6)

        # 2. CE and NLL reject wrong class-weight length before kernel launch
        x2 = jt.zeros((1, 2), dtype="float64")
        t2 = jt.array([1], dtype="int64")
        bad_w = jt.ones((1,), dtype="float32")
        with pytest.raises((jt.JittorShapeError, AssertionError, ValueError, RuntimeError)):
            nn.cross_entropy_loss(x2, t2, weight=bad_w).sync()
        with pytest.raises((jt.JittorShapeError, AssertionError, ValueError, RuntimeError)):
            nn.nll_loss(x2, t2, weight=bad_w).sync()

        # 3. BCE-with-logits finite large wrong-sign logit keeps accurate loss & unit grad
        x_big = jt.array([80.0], dtype="float32")
        x_big.start_grad()
        t_zero = jt.zeros_like(x_big)
        l_bce = nn.binary_cross_entropy_with_logits(x_big, t_zero, reduction="sum")
        assert float(l_bce.item()) == pytest.approx(80.0, rel=1e-4)
        gx_bce = jt.grad(l_bce, x_big).numpy()
        np.testing.assert_allclose(gx_bce, [1.0], rtol=1e-4)

        # 4. Softmax on empty trailing dimension preserves shape (2, 3, 0)
        empty = jt.zeros((2, 3, 0), dtype="float32")
        out_empty = nn.softmax(empty, dim=1)
        assert tuple(out_empty.shape) == (2, 3, 0)

        # 5. cdist grid-Y guard declines shapes exceeding 65535 Y blocks
        from jittor.backends.cuda.kernels.misc.cdist_cuda import supports_cdist_l2

        with jt.no_grad():
            x_ok = jt.zeros((1, 2, 1), dtype="float32")
            assert supports_cdist_l2(x_ok, x_ok) is True
            x_too_tall = jt.zeros((1, 1, 1), dtype="float32").broadcast((1, 2097121, 1))
            assert supports_cdist_l2(x_too_tall, x_ok) is False

        # 6. cuDNN FP32-bias attention with [-2e9, -inf] does not attend to masked key
        q = jt.zeros((1, 1, 1, 64), dtype="float16")
        k = jt.zeros((1, 1, 2, 64), dtype="float16")
        v = jt.zeros((1, 1, 2, 64), dtype="float16")
        v[:, :, 1, :] = 1.0
        bias = jt.array(np.array([[[[-2e9, -np.inf]]]], dtype=np.float32), dtype="float32")
        with jt.no_grad():
            attn = nn.scaled_dot_product_attention(q, k, v, attn_mask=bias).float32().numpy()
        np.testing.assert_allclose(attn, np.zeros((1, 1, 1, 64), dtype=np.float32), atol=1e-3)
