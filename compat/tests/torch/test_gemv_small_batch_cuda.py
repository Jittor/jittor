import os
import pytest
import numpy as np
import jittor as jt
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for small-batch BF16/FP16 GEMV/MMA tests",
)


def _fp64_linear(x_np, w_np, b_np=None):
    out = x_np.astype(np.float64) @ w_np.astype(np.float64).T
    if b_np is not None:
        out = out + b_np.astype(np.float64)
    return out


def _assert_close_16f(actual, expected_f64, dtype):
    act = actual.detach().float().cpu().numpy()
    assert act.shape == expected_f64.shape
    assert np.isfinite(act).all()
    if dtype == torch.bfloat16:
        atol, rtol = 3e-2, 2e-2
    else:
        atol, rtol = 1e-2, 1e-2
    np.testing.assert_allclose(act, expected_f64, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("M", [1, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 24, 31, 32, 33])
def test_small_batch_linear_m_sweep_parity(dtype, with_bias, M):
    rng = np.random.default_rng(100 + M + (1000 if with_bias else 0))
    shapes = [(256, 256), (1024, 1024), (2560, 2048)]
    if M in (5, 8, 12, 16, 24, 32):
        shapes.extend([(4096, 2560), (2560, 4096)])
    fb0 = jt.core.backend_fallback_count()
    with torch.no_grad():
        for K, N in shapes:
            x_np = rng.uniform(-0.3, 0.3, size=(M, K)).astype(np.float32)
            w_np = rng.uniform(-0.2, 0.2, size=(N, K)).astype(np.float32)
            b_np = rng.uniform(-0.1, 0.1, size=(N,)).astype(np.float32) if with_bias else None
            x = torch.tensor(x_np, dtype=dtype, device="cuda")
            w = torch.tensor(w_np, dtype=dtype, device="cuda")
            b = torch.tensor(b_np, dtype=dtype, device="cuda") if with_bias else None
            out = F.linear(x, w, b)
            x_q = x.float().cpu().numpy()
            w_q = w.float().cpu().numpy()
            b_q = b.float().cpu().numpy() if with_bias else None
            _assert_close_16f(out, _fp64_linear(x_q, w_q, b_q), dtype)
    assert jt.core.backend_fallback_count() == fb0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("M", [6, 8, 12, 16, 24, 32])
def test_wide_n_and_deep_k_shapes(dtype, with_bias, M):
    # Exercises:
    #  - wide N >= 32768 (k_mma_16f_n1_k64 at M=17..32 and k_gemv_16f_mw_padded at M=9..16)
    #  - deep K >= 4096, medium N <= 4096 (k_mma_16f_n1_k32 at M=9..16)
    #  - odd N / non-multiple-of-16 K tails
    rng = np.random.default_rng(777 + M)
    cases = [
        (2560, 32771),  # wide N >= 32768 and non-multiple-of-8 N
        (4104, 2051),   # K % 8 == 0 but K % 16 != 0, N % 8 != 0, deep K >= 4096
        (520, 1025),    # K % 8 == 0, K % 16 != 0, N % 8 != 0
        (72, 65),       # tiny eligible K and non-multiple-of-8 N
    ]
    fb0 = jt.core.backend_fallback_count()
    with torch.no_grad():
        for K, N in cases:
            x = torch.tensor(rng.uniform(-0.2, 0.2, size=(M, K)).astype(np.float32), dtype=dtype, device="cuda")
            w = torch.tensor(rng.uniform(-0.15, 0.15, size=(N, K)).astype(np.float32), dtype=dtype, device="cuda")
            b = torch.tensor(rng.uniform(-0.1, 0.1, size=(N,)).astype(np.float32), dtype=dtype, device="cuda") if with_bias else None
            out = F.linear(x, w, b)
            _assert_close_16f(
                out,
                _fp64_linear(x.float().cpu().numpy(), w.float().cpu().numpy(),
                             b.float().cpu().numpy() if with_bias else None),
                dtype,
            )
    assert jt.core.backend_fallback_count() == fb0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_non_eligible_alignment_shapes_and_zero_size(dtype):
    rng = np.random.default_rng(42)
    fb0 = jt.core.backend_fallback_count()
    with torch.no_grad():
        # Non-multiple-of-8 K and small N/K fallback
        for M, K, N in [(8, 70, 128), (16, 130, 256), (8, 32, 128), (16, 128, 32), (24, 65, 2048)]:
            x = torch.tensor(rng.uniform(-0.2, 0.2, size=(M, K)).astype(np.float32), dtype=dtype, device="cuda")
            w = torch.tensor(rng.uniform(-0.2, 0.2, size=(N, K)).astype(np.float32), dtype=dtype, device="cuda")
            b = torch.tensor(rng.uniform(-0.1, 0.1, size=(N,)).astype(np.float32), dtype=dtype, device="cuda")
            out0 = F.linear(x, w)
            out1 = F.linear(x, w, b)
            _assert_close_16f(out0, _fp64_linear(x.float().cpu().numpy(), w.float().cpu().numpy()), dtype)
            _assert_close_16f(out1, _fp64_linear(x.float().cpu().numpy(), w.float().cpu().numpy(), b.float().cpu().numpy()), dtype)

        # Unaligned 2-byte storage offset slices (data_ptr % 16 != 0)
        base_x = torch.tensor(rng.uniform(-0.2, 0.2, size=(16 * 256 + 3,)).astype(np.float32), dtype=dtype, device="cuda")
        base_w = torch.tensor(rng.uniform(-0.2, 0.2, size=(256 * 256 + 3,)).astype(np.float32), dtype=dtype, device="cuda")
        x_unaligned = base_x[1:1 + 16 * 256].view(16, 256)
        w_unaligned = base_w[1:1 + 256 * 256].view(256, 256)
        out_u = F.linear(x_unaligned, w_unaligned)
        _assert_close_16f(out_u, _fp64_linear(x_unaligned.float().cpu().numpy(), w_unaligned.float().cpu().numpy()), dtype)

        # Non-contiguous / transposed operands (trans_b=False via matmul)
        x_nc = torch.tensor(rng.uniform(-0.2, 0.2, size=(16, 256)).astype(np.float32), dtype=dtype, device="cuda")[::2]
        w_t = torch.tensor(rng.uniform(-0.2, 0.2, size=(256, 256)).astype(np.float32), dtype=dtype, device="cuda")
        out_nc = F.linear(x_nc, w_t)
        _assert_close_16f(out_nc, _fp64_linear(x_nc.float().cpu().numpy(), w_t.float().cpu().numpy()), dtype)
        out_nn = torch.matmul(x_nc.contiguous(), w_t.t().contiguous().t())
        _assert_close_16f(out_nn, x_nc.float().cpu().numpy().astype(np.float64) @ w_t.float().cpu().numpy().astype(np.float64), dtype)

        # Rank-3 inputs (e.g. [2, 4, K] -> M=8, [4, 8, K] -> M=32)
        for shape in [(2, 4, 256), (2, 8, 256), (4, 8, 256)]:
            x3 = torch.tensor(rng.uniform(-0.2, 0.2, size=shape).astype(np.float32), dtype=dtype, device="cuda")
            w2 = torch.tensor(rng.uniform(-0.2, 0.2, size=(2048, 256)).astype(np.float32), dtype=dtype, device="cuda")
            out3 = F.linear(x3, w2)
            assert tuple(out3.shape) == (shape[0], shape[1], 2048)
            ref3 = _fp64_linear(x3.float().cpu().numpy().reshape(-1, 256), w2.float().cpu().numpy()).reshape(shape[0], shape[1], 2048)
            _assert_close_16f(out3, ref3, dtype)

        # Zero-size tensors
        for M, K, N in [(0, 256, 256), (8, 0, 256), (8, 256, 0)]:
            xz = torch.zeros((M, K), dtype=dtype, device="cuda")
            wz = torch.zeros((N, K), dtype=dtype, device="cuda")
            oz = F.linear(xz, wz)
            assert tuple(oz.shape) == (M, N)
            assert oz.numel() == M * N
            if oz.numel() > 0:
                assert float(oz.float().abs().max().item()) == 0.0
    assert jt.core.backend_fallback_count() == fb0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [6, 8, 12, 16, 24, 32])
def test_small_batch_fp32_output_and_autograd(dtype, M):
    rng = np.random.default_rng(500 + M)
    K, N = 512, 2048
    x_np = rng.uniform(-0.2, 0.2, size=(M, K)).astype(np.float32)
    w_np = rng.uniform(-0.15, 0.15, size=(N, K)).astype(np.float32)
    b_np = rng.uniform(-0.1, 0.1, size=(N,)).astype(np.float32)
    g_np = rng.uniform(-0.1, 0.1, size=(M, N)).astype(np.float32)

    fb0 = jt.core.backend_fallback_count()
    # Direct cublas_matmul with fp32_output=True (BF16 accumulator output contract)
    if dtype == torch.bfloat16:
        from jittor._runtime.backend_libraries import get_library_ops
        mm = get_library_ops("cublas").cublas_matmul
        with jt.no_grad():
            xj = jt.array(x_np).cast("bfloat16")
            wj = jt.array(w_np).cast("bfloat16")
            yj = mm(xj, wj, False, True, True)
            yj.sync()
            assert yj.dtype == jt.float32
            y_out = yj.numpy()
            assert y_out.dtype == np.float32
            ref = _fp64_linear(xj.float32().numpy(), wj.float32().numpy())
            np.testing.assert_allclose(y_out, ref, atol=1e-2, rtol=1e-2)

            # Accumulator-sensitive exact test: 1.0 + 2^-9 == 1.001953125
            # (both operands are exact in BF16, but premature BF16 rounding produces 1.0).
            x_acc = np.zeros((M, K), dtype=np.float32)
            x_acc[:, 0] = 1.0
            x_acc[:, 1] = 1.0
            w_acc = np.zeros((N, K), dtype=np.float32)
            w_acc[:, 0] = 1.0
            w_acc[:, 1] = 2.0 ** -9
            y_acc = mm(jt.array(x_acc).cast("bfloat16"), jt.array(w_acc).cast("bfloat16"), False, True, True)
            y_acc.sync()
            assert y_acc.dtype == jt.float32
            np.testing.assert_array_equal(y_acc.numpy(), np.full((M, N), 1.001953125, dtype=np.float32))

    # Autograd forward + backward
    x = torch.tensor(x_np, dtype=dtype, device="cuda", requires_grad=True)
    w = torch.tensor(w_np, dtype=dtype, device="cuda", requires_grad=True)
    b = torch.tensor(b_np, dtype=dtype, device="cuda", requires_grad=True)
    g = torch.tensor(g_np, dtype=dtype, device="cuda")
    out = F.linear(x, w, b)
    out.backward(g)

    xq = x.detach().float().cpu().numpy().astype(np.float64)
    wq = w.detach().float().cpu().numpy().astype(np.float64)
    bq = b.detach().float().cpu().numpy().astype(np.float64)
    gq = g.detach().float().cpu().numpy().astype(np.float64)
    _assert_close_16f(out, xq @ wq.T + bq, dtype)
    _assert_close_16f(x.grad, gq @ wq, dtype)
    _assert_close_16f(w.grad, gq.T @ xq, dtype)
    _assert_close_16f(b.grad, gq.sum(axis=0), dtype)
    assert jt.core.backend_fallback_count() == fb0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("M", [6, 8, 12, 16, 24, 32])
def test_small_batch_cuda_graph_capture_and_replay(dtype, with_bias, M):
    rng = np.random.default_rng(900 + M + (100 if with_bias else 0))
    K, N = 2560, 2048
    w = torch.tensor(rng.uniform(-0.15, 0.15, size=(N, K)).astype(np.float32), dtype=dtype, device="cuda")
    b = torch.tensor(rng.uniform(-0.1, 0.1, size=(N,)).astype(np.float32), dtype=dtype, device="cuda") if with_bias else None

    def step_fn(inp):
        return F.linear(inp, w, b)

    captured = jt.capture_step(step_fn, record=True)
    fb0 = jt.core.backend_fallback_count()
    try:
        with jt.no_grad(), torch.no_grad():
            for _ in range(6):
                x = torch.tensor(rng.uniform(-0.2, 0.2, size=(M, K)).astype(np.float32), dtype=dtype, device="cuda")
                out = captured(x)
                jt.sync_all(True)
                ref = _fp64_linear(
                    x.float().cpu().numpy(),
                    w.float().cpu().numpy(),
                    b.float().cpu().numpy() if with_bias else None,
                )
                _assert_close_16f(out, ref, dtype)
        assert captured.refused is None
        assert captured.stats["graph"] >= 1
        assert jt.core.backend_fallback_count() == fb0
    finally:
        captured.invalidate()
        del captured
        jt.sync_all(True)
        jt.gc()


def test_lt_linear_dynamic_row_counts_across_gemv_boundary():
    # Verify dynamic nrows > 16 / > 32 cleanly fall through to cuBLASLt when
    # reusing a bias linear layer across varying batch sizes.
    rng = np.random.default_rng(1234)
    K, N = 2560, 2048
    w = torch.tensor(rng.uniform(-0.15, 0.15, size=(N, K)).astype(np.float32), dtype=torch.bfloat16, device="cuda")
    b = torch.tensor(rng.uniform(-0.1, 0.1, size=(N,)).astype(np.float32), dtype=torch.bfloat16, device="cuda")
    fb0 = jt.core.backend_fallback_count()
    with torch.no_grad():
        for M in (4, 6, 8, 12, 16, 24, 32, 48, 64, 128):
            x = torch.tensor(rng.uniform(-0.2, 0.2, size=(M, K)).astype(np.float32), dtype=torch.bfloat16, device="cuda")
            out = F.linear(x, w, b)
            _assert_close_16f(
                out,
                _fp64_linear(x.float().cpu().numpy(), w.float().cpu().numpy(), b.float().cpu().numpy()),
                torch.bfloat16,
            )
    assert jt.core.backend_fallback_count() == fb0


@pytest.mark.parametrize("M,K,N", [
    (12, 4096, 2048),   # deep-K MMA K32 path
    (24, 512, 32768),   # wide-N MMA K64 path (M_TILES=2)
    (32, 512, 32768),   # wide-N MMA K64 full tile
])
def test_small_batch_fp32_output_exact_mma_paths(M, K, N):
    from jittor._runtime.backend_libraries import get_library_ops
    mm = get_library_ops("cublas").cublas_matmul
    fb0 = jt.core.backend_fallback_count()
    x_acc = np.zeros((M, K), dtype=np.float32)
    x_acc[:, 0] = 1.0
    x_acc[:, 1] = 1.0
    w_acc = np.zeros((N, K), dtype=np.float32)
    w_acc[:, 0] = 1.0
    w_acc[:, 1] = 2.0 ** -9
    with jt.no_grad():
        yj = mm(jt.array(x_acc).cast("bfloat16"), jt.array(w_acc).cast("bfloat16"), False, True, True)
        yj.sync()
        assert yj.dtype == jt.float32
        arr = yj.numpy()
        assert arr.dtype == np.float32
        np.testing.assert_array_equal(arr, np.full((M, N), 1.001953125, dtype=np.float32))
    assert jt.core.backend_fallback_count() == fb0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M,K,N", [
    (5, 256, 2048),     # exact multi-warp GEMV (M=5..8)
    (12, 256, 2048),    # padded streaming GEMV (M=9..16)
    (12, 4096, 2048),   # deep-K MMA K32 (M=9..16, K>=4096)
    (24, 256, 2048),    # MMA K32 (M=17..32)
    (24, 256, 32768),   # wide-N MMA K64 (M=17..32, N>=32768)
])
def test_small_batch_nan_inf_propagation(dtype, M, K, N):
    fb0 = jt.core.backend_fallback_count()
    with torch.no_grad():
        # Base finite inputs
        x_base = np.full((M, K), 0.125, dtype=np.float32)
        w_base = np.full((N, K), 0.25, dtype=np.float32)
        b_base = np.full((N,), 0.5, dtype=np.float32)
        finite_val = 0.125 * 0.25 * K
        finite_val_bias = finite_val + 0.5

        # 1) Activation NaN (row-isolated)
        x1 = x_base.copy()
        x1[1, 7] = np.nan
        out1 = F.linear(
            torch.tensor(x1, dtype=dtype, device="cuda"),
            torch.tensor(w_base, dtype=dtype, device="cuda"),
        ).float().cpu().numpy()
        assert np.all(np.isnan(out1[1]))
        assert np.all(np.isfinite(out1[0]))
        assert np.all(np.isfinite(out1[2:]))
        np.testing.assert_allclose(out1[0], finite_val, atol=1e-1, rtol=1e-2)

        # 2) Weight NaN (col-isolated)
        w2 = w_base.copy()
        col_nan = N - 5
        w2[col_nan, 11] = np.nan
        out2 = F.linear(
            torch.tensor(x_base, dtype=dtype, device="cuda"),
            torch.tensor(w2, dtype=dtype, device="cuda"),
        ).float().cpu().numpy()
        assert np.all(np.isnan(out2[:, col_nan]))
        assert np.all(np.isfinite(out2[:, :col_nan]))
        assert np.all(np.isfinite(out2[:, col_nan + 1:]))

        # 3) +inf * finite -> +inf, inf * 0 -> NaN, +inf + (-inf) -> NaN (isolated)
        x3 = np.zeros((M, K), dtype=np.float32)
        w3 = np.zeros((N, K), dtype=np.float32)
        x3[:, 4] = 1.0
        w3[:, 4] = 2.0
        # Row 0, col 3: +inf * (+1) -> +inf
        x3[0, 0] = np.inf
        w3[3, 0] = 1.0
        # Row 0, col 5: +inf * 0 -> NaN (w3[5, 0] == 0.0)
        # Row 2, col 7: +inf * 1 + (-inf) * 1 -> NaN
        x3[2, 1] = np.inf
        x3[2, 2] = -np.inf
        w3[7, 1] = 1.0
        w3[7, 2] = 1.0
        out3 = F.linear(
            torch.tensor(x3, dtype=dtype, device="cuda"),
            torch.tensor(w3, dtype=dtype, device="cuda"),
        ).float().cpu().numpy()
        assert np.isposinf(out3[0, 3])
        assert np.isnan(out3[0, 5])
        assert np.isnan(out3[2, 7])
        # Unaffected row 1 remains finite 2.0 everywhere
        np.testing.assert_allclose(out3[1], 2.0, atol=1e-2, rtol=1e-2)

        # 4) NaN bias (col-isolated)
        b4 = b_base.copy()
        col_bnan = N - 3
        b4[col_bnan] = np.nan
        out4 = F.linear(
            torch.tensor(x_base, dtype=dtype, device="cuda"),
            torch.tensor(w_base, dtype=dtype, device="cuda"),
            torch.tensor(b4, dtype=dtype, device="cuda"),
        ).float().cpu().numpy()
        assert np.all(np.isnan(out4[:, col_bnan]))
        assert np.all(np.isfinite(out4[:, :col_bnan]))
        assert np.all(np.isfinite(out4[:, col_bnan + 1:]))
        np.testing.assert_allclose(out4[:, 0], finite_val_bias, atol=1e-1, rtol=1e-2)
    assert jt.core.backend_fallback_count() == fb0
