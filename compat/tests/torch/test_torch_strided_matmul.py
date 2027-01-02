# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Torch compat regression tests for Phase 3 strided/transposed GEMM & BMM."""

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F

from _helpers import capability


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if (
        request.param == "cuda"
        and not capability.check_accelerator("cuda", backend=jt).enabled
    ):
        pytest.skip("CUDA is unavailable in this build")
    return request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_torch_matmul_mm_addmm_linear_on_detached_transposed_and_pitched_views(device, dtype):
    if device == "cpu" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip("backend: CPU CBLAS fast path is float32/float64")
    rng = np.random.default_rng(1234)
    np_dt = np.float32 if dtype == torch.bfloat16 else (
        np.float16 if dtype == torch.float16 else (np.float64 if dtype == torch.float64 else np.float32)
    )
    a_np = rng.standard_normal((13, 19)).astype(np_dt)
    w_np = rng.standard_normal((23, 19)).astype(np_dt)
    bias_np = rng.standard_normal((23,)).astype(np_dt)

    with torch.no_grad():
        a = torch.tensor(a_np, device=device, dtype=dtype)
        w = torch.tensor(w_np, device=device, dtype=dtype)
        bias = torch.tensor(bias_np, device=device, dtype=dtype)
        a.sync(); w.sync(); bias.sync()
        wt_det = w.t().detach()
        wt_det.sync()
        assert not wt_det.is_contiguous()
        assert tuple(wt_det.stride()) == (1, 19)

        # Pitched column-major via as_strided with NaN padding
        w_pad = np.full((23, 25), np.nan, dtype=np_dt)
        w_pad[:, :19] = w_np
        w_pad_t = torch.tensor(w_pad, device=device, dtype=dtype)
        w_pad_t.sync()
        wt_pitched = w_pad_t.as_strided((19, 23), (1, 25), 0)
        wt_pitched.sync()

        # Genuinely col-major weight for F.linear (stride=(1, 23)) and pitched row-major weight (stride=(25, 1))
        w_col = w.t().contiguous().t().detach()
        w_col.sync()
        assert not w_col.is_contiguous()
        assert tuple(w_col.stride()) == (1, 23)

        w_pitched = w_pad_t[:, :19]
        w_pitched.sync()
        assert not w_pitched.is_contiguous()
        assert tuple(w_pitched.stride()) == (25, 1)

        ref_a = a.float().cpu().numpy() if dtype == torch.bfloat16 else a.cpu().numpy()
        ref_w = w.float().cpu().numpy() if dtype == torch.bfloat16 else w.cpu().numpy()
        ref_b = bias.float().cpu().numpy() if dtype == torch.bfloat16 else bias.cpu().numpy()
        expected = ref_a @ ref_w.T
        tol = 4e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else (1e-10 if dtype == torch.float64 else 1e-4))

        for got_t in (
            torch.matmul(a, wt_det),
            torch.mm(a, wt_det),
            torch.matmul(a, wt_pitched),
            torch.mm(a, wt_pitched),
            F.linear(a, w_col),
            F.linear(a, w_pitched),
        ):
            got = got_t.float().cpu().numpy() if dtype == torch.bfloat16 else got_t.cpu().numpy()
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)

        got_addmm = torch.addmm(bias, a, wt_det)
        got_lin = F.linear(a, w_pitched, bias)
        got_lin_col = F.linear(a, w_col, bias)
        for got_t in (got_addmm, got_lin, got_lin_col):
            got = got_t.float().cpu().numpy() if dtype == torch.bfloat16 else got_t.cpu().numpy()
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, expected + ref_b, rtol=tol, atol=tol)


def test_torch_bmm_and_4d_attention_detached_transpose_with_grad(device):
    rng = np.random.default_rng(5678)
    q_np = rng.standard_normal((2, 4, 11, 16)).astype(np.float32)
    k_np = rng.standard_normal((2, 4, 13, 16)).astype(np.float32)
    q = torch.tensor(q_np, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.tensor(k_np, device=device, dtype=torch.float32, requires_grad=True)
    q.sync(); k.sync()

    # Detached-view-like transpose on 4D attention & 3D bmm
    kt = k.transpose(-1, -2)
    kt.sync()
    assert not kt.is_contiguous()
    scores = torch.matmul(q, kt)
    loss = (scores * scores).sum()
    loss.backward()

    exp = q_np @ np.swapaxes(k_np, -1, -2)
    exp_dq = 2.0 * exp @ k_np
    exp_dk = np.swapaxes(2.0 * np.swapaxes(q_np, -1, -2) @ exp, -1, -2)
    np.testing.assert_allclose(scores.detach().cpu().numpy(), exp, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(q.grad.cpu().numpy(), exp_dq, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(k.grad.cpu().numpy(), exp_dk, rtol=1e-4, atol=1e-4)

    # 3D bmm with detached col-major K
    with torch.no_grad():
        q3 = torch.tensor(q_np.reshape(8, 11, 16), device=device)
        k3 = torch.tensor(k_np.reshape(8, 13, 16), device=device)
        k3t = k3.transpose(1, 2).detach()
        k3t.sync()
        out3 = torch.bmm(q3, k3t)
        np.testing.assert_allclose(
            out3.cpu().numpy(),
            q_np.reshape(8, 11, 16) @ np.swapaxes(k_np.reshape(8, 13, 16), 1, 2),
            rtol=1e-4, atol=1e-4,
        )


def test_torch_zero_copy_graph_dispatch_no_contiguous(device):
    """P1-7 regression: verify Torch matmul / mm / bmm / F.linear / 4D detached
    attention consume detached col-major and pitched views directly without
    inserting any contiguous/copy/transpose/mkl materialization ops."""
    from jittor._runtime.backend_libraries import get_library_ops

    if device == "cpu" and get_library_ops("blas", load=True) is None:
        pytest.skip("backend: CPU CBLAS library is unavailable")

    expected_2d = "cublas_matmul" if device == "cuda" else "blas_matmul"
    expected_3d = "cublas_batched_matmul" if device == "cuda" else "blas_batched_matmul"
    forbidden = {
        "contiguous", "copy", "transpose", "strided_view",
        "mkl_matmul", "mkl_batched_matmul",
    }

    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        jt.clean()
        jt.sync_all()
        a = torch.randn((32, 48), device=device, dtype=torch.float32)
        w = torch.randn((64, 48), device=device, dtype=torch.float32)
        w_pad = torch.randn((64, 56), device=device, dtype=torch.float32)
        a.sync(); w.sync(); w_pad.sync()

        wt_det = w.t().detach()
        wt_det.sync()
        assert not wt_det.is_contiguous() and tuple(wt_det.stride()) == (1, 48)

        w_pitched = w_pad[:, :48]
        w_pitched.sync()
        assert not w_pitched.is_contiguous() and tuple(w_pitched.stride()) == (56, 1)

        w_col = w.t().contiguous().t().detach()
        w_col.sync()
        assert not w_col.is_contiguous() and tuple(w_col.stride()) == (1, 64)

        for fn in (
            lambda: torch.matmul(a, wt_det),
            lambda: torch.mm(a, wt_det),
            lambda: F.linear(a, w_col),
            lambda: F.linear(a, w_pitched),
        ):
            y = fn()
            ops = [
                n.split(",", 1)[1].split("->", 1)[0].strip()
                for n in jt.dump_all_graphs().nodes_info
                if n.startswith("Op(")
            ]
            assert expected_2d in ops, ops
            assert not (set(ops) & forbidden), ops
            y.sync()

        # 3D bmm and 4D detached attention transpose
        q4 = torch.randn((2, 4, 16, 32), device=device, dtype=torch.float32)
        k4 = torch.randn((2, 4, 24, 32), device=device, dtype=torch.float32)
        q4.sync(); k4.sync()
        k4t = k4.transpose(-1, -2).detach()
        k4t.sync()
        assert not k4t.is_contiguous()
        y4 = torch.matmul(q4, k4t)
        ops4 = [
            n.split(",", 1)[1].split("->", 1)[0].strip()
            for n in jt.dump_all_graphs().nodes_info
            if n.startswith("Op(")
        ]
        assert expected_3d in ops4, ops4
        assert not (set(ops4) & forbidden), ops4
        y4.sync()

        q3 = q4.reshape(8, 16, 32)
        k3t = k4.reshape(8, 24, 32).transpose(1, 2).detach()
        q3.sync(); k3t.sync()
        assert not k3t.is_contiguous()
        y3 = torch.bmm(q3, k3t)
        ops3 = [
            n.split(",", 1)[1].split("->", 1)[0].strip()
            for n in jt.dump_all_graphs().nodes_info
            if n.startswith("Op(")
        ]
        assert expected_3d in ops3, ops3
        assert not (set(ops3) & forbidden), ops3
        y3.sync()


def test_torch_higher_rank_noncontiguous_matmul_2d_with_grad(device):
    """Higher-rank non-contiguous @ 2D matmul must work when Tensor.shape is torch.Size."""
    rng = np.random.default_rng(2026)
    a_base = rng.standard_normal((2, 4, 3, 5)).astype(np.float32)
    b_np = rng.standard_normal((3, 7)).astype(np.float32)

    a = torch.tensor(a_base, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(b_np, device=device, dtype=torch.float32, requires_grad=True)
    a_view = a.transpose(2, 3)  # (2, 4, 5, 3), non-contiguous
    assert isinstance(a_view.shape, torch.Size)
    assert not a_view.is_contiguous()

    out = torch.matmul(a_view, b)
    assert tuple(out.shape) == (2, 4, 5, 7)
    exp = np.swapaxes(a_base, 2, 3) @ b_np
    np.testing.assert_allclose(out.detach().cpu().numpy(), exp, rtol=1e-4, atol=1e-4)

    out.sum().backward()
    exp_da = np.swapaxes(np.ones_like(exp) @ b_np.T, 2, 3)
    exp_db = np.swapaxes(a_base, 2, 3).reshape(-1, 3).T @ np.ones((2 * 4 * 5, 7), dtype=np.float32)
    np.testing.assert_allclose(a.grad.cpu().numpy(), exp_da, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(b.grad.cpu().numpy(), exp_db, rtol=1e-4, atol=1e-4)

    # Empty contraction (m == 0) on higher-rank non-contiguous operand
    empty_a = torch.empty((2, 0, 3), device=device, dtype=torch.float32).transpose(1, 2)
    empty_b = torch.empty((0, 4), device=device, dtype=torch.float32)
    empty_out = torch.matmul(empty_a, empty_b)
    assert tuple(empty_out.shape) == (2, 3, 4)
    np.testing.assert_array_equal(empty_out.cpu().numpy(), np.zeros((2, 3, 4), dtype=np.float32))

