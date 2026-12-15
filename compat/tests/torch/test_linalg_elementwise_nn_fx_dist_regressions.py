"""Regression tests for linalg, elementwise, reduction, shape, sparse, quasirandom,
NN, DataLoader, distribution, FX, compiler, autograd, CUDA, futures, and DTensor bugs
tracked in GitHub issues #18486-#18491.
"""

import json
import math
import os
import socket
import subprocess
import tempfile
import threading

import numpy as np
import pytest
import torch

from _helpers.child_process import DEFAULT_TIMEOUT, PYTHON, child_env


class _InitCheckMapDataset(torch.utils.data.Dataset):
    """Top-level map dataset verifying worker_init_fn runs in the worker before batch 0."""

    def __init__(self, n=4):
        self.n = n
        self.init_worker_id = -1

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        info = torch.utils.data.get_worker_info()
        wid = -1 if info is None else info.id
        return {
            "idx": idx,
            "init_wid": self.init_worker_id,
            "wid": wid,
            "pid": os.getpid(),
        }


class _RecordInitToFile:
    """Top-level picklable worker_init_fn recording each invocation to a shared file."""

    def __init__(self, log_path):
        self.log_path = log_path

    def __call__(self, worker_id):
        info = torch.utils.data.get_worker_info()
        if info is not None and hasattr(info.dataset, "init_worker_id"):
            info.dataset.init_worker_id = worker_id
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{worker_id},{os.getpid()}\n")


class _SlowInitWorker:
    def __init__(self, delay_sec):
        self.delay_sec = float(delay_sec)

    def __call__(self, worker_id):
        import time
        time.sleep(self.delay_sec)


class _SlowUnpickleDataset(torch.utils.data.Dataset):
    def __init__(self, delay_sec=5.0):
        self.delay_sec = float(delay_sec)

    def __getstate__(self):
        return {"delay_sec": self.delay_sec}

    def __setstate__(self, state):
        import time
        self.delay_sec = float(state["delay_sec"])
        time.sleep(self.delay_sec)

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return idx


class _ShardedRangeIterableDataset(torch.utils.data.IterableDataset):
    """Top-level IterableDataset sharded by worker_info.id."""

    def __init__(self, n=6):
        self.n = n
        self.init_worker_id = -1

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        if info is None:
            for i in range(self.n):
                yield {"val": i, "wid": -1, "init_wid": self.init_worker_id, "pid": os.getpid()}
            return
        for i in range(info.id, self.n, info.num_workers):
            yield {"val": i, "wid": info.id, "init_wid": self.init_worker_id, "pid": os.getpid()}


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    return request.param


def _skip_if_complex_cuda_unavailable(dev):
    if dev == "cuda":
        try:
            import cupy  # noqa: F401
        except ImportError:
            pytest.skip("CuPy not installed for CUDA complex numpy_code linalg ops")


# ---------------------------------------------------------------------------
# Issue #18486: Linalg complex, autograd, and placement mismatches
# ---------------------------------------------------------------------------


def test_cholesky_ex_complex_upper_conjugate(device):
    a = torch.tensor(
        [[4.0 + 0.0j, 1.0 + 2.0j], [1.0 - 2.0j, 5.0 + 0.0j]],
        dtype=torch.complex64,
        device=device,
    )
    u, info = torch.linalg.cholesky_ex(a, upper=True)
    assert int(info.item()) == 0
    reconstructed = u.mH @ u
    np.testing.assert_allclose(
        reconstructed.detach().cpu().numpy(),
        a.detach().cpu().numpy(),
        atol=1e-5,
        rtol=1e-5,
    )
    assert u[0, 1].imag.item() > 0


def test_cholesky_ex_batched_per_item_potrf_info_and_check_errors(device):
    from jittor.linalg import decompositions as _jt_decomp

    # Empty (0, 0) and batched (2, 0, 0) inputs must evaluate both L and info cleanly
    for empty_shape, info_shape in (((0, 0), ()), ((2, 0, 0), (2,))):
        empty_x = torch.empty(empty_shape, dtype=torch.float32, device=device)
        L_e, info_e = torch.linalg.cholesky_ex(empty_x, check_errors=False)
        assert tuple(L_e.shape) == empty_shape
        assert tuple(info_e.shape) == info_shape
        assert L_e.device.type == device and info_e.device.type == device
        np.testing.assert_array_equal(info_e.cpu().numpy(), np.zeros(info_shape, dtype=np.int32))
        _ = L_e.cpu().numpy()

    # First matrix is SPD (info=0), second fails on 2nd leading minor (info=2)
    batch = torch.tensor(
        [
            [[4.0, 2.0], [2.0, 2.0]],
            [[1.0, 2.0], [2.0, 1.0]],
        ],
        dtype=torch.float32,
        device=device,
    )
    before_cs = _jt_decomp._CUSOLVER_DISPATCH_COUNTS["cholesky_ex"]
    L, info = torch.linalg.cholesky_ex(batch, check_errors=False)
    if device == "cuda":
        assert _jt_decomp._CUSOLVER_DISPATCH_COUNTS["cholesky_ex"] > before_cs
    assert info.device.type == device
    assert info.cpu().tolist() == [0, 2]
    # Reading L must succeed without crashing lazily
    L_np = L.detach().cpu().numpy()
    assert L_np.shape == (2, 2, 2)
    np.testing.assert_allclose(L_np[0] @ L_np[0].T, batch[0].cpu().numpy(), atol=1e-5)

    with pytest.raises(RuntimeError):
        torch.linalg.cholesky_ex(batch, check_errors=True)


def test_cov_complex_hermitian_conjugate_and_weights(device):
    x = torch.tensor(
        [[1.0 + 2.0j, 3.0 - 1.0j], [2.0 - 1.0j, 0.0 + 4.0j]],
        dtype=torch.complex64,
        device=device,
    )
    c = torch.cov(x)
    x_np = x.detach().cpu().numpy()
    xc = x_np - x_np.mean(axis=1, keepdims=True)
    expected = (xc @ xc.conj().T) / (x_np.shape[1] - 1)
    np.testing.assert_allclose(c.detach().cpu().numpy(), expected, atol=1e-5, rtol=1e-5)

    # Weighted complex cov keeps weights/normalization factor real
    aw = torch.tensor([1.0, 3.0], dtype=torch.float32, device=device)
    cw = torch.cov(x, aweights=aw)
    w = np.array([1.0, 3.0], dtype=np.float32)
    avg = (x_np * w).sum(axis=1, keepdims=True) / w.sum()
    xcw = x_np - avg
    fact = w.sum() - (w * w).sum() / w.sum()
    expected_w = ((xcw * w) @ xcw.conj().T) / fact
    np.testing.assert_allclose(cw.detach().cpu().numpy(), expected_w, atol=1e-5, rtol=1e-5)

    # float64 weights [1e100, 1e100] with complex64 input must NOT overflow via float32 downcast
    aw64 = torch.tensor([1e100, 1e100], dtype=torch.float64, device=device)
    cw64 = torch.cov(x, aweights=aw64)
    assert cw64.dtype == torch.complex128
    cw64_np = cw64.detach().cpu().numpy()
    assert np.all(np.isfinite(cw64_np))
    np.testing.assert_allclose(cw64_np, expected, atol=1e-5, rtol=1e-5)


def test_eigvalsh_complex_backward_hermitian_gradient_both_uplo(device):
    _skip_if_complex_cuda_unavailable(device)
    weights = torch.tensor([1.0, 2.0], device=device)
    grads = {}
    for uplo in ("L", "U"):
        a = torch.tensor(
            [[2.0 + 0.0j, 1.0 + 3.0j], [1.0 - 3.0j, 4.0 + 0.0j]],
            dtype=torch.complex64,
            device=device,
            requires_grad=True,
        )
        w = torch.linalg.eigvalsh(a, UPLO=uplo)
        (w * weights).sum().backward()
        g = a.grad.detach().cpu().numpy()
        np.testing.assert_allclose(g, g.conj().T, atol=1e-5, rtol=1e-5)
        assert abs(g[0, 1]) > 0.1 and abs(g[1, 0]) > 0.1
        grads[uplo] = g
    np.testing.assert_allclose(grads["L"], grads["U"], atol=1e-5, rtol=1e-5)


def test_logdet_complex_matches_slogdet(device):
    _skip_if_complex_cuda_unavailable(device)
    a = torch.tensor(
        [[1.0 + 1.0j, 0.0j], [0.0j, 2.0 - 1.0j]],
        dtype=torch.complex64,
        device=device,
    )
    got = torch.logdet(a).detach().cpu().numpy()
    expected = np.log((1.0 + 1.0j) * (2.0 - 1.0j))
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_svd_complex_singular_values_are_real_and_accurate(device):
    from jittor.linalg import decompositions as _jt_decomp

    a = torch.tensor(
        [[1.0 + 1.0j, 2.0j], [0.0j, 3.0 - 1.0j]],
        dtype=torch.complex64,
        device=device,
    )
    expected_s = np.linalg.svd(a.cpu().numpy(), compute_uv=False)
    before_svd = _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"]
    u_linalg, s_linalg, vh_linalg = torch.linalg.svd(a)
    u_legacy, s_legacy, v_legacy = torch.svd(a)
    if device == "cuda":
        assert _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"] >= before_svd + 2
    assert s_linalg.dtype == torch.float32
    assert s_legacy.dtype == torch.float32
    np.testing.assert_allclose(s_linalg.cpu().numpy(), expected_s, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(s_legacy.cpu().numpy(), expected_s, atol=1e-4, rtol=1e-4)
    recon_linalg = (u_linalg @ torch.diag(s_linalg.to(u_linalg.dtype)) @ vh_linalg).cpu().numpy()
    recon_legacy = (u_legacy @ torch.diag(s_legacy.to(u_legacy.dtype)) @ v_legacy.mH).cpu().numpy()
    np.testing.assert_allclose(recon_linalg, a.cpu().numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(recon_legacy, a.cpu().numpy(), atol=1e-4, rtol=1e-4)

    a64 = a.to(torch.complex128)
    before_svd64 = _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"]
    u64, s64_linalg, vh64 = torch.linalg.svd(a64)
    _, s64_legacy, _ = torch.svd(a64)
    if device == "cuda":
        assert _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"] >= before_svd64 + 2
    assert s64_linalg.dtype == torch.float64
    assert s64_legacy.dtype == torch.float64
    np.testing.assert_allclose(s64_linalg.cpu().numpy(), expected_s, atol=1e-5, rtol=1e-5)
    recon64 = (u64 @ torch.diag(s64_linalg.to(u64.dtype)) @ vh64).cpu().numpy()
    np.testing.assert_allclose(recon64, a64.cpu().numpy(), atol=1e-5, rtol=1e-5)

    # Rectangular complex matrices (both m > n and m < n) verify on-device cuSOLVER reconstruction
    for rect_vals in (
        [[1.0 + 0.5j, -2.0j], [0.5 - 1.0j, 3.0 + 0.25j], [2.0j, -1.0 + 1.5j]],
        [[1.0 + 0.5j, -2.0j, 0.5 + 1.0j], [0.5 - 1.0j, 3.0 + 0.25j, -1.5j]],
    ):
        for cdt, tol in ((torch.complex64, 1e-4), (torch.complex128, 1e-5)):
            rect = torch.tensor(rect_vals, dtype=cdt, device=device)
            c_before = _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"]
            ur, sr, vhr = torch.linalg.svd(rect, full_matrices=False)
            if device == "cuda":
                assert _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"] > c_before
            recon_r = (ur @ torch.diag(sr.to(ur.dtype)) @ vhr).cpu().numpy()
            np.testing.assert_allclose(recon_r, rect.cpu().numpy(), atol=tol, rtol=tol)

            # full_matrices=True / torch.svd(some=False) on rectangular complex matrices
            m_r, n_r = rect.shape
            k_r = min(m_r, n_r)
            c_before_full = _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"]
            uf, sf, vhf = torch.linalg.svd(rect, full_matrices=True)
            if device == "cuda":
                assert _jt_decomp._CUSOLVER_DISPATCH_COUNTS["svd"] > c_before_full
            assert tuple(uf.shape) == (m_r, m_r)
            assert tuple(sf.shape) == (k_r,)
            assert tuple(vhf.shape) == (n_r, n_r)
            np.testing.assert_allclose(
                (uf @ uf.mH).cpu().numpy(), np.eye(m_r, dtype=rect.cpu().numpy().dtype), atol=tol, rtol=tol
            )
            np.testing.assert_allclose(
                (vhf @ vhf.mH).cpu().numpy(), np.eye(n_r, dtype=rect.cpu().numpy().dtype), atol=tol, rtol=tol
            )
            recon_f = (uf[:, :k_r] @ torch.diag(sf.to(uf.dtype)) @ vhf[:k_r, :]).cpu().numpy()
            np.testing.assert_allclose(recon_f, rect.cpu().numpy(), atol=tol, rtol=tol)

            u_leg, s_leg, v_leg = torch.svd(rect, some=False)
            assert tuple(u_leg.shape) == (m_r, m_r)
            assert tuple(s_leg.shape) == (k_r,)
            assert tuple(v_leg.shape) == (n_r, n_r)
            recon_leg = (u_leg[:, :k_r] @ torch.diag(s_leg.to(u_leg.dtype)) @ v_leg[:, :k_r].mH).cpu().numpy()
            np.testing.assert_allclose(recon_leg, rect.cpu().numpy(), atol=tol, rtol=tol)


def test_matrix_power_zero_device_values_and_autograd(device):
    a = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32, device=device, requires_grad=True)
    y = torch.linalg.matrix_power(a, 0)
    assert y.device.type == device
    assert y.requires_grad
    np.testing.assert_allclose(y.detach().cpu().numpy(), np.eye(2, dtype=np.float32))
    y.sum().backward()
    assert a.grad is not None
    np.testing.assert_allclose(a.grad.detach().cpu().numpy(), np.zeros((2, 2)))


def test_addmm_beta_zero_preserves_self_grad_values_and_validation(device):
    x = torch.tensor([[float("inf"), 1.0], [2.0, 3.0]], device=device, requires_grad=True)
    m1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, requires_grad=True)
    m2 = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device, requires_grad=True)
    y = torch.addmm(x, m1, m2, beta=0.0)
    assert torch.isfinite(y).all().item()
    expected_y = np.array([[19.0, 22.0], [43.0, 50.0]], dtype=np.float32)
    np.testing.assert_allclose(y.detach().cpu().numpy(), expected_y, atol=1e-5)
    y.sum().backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), np.zeros((2, 2)))
    np.testing.assert_allclose(m1.grad.detach().cpu().numpy(), np.array([[11.0, 15.0], [11.0, 15.0]]))
    np.testing.assert_allclose(m2.grad.detach().cpu().numpy(), np.array([[4.0, 4.0], [6.0, 6.0]]))

    # Sibling: mat1/mat2 do not require grad, only self does
    x2 = torch.ones((2, 2), device=device, requires_grad=True)
    y2 = torch.addmm(x2, torch.ones((2, 2), device=device), torch.ones((2, 2), device=device), beta=0.0)
    assert y2.requires_grad
    y2.sum().backward()
    assert x2.grad is not None
    np.testing.assert_allclose(x2.grad.detach().cpu().numpy(), np.zeros((2, 2)))

    # Validation still fires when beta=0
    with pytest.raises(RuntimeError):
        torch.addmm(torch.ones((3, 3), device=device), m1.detach(), m2.detach(), beta=0.0)


# ---------------------------------------------------------------------------
# Issue #18487: Elementwise, reduction, shape, sparse CSR, and SobolEngine
# ---------------------------------------------------------------------------


def test_fmax_fmin_scalar_broadcast_and_tie_gradient(device):
    s = torch.tensor(2.0, device=device)
    v = torch.tensor([1.0, float("nan"), 3.0], device=device)
    np.testing.assert_allclose(torch.fmax(s, v).cpu().numpy(), [2.0, 2.0, 3.0])
    np.testing.assert_allclose(torch.fmin(s, v).cpu().numpy(), [1.0, 2.0, 2.0])
    np.testing.assert_allclose(torch.fmax(v, s).cpu().numpy(), [2.0, 2.0, 3.0])
    np.testing.assert_allclose(torch.fmin(v, s).cpu().numpy(), [1.0, 2.0, 2.0])

    # Tie gradient goes to first operand
    a = torch.tensor([2.0, 2.0], device=device, requires_grad=True)
    b = torch.tensor([2.0, 2.0], device=device, requires_grad=True)
    torch.fmax(a, b).sum().backward()
    np.testing.assert_allclose(a.grad.detach().cpu().numpy(), [1.0, 1.0])
    np.testing.assert_allclose(b.grad.detach().cpu().numpy(), [0.0, 0.0])


def test_ndtri_boundary_and_second_order_gradient(device):
    x = torch.tensor([0.0, 1.0], device=device, requires_grad=True)
    y = torch.special.ndtri(x)
    y.sum().backward()
    g = x.grad.detach().cpu().numpy()
    assert np.all(np.isposinf(g))

    # Second-order gradient at p = 0.25: d2y/dp2 = y * 2*pi * exp(y^2)
    p = torch.tensor([0.25], dtype=torch.float64, device=device, requires_grad=True)
    yp = torch.special.ndtri(p)
    (g1,) = torch.autograd.grad(yp.sum(), p, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), p)
    yv = float(yp.detach().cpu().item())
    expected_g2 = yv * 2.0 * math.pi * math.exp(yv * yv)
    np.testing.assert_allclose(float(g2.detach().cpu().item()), expected_g2, rtol=1e-4, atol=1e-4)


def test_lerp_endpoint_precision_negative_weight_and_inplace(device):
    start = torch.tensor([float(2 ** 30)], dtype=torch.float32, device=device)
    end = torch.tensor([1.0], dtype=torch.float32, device=device)
    np.testing.assert_array_equal(torch.lerp(start, end, 1.0).cpu().numpy(), [1.0])
    np.testing.assert_array_equal(torch.lerp(start, end, torch.tensor([1.0], device=device)).cpu().numpy(), [1.0])
    np.testing.assert_array_equal(start.lerp(end, 1.0).cpu().numpy(), [1.0])
    buf = start.clone()
    buf.lerp_(end, 1.0)
    np.testing.assert_array_equal(buf.cpu().numpy(), [1.0])

    # Negative weight uses |w| < 0.5 selection
    s2 = torch.tensor([1.0], dtype=torch.float32, device=device)
    e2 = torch.tensor([3.0], dtype=torch.float32, device=device)
    np.testing.assert_allclose(torch.lerp(s2, e2, -0.25).cpu().numpy(), [0.5], atol=1e-6)
    np.testing.assert_allclose(torch.lerp(s2, e2, -1.0).cpu().numpy(), [-1.0], atol=1e-6)


def test_signbit_negative_zero_and_negative_nan(device):
    neg_nan = float(np.copysign(np.nan, -1.0))
    pos_nan = float(np.copysign(np.nan, 1.0))
    x = torch.tensor([-0.0, 0.0, -1.0, 1.0, neg_nan, pos_nan], dtype=torch.float32, device=device)
    assert torch.signbit(x).cpu().tolist() == [True, False, True, False, True, False]


def test_reciprocal_integer_promotes_to_default_float(device):
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        x = torch.tensor([2, 4], dtype=torch.int64, device=device)
        y = torch.reciprocal(x)
        assert y.dtype == torch.float64
        np.testing.assert_allclose(y.cpu().numpy(), [0.5, 0.25])
    finally:
        torch.set_default_dtype(prev)


def test_true_divide_inplace_rejects_integer_and_complex_narrowing(device):
    x = torch.tensor([4, 6], dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError):
        x.true_divide_(2)
    assert x.dtype == torch.int64
    assert x.cpu().tolist() == [4, 6]

    f = torch.tensor([4.0, 6.0], dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        f.true_divide_(torch.tensor([1.0 + 1.0j, 2.0], dtype=torch.complex64, device=device))


def test_diff_n_zero_clone_validation_and_negative_n(device):
    x = torch.tensor([1.0, 2.0, 3.0], device=device)
    p = torch.tensor([0.0], device=device)
    a = torch.tensor([4.0], device=device)
    y = torch.diff(x, n=0, prepend=p, append=a)
    assert y is not x
    np.testing.assert_allclose(y.cpu().numpy(), [1.0, 2.0, 3.0])
    y[0] = 99.0
    assert float(x[0].item()) == 1.0

    with pytest.raises(RuntimeError):
        torch.diff(x, n=0, prepend=torch.zeros((2, 2), device=device))
    with pytest.raises(RuntimeError):
        torch.diff(x, n=-1)
    with pytest.raises(TypeError):
        torch.diff(x, n=1.5)
    with pytest.raises(TypeError):
        torch.diff(x, dim=0.5)


def test_all_any_with_out_writes_in_place_and_validates_dtype(device):
    x = torch.tensor([[True, False], [True, True]], device=device)
    out_all = torch.empty((2,), dtype=torch.bool, device=device)
    ret_all = torch.all(x, dim=1, out=out_all)
    assert ret_all is out_all
    assert out_all.cpu().tolist() == [False, True]

    out_any = torch.empty((2,), dtype=torch.bool, device=device)
    ret_any = torch.any(x, dim=1, out=out_any)
    assert ret_any is out_any
    assert out_any.cpu().tolist() == [True, True]

    bad_out = torch.empty((2,), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.all(x, dim=1, out=bad_out)


def test_asarray_requires_grad_false_detaches(device):
    x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
    y1 = torch.asarray(x, requires_grad=False)
    y2 = torch.asarray(x, copy=False, requires_grad=False)
    assert not y1.requires_grad
    assert not y2.requires_grad
    assert x.requires_grad


def test_resize_channels_last_memory_format_and_repeat_preserves_data(device):
    x = torch.empty((0,), device=device)
    x.resize_((2, 3, 4, 5), memory_format=torch.channels_last)
    assert tuple(x.shape) == (2, 3, 4, 5)
    assert x.is_contiguous(memory_format=torch.channels_last)
    assert not x.is_contiguous()

    x2 = torch.arange(24, dtype=torch.float32, device=device)
    x2.resize_((1, 2, 3, 4), memory_format=torch.channels_last)
    assert tuple(x2.stride()) == (24, 1, 8, 2)
    assert x2.is_contiguous(memory_format=torch.channels_last)
    before = x2.cpu().numpy().copy()
    x2.resize_((1, 2, 3, 4), memory_format=torch.channels_last)
    np.testing.assert_array_equal(x2.cpu().numpy(), before)

    # 4-D first-time same-capacity resize_ preserves existing storage aliases, data_ptr, and bidirectional writes
    x4 = torch.zeros((2, 3, 2, 2), dtype=torch.float32, device=device)
    v4 = x4.view(-1)
    ptr4 = x4.data_ptr()
    assert ptr4 != 0 and v4.data_ptr() == ptr4
    x4.resize_((2, 3, 2, 2), memory_format=torch.channels_last)
    assert x4.is_contiguous(memory_format=torch.channels_last)
    assert tuple(x4.stride()) == (12, 1, 6, 3)
    assert x4.data_ptr() == ptr4 and v4.data_ptr() == ptr4
    assert int(x4.storage_offset()) == 0
    x4[0, 1, 0, 1] = 99.0  # linear offset 0*12 + 1*1 + 0*6 + 1*3 = 4
    assert float(v4[4].item()) == 99.0
    v4[5] = 77.0  # linear offset 5 -> (0, 2, 0, 1)
    assert float(x4[0, 2, 0, 1].item()) == 77.0

    # 5-D first-time same-capacity channels_last_3d resize_ preserves storage aliases & bidirectional writes
    x5 = torch.zeros((2, 3, 2, 2, 2), dtype=torch.float32, device=device)
    v5 = x5.view(-1)
    ptr5 = x5.data_ptr()
    assert ptr5 != 0 and v5.data_ptr() == ptr5
    x5.resize_((2, 3, 2, 2, 2), memory_format=torch.channels_last_3d)
    assert x5.is_contiguous(memory_format=torch.channels_last_3d)
    assert tuple(x5.stride()) == (24, 1, 12, 6, 3)
    assert x5.data_ptr() == ptr5 and v5.data_ptr() == ptr5
    x5[0, 1, 0, 0, 1] = 123.0  # linear offset 4
    assert float(v5[4].item()) == 123.0
    v5[5] = 456.0  # linear offset 5 -> (0, 2, 0, 0, 1)
    assert float(x5[0, 2, 0, 0, 1].item()) == 456.0

    # Offset view resize_ preserves storage offset and bidirectional aliasing with base
    base = torch.arange(30, dtype=torch.float32, device=device)
    xo = base[3:27].reshape(2, 3, 2, 2)
    vo = xo.view(-1)
    ptro = xo.data_ptr()
    xo.resize_((2, 3, 2, 2), memory_format=torch.channels_last)
    assert int(xo.storage_offset()) == 3
    assert xo.data_ptr() == ptro and vo.data_ptr() == ptro
    xo[0, 1, 0, 1] = -11.0
    assert float(vo[4].item()) == -11.0
    assert float(base[7].item()) == -11.0
    base[8] = -22.0
    assert float(xo[0, 2, 0, 1].item()) == -22.0

    # Detached offset slice expanding within the original physical allocation keeps storage aliasing
    base_det = torch.arange(32, dtype=torch.float32, device=device)
    x_det = base_det[3:11].detach()
    base_ptr = base_det.untyped_storage().data_ptr()
    x_det.resize_((1, 2, 2, 3), memory_format=torch.channels_last)
    assert x_det.is_contiguous(memory_format=torch.channels_last)
    assert int(x_det.storage_offset()) == 3
    assert x_det.untyped_storage().data_ptr() == base_ptr
    # channels_last shape (1, 2, 2, 3) has strides (12, 1, 6, 2)
    x_det[0, 1, 1, 2] = 321.0  # local offset 0 + 1 + 6 + 4 = 11 -> base_det[14]
    assert float(base_det[14].item()) == 321.0
    base_det[13] = 654.0  # local offset 10 -> (0, 0, 1, 2)
    assert float(x_det[0, 0, 1, 2].item()) == 654.0

    # Child view of a detached offset slice expanding within original physical allocation keeps aliasing
    base_c = torch.arange(32, dtype=torch.float32, device=device)
    root_c = base_c[3:11].detach()
    x_c = root_c[1:3]
    base_c_ptr = base_c.untyped_storage().data_ptr()
    x_c.resize_((1, 2, 2, 3), memory_format=torch.channels_last)
    assert x_c.is_contiguous(memory_format=torch.channels_last)
    assert int(x_c.storage_offset()) == 4
    assert x_c.untyped_storage().data_ptr() == base_c_ptr
    x_c[0, 1, 1, 2] = 777.0  # local offset 11 -> base_c[15]
    assert float(base_c[15].item()) == 777.0
    base_c[14] = 888.0  # local offset 10 -> (0, 0, 1, 2)
    assert float(x_c[0, 0, 1, 2].item()) == 888.0


def test_index_select_scalar_input(device):
    x = torch.tensor(5.0, device=device)
    idx1 = torch.tensor([0], dtype=torch.int64, device=device)
    y = torch.index_select(x, 0, idx1)
    assert tuple(y.shape) == ()
    assert float(y.item()) == 5.0
    idx2 = torch.tensor([0, 0], dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError):
        torch.index_select(x, 0, idx2)
    idx0 = torch.tensor([], dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError):
        torch.index_select(x, 0, idx0)


def test_sparse_csr_mm_and_int32_indices(device):
    # Matrix [[1, 0, 2], [0, 0, 0], [0, 3, 0]] (includes an empty row)
    crow = torch.tensor([0, 2, 2, 3], dtype=torch.int32, device=device)
    col = torch.tensor([0, 2, 1], dtype=torch.int32, device=device)
    vals = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device, requires_grad=True)
    sp = torch.sparse_csr_tensor(crow, col, vals, size=(3, 3), device=device)
    assert sp.crow_indices().dtype == torch.int32
    assert sp.col_indices().dtype == torch.int32

    dense = torch.arange(6, dtype=torch.float32, device=device).reshape(3, 2).detach().requires_grad_(True)
    got = torch.sparse.mm(sp, dense)
    # Independent manual reference:
    # row 0: 1*[0,1] + 2*[4,5] = [8, 11]
    # row 1: [0, 0]
    # row 2: 3*[2,3] = [6, 9]
    expected = np.array([[8.0, 11.0], [0.0, 0.0], [6.0, 9.0]], dtype=np.float32)
    np.testing.assert_allclose(got.detach().cpu().numpy(), expected, atol=1e-5, rtol=1e-5)

    # Backward through CSR sparse.mm wrt values and dense
    got.sum().backward()
    assert vals.grad is not None and dense.grad is not None
    # d(sum(A @ B))/dA_ij = sum_k B_jk -> (0,0): 0+1=1, (0,2): 4+5=9, (2,1): 2+3=5
    np.testing.assert_allclose(vals.grad.detach().cpu().numpy(), [1.0, 9.0, 5.0], atol=1e-5)
    # d(sum(A @ B))/dB_jk = sum_i A_ij -> col0=1, col1=3, col2=2
    np.testing.assert_allclose(
        dense.grad.detach().cpu().numpy(),
        [[1.0, 1.0], [3.0, 3.0], [2.0, 2.0]],
        atol=1e-5,
    )

    # Empty CSR matrices (0 rows and 0 cols)
    sp_empty_rows = torch.sparse_csr_tensor(
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([], dtype=torch.int32, device=device),
        torch.tensor([], dtype=torch.float32, device=device),
        size=(0, 3),
        device=device,
    )
    assert tuple(sp_empty_rows.to_dense().shape) == (0, 3)
    assert tuple(torch.sparse.mm(sp_empty_rows, dense.detach()).shape) == (0, 2)

    sp_empty_cols = torch.sparse_csr_tensor(
        torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        torch.tensor([], dtype=torch.int32, device=device),
        torch.tensor([], dtype=torch.float32, device=device),
        size=(2, 0),
        device=device,
    )
    assert tuple(sp_empty_cols.to_dense().shape) == (2, 0)
    assert tuple(torch.sparse.mm(sp_empty_cols, torch.empty((0, 2), device=device)).shape) == (2, 2)


def test_sobol_engine_40_dims_first_rows_match_joe_kuo():
    eng = torch.quasirandom.SobolEngine(40, scramble=False)
    pts = eng.draw(8).cpu().numpy()
    np.testing.assert_allclose(pts[0], np.zeros(40))
    np.testing.assert_allclose(pts[1], np.full(40, 0.5))
    assert abs(float(pts[2, 32]) - 0.25) < 1e-6
    assert abs(float(pts[5, 32]) - 0.375) < 1e-6
    assert abs(float(pts[7, 39]) - 0.125) < 1e-6
    assert abs(float(pts[5, 28]) - 0.625) < 1e-6


# ---------------------------------------------------------------------------
# Issue #18488: NN layer and parallel edge cases
# ---------------------------------------------------------------------------


def test_fractional_max_pool2d_singleton_output_uses_last_window(device):
    x = torch.arange(16, dtype=torch.float32, device=device).reshape(1, 1, 4, 4)
    samples = torch.tensor([[[0.1, 0.2]]], dtype=torch.float32, device=device)
    pool = torch.nn.FractionalMaxPool2d(
        kernel_size=2, output_size=(1, 1), return_indices=True, _random_samples=samples
    )
    out, idx = pool(x)
    assert float(out.item()) == 15.0
    assert int(idx.item()) == 15


def test_dropout_p1_preserves_autograd_graph(device):
    for fn, shape in [
        (torch.nn.functional.dropout1d, (2, 3, 4)),
        (torch.nn.functional.dropout3d, (1, 2, 2, 2, 2)),
        (torch.nn.functional.alpha_dropout, (2, 3)),
    ]:
        x = torch.ones(shape, device=device, requires_grad=True)
        y = fn(x, p=1.0, training=True)
        assert y.requires_grad
        y.sum().backward()
        assert x.grad is not None
        np.testing.assert_allclose(x.grad.detach().cpu().numpy(), np.zeros(shape))


def test_cross_map_lrn2d_rolling_window_backward_and_inf(device):
    x = torch.tensor(
        [[[[1.0]], [[2.0]], [[3.0]], [[4.0]], [[5.0]]]],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    y = torch.nn.CrossMapLRN2d(size=3, alpha=1.0, beta=1.0, k=1.0)(x)
    sums = np.array([5.0, 14.0, 30.0, 51.0, 42.0], dtype=np.float32)
    expected = np.arange(1, 6, dtype=np.float32) / (1.0 + sums / 3.0)
    np.testing.assert_allclose(y.reshape(-1).detach().cpu().numpy(), expected, atol=1e-5, rtol=1e-5)

    # PyTorch explicit backward for loss = y[0, 3, 0, 0] gives 0 gradient on channel 0
    y[0, 3, 0, 0].backward()
    assert x.grad is not None
    assert abs(float(x.grad[0, 0, 0, 0].item())) == 0.0

    # inf in channel 0 should not create NaN via 0 * inf in channels <= pre_pad
    x_inf = torch.tensor([float("inf"), 1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device).reshape(1, 5, 1, 1)
    y_inf = torch.nn.CrossMapLRN2d(size=3, alpha=1.0, beta=1.0, k=1.0)(x_inf)
    assert not torch.isnan(y_inf[0, 1, 0, 0]).item()

    # Exact rolling add -> write grad -> subtract counterexample:
    # 6 all-1 channels, size=3, alpha=beta=k=1, upstream grad [1e20, 0, 0, 1, 0, 0]
    # Cumsum suffers float32 cancellation (~0.428571); PyTorch rolling yields 15/49 (~0.306122).
    x6 = torch.ones((1, 6, 1, 1), dtype=torch.float32, device=device, requires_grad=True)
    y6 = torch.nn.CrossMapLRN2d(size=3, alpha=1.0, beta=1.0, k=1.0)(x6)
    g_out = torch.tensor([1e20, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device).reshape(1, 6, 1, 1)
    y6.backward(g_out)
    assert abs(float(x6.grad[0, 3, 0, 0].item()) - (15.0 / 49.0)) < 1e-5


def test_replication_pad1d_negative_crop_and_validation(device):
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(1, 1, 6)
    y = torch.nn.ReplicationPad1d((-1, -2))(x)
    np.testing.assert_allclose(y.reshape(-1).cpu().numpy(), [1.0, 2.0, 3.0])

    y_mix = torch.nn.ReplicationPad1d((-2, 2))(x)
    np.testing.assert_allclose(y_mix.reshape(-1).cpu().numpy(), [2.0, 3.0, 4.0, 5.0, 5.0, 5.0])

    with pytest.raises(RuntimeError):
        torch.nn.ReplicationPad1d((-3, -3))(x)


def test_transformer_generate_square_subsequent_mask(device):
    m = torch.nn.Transformer.generate_square_subsequent_mask(3, device=device, dtype=torch.float64)
    assert m.dtype == torch.float64
    assert m.device.type == device
    arr = m.cpu().numpy()
    assert arr[0, 0] == 0.0 and arr[2, 1] == 0.0
    assert np.isneginf(arr[0, 1]) and np.isneginf(arr[0, 2]) and np.isneginf(arr[1, 2])


def test_parallel_scatter_kwargs_asymmetric():
    from torch.nn.parallel.scatter_gather import scatter_kwargs

    # Pure-Python values work on CPU-only environments too
    inputs, kwargs = scatter_kwargs(None, {"tag": "a"}, [0])
    assert isinstance(inputs, tuple) and len(inputs) == 1 and inputs[0] == ()
    assert isinstance(kwargs, tuple) and len(kwargs) == 1 and kwargs[0] == {"tag": "a"}

    inputs2, kwargs2 = scatter_kwargs(("tag",), None, [0])
    assert isinstance(inputs2, tuple) and len(inputs2) == 1 and inputs2[0] == ("tag",)
    assert isinstance(kwargs2, tuple) and len(kwargs2) == 1 and kwargs2[0] == {}

    if torch.cuda.is_available():
        s_in, s_kw = scatter_kwargs(None, {"a": torch.arange(4)}, [0])
        assert len(s_in) == 1 and s_in == ((),)
        assert s_kw[0]["a"].device.index == 0
        assert s_kw[0]["a"].cpu().tolist() == [0, 1, 2, 3]
        if torch.cuda.device_count() >= 2:
            t_in, t_kw = scatter_kwargs(None, {"a": torch.arange(4)}, [0, 1])
            assert len(t_in) == 2 and t_in == ((), ())
            assert len(t_kw) == 2 and t_kw[0]["a"].device.index == 0 and t_kw[1]["a"].device.index == 1
            assert t_kw[0]["a"].cpu().tolist() == [0, 1]
            assert t_kw[1]["a"].cpu().tolist() == [2, 3]


# ---------------------------------------------------------------------------
# Issue #18489: DataLoader, RandomSampler, default_collate, distributions
# ---------------------------------------------------------------------------


def test_random_sampler_no_replacement_num_samples_gt_len():
    sampler = torch.utils.data.RandomSampler(list(range(3)), replacement=False, num_samples=7)
    indices = list(sampler)
    assert len(indices) == 7
    assert sorted(indices[:3]) == [0, 1, 2]
    assert sorted(indices[3:6]) == [0, 1, 2]
    assert indices[6] in (0, 1, 2)

    # Lazy consumption should not exhaust generator up-front
    g = torch.Generator().manual_seed(123)
    sampler_g = torch.utils.data.RandomSampler(
        list(range(3)), replacement=False, num_samples=7, generator=g
    )
    it = iter(sampler_g)
    first = next(it)
    assert first in (0, 1, 2)
    rest = list(it)
    assert len(rest) == 6

    # replacement=True draws in chunks of 32 matching PyTorch RandomSampler
    g_rep = torch.Generator().manual_seed(42)
    g_ref = torch.Generator().manual_seed(42)
    sampler_rep = torch.utils.data.RandomSampler(
        list(range(10)), replacement=True, num_samples=100, generator=g_rep
    )
    it_rep = iter(sampler_rep)
    first_rep = next(it_rep)
    ref_chunk = torch.randint(0, 10, (32,), dtype=torch.int64, generator=g_ref).tolist()
    assert first_rep == ref_chunk[0]
    assert torch.equal(g_rep.get_state(), g_ref.get_state())


def test_default_collate_custom_map_and_ragged_error():
    from torch.utils.data._utils.collate import default_collate, default_collate_fn_map

    class CustomItem:
        def __init__(self, v):
            self.v = v

    default_collate_fn_map[CustomItem] = lambda batch, *, collate_fn_map: sum(x.v for x in batch)
    try:
        assert default_collate([CustomItem(2), CustomItem(5)]) == 7
    finally:
        default_collate_fn_map.pop(CustomItem, None)

    with pytest.raises(RuntimeError, match="equal size"):
        default_collate([[1, 2], [3]])


def test_dataloader_worker_info_present_on_first_batch():
    from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

    class MapSource(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            w = get_worker_info()
            return -1 if w is None else w.id

    loader = DataLoader(MapSource(), batch_size=None, num_workers=1, multiprocessing_context="fork")
    assert next(iter(loader)) == 0

    class IterSource(IterableDataset):
        def __iter__(self):
            w = get_worker_info()
            wid = -1 if w is None else w.id
            yield wid
            yield wid

    iter_loader = DataLoader(IterSource(), batch_size=None, num_workers=1)
    assert list(iter_loader) == [0, 0]

    # Map dataset with worker_init_fn: first batch AND init execute in worker processes,
    # and worker_init_fn runs once per worker (2 times total, never in main process).
    main_pid = os.getpid()
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        log_path = tf.name
    try:
        map_loader = DataLoader(
            _InitCheckMapDataset(4),
            batch_size=2,
            num_workers=2,
            worker_init_fn=_RecordInitToFile(log_path),
        )
        batches = list(map_loader)
        assert len(batches) == 2
        for b in batches:
            assert all(int(p) != main_pid for p in b["pid"].tolist())
            assert b["init_wid"].tolist() == b["wid"].tolist()
            assert all(int(w) in (0, 1) for w in b["wid"].tolist())
        with open(log_path, "r", encoding="utf-8") as fh:
            entries = [ln.strip().split(",") for ln in fh if ln.strip()]
        assert len(entries) == 2
        assert {int(wid) for wid, _ in entries} == {0, 1}
        assert all(int(pid) != main_pid for _, pid in entries)
    finally:
        if os.path.exists(log_path):
            os.unlink(log_path)

    # 2-worker sharded IterableDataset returns ALL 6 samples (not just [0, 2, 4])
    with tempfile.NamedTemporaryFile(delete=False) as tf2:
        log_path2 = tf2.name
    try:
        sharded_loader = DataLoader(
            _ShardedRangeIterableDataset(6),
            batch_size=1,
            num_workers=2,
            worker_init_fn=_RecordInitToFile(log_path2),
        )
        seen_vals = []
        seen_wids = set()
        for b in sharded_loader:
            seen_vals.extend(int(v) for v in b["val"].tolist())
            seen_wids.update(int(w) for w in b["wid"].tolist())
            assert b["init_wid"].tolist() == b["wid"].tolist()
            assert all(int(p) != main_pid for p in b["pid"].tolist())
        assert sorted(seen_vals) == [0, 1, 2, 3, 4, 5]
        assert seen_wids == {0, 1}
        with open(log_path2, "r", encoding="utf-8") as fh:
            entries2 = [ln.strip().split(",") for ln in fh if ln.strip()]
        assert len(entries2) == 2
        assert {int(wid) for wid, _ in entries2} == {0, 1}
    finally:
        if os.path.exists(log_path2):
            os.unlink(log_path2)

    # Fork/fallback path must run worker_init_fn EXACTLY ONCE and reuse initialized state across batches
    class StatefulFallbackDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.offset = 0

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return idx + self.offset

    init_calls = []

    def fallback_init(wid):
        info = torch.utils.data.get_worker_info()
        init_calls.append(wid)
        info.dataset.offset = 100

    fb_loader = DataLoader(
        StatefulFallbackDataset(),
        batch_size=1,
        num_workers=1,
        multiprocessing_context="fork",
        worker_init_fn=fallback_init,
    )
    fb_batches = [int(b.item()) for b in fb_loader]
    assert init_calls == [0]
    assert fb_batches == [100, 101]

    # Plain list [1, 2] with fork context also invokes worker_init_fn once
    plain_init_calls = []
    plain_loader = DataLoader(
        [1, 2],
        batch_size=1,
        num_workers=1,
        multiprocessing_context="fork",
        worker_init_fn=lambda wid: plain_init_calls.append(wid),
    )
    assert [int(b.item()) for b in plain_loader] == [1, 2]
    assert plain_init_calls == [0]

    # Worker init stall must honor DataLoader.timeout instead of hanging forever
    import time as _time_dl
    t_init = _time_dl.monotonic()
    stalled_loader = DataLoader(
        _InitCheckMapDataset(4),
        batch_size=2,
        num_workers=1,
        timeout=3.5,
        worker_init_fn=_SlowInitWorker(12.0),
    )
    with pytest.raises(RuntimeError, match="timed out"):
        next(iter(stalled_loader))
    assert (_time_dl.monotonic() - t_init) < 10.0

    # Worker __setstate__ stall during unpickling must also honor DataLoader.timeout promptly (not 60s)
    t0 = _time_dl.monotonic()
    stalled_unpickle_loader = DataLoader(
        _SlowUnpickleDataset(delay_sec=12.0),
        batch_size=2,
        num_workers=1,
        timeout=3.5,
    )
    with pytest.raises(RuntimeError, match="timed out"):
        next(iter(stalled_unpickle_loader))
    assert (_time_dl.monotonic() - t0) < 10.0

    # Worker blocking during import BEFORE sending 'booted' must also honor DataLoader.timeout
    import sys as _sys_boot
    with tempfile.TemporaryDirectory() as _boot_tmp:
        with open(os.path.join(_boot_tmp, "sitecustomize.py"), "w", encoding="utf-8") as _sf:
            _sf.write("import os, time\nif os.environ.get('JT_TEST_BLOCK_WORKER_BOOT'):\n    time.sleep(5.0)\n")
        _sys_boot.path.insert(0, _boot_tmp)
        os.environ["JT_TEST_BLOCK_WORKER_BOOT"] = "1"
        try:
            t_boot = _time_dl.monotonic()
            stalled_boot_loader = DataLoader(
                _InitCheckMapDataset(4),
                batch_size=2,
                num_workers=1,
                timeout=0.3,
            )
            with pytest.raises(RuntimeError, match="timed out"):
                next(iter(stalled_boot_loader))
            assert (_time_dl.monotonic() - t_boot) < 10.0
        finally:
            os.environ.pop("JT_TEST_BLOCK_WORKER_BOOT", None)
            if _boot_tmp in _sys_boot.path:
                _sys_boot.path.remove(_boot_tmp)

    # references_main_module detects both __main__ and multiprocessing spawn's __mp_main__
    import sys as _sys_dl
    import types as _types_dl
    from jittor.compat.torch._dataloader_ipc import HAS_CLOUDPICKLE, references_main_module
    if not HAS_CLOUDPICKLE:
        prev_mp_main = _sys_dl.modules.get("__mp_main__")
        mp_mod = _types_dl.ModuleType("__mp_main__")
        _MpMainSyntheticDataset = type(
            "_MpMainSyntheticDataset", (), {"__module__": "__mp_main__"}
        )
        mp_mod._MpMainSyntheticDataset = _MpMainSyntheticDataset
        _sys_dl.modules["__mp_main__"] = mp_mod
        try:
            assert references_main_module(_MpMainSyntheticDataset()) is True
        finally:
            if prev_mp_main is None:
                _sys_dl.modules.pop("__mp_main__", None)
            else:
                _sys_dl.modules["__mp_main__"] = prev_mp_main

    # Dataset defined in __main__ works cleanly with num_workers > 0 even without cloudpickle
    main_script = """
import torch
from torch.utils.data import DataLoader, Dataset

class MainScriptDataset(Dataset):
    def __len__(self):
        return 4
    def __getitem__(self, idx):
        return idx * 10

loader = DataLoader(MainScriptDataset(), batch_size=2, num_workers=2)
out = [b.tolist() for b in loader]
assert out == [[0, 10], [20, 30]], out
print("MAIN_OK")
"""
    res = subprocess.run(
        [PYTHON, "-c", main_script],
        env=child_env(extra={"JITTOR_TORCH_SHIM": "1"}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"__main__ dataset failed: {res.stderr}"
    assert "MAIN_OK" in res.stdout


def test_continuous_bernoulli_rsample_in_unit_interval(device):
    probs = torch.full((32,), 0.9, dtype=torch.float32, device=device)
    samples = torch.distributions.ContinuousBernoulli(probs=probs).rsample()
    arr = samples.detach().cpu().numpy()
    assert np.all(arr >= 0.0) and np.all(arr <= 1.0)


def test_von_mises_variance_large_concentration_finite(device):
    k = torch.tensor([100.0, 200.0], dtype=torch.float32, device=device)
    var = torch.distributions.VonMises(torch.zeros_like(k), k).variance
    arr = var.detach().cpu().numpy()
    assert np.all(np.isfinite(arr))
    np.testing.assert_allclose(arr, [0.00501256, 0.00250313], atol=1e-4, rtol=1e-3)


def test_multinomial_log_prob_extreme_logits_and_zero_count_grad(device):
    logits = torch.tensor([0.0, -60.0], dtype=torch.float32, device=device)
    counts = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)
    lp = torch.distributions.Multinomial(total_count=1, logits=logits).log_prob(counts)
    assert abs(float(lp.item()) - (-60.0)) < 1e-4

    # Zero count with -inf logit (both via probs=[0,1] and direct logits=[-inf, 0.0])
    probs = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)
    v = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device, requires_grad=True)
    lp2 = torch.distributions.Multinomial(total_count=1, probs=probs).log_prob(v)
    lp2.backward()
    assert torch.isfinite(v.grad).all().item()

    direct_logits = torch.tensor([float("-inf"), 0.0], dtype=torch.float32, device=device)
    v_direct = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device, requires_grad=True)
    lp3 = torch.distributions.Multinomial(total_count=1, logits=direct_logits).log_prob(v_direct)
    lp3.backward()
    assert torch.isfinite(v_direct.grad).all().item()


# ---------------------------------------------------------------------------
# Issue #18490: FX GraphModule/Tracer, compiler dtype promotion, autograd
# ---------------------------------------------------------------------------


def test_fx_graph_module_dict_output_and_param_shapes_constant():
    from torch.fx import Graph, GraphModule, Tracer

    graph = Graph()
    x = graph.placeholder("x")
    graph.output({"value": x, "nested": {"k": x}})
    gm = GraphModule(torch.nn.Module(), graph)
    assert gm(7) == {"value": 7, "nested": {"k": 7}}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            if self.weight.shape[0] == 2:
                return x + 1
            return x

    model = Model()
    traced = Tracer(param_shapes_constant=True).trace(model)
    assert GraphModule(model, traced)(2) == 3


def test_prims_elementwise_dtypes_complex_to_float(device):
    from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes

    x64 = torch.tensor([1 + 2j], dtype=torch.complex64, device=device)
    comp, res = elementwise_dtypes(x64, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT)
    assert comp == torch.complex64 and res == torch.float32

    x128 = torch.tensor([1 + 2j], dtype=torch.complex128, device=device)
    comp128, res128 = elementwise_dtypes(x128, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT)
    assert comp128 == torch.complex128 and res128 == torch.float64

    x16 = torch.tensor([1.0], dtype=torch.float16, device=device)
    comp16, res16 = elementwise_dtypes(x16, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.COMPLEX_TO_FLOAT)
    assert comp16 == torch.float32 and res16 == torch.float16


def test_autograd_set_grad_enabled_bare_context_generator_and_thread_local():
    prev = torch.is_grad_enabled()
    try:
        torch.autograd.set_grad_enabled(False)
        assert not torch.is_grad_enabled()
        a_main = torch.tensor([2.0, 3.0], requires_grad=True)
        assert not (a_main * 2.0).requires_grad

        # Child thread has its own native C++ no_grad TLS: tensor ops build grad graph
        # concurrently while main thread holds set_grad_enabled(False).
        seen = {}
        err = []

        def worker():
            try:
                seen["init_flag"] = torch.is_grad_enabled()
                x = torch.tensor([1.0, 2.0], requires_grad=True)
                y = x * 3.0
                seen["y_req_grad"] = bool(y.requires_grad)
                y.sum().backward()
                seen["x_grad"] = x.grad.detach().cpu().tolist()
                torch.autograd.set_grad_enabled(False)
                seen["after_disable_flag"] = torch.is_grad_enabled()
                seen["after_disable_req_grad"] = bool((x * 3.0).requires_grad)
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert not err, f"worker raised: {err[0]!r}"
        assert seen["init_flag"] is True
        assert seen["y_req_grad"] is True
        assert seen["x_grad"] == [3.0, 3.0]
        assert seen["after_disable_flag"] is False
        assert seen["after_disable_req_grad"] is False

        # Main thread was unaffected by child thread and still has grad disabled
        assert not torch.is_grad_enabled()
        assert not (a_main * 2.0).requires_grad

        torch.autograd.set_grad_enabled(True)
        assert torch.is_grad_enabled()
        assert (a_main * 2.0).requires_grad

        with torch.autograd.set_grad_enabled(False):
            assert not torch.is_grad_enabled()
        assert torch.is_grad_enabled()

        @torch.set_grad_enabled(False)
        def gen():
            yield torch.is_grad_enabled()
            yield torch.is_grad_enabled()

        assert torch.is_grad_enabled()
        assert list(gen()) == [False, False]
        assert torch.is_grad_enabled()
    finally:
        torch.autograd.set_grad_enabled(prev)


# ---------------------------------------------------------------------------
# Issue #18491: CUDA Stream/Event, futures.collect_all, DTensor
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_stream_record_event_returns_event():
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    assert s1.cuda_stream != 0 and s2.cuda_stream != 0 and s1.cuda_stream != s2.cuda_stream

    ev = s1.record_event()
    assert isinstance(ev, torch.cuda.Event)
    assert ev.cuda_event != 0

    # Native CUDA Event record on specific stream, cross-stream wait_event, and elapsed_time
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(s1)
    assert start.cuda_event != 0
    s2.wait_event(start)
    x = torch.randn((256, 256), device="cuda")
    _ = (x @ x).sum()
    end.record(s1)
    end.synchronize()
    assert end.query() is True
    assert start.elapsed_time(end) >= 0.0
    s2.synchronize()


def test_cuda_stream_context_restores_both_source_and_target_streams(monkeypatch):
    from jittor.compat.torch.installers.cuda import api as cuda_api

    state = {"dev": 0}
    monkeypatch.setattr(cuda_api, "current_device", lambda: state["dev"])

    def fake_set_device(idx):
        state["dev"] = int(idx)

    monkeypatch.setattr(cuda_api, "set_device", fake_set_device)
    monkeypatch.setattr(cuda_api, "_cuda_device_index", lambda d=None: state["dev"] if d is None else int(d if isinstance(d, int) else d.index))

    s0_orig = cuda_api._Stream(device=0, _is_default=True)
    s0_mutated = cuda_api._Stream(device=0, _is_default=True)
    s1_orig = cuda_api._Stream(device=1, _is_default=True)
    s1_new = cuda_api._Stream(device=1, _is_default=True)

    stream_map = cuda_api._thread_stream_map()
    saved_map = dict(stream_map)
    try:
        stream_map[0] = s0_orig
        stream_map[1] = s1_orig
        with cuda_api._StreamContext(s1_new):
            assert state["dev"] == 1
            assert cuda_api._current_stream(1) is s1_new
            # Mutate device 0's stream inside device 1's stream context
            cuda_api._set_stream(s0_mutated)
            assert cuda_api._current_stream(0) is s0_mutated
        # Exit must restore BOTH device 0 (source) and device 1 (target) streams and device 0
        assert state["dev"] == 0
        assert cuda_api._current_stream(0) is s0_orig
        assert cuda_api._current_stream(1) is s1_orig
    finally:
        stream_map.clear()
        stream_map.update(saved_map)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 CUDA devices",
)
def test_cuda_set_stream_and_per_device_stream_isolation():
    import jittor as jt

    orig = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        # Stream(device="cuda") must pin concrete ordinal 0 at construction so switching to GPU 1
        # later still records events on GPU 0 (not GPU 1!).
        s0_implicit = torch.cuda.Stream(device="cuda")
        assert s0_implicit.device == torch.device("cuda", 0)
        torch.cuda.set_device(1)
        ev_implicit = s0_implicit.record_event()
        assert ev_implicit._device_index == 0
        ev_implicit.synchronize()

        torch.cuda.set_device(0)
        s0 = torch.cuda.Stream(device=0)
        s0_b = torch.cuda.Stream(device=0)
        s1 = torch.cuda.Stream(device=1)
        torch.cuda.set_stream(s0)
        torch.cuda.set_stream(s1)
        assert torch.cuda.current_device() == 1
        assert torch.cuda.current_stream(1) is s1
        assert torch.cuda.current_stream(0) is s0
        assert int(jt.core._cuda_user_stream_get_current(0)) == int(s0.cuda_stream)
        assert int(jt.core._cuda_user_stream_get_current(1)) == int(s1.cuda_stream)

        # Native stream event ordering with real tensor reads/writes on GPU 0 and across GPU 0 -> GPU 1
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream(0))
        torch.cuda.set_stream(torch.cuda.default_stream(1))
        torch.cuda.set_device(0)
        x0 = torch.arange(64, dtype=torch.float32, device="cuda:0").reshape(8, 8)
        with torch.cuda.stream(s0):
            assert int(jt.core._cuda_user_stream_get_current(0)) == int(s0.cuda_stream)
            y0 = (x0 @ x0) * 0.25 + 1.0
            ev0 = s0.record_event()
        assert int(jt.core._cuda_user_stream_get_current(0)) == 0
        with torch.cuda.stream(s0_b):
            assert int(jt.core._cuda_user_stream_get_current(0)) == int(s0_b.cuda_stream)
            s0_b.wait_event(ev0)
            z0 = y0 * 2.0 + 3.0
            # Materialized same-device copy_ must also respect active user stream & wait_event
            z0_copy = torch.empty_like(z0)
            z0_copy.copy_(z0)
            ev0_b = s0_b.record_event()
        assert int(jt.core._cuda_user_stream_get_current(0)) == 0
        with torch.cuda.stream(s1):
            assert int(jt.core._cuda_user_stream_get_current(1)) == int(s1.cuda_stream)
            s1.wait_event(ev0_b)
            w1 = z0_copy.to("cuda:1") - 1.0
            ev1 = s1.record_event()
        assert int(jt.core._cuda_user_stream_get_current(1)) == 0
        assert torch.cuda.current_device() == 0
        ev1.synchronize()
        expected = ((x0.cpu().numpy() @ x0.cpu().numpy()) * 0.25 + 1.0) * 2.0 + 2.0
        np.testing.assert_allclose(w1.cpu().numpy(), expected, atol=1e-3, rtol=1e-4)
    finally:
        torch.cuda.set_stream(torch.cuda.default_stream(0))
        torch.cuda.set_stream(torch.cuda.default_stream(1))
        torch.cuda.set_device(orig)


def test_futures_collect_all_fails_fast_without_callback_deadlock():
    """Historical Node ID retained; approved aggregate contract waits for all inputs.

    Native callback-origin errors may settle early. That compatibility difference
    is recorded separately; this test does not claim Native equivalence there.
    """
    from torch.futures import Future, collect_all

    def fail(_):
        raise RuntimeError("callback failed")

    source = Future()
    pending = Future()
    failed = source.then(fail)
    combined = collect_all([failed, pending])
    cb_ran = []
    callback_future = Future()

    def on_combined(_):
        assert failed.done() and pending.done()
        assert combined.done()
        with pytest.raises(RuntimeError, match="callback failed"):
            combined.wait()
        cb_ran.append(True)
        callback_future.set_result("callback completed")

    combined.add_done_callback(on_combined)
    source.set_result(None)
    assert failed.done()
    assert not pending.done()
    assert not combined.done()
    assert cb_ran == []
    assert not callback_future.done()
    pending.set_result(None)
    assert pending.done()
    assert combined.done()
    assert cb_ran == [True]
    assert callback_future.wait() == "callback completed"
    with pytest.raises(RuntimeError, match="callback failed"):
        combined.wait()


def test_dtensor_replicate_does_not_mutate_input():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        x = torch.ones(2)
        mesh = init_device_mesh("cpu", (1,))
        result = distribute_tensor(x, mesh, [Replicate()], src_data_rank=None)
        assert result is not x
        assert isinstance(result, DTensor)
        assert not isinstance(x, DTensor)
    finally:
        dist.destroy_process_group()


def test_dtensor_strided_shard_and_replicate_src_rank_two_ranks():
    script = """
import json
import jittor as jt
jt.flags.use_cuda = 0
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

dist.init_process_group("gloo")
try:
    rank = dist.get_rank()
    mesh = init_device_mesh("cpu", (2,))
    res4 = distribute_tensor(
        torch.arange(4), mesh, [_StridedShard(0, split_factor=2)], src_data_rank=None
    )
    rep4 = res4.redistribute(placements=[Replicate()])
    # DTensor.from_local(..., shape=None) infers uniform global shape and unshuffles strided shards
    local_inferred = torch.tensor([0, 2] if rank == 0 else [1, 3])
    dt_inferred = DTensor.from_local(
        local_inferred, mesh, [_StridedShard(0, split_factor=2)], shape=None
    )
    inferred_size_before = list(dt_inferred.size())
    rep_inferred = dt_inferred.redistribute(placements=[Replicate()])
    # Uneven shards with shape=None must reject BEFORE mutating placement
    uneven_local = torch.tensor([0, 1, 2] if rank == 0 else [3, 4])
    dt_uneven = DTensor.from_local(
        uneven_local, mesh, [_StridedShard(0, split_factor=2)], shape=None
    )
    uneven_rejected = False
    try:
        dt_uneven.redistribute(placements=[Replicate()])
    except ValueError:
        uneven_rejected = isinstance(dt_uneven.placements[0], _StridedShard)
    # Mismatched non-sharded axis across ranks ((2, 2) vs (2, 3) for global (4, 2))
    # must raise ValueError cleanly on BOTH ranks without deadlocking in all_gather
    mismatch_local = torch.zeros((2, 2) if rank == 0 else (2, 3), dtype=torch.float32)
    dt_mismatch = DTensor.from_local(
        mismatch_local, mesh, [_StridedShard(0, split_factor=2)], shape=(4, 2)
    )
    mismatch_rejected = False
    try:
        dt_mismatch.redistribute(placements=[Replicate()])
    except ValueError:
        mismatch_rejected = isinstance(dt_mismatch.placements[0], _StridedShard)
    res5 = distribute_tensor(
        torch.arange(5), mesh, [_StridedShard(0, split_factor=2)], src_data_rank=None
    )
    rep5 = res5.redistribute(placements=[Replicate()])
    res8 = distribute_tensor(
        torch.arange(8), mesh, [_StridedShard(0, split_factor=2)], src_data_rank=None
    )
    res6 = distribute_tensor(
        torch.arange(6), mesh, [_StridedShard(0, split_factor=2)], src_data_rank=None
    )
    rep = distribute_tensor(
        torch.full((2,), float(rank + 10)), mesh, [Replicate()], src_data_rank=1
    )
    print(json.dumps({
        "rank": rank,
        "rep4_size": list(rep4.size()),
        "rep4_full": rep4.full_tensor().tolist(),
        "inferred_size_before": inferred_size_before,
        "rep_inferred_size": list(rep_inferred.size()),
        "rep_inferred_full": rep_inferred.full_tensor().tolist(),
        "uneven_rejected": uneven_rejected,
        "mismatch_rejected": mismatch_rejected,
        "rep5_full": rep5.full_tensor().tolist(),
        "local8": res8.to_local().tolist(),
        "local6": res6.to_local().tolist(),
        "rep": rep.to_local().tolist(),
    }))
finally:
    dist.destroy_process_group()
"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    procs = []
    try:
        for rank in (0, 1):
            procs.append(
                subprocess.Popen(
                    [PYTHON, "-c", script],
                    env=child_env(
                        extra={
                            "MASTER_ADDR": "127.0.0.1",
                            "MASTER_PORT": str(port),
                            "WORLD_SIZE": "2",
                            "RANK": str(rank),
                            "JITTOR_TORCH_SHIM": "1",
                        }
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        outputs = {}
        for p in procs:
            out, err = p.communicate(timeout=DEFAULT_TIMEOUT)
            assert p.returncode == 0, f"rank failed: {err}"
            line = [ln for ln in out.strip().splitlines() if ln.startswith("{")][-1]
            data = json.loads(line)
            outputs[data["rank"]] = data
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()

    assert outputs[0]["rep4_size"] == [4]
    assert outputs[1]["rep4_size"] == [4]
    assert outputs[0]["rep4_full"] == [0, 1, 2, 3]
    assert outputs[1]["rep4_full"] == [0, 1, 2, 3]
    assert outputs[0]["inferred_size_before"] == [4]
    assert outputs[1]["inferred_size_before"] == [4]
    assert outputs[0]["rep_inferred_size"] == [4]
    assert outputs[1]["rep_inferred_size"] == [4]
    assert outputs[0]["rep_inferred_full"] == [0, 1, 2, 3]
    assert outputs[1]["rep_inferred_full"] == [0, 1, 2, 3]
    assert outputs[0]["uneven_rejected"] is True
    assert outputs[1]["uneven_rejected"] is True
    assert outputs[0]["mismatch_rejected"] is True
    assert outputs[1]["mismatch_rejected"] is True
    assert outputs[0]["rep5_full"] == [0, 1, 2, 3, 4]
    assert outputs[1]["rep5_full"] == [0, 1, 2, 3, 4]
    assert outputs[0]["local8"] == [0, 1, 4, 5]
    assert outputs[1]["local8"] == [2, 3, 6, 7]
    assert outputs[0]["local6"] == [0, 1, 3, 4]
    assert outputs[1]["local6"] == [2, 5]
    assert outputs[0]["rep"] == [11.0, 11.0]
    assert outputs[1]["rep"] == [11.0, 11.0]


def test_dtensor_strided_shard_empty_slice_preserves_device_and_rejects_uninit_redistribute(device, monkeypatch):
    from jittor.compat.fsdp2 import common as fsdp_common
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Replicate, distribute_tensor
    from torch.distributed.tensor.placement_types import _StridedShard

    # Empty shard on rank 1 of 2-rank mesh for length-1 tensor preserves input device
    monkeypatch.setattr(fsdp_common, "_rank", lambda: 1)
    monkeypatch.setattr(fsdp_common, "_world_size", lambda: 2)
    mesh2 = DeviceMesh(device, [0, 1])
    x1 = torch.arange(1, dtype=torch.float32, device=device)
    empty_dt = distribute_tensor(x1, mesh2, [_StridedShard(0, split_factor=2)], src_data_rank=None)
    assert tuple(empty_dt.to_local().shape) == (0,)
    assert empty_dt.to_local().device.type == device

    # Unsupported redistribute (no initialized process group) must fail BEFORE mutating placement/size
    x4 = torch.arange(4, dtype=torch.float32, device=device)
    dt4 = distribute_tensor(x4, mesh2, [_StridedShard(0, split_factor=2)], src_data_rank=None)
    assert tuple(dt4.size()) == (4,)
    with pytest.raises(NotImplementedError):
        dt4.redistribute(placements=[Replicate()])
    assert tuple(dt4.size()) == (4,)
    assert isinstance(dt4.placements[0], _StridedShard)
