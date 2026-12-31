"""Regression tests for Batch 3 math/stats/sorting/scatter/linalg/scan issues.

Covers:
- #18416: var/std general correction, zero-std NaN backward, complex var/std magnitude
- #18421: CPU sort/argsort stable=True, full median tied grad, kthvalue shape & int64
- #18422: torch.scatter_reduce CUDA device placement, 3-way tie amax/amin grad, int mean
- #18438: torch.linalg.solve 2nd derivative, CUDA unitriangular solve_triangular, empty RHS
- #18398: prod/cumprod zero gradients, native CUDA pending cumprod weakref, cumprod HVP
"""

from contextlib import nullcontext
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch


def _devices():
    devs = ["cpu"]
    if jt.has_cuda:
        devs.append("cuda")
    return devs


def _ctx(device):
    return jt.flag_scope(use_cuda=1 if device == "cuda" else 0)


def _no_fallback(device):
    return forbid_backend_fallbacks() if device == "cuda" else nullcontext()


def _check_loc(t, device):
    t.sync()
    expected = "device" if device == "cuda" else "cpu"
    assert t.location() == expected, f"Expected {expected}, got {t.location()}"
    t_cpu = t.detach().cpu()
    if t_cpu.dtype == torch.bfloat16:
        t_cpu = t_cpu.float()
    return t_cpu.numpy()


# ---------------------------------------------------------------------------
# #18416: var/std correction, zero-std NaN backward, complex var/std
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18416_var_std_general_correction(device):
    with _ctx(device), _no_fallback(device):
        x = torch.tensor([1.0, 3.0, 6.0, 10.0], dtype=torch.float64, device=device, requires_grad=True)
        v = torch.var(x, correction=2)
        (gx,) = torch.autograd.grad(v, x)
        np.testing.assert_allclose(_check_loc(v, device), 23.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_check_loc(gx, device), [-4.0, -2.0, 1.0, 5.0], rtol=1e-12, atol=1e-12)

        # Negative correction and multi-dim tuple
        x2 = torch.tensor([[1.0, 3.0], [6.0, 10.0]], dtype=torch.float64, device=device, requires_grad=True)
        v_neg = torch.var(x2, dim=(0, 1), correction=-2)
        np.testing.assert_allclose(_check_loc(v_neg, device), 46.0 / 6.0, rtol=1e-12, atol=1e-12)
        v_tup = torch.var(x2, dim=(0, 1), correction=2)
        np.testing.assert_allclose(_check_loc(v_tup, device), 23.0, rtol=1e-12, atol=1e-12)

        s_c2 = torch.std(x, correction=2)
        np.testing.assert_allclose(_check_loc(s_c2, device), np.sqrt(23.0), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", _devices())
def test_18416_zero_std_backward_and_paired_reductions(device):
    with _ctx(device), _no_fallback(device):
        # Full reduction constant std
        x = torch.tensor([2.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)
        s = torch.std(x, correction=0)
        (gs,) = torch.autograd.grad(s, x)
        np.testing.assert_allclose(_check_loc(s, device), 0.0, atol=1e-12)
        np.testing.assert_allclose(_check_loc(gs, device), [0.0, 0.0], atol=1e-12)

        # Last-dimension float64 constant std
        x2d = torch.tensor([[2.0, 2.0], [5.0, 5.0]], dtype=torch.float64, device=device, requires_grad=True)
        s2d = torch.std(x2d, dim=-1, correction=0)
        (gs2d,) = torch.autograd.grad(s2d.sum(), x2d)
        np.testing.assert_allclose(_check_loc(s2d, device), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(_check_loc(gs2d, device), np.zeros((2, 2)), atol=1e-12)

        # var_mean & std_mean on constant input
        x3 = torch.tensor([2.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)
        v, m = torch.var_mean(x3)
        (gvm,) = torch.autograd.grad(v + m, x3)
        np.testing.assert_allclose(_check_loc(v, device), 0.0, atol=1e-12)
        np.testing.assert_allclose(_check_loc(m, device), 2.0, atol=1e-12)
        np.testing.assert_allclose(_check_loc(gvm, device), [0.5, 0.5], rtol=1e-12, atol=1e-12)

        x4 = torch.tensor([2.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)
        sm, mm = torch.std_mean(x4, correction=0)
        (gsm,) = torch.autograd.grad(sm + mm, x4)
        np.testing.assert_allclose(_check_loc(gsm, device), [0.5, 0.5], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("cdtype,rdtype", [
    (torch.complex64, torch.float32),
    (torch.complex128, torch.float64),
])
def test_18416_complex_var_std_magnitude(device, cdtype, rdtype):
    with _ctx(device), _no_fallback(device):
        z = torch.tensor([1 + 1j, 1 - 1j], dtype=cdtype, device=device, requires_grad=True)
        v = torch.var(z, correction=0)
        s = torch.std(z, correction=0)
        assert v.dtype == rdtype
        assert s.dtype == rdtype
        np.testing.assert_allclose(_check_loc(v, device), 1.0, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(s, device), 1.0, rtol=1e-5, atol=1e-6)
        (gz,) = torch.autograd.grad(v, z)
        # v = 0.5 * (|z0 - m|^2 + |z1 - m|^2); at z=[1+1j, 1-1j], m=1, d=[+1j, -1j]
        # Wirtinger gradient (PyTorch convention: dL/dz* = (z - m)): [+1j, -1j]
        np.testing.assert_allclose(_check_loc(gz, device), [1j, -1j], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# #18421: stable sort CPU, full median tied grad, kthvalue shape & int64
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18421_stable_sort_and_argsort(device):
    with _ctx(device), _no_fallback(device):
        x = torch.ones(32, dtype=torch.float64, device=device, requires_grad=True)
        values, indices = torch.sort(x, stable=True)
        weights = torch.arange(1.0, 33.0, dtype=torch.float64, device=device)
        (gx,) = torch.autograd.grad((values * weights).sum(), x)
        np.testing.assert_array_equal(_check_loc(indices, device), np.arange(32, dtype=np.int64))
        np.testing.assert_allclose(_check_loc(gx, device), np.arange(1.0, 33.0), rtol=1e-12)

        idx_desc = torch.argsort(x, descending=True, stable=True)
        np.testing.assert_array_equal(_check_loc(idx_desc, device), np.arange(32, dtype=np.int64))

        # Non-last axis stable sort
        m = torch.ones((16, 3), dtype=torch.float64, device=device)
        _, idx2d = torch.sort(m, dim=0, stable=True)
        expected2d = np.broadcast_to(np.arange(16, dtype=np.int64)[:, None], (16, 3))
        np.testing.assert_array_equal(_check_loc(idx2d, device), expected2d)

        # sort(..., out=(v, i)) writes buffers in-place
        src = torch.tensor([4.0, 1.0, 2.0, 3.0], dtype=torch.float64, device=device)
        v_buf = torch.full((4,), -123.0, dtype=torch.float64, device=device)
        i_buf = torch.full((4,), -123, dtype=torch.int64, device=device)
        res = torch.sort(src, out=(v_buf, i_buf))
        assert res.values is v_buf and res.indices is i_buf
        np.testing.assert_allclose(_check_loc(v_buf, device), [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(_check_loc(i_buf, device), [1, 2, 3, 0])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18421_full_median_tied_gradient(device, dtype):
    with _ctx(device), _no_fallback(device):
        x = torch.tensor([1.0, 2.0, 2.0, 3.0, 4.0], dtype=dtype, device=device, requires_grad=True)
        m = torch.median(x)
        (gx,) = torch.autograd.grad(m, x)
        np.testing.assert_allclose(_check_loc(m, device), 2.0, rtol=1e-6)
        np.testing.assert_allclose(_check_loc(gx, device), [0.0, 0.5, 0.5, 0.0, 0.0], rtol=1e-6, atol=1e-6)

        # Distinct median control
        x2 = torch.tensor([4.0, 1.0, 2.0], dtype=dtype, device=device, requires_grad=True)
        m2 = torch.median(x2)
        (gx2,) = torch.autograd.grad(m2, x2)
        np.testing.assert_allclose(_check_loc(m2, device), 2.0, rtol=1e-6)
        np.testing.assert_allclose(_check_loc(gx2, device), [0.0, 0.0, 1.0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18421_kthvalue_shape_and_int64(device):
    with _ctx(device), _no_fallback(device):
        x = torch.tensor([4.0, 1.0, 2.0, 3.0], dtype=torch.float64, device=device)
        v, i = torch.kthvalue(x, 2)
        assert tuple(v.shape) == ()
        assert tuple(i.shape) == ()
        assert i.dtype == torch.int64
        np.testing.assert_allclose(_check_loc(v, device), 2.0)
        np.testing.assert_array_equal(_check_loc(i, device), 2)

        vk, ik = torch.kthvalue(x, 2, keepdim=True)
        assert tuple(vk.shape) == (1,)
        assert tuple(ik.shape) == (1,)
        assert ik.dtype == torch.int64

        # Non-last axis fallback
        m = torch.tensor([[4.0, 1.0], [2.0, 3.0]], dtype=torch.float64, device=device)
        vm, im = torch.kthvalue(m, 1, dim=0)
        assert tuple(vm.shape) == (2,)
        assert tuple(im.shape) == (2,)
        assert im.dtype == torch.int64
        np.testing.assert_allclose(_check_loc(vm, device), [2.0, 1.0])
        np.testing.assert_array_equal(_check_loc(im, device), [1, 0])


# ---------------------------------------------------------------------------
# #18422: scatter_reduce CUDA function path, 3-way tie grad, integer mean
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18422_scatter_reduce_functional_and_tie_grad_and_int_mean(device):
    # Test CUDA functional path under BOTH ambient use_cuda=0 and use_cuda=1
    ambient_flags = [0, 1] if device == "cuda" else [0]
    for amb in ambient_flags:
        with jt.flag_scope(use_cuda=amb), _no_fallback(device):
            x = torch.tensor([2.0, 7.0], dtype=torch.float64, device=device)
            index = torch.tensor([0, 0], dtype=torch.int64, device=device)
            src = torch.tensor([2.0, 2.0], dtype=torch.float64, device=device)
            for red, expected in (
                ("sum", [6.0, 7.0]),
                ("prod", [8.0, 7.0]),
                ("mean", [2.0, 7.0]),
                ("amax", [2.0, 7.0]),
                ("amin", [2.0, 7.0]),
            ):
                y = torch.scatter_reduce(x, 0, index, src, red)
                np.testing.assert_allclose(_check_loc(y, device), expected, rtol=1e-12, atol=1e-12)

    with _ctx(device), _no_fallback(device):
        # 3-way tie amax & amin gradient splits equally 1/3 each to self and both src entries
        for red in ("amax", "amin"):
            x = torch.tensor([2.0], dtype=torch.float64, device=device, requires_grad=True)
            src = torch.tensor([2.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)
            idx = torch.tensor([0, 0], dtype=torch.int64, device=device)
            y = x.scatter_reduce(0, idx, src, red, include_self=True)
            dx, dsrc = torch.autograd.grad(y.sum(), (x, src))
            np.testing.assert_allclose(_check_loc(y, device), [2.0], rtol=1e-12)
            np.testing.assert_allclose(_check_loc(dx, device), [1.0 / 3.0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(_check_loc(dsrc, device), [1.0 / 3.0, 1.0 / 3.0], rtol=1e-12, atol=1e-12)

        # Non-tie control: self strictly wins amax
        x_win = torch.tensor([5.0], dtype=torch.float64, device=device, requires_grad=True)
        src_lose = torch.tensor([2.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)
        idx = torch.tensor([0, 0], dtype=torch.int64, device=device)
        y_win = x_win.scatter_reduce(0, idx, src_lose, "amax", include_self=True)
        dx_w, dsrc_l = torch.autograd.grad(y_win.sum(), (x_win, src_lose))
        np.testing.assert_allclose(_check_loc(dx_w, device), [1.0], rtol=1e-12)
        np.testing.assert_allclose(_check_loc(dsrc_l, device), [0.0, 0.0], atol=1e-12)

        # Integer mean preserves integer dtype and uses floor division (-5 // 2 == -3)
        xi = torch.tensor([0, 7], dtype=torch.int64, device=device)
        srci = torch.tensor([-3, -2], dtype=torch.int64, device=device)
        idxi = torch.tensor([0, 0], dtype=torch.int64, device=device)
        yi = xi.scatter_reduce(0, idxi, srci, "mean", include_self=False)
        assert yi.dtype == torch.int64
        np.testing.assert_array_equal(_check_loc(yi, device), [-3, 7])

        yi_inc = xi.scatter_reduce(0, idxi, srci, "mean", include_self=True)
        assert yi_inc.dtype == torch.int64
        # (0 + -3 + -2) // 3 = -5 // 3 = -2
        np.testing.assert_array_equal(_check_loc(yi_inc, device), [-2, 7])


# ---------------------------------------------------------------------------
# #18438: linalg.solve 2nd deriv, CUDA unitriangular, empty RHS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18438_linalg_solve_second_derivative(device):
    with _ctx(device), _no_fallback(device):
        # 1x1 analytical check: L = (b/a)^2 at a=2, b=3
        a = torch.tensor([[2.0]], dtype=torch.float64, device=device, requires_grad=True)
        b = torch.tensor([[3.0]], dtype=torch.float64, device=device, requires_grad=True)
        x = torch.linalg.solve(a, b)
        ga, gb = torch.autograd.grad((x * x).sum(), (a, b), create_graph=True)
        ha, hb = torch.autograd.grad(ga.sum() + gb.sum(), (a, b))
        np.testing.assert_allclose(_check_loc(ga, device), [[-2.25]], rtol=1e-12)
        np.testing.assert_allclose(_check_loc(gb, device), [[1.5]], rtol=1e-12)
        np.testing.assert_allclose(_check_loc(ha, device), [[1.875]], rtol=1e-12)
        np.testing.assert_allclose(_check_loc(hb, device), [[-1.0]], rtol=1e-12)

        # 2x2 Hessian check against explicit 2x2 inverse
        a_np = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=np.float64)
        b_np = np.array([[1.0], [2.0]], dtype=np.float64)

        a1 = torch.tensor(a_np, dtype=torch.float64, device=device, requires_grad=True)
        b1 = torch.tensor(b_np, dtype=torch.float64, device=device, requires_grad=True)
        x1 = torch.linalg.solve(a1, b1)
        ga1, gb1 = torch.autograd.grad((x1 * x1).sum(), (a1, b1), create_graph=True)
        ha1, hb1 = torch.autograd.grad(ga1.sum() + gb1.sum(), (a1, b1))

        a2 = torch.tensor(a_np, dtype=torch.float64, device=device, requires_grad=True)
        b2 = torch.tensor(b_np, dtype=torch.float64, device=device, requires_grad=True)
        det = a2[0, 0] * a2[1, 1] - a2[0, 1] * a2[1, 0]
        inv2 = torch.stack([
            torch.stack([a2[1, 1], -a2[0, 1]]),
            torch.stack([-a2[1, 0], a2[0, 0]]),
        ]) / det
        x2 = inv2 @ b2
        ga2, gb2 = torch.autograd.grad((x2 * x2).sum(), (a2, b2), create_graph=True)
        ha2, hb2 = torch.autograd.grad(ga2.sum() + gb2.sum(), (a2, b2))

        np.testing.assert_allclose(_check_loc(ha1, device), _check_loc(ha2, device), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(_check_loc(hb1, device), _check_loc(hb2, device), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", _devices())
def test_18438_solve_triangular_unitriangular_and_empty_rhs(device):
    ambient_flags = [0, 1] if device == "cuda" else [0]
    for amb in ambient_flags:
        with jt.flag_scope(use_cuda=amb), _no_fallback(device):
            a = torch.tensor([[9.0, 0.75], [50.0, 8.0]], dtype=torch.float64, device=device)
            b = torch.tensor([[1.0], [3.0]], dtype=torch.float64, device=device)
            y = torch.linalg.solve_triangular(a, b, upper=True, unitriangular=True)
            np.testing.assert_allclose(_check_loc(y, device), [[-1.25], [3.0]], rtol=1e-12, atol=1e-12)

            # Empty RHS (2, 0) preserves device tag and gradient edges
            ae = torch.eye(2, dtype=torch.float64, device=device, requires_grad=True)
            be = torch.empty((2, 0), dtype=torch.float64, device=device, requires_grad=True)
            ye = torch.linalg.solve_triangular(ae, be, upper=True)
            assert tuple(ye.shape) == (2, 0)
            assert ye.device.type == device
            gae, gbe = torch.autograd.grad(ye.sum(), (ae, be))
            assert tuple(gae.shape) == (2, 2)
            assert tuple(gbe.shape) == (2, 0)
            assert gae.device.type == device
            assert gbe.device.type == device
            np.testing.assert_allclose(_check_loc(gae, device), np.zeros((2, 2)), atol=1e-12)


# ---------------------------------------------------------------------------
# #18398: prod/cumprod zero gradients, CUDA pending cumprod, cumprod HVP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18398_prod_and_cumprod_zero_grad_and_hvp(device):
    with _ctx(device), _no_fallback(device):
        # prod gradient at zero
        xp = torch.tensor([2.0, 0.0, -3.0], dtype=torch.float64, device=device, requires_grad=True)
        (gp,) = torch.autograd.grad(torch.prod(xp, 0), xp)
        np.testing.assert_allclose(_check_loc(gp, device), [0.0, -6.0, 0.0], rtol=1e-12, atol=1e-12)

        # cumprod gradient at zero: x0 + x0*x1 + x0*x1*x2 -> [1, -4, 0]
        xc = torch.tensor([2.0, 0.0, -3.0], dtype=torch.float64, device=device, requires_grad=True)
        (gc,) = torch.autograd.grad(torch.cumprod(xc, 0).sum(), xc)
        np.testing.assert_allclose(_check_loc(gc, device), [1.0, -4.0, 0.0], rtol=1e-12, atol=1e-12)

        # Multiple zeros: [2, 0, 0] -> [1, 2, 0]
        xc2 = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64, device=device, requires_grad=True)
        (gc2,) = torch.autograd.grad(torch.cumprod(xc2, 0).sum(), xc2)
        np.testing.assert_allclose(_check_loc(gc2, device), [1.0, 2.0, 0.0], rtol=1e-12, atol=1e-12)

        # Second derivative (HVP) of cumprod
        xh = torch.tensor([1.25, -0.5, 2.0, -3.0], dtype=torch.float64, device=device, requires_grad=True)
        yh = torch.cumprod(xh, 0)
        (gh,) = torch.autograd.grad((yh * yh).sum(), xh, create_graph=True)
        v = torch.tensor(np.linspace(0.2, 0.9, 4), dtype=torch.float64, device=device)
        (hvp,) = torch.autograd.grad((gh * v).sum(), xh)
        np.testing.assert_allclose(
            _check_loc(hvp, device),
            [-36.75, 27.104166666666664, -25.3125, 9.8125],
            rtol=1e-10,
            atol=1e-10,
        )

        # #19142: 2-D dim=1 cumprod 2nd-order, cross-derivative, and 3rd-order across fp32/fp64/fp16/bf16
        x2_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        w2_np = np.array([[0.5, -1.0, 2.0], [1.0, 0.2, -0.3]], dtype=np.float64)
        v3_np = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], dtype=np.float64)
        for dt, tol in (
            (torch.float32, 1e-5),
            (torch.float64, 1e-10),
            (torch.float16, 2e-2),
            (torch.bfloat16, 5e-2),
        ):
            x2 = torch.tensor(x2_np, dtype=dt, device=device, requires_grad=True)
            w2 = torch.tensor(w2_np, dtype=dt, device=device, requires_grad=True)
            y2 = torch.cumprod(x2, dim=1)
            (g1,) = torch.autograd.grad((y2 * w2).sum(), x2, create_graph=True)
            g2_x, g2_w = torch.autograd.grad(g1.sum(), [x2, w2], create_graph=True)
            np.testing.assert_allclose(
                _check_loc(g2_x, device).astype(np.float64).ravel(),
                [9.0, 7.0, 6.0, -3.1, -2.8, -2.7],
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                _check_loc(g2_w, device).astype(np.float64).ravel(),
                [1.0, 3.0, 11.0, 1.0, 9.0, 74.0],
                rtol=tol,
                atol=tol,
            )
            v3 = torch.tensor(v3_np, dtype=dt, device=device)
            (g3,) = torch.autograd.grad((g2_x * v3).sum(), x2)
            np.testing.assert_allclose(
                _check_loc(g3, device).astype(np.float64).ravel(),
                [10.0, 8.0, 6.0, -0.75, -0.3, 0.15],
                rtol=tol,
                atol=tol,
            )

        # #19142: Zero-entry 2nd/3rd-order, length-1 axis, non-contiguous, and exclusive-cumprod fusion
        for dt, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            xz = torch.tensor([2.0, 0.0, -3.0, 4.0], dtype=dt, device=device, requires_grad=True)
            wz = torch.tensor([0.5, -1.0, 2.0, 0.25], dtype=dt, device=device)
            yz = torch.cumprod(xz, dim=0)
            (gz1,) = torch.autograd.grad((yz * wz).sum(), xz, create_graph=True)
            (gz2,) = torch.autograd.grad(
                (gz1 * torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dt, device=device)).sum(),
                xz,
                create_graph=True,
            )
            (gz3,) = torch.autograd.grad(
                (gz2 * torch.tensor([1.0, -1.0, 0.5, 2.0], dtype=dt, device=device)).sum(),
                xz,
            )
            np.testing.assert_allclose(_check_loc(gz1, device), [0.5, -20.0, 0.0, 0.0], rtol=tol, atol=tol)
            np.testing.assert_allclose(_check_loc(gz2, device), [-20.0, 2.0, 12.0, -3.0], rtol=tol, atol=tol)
            np.testing.assert_allclose(_check_loc(gz3, device), [-6.0, 10.0, 3.0, -1.75], rtol=tol, atol=tol)

            # Double-zero 2nd-order derivative: y = [x0, x0*x1, x0*x1*x2] at [2, 0, 0]
            xzz = torch.tensor([2.0, 0.0, 0.0], dtype=dt, device=device, requires_grad=True)
            wzz = torch.tensor([0.5, -1.0, 3.0], dtype=dt, device=device)
            (gzz1,) = torch.autograd.grad((torch.cumprod(xzz, dim=0) * wzz).sum(), xzz, create_graph=True)
            (gzz2,) = torch.autograd.grad(gzz1.sum(), xzz)
            # gzz1 = [w0 + w1*x1 + w2*x1*x2, w1*x0 + w2*x0*x2, w2*x0*x1]
            # gzz1.sum() = w0 + w1*(x0+x1) + w2*(x1*x2 + x0*x2 + x0*x1)
            # d/dx at [2, 0, 0] = [w1 + w2*(0+0), w1 + w2*(0+2), w2*(0+2)] = [-1, 5, 6]
            np.testing.assert_allclose(_check_loc(gzz2, device), [-1.0, 5.0, 6.0], rtol=tol, atol=tol)

            # Length-1 axis
            x1 = torch.tensor([[[1.5, -2.0, 3.0]], [[0.5, 4.0, -1.0]]], dtype=dt, device=device, requires_grad=True)
            w1 = torch.tensor([[[2.0, 3.0, -1.0]], [[-0.5, 1.0, 2.0]]], dtype=dt, device=device, requires_grad=True)
            (g1_l1,) = torch.autograd.grad((torch.cumprod(x1, dim=1) * w1).sum(), x1, create_graph=True)
            g2_l1_x, g2_l1_w = torch.autograd.grad(g1_l1.sum(), [x1, w1], materialize_grads=True)
            np.testing.assert_allclose(_check_loc(g2_l1_x, device), np.zeros((2, 1, 3)), rtol=tol, atol=tol)
            np.testing.assert_allclose(_check_loc(g2_l1_w, device), np.ones((2, 1, 3)), rtol=tol, atol=tol)

            # Non-contiguous transposed input
            xt_base = torch.tensor(x2_np.T.copy(), dtype=dt, device=device, requires_grad=True)
            wt = torch.tensor(w2_np, dtype=dt, device=device)
            (gt1,) = torch.autograd.grad((torch.cumprod(xt_base.transpose(0, 1), dim=1) * wt).sum(), xt_base, create_graph=True)
            (gt2,) = torch.autograd.grad(gt1.sum(), xt_base)
            np.testing.assert_allclose(
                _check_loc(gt2, device).T.ravel(),
                [9.0, 7.0, 6.0, -3.1, -2.8, -2.7],
                rtol=tol,
                atol=tol,
            )

            # Exclusive cumprod fusion path: torch.cat((ones, torch.cumprod(x, 1)[:, :-1]), 1)
            xe = torch.tensor(x2_np, dtype=dt, device=device, requires_grad=True)
            we = torch.tensor(w2_np, dtype=dt, device=device, requires_grad=True)
            ones = torch.ones((2, 1), dtype=dt, device=device)
            ye = torch.cat((ones, torch.cumprod(xe, dim=1)[:, :-1]), dim=1)
            (ge1,) = torch.autograd.grad((ye * we).sum(), xe, create_graph=True)
            ge2_x, ge2_w = torch.autograd.grad(ge1.sum(), [xe, we])
            np.testing.assert_allclose(_check_loc(ge2_x, device), [[2.0, 2.0, 0.0], [-0.3, -0.3, 0.0]], rtol=tol, atol=tol)
            np.testing.assert_allclose(_check_loc(ge2_w, device), [[0.0, 1.0, 3.0], [0.0, 1.0, 9.0]], rtol=tol, atol=tol)

        # Native jt.cumprod + jt.grad 2nd-order check
        with jt.flag_scope(use_cuda=1 if device == "cuda" else 0):
            xn = jt.array(x2_np.astype(np.float32), dtype="float32")
            wn = jt.array(w2_np.astype(np.float32), dtype="float32")
            gn1, = jt.grad((jt.cumprod(xn, dim=1) * wn).sum(), [xn])
            gn2, = jt.grad(gn1.sum(), [xn])
            np.testing.assert_allclose(gn2.numpy().ravel(), [9.0, 7.0, 6.0, -3.1, -2.8, -2.7], rtol=1e-5, atol=1e-5)

        # #19142 P1-4: CPU ScanOp and CUDA cumprod non-finite 2nd-order parity (no 0 * Inf = NaN)
        for dt in (torch.float32, torch.float64):
            for vals, exp_dx in (
                ([2.0, 0.0, float("inf")], [float("inf"), float("inf"), 2.0]),
                ([0.0, 0.0, float("inf")], [float("inf"), float("inf"), 0.0]),
                ([1.0, 2.0, float("inf")], [float("inf"), float("inf"), 3.0]),
                ([float("nan"), 2.0, 3.0], [6.0, float("nan"), float("nan")]),
            ):
                xnf = torch.tensor(vals, dtype=dt, device=device, requires_grad=True)
                ynf = (
                    torch.cumprod(xnf, dim=0)
                    if device == "cuda"
                    else jt.core.ops.scan(xnf, 0, 1, False, False)
                )
                (gnf,) = torch.autograd.grad(ynf.sum(), xnf, create_graph=True)
                (dxnf,) = torch.autograd.grad(gnf.sum(), xnf)
                got = _check_loc(dxnf, device).tolist()
                for a, b in zip(got, exp_dx):
                    if np.isnan(b):
                        assert np.isnan(a), (device, dt, vals, got, exp_dx)
                    else:
                        assert a == b, (device, dt, vals, got, exp_dx)

        # #19142 P2-2: Mutating grad_outputs under no_grad after create_graph=True raises
        for dt in (torch.float32, torch.float64):
            for w_req in (False, True):
                xm = torch.tensor([[2.0, 3.0, 4.0]], dtype=dt, device=device, requires_grad=True)
                wm = torch.tensor([[1.0, 2.0, 3.0]], dtype=dt, device=device, requires_grad=w_req)
                ym = torch.cumprod(xm, dim=1)
                (gm,) = torch.autograd.grad(ym, xm, grad_outputs=wm, create_graph=True)
                if w_req:
                    gx_ok, gw_ok = torch.autograd.grad(gm.sum(), (xm, wm), retain_graph=True)
                    assert gx_ok is not None and gw_ok is not None
                with torch.no_grad():
                    wm.add_(10.0)
                with pytest.raises(RuntimeError, match="inplace|modified"):
                    torch.autograd.grad(gm.sum(), xm)

        if device == "cuda":
            # #19142 P1-1: Extreme finite inputs must not overflow/underflow into NaN HVP/mixed derivs
            for dt, vals, gw_exp in (
                (torch.float32, [1e-10, 1e20, 1e20, 1e-10], [0.0, 1e-10, 1e10, 1.0]),
                (torch.float64, [1e-40, 1e160, 1e160, 1e-40], [0.0, 1e-40, 1e120, 1e80]),
            ):
                xe_f = torch.tensor([vals, vals], dtype=dt, device=device, requires_grad=True)
                we_f = torch.tensor(
                    [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                    dtype=dt, device=device, requires_grad=True,
                )
                ve_f = torch.tensor(
                    [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                    dtype=dt, device=device,
                )
                (ge_f,) = torch.autograd.grad((torch.cumprod(xe_f, 1) * we_f).sum(), xe_f, create_graph=True)
                gxe_f, gwe_f = torch.autograd.grad((ge_f * ve_f).sum(), (xe_f, we_f))
                np.testing.assert_allclose(_check_loc(ge_f, device)[0], [1.0, 0.0, 0.0, 0.0], rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(_check_loc(gxe_f, device)[0], [0.0, 0.0, 0.0, 0.0], rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(_check_loc(gwe_f, device)[0], gw_exp, rtol=1e-5, atol=0.0)

            # Single-tile (n=100), multi-tile contiguous (n=3000), and multi-tile strided (2, 100, 4)
            for shape, boundary in (((2, 100), 48), ((2, 3000), 2046), ((2, 100, 4), 62)):
                arr = np.ones(shape, dtype=np.float32)
                if len(shape) == 2:
                    arr[:, 0:4] = [1e-10, 1e20, 1e20, 1e-30]
                    arr[:, boundary : boundary + 4] = [1e-10, 1e20, 1e20, 1e-30]
                else:
                    arr[:, 0:4, :] = np.array([1e-10, 1e20, 1e20, 1e-30], dtype=np.float32)[None, :, None]
                    arr[:, boundary : boundary + 4, :] = np.array([1e-10, 1e20, 1e20, 1e-30], dtype=np.float32)[None, :, None]
                xw = torch.tensor(arr, device=device, requires_grad=True)
                ww = torch.zeros_like(xw, requires_grad=True)
                vw = torch.zeros_like(xw)
                with torch.no_grad():
                    if len(shape) == 2:
                        ww[:, 0] = 1.0
                        vw[:, 1] = 1.0
                    else:
                        ww[:, 0, :] = 1.0
                        vw[:, 1, :] = 1.0
                (gw1,) = torch.autograd.grad((torch.cumprod(xw, 1) * ww).sum(), xw, create_graph=True)
                gxw, gww = torch.autograd.grad((gw1 * vw).sum(), (xw, ww))
                gxw_np = _check_loc(gxw, device)
                gww_np = _check_loc(gww, device)
                assert np.all(np.isfinite(gxw_np)) and np.all(np.isfinite(gww_np))
                got_slice = gww_np[0, boundary : boundary + 5] if len(shape) == 2 else gww_np[0, boundary : boundary + 5, 0]
                np.testing.assert_allclose(got_slice, [1e-30, 1e-10, 1e10, 1e-20, 1e-20], rtol=1e-4)

            # #19142 R2-P1-1: Extreme finite loss weights & HVP seeds (pre-scan overflow/underflow protection)
            for dt, k in ((torch.float32, 33), (torch.float64, 260)):
                a_sc, b_sc = 2.0 ** -k, 2.0 ** k
                for xv, wv, vv, gx_exp, gw_exp in (
                    ([[a_sc, a_sc, b_sc]], [[0.0, 0.0, b_sc * b_sc]], [[0.0, 0.0, b_sc * b_sc]],
                     [b_sc ** 3, b_sc ** 3, 0.0], [0.0, 0.0, 1.0]),
                    ([[b_sc, b_sc, a_sc]], [[0.0, 0.0, a_sc * a_sc]], [[0.0, 0.0, a_sc * a_sc]],
                     [a_sc ** 3, a_sc ** 3, 0.0], [0.0, 0.0, 1.0]),
                    ([[a_sc, a_sc, b_sc]], [[1.0, 0.0, b_sc * b_sc]], [[1.0, 0.0, b_sc * b_sc]],
                     [b_sc ** 3, 2.0 * b_sc ** 3, b_sc], [1.0, a_sc, 2.0]),
                ):
                    xr = torch.tensor(xv, dtype=dt, device=device, requires_grad=True)
                    wr = torch.tensor(wv, dtype=dt, device=device, requires_grad=True)
                    vr = torch.tensor(vv, dtype=dt, device=device)
                    (gr,) = torch.autograd.grad((torch.cumprod(xr, 1) * wr).sum(), xr, create_graph=True)
                    gxr, gwr = torch.autograd.grad((gr * vr).sum(), (xr, wr))
                    np.testing.assert_allclose(_check_loc(gxr, device)[0], gx_exp, rtol=1e-5, atol=0.0)
                    np.testing.assert_allclose(_check_loc(gwr, device)[0], gw_exp, rtol=1e-5, atol=1e-6)

                # Mixed opposing scales: w = v = [a^2, 0, b^2] (R3-P1-1)
                xmo = torch.tensor([[a_sc, a_sc, b_sc]], dtype=dt, device=device, requires_grad=True)
                wmo = torch.tensor([[a_sc * a_sc, 0.0, b_sc * b_sc]], dtype=dt, device=device, requires_grad=True)
                vmo = torch.tensor([[a_sc * a_sc, 0.0, b_sc * b_sc]], dtype=dt, device=device)
                (gmo,) = torch.autograd.grad((torch.cumprod(xmo, 1) * wmo).sum(), xmo, create_graph=True)
                gxmo, gwmo = torch.autograd.grad((gmo * vmo).sum(), (xmo, wmo))
                np.testing.assert_allclose(_check_loc(gxmo, device)[0], [b_sc ** 3, b_sc ** 3, a_sc], rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(gwmo, device)[0], [a_sc * a_sc, a_sc ** 3, 1.0], rtol=1e-5, atol=0.0)

                # 3rd-order differentiation of extreme HVP: dw=[0,0,2b], dv=[b^3,b^3,2b] (R3-P1-2)
                x3e = torch.tensor([[a_sc, a_sc, b_sc]], dtype=dt, device=device, requires_grad=True)
                w3e = torch.tensor([[0.0, 0.0, b_sc * b_sc]], dtype=dt, device=device, requires_grad=True)
                v3e = torch.tensor([[0.0, 0.0, b_sc * b_sc]], dtype=dt, device=device, requires_grad=True)
                (g3e,) = torch.autograd.grad((torch.cumprod(x3e, 1) * w3e).sum(), x3e, create_graph=True)
                (gx3e,) = torch.autograd.grad((g3e * v3e).sum(), x3e, create_graph=True)
                dw3e, dv3e = torch.autograd.grad(gx3e.sum(), (w3e, v3e))
                np.testing.assert_allclose(_check_loc(dw3e, device)[0], [0.0, 0.0, 2.0 * b_sc], rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(dv3e, device)[0], [b_sc ** 3, b_sc ** 3, 2.0 * b_sc], rtol=1e-5, atol=0.0)

                # Width-300 exclusive fusion 2nd & 3rd order under extreme finite weights/seeds
                xe_np = np.ones((2, 300), dtype=np.float32 if dt == torch.float32 else np.float64)
                xe_np[:, :4] = [a_sc, a_sc, b_sc, a_sc]
                we_np = np.zeros_like(xe_np)
                we_np[:, 3] = b_sc * b_sc
                ve_np = np.zeros_like(xe_np)
                ve_np[:, 2] = b_sc * b_sc
                xre = torch.tensor(xe_np, dtype=dt, device=device, requires_grad=True)
                wre = torch.tensor(we_np, dtype=dt, device=device, requires_grad=True)
                vre = torch.tensor(ve_np, dtype=dt, device=device, requires_grad=True)
                yre = torch.cat((torch.ones((2, 1), dtype=dt, device=device), torch.cumprod(xre, 1)[:, :-1]), 1)
                assert yre._producer_name() == "tape"
                (gre,) = torch.autograd.grad((yre * wre).sum(), xre, create_graph=True)
                gxre, gwre = torch.autograd.grad((gre * vre).sum(), (xre, wre), create_graph=True)
                np.testing.assert_allclose(_check_loc(gxre, device)[0, :3], [b_sc ** 3, b_sc ** 3, 0.0], rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(gwre, device)[0, 3], 1.0, rtol=1e-5, atol=1e-6)
                dwre3, dvre3 = torch.autograd.grad(gxre[0].sum(), (wre, vre))
                np.testing.assert_allclose(_check_loc(dwre3, device)[0, 3], 2.0 * b_sc, rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(dvre3, device)[0, :3], [b_sc ** 3, b_sc ** 3, 2.0 * b_sc], rtol=1e-5, atol=0.0)

            # #19142 R3-P1-1: Reciprocal extreme-scale mixed derivatives (k=52 FP32, k=380 FP64)
            for dt, k in ((torch.float32, 52), (torch.float64, 380)):
                a_r, b_r = 2.0 ** -k, 2.0 ** k
                for xv_r, vv_r, gw_r_exp in (
                    ([a_r, b_r, b_r, b_r], [a_r, 0.0, 0.0, 0.0], [a_r, 1.0, b_r, b_r * b_r]),
                    ([b_r, a_r, a_r, a_r], [b_r, 0.0, 0.0, 0.0], [b_r, 1.0, a_r, a_r * a_r]),
                ):
                    x_rec = torch.tensor([xv_r], dtype=dt, device=device, requires_grad=True)
                    w_rec = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=dt, device=device, requires_grad=True)
                    v_rec = torch.tensor([vv_r], dtype=dt, device=device)
                    (g_rec,) = torch.autograd.grad((torch.cumprod(x_rec, 1) * w_rec).sum(), x_rec, create_graph=True)
                    gx_rec, gw_rec = torch.autograd.grad((g_rec * v_rec).sum(), (x_rec, w_rec))
                    np.testing.assert_allclose(_check_loc(gx_rec, device)[0], [0.0, 0.0, 0.0, 0.0], rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(_check_loc(gw_rec, device)[0], gw_r_exp, rtol=1e-5, atol=0.0)

            # #19142 R4-P1-1: 4th-order cumprod derivative near zero stays exact (division-free default)
            for dt, small in (
                (torch.float32, 1e-4),
                (torch.float32, 1e-5),
                (torch.float32, 1e-6),
                (torch.float64, 1e-8),
            ):
                x4 = torch.tensor(
                    [[1.0, small, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]],
                    dtype=dt, device=device, requires_grad=True,
                )
                y4 = torch.cumprod(x4, 1)
                for step_i in range(4):
                    (y4,) = torch.autograd.grad(y4.sum(), x4, create_graph=step_i < 3)
                tol4 = 1e-4 if dt == torch.float32 else 1e-9
                np.testing.assert_allclose(_check_loc(y4, device), [[6.0] * 4, [6.0] * 4], rtol=tol4, atol=tol4)

            # #19142 R4-P1-2: Unrepresentable g/x (overflow & underflow dual) stays on Branch B;
            # hidden rev_affine underflow in Branch B rescues via Branch A.
            for dt, k in ((torch.float32, 33), (torch.float64, 260)):
                a_q, b_q = 2.0 ** -k, 2.0 ** k
                # Overflowing q = g/x = b^4 on row 0, zero on row 1
                xq = torch.tensor([[a_q * a_q, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=dt, device=device, requires_grad=True)
                wq = torch.tensor([[0.0, 1.0, 0.0]] * 2, dtype=dt, device=device, requires_grad=True)
                vq = torch.tensor([[b_q * b_q, 0.0, 0.0]] * 2, dtype=dt, device=device)
                (gq,) = torch.autograd.grad((torch.cumprod(xq, 1) * wq).sum(), xq, create_graph=True)
                gxq, gwq = torch.autograd.grad((gq * vq).sum(), (xq, wq))
                np.testing.assert_allclose(_check_loc(gxq, device), [[0.0, b_q * b_q, 0.0]] * 2, rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(gwq, device), [[b_q * b_q] * 3] * 2, rtol=1e-5, atol=0.0)

                # Underflowing q = g/x = a^4 dual on row 0, zero on row 1
                xqu = torch.tensor([[b_q * b_q, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=dt, device=device, requires_grad=True)
                wqu = torch.tensor([[0.0, 1.0, 0.0]] * 2, dtype=dt, device=device, requires_grad=True)
                vqu = torch.tensor([[a_q * a_q, 0.0, 0.0]] * 2, dtype=dt, device=device)
                (gqu,) = torch.autograd.grad((torch.cumprod(xqu, 1) * wqu).sum(), xqu, create_graph=True)
                gxqu, gwqu = torch.autograd.grad((gqu * vqu).sum(), (xqu, wqu))
                np.testing.assert_allclose(_check_loc(gxqu, device), [[0.0, a_q * a_q, 0.0]] * 2, rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(gwqu, device), [[a_q * a_q] * 3] * 2, rtol=1e-5, atol=0.0)

                # Deep rev_affine h underflow in Branch B ([b,b,a,a], w=[0,0,0,a^2], v=[0,b^2,0,0])
                xh = torch.tensor([[b_q, b_q, a_q, a_q]], dtype=dt, device=device, requires_grad=True)
                wh = torch.tensor([[0.0, 0.0, 0.0, a_q * a_q]], dtype=dt, device=device, requires_grad=True)
                vh = torch.tensor([[0.0, b_q * b_q, 0.0, 0.0]], dtype=dt, device=device)
                (gh_,) = torch.autograd.grad((torch.cumprod(xh, 1) * wh).sum(), xh, create_graph=True)
                gxh, gwh = torch.autograd.grad((gh_ * vh).sum(), (xh, wh))
                np.testing.assert_allclose(_check_loc(gxh, device)[0], [a_q * a_q, 0.0, 1.0, 1.0], rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(gwh, device)[0], [0.0, b_q ** 3, b_q * b_q, b_q], rtol=1e-5, atol=0.0)

            # #19142 R5-P1-1: Masked intermediate underflow under signed cancellation (8-elem HVP + width-243/251/255 gw)
            for dt, k in ((torch.float32, 40), (torch.float64, 300)):
                a_c, b_c = 2.0 ** -k, 2.0 ** k
                xc = torch.tensor([[a_c, a_c, 1.0, b_c, b_c, b_c, b_c, a_c]], dtype=dt, device=device, requires_grad=True)
                vc = torch.tensor([[0.0, 0.0, a_c * a_c, 4.0 * a_c, -4.0 * a_c, 0.0, 0.0, 0.0]], dtype=dt, device=device)
                (gc,) = torch.autograd.grad(torch.cumprod(xc, 1)[:, -1].sum(), xc, create_graph=True)
                (hvc,) = torch.autograd.grad((gc * vc).sum(), xc)
                np.testing.assert_allclose(_check_loc(hvc, device)[0, -1], 1.0, rtol=1e-5, atol=0.0)

                # Pre-cancellation carried fwd_affine underflow: v=[4a^2, -4a^2, a^2, 0, ...] on [1,1,1,a,a,b,b,b,b,a]
                xp = torch.tensor([[1.0, 1.0, 1.0, a_c, a_c, b_c, b_c, b_c, b_c, a_c]], dtype=dt, device=device, requires_grad=True)
                vp = torch.tensor([[4.0 * a_c * a_c, -4.0 * a_c * a_c, a_c * a_c, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=dt, device=device)
                (gp_,) = torch.autograd.grad(torch.cumprod(xp, 1)[:, -1].sum(), xp, create_graph=True)
                (hvp_,) = torch.autograd.grad((gp_ * vp).sum(), xp)
                np.testing.assert_allclose(_check_loc(hvp_, device)[0, -1], 1.0, rtol=1e-5, atol=0.0)

                # Signed-cancellation mirror in gh_tail / dh_p: [b,b,1,a,a,a,a,b] with cancelling q[4], q[5]
                xm = torch.tensor([[b_c, b_c, 1.0, a_c, a_c, a_c, a_c, b_c]], dtype=dt, device=device, requires_grad=True)
                wm = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, b_c]], dtype=dt, device=device, requires_grad=True)
                vm = torch.tensor([[0.0, 0.0, a_c * a_c, 0.0, 4.0 * (a_c ** 3), -4.0 * (a_c ** 3), 0.0, 0.0]], dtype=dt, device=device)
                (gm_,) = torch.autograd.grad((torch.cumprod(xm, 1) * wm).sum(), xm, create_graph=True)
                (hvm_,) = torch.autograd.grad((gm_ * vm).sum(), xm)
                np.testing.assert_allclose(_check_loc(hvm_, device)[0, 0], a_c ** 3, rtol=1e-5, atol=0.0)

            # Width-243/251/255 FP32 ordinary-input mixed derivative (isolated, reinforced, cancelling)
            for width in (243, 251, 255):
                x_vals = [0.5] * 100 + [2.0] * (width - 100)
                exp_end = width - 200  # y[-1] = 2^(width - 200)
                scale_end = 2.0 ** (-exp_end)
                # Both direct gp underflow (idx 100: p=2^-100, x=2) and carried u underflow (idx 0: p=1, x=0.5)
                for src_idx, x_src in ((100, 2.0), (0, 0.5)):
                    v_src = scale_end * x_src
                    v_tail = 4.0 * scale_end * 2.0
                    v_iso = [0.0] * width
                    v_iso[src_idx] = v_src
                    v_rei = list(v_iso)
                    v_rei[-1] = v_tail
                    v_can = list(v_iso)
                    v_can[-2] = v_tail
                    v_can[-1] = -v_tail
                    xw_m = torch.tensor([x_vals] * 3, dtype=torch.float32, device=device, requires_grad=True)
                    ww_m = torch.zeros_like(xw_m, requires_grad=True)
                    with torch.no_grad():
                        ww_m[:, -1] = 1.0
                    vw_m = torch.tensor([v_iso, v_rei, v_can], dtype=torch.float32, device=device)
                    (gw_m1,) = torch.autograd.grad((torch.cumprod(xw_m, 1) * ww_m).sum(), xw_m, create_graph=True)
                    (_, gw_m2) = torch.autograd.grad((gw_m1 * vw_m).sum(), (xw_m, ww_m))
                    np.testing.assert_allclose(_check_loc(gw_m2, device)[:, -1], [1.0, 5.0, 1.0], rtol=1e-5, atol=0.0)

            # #19142 R6-P1-1: 4th-order near-zero stability with small-product suffixes (sliced & full output, FP32 & FP64)
            suffix_f32 = [2.0 ** -10] * 10 + [2.0 ** -7]
            for sliced, exp_01 in ((True, 6.0), (False, 72.18785858)):
                x6 = torch.tensor(
                    [[2.0, 1e-6, 1.0, 1.0] + suffix_f32, [2.0, 0.0, 1.0, 1.0] + suffix_f32],
                    dtype=torch.float32, device=device, requires_grad=True,
                )
                y6 = torch.cumprod(x6, 1)[:, :4] if sliced else torch.cumprod(x6, 1)
                for step_i in range(4):
                    (y6,) = torch.autograd.grad(y6.sum(), x6, create_graph=step_i < 3)
                y6_np = _check_loc(y6, device)
                if sliced:
                    np.testing.assert_allclose(y6_np[:, :4], [[6.0] * 4, [6.0] * 4], rtol=1e-4, atol=1e-4)
                else:
                    np.testing.assert_allclose(y6_np[0, 1], exp_01, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(y6_np[1, 1], exp_01, rtol=1e-4, atol=1e-4)

            # Full-output FP64 compact suffix [2^-12] * 83 and ordinary [0.5]*N suffix boundaries
            x6_f64 = torch.tensor(
                [[2.0, 1e-8, 1.0, 1.0] + [2.0 ** -12] * 83, [2.0, 0.0, 1.0, 1.0] + [2.0 ** -12] * 83],
                dtype=torch.float64, device=device, requires_grad=True,
            )
            y6_f64 = torch.cumprod(x6_f64, 1)
            for step_i in range(4):
                (y6_f64,) = torch.autograd.grad(y6_f64.sum(), x6_f64, create_graph=step_i < 3)
            y6_f64_np = _check_loc(y6_f64, device)
            np.testing.assert_allclose(y6_f64_np[0, 1], 72.04689754, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(y6_f64_np[1, 1], 72.04689754, rtol=1e-6, atol=1e-6)

            for dt, small, n_half in (
                (torch.float32, 1e-5, 110),
                (torch.float32, 1e-6, 107),
                (torch.float64, 1e-8, 996),
            ):
                xh6 = torch.tensor(
                    [[2.0, small, 1.0, 1.0] + [0.5] * n_half],
                    dtype=dt, device=device, requires_grad=True,
                )
                yh6 = torch.cumprod(xh6, 1)[:, :4]
                for step_i in range(4):
                    (yh6,) = torch.autograd.grad(yh6.sum(), xh6, create_graph=step_i < 3)
                tol6 = 1e-4 if dt == torch.float32 else 1e-9
                np.testing.assert_allclose(_check_loc(yh6, device)[0, :4], [6.0] * 4, rtol=tol6, atol=tol6)

            # Scaled dy overflow/underflow safety: unscaled safe fibers stay unscaled, while overflow fibers rescue cleanly
            for dt, k in ((torch.float32, 33), (torch.float64, 260)):
                a_s, b_s = 2.0 ** -k, 2.0 ** k
                for x_v, w_v, v_v, gx_e in (
                    ([[a_s * a_s, 1.0, 1.0]], [[0.0, a_s * a_s, 0.0]], [[0.0, 1.0, 0.0]], [a_s * a_s, 0.0, 0.0]),
                    ([[b_s * b_s, 1.0, 1.0]], [[0.0, b_s * b_s, 0.0]], [[0.0, 1.0, 0.0]], [b_s * b_s, 0.0, 0.0]),
                    ([[a_s, a_s, b_s]], [[a_s ** 3, 0.0, b_s * b_s]], [[0.0, 0.0, b_s * b_s]], [b_s ** 3, b_s ** 3, 0.0]),
                ):
                    xs_t = torch.tensor(x_v, dtype=dt, device=device, requires_grad=True)
                    ws_t = torch.tensor(w_v, dtype=dt, device=device, requires_grad=True)
                    vs_t = torch.tensor(v_v, dtype=dt, device=device)
                    (gs_t,) = torch.autograd.grad((torch.cumprod(xs_t, 1) * ws_t).sum(), xs_t, create_graph=True)
                    (gxs_t,) = torch.autograd.grad((gs_t * vs_t).sum(), xs_t)
                    np.testing.assert_allclose(_check_loc(gxs_t, device)[0], gx_e, rtol=1e-5, atol=0.0)

            # #19142 R7-P1-1: Active scaled dy underflow combined with independent gp underflow trigger
            # must reject unsafe dx scaling (all 3 rows = 1.0, atol=0) while keeping d_dy scaling decoupled.
            for dt, k in ((torch.float32, 40), (torch.float64, 300)):
                a7, b7 = 2.0 ** -k, 2.0 ** k
                x7 = torch.tensor([[a7, a7, 1.0], [a7, a7, 1.0], [a7, a7, 0.0]], dtype=dt, device=device, requires_grad=True)
                w7 = torch.tensor([[0.0, a7 * a7, 0.0]] * 3, dtype=dt, device=device, requires_grad=True)
                v7 = torch.tensor([[0.0, b7 * b7, 0.0], [0.0, b7 * b7, a7 * a7], [0.0, b7 * b7, a7 * a7]], dtype=dt, device=device)
                (g7,) = torch.autograd.grad((torch.cumprod(x7, 1) * w7).sum(), x7, create_graph=True)
                gx7, gw7 = torch.autograd.grad((g7 * v7).sum(), (x7, w7))
                np.testing.assert_allclose(_check_loc(gx7, device)[:, 0], [1.0, 1.0, 1.0], rtol=1e-5, atol=0.0)
                np.testing.assert_allclose(_check_loc(gw7, device)[:, 1], [b7, b7, b7], rtol=1e-5, atol=0.0)

                # Decoupled d_dy scaling: zero-prefix dy[1]=a^2 fixture plus active-prefix variant (R8-P2-1)
                # where active dy[1]=a^2 genuinely rejects dx scaling while d_dy still rescues cancelling gp[2]=a^4.
                for vd_vals, gx_head_exp in (
                    ([0.0, 0.0, a7 * a7, 4.0 * a7, -4.0 * a7, 0.0, 0.0, 0.0], [0.0, 0.0]),
                    ([a7, -a7, a7 * a7, 4.0 * a7, -4.0 * a7, 0.0, 0.0, 0.0], [-(a7 ** 3), a7 ** 3]),
                ):
                    xd7 = torch.tensor([[a7, a7, 1.0, b7, b7, b7, b7, a7]], dtype=dt, device=device, requires_grad=True)
                    wd7 = torch.tensor([[0.0, a7 * a7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=dt, device=device, requires_grad=True)
                    vd7 = torch.tensor([vd_vals], dtype=dt, device=device)
                    (gd7,) = torch.autograd.grad((torch.cumprod(xd7, 1) * wd7).sum(), xd7, create_graph=True)
                    gxd7, gwd7 = torch.autograd.grad((gd7 * vd7).sum(), (xd7, wd7))
                    np.testing.assert_allclose(_check_loc(gxd7, device)[0, :2], gx_head_exp, rtol=1e-5, atol=0.0)
                    np.testing.assert_allclose(_check_loc(gxd7, device)[0, 2:], [0.0] * 6, rtol=1e-5, atol=0.0)
                    np.testing.assert_allclose(_check_loc(gwd7, device)[0, -1], a7, rtol=1e-5, atol=0.0)

            # #19142 R8-P1-1: Nonzero subnormal loss weights and HVP seeds with independent scaling triggers
            for dt, k, m in ((torch.float32, 80, 126), (torch.float64, 600, 1022)):
                a8 = 2.0 ** -k
                x8 = torch.tensor([[2.0, a8 / 2.0, 1.0], [2.0, a8 / 2.0, 1.0], [2.0, a8 / 2.0, 0.0]], dtype=dt, device=device, requires_grad=True)
                w8 = torch.tensor([[0.0, 0.0, 2.0 ** (-m - 1)]] * 3, dtype=dt, device=device, requires_grad=True)
                v8 = torch.tensor([[0.0, 0.0, 2.0 ** m], [a8, 0.0, 2.0 ** m], [a8, 0.0, 2.0 ** m]], dtype=dt, device=device)
                (g8,) = torch.autograd.grad(torch.cumprod(x8, 1), x8, grad_outputs=w8, create_graph=True)
                gx8, gw8 = torch.autograd.grad(g8, (x8, w8), grad_outputs=v8)
                np.testing.assert_allclose(_check_loc(gx8, device)[:, 1], [1.0, 1.0, 1.0], rtol=1e-5, atol=0.0)

            for dt, e0, e1, ed, e_v4, m in (
                (torch.float32, 31, 96, -120, -30, 126),
                (torch.float64, 61, 962, -1000, -100, 1022),
            ):
                x8s = torch.tensor(
                    [[2.0 ** e0, 2.0 ** e1, 2.0 ** ed, 2.0 ** ed, 1.0],
                     [2.0 ** e0, 2.0 ** e1, 2.0 ** ed, 2.0 ** ed, 1.0],
                     [2.0 ** e0, 2.0 ** e1, 2.0 ** ed, 2.0 ** ed, 0.0]],
                    dtype=dt, device=device, requires_grad=True,
                )
                w8s = torch.zeros_like(x8s, requires_grad=True)
                with torch.no_grad():
                    w8s[:, 1] = 1.0
                v8s = torch.tensor(
                    [[2.0 ** (-m - 1), 0.0, 0.0, 0.0, 0.0],
                     [2.0 ** (-m - 1), 0.0, 0.0, 0.0, 2.0 ** e_v4],
                     [2.0 ** (-m - 1), 0.0, 0.0, 0.0, 2.0 ** e_v4]],
                    dtype=dt, device=device,
                )
                (g8s,) = torch.autograd.grad(torch.cumprod(x8s, 1), x8s, grad_outputs=w8s, create_graph=True)
                (_, gw8s) = torch.autograd.grad(g8s, (x8s, w8s), grad_outputs=v8s)
                exp_gw1 = 2.0 ** (e1 - m - 1)
                np.testing.assert_allclose(_check_loc(gw8s, device)[:, 1], [exp_gw1] * 3, rtol=1e-5, atol=0.0)

            # Structurally unused dy[1]=a^3 (zero prefix g[0:2]) must not block safe dx scaling on overflow row
            for dt, k in ((torch.float32, 33), (torch.float64, 260)):
                a7u, b7u = 2.0 ** -k, 2.0 ** k
                xu7 = torch.tensor([[a7u, a7u, b7u]], dtype=dt, device=device, requires_grad=True)
                wu7 = torch.tensor([[0.0, a7u ** 3, b7u * b7u]], dtype=dt, device=device, requires_grad=True)
                vu7 = torch.tensor([[0.0, 0.0, b7u * b7u]], dtype=dt, device=device)
                (gu7,) = torch.autograd.grad((torch.cumprod(xu7, 1) * wu7).sum(), xu7, create_graph=True)
                (gxu7,) = torch.autograd.grad((gu7 * vu7).sum(), xu7)
                np.testing.assert_allclose(_check_loc(gxu7, device)[0], [b7u ** 3, b7u ** 3, 0.0], rtol=1e-5, atol=0.0)

            # #19142 P1-2 / R2-P2-1: Mutating saved forward output / alias / del y / input x raises across all 4 CUDA dtypes
            for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                for cg in (False, True):
                    for mode in ("direct", "alias", "del_after_mutate", "mutate_x"):
                        xs = torch.tensor([[2.0, 3.0, 4.0]], dtype=dt, device=device, requires_grad=True)
                        ys = torch.cumprod(xs, 1)
                        loss_s = ys.sum()
                        with torch.no_grad():
                            if mode == "direct":
                                ys.add_(1.0)
                            elif mode == "alias":
                                ys.view(-1).add_(1.0)
                            elif mode == "del_after_mutate":
                                ys.add_(1.0)
                                del ys
                            else:
                                xs.add_(1.0)
                        with pytest.raises(RuntimeError, match="inplace|modified"):
                            torch.autograd.grad(loss_s, xs, create_graph=cg)

            # #19142 R2-P1-2: Non-contiguous input & seed mutation through base raises across all 4 CUDA dtypes
            for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                for w_req in (False, True):
                    # Mutate transposed input base before 1st backward
                    base_nc = torch.tensor([[2.0, 1.0], [3.0, 1.0], [4.0, 1.0]], dtype=dt, device=device, requires_grad=True)
                    y_nc = torch.cumprod(base_nc.t(), 1)
                    with torch.no_grad():
                        base_nc.add_(1.0)
                    with pytest.raises(RuntimeError, match="inplace|modified"):
                        torch.autograd.grad(y_nc.sum(), base_nc)

                    # Mutate transposed input base OR transposed seed base before 2nd backward (materialized 1st grad)
                    for target_mut in ("base", "seed", "contig_x_seed"):
                        if target_mut == "contig_x_seed":
                            base_nc = torch.tensor([[2.0, 3.0, 4.0], [1.0, 1.0, 1.0]], dtype=dt, device=device, requires_grad=True)
                            x_in = base_nc
                        else:
                            base_nc = torch.tensor([[2.0, 1.0], [3.0, 1.0], [4.0, 1.0]], dtype=dt, device=device, requires_grad=True)
                            x_in = base_nc.t()
                        w_nc = torch.tensor([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]], dtype=dt, device=device, requires_grad=w_req)
                        y_nc = torch.cumprod(x_in, 1)
                        (g_nc,) = torch.autograd.grad(y_nc, base_nc, grad_outputs=w_nc.t(), create_graph=True)
                        _ = g_nc.tolist()
                        with torch.no_grad():
                            if target_mut == "base":
                                base_nc.add_(1.0)
                            else:
                                w_nc.add_(1.0)
                        with pytest.raises(RuntimeError, match="inplace|modified"):
                            torch.autograd.grad(g_nc.sum(), base_nc)

                # Control: explicit user .contiguous() copy must not falsely fail when original base is mutated
                base_ctrl = torch.tensor([[2.0, 1.0], [3.0, 1.0], [4.0, 1.0]], dtype=dt, device=device, requires_grad=True)
                y_ctrl = torch.cumprod(base_ctrl.t().contiguous(), 1)
                _ = y_ctrl.tolist()
                with torch.no_grad():
                    base_ctrl.add_(1.0)
                (g_ctrl,) = torch.autograd.grad(y_ctrl.sum(), base_ctrl)
                assert g_ctrl is not None

            # #19142 P2-1: Width-300 FP32 & FP64 exclusive cumprod fusion exercises TapeOp + _cumprod_bwd_grad_scan(..., exclusive=True)
            import sys
            cuda_to_mod = sys.modules["jittor.backends.cuda.kernels.misc.tensor_ops"]
            orig_scan_fn = cuda_to_mod._cumprod_bwd_grad_scan
            for dt in (torch.float32, torch.float64):
                calls = []
                def _spy(*args, **kwargs):
                    calls.append(args)
                    return orig_scan_fn(*args, **kwargs)
                cuda_to_mod._cumprod_bwd_grad_scan = _spy
                try:
                    x300 = torch.linspace(0.5, 1.05, 300, dtype=dt, device=device).unsqueeze(0).repeat(2, 1).detach().requires_grad_(True)
                    w300 = torch.linspace(-0.5, 0.7, 300, dtype=dt, device=device).unsqueeze(0).repeat(2, 1).detach().requires_grad_(True)
                    cp300 = torch.cumprod(x300, dim=1)
                    ones300 = torch.ones((2, 1), dtype=dt, device=device)
                    y_excl = torch.cat((ones300, cp300[:, :-1]), dim=1)
                    assert y_excl._producer_name() == "tape"
                    (g300,) = torch.autograd.grad(y_excl, x300, grad_outputs=w300, create_graph=True)
                    gx300, gw300 = torch.autograd.grad(g300.sum(), (x300, w300))
                    assert len(calls) == 1 and calls[0][4] is True
                    gx300_np = _check_loc(gx300, device)
                    gw300_np = _check_loc(gw300, device)
                    assert np.all(np.isfinite(gx300_np)) and np.all(np.isfinite(gw300_np))
                    np.testing.assert_array_equal(gx300_np[:, -1], [0.0, 0.0])
                    np.testing.assert_array_equal(gw300_np[:, 0], [0.0, 0.0])
                finally:
                    cuda_to_mod._cumprod_bwd_grad_scan = orig_scan_fn
