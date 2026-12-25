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
    return t.detach().cpu().numpy()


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
