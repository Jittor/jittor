"""Regression tests for Torch-compat core/distributions/complex/view_as_real/sparse fixes (#18394, #18395, #18396, #18399, #18407)."""

from contextlib import nullcontext
import math
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.distributions import Categorical, OneHotCategorical
import torch


def _devices():
    return ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


def _guard(device):
    return forbid_backend_fallbacks() if device == "cuda" else nullcontext()


def _check_device(tensor, device):
    if device == "cuda":
        tensor.sync()
        assert tensor.location() == "device"


def test_18394_module_to_empty_respects_recurse_false():
    parent = torch.nn.Module()
    parent.register_buffer("own", torch.empty(2, device="meta"))
    parent.child = torch.nn.Module()
    parent.child.register_buffer("own", torch.empty(3, device="meta"))

    parent.to_empty(device="cpu", recurse=False)
    assert parent.own.device == torch.device("cpu")
    assert parent.child.own.device == torch.device("meta")

    parent.to_empty(device="cpu", recurse=True)
    assert parent.own.device == torch.device("cpu")
    assert parent.child.own.device == torch.device("cpu")


@pytest.mark.parametrize("device", _devices())
def test_18394_categorical_and_logsumexp_torch_mode(device):
    inf = float("inf")
    with _guard(device):
        probs = torch.tensor(
            [[[0.8, 0.2], [0.3, 0.7]], [[0.4, 0.6], [0.1, 0.9]]],
            dtype=torch.float32,
            device=device,
        )
        dist = Categorical(probs=probs)
        val = torch.tensor([[0], [1]], dtype=torch.int64, device=device)
        lp = dist.log_prob(val)
        _check_device(lp, device)
        assert tuple(lp.shape) == (2, 2)
        np.testing.assert_allclose(
            lp.detach().cpu().numpy(),
            np.log(np.array([[0.8, 0.3], [0.6, 0.9]], dtype=np.float32)),
            rtol=1e-5,
            atol=1e-5,
        )

        logits = torch.tensor([0.0, -inf], dtype=torch.float32, device=device)
        ent_c = Categorical(logits=logits).entropy()
        ent_o = OneHotCategorical(logits=logits).entropy()
        _check_device(ent_c, device)
        _check_device(ent_o, device)
        assert ent_c.item() == pytest.approx(0.0, abs=1e-6)
        assert ent_o.item() == pytest.approx(0.0, abs=1e-6)

        x = torch.tensor([[-inf, inf, 1.0], [-inf, 2.0, 1.0]], dtype=torch.float32, device=device)
        lse = jt.nn.logsumexp(x, 0)
        _check_device(lse, device)
        arr = lse.detach().cpu().numpy()
        assert np.isneginf(arr[0])
        assert np.isposinf(arr[1])
        assert arr[2] == pytest.approx(1.0 + math.log(2.0), rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype,t,rtol",
    [
        (torch.complex64, 3.0e38, 1e-5),
        (torch.complex128, 1.5e308, 1e-12),
    ],
)
def test_18395_complex_div_log_sqrt_torch_mode(device, dtype, t, rtol):
    with _guard(device):
        a = torch.tensor([complex(t, t)], dtype=dtype, device=device)
        b = torch.tensor([complex(t, -t)], dtype=dtype, device=device)

        div = a / b
        lg = torch.log(a)
        sq = torch.sqrt(a)
        for v in (div, lg, sq):
            _check_device(v, device)

        np.testing.assert_allclose(div.detach().cpu().numpy(), [1j], rtol=rtol, atol=rtol)
        np.testing.assert_allclose(
            lg.detach().cpu().numpy(),
            [complex(math.log(t) + 0.5 * math.log(2.0), math.pi / 4.0)],
            rtol=rtol,
            atol=rtol,
        )
        np.testing.assert_allclose(
            sq.detach().cpu().numpy(),
            [math.sqrt(t) * np.sqrt(1.0 + 1.0j)],
            rtol=rtol,
            atol=rtol,
        )


@pytest.mark.parametrize("device", _devices())
def test_18396_int64_round_and_mixed_searchsorted_torch_mode(device):
    with _guard(device):
        vals = [2**53 + 1, -(2**53 + 1), 2**62 + 1]
        a = torch.tensor(vals, dtype=torch.int64, device=device)
        r = torch.round(a)
        _check_device(r, device)
        assert r.dtype == torch.int64
        assert r.detach().cpu().tolist() == vals

        bounds = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int64, device=device)
        queries = torch.tensor([-1.5, -0.5, 0.5, 1.5], dtype=torch.float64, device=device)
        left = torch.searchsorted(bounds, queries)
        right = torch.searchsorted(bounds, queries, right=True)
        _check_device(left, device)
        _check_device(right, device)
        assert left.detach().cpu().tolist() == [1, 2, 3, 4]
        assert right.detach().cpu().tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("device", _devices())
def test_18399_torch_view_as_real_aliasing_and_grad(device):
    with _guard(device):
        x = torch.tensor([1 + 2j, 3 + 4j, -5 + 6j], dtype=torch.complex64, device=device)
        r = torch.view_as_real(x)
        d = x.detach()
        x.sync()
        r.sync()
        r[1, 0] = -9.0
        inc = torch.tensor([1, 1, 1], dtype=torch.complex64, device=device)
        out = x + inc
        cloned = x.clone()
        r2 = torch.view_as_real(x)
        d_out = d + inc
        for v in (out, cloned, r2, d_out):
            _check_device(v, device)
        expected = np.array([2 + 2j, -8 + 4j, -4 + 6j], dtype=np.complex64)
        np.testing.assert_allclose(out.detach().cpu().numpy(), expected)
        np.testing.assert_allclose(
            cloned.detach().cpu().numpy(),
            np.array([1 + 2j, -9 + 4j, -5 + 6j], dtype=np.complex64),
        )
        assert r2[1, 0].item() == pytest.approx(-9.0)
        np.testing.assert_allclose(d_out.detach().cpu().numpy(), expected)
        r.sync()
        np.testing.assert_allclose(out.detach().cpu().numpy(), expected)

        x2 = torch.tensor([1 + 2j, 3 + 4j, -5 + 6j], dtype=torch.complex64, device=device)
        r_w = torch.view_as_real(x2)
        x2.sync()
        r_w.sync()
        r_w[1, 0] = -9.0
        x2[1:2] = torch.tensor([17 + 8j], dtype=torch.complex64, device=device)
        x2.sync()
        r_w.sync()
        _check_device(x2, device)
        np.testing.assert_allclose(
            x2.detach().cpu().numpy(),
            np.array([1 + 2j, 17 + 8j, -5 + 6j], dtype=np.complex64),
        )

        xg = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64, device=device, requires_grad=True)
        weights = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32, device=device)
        loss = (torch.view_as_real(xg) * weights).sum()
        (grad,) = torch.autograd.grad(loss, xg)
        _check_device(grad, device)
        np.testing.assert_allclose(
            grad.detach().cpu().numpy(),
            np.array([2 + 3j, 4 + 5j], dtype=np.complex64),
        )


@pytest.mark.parametrize("device", _devices())
def test_18407_sparse_coo_sub_and_sum(device):
    with _guard(device):
        lhs = (torch.arange(24, dtype=torch.float64, device=device).reshape(3, 8) / 20)[:, ::2]
        indices = torch.tensor([[2, 0, 1, 2, 0, 2], [1, 3, 1, 1, 3, 0]], device=device)
        vals = torch.tensor(
            [1.5, -2.25, 0.75, -1.5, 2.25, 3.5],
            dtype=torch.float64,
            device=device,
            requires_grad=True,
        )
        sp = torch.sparse_coo_tensor(indices, vals, (3, 4))
        sp_dense = sp.to_dense().detach().cpu().numpy()
        lhs_np = lhs.detach().cpu().numpy()

        for fn, alpha in (
            (lambda: torch.sub(lhs, sp), 1.0),
            (lambda: torch.subtract(lhs, sp, alpha=0.75), 0.75),
            (lambda: lhs.sub(sp, alpha=-0.5), -0.5),
        ):
            out = fn()
            _check_device(out, device)
            np.testing.assert_allclose(
                out.detach().cpu().numpy(),
                lhs_np - alpha * sp_dense,
                rtol=1e-12,
                atol=1e-12,
            )
            (g_vals,) = torch.autograd.grad(out.sum(), vals)
            _check_device(g_vals, device)
            np.testing.assert_allclose(
                g_vals.detach().cpu().numpy(),
                np.full(6, -alpha, dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
            )

        v = torch.tensor([2.0, -1.0, 3.0], dtype=torch.float64, device=device, requires_grad=True)
        i = torch.tensor([[0, 0, 1], [0, 0, 1]], device=device)
        a = torch.sparse_coo_tensor(i, v, (2, 2))

        for total in (a.sum(), torch.sparse.sum(a), torch.sum(a), a.sum(dim=(0, 1))):
            assert not getattr(total, "is_sparse", False)
            _check_device(total, device)
            assert total.item() == pytest.approx(4.0, abs=1e-12)
            (gv,) = torch.autograd.grad(total, v)
            _check_device(gv, device)
            np.testing.assert_allclose(gv.detach().cpu().numpy(), [1.0, 1.0, 1.0])

        for total_f32 in (a.sum(dtype=torch.float32), torch.sparse.sum(a, dtype=torch.float32)):
            assert not getattr(total_f32, "is_sparse", False)
            _check_device(total_f32, device)
            assert total_f32.dtype == torch.float32
            assert total_f32.item() == pytest.approx(4.0, abs=1e-6)

        row_sum = torch.sparse.sum(a, dim=0)
        assert getattr(row_sum, "is_sparse", False)
        row_dense = row_sum.to_dense()
        _check_device(row_dense, device)
        np.testing.assert_allclose(row_dense.detach().cpu().numpy(), [1.0, 3.0])
        coal = row_sum.coalesce()
        c_idx = coal.indices()
        c_val = coal.values()
        _check_device(c_idx, device)
        _check_device(c_val, device)
        assert c_idx.detach().cpu().tolist() == [[0, 1]]
        np.testing.assert_allclose(c_val.detach().cpu().numpy(), [1.0, 3.0])


@pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")
def test_18407_hybrid_coo_explicit_cuda_placement():
    with jt.flag_scope(use_cuda=0), forbid_backend_fallbacks():
        i = torch.tensor([[0, 0, 1], [1, 1, 0]], device="cpu")
        v = torch.tensor(
            [[2.0, 20.0], [3.0, 30.0], [-4.0, -40.0]],
            dtype=torch.float64,
            device="cpu",
        )
        hybrid = torch.sparse_coo_tensor(i, v, (2, 2, 2), device="cuda:0")
        out = hybrid.to_dense()
        assert out.device == torch.device("cuda:0")
        out.sync()
        assert out.location() == "device"
        expected = np.array(
            [[[0.0, 0.0], [5.0, 50.0]], [[-4.0, -40.0], [0.0, 0.0]]],
            dtype=np.float64,
        )
        np.testing.assert_allclose(out.detach().cpu().numpy(), expected)
