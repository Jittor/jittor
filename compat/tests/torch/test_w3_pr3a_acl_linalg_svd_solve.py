"""Native FP32 linalg. Recovery and policy tests live in test_linalg_svd_solve_precision."""
import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def acl_only(monkeypatch):
    if not jt.compiler.has_acl or not jt.core.backend_device_name("acl").startswith("Ascend910B"):
        pytest.skip("requires Ascend 910B")

    def reject(*args, **kwargs):
        pytest.fail("unexpected host linalg callback")

    monkeypatch.setattr(jt, "numpy_code", reject)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)


def host(x):
    assert x.placement_backend == 2
    return x.detach().cpu().numpy()


def tensor(x, grad=False):
    return torch.tensor(x, device="npu", requires_grad=grad)


def close(x, y, tol=1e-5):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (2, 3, 5), (2, 1, 5, 3),
                                   (1, 4), (3, 0), (0, 3), (0, 4, 2)])
@pytest.mark.parametrize("full", [True, False])
def test_svd(shape, full):
    a = np.random.RandomState(8).randn(*shape).astype("f")
    m, n = shape[-2:]
    k = min(m, n)
    with torch.no_grad():
        x = tensor(a.swapaxes(-1, -2).copy()).transpose(-1, -2)
        u, s, vh = map(host, torch.linalg.svd(x, full_matrices=full))
        assert u.shape == shape[:-2] + (m, m if full else k)
        assert vh.shape == shape[:-2] + (n if full else k, n)
        close(s, np.linalg.svd(a, compute_uv=False))
        close((u[..., :k] * s[..., None, :]) @ vh[..., :k, :], a)
        for basis in (u, vh.swapaxes(-1, -2)):
            gram = basis.swapaxes(-1, -2) @ basis
            close(gram, np.broadcast_to(np.eye(gram.shape[-1]), gram.shape))
        uz, values, vz = jt.linalg.svd(x, full_matrices=full, compute_uv=False)
        close(host(values), s)
        close(host(uz), np.zeros_like(u))
        close(host(vz), np.zeros_like(vh))
        close(host(torch.linalg.svdvals(x)), s)


@pytest.mark.parametrize("shape", [(5, 3), (2, 3, 5)])
@pytest.mark.parametrize("full", [False, True])
def test_svd_grad(shape, full):
    rng = np.random.RandomState(9)
    a = rng.randn(*shape).astype("f")
    w = rng.randn(*shape).astype("f")
    x = tensor(a, True)
    u, s, vh = torch.linalg.svd(x, full_matrices=full)
    k = min(shape[-2:])
    # Differential of reconstruction is identity, exercises all three outputs.
    y = (u[..., :k] * s.unsqueeze(-2)) @ vh[..., :k, :]
    (y * tensor(w)).sum().backward()
    close(host(x.grad), w, 5e-5)
    x = tensor(a, True)
    s = jt.linalg.svd(x, compute_uv=False).S
    (s * s).sum().backward()
    close(host(x.grad), 2 * a)


@pytest.mark.parametrize("shape,columns", [((4, 4), None), ((4, 4), 3),
                                          ((2, 4, 4), 2), ((2, 4, 4), None),
                                          ((2, 64, 64), 8)])
def test_solve_grad(shape, columns):
    rng = np.random.RandomState(5)
    n = shape[-1]
    a = rng.randn(*shape).astype("f") + n * np.eye(n, dtype="f")
    b = rng.randn(*shape[:-1], columns or 1).astype("f")
    x = tensor(a.swapaxes(-1, -2).copy(), True)
    y = tensor(b if columns else b[..., 0], True)
    z = torch.linalg.solve(x.transpose(-1, -2), y)
    ref = np.linalg.solve(a, b)
    z.sum().backward()
    out = host(z).reshape(b.shape)
    close(out, ref)
    close(a @ out, b)
    db = np.linalg.solve(a.swapaxes(-1, -2), np.ones_like(b))
    close(host(y.grad).reshape(b.shape), db)
    close(host(x.grad), -ref @ db.swapaxes(-1, -2))


def test_solve_broadcast():
    a = np.array([[0., 2.], [2., 4.]], dtype="f")
    b = np.arange(12, dtype="f").reshape(2, 2, 3)
    close(host(torch.linalg.solve(tensor(a), tensor(b))), np.linalg.solve(a[None], b))


@pytest.mark.parametrize("k", [0, 1])
def test_qr_condition_is_invariant_to_column_units(k):
    t = 2. ** -60
    a = np.array([[[1., 0.], [0., t]],
                  [[2 * t, 1 / t], [t, 3 / t]]], "f")
    expected = np.array([[[1.], [1.]], [[1 / t], [t]]], "f")[:, :, :k]
    x = torch.linalg.solve(tensor(a), tensor(a @ expected))
    np.testing.assert_allclose(host(x), expected, atol=0., rtol=1e-5)


def test_large_batch(monkeypatch):
    from jittor.linalg import solving

    def reject_repair(*args):
        pytest.fail("well-conditioned workload entered host precision repair")

    monkeypatch.setattr(solving, "_checked_solve_fp32", reject_repair)
    rng = np.random.RandomState(17)
    a = rng.randn(16, 128, 128).astype("f") + 128 * np.eye(128, dtype="f")
    b = rng.randn(16, 128, 64).astype("f")
    with torch.no_grad():
        x = tensor(a)
        z = host(torch.linalg.solve(x, tensor(b)))
        close(z, np.linalg.solve(a, b))
        close(a @ z, b)
        u, s, vh = map(host, torch.linalg.svd(x, full_matrices=False))
        close(s, np.linalg.svd(a, compute_uv=False))
        close((u * s[:, None, :]) @ vh, a, 5e-4)
        eye = np.broadcast_to(np.eye(128), a.shape)
        close(u.swapaxes(-1, -2) @ u, eye)
        close(vh @ vh.swapaxes(-1, -2), eye)


@pytest.mark.parametrize("some", [False, True])
def test_legacy_values_only(some):
    a = np.arange(24, dtype="f").reshape(2, 4, 3)
    u, s, v = torch.svd(tensor(a), some=some, compute_uv=False)
    close(host(u), np.zeros((2, 4, 4)))
    close(host(v), np.zeros((2, 3, 3)))
    close(host(s), np.linalg.svd(a, compute_uv=False))


def test_repeated_and_zero_singular_values():
    a = np.diag(np.array([3., 3., 1., 0.], dtype="f"))
    x = tensor(a, True)
    s = torch.linalg.svdvals(x)
    (s * s).sum().backward()
    close(host(x.grad), 2 * a)


def test_solve_zero_diagonal_and_empty():
    a = np.roll(np.eye(32, dtype="f"), 1, axis=0)
    b = np.arange(32, dtype="f")
    close(host(torch.linalg.solve(tensor(a), tensor(b))), a.T @ b)
    assert host(torch.linalg.solve(tensor(a), tensor(np.empty((32, 0), "f")))).shape == (32, 0)


def test_zero_solution_column():
    a = np.eye(32, dtype="f")
    b = np.ones((32, 2), dtype="f")
    b[:, 0] = 0
    close(host(torch.linalg.solve(tensor(a), tensor(b))), b)


def test_right_solve_grad():
    a = np.array([[3., 1.], [-1., 4.]], "f")
    b = np.arange(6, dtype="f").reshape(3, 2)
    x, y = tensor(a, True), tensor(b, True)
    z = torch.linalg.solve(x, y, left=False)
    z.sum().backward()
    ref = b @ np.linalg.inv(a)
    db = np.ones_like(b) @ np.linalg.inv(a).T
    close(host(z), ref)
    close(host(y.grad), db)
    close(host(x.grad), -ref.T @ db)


@pytest.mark.parametrize("batch,m,n", [(4, 40, 32), (5, 32, 40), (7, 36, 33)])
@pytest.mark.parametrize("full", [False, True])
def test_stream_ordering(batch, m, n, full):
    rng = np.random.RandomState(70)
    k = min(m, n)
    with torch.no_grad():
        for _ in range(3):
            a = rng.randn(batch, m, n).astype("f")
            x = tensor(a) * 0.5
            u, s, vh = torch.linalg.svd(x, full_matrices=full)
            rebuilt = (u[..., :k] * s.unsqueeze(-2)) @ vh[..., :k, :]
            values = jt.linalg.svd(x, full_matrices=full, compute_uv=False).S * 2
            close(host(rebuilt), a * .5, 3e-5)
            close(host(values), np.linalg.svd(a, compute_uv=False))


def test_svd_graph_replay():
    from jittor._runtime.graph_replay import GraphReplay

    class Values(jt.Module):
        def execute(self, a):
            return jt.linalg.svdvals(a * .5) * 2

    replay = GraphReplay(Values())
    try:
        hits = []
        with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
            for step in range(7):
                a = np.random.RandomState(step).randn(5, 32, 33).astype("f")
                x = tensor(a)
                x.sync(True, False)
                close(host(replay(x)), np.linalg.svd(a, compute_uv=False))
                hits.append(replay.stats["graph"])
        assert hits[-1] >= 2 and hits[-1] > hits[-2], replay.stats
    finally:
        replay.invalidate()


def test_reference_device_after_switch():
    a = tensor(np.eye(32, dtype="f"))
    b = tensor(np.ones((32, 1), dtype="f"))
    empty = tensor(np.empty((0, 3), dtype="f"))
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        close(host(torch.linalg.solve(a, b)), np.ones((32, 1)))
        close(host(torch.linalg.svd(empty, full_matrices=True).Vh), np.eye(3))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64,
                                   torch.complex64, torch.complex128])
def test_fp32_runners_decline_other_dtypes(dtype):
    from jittor._runtime.dispatch import select_kernel

    x = tensor(np.eye(3, dtype="f")).to(dtype=dtype)
    assert select_kernel("linalg_solve", x, x) is None
    for name in ("linalg.svd_reduced", "linalg.svd_full", "linalg.svd_values"):
        assert select_kernel(name, x) is None
