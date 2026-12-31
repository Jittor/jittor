"""ACL native index_add, broadcast-reduced scatter_add, on-device scatter_reduce,
and non-contiguous ConvTranspose2d admission."""

import numpy as np
import pytest

import jittor as jt

from _helpers import capability
from jittor._runtime.dispatch import select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels import neural, tensor as acl_tensor


@pytest.fixture(autouse=True)
def acl_device():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_cuda=1, acl_allow_hf32=0), forbid_backend_fallbacks():
        yield
    assert jt.core.backend_fallback_count() == before


def _np_scatter_reduce(x_np, dim, idx_np, src_np, reduce, include_self):
    out = x_np.astype(np.float64).copy()
    groups = {}
    for coord in np.ndindex(*idx_np.shape):
        dst = list(coord)
        dst[dim] = int(idx_np[coord])
        dst = tuple(dst)
        groups.setdefault(dst, []).append(float(src_np[coord]))
    for dst, vals in groups.items():
        all_vals = ([float(out[dst])] + vals) if include_self else vals
        if reduce in ("sum", "add"):
            out[dst] = sum(all_vals)
        elif reduce == "mean":
            out[dst] = sum(all_vals) / len(all_vals)
        elif reduce in ("prod", "multiply"):
            prod = 1.0
            for v in all_vals:
                prod *= v
            out[dst] = prod
        elif reduce in ("amax", "max", "maximum"):
            out[dst] = max(all_vals)
        elif reduce in ("amin", "min", "minimum"):
            out[dst] = min(all_vals)
    return out


@pytest.mark.parametrize(
    "dtype,tol",
    [("float32", 1e-4), ("float16", 2e-2), ("bfloat16", 3e-2), ("int32", 0), ("int64", 0)],
)
@pytest.mark.parametrize("dim", [0, 1])
def test_acl_index_add_and_broadcast_reduced_scatter_add_no_input_mutation(dtype, tol, dim):
    if dtype == "bfloat16" and not acl_tensor.supports_bfloat16():
        pytest.skip("bfloat16 unsupported on this Ascend SoC")
    rng = np.random.RandomState(20261223 + dim)
    np_dt = np.float32 if dtype == "bfloat16" else getattr(np, dtype)
    x_np = rng.randint(-5, 6, (12, 10)).astype(np_dt)
    s_np = rng.randint(-5, 6, (25, 10) if dim == 0 else (12, 25)).astype(np_dt)
    ix1_np = rng.randint(0, 12 if dim == 0 else 10, (25,)).astype(np.int64)
    ix_full_np = np.broadcast_to(
        ix1_np[:, None] if dim == 0 else ix1_np[None, :], s_np.shape
    ).copy()
    ref = _np_scatter_reduce(x_np, dim, ix_full_np, s_np, "sum", True)

    x_v = jt.array(x_np).cast(dtype)
    s_v = jt.array(s_np).cast(dtype)
    ix1_v = jt.array(ix1_np)
    x_v.sync(True)

    out_ia = x_v.index_add(dim, ix1_v, s_v)
    exp_lazy = (ix1_v.unsqueeze(1) if dim == 0 else ix1_v.unsqueeze(0)).expand(s_v.shape)
    assert acl_tensor._extract_broadcast_1d_index(exp_lazy, dim) is not None
    out_sa_lazy = x_v.scatter_add(dim, exp_lazy, s_v)

    exp_view = (ix1_v.unsqueeze(1) if dim == 0 else ix1_v.unsqueeze(0)).expand(s_v.shape)
    exp_view.sync(True)
    out_sa_view = x_v.scatter_add(dim, exp_view, s_v)
    jt.sync_all(True)

    # Guard against CANN aclnnIndexAdd in-place mutation of self when out != self.
    np.testing.assert_allclose(x_v.float32().numpy(), x_np, rtol=tol, atol=tol)
    for out in (out_ia, out_sa_lazy, out_sa_view):
        assert out.location() == "device"
        np.testing.assert_allclose(out.float32().numpy(), ref, rtol=tol, atol=tol)


def test_acl_broadcast_reduced_scatter_add_autograd():
    rng = np.random.RandomState(42)
    x_np = rng.randn(8, 6).astype(np.float32)
    s_np = rng.randn(15, 6).astype(np.float32)
    seed_np = rng.randn(8, 6).astype(np.float32)
    ix1_np = rng.randint(0, 8, (15,)).astype(np.int64)

    x_v = jt.array(x_np).start_grad()
    s_v = jt.array(s_np).start_grad()
    ix1_v = jt.array(ix1_np)
    out = x_v.scatter_add(0, ix1_v.unsqueeze(1).expand(15, 6), s_v)
    gx, gs = jt.grad((out * jt.array(seed_np)).sum(), [x_v, s_v])
    jt.sync_all(True)

    np.testing.assert_allclose(gx.numpy(), seed_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gs.numpy(), seed_np[ix1_np], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("reduce", ["sum", "mean", "prod", "amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize("dtype,tol", [("float32", 1e-4), ("float16", 2e-2), ("bfloat16", 3e-2)])
def test_acl_scatter_reduce_on_device_all_modes(reduce, include_self, dtype, tol):
    if dtype == "bfloat16" and not acl_tensor.supports_bfloat16():
        pytest.skip("bfloat16 unsupported on this Ascend SoC")
    rng = np.random.RandomState(1337)
    np_dt = np.float32 if dtype == "bfloat16" else getattr(np, dtype)
    for shape_x, shape_i, dim in (
        ((10, 5), (24, 5), 0),
        ((10, 1), (30, 1), 0),
        ((10, 6), (20, 4), 0),
    ):
        if reduce == "prod":
            x_np = rng.uniform(0.8, 1.2, shape_x).astype(np_dt)
            s_np = rng.uniform(0.8, 1.2, shape_i).astype(np_dt)
        else:
            x_np = rng.randint(-4, 5, shape_x).astype(np_dt)
            s_np = rng.randint(-4, 5, shape_i).astype(np_dt)
        ix_np = np.clip(
            rng.randint(0, shape_x[dim], shape_i).astype(np.int64),
            0,
            max(shape_x[dim] - 3, 0),
        )
        ref = _np_scatter_reduce(x_np, dim, ix_np, s_np, reduce, include_self)
        with jt.no_grad():
            x_v = jt.array(x_np).cast(dtype)
            x_v.sync(True)
            out = x_v.scatter_reduce(
                dim, jt.array(ix_np), jt.array(s_np).cast(dtype), reduce, include_self=include_self
            )
            out.sync(True)
        assert out.location() == "device"
        np.testing.assert_allclose(x_v.float32().numpy(), x_np, rtol=tol, atol=tol)
        np.testing.assert_allclose(out.float32().numpy(), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("reduce", ["amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_acl_scatter_reduce_extremum_tie_splitting_autograd(reduce, include_self):
    x_np = np.array([[3.0, 1.0], [0.5, 5.0], [4.0, -2.0]], dtype=np.float32)
    s_np = np.array([[3.0, 2.0], [3.0, 2.0], [1.0, 0.0], [2.0, 5.0], [-1.0, 5.0]], dtype=np.float32)
    ix_np = np.array([[0, 0], [0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.int64)
    seed_np = np.array([[1.2, -0.7], [2.4, 0.9], [-1.5, 3.1]], dtype=np.float32)

    x_v = jt.array(x_np).start_grad()
    s_v = jt.array(s_np).start_grad()
    out = x_v.scatter_reduce(0, jt.array(ix_np), s_v, reduce, include_self=include_self)
    gx, gs = jt.grad((out * jt.array(seed_np)).sum(), [x_v, s_v])
    jt.sync_all(True)

    ref_out = _np_scatter_reduce(x_np, 0, ix_np, s_np, reduce, include_self)
    np.testing.assert_allclose(out.numpy(), ref_out, rtol=1e-5, atol=1e-5)
    ref_gx = np.zeros_like(x_np, dtype=np.float64)
    ref_gs = np.zeros_like(s_np, dtype=np.float64)
    for col in range(2):
        for row in range(3):
            src_rows = [r for r in range(5) if ix_np[r, col] == row]
            if not src_rows:
                ref_gx[row, col] = seed_np[row, col]
                continue
            best = ref_out[row, col]
            tied_src = [r for r in src_rows if abs(s_np[r, col] - best) < 1e-6]
            self_tied = include_self and abs(x_np[row, col] - best) < 1e-6
            denom = len(tied_src) + (1 if self_tied else 0)
            if self_tied:
                ref_gx[row, col] = seed_np[row, col] / denom
            for r in tied_src:
                ref_gs[r, col] = seed_np[row, col] / denom
    np.testing.assert_allclose(gx.numpy(), ref_gx, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gs.numpy(), ref_gs, rtol=1e-5, atol=1e-5)


def test_acl_conv_transpose2d_admits_noncontiguous_view():
    rng = np.random.RandomState(2026)
    with jt.no_grad():
        x_nhwc = jt.array(rng.randn(1, 16, 16, 32).astype(np.float32))
        w_t = jt.array(rng.randn(16, 32, 2, 2).astype(np.float32))
        jt.sync_all(True)
        x_view = jt.core.ops.transpose(x_nhwc, (0, 3, 1, 2))
        w_view = jt.core.ops.transpose(w_t, (1, 0, 2, 3))
        assert not x_view._storage_is_contiguous()
        assert not w_view._storage_is_contiguous()
        b = jt.array(rng.randn(16).astype(np.float32))
        assert select_kernel(
            "conv_transpose2d", x_view, w_view, b, (2, 2), (0, 0), (0, 0), (1, 1), 1
        ) is neural.conv_transpose2d_acl
        y_view = jt.nn.conv_transpose2d(x_view, w_view, b, stride=2)
        y_ref = jt.nn.conv_transpose2d(x_view.contiguous(), w_view.contiguous(), b, stride=2)
        jt.sync_all(True)
        assert y_view.location() == "device"
        np.testing.assert_allclose(y_view.numpy(), y_ref.numpy(), rtol=1e-5, atol=1e-5)

    # Verify autograd parity with non-contiguous input & weight on 910B.
    if neural.soc_name().startswith("Ascend910B"):
        x_raw = rng.randn(1, 8, 8, 16).astype(np.float32)
        w_raw = rng.randn(8, 16, 2, 2).astype(np.float32)
        b_raw = rng.randn(8).astype(np.float32)
        seed_raw = rng.randn(1, 8, 16, 16).astype(np.float32)
        x1 = jt.array(x_raw).start_grad()
        w1 = jt.array(w_raw).start_grad()
        b1 = jt.array(b_raw).start_grad()
        jt.sync_all(True)
        y1 = jt.nn.conv_transpose2d(
            jt.core.ops.transpose(x1, (0, 3, 1, 2)),
            jt.core.ops.transpose(w1, (1, 0, 2, 3)),
            b1,
            stride=2,
        )
        gx1, gw1, gb1 = jt.grad((y1 * jt.array(seed_raw)).sum(), [x1, w1, b1])

        x2 = jt.array(x_raw).start_grad()
        w2 = jt.array(w_raw).start_grad()
        b2 = jt.array(b_raw).start_grad()
        y2 = jt.nn.conv_transpose2d(
            jt.core.ops.transpose(x2, (0, 3, 1, 2)).contiguous(),
            jt.core.ops.transpose(w2, (1, 0, 2, 3)).contiguous(),
            b2,
            stride=2,
        )
        gx2, gw2, gb2 = jt.grad((y2 * jt.array(seed_raw)).sum(), [x2, w2, b2])
        jt.sync_all(True)
        np.testing.assert_allclose(y1.numpy(), y2.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gx1.numpy(), gx2.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gw1.numpy(), gw2.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gb1.numpy(), gb2.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "dtype,alpha,tol",
    [
        ("float32", 2.5, 1e-4),
        ("float16", 0.5, 2e-2),
        ("bfloat16", 0.5, 3e-2),
        ("int32", 2, 0),
        ("int64", 2, 0),
    ],
)
def test_acl_index_add_alpha_negative_dim_and_noncontiguous(dtype, alpha, tol):
    if dtype == "bfloat16" and not acl_tensor.supports_bfloat16():
        pytest.skip("bfloat16 unsupported on this Ascend SoC")
    rng = np.random.RandomState(42)
    np_dt = np.float32 if dtype == "bfloat16" else getattr(np, dtype)
    x_np = rng.randint(-3, 4, (5, 7)).astype(np_dt)
    s_np = rng.randint(-3, 4, (5, 9)).astype(np_dt)
    ix_np = np.array([0, 6, 2, 0, 4, 6, 1, 2, 0], dtype=np.int64)
    ref = x_np.astype(np.float64).copy()
    for j, dst in enumerate(ix_np):
        ref[:, dst] += alpha * s_np[:, j]

    with jt.no_grad():
        x_base = jt.array(x_np.T.copy()).cast(dtype)
        s_base = jt.array(s_np.T.copy()).cast(dtype)
        jt.sync_all(True)
        x_nc = jt.core.ops.transpose(x_base, (1, 0))
        s_nc = jt.core.ops.transpose(s_base, (1, 0))
        assert not x_nc._storage_is_contiguous()
        assert not s_nc._storage_is_contiguous()
        out = x_nc.index_add(-1, jt.array(ix_np), s_nc, alpha=alpha)
        out.sync(True)
    assert out.location() == "device"
    assert str(out.dtype).replace("torch.", "") == dtype
    np.testing.assert_allclose(out.float32().numpy(), ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(x_nc.float32().numpy(), x_np, rtol=tol, atol=tol)


@pytest.mark.parametrize("alpha", [1, 2])
def test_acl_stopped_index_add_skips_the_autograd_wrapper(monkeypatch, alpha):
    def unexpected(*args):
        pytest.fail("stopped inputs should use the same emitter without a tape")

    monkeypatch.setattr(acl_tensor.IndexAddACL, "execute", unexpected)
    x = jt.ones((2, 3)).stop_grad()
    src = jt.ones((2, 2)).stop_grad()
    index = jt.array([2, 2], "int64")
    out = jt.index_add(x, -1, index, src, alpha=alpha)
    assert out.is_stop_grad()
    np.testing.assert_array_equal(out.numpy(), [[1, 1, 1 + 2 * alpha]] * 2)


def test_acl_index_add_alpha_autograd():
    rng = np.random.RandomState(77)
    x_np = rng.randn(6, 4).astype(np.float32)
    s_np = rng.randn(10, 4).astype(np.float32)
    ix_np = np.array([0, 3, 0, 5, 2, 3, 1, 5, 0, 4], dtype=np.int32)
    seed_np = rng.randn(6, 4).astype(np.float32)
    alpha = 2.5

    x_v = jt.array(x_np).start_grad()
    s_v = jt.array(s_np).start_grad()
    out = x_v.index_add(0, jt.array(ix_np), s_v, alpha=alpha)
    gx, gs = jt.grad((out * jt.array(seed_np)).sum(), [x_v, s_v])
    jt.sync_all(True)

    np.testing.assert_allclose(gx.numpy(), seed_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gs.numpy(), alpha * seed_np[ix_np], rtol=1e-5, atol=1e-5)


def test_acl_scatter_reduce_under_cpu_frontend_default_device_scope():
    rng = np.random.RandomState(123)
    x_np = rng.randint(-4, 5, (6, 4)).astype(np.float32)
    s_np = rng.randint(-4, 5, (10, 4)).astype(np.float32)
    ix_np = rng.randint(0, 6, (10, 4)).astype(np.int64)
    ref = _np_scatter_reduce(x_np, 0, ix_np, s_np, "amax", False)
    with jt.no_grad():
        # Explicit ACL placement (as in Torch compat CPU-default frontend) while ambient use_cuda=0.
        x_v = jt.array(x_np).to_device(0)
        ix_v = jt.array(ix_np).to_device(0)
        s_v = jt.array(s_np).to_device(0)
        jt.sync_all(True)
        # Also test explicit construction placement under ambient CPU scope.
        with jt.runtime.scope(use_cuda=0):
            # Force explicit ACL placement tag via backend id resolved from live ACL tensor.
            backend_id = jt.core._backend_id_from_name("acl") if hasattr(jt.core, "_backend_id_from_name") else None
            if backend_id is not None:
                tok = jt.core._set_tensor_placement(backend_id, 0)
                prev_c = jt.core._set_construction_placement(backend_id, 0)
                try:
                    x_p = jt.array(x_np)
                    ix_p = jt.array(ix_np)
                    s_p = jt.array(s_np)
                    jt.sync_all(True)
                finally:
                    jt.core._restore_construction_placement(prev_c)
                    jt.core._reset_tensor_placement(tok)
                assert x_p.placement_backend == backend_id
                out = x_p.scatter_reduce(-2, ix_p, s_p, "amax", include_self=False)
                out.sync(True)
                assert out.location() == "device"
                np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=1e-5)
        out2 = x_v.scatter_reduce(-2, ix_v, s_v, "amax", include_self=False)
        out2.sync(True)
    assert out2.location() == "device"
    np.testing.assert_allclose(out2.numpy(), ref, rtol=1e-5, atol=1e-5)


def test_acl_scatter_add_non_trailing_broadcast_1d_index_not_misrouted():
    """Regression: square (N, N) broadcast(idx1d, (N, N), dims=[1]) varies on axis 0,
    so scatter_add(dim=1, ...) must NOT be misrouted to index_add."""
    rng = np.random.RandomState(20261224)
    n = 4
    x_np = rng.randn(n, n).astype(np.float32)
    s_np = rng.randn(n, n).astype(np.float32)
    idx1d_np = np.array([3, 0, 2, 1], dtype=np.int64)
    # Broadcast along axis 1 -> varies along axis 0: idx_full[r, c] == idx1d[r].
    idx_full_np = np.broadcast_to(idx1d_np[:, None], (n, n)).copy()
    ref_dim1 = _np_scatter_reduce(x_np, 1, idx_full_np, s_np, "sum", True)
    ref_dim0 = _np_scatter_reduce(x_np, 0, idx_full_np, s_np, "sum", True)

    with jt.no_grad():
        x_v = jt.array(x_np)
        s_v = jt.array(s_np)
        idx1d_v = jt.array(idx1d_np)
        jt.sync_all(True)

        # Lazy explicit-dims broadcast of rank-1 tensor to square (4, 4).
        idx_bcast_lazy = jt.broadcast(idx1d_v, (n, n), dims=[1])
        assert acl_tensor._extract_broadcast_1d_index(idx_bcast_lazy, 1) is None
        assert acl_tensor._extract_broadcast_1d_index(idx_bcast_lazy, 0) is not None

        out_dim1_lazy = x_v.scatter_add(1, idx_bcast_lazy, s_v)
        out_dim0_lazy = x_v.scatter_add(0, idx_bcast_lazy, s_v)

        idx_bcast_synced = jt.broadcast(idx1d_v, (n, n), dims=[1])
        idx_bcast_synced.sync(True)
        assert acl_tensor._extract_broadcast_1d_index(idx_bcast_synced, 1) is None
        out_dim1_synced = x_v.scatter_add(1, idx_bcast_synced, s_v)
        jt.sync_all(True)

    assert out_dim1_lazy.location() == "device"
    assert out_dim1_synced.location() == "device"
    np.testing.assert_allclose(out_dim1_lazy.numpy(), ref_dim1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_dim1_synced.numpy(), ref_dim1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_dim0_lazy.numpy(), ref_dim0, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("reduce", ["amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_acl_scatter_reduce_extremum_inf_values_autograd(reduce, include_self):
    """Regression: +/-inf in non-tied or winning slots must not produce NaN outputs or grads."""
    inf = float("inf")
    x_np = np.array(
        [[-inf, 1.0], [inf, -inf], [2.0, -3.0]],
        dtype=np.float32,
    )
    s_np = np.array(
        [[-inf, 5.0], [inf, -inf], [3.0, 5.0], [inf, -inf]],
        dtype=np.float32,
    )
    ix_np = np.array([[0, 0], [0, 0], [1, 0], [1, 1]], dtype=np.int64)
    seed_np = np.array([[1.5, -2.0], [0.75, 3.0], [-1.25, 4.0]], dtype=np.float32)

    x_v = jt.array(x_np).start_grad()
    s_v = jt.array(s_np).start_grad()
    out = x_v.scatter_reduce(0, jt.array(ix_np), s_v, reduce, include_self=include_self)
    gx, gs = jt.grad((out * jt.array(seed_np)).sum(), [x_v, s_v])
    jt.sync_all(True)

    ref_out = _np_scatter_reduce(x_np, 0, ix_np, s_np, reduce, include_self)
    out_np = out.numpy()
    assert not np.isnan(out_np).any(), f"NaN in forward output: {out_np}"
    np.testing.assert_allclose(out_np, ref_out, rtol=1e-5, atol=1e-5)

    ref_gx = np.zeros_like(x_np, dtype=np.float64)
    ref_gs = np.zeros_like(s_np, dtype=np.float64)
    for col in range(2):
        for row in range(3):
            src_rows = [r for r in range(4) if ix_np[r, col] == row]
            if not src_rows:
                ref_gx[row, col] = seed_np[row, col]
                continue
            best = ref_out[row, col]
            tied_src = [r for r in src_rows if s_np[r, col] == best]
            self_tied = include_self and (x_np[row, col] == best)
            denom = len(tied_src) + (1 if self_tied else 0)
            if self_tied:
                ref_gx[row, col] = seed_np[row, col] / denom
            for r in tied_src:
                ref_gs[r, col] = seed_np[row, col] / denom

    gx_np = gx.numpy()
    gs_np = gs.numpy()
    assert np.isfinite(gx_np).all(), f"Non-finite gx: {gx_np}"
    assert np.isfinite(gs_np).all(), f"Non-finite gs: {gs_np}"
    np.testing.assert_allclose(gx_np, ref_gx, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gs_np, ref_gs, rtol=1e-5, atol=1e-5)
