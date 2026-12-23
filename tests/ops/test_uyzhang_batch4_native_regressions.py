"""Regression tests for native Jittor core/complex/distributions fixes (#18394, #18395, #18396, #18399)."""

from contextlib import nullcontext
import math
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.distributions import Categorical, OneHotCategorical


def _devices():
    return ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


def _guard(device):
    return forbid_backend_fallbacks() if device == "cuda" else nullcontext()


def _to_device(arr, device):
    return arr.cuda() if device == "cuda" else arr


def _check_device(var, device):
    if device == "cuda":
        var.sync()
        assert var.location() == "device"


@pytest.mark.parametrize("device", _devices())
def test_18394_categorical_log_prob_broadcasting_and_entropy(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        probs = _to_device(
            jt.array(
                [[[0.8, 0.2], [0.3, 0.7]], [[0.4, 0.6], [0.1, 0.9]]],
                dtype="float32",
            ),
            device,
        )
        dist = Categorical(probs=probs)

        val_2x1 = _to_device(jt.array([[0], [1]], dtype="int64"), device)
        lp_2x1 = dist.log_prob(val_2x1)
        _check_device(lp_2x1, device)
        expected_2x1 = np.log(np.array([[0.8, 0.3], [0.6, 0.9]], dtype=np.float32))
        assert tuple(lp_2x1.shape) == (2, 2)
        np.testing.assert_allclose(lp_2x1.numpy(), expected_2x1, rtol=1e-5, atol=1e-5)

        val_2 = _to_device(jt.array([0, 1], dtype="int64"), device)
        lp_2 = dist.log_prob(val_2)
        _check_device(lp_2, device)
        expected_2 = np.log(np.array([[0.8, 0.7], [0.4, 0.9]], dtype=np.float32))
        assert tuple(lp_2.shape) == (2, 2)
        np.testing.assert_allclose(lp_2.numpy(), expected_2, rtol=1e-5, atol=1e-5)

        logits = _to_device(jt.array([0.0, -float("inf")], dtype="float32"), device)
        ent_cat = Categorical(logits=logits).entropy()
        ent_oh = OneHotCategorical(logits=logits).entropy()
        _check_device(ent_cat, device)
        _check_device(ent_oh, device)
        assert float(ent_cat.item()) == pytest.approx(0.0, abs=1e-6)
        assert float(ent_oh.item()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18394_native_logsumexp_infinite_maxima(device):
    inf = float("inf")
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        x = _to_device(
            jt.array([[-inf, inf, 1.0], [-inf, 2.0, 1.0]], dtype="float32"),
            device,
        )
        out0 = jt.nn.logsumexp(x, 0)
        _check_device(out0, device)
        got0 = out0.numpy()
        assert np.isneginf(got0[0])
        assert np.isposinf(got0[1])
        assert got0[2] == pytest.approx(1.0 + math.log(2.0), rel=1e-5, abs=1e-5)

        x_last = _to_device(
            jt.array([[-inf, -inf], [inf, 2.0], [1.0, 1.0]], dtype="float32"),
            device,
        )
        out1 = jt.nn.logsumexp(x_last, 1)
        _check_device(out1, device)
        got1 = out1.numpy()
        assert np.isneginf(got1[0])
        assert np.isposinf(got1[1])
        assert got1[2] == pytest.approx(1.0 + math.log(2.0), rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype,t,rtol",
    [
        ("complex64", 3.0e38, 1e-5),
        ("complex128", 1.5e308, 1e-12),
    ],
)
def test_18395_complex_large_magnitude_div_log_sqrt(device, dtype, t, rtol):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        a = _to_device(jt.array([complex(t, t), complex(-t, t), complex(-t, -t)], dtype=dtype), device)
        b = _to_device(jt.array([complex(t, -t), complex(t, t), complex(t, -t)], dtype=dtype), device)

        div = a / b
        lg = jt.log(a)
        sq = jt.sqrt(a)
        for v in (div, lg, sq):
            _check_device(v, device)

        div_np = div.numpy()
        lg_np = lg.numpy()
        sq_np = sq.numpy()
        assert np.all(np.isfinite(div_np))
        assert np.all(np.isfinite(lg_np))
        assert np.all(np.isfinite(sq_np))

        expected_div = np.array([1j, 1j, -1j], dtype=np.complex128)
        np.testing.assert_allclose(div_np, expected_div, rtol=rtol, atol=rtol)

        expected_log = np.array(
            [
                complex(math.log(t) + 0.5 * math.log(2.0), math.pi / 4.0),
                complex(math.log(t) + 0.5 * math.log(2.0), 3.0 * math.pi / 4.0),
                complex(math.log(t) + 0.5 * math.log(2.0), -3.0 * math.pi / 4.0),
            ],
            dtype=np.complex128,
        )
        np.testing.assert_allclose(lg_np, expected_log, rtol=rtol, atol=rtol)

        s = math.sqrt(t)
        expected_sqrt = np.array(
            [
                s * np.sqrt(1.0 + 1.0j),
                s * np.sqrt(-1.0 + 1.0j),
                s * np.sqrt(-1.0 - 1.0j),
            ],
            dtype=np.complex128,
        )
        np.testing.assert_allclose(sq_np, expected_sqrt, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("device", _devices())
def test_18396_int64_round_and_mixed_dtype_searchsorted(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        vals = np.array([2**53 + 1, -(2**53 + 1), 2**62 + 1, 2**53], dtype=np.int64)
        a = _to_device(jt.array(vals, dtype="int64"), device)
        for fn in (jt.round, jt.floor, jt.ceil):
            out = fn(a)
            _check_device(out, device)
            assert str(out.dtype) == "int64"
            assert out.numpy().tolist() == vals.tolist()

        # Floating round control (round-to-even)
        f = _to_device(jt.array([0.5, 1.5, 2.5, -1.5], dtype="float64"), device)
        rf = jt.round(f)
        _check_device(rf, device)
        np.testing.assert_allclose(rf.numpy(), [0.0, 2.0, 2.0, -2.0])

        # Mixed-dtype searchsorted
        bounds = _to_device(jt.array([-2, -1, 0, 1, 2], dtype="int64"), device)
        queries = _to_device(jt.array([-1.5, -0.5, 0.5, 1.5], dtype="float64"), device)
        left = jt.searchsorted(bounds, queries)
        right = jt.searchsorted(bounds, queries, right=True)
        _check_device(left, device)
        _check_device(right, device)
        assert left.numpy().tolist() == [1, 2, 3, 4]
        assert right.numpy().tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("device", _devices())
def test_18399_native_view_as_real_aliasing_and_grad(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        # 1. Stale read / clone / second view / detached alias before syncing writer
        x = _to_device(jt.array([1 + 2j, 3 + 4j, -5 + 6j], dtype="complex64"), device)
        r = jt.nn.view_as_real(x)
        d = x.detach()
        x.sync()
        r.sync()
        r[1, 0] = -9.0
        inc = _to_device(jt.array([1, 1, 1], dtype="complex64"), device)
        out = x + inc
        cloned = x.clone()
        r2 = jt.nn.view_as_real(x)
        d_out = d + inc
        for v in (out, cloned, r2, d_out):
            _check_device(v, device)
        expected_inc = np.array([2 + 2j, -8 + 4j, -4 + 6j], dtype=np.complex64)
        np.testing.assert_allclose(out.numpy(), expected_inc)
        np.testing.assert_allclose(cloned.numpy(), np.array([1 + 2j, -9 + 4j, -5 + 6j], dtype=np.complex64))
        assert float(r2[1, 0].item()) == pytest.approx(-9.0)
        np.testing.assert_allclose(d_out.numpy(), expected_inc)
        r.sync()
        np.testing.assert_allclose(out.numpy(), expected_inc)

        # 2. Earlier view write must not replay over a later complex write
        x2 = _to_device(jt.array([1 + 2j, 3 + 4j, -5 + 6j], dtype="complex64"), device)
        r_w = jt.nn.view_as_real(x2)
        x2.sync()
        r_w.sync()
        r_w[1, 0] = -9.0
        x2[1:2] = _to_device(jt.array([17 + 8j], dtype="complex64"), device)
        x2.sync()
        r_w.sync()
        _check_device(x2, device)
        np.testing.assert_allclose(x2.numpy(), np.array([1 + 2j, 17 + 8j, -5 + 6j], dtype=np.complex64))

        # 3. Autograd through native view_as_real must remain intact
        xg = _to_device(jt.array([1 + 2j, 3 + 4j], dtype="complex64"), device)
        xg.start_grad()
        loss = (jt.nn.view_as_real(xg) * _to_device(jt.array([[2.0, 3.0], [4.0, 5.0]], dtype="float32"), device)).sum()
        g = jt.grad(loss, xg)
        _check_device(g, device)
        np.testing.assert_allclose(g.numpy(), np.array([2 + 3j, 4 + 5j], dtype=np.complex64))


@pytest.mark.parametrize("device", _devices())
def test_detached_index_writes_preserve_previous_readers(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        for dtype in ("complex64", "complex128"):
            for writer in ("view", "base", "detached"):
                for materialized in (False, True):
                    base = _to_device(jt.array([1 + 2j, 3 + 4j], dtype=dtype), device)
                    view = jt.nn.view_as_real(base)
                    alias = base.detach()
                    if materialized:
                        base.sync()
                        view.sync()
                        alias.sync()
                    inc = _to_device(jt.array([1, 1], dtype=dtype), device)
                    earlier = (alias if writer != "detached" else base) + inc
                    snapshot = alias.clone()
                    unrelated = _to_device(jt.arange(7, dtype="float32"), device) * 3
                    deferred = not unrelated.is_finished
                    if writer == "view":
                        view[1, 0] = -9.0
                    else:
                        target = alias if writer == "detached" else base
                        target[1:2] = _to_device(jt.array([-9 + 4j], dtype=dtype), device)
                    if deferred:
                        assert not unrelated.is_finished
                    other = (base if writer == "detached" else alias) + inc
                    for value in (other, earlier, snapshot, base, alias, view):
                        _check_device(value, device)
                    np.testing.assert_array_equal(other.numpy(), [2 + 2j, -8 + 4j])
                    np.testing.assert_array_equal(earlier.numpy(), [2 + 2j, 4 + 4j])
                    np.testing.assert_array_equal(snapshot.numpy(), [1 + 2j, 3 + 4j])
                    np.testing.assert_array_equal(base.numpy(), [1 + 2j, -9 + 4j])
                    np.testing.assert_array_equal(alias.numpy(), base.numpy())
                    np.testing.assert_array_equal(view.numpy(), [[1, 2], [-9, 4]])
                    assert alias._storage_address == base._storage_address


@pytest.mark.parametrize("device", _devices())
def test_detached_reshape_tracks_indexed_writes_and_rhs_gradient(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        root = _to_device(jt.array([1., 2., 3., 4.], dtype="float32"), device)
        matrix = root.reshape(2, 2)
        alias = matrix.detach()
        prior = alias * 2
        rhs = _to_device(jt.array([[6., 7.]], dtype="float32"), device)
        rhs.start_grad()
        version = alias._autograd_version()
        matrix[:1] = rhs
        current = alias + 1
        for value in (current, prior, matrix, root):
            _check_device(value, device)
        np.testing.assert_array_equal(current.numpy(), [[7, 8], [4, 5]])
        np.testing.assert_array_equal(prior.numpy(), [[2, 4], [6, 8]])
        np.testing.assert_array_equal(root.numpy(), [6, 7, 3, 4])
        assert alias._autograd_version() == matrix._autograd_version() == version + 1
        gradient = jt.grad((matrix * 2).sum(), rhs)
        _check_device(gradient, device)
        np.testing.assert_array_equal(gradient.numpy(), [[2, 2]])
