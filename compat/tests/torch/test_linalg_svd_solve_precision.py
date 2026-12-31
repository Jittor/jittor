"""CPU reference checks and legacy SVD contracts shared across builds."""
import numpy as np
import pytest
import torch

import jittor as jt
from jittor.linalg.solving import _checked_solve_fp32
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("dtype,real", [(np.complex64, torch.float32),
                                        (np.complex128, torch.float64)])
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_legacy_svd_values_real(device, dtype, real):
    if device == "npu" and not jt.compiler.has_acl:
        pytest.skip("requires ACL")
    a = np.array([[3j, 0], [0, 2], [0, 0]], dtype=dtype)
    with jt.flag_scope(use_cuda=int(device == "npu")), torch.no_grad(), forbid_backend_fallbacks():
        u, s, v = torch.svd(torch.tensor(a, device=device), compute_uv=False)
        assert s.dtype == real
        assert s.device.type == device
        assert u.dtype == v.dtype == getattr(torch, np.dtype(dtype).name)
        np.testing.assert_array_equal(u.cpu().numpy(), np.zeros((3, 3)))
        np.testing.assert_array_equal(v.cpu().numpy(), np.zeros((2, 2)))
        np.testing.assert_allclose(s.cpu().numpy(), [3, 2])
        jt.sync_all(True)


@pytest.mark.parametrize("factor,values", [(1., [1., 2**26, -2**26]),
                                           (1.5, [1., 2.4e38, -1.6e38])])
def test_cancellation_reference(factor, values):
    a = np.eye(32, dtype="f")
    a[0, 1] = a[1, 2] = -factor
    b = np.zeros((32, 1), dtype="f")
    b[:3, 0] = values
    expected = np.linalg.solve(a.astype("d"), b)
    np.testing.assert_allclose(_checked_solve_fp32(a, b), expected, rtol=1e-6)
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        x = torch.linalg.solve(torch.tensor(a), torch.tensor(b))
        np.testing.assert_allclose(x.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("k", [0, 1])
def test_exact_rank_check(k):
    a = np.array([[-4, -5, 5], [6, 1, -4], [2, -4, 1]], dtype="f")
    b = np.ones((3, k), dtype="f")
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        _checked_solve_fp32(a, b)
    a[-1, -1] = np.nextafter(np.float32(1), np.float32(2))
    np.testing.assert_allclose(_checked_solve_fp32(a, b),
                               np.linalg.solve(a.astype("d"), b), rtol=1e-6)


def test_empty_rhs_exactly_singular():
    a = np.array([[1., 2.], [2., 4.]], dtype="f")
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        _checked_solve_fp32(a, np.empty((2, 0), dtype="f"))


_DEPENDENT = {
    "multiple": [[1, 2], [2, 4]],
    "row-sum": [[-4, -5, 5], [6, 1, -4], [2, -4, 1]],
    "scaled": [[5, 6, 3072], [4, -1, -2048], [9, 5, 1024]],
    "near-dependent": [[6, 6004, 3], [5, 4996, -4], [11, 11000, -1]],
}


def _recovery_case(name):
    if name.startswith("jacobi"):
        scale = 2. ** -80 if name == "jacobi-small" else 1.
        factor = 1.5 if name == "jacobi-large" else 1.
        a = np.eye(32, dtype="f") * scale
        a[0, 1] = a[1, 2] = -factor * scale
        b = np.zeros((32, 1), dtype="f")
        b[:3, 0] = {
            "jacobi": [1., 2.**26, -2.**26],
            "jacobi-small": [scale, 1., -1.],
            "jacobi-large": [1., 2.4e38, -1.6e38],
        }[name]
        return a, b
    if name == "qr":
        return (np.array([[1, 0, 0], [1, 1, 1], [-1, 1, -1]], "f"),
                np.array([[1], [2.**26], [-2.**26]], "f"))
    a = np.array([[-4, -5, 5], [6, 1, -4], [2, -4, 1]], "f")
    if name == "ill-conditioned":
        a[-1, -1] = np.nextafter(np.float32(1), np.float32(2))
        return np.stack([np.eye(3, dtype="f"), a]), np.ones((2, 3, 1), "f")
    if name in ("tiny-row", "tiny-row-empty"):
        t = 2. ** -60
        b = np.array([[1.], [t]], "f")
        return np.array([[1., 1.], [0., t]], "f"), b[:, :0] if name.endswith("empty") else b
    if name == "zero-diagonal":
        a = np.roll(np.eye(32, dtype="f"), 1, axis=0)
        a[0] = a[1]
        return a, np.arange(32, dtype="f")[:, None]
    matrix, rhs = name.rsplit("-", 1)
    a = np.array(_DEPENDENT[matrix], "f")
    b = np.zeros((len(a), 0 if rhs == "empty" else 1), "f")
    if rhs == "nonzero":
        b[0, 0] = 1
    return a, b


_RECOVERABLE = ("jacobi", "jacobi-small", "jacobi-large", "qr", "ill-conditioned",
                "tiny-row", "tiny-row-empty")
_SINGULAR = ("zero-diagonal",) + tuple(
    f"{matrix}-{rhs}" for matrix in _DEPENDENT for rhs in ("zero", "nonzero", "empty")
)


@pytest.mark.parametrize("case", _RECOVERABLE + _SINGULAR)
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_checked_solve_recovery(case, device):
    a, b = _recovery_case(case)
    if device == "cpu":
        def solve():
            return _checked_solve_fp32(a, b)
    else:
        if not jt.compiler.has_acl or not jt.core.backend_device_name("acl").startswith("Ascend910B"):
            pytest.skip("requires Ascend 910B")
        def solve():
            x = torch.linalg.solve(torch.tensor(a, device=device), torch.tensor(b, device=device))
            return x.cpu().numpy()

    with jt.flag_scope(use_cuda=int(device == "npu")), torch.no_grad():
        before = jt.core.backend_fallback_count()
        if device == "npu":
            with pytest.raises(RuntimeError, match="Backend fallback: op=linalg.solve"):
                with forbid_backend_fallbacks():
                    solve()
            assert jt.core.backend_fallback_count() == before + 1
        with jt.runtime.scope(backend_fallback="allow"):
            if case in _SINGULAR:
                with pytest.raises(np.linalg.LinAlgError, match="Singular"):
                    solve()
            else:
                x = solve()
                assert np.isfinite(x).all()
                np.testing.assert_allclose(x, np.linalg.solve(a.astype("d"), b), rtol=1e-6)
        assert jt.core.backend_fallback_count() == before + (2 if device == "npu" else 0)


def test_dense_singular_recovery():
    a = np.random.RandomState(21).randint(-100, 101, (96, 96)).astype("f")
    a[-1] = a[0] + a[1]
    b = np.ones((96, 1), dtype="f")
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        _checked_solve_fp32(a, b)


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_extreme_equation_scales(k, device):
    t = 2. ** -60
    # Include both a small independent row and very different equation units.
    a = np.array([[[1., 0.], [0., t]],
                  [[3 * t, t], [1 / t, 2 / t]],
                  [[1., 1.], [0., t]]], "f")
    expected = np.array([[[1.], [1.]], [[1.], [2.]], [[0.], [1.]]], "f")[:, :, :k]
    b = a @ expected
    if device == "cpu":
        result = _checked_solve_fp32(a, b)
    else:
        if not jt.compiler.has_acl or not jt.core.backend_device_name("acl").startswith("Ascend910B"):
            pytest.skip("requires Ascend 910B")
        with jt.flag_scope(use_cuda=1), torch.no_grad(), jt.runtime.scope(backend_fallback="allow"):
            result = torch.linalg.solve(torch.tensor(a, device=device),
                                        torch.tensor(b, device=device)).cpu().numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", ["tri64", "nontri_2m60"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_invertible_numerically_rank_deficient(name, batched, k, device):
    if name == "tri64":
        a = np.eye(64, dtype="f") + 2 * np.eye(64, k=1, dtype="f")
    else:
        a = np.array([[1., 1., 0.], [1., 1., 2.**-60], [0., 1., 1.]], "f")
    if batched:
        a = np.stack([np.eye(len(a), dtype="f"), a])
    b = a[..., :k].copy()
    expected = np.zeros_like(b)
    expected[..., 0, :] = 1
    _check_solve_result(a, b, expected, device)


def _check_solve_result(a, b, expected, device):
    if device == "npu" and not jt.compiler.has_acl:
        pytest.skip("requires ACL")

    def check(solve):
        if expected is None:
            with pytest.raises(np.linalg.LinAlgError, match="Singular"):
                solve()
        else:
            np.testing.assert_array_equal(solve(), expected)

    if device == "cpu":
        check(lambda: _checked_solve_fp32(a, b))
    with jt.flag_scope(use_cuda=int(device == "npu")), torch.no_grad(), jt.runtime.scope(
            backend_fallback="allow"):
        check(lambda: torch.linalg.solve(torch.tensor(a, device=device),
                                         torch.tensor(b, device=device)).cpu().numpy())


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("case", ["nan_A", "inf_A", "nan_A_empty", "nan_B",
                                  "mixed_nan_ok", "mixed_nan_sing"])
def test_nonfinite_solve_slices(case, device):
    # PyTorch 2.11 propagates NaN throughout the affected solution column.
    identity = np.eye(2, dtype="f")
    a = identity.copy()
    a[0, 0] = np.nan
    b = np.ones((2, 1), dtype="f")
    expected = np.full_like(b, np.nan)
    if case == "inf_A":
        a[0, 0] = np.inf
        expected = np.array([[0.], [1.]], "f")
    elif case == "nan_A_empty":
        b = expected = np.empty((2, 0), dtype="f")
    elif case == "nan_B":
        a = identity
        b[0, 0] = np.nan
    elif case.startswith("mixed"):
        ok = case == "mixed_nan_ok"
        a = np.stack([a, identity if ok else np.array([[1., 2.], [2., 4.]], "f")])
        expected = np.stack([expected, b]) if ok else None
        b = np.stack([b, b])
    _check_solve_result(a, b, expected, device)


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("n", [512, 513])
@pytest.mark.parametrize("k", [0, 1])
def test_padded_singular_solve(n, k, device):
    a = np.eye(n, dtype="f")
    a[:3, :3] = _DEPENDENT["near-dependent"]
    _check_solve_result(a, np.eye(n, k, dtype="f"), None, device)


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_singular_coefficients_with_nonfinite_rhs(value, device):
    a = np.array([[22., 22.], [15., 15.]], dtype="f")
    b = np.array([[value], [0.]], dtype="f")
    _check_solve_result(a, b, None, device)


def test_modular_rank_nonnegative_exponents(monkeypatch):
    from jittor.linalg import solving

    def checked_pow(base, exponent, modulus):
        assert exponent >= 0
        return pow(base, exponent, modulus)

    monkeypatch.setattr(solving, "pow", checked_pow, raising=False)
    # Force a pivot swap and elimination with both signs of binary exponent.
    a = np.array([[0., 1., 0.], [2.**-149, 0., 1.], [2.**-149, 1., 2.**100]], "f")
    assert solving._is_full_rank_mod_p(a, 2147483647)
    a[2] = a[1]
    assert not solving._is_full_rank_mod_p(a, 2147483647)
