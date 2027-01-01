"""Focused regressions for torch.linalg issue batch 38."""
import numpy as np
import pytest
import torch


def _numpy(value):
    return value.detach().cpu().numpy()


def test_complex_spectrum_norm_rank_and_lstsq_contracts():
    matrix = torch.tensor(
        np.array([[1 + 2j, 3 - 1j], [2j, 4], [1 - 1j, 2 + 2j]], dtype=np.complex64)
    )
    singular = torch.linalg.svdvals(matrix)
    assert singular.dtype is torch.float32
    assert torch.linalg.svd(matrix).S.dtype is torch.float32
    assert torch.linalg.matrix_norm(matrix, ord=2).dtype is torch.float32
    assert torch.linalg.matrix_norm(matrix, ord="nuc").dtype is torch.float32
    assert torch.linalg.matrix_rank(matrix).dtype is torch.int64
    assert torch.linalg.cond(matrix, p=2).dtype is torch.float32
    rhs = torch.tensor(np.array([1 + 1j, 2, 3j], dtype=np.complex64))
    result = torch.linalg.lstsq(matrix, rhs)
    assert result.solution.dtype is torch.complex64
    assert result.rank.item() == 2


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 3), (2, 0, 0)])
def test_empty_matrix_reductions_return_zero(shape):
    matrix = torch.zeros(shape)
    assert torch.linalg.matrix_rank(matrix).item() == 0 if len(shape) == 2 else np.all(_numpy(torch.linalg.matrix_rank(matrix)) == 0)
    assert np.all(_numpy(torch.linalg.cond(matrix, p=2)) == 0)
    assert np.all(_numpy(torch.linalg.matrix_norm(matrix, ord=2)) == 0)
    if len(shape) == 2:
        assert np.all(_numpy(torch.linalg.norm(matrix, ord=2)) == 0)


def test_empty_lstsq_outputs_are_shaped_and_real_diagnostics():
    result = torch.linalg.lstsq(torch.zeros(3, 0), torch.zeros(3))
    assert tuple(result.solution.shape) == (0,)
    assert tuple(result.residuals.shape) == (0,)
    assert tuple(result.rank.shape) == ()
    assert result.rank.item() == 0
    assert tuple(result.singular_values.shape) == (0,)
    assert str(result.singular_values.dtype).replace("torch.", "") == "float32"


def test_inv_ex_reports_singular_info_without_raising_by_default():
    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
    inverse, info = torch.linalg.inv_ex(singular)
    np.testing.assert_array_equal(_numpy(info), np.array(2, dtype=np.int32))
    assert np.all(np.isinf(_numpy(inverse)))
    with pytest.raises(torch._C._LinAlgError, match="diagonal element 2"):
        torch.linalg.inv_ex(singular, check_errors=True)


def test_solve_triangular_dtype_zero_diagonal_and_inactive_nan():
    upper = torch.tensor([[2.0, 1.0], [0.0, 3.0]])
    rhs = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    result = torch.linalg.solve_triangular(upper, rhs, upper=True)
    assert result.dtype is torch.float32
    np.testing.assert_allclose(_numpy(result), np.array([[0, 1 / 3], [1, 4 / 3]], dtype=np.float32))
    zero = torch.linalg.solve_triangular(torch.tensor([[1.0, 0], [0, 0]]), torch.ones(2, 1), upper=True)
    assert np.isnan(_numpy(zero)[0, 0]) and np.isinf(_numpy(zero)[1, 0])
    nan_matrix = torch.tensor([[2.0, float("nan")], [float("nan"), 3.0]])
    np.testing.assert_allclose(
        _numpy(torch.linalg.solve_triangular(nan_matrix, torch.tensor([[1.0, 2.0], [3.0, 4.0]]), upper=True)),
        np.array([[np.nan, np.nan], [1.0, 4 / 3]], dtype=np.float32), equal_nan=True,
    )


def test_addmm_alpha_zero_out_and_integer_dtype():
    result = torch.addmm(
        torch.zeros(3, 5), torch.full((3, 4), float("nan")), torch.ones(4, 5), alpha=0.0
    )
    assert np.all(_numpy(result) == 0)
    output = torch.zeros(3, 5)
    returned = torch.addmm(torch.ones(3, 5), torch.arange(1.0, 13).reshape(3, 4), torch.arange(1.0, 21).reshape(4, 5), out=output)
    assert returned is output
    assert output[0, 0].item() == 111
    assert torch.mm(torch.eye(2, dtype=torch.int32), torch.eye(2, dtype=torch.int32)).dtype is torch.int32
    assert torch.addmm(torch.eye(2, dtype=torch.int32), torch.eye(2, dtype=torch.int32), torch.eye(2, dtype=torch.int32)).dtype is torch.int32


def test_linalg_entry_validation_and_error_timing():
    with pytest.raises(RuntimeError, match="matrix"):
        torch.mm(torch.ones(3), torch.ones(3))
    with pytest.raises(RuntimeError, match="1-D argument"):
        torch.outer(torch.ones(2, 2), torch.ones(2))
    with pytest.raises(RuntimeError, match="1D or 2D"):
        torch.linalg.norm(torch.ones(2, 2, 2), ord=2)
    with pytest.raises(RuntimeError, match="same dtype"):
        torch.linalg.solve(torch.eye(2), torch.ones(2, 1, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="same dtype"):
        torch.dot(torch.ones(2), torch.ones(2, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="at least 2 dimensions"):
        torch.linalg.qr(torch.ones(3))
    with pytest.raises(RuntimeError, match="driver="):
        torch.linalg.svd(torch.eye(2), driver="gesvd")
    with pytest.raises(TypeError, match="compute_uv"):
        torch.linalg.svd(torch.eye(2), compute_uv=False)
    with pytest.raises(TypeError, match="exponent"):
        torch.linalg.matrix_power(torch.eye(2), True)


def test_batched_triangular_and_cholesky_inverse_gradients():
    a = torch.tensor([[[2.0, 1.0], [0.0, 3.0]], [[1.0, 2.0], [0.0, 4.0]]])
    b = torch.tensor([[[1.0], [3.0]], [[2.0], [4.0]]], requires_grad=True)
    result = torch.linalg.solve_triangular(a, b, upper=True)
    result.sum().backward()
    np.testing.assert_allclose(_numpy(b.grad), [[[0.5], [1 / 6]], [[1], [-0.25]]])
    factors = torch.linalg.cholesky(torch.stack([torch.tensor([[5.0, 2.0], [2.0, 4.0]]), torch.tensor([[3.0, 1.0], [1.0, 2.0]])])).detach().requires_grad_(True)
    torch.cholesky_inverse(factors).sum().backward()
    expected = np.array([[[-0.11180339, -0.08385254], [-0.1677051, -0.12577884]], [[-0.23094007, -0.2065591], [-0.46188027, -0.4131183]]])
    np.testing.assert_allclose(_numpy(factors.grad), expected, rtol=2e-5, atol=2e-6)


def test_addmm_zero_short_circuit_and_broadcastable_self():
    mat1 = torch.ones(2, 4)
    mat2 = torch.ones(4, 3)
    for shape in [(), (1,), (1, 3), (2, 1), (2, 3)]:
        value = torch.full(shape, float("nan"))
        result = torch.addmm(value, mat1, mat2, alpha=0, beta=0)
        assert tuple(result.shape) == (2, 3)
        assert np.all(_numpy(result) == 0)
    with pytest.raises(RuntimeError, match="expanded size"):
        torch.addmm(torch.ones(4), mat1, mat2)


def test_svd_driver_validation_applies_to_svdvals():
    for operation in (torch.linalg.svd, torch.linalg.svdvals):
        with pytest.raises(RuntimeError, match="only supported on CUDA"):
            operation(torch.eye(2), driver="gesvd")
        with pytest.raises(RuntimeError, match="only supported on CUDA"):
            operation(torch.eye(2), driver="bogus")


def test_linalg_invalid_rank_fails_at_call_time():
    calls = [
        lambda: torch.linalg.matrix_norm(torch.tensor(1.0)),
        lambda: torch.linalg.svdvals(torch.tensor(1.0)),
        lambda: torch.linalg.matrix_power(torch.tensor(1.0), 2),
        lambda: torch.linalg.det(torch.tensor(1.0)),
        lambda: torch.linalg.slogdet(torch.ones(3)),
    ]
    for call in calls:
        with pytest.raises(RuntimeError):
            call()


def test_linalg_unsupported_dtype_gates_are_eager():
    integer = torch.eye(2, dtype=torch.int32)
    for call in [
        lambda: torch.linalg.solve(integer, integer),
        lambda: torch.linalg.inv(integer),
        lambda: torch.linalg.inv_ex(integer),
        lambda: torch.linalg.det(integer),
        lambda: torch.linalg.cholesky(integer),
        lambda: torch.linalg.svd(integer),
        lambda: torch.linalg.svdvals(integer),
        lambda: torch.linalg.qr(integer),
        lambda: torch.linalg.pinv(integer),
    ]:
        with pytest.raises((RuntimeError, NotImplementedError)):
            call()
    with pytest.raises(NotImplementedError):
        torch.linalg.eigh(integer)
    for dtype in (torch.float16, torch.bfloat16):
        with pytest.raises((RuntimeError, NotImplementedError)):
            torch.linalg.inv(torch.eye(2, dtype=dtype))
        with pytest.raises((RuntimeError, NotImplementedError)):
            torch.linalg.svd(torch.eye(2, dtype=dtype))


def test_addmm_zero_coeff_preserves_grad_and_out():
    x = torch.tensor([[float("nan"), 1.0], [2.0, 3.0]], requires_grad=True)
    m1 = torch.ones((2, 2), requires_grad=True)
    m2 = torch.ones((2, 2), requires_grad=True)
    y = torch.addmm(x, m1, m2, beta=0, alpha=0)
    assert torch.equal(y, torch.zeros((2, 2)))
    y.sum().backward()
    assert x.grad is not None and torch.equal(x.grad, torch.zeros((2, 2)))
    assert m1.grad is not None and torch.equal(m1.grad, torch.zeros((2, 2)))
    assert m2.grad is not None and torch.equal(m2.grad, torch.zeros((2, 2)))

    out = torch.empty((2, 2), dtype=torch.float32)
    ret = torch.addmm(torch.ones((2, 2)), torch.ones((2, 2)), torch.ones((2, 2)), beta=1, alpha=1, out=out)
    assert ret is out
    assert torch.allclose(out, torch.full((2, 2), 3.0))
