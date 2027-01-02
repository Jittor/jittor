"""Regression tests for unbatched 2D determinant and slogdet/logdet APIs."""
import math
import numpy as np
import pytest
import torch


@pytest.mark.parametrize(
    "matrix,expected_det",
    [
        ([[2.0]], 2.0),
        ([[1.0, 0.0], [0.0, 1.0]], 1.0),
        ([[3.0, 2.0], [1.0, 4.0]], 10.0),
        ([[1.0, 2.0], [3.0, 4.0]], -2.0),
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 1.0),
        ([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [0.0, 0.0, 4.0]], 24.0),
    ],
)
def test_unbatched_2d_det_family(matrix, expected_det):
    x = torch.tensor(matrix, dtype=torch.float32)
    for fn in (torch.linalg.det, torch.det, lambda t: t.det()):
        out = fn(x)
        assert out.shape == torch.Size([])
        assert out.dtype == torch.float32
        assert not out.requires_grad
        np.testing.assert_allclose(float(out.item()), expected_det, rtol=1e-5, atol=1e-5)

    sign, logabsdet = torch.linalg.slogdet(x)
    assert sign.shape == torch.Size([])
    assert logabsdet.shape == torch.Size([])
    assert sign.dtype == torch.float32
    assert logabsdet.dtype == torch.float32
    assert not sign.requires_grad and not logabsdet.requires_grad
    expected_sign = 1.0 if expected_det > 0 else -1.0
    np.testing.assert_allclose(float(sign.item()), expected_sign, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        float(logabsdet.item()), math.log(abs(expected_det)), rtol=1e-5, atol=1e-5
    )

    ld = torch.logdet(x)
    assert ld.shape == torch.Size([])
    assert not ld.requires_grad
    if expected_det > 0:
        np.testing.assert_allclose(float(ld.item()), math.log(expected_det), rtol=1e-5, atol=1e-5)
    else:
        assert math.isnan(float(ld.item()))


def test_unbatched_2d_det_and_slogdet_out_and_batched_control():
    eye3 = torch.eye(3, dtype=torch.float32)
    out_det = torch.empty((), dtype=torch.float32)
    res_det = torch.linalg.det(eye3, out=out_det)
    assert res_det is out_det
    assert out_det.shape == torch.Size([])
    np.testing.assert_allclose(float(out_det.item()), 1.0, atol=1e-6)

    out_sign = torch.empty((), dtype=torch.float32)
    out_log = torch.empty((), dtype=torch.float32)
    res_slog = torch.linalg.slogdet(eye3, out=(out_sign, out_log))
    assert res_slog.sign is out_sign
    assert res_slog.logabsdet is out_log
    np.testing.assert_allclose(float(out_sign.item()), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(out_log.item()), 0.0, atol=1e-6)

    eye2_batch = torch.eye(2, dtype=torch.float32).repeat(2, 1, 1)
    for fn in (torch.linalg.det, torch.det, lambda t: t.det()):
        out = fn(eye2_batch)
        assert out.shape == torch.Size([2])
        np.testing.assert_allclose(out.numpy(), [1.0, 1.0], atol=1e-6)
    b_sign, b_log = torch.linalg.slogdet(eye2_batch)
    assert b_sign.shape == torch.Size([2])
    assert b_log.shape == torch.Size([2])
    np.testing.assert_allclose(b_sign.numpy(), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(b_log.numpy(), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(torch.logdet(eye2_batch).numpy(), [0.0, 0.0], atol=1e-6)


def test_unbatched_2d_det_slogdet_logdet_backward():
    x_det = torch.tensor([[3.0, 1.0], [2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    y_det = torch.linalg.det(x_det)
    y_det.backward()
    # det([[a, b], [c, d]]) = ad - bc => grad = [[d, -c], [-b, a]]
    np.testing.assert_allclose(
        x_det.grad.numpy(), [[4.0, -2.0], [-1.0, 3.0]], rtol=1e-6, atol=1e-6
    )

    eye3 = torch.eye(3, dtype=torch.float32, requires_grad=True)
    torch.linalg.det(eye3).backward()
    np.testing.assert_allclose(eye3.grad.numpy(), np.eye(3, dtype=np.float32), atol=1e-6)

    x_slog = torch.tensor([[3.0, 1.0], [2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    _, logabsdet = torch.linalg.slogdet(x_slog)
    logabsdet.backward()
    expected_inv_t = np.linalg.inv(np.array([[3.0, 1.0], [2.0, 4.0]], dtype=np.float64)).T
    np.testing.assert_allclose(x_slog.grad.numpy(), expected_inv_t, rtol=1e-6, atol=1e-6)

    x_ld = torch.tensor([[3.0, 1.0], [2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    torch.logdet(x_ld).backward()
    np.testing.assert_allclose(x_ld.grad.numpy(), expected_inv_t, rtol=1e-6, atol=1e-6)
