"""Torch-compatible eager Cholesky boundary regression cases.

The GPTQ-like case queues factorization work, restores the input diagonal,
and only then reads the results. Cholesky is an eager Torch API, so returned
factors must describe the input at the call boundary.
"""
import unittest

import numpy as np
import torch


class TestCholeskyEagerBoundary(unittest.TestCase):
    def test_gptq_damped_hessian_survives_diagonal_restore(self):
        damp = 0.01
        h = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
        diagonal = h.diagonal()
        original_diagonal = diagonal.clone()

        # Match GPTQ order. Do not read any factor between damping and restore.
        diagonal.add_(damp * original_diagonal.mean())
        lower = torch.linalg.cholesky(h)
        inverse = torch.cholesky_inverse(lower)
        upper = torch.linalg.cholesky(inverse, upper=True)
        diagonal.copy_(original_diagonal)

        damped = np.array([[1.01, 1.0], [1.0, 1.01]], dtype=np.float32)
        expected_lower = np.linalg.cholesky(damped)
        expected_inverse = np.linalg.inv(damped)
        expected_upper = np.linalg.cholesky(expected_inverse).T
        np.testing.assert_allclose(lower.numpy(), expected_lower, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(inverse.numpy(), expected_inverse, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(upper.numpy(), expected_upper, rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(h.numpy(), np.ones((2, 2), dtype=np.float32))

    def test_diagonal_is_a_view_with_torch_dimension_order_and_strides(self):
        base = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        diagonal = torch.diagonal(base, offset=1, dim1=0, dim2=-1)

        self.assertEqual(tuple(diagonal.shape), (3, 2))
        self.assertEqual(tuple(diagonal.stride()), (4, 13))
        self.assertEqual(diagonal.storage_offset(), base.storage_offset() + 1)
        self.assertTrue(diagonal._is_view())
        self.assertEqual(diagonal.untyped_storage().data_ptr(), base.untyped_storage().data_ptr())
        np.testing.assert_array_equal(
            diagonal.numpy(), np.diagonal(base.numpy(), offset=1, axis1=0, axis2=2)
        )

        reversed_dims = torch.diagonal(base, offset=-1, dim1=-1, dim2=-2)
        self.assertEqual(tuple(reversed_dims.shape), (2, 3))
        self.assertEqual(tuple(reversed_dims.stride()), (12, 5))
        np.testing.assert_array_equal(
            reversed_dims.numpy(),
            np.diagonal(base.numpy(), offset=-1, axis1=2, axis2=1),
        )

    def test_diagonal_writes_through_noncontiguous_input_and_shares_version(self):
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        transposed = base.transpose(0, 1)
        diagonal = transposed.diagonal(offset=-1)
        self.assertTrue(diagonal._is_view())
        self.assertEqual(tuple(diagonal.stride()), (5,))
        version = base._version

        diagonal.add_(100)
        self.assertGreater(base._version, version)
        expected = np.arange(12, dtype=np.float32).reshape(3, 4)
        expected[0, 1] += 100
        expected[1, 2] += 100
        expected[2, 3] += 100
        np.testing.assert_array_equal(base.numpy(), expected)

        diagonal.copy_(torch.tensor([7.0, 9.0, 11.0], dtype=torch.float32))
        expected[0, 1] = 7.0
        expected[1, 2] = 9.0
        expected[2, 3] = 11.0
        np.testing.assert_array_equal(base.numpy(), expected)

    def test_diagonal_view_keeps_autograd_edge(self):
        base = torch.tensor(
            [[2.0, 3.0], [5.0, 7.0]], dtype=torch.float32, requires_grad=True
        )
        diagonal = base.diagonal()
        self.assertTrue(diagonal._is_view())
        self.assertTrue(diagonal.requires_grad)
        diagonal.sum().backward()
        np.testing.assert_array_equal(
            base.grad.numpy(), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        )

    def test_empty_diagonal_preserves_input_storage_offset(self):
        base = torch.arange(10, dtype=torch.float32)[3:7].reshape(2, 2)
        self.assertEqual(base.storage_offset(), 3)
        for offset in (99, -99):
            diagonal = base.diagonal(offset=offset)
            self.assertEqual(tuple(diagonal.shape), (0,))
            self.assertEqual(diagonal.storage_offset(), base.storage_offset())
            self.assertEqual(tuple(diagonal.stride()), (base.stride(0) + base.stride(1),))
            self.assertTrue(diagonal._is_view())

    def test_diagonal_requires_integer_arguments_and_distinct_dimensions(self):
        base = torch.ones((2, 2), dtype=torch.float32)
        with self.assertRaises(TypeError):
            torch.diagonal(base, offset=1.25)
        with self.assertRaises(RuntimeError):
            torch.diagonal(base, dim1=-1, dim2=1)
        with self.assertRaises(IndexError):
            torch.diagonal(base, dim1=9, dim2=1)

    def test_invalid_matrix_raises_torch_linalg_error_at_call(self):
        self.assertTrue(hasattr(torch.linalg, "LinAlgError"))
        self.assertIs(torch.linalg.LinAlgError, torch._C._LinAlgError)
        self.assertTrue(issubclass(torch.linalg.LinAlgError, RuntimeError))
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(device=device, dtype=dtype):
                    h = torch.tensor(
                        [[1.0, 2.0], [2.0, 1.0]], dtype=dtype, device=device
                    )
                    with self.assertRaises(torch._C._LinAlgError):
                        torch.linalg.cholesky(h)
                    with self.assertRaises(torch.linalg.LinAlgError):
                        torch.linalg.cholesky_ex(h, check_errors=True)

    def test_failed_cholesky_does_not_mutate_out_tensor(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(device=device, dtype=dtype):
                    h = torch.tensor(
                        [[1.0, 2.0], [2.0, 1.0]], dtype=dtype, device=device
                    )
                    out = torch.full((3, 3), 42.0, dtype=dtype, device=device)
                    with self.assertRaises(torch._C._LinAlgError):
                        torch.linalg.cholesky(h, out=out)
                    self.assertEqual(tuple(out.shape), (3, 3))
                    np.testing.assert_array_equal(
                        out.cpu().numpy(),
                        np.full((3, 3), 42.0, dtype=np.float32 if dtype == torch.float32 else np.float64),
                    )
                    # Valid SPD matrix succeeds and resizes/writes out eagerly.
                    spd = torch.tensor(
                        [[4.0, 2.0], [2.0, 5.0]], dtype=dtype, device=device
                    )
                    expected = np.linalg.cholesky(spd.cpu().numpy())
                    res = torch.linalg.cholesky(spd, out=out)
                    self.assertIs(res, out)
                    self.assertEqual(tuple(out.shape), (2, 2))
                    spd.fill_(0.0)
                    np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_cholesky_keeps_autograd_and_does_not_mutate_input(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(device=device, dtype=dtype):
                    h = torch.tensor(
                        [[4.0, 0.0], [0.0, 9.0]],
                        dtype=dtype,
                        device=device,
                        requires_grad=True,
                    )
                    before = h.detach().clone()
                    lower = torch.linalg.cholesky(h)
                    self.assertTrue(lower.requires_grad)
                    lower.sum().backward()
                    np.testing.assert_array_equal(
                        h.detach().cpu().numpy(), before.cpu().numpy()
                    )
                    grad = h.grad.cpu().numpy()
                    self.assertTrue(np.isfinite(grad).all())
                    np.testing.assert_allclose(
                        np.diag(grad), [0.25, 1.0 / 6.0], rtol=2e-5, atol=2e-6
                    )
