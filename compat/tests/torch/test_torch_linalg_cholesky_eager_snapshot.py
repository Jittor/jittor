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

    def test_linalg_error_identity_matches_torch_c(self):
        self.assertIs(torch.linalg.LinAlgError, torch._C._LinAlgError)
        self.assertTrue(issubclass(torch.linalg.LinAlgError, RuntimeError))

    def test_invalid_matrix_raises_torch_linalg_error_at_call(self):
        h = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float32)
        self.assertIs(torch.linalg.LinAlgError, torch._C._LinAlgError)
        with self.assertRaises(torch.linalg.LinAlgError):
            torch.linalg.cholesky(h)

    def test_out_parameter_success_and_error_leaves_out_untouched(self):
        spd = torch.tensor([[4.0, 2.0], [2.0, 5.0]], dtype=torch.float32)
        out = torch.empty((0,), dtype=torch.float32)
        ret = torch.linalg.cholesky(spd, out=out)
        self.assertIs(ret, out)
        self.assertEqual(tuple(out.shape), (2, 2))
        np.testing.assert_allclose(
            out.numpy(), np.linalg.cholesky(spd.numpy()), rtol=2e-5, atol=2e-6
        )

        # Invalid matrix must raise LinAlgError without resizing or mutating out.
        bad = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float32)
        sentinel = torch.tensor([11.0, 22.0, 33.0], dtype=torch.float32)
        with self.assertRaises(torch.linalg.LinAlgError):
            torch.linalg.cholesky(bad, out=sentinel)
        self.assertEqual(tuple(sentinel.shape), (3,))
        np.testing.assert_array_equal(
            sentinel.numpy(), np.array([11.0, 22.0, 33.0], dtype=np.float32)
        )

        # Mismatched dtype must fail validation before touching out.
        wrong_dtype = torch.tensor([7.0, 8.0], dtype=torch.float64)
        with self.assertRaises(RuntimeError):
            torch.linalg.cholesky(spd, out=wrong_dtype)
        self.assertEqual(tuple(wrong_dtype.shape), (2,))
        np.testing.assert_array_equal(
            wrong_dtype.numpy(), np.array([7.0, 8.0], dtype=np.float64)
        )

    def test_wrapped_jittor_linalg_error_translates_to_torch_linalg_error(self):
        from unittest import mock
        import jittor as jt
        import jittor.linalg as native_linalg

        h = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)
        wrapped = jt.JittorError("numpy_code failed: numpy.linalg.LinAlgError: Matrix is not positive definite")
        with mock.patch.object(native_linalg, "cholesky", side_effect=wrapped):
            with self.assertRaises(torch.linalg.LinAlgError):
                torch.linalg.cholesky(h)

    def test_out_autograd_guards_reject_before_mutation_and_allow_no_grad(self):
        # Differentiable input with out= must fail before mutating out.
        x = torch.tensor([[4.0, 0.0], [0.0, 9.0]], dtype=torch.float32, requires_grad=True)
        sentinel = torch.tensor([11.0, 22.0, 33.0], dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "out="):
            torch.linalg.cholesky(x, out=sentinel)
        self.assertEqual(tuple(sentinel.shape), (3,))
        np.testing.assert_array_equal(
            sentinel.numpy(), np.array([11.0, 22.0, 33.0], dtype=np.float32)
        )

        # Differentiable out= with plain input must also fail before mutating out.
        plain = torch.tensor([[4.0, 0.0], [0.0, 9.0]], dtype=torch.float32)
        grad_out = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "out="):
            torch.linalg.cholesky(plain, out=grad_out)
        self.assertEqual(tuple(grad_out.shape), (3,))
        np.testing.assert_array_equal(
            grad_out.detach().numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32)
        )

        # Under torch.no_grad(), differentiable input and out= succeed cleanly.
        with torch.no_grad():
            ret = torch.linalg.cholesky(x, out=sentinel)
        self.assertIs(ret, sentinel)
        expected = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
        np.testing.assert_allclose(sentinel.numpy(), expected, rtol=1e-6, atol=1e-6)

    def _assert_cuda_cholesky_dtype(self, dt, np_dt):
        h = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=dt, device="cuda")
        diag = h.diagonal()
        orig = diag.clone()
        diag.add_(0.01)
        out = torch.empty((0,), dtype=dt, device="cuda")
        ret = torch.linalg.cholesky(h, out=out)
        diag.copy_(orig)
        self.assertIs(ret, out)
        expected = np.linalg.cholesky(np.array([[1.01, 1.0], [1.0, 1.01]], dtype=np_dt))
        np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(h.cpu().numpy(), np.ones((2, 2), dtype=np_dt))

        bad = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=dt, device="cuda")
        sentinel = torch.tensor([5.0, 6.0, 7.0], dtype=dt, device="cuda")
        with self.assertRaises(torch.linalg.LinAlgError):
            torch.linalg.cholesky(bad, out=sentinel)
        self.assertEqual(tuple(sentinel.shape), (3,))
        np.testing.assert_array_equal(
            sentinel.cpu().numpy(), np.array([5.0, 6.0, 7.0], dtype=np_dt)
        )

    def test_cuda_cholesky_f32_eager_out_and_error(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA runtime required")
        self._assert_cuda_cholesky_dtype(torch.float32, np.float32)

        # Device mismatch on out= must raise RuntimeError without mutating out.
        spd_cuda = torch.tensor([[4.0, 0.0], [0.0, 9.0]], dtype=torch.float32, device="cuda")
        cpu_out = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")
        with self.assertRaises(RuntimeError):
            torch.linalg.cholesky(spd_cuda, out=cpu_out)
        self.assertEqual(tuple(cpu_out.shape), (2,))

    def test_cuda_cholesky_f64_eager_out_and_error(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA runtime required")
        import importlib.util
        if importlib.util.find_spec("cupy") is None:
            self.skipTest("CuPy is required for CUDA float64 cholesky")
        self._assert_cuda_cholesky_dtype(torch.float64, np.float64)

    def test_cholesky_keeps_autograd_and_does_not_mutate_input(self):
        h = torch.tensor([[4.0, 0.0], [0.0, 9.0]], dtype=torch.float32, requires_grad=True)
        before = h.detach().clone()
        lower = torch.linalg.cholesky(h)
        self.assertTrue(lower.requires_grad)
        lower.sum().backward()
        np.testing.assert_array_equal(h.detach().numpy(), before.numpy())
        grad = h.grad.numpy()
        self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_allclose(np.diag(grad), [0.25, 1.0 / 6.0], rtol=2e-5, atol=2e-6)
