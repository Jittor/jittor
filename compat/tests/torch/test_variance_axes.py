"""Axis and overload contracts shared by Tensor and functional reductions."""
import unittest

import numpy as np
import torch


class TestVarianceAxes(unittest.TestCase):
    def setUp(self):
        self.values = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
        self.x = torch.tensor(self.values)

    def test_full_and_partial_axes(self):
        for fn, reference in ((torch.var, np.var), (torch.std, np.std)):
            for dim in (None, (), [], 0, (-3, -1), [2, 0], (1,)):
                axes = tuple(dim) if isinstance(dim, (list, tuple)) else dim
                for keep in (False, True):
                    with self.subTest(fn=fn.__name__, dim=dim, keep=keep):
                        expected = reference(self.values, axis=None if axes == () else axes,
                                             ddof=0.5, keepdims=keep)
                        actual = fn(self.x, dim=dim, keepdim=keep, correction=0.5)
                        self.assertEqual(tuple(actual.shape), expected.shape)
                        np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-6)

    def test_unbiased_overload_and_method(self):
        for name in ("var", "std"):
            ref = getattr(np, name)
            for unbiased in (False, True):
                expected = ref(self.values, ddof=int(unbiased))
                self.assertAlmostEqual(getattr(self.x, name)(unbiased).item(), expected, places=4)
                actual = getattr(self.x, name)((0, -1), unbiased, True)
                expected = ref(self.values, axis=(0, 2), ddof=int(unbiased), keepdims=True)
                np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-6)

    def test_scalar_logical_dimension(self):
        scalar = torch.tensor(3.0)
        for op in (torch.var, torch.std):
            for dim in (None, 0, -1, (0,), ()):
                result = op(scalar, dim=dim, correction=0, keepdim=True)
                self.assertEqual(tuple(result.shape), ())
                self.assertEqual(result.item(), 0.0)
            with self.assertRaises(IndexError):
                op(scalar, dim=1)
            with self.assertRaises(RuntimeError):
                op(scalar, dim=(-1, 0))

    def test_conflicting_correction_is_rejected_for_both_return_types(self):
        for op in (torch.var, torch.std, torch.var_mean, torch.std_mean):
            with self.subTest(op=op.__name__), self.assertRaises(TypeError):
                op(self.x, unbiased=True, correction=1)

    def test_validate_before_dispatch(self):
        for op in (torch.var, torch.std):
            for dim in (3, -4, (0, 3), (-4, 1)):
                with self.assertRaises(IndexError):
                    op(self.x, dim=dim)
            for dim in ((1, 1), (2, -1)):
                with self.assertRaisesRegex(RuntimeError, "appears multiple times"):
                    op(self.x, dim=dim)
            for opts in (dict(dim=False), dict(dim=(True,)), dict(dim=0.5),
                         dict(unbiased=1), dict(unbiased=True, correction=0)):
                with self.assertRaises(TypeError):
                    op(self.x, **opts)
            for dtype in (torch.int32, torch.bool):
                with self.assertRaises(RuntimeError):
                    op(torch.tensor([0, 1], dtype=dtype))

    def test_empty_axis_is_operation_specific(self):
        for op in (torch.all, torch.any):
            result = op(self.x, dim=())
            self.assertEqual(tuple(result.shape), tuple(self.x.shape))
            for dim in (True, (False,)):
                with self.assertRaises(TypeError):
                    op(self.x, dim=dim)

    def test_fractional_correction_multi_axis_backward(self):
        x = torch.tensor(self.values, requires_grad=True)
        torch.var(x, dim=(0, -1), correction=0.5).sum().backward()
        delta = self.values - self.values.mean(axis=(0, 2), keepdims=True)
        np.testing.assert_allclose(x.grad.numpy(), 2 * delta / 7.5, rtol=2e-6, atol=1e-7)
