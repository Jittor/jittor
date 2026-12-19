"""Real multi-axis norm uses original axes and has Torch's zero subgradient."""
import unittest
import numpy as np
import torch

from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests


class TestMultiAxisNorm(cu.JittorTestCase):
    def test_infinite_orders_share_gradients_across_all_ties(self, device):
        for order, last in ((-np.inf, 2.), (np.inf, 0.5)):
            with self.subTest(order=order):
                value = torch.tensor([[1., -1.], [1., last]], device=device, requires_grad=True)
                result = value.norm(p=order, dim=(0, 1))
                result.backward()
                self.assertEqual(value.grad.device.type, value.device.type)
                np.testing.assert_allclose(value.grad.cpu().numpy(), [[1/3, -1/3], [1/3, 0.]])

    def test_zero_order_backward_leaves_grad_unset(self, device):
        for norm in (torch.norm, torch.Tensor.norm):
            for dims in (None, (0,)):
                with self.subTest(norm=norm, dims=dims):
                    value = torch.tensor([1., 0.], device=device, requires_grad=True)
                    result = norm(value, p=0, dim=dims)
                    self.assertTrue(result.requires_grad)
                    self.assertFalse(result.is_leaf)
                    result.backward()
                    self.assertIsNone(value.grad)
                    with torch.no_grad():
                        self.assertFalse(norm(value, p=0, dim=dims).requires_grad)

    def test_scalar_norm_accepts_logical_axis(self, device):
        scalar = torch.tensor(-3., device=device)
        for dims in ((0,), (-1,)):
            for keepdim in (False, True):
                for order in (2, 0, np.inf, -np.inf):
                    result = scalar.norm(p=order, dim=dims, keepdim=keepdim)
                    self.assertEqual(tuple(result.shape), ())
                    self.assertEqual(result.item(), 1. if order == 0 else 3.)
        with self.assertRaises(IndexError):
            scalar.norm(p=2, dim=(1,))
        with self.assertRaises(RuntimeError):
            scalar.norm(p=2, dim=(0, -1))

    def test_empty_axes_reduce_all_dimensions(self, device):
        value = torch.tensor([[0., -3.], [4., 0.]], device=device)
        for order, expected in ((0, 2.), (2, 5.), (np.inf, 4.), (-np.inf, 0.)):
            for keepdim in (False, True):
                with self.subTest(order=order, keepdim=keepdim):
                    result = torch.norm(value, p=order, dim=(), keepdim=keepdim)
                    self.assertEqual(tuple(result.shape), (1, 1) if keepdim else ())
                    self.assertEqual(result.item(), expected)

    def test_zero_order_counts_nonzero_entries(self, device):
        x = torch.tensor([[0., -2., 4.], [0., 0., 3.]], device=device, dtype=torch.float64)
        for value, expected in (
            (torch.norm(x, p=0), 3.),
            (x.norm(p=0, dim=-1), [2., 1.]),
            (torch.norm(x, p=0, dim=(0, 1), keepdim=True), [[3.]]),
        ):
            self.assertIs(value.dtype, x.dtype)
            self.assertEqual(value.device.type, x.device.type)
            if value.device.type == "cuda":
                value.sync()
                self.assertEqual(value.location(), "device")
            np.testing.assert_array_equal(value.cpu().numpy(), np.asarray(expected))

    def test_vector_orders_use_original_axes(self, device):
        data = np.arange(1, 25, dtype="float32").reshape(2, 3, 4)
        data[0, 0, 0] = -3.
        x = torch.tensor(data, device=device)
        for dims in ((-2, -1), (2, -3)):
            vectors = np.moveaxis(data, dims, (-2, -1))
            for p in (1, 3, np.inf, -np.inf):
                with self.subTest(p=p, dims=dims):
                    expected = np.linalg.norm(vectors.reshape(len(vectors), -1), ord=p, axis=1)
                    value = x.norm(p=p, dim=dims)
                    self.assertEqual(value.device.type, x.device.type)
                    np.testing.assert_allclose(value.cpu().numpy(), expected, rtol=1e-6)

    def test_frozen_input_stays_frozen_with_grad_enabled(self, device):
        with torch.enable_grad():
            value = torch.ones((2, 3, 4), device=device, requires_grad=False)
            result = value.norm(p=2, dim=(1, 2))
            self.assertFalse(result.requires_grad)
            np.testing.assert_allclose(result.cpu().numpy(), np.sqrt(12.))

    def test_large_spatial_norm_matches_float64(self, device):
        array = np.random.default_rng(72).normal(size=(2, 56, 56, 128)).astype('float32')
        expected = np.sqrt(np.square(array.astype('float64')).sum((1, 2), keepdims=True))
        with torch.no_grad():
            value = torch.tensor(array, device=device).norm(p=2, dim=(1, 2), keepdim=True)
            if value.device.type == 'cuda':
                value.sync()
                self.assertEqual(value.location(), 'device')
            np.testing.assert_allclose(value.cpu().numpy(), expected, rtol=2e-6, atol=1e-6)

    def test_dense_column_norm_accepts_negative_axis_and_offset(self, device):
        shape = (3, 96, 1024)
        source = np.random.default_rng(91).normal(size=np.prod(shape) + 1).astype("float32")
        source[1] = np.nan
        source[-1] = np.inf
        array = source[1:].reshape(shape)
        expected = np.sqrt(np.square(array.astype("float64")).sum(1))
        with torch.no_grad():
            x = torch.tensor(source, device=device)[1:].reshape(shape)
            norm = x.norm(p=2, dim=-2)
            norm.sync()
            self.assertEqual(norm.device.type, device.split(":")[0])
            if norm.device.type == "cuda":
                self.assertEqual(norm.location(), "device")
            np.testing.assert_allclose(norm.cpu().numpy(), expected, rtol=2e-6, atol=1e-6)

    def test_axes_refer_to_the_original_tensor_rank(self, device):
        array = np.arange(1, 361, dtype='float32').reshape(3, 4, 5, 6) / 100
        for dtype in (torch.float32, torch.float64):
            for dims in ((1, 2), (-3, 2), (1, -2)):
                for keepdim in (False, True):
                    with self.subTest(dtype=dtype, dims=dims, keepdim=keepdim):
                        expected = np.sqrt(np.square(array.astype('float64')).sum(dims, keepdims=keepdim))
                        x = torch.tensor(array, dtype=dtype, device=device, requires_grad=True)
                        value = x.norm(p=2, dim=dims, keepdim=keepdim)
                        self.assertEqual(value.device.type, device.split(':')[0])
                        if value.device.type == 'cuda':
                            value.sync()
                            self.assertEqual(value.location(), 'device')
                        np.testing.assert_allclose(value.detach().cpu().numpy(), expected, rtol=2e-6, atol=1e-6)
                        value.sum().backward()
                        divisor = np.sqrt(np.square(array.astype('float64')).sum(dims, keepdims=True))
                        np.testing.assert_allclose(x.grad.cpu().numpy(), array / divisor, rtol=2e-5, atol=1e-6)

    def test_zero_norm_has_zero_gradient_without_hiding_nan(self, device):
        x = torch.zeros((2, 3, 4), device=device, requires_grad=True)
        value = torch.norm(x, p=2, dim=(1, 2))
        value.sum().backward()
        np.testing.assert_array_equal(value.detach().cpu().numpy(), np.zeros(2))
        np.testing.assert_array_equal(x.grad.cpu().numpy(), np.zeros((2, 3, 4)))
        with torch.no_grad():
            values = torch.tensor([[[float('nan')]], [[float('inf')]]], device=device)
            observed = values.norm(p=2, dim=(1, 2)).cpu().numpy()
        self.assertTrue(np.isnan(observed[0]))
        self.assertTrue(np.isposinf(observed[1]))

    def test_duplicate_axes_are_rejected(self, device):
        with self.assertRaises(RuntimeError):
            torch.ones((2, 3, 4), device=device).norm(p=2, dim=(1, -2))


instantiate_device_type_tests(TestMultiAxisNorm, globals())
