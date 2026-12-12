"""Mean counts are constants; only user inputs may request gradients."""

from contextlib import nullcontext

import numpy as np
import torch

from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests
from jittor._runtime.fallback import forbid_backend_fallbacks


def _array(value):
    return value.detach().float().cpu().numpy()


class TestMeanGradientState(cu.JittorTestCase):
    def test_frozen_trainable_and_no_grad_match_native_mean(self, device):
        # Native PyTorch 2.13 gives these exact values and gradients for every
        # dtype/grad-mode combination; sum and sum/4 are independent controls.
        with forbid_backend_fallbacks():
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                for requires_grad in (False, True):
                    for no_grad in (False, True):
                        for operation in ('sum', 'mean', 'sum_divide'):
                            for _ in range(2):
                                x = torch.tensor([[1., 2., 3., 4.]], dtype=dtype,
                                                 device=device, requires_grad=requires_grad)
                                reader = x.view(-1)
                                pointer = x.data_ptr()
                                with torch.no_grad() if no_grad else nullcontext():
                                    if operation == 'sum':
                                        y = x.sum(-1, keepdim=True)
                                    elif operation == 'mean':
                                        y = x.mean(-1, keepdim=True)
                                    else:
                                        y = x.sum(-1, keepdim=True) / 4
                                self.assertEqual(str(y.dtype), str(dtype))
                                self.assertEqual(y.requires_grad, requires_grad and not no_grad)
                                expected = 10. if operation == 'sum' else 2.5
                                np.testing.assert_array_equal(_array(y), [[expected]])
                                if requires_grad and not no_grad:
                                    y.sum().backward()
                                    gradient = 1. if operation == 'sum' else .25
                                    self.assertEqual(str(x.grad.dtype), str(dtype))
                                    np.testing.assert_array_equal(
                                        _array(x.grad), np.full((1, 4), gradient, dtype='float32'))
                                self.assertEqual(x.data_ptr(), pointer)
                                self.assertEqual(reader.data_ptr(), pointer)
                                np.testing.assert_array_equal(_array(x), [[1., 2., 3., 4.]])
                                np.testing.assert_array_equal(_array(reader), [1., 2., 3., 4.])

    def test_axes_keepdim_and_old_readers_preserve_mean_gradient(self, device):
        source = np.arange(8, dtype='float32').reshape(2, 2, 2)
        with forbid_backend_fallbacks():
            for dtype in (torch.float32, torch.float64):
                for axes in (0, -1, (0, 2)):
                    for keepdim in (False, True):
                        x = torch.tensor(source, dtype=dtype, device=device, requires_grad=True)
                        reader = x.view(-1)
                        pointer = x.data_ptr()
                        y = x.mean(dim=axes, keepdim=keepdim)
                        self.assertTrue(y.requires_grad)
                        self.assertEqual(str(y.dtype), str(dtype))
                        np.testing.assert_array_equal(_array(y), source.mean(axis=axes, keepdims=keepdim))
                        y.sum().backward()
                        count = 4 if isinstance(axes, tuple) else 2
                        np.testing.assert_array_equal(
                            _array(x.grad), np.full(source.shape, 1. / count, dtype='float32'))
                        self.assertEqual(x.data_ptr(), pointer)
                        self.assertEqual(reader.data_ptr(), pointer)
                        np.testing.assert_array_equal(_array(x), source)
                        np.testing.assert_array_equal(_array(reader), source.reshape(-1))

    def test_empty_reduction_keeps_nan_and_gradient_contract(self, device):
        with forbid_backend_fallbacks():
            for dtype in (torch.float32, torch.float64):
                for requires_grad in (False, True):
                    x = torch.empty((0, 4), dtype=dtype, device=device,
                                    requires_grad=requires_grad)
                    y = x.mean(0)
                    self.assertEqual(tuple(y.shape), (4,))
                    self.assertEqual(str(y.dtype), str(dtype))
                    self.assertEqual(y.requires_grad, requires_grad)
                    self.assertTrue(np.isnan(_array(y)).all())
                    if requires_grad:
                        y.sum().backward()
                        self.assertEqual(tuple(x.grad.shape), (0, 4))
                        self.assertEqual(str(x.grad.dtype), str(dtype))
                    self.assertEqual(tuple(x.shape), (0, 4))


instantiate_device_type_tests(TestMeanGradientState, globals())
