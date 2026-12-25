"""MaxPool1d window boundaries, input-relative indices and gradients."""

import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


class TestMaxPool1d(unittest.TestCase):
    def _check(self, data, expected, indices, grad, **kwargs):
        devices = [0]
        if _test_capability.check_accelerator("cuda", backend=jt).enabled:
            devices.append(1)
        for use_cuda in devices:
            for return_indices in (False, True):
                with self.subTest(use_cuda=use_cuda, return_indices=return_indices), \
                        jt.flag_scope(use_cuda=use_cuda):
                    x = jt.float32(data)
                    result = jt.nn.MaxPool1d(return_indices=return_indices, **kwargs)(x)
                    if return_indices:
                        self.assertIsInstance(result, tuple)
                        values, positions = result
                        self.assertEqual(str(positions.dtype), "int64")
                        np.testing.assert_array_equal(positions.numpy(), indices)
                    else:
                        values = result
                    dx = jt.grad(values.sum(), x)
                    np.testing.assert_array_equal(values.numpy(), expected)
                    np.testing.assert_array_equal(dx.numpy(), grad)

    def test_ceil_drops_window_starting_in_right_padding(self):
        self._check(
            [[[-1, -2, -3, -3, -5]]], [[[-1, -2, -3]]], [[[0, 1, 3]]],
            [[[1, 1, 0, 1, 0]]], kernel_size=2, stride=2, padding=1, ceil_mode=True,
        )

    def test_ceil_keeps_partial_window_without_batch(self):
        self._check(
            [[-5, -3, -3, -2], [-1, -2, -3, -4]],
            [[-3, -2], [-1, -3]], [[1, 3], [0, 2]],
            [[0, 1, 0, 1], [1, 0, 1, 0]], kernel_size=3, stride=2, ceil_mode=True,
        )

    def test_overlapping_windows_use_first_maximum(self):
        self._check(
            [[[1, 5, 5, 2]]], [[[5, 5]]], [[[1, 1]]],
            [[[0, 2, 0, 0]]], kernel_size=3, stride=1,
        )

    def test_negative_infinity_selects_real_input_over_padding(self):
        self._check(
            [[-np.inf]], [[-np.inf]], [[0]], [[1]],
            kernel_size=2, stride=2, padding=1, ceil_mode=True,
        )
