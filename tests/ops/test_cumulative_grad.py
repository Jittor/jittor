"""Native scans must respect an explicit stop_grad on their only input."""

import jittor as jt
import numpy as np

from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests


class TestCumulativeGrad(cu.JittorTestCase):
    def test_stopped_input(self, device):
        x = jt.array([2., 3., 1.]).stop_grad()
        for scan, expected in (
            (jt.cumprod, [2, 6, 6]),
            (jt.cumsum, [2, 5, 6]),
            (jt.cummax, [2, 3, 3]),
            (jt.cummin, [2, 2, 1]),
        ):
            with self.subTest(scan=scan.__name__):
                result = scan(x, 0)
                if isinstance(result, tuple):
                    result, indices = result
                    self.assertTrue(indices.is_stop_grad())
                self.assertTrue(result.is_stop_grad())
                result.sync()
                self.assertEqual(result.location(), "cpu" if device == "cpu" else "device")
                np.testing.assert_array_equal(result.numpy(), expected)


instantiate_device_type_tests(TestCumulativeGrad, globals())
