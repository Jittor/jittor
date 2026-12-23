# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import jittor as jt
import numpy as np
import unittest

from _helpers.torch_runtime import import_torch_modules, modules_available


torch = None
has_torch = modules_available("torch")


def setUpModule():
    global torch
    if has_torch:
        (torch,) = import_torch_modules("torch")


@unittest.skipIf(not has_torch, "No independent Torch found.")
class TestHistc(unittest.TestCase):
    def test_histc(self):
        for i in range(30):
            inputs = np.random.uniform(0,10,(40,40))
            tn, tm = np.random.randn(3, 3).astype('float32'), np.random.randn(3, 3).astype('float32')
            x = jt.array(inputs)
            t_x = torch.from_numpy(inputs)
            if i % 2:
                min = max = 0
            else:
                min = (inputs.min() + inputs.max()) / 3
                max = (inputs.min() + inputs.max()) / 3 * 2
            joup = jt.histc(x, bins=i+1, min=min, max=max)
            toup = torch.histc(t_x, bins=i+1, min=min, max=max)
            np.testing.assert_allclose(joup.data, toup.cpu().numpy(), rtol=1e-4, atol=1e-6)


class TestHistcEmpty(unittest.TestCase):
    def test_empty_histogram_preserves_dtype_and_checks_range(self):
        x = jt.array(np.empty(0, dtype=np.float32))
        for lo, hi in ((0, 0), (-2, 3)):
            y = jt.histc(x, 5, lo, hi)
            assert y.dtype == x.dtype
            np.testing.assert_array_equal(y.numpy(), np.zeros(5, dtype=np.float32))
        with np.testing.assert_raises(ValueError):
            jt.histc(x, 5, 2, -2)


if __name__ == "__main__":
    unittest.main()
