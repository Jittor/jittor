
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Wenyang Zhou <576825820@qq.com>
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np
import jittor.nn as jnn
from _helpers.torch_runtime import import_torch_modules, modules_available

skip_this_test = not modules_available("torch")
torch = None
tnn = None


def setUpModule():
    global torch, tnn
    if not skip_this_test:
        torch, tnn = import_torch_modules("torch", "torch.nn")

def check_equal(arr, j_layer, p_layer):
    jittor_arr = jt.array(arr)
    pytorch_arr = torch.Tensor(arr)
    jittor_result = j_layer(jittor_arr)
    pytorch_result = p_layer(pytorch_arr)
    assert np.allclose(pytorch_result.detach().numpy(), jittor_result.numpy(),rtol=1e-5,atol=1e-5)

@unittest.skipIf(skip_this_test, "No Torch found")
class TestRelu(unittest.TestCase):
    def test_relu(self):
        # ***************************************************************
        # Test ReLU Layer
        # ***************************************************************
        arr = np.random.randn(16,10,224,224)
        check_equal(arr, jnn.ReLU(), tnn.ReLU())

        # ***************************************************************
        # Test PReLU Layer
        # ***************************************************************
        arr = np.random.randn(16,10,224,224)
        check_equal(arr, jnn.PReLU(), tnn.PReLU())
        check_equal(arr, jnn.PReLU(10, 99.9), tnn.PReLU(10, 99.9))
        check_equal(arr, jnn.PReLU(10, 2), tnn.PReLU(10, 2))
        check_equal(arr, jnn.PReLU(10, -0.2), tnn.PReLU(10, -0.2))
        arr = np.random.randn(2, 3, 4).astype(np.float32)
        check_equal(arr, jnn.PReLU(3, 0.3), tnn.PReLU(3, 0.3))
        
        # ***************************************************************
        # Test ReLU6 Layer
        # ***************************************************************
        arr = np.random.randn(16,10,224,224)
        check_equal(arr, jnn.ReLU6(), tnn.ReLU6())

        # ***************************************************************
        # Test LeakyReLU Layer
        # ***************************************************************
        arr = np.random.randn(16,10,224,224)
        check_equal(arr, jnn.LeakyReLU(), tnn.LeakyReLU())
        check_equal(arr, jnn.LeakyReLU(2), tnn.LeakyReLU(2))
        check_equal(arr, jnn.LeakyReLU(99.9), tnn.LeakyReLU(99.9))
        
        # ***************************************************************
        # Test ELU Layer
        # ***************************************************************
        arr = np.random.randn(16,10,224,224)
        check_equal(arr, jnn.ELU(), tnn.ELU())
        check_equal(arr, jnn.ELU(0.3), tnn.ELU(0.3))
        check_equal(arr, jnn.ELU(2), tnn.ELU(2))
        check_equal(arr, jnn.ELU(99.9), tnn.ELU(99.9))

        # ***************************************************************
        # Test GELU Layer
        # ***************************************************************
        if hasattr(tnn, "GELU"):
            arr = np.random.randn(16,10,224,224)
            check_equal(arr, jnn.GELU(), tnn.GELU())

        # ***************************************************************
        # Test Softplus  Layer
        # ***************************************************************
        arr = np.random.randn(16,10,224,224)
        check_equal(arr, jnn.Softplus (), tnn.Softplus ())
        check_equal(arr, jnn.Softplus (2), tnn.Softplus (2))
        check_equal(arr, jnn.Softplus (2, 99.9), tnn.Softplus (2, 99.9))
        
class TestNativeRelu(unittest.TestCase):
    def test_leaky_relu_native_scale_alias(self):
        source_np = np.array([-2.0, -0.5, 1.0, 3.0], dtype=np.float32)
        with jt.flag_scope(use_cuda=0):
            for kwargs, slope in (({"scale": 0.2}, 0.2),
                                  ({"scale": 0.7, "negative_slope": 0.2}, 0.2)):
                module = jnn.LeakyReLU(**kwargs)
                actual = module(jt.array(source_np)).numpy()
                np.testing.assert_array_equal(actual, np.where(source_np >= 0, source_np, source_np * slope))
                self.assertEqual(module.negative_slope, slope)
                self.assertFalse(module.inplace)

    @jt.flag_scope(use_cuda=0)
    def test_prelu_multi_parameter_1d_and_nd_broadcast(self):
        # Regression for PR #565: multi-parameter PReLU on 1D inputs crashed with
        # NanoVector index out of range 1.
        slopes = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        mod = jnn.PReLU(num_parameters=3)
        mod.weight.assign(jt.array(slopes))
        x1 = np.array([-2.0, 3.0, -4.0], dtype=np.float32)
        np.testing.assert_allclose(
            mod(jt.array(x1)).numpy(),
            np.where(x1 >= 0, x1, x1 * slopes),
            rtol=1e-6, atol=1e-6,
        )
        x4 = np.arange(-12, 12, dtype=np.float32).reshape(2, 3, 2, 2)
        np.testing.assert_allclose(
            mod(jt.array(x4)).numpy(),
            np.where(x4 >= 0, x4, x4 * slopes.reshape(1, 3, 1, 1)),
            rtol=1e-6, atol=1e-6,
        )
        with self.assertRaises(ValueError):
            mod(jt.array(-1.0))


if __name__ == "__main__":
    unittest.main()
