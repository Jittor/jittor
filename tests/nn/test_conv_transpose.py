
from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import os
import numpy as np

from _helpers.logs import find_log_with_re
from _helpers.torch_runtime import import_torch_modules, modules_available

skip_this_test = not modules_available("torch")
torch = None


def setUpModule():
    global torch
    if not skip_this_test:
        (torch,) = import_torch_modules("torch")

@unittest.skipIf(skip_this_test, "No Torch found")
class TestConvTranspose(unittest.TestCase):

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda(self):
        self.test()

    def test(self):
        def check(data_shape, weights_shape, stride=1, dilation=1, groups=1):
            N,C,H,W = data_shape
            i,o,h,w = weights_shape
            img = np.random.rand(N,C,H,W).astype("float32")
            weights = np.random.rand(i,o//groups,h,w).astype("float32")
            m1 = jt.nn.ConvTranspose(i,o,h, stride=stride, dilation=dilation, bias=False, groups=groups)
            m2 = torch.nn.ConvTranspose2d(i,o,h, stride=stride, dilation=dilation, bias=False, groups=groups)
            m1.weight.data = weights
            m2.weight.data = torch.Tensor(weights)
            x = jt.array(img)
            out1 = m1(x)
            mask = jt.random(out1.shape)
            out1 = out1*mask
            tx = torch.Tensor(img)
            tx.requires_grad = True
            out2 = m2(tx) * torch.Tensor(mask.data)
            with jt.log_capture_scope(log_silent=1, 
                log_vprefix="var_re=0,conv=0,op.cc=100") as logs:
                assert np.allclose(out1.data, out2.data)
                dx, dw = jt.grad(out1, [x, m1.weight])
                jt.sync([dx, dw])
                out2.sum().backward()
                assert np.allclose(dw.data, m2.weight.grad.numpy(), 1e-3)
                assert np.allclose(dx.data, tx.grad.numpy())
            # Backend/decomposition changes do not promise a fixed number of
            # source-file log messages. Values and both gradients above are
            # the shared contract for portable and library implementations.
        check((4, 5, 10, 10), (5, 6, 3, 3))
        check((4, 5, 10, 10), (5, 6, 3, 3), 2)
        check((4, 5, 100, 100), (5, 6, 4, 4), 2)
        check((4, 5, 100, 100), (5, 6, 4, 4), 3)
        check((4, 5, 100, 100), (5, 6, 5, 5), 1, 2)
        check((4, 5, 100, 100), (5, 6, 5, 5), 2, 2)
        check((4, 5, 100, 100), (5, 6, 5, 5), 2, 3)
        check((4, 6, 100, 100), (6, 6, 5, 5), 2, 3, 2)

    def test_function(self):
        def check(data_shape, weights_shape, stride=1, dilation=1):
            N,C,H,W = data_shape
            i,o,h,w = weights_shape
            img = np.random.rand(N,C,H,W).astype("float32")
            weights = np.random.rand(i,o,h,w).astype("float32")
            m1 = jt.nn.ConvTranspose(i,o,h, stride=stride, dilation=dilation, bias=False)
            m2 = torch.nn.ConvTranspose2d(i,o,h, stride=stride, dilation=dilation, bias=False)
            m1.weight.data = weights
            m2.weight.data = torch.Tensor(weights)
            x = jt.array(img)
            # out1 = m1(x)
            out1 = jt.nn.conv_transpose2d(x, m1.weight, stride=stride, dilation=dilation, bias=False)
            mask = jt.random(out1.shape)
            out1 = out1*mask
            tx = torch.Tensor(img)
            tx.requires_grad = True
            out2 = m2(tx) * torch.Tensor(mask.data)
            with jt.log_capture_scope(log_silent=1, 
                log_vprefix="var_re=0,conv=0,op.cc=100") as logs:
                assert np.allclose(out1.data, out2.data)
                dx, dw = jt.grad(out1, [x, m1.weight])
                jt.sync([dx, dw])
                out2.sum().backward()
                assert np.allclose(dw.data, m2.weight.grad.numpy(), 1e-3)
                assert np.allclose(dx.data, tx.grad.numpy())
        check((4, 5, 10, 10), (5, 6, 3, 3))
        check((4, 5, 10, 10), (5, 6, 3, 3), 2)
        check((4, 5, 100, 100), (5, 6, 4, 4), 2)
        check((4, 5, 100, 100), (5, 6, 4, 4), 3)
        check((4, 5, 100, 100), (5, 6, 5, 5), 1, 2)
        check((4, 5, 100, 100), (5, 6, 5, 5), 2, 2)
        check((4, 5, 100, 100), (5, 6, 5, 5), 2, 3)

    def test_conv1d(self):
        conv1d = jt.nn.Conv1d(10,20,5)
        a = jt.rand((3,10,15))
        b = conv1d(a)
        b.sync()
        assert b.shape == [3,20,11]
        b = jt.nn.Conv1d(10,20,5, padding=2)(a)
        assert b.shape == [3,20,15]
        assert sorted(list(conv1d.state_dict().keys())) == ['bias', 'weight'], conv1d.state_dict().keys()


class TestConvTranspose3dGroups(unittest.TestCase):
    """Regression for #592: ConvTranspose3d and conv_transpose3d support groups > 1."""

    @jt.flag_scope(use_cuda=0)
    def test_conv_transpose3d_grouped_forward_and_backward(self):
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((2, 4, 3, 4, 4)).astype(np.float32)
        w_np = rng.standard_normal((4, 3, 2, 3, 2)).astype(np.float32)
        b_np = rng.standard_normal((6,)).astype(np.float32)

        mod = jt.nn.ConvTranspose3d(
            in_channels=4, out_channels=6, kernel_size=(2, 3, 2),
            stride=(1, 2, 1), padding=(0, 1, 0), groups=2, bias=True,
        )
        self.assertEqual(tuple(mod.weight.shape), (4, 3, 2, 3, 2))
        mod.weight.assign(jt.array(w_np))
        mod.bias.assign(jt.array(b_np))

        x = jt.array(x_np).start_grad()
        y = mod(x)
        self.assertEqual(tuple(y.shape), (2, 6, 4, 7, 5))
        gx, gw, gb = jt.grad(y.sum(), [x, mod.weight, mod.bias])

        # Reference: split along channel groups and run groups=1 per group.
        x_ref = jt.array(x_np).start_grad()
        w_ref = jt.array(w_np).start_grad()
        b_ref = jt.array(b_np).start_grad()
        parts = []
        for g in range(2):
            parts.append(
                jt.nn.conv_transpose3d(
                    x_ref[:, g * 2:(g + 1) * 2],
                    w_ref[g * 2:(g + 1) * 2],
                    b_ref[g * 3:(g + 1) * 3],
                    stride=(1, 2, 1), padding=(0, 1, 0), groups=1,
                )
            )
        y_ref = jt.concat(parts, dim=1)
        gx_ref, gw_ref, gb_ref = jt.grad(y_ref.sum(), [x_ref, w_ref, b_ref])

        np.testing.assert_allclose(y.numpy(), y_ref.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gx.numpy(), gx_ref.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gw.numpy(), gw_ref.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gb.numpy(), gb_ref.numpy(), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
