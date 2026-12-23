"""Autocast resolves mixed GEMM operands even when a relay already matched."""
from unittest import mock

import numpy as np
import torch
import jittor as jt

from jittor.nn.functional import matrix
from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests


_INPUT = np.array([[.25, -.5, 1., 2.], [-1., .5, 1.5, -2.]], dtype=np.float32)
_WEIGHT = np.array([[1., .5, -.25, 2.], [-.5, 1., 2., -1.],
                    [2., -1., .5, .25]], dtype=np.float32)


def _region(device):
    return 'cpu' if device == 'cpu' else 'npu' if device == 'npu' else 'cuda'


class TestAutocastMixedMatmulDispatch(cu.JittorTestCase):
    def test_selected_kernel_gets_same_dtype_and_preserves_operand_gradients(self, device):
        x = torch.tensor(_INPUT, device=device, requires_grad=True)
        w = torch.tensor(_WEIGHT, device=device, dtype=torch.bfloat16, requires_grad=True)
        before_x = x.detach().float().cpu().numpy().copy()
        before_w = w.detach().float().cpu().numpy().copy()
        seen = []
        real_select = matrix.select_kernel

        def strict_kernel(a, b, trans_a, trans_b):
            seen.append((str(a.dtype), str(b.dtype), trans_a, trans_b))
            self.assertTrue(a.dtype == torch.bfloat16)
            self.assertTrue(b.dtype == torch.bfloat16)
            # Model a backend whose relay requires equal operand dtypes, then
            # use the real product and autograd on this device for the values.
            with mock.patch.object(matrix, 'select_kernel', real_select):
                return jt.nn.matmul_transpose(a, b)

        with mock.patch.object(matrix, 'select_kernel', return_value=strict_kernel):
            with torch.autocast(_region(device), dtype=torch.bfloat16):
                out = jt.nn.matmul_transpose(x, w)
        gx, gw = torch.autograd.grad(out.sum(), (x, w))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][2:], (0, 1))
        self.assertTrue(out.dtype == torch.bfloat16)
        self.assertTrue(x.dtype == gx.dtype == torch.float32)
        self.assertTrue(w.dtype == gw.dtype == torch.bfloat16)
        for value in (x, w, out, gx, gw):
            value.sync()
            self.assertEqual(value.location(), 'cpu' if device == 'cpu' else 'device')
        np.testing.assert_array_equal(out.detach().float().cpu().numpy(), _INPUT @ _WEIGHT.T)
        np.testing.assert_array_equal(gx.detach().float().cpu().numpy(),
                                      np.broadcast_to(_WEIGHT.sum(0), _INPUT.shape))
        np.testing.assert_array_equal(gw.detach().float().cpu().numpy(),
                                      np.broadcast_to(_INPUT.sum(0), _WEIGHT.shape))
        np.testing.assert_array_equal(x.detach().float().cpu().numpy(), before_x)
        np.testing.assert_array_equal(w.detach().float().cpu().numpy(), before_w)

    def test_linear_uses_mixed_operands_under_autocast(self, device):
        x = torch.tensor(_INPUT, device=device, requires_grad=True)
        layer = torch.nn.Linear(4, 3, bias=False, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(_WEIGHT, device=device, dtype=torch.bfloat16))
        with torch.autocast(_region(device), dtype=torch.bfloat16):
            out = layer(x)
        gx, gw = torch.autograd.grad(out.sum(), (x, layer.weight))
        self.assertTrue(out.dtype == torch.bfloat16)
        self.assertTrue(x.dtype == gx.dtype == torch.float32)
        self.assertTrue(layer.weight.dtype == gw.dtype == torch.bfloat16)
        np.testing.assert_array_equal(out.detach().float().cpu().numpy(), _INPUT @ _WEIGHT.T)
        np.testing.assert_array_equal(gx.detach().float().cpu().numpy(),
                                      np.broadcast_to(_WEIGHT.sum(0), _INPUT.shape))
        np.testing.assert_array_equal(gw.detach().float().cpu().numpy(),
                                      np.broadcast_to(_INPUT.sum(0), _WEIGHT.shape))
        np.testing.assert_array_equal(layer.weight.detach().float().cpu().numpy(), _WEIGHT)

    def test_disabled_or_other_device_autocast_does_not_retype_selected_relay(self, device):
        x = torch.tensor(_INPUT, device=device)
        w = torch.tensor(_WEIGHT, device=device, dtype=torch.bfloat16)
        marker = object()
        for kind in ('disabled', 'other-device'):
            context = (torch.autocast(_region(device), dtype=torch.bfloat16, enabled=False)
                       if kind == 'disabled' else
                       torch.autocast('cuda' if device == 'cpu' else 'cpu', dtype=torch.bfloat16))
            with self.subTest(kind=kind):
                with mock.patch.object(matrix, 'select_kernel', return_value=mock.Mock(return_value=marker)) as select:
                    with context:
                        result = matrix._matmul_kernel_dispatch('matmul', x, w, 0, 1)
                self.assertIs(result, marker)
                args = select.return_value.call_args.args
                self.assertIs(args[0], x)
                self.assertIs(args[1], w)


instantiate_device_type_tests(TestAutocastMixedMatmulDispatch, globals())
