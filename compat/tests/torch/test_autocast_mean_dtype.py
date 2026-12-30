"""Torch mean keeps its input dtype and FP32 cotangent under autocast."""
import numpy as np
import jittor as jt
import torch

from jittor._runtime import forbid_backend_fallbacks
from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests


def _region(device):
    return 'cpu' if device == 'cpu' else 'npu' if device == 'npu' else 'cuda'


def _resident(test, value, device):
    value.sync()
    test.assertEqual(value.location(), 'cpu' if device == 'cpu' else 'device')


class TestAutocastMeanDtype(cu.JittorTestCase):
    def test_fp32_mean_preserves_output_and_gradient_precision(self, device):
        source = ((np.arange(1536).reshape(1, 2, 768) % 97 - 48) / 31).astype(np.float32)
        x = torch.tensor(source, device=device, requires_grad=True)
        before = int(jt.flags.amp_reg)
        with forbid_backend_fallbacks():
            with torch.autocast(_region(device), dtype=torch.bfloat16):
                region_register = int(jt.flags.amp_reg)
                loss = x.square().mean()
                self.assertTrue(loss.dtype == torch.float32)
                self.assertEqual(int(jt.flags.amp_reg), region_register)
            self.assertEqual(int(jt.flags.amp_reg), before)
            gradient, = torch.autograd.grad(loss, (x,))
            self.assertTrue(gradient.dtype == torch.float32)
            _resident(self, loss, device)
            _resident(self, gradient, device)
            expected_loss = np.mean(source.astype(np.float64) ** 2)
            expected_gradient = 2 * source.astype(np.float64) / source.size
            np.testing.assert_allclose(loss.detach().cpu().numpy(), expected_loss,
                                       rtol=3e-5, atol=3e-5)
            np.testing.assert_allclose(gradient.detach().cpu().numpy(), expected_gradient,
                                       rtol=3e-4, atol=2e-7)

    def test_mean_preserves_low_precision_and_explicit_dtype(self, device):
        low = torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16, device=device)
        wide = low.float()
        with forbid_backend_fallbacks():
            with torch.autocast(_region(device), dtype=torch.bfloat16):
                implicit = low.mean()
                promoted = torch.mean(low, dtype=torch.float32)
                requested = wide.mean(dtype=torch.bfloat16)
            for result, dtype in [(implicit, torch.bfloat16), (promoted, torch.float32),
                                  (requested, torch.bfloat16)]:
                self.assertTrue(result.dtype == dtype)
                _resident(self, result, device)
                np.testing.assert_array_equal(result.detach().float().cpu().numpy(), 2.5)

    def test_mean_out_keeps_identity_dtype_and_dimensions(self, device):
        x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device=device)
        out = torch.empty((2,), dtype=torch.float32, device=device)
        with forbid_backend_fallbacks():
            with torch.autocast(_region(device), dtype=torch.bfloat16):
                result = torch.mean(x, dim=1, out=out)
            self.assertIs(result, out)
            self.assertTrue(result.dtype == torch.float32)
            _resident(self, result, device)
            np.testing.assert_array_equal(result.detach().cpu().numpy(), [1.5, 3.5])


instantiate_device_type_tests(TestAutocastMeanDtype, globals())
