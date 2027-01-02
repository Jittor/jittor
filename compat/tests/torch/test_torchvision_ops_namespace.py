"""torchvision.ops is a package so submodule imports work (timm needs ops.misc)."""

from __future__ import print_function

import unittest


class TestTorchvisionOpsNamespace(unittest.TestCase):
    def test_ops_submodule_import(self):
        import torchvision.ops.misc
        from torchvision.ops.misc import FrozenBatchNorm2d

        self.assertIsNotNone(FrozenBatchNorm2d)

    def test_ops_public_symbols_survive(self):
        import torchvision

        self.assertTrue(callable(torchvision.ops.box_convert))

    def test_frozen_batch_norm_2d_buffers_forward_backward_and_state_dict(self):
        import jittor as jt
        import numpy as np
        import torch
        import torchvision.ops
        from torchvision.ops.misc import FrozenBatchNorm2d

        self.assertIs(torchvision.ops.FrozenBatchNorm2d, FrozenBatchNorm2d)
        self.assertTrue(issubclass(FrozenBatchNorm2d, torch.nn.Module))

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            bn = torch.nn.BatchNorm2d(4, eps=1e-4).to(dev)
            with torch.no_grad():
                bn.weight.copy_(torch.tensor([1.2, 0.8, 1.5, 0.5], device=dev))
                bn.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4], device=dev))
                bn.running_mean.copy_(torch.tensor([0.25, -0.5, 0.75, 0.1], device=dev))
                bn.running_var.copy_(torch.tensor([1.5, 0.6, 2.0, 0.9], device=dev))
            bn.eval()

            fbn = FrozenBatchNorm2d(4, eps=1e-4).to(dev)
            self.assertEqual(list(fbn.parameters()), [])
            self.assertEqual(repr(fbn), "FrozenBatchNorm2d(4, eps=0.0001)")
            # BatchNorm2d state_dict includes num_batches_tracked; FrozenBatchNorm2d ignores it.
            sd = {k: v.clone() for k, v in bn.state_dict().items()}
            self.assertIn("num_batches_tracked", sd)
            fbn.load_state_dict(sd, strict=True)
            self.assertEqual(fbn.weight.shape, (4,))
            self.assertEqual(fbn.bias.shape, (4,))

            x_ref = torch.randn(2, 4, 5, 5, device=dev, requires_grad=True)
            x_got = x_ref.detach().clone().requires_grad_(True)
            y_ref = bn(x_ref)
            y_got = fbn(x_got)
            jt.sync_all(True)
            np.testing.assert_allclose(
                y_got.detach().cpu().numpy(),
                y_ref.detach().cpu().numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
            y_ref.sum().backward()
            y_got.sum().backward()
            jt.sync_all(True)
            np.testing.assert_allclose(
                x_got.grad.detach().cpu().numpy(),
                x_ref.grad.detach().cpu().numpy(),
                rtol=1e-5,
                atol=1e-5,
            )


if __name__ == '__main__':
    unittest.main()
