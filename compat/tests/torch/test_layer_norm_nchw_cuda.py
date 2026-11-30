"""CUDA inference LayerNorm reads permute(0, 2, 3, 1) NCHW views without contiguous copies."""
import contextlib
import unittest

import numpy as np
import torch
import torch.nn.functional as F
import jittor as jt

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.cuda.kernels.nn import layer_norm_cuda as kernel


@unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled,
                     "needs a real CUDA runtime")
class TestLayerNormNchwViewsCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.scope.enter_context(forbid_backend_fallbacks())
        self.addCleanup(self.scope.close)

    def test_channels_last_source_uses_the_dense_row_kernel(self):
        dtype = torch.float16
        x = torch.randn(2, 11, 13, 48, dtype=dtype, device="cuda")
        scale = torch.randn(48, dtype=dtype, device="cuda")
        bias = torch.randn(48, dtype=dtype, device="cuda")
        nchw = x.permute(0, 3, 1, 2)
        with torch.no_grad():
            # An elementwise producer preserves the channels-last storage of
            # its input. The final permutation already exposes dense rows.
            view = (nchw * 2).permute(0, 2, 3, 1)
            self.assertTrue(view.is_contiguous())
            self.assertIsNone(kernel._nchw_physical(view))
            actual = F.layer_norm(view, (48,), scale, bias)
            expected = F.layer_norm(x * 2, (48,), scale, bias)
            self.assertEqual(actual.device.type, "cuda")
            np.testing.assert_array_equal(actual.cpu().numpy(), expected.cpu().numpy())

    def test_nchw_permute_matches_contiguous(self):
        # Cover small feature maps and a large FP32 map that uses a tiled
        # copy before the dense affine kernel.
        shapes = [
            (1, 96, 56, 56),
            (2, 192, 28, 28),
            (1, 384, 14, 14),
            (2, 768, 7, 7),
            (1, 37, 17, 19),
            (2, 512, 32, 35),
        ]
        for dtype, atol, rtol in (
            (torch.float32, 1e-5, 1e-5),
            (torch.float16, 2e-3, 2e-3),
            (torch.bfloat16, 2e-2, 2e-2),
        ):
            for n, c, h, w in shapes:
                with self.subTest(dtype=dtype, shape=(n, c, h, w)):
                    torch.manual_seed(0)
                    x_nchw = torch.randn(n, c, h, w, device="cuda", dtype=dtype)
                    weight = torch.randn(c, device="cuda", dtype=dtype)
                    bias = torch.randn(c, device="cuda", dtype=dtype)
                    with torch.no_grad():
                        x_nhwc_view = x_nchw.permute(0, 2, 3, 1)
                        self.assertIsNotNone(kernel._nchw_physical(x_nhwc_view))
                        out_fused = F.layer_norm(x_nhwc_view, (c,), weight, bias, 1e-6)
                        out_contig = F.layer_norm(x_nhwc_view.contiguous(), (c,), weight, bias, 1e-6)
                        jt.sync_all(True)
                    self.assertEqual(out_fused.device.type, "cuda")
                    self.assertEqual(tuple(out_fused.shape), (n, h, w, c))
                    np.testing.assert_allclose(
                        out_fused.float().cpu().numpy(),
                        out_contig.float().cpu().numpy(),
                        atol=atol,
                        rtol=rtol,
                    )


if __name__ == "__main__":
    unittest.main()
