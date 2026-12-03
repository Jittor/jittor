"""Regression tests for cuBLAS 2D strided matmul, empty CUDA batched_nms,
zero-length CTC loss/grad on CPU and CUDA, generated CUDA grid_sample border
gradients, and FP16/FP32 short/tiled SDPA finite-min additive masks.
"""

import math
import unittest

import numpy as np

import jittor as jt
from jittor._runtime.dispatch import select_kernel


class TestCudaKernelsAndCtcRegressions(unittest.TestCase):
    def test_ctc_loss_zero_input_length_cpu_and_cuda(self):
        devices = ("cpu", "cuda") if jt.has_cuda else ("cpu",)
        for dev in devices:
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                lp = jt.full((1, 2, 2), -math.log(2.0), dtype="float32")
                lp.start_grad()
                targets = jt.array([[0], [0]], dtype="int32")
                input_lengths = jt.array([0, 1], dtype="int32")
                target_lengths = jt.array([0, 0], dtype="int32")

                loss = jt.ctc_loss(lp, targets, input_lengths, target_lengths, blank=0, reduction="none")
                loss_np = loss.numpy()
                np.testing.assert_allclose(loss_np, [0.0, math.log(2.0)], atol=1e-5)

                grad_lp = jt.grad((loss * jt.array([1.0, 0.0], dtype="float32")).sum(), lp)
                np.testing.assert_allclose(grad_lp.numpy(), np.zeros((1, 2, 2), dtype=np.float32), atol=1e-6)

                # Non-empty target with zero input_len -> +inf loss, zero grad for sample 0
                lp2 = jt.full((1, 2, 2), -math.log(2.0), dtype="float32")
                lp2.start_grad()
                target_lengths_nonempty = jt.array([1, 0], dtype="int32")
                loss2 = jt.ctc_loss(lp2, targets, input_lengths, target_lengths_nonempty, blank=0, reduction="none")
                loss2_np = loss2.numpy()
                self.assertTrue(np.isposinf(loss2_np[0]))
                np.testing.assert_allclose(loss2_np[1], math.log(2.0), atol=1e-5)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_cublas_matmul_2d_strided_views_and_grad(self):
        with jt.flag_scope(use_cuda=1, transpose_storage_view=1):
            base = jt.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype="float32")
            a = base[:, ::2]
            self.assertFalse(a._storage_is_contiguous())
            a.start_grad()
            eye = jt.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")

            out = jt.compile_extern.cublas_ops.cublas_matmul(a, eye, False, False)
            expected = np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32)
            np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)

            # Strided 2-D upstream gradient in backward
            dout_base = jt.array([[1.0, 100.0, 2.0, 200.0], [3.0, 300.0, 4.0, 400.0]], dtype="float32")
            dout = dout_base[:, ::2]
            a2 = jt.array([[1.0, 3.0], [5.0, 7.0]], dtype="float32")
            b2 = jt.array([[2.0, 0.0], [0.0, 3.0]], dtype="float32")
            a2.start_grad()
            y2 = jt.compile_extern.cublas_ops.cublas_matmul(a2, b2, False, False)
            da2 = jt.grad((y2 * dout).sum(), a2)
            expected_da2 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32) @ np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32).T
            np.testing.assert_allclose(da2.numpy(), expected_da2, atol=1e-5)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_empty_cuda_batched_nms_returns_empty_int64(self):
        import jittor.backends.cuda.kernels.misc.batched_nms_cuda  # noqa: F401

        with jt.flag_scope(use_cuda=1):
            boxes = jt.empty((0, 4), dtype="float32")
            scores = jt.empty((0,), dtype="float32")
            classes = jt.empty((0,), dtype="int64")
            kernel = select_kernel("vision.batched_nms", boxes, scores, classes, 0.5)
            self.assertIsNotNone(kernel)
            out = kernel(boxes, scores, classes, 0.5)
            out.sync()
            self.assertEqual(tuple(out.shape), (0,))
            self.assertEqual(str(out.dtype), "int64")

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_generated_cuda_grid_sample_border_grad_is_zero(self):
        from jittor.backends.cuda.kernels.nn import grid_sample_cuda as gs_cuda

        with jt.flag_scope(use_cuda=1):
            # Exercise the generated CUDA fallback directly (bilinear=0, border=1, align_corners=True)
            x = jt.array([[[[1.0, 3.0], [1.0, 3.0]]]], dtype="float32")
            x.start_grad()
            grid = jt.array([[[[-1.0, 0.0]]]], dtype="float32")
            grid.start_grad()
            y = gs_cuda._GridSample2dCuda(0, 1, True)(x, grid)
            np.testing.assert_allclose(y.numpy(), [[[[1.0]]]], atol=1e-6)
            dgrid = jt.grad(y.sum(), grid)
            np.testing.assert_allclose(dgrid.numpy(), np.zeros((1, 1, 1, 2), dtype=np.float32), atol=1e-6)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_short_and_tiled_sdpa_finite_min_additive_mask(self):
        from jittor.backends.cuda.kernels.nn import short_attention_cuda as short_sdpa

        fmin = float(np.finfo(np.float32).min)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # 1) FP16 short SDPA (lq <= 32, lk <= 32, b*h >= 8, d == 64)
            q16 = jt.zeros((1, 8, 2, 64), dtype="float16")
            k16 = jt.zeros((1, 8, 2, 64), dtype="float16")
            v16_np = np.empty((1, 8, 2, 64), dtype=np.float16)
            v16_np[:, :, 0, :] = 2.0
            v16_np[:, :, 1, :] = 6.0
            v16 = jt.array(v16_np)
            mask16_np = np.zeros((1, 8, 2, 2), dtype=np.float32)
            mask16_np[:, :, 0, :] = fmin
            mask16 = jt.array(mask16_np)

            out16 = short_sdpa._fast_encoder_attention_cuda(q16, k16, v16, attn_mask=mask16)
            if out16 is not None:
                # Both rows have equal logits across the 2 keys -> mean(2, 6) = 4.0
                np.testing.assert_allclose(out16.numpy(), np.full((1, 8, 2, 64), 4.0, dtype=np.float16), atol=1e-2)

            # 2) FP32 register-tiled SDPA (lq * lk >= 16384, d == 64)
            q32 = jt.zeros((1, 1, 128, 64), dtype="float32")
            k32 = jt.zeros((1, 1, 128, 64), dtype="float32")
            v32_np = np.empty((1, 1, 128, 64), dtype=np.float32)
            v32_np[:, :, :64, :] = 2.0
            v32_np[:, :, 64:, :] = 6.0
            v32 = jt.array(v32_np)
            mask32_np = np.zeros((1, 1, 128, 128), dtype=np.float32)
            mask32_np[:, :, 0, :] = fmin
            mask32 = jt.array(mask32_np)

            out32 = short_sdpa._fast_encoder_attention_cuda(q32, k32, v32, attn_mask=mask32)
            if out32 is not None:
                np.testing.assert_allclose(out32.numpy()[:, :, 0, :], np.full((1, 1, 64), 4.0, dtype=np.float32), atol=1e-4)


if __name__ == "__main__":
    unittest.main()
