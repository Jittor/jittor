# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for single-input StridedViewOp::grad on non-contiguous inputs.

Covers transposed inputs (FP32, FP64, complex64), gapped strided slices
(where physical span exceeds `x->num`), non-zero input & output storage offsets,
overlapping output views, 0-D scalars, empty tensors, and stride-0 expanded
inputs requiring multiplicity deduplication (including >2^24 multiplicities
where FP32 counters would saturate) on both CPU and CUDA.
"""

import unittest

import numpy as np

from _helpers import capability as _test_capability
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


def _has_cuda():
    return bool(_test_capability.check_accelerator("cuda", backend=jt).enabled)


class _StridedViewGradNonContigContract:
    use_cuda = 0

    def test_offset_grid_with_singleton_zero_and_overlapping_strides(self):
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            for shape, strides in (((3, 4), (2, 6)), ((2, 1, 3), (1, 99, 4)),
                                   ((2, 3, 4), (3, 0, 1)), ((1, 1, 1), (0, 0, 0))):
                with self.subTest(shape=shape, strides=strides):
                    data = np.arange(24, dtype=np.float32)
                    x = jt.array(data)
                    y = x._strided_view(shape, strides, 1)
                    weights = np.arange(y.numel(), dtype=np.float32).reshape(shape) + 1.
                    grad = jt.grad((y * jt.array(weights)).sum(), x)
                    if self.use_cuda:
                        grad.sync()
                        self.assertEqual(grad.location(), "device")
                    offsets = np.empty(shape, dtype=np.int64)
                    for index in np.ndindex(shape):
                        offsets[index] = 1 + sum(i * s for i, s in zip(index, strides))
                    expected = np.zeros_like(data)
                    np.add.at(expected, offsets, weights)
                    np.testing.assert_array_equal(y.numpy(), data[offsets])
                    np.testing.assert_array_equal(grad.numpy(), expected)

    def test_transposed_input_grad_fp32_fp64_complex64(self):
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            for dtype in ("float32", "float64"):
                b_np = np.arange(6, dtype=dtype).reshape((2, 3))
                w_np = np.arange(1, 7, dtype=dtype).reshape((2, 3))
                b = jt.array(b_np, dtype=dtype)
                w = jt.array(w_np, dtype=dtype)
                self.assertEqual(str(b.dtype), dtype)
                x = b.transpose(0, 1)
                y = x._strided_view((2, 3), (3, 1), 0)
                np.testing.assert_allclose(y.numpy(), b_np)
                loss = (y * w).sum()
                gb, gx = jt.grad(loss, [b, x])
                self.assertEqual(str(gb.dtype), dtype)
                self.assertEqual(str(gx.dtype), dtype)
                np.testing.assert_allclose(gb.numpy(), w_np)
                np.testing.assert_allclose(gx.numpy(), w_np.T)

            bc_np = (np.arange(6, dtype="float32") + 1j * np.arange(1, 7, dtype="float32")).reshape((2, 3)).astype("complex64")
            wc_np = (np.arange(2, 8, dtype="float32") - 1j * np.arange(3, 9, dtype="float32")).reshape((2, 3)).astype("complex64")
            bc = jt.array(bc_np, dtype="complex64")
            wc = jt.array(wc_np, dtype="complex64")
            xc = bc.transpose(0, 1)
            yc = xc._strided_view((2, 3), (3, 1), 0)
            loss_c = (yc * wc.conj()).real.sum()
            gbc, gxc = jt.grad(loss_c, [bc, xc])
            self.assertEqual(str(gbc.dtype), "complex64")
            self.assertEqual(str(gxc.dtype), "complex64")
            np.testing.assert_allclose(gbc.numpy(), wc_np, rtol=1e-5)
            np.testing.assert_allclose(gxc.numpy(), wc_np.T, rtol=1e-5)

    def test_gapped_slice_input_no_oob_and_exact_grad(self):
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            b_np = np.arange(6, dtype="float32").reshape((2, 3))
            w_np = np.array([[2.0, 3.0], [5.0, 7.0]], dtype="float32")
            b = jt.array(b_np, dtype="float32")
            w = jt.array(w_np, dtype="float32")
            x = b[:, ::2]  # shape (2, 2), strides (3, 2), physical span 6 > num 4
            y = x._strided_view((2, 2), (3, 2), 0)
            np.testing.assert_allclose(y.numpy(), b_np[:, ::2])
            loss = (y * w).sum()
            gx, gb = jt.grad(loss, [x, b])
            np.testing.assert_allclose(gx.numpy(), w_np)
            expected_b = np.zeros_like(b_np)
            expected_b[:, ::2] = w_np
            np.testing.assert_allclose(gb.numpy(), expected_b)

    def test_nonzero_input_and_output_storage_offsets_and_overlapping_output(self):
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            # Non-contiguous input starting at nonzero physical offset 1: b[:, 1::2]
            b_np = np.arange(15, dtype="float32").reshape((3, 5))
            b = jt.array(b_np, dtype="float32")
            x_off = b[:, 1::2]  # shape (3, 2), strides (5, 2), base offset 1
            y_off = x_off._strided_view((2, 2), (5, 2), 5)  # relative offset 5 -> rows 1..2
            np.testing.assert_allclose(y_off.numpy(), b_np[1:3, 1::2])
            w_off = np.array([[2.0, 3.0], [5.0, 7.0]], dtype="float32")
            gx_off, gb_off = jt.grad((y_off * jt.array(w_off, dtype="float32")).sum(), [x_off, b])
            expected_gx = np.array([[0.0, 0.0], [2.0, 3.0], [5.0, 7.0]], dtype="float32")
            np.testing.assert_allclose(gx_off.numpy(), expected_gx)
            expected_gb = np.zeros_like(b_np)
            expected_gb[:, 1::2] = expected_gx
            np.testing.assert_allclose(gb_off.numpy(), expected_gb)

            # Contiguous slice starting at nonzero physical offset (fast path)
            xc = b[1:]  # shape (2, 5), base offset 5
            yc = xc._strided_view((2, 3), (5, 1), 1)
            np.testing.assert_allclose(yc.numpy(), b_np[1:, 1:4])
            wc = np.arange(1, 7, dtype="float32").reshape((2, 3))
            gxc, gbc = jt.grad((yc * jt.array(wc, dtype="float32")).sum(), [xc, b])
            expected_gxc = np.zeros((2, 5), dtype="float32")
            expected_gxc[:, 1:4] = wc
            np.testing.assert_allclose(gxc.numpy(), expected_gxc)
            expected_gbc = np.zeros_like(b_np)
            expected_gbc[1:] = expected_gxc
            np.testing.assert_allclose(gbc.numpy(), expected_gbc)

            # Overlapping output view on gapped input
            b2 = jt.array(np.arange(12, dtype="float32").reshape((3, 4)), dtype="float32")
            x2 = b2[:, ::2]  # strides (4, 2), relative offsets {0,2,4,6,8,10}
            w2 = np.array([[10.0, 20.0], [30.0, 40.0]], dtype="float32")
            y2 = x2._strided_view((2, 2), (0, 2), 4)
            gx2 = jt.grad((y2 * jt.array(w2, dtype="float32")).sum(), x2).numpy()
            expected_gx2 = np.array([[0.0, 0.0], [40.0, 60.0], [0.0, 0.0]], dtype="float32")
            np.testing.assert_allclose(gx2, expected_gx2)

    def test_stride0_expanded_input_deduplicates_multiplicity(self):
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            b1_np = np.array([[1.0, 2.0, 3.0]], dtype="float32")
            w_np = np.array([2.0, 5.0, 9.0], dtype="float32")
            b1 = jt.array(b1_np, dtype="float32")
            x = b1.expand((4, 3))  # strides (0, 1), multiplicity 4 per element
            y = x._strided_view((3,), (1,), 0)
            loss = (y * jt.array(w_np, dtype="float32")).sum()
            gb1, gx = jt.grad(loss, [b1, x])
            np.testing.assert_allclose(gb1.numpy(), w_np.reshape((1, 3)), rtol=1e-5)
            np.testing.assert_allclose(
                gx.numpy(), np.broadcast_to(w_np / 4.0, (4, 3)), rtol=1e-5
            )

            # Expanded gapped slice: shape (2, 3), strides (8, 0) -> physical span 9 > numel 6
            b2 = jt.arange(16, dtype="float32").reshape((2, 8))
            x2 = b2[:, 0:1].expand((2, 3))
            y2 = x2._strided_view((2,), (8,), 0)
            w2 = jt.array([3.0, 6.0], dtype="float32")
            gb2, gx2 = jt.grad((y2 * w2).sum(), [b2, x2])
            expected_gb2 = np.zeros((2, 8), dtype="float32")
            expected_gb2[:, 0] = [3.0, 6.0]
            np.testing.assert_allclose(gb2.numpy(), expected_gb2, rtol=1e-5)
            expected_gx2 = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype="float32")
            np.testing.assert_allclose(gx2.numpy(), expected_gx2, rtol=1e-5)

    def test_large_expand_multiplicity_above_fp32_mantissa_limit(self):
        # 2^24 + 2^22 = 20,971,520 identical physical elements exceeds FP32's
        # exact integer ceiling (2^24); FP32 counts saturate at 2^24 (giving
        # gb = 1.25), whereas FP64 counts recover gb = 1.0 exactly.
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            n = (1 << 24) + (1 << 22)
            b = jt.array([2.5], dtype="float32")
            x = b.expand((n,))
            y = x._strided_view((1,), (1,), 0)
            gb = jt.grad(y.sum(), b).numpy()
            np.testing.assert_allclose(gb, [1.0], rtol=1e-5, atol=1e-6)

    def test_empty_scalar_and_contiguous_inputs(self):
        with jt.flag_scope(use_cuda=self.use_cuda), forbid_backend_fallbacks():
            b = jt.zeros((0, 3), dtype="float32")
            x = b.transpose(0, 1)
            y = x._strided_view((0, 3), (3, 1), 0)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertEqual(gx.shape, (3, 0))

            # 0-D scalar input and 0-D scalar output view
            s = jt.array(3.0, dtype="float32")
            ys = s._strided_view((), (), 0)
            gs = jt.grad((ys * 4.0).sum(), s).numpy()
            np.testing.assert_allclose(gs, 4.0)

            c = jt.arange(6, dtype="float32").reshape((2, 3))
            yc = c._strided_view((2, 2), (2, 1), 1)
            gc = jt.grad(yc.sum(), c).numpy()
            np.testing.assert_allclose(gc, [[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])


class TestStridedViewGradNonContigCpu(_StridedViewGradNonContigContract, unittest.TestCase):
    use_cuda = 0


class TestStridedViewGradNonContigCuda(_StridedViewGradNonContigContract, unittest.TestCase):
    use_cuda = 1

    @classmethod
    def setUpClass(cls):
        if not _has_cuda():
            raise unittest.SkipTest("a CUDA device is required")


if __name__ == "__main__":
    unittest.main()
