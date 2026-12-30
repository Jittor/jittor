"""Regression tests for #19168 (jt.var/jt.std large-mean overflow) and #19140 (rfft complex input)."""
import unittest

import jittor as jt
import numpy as np

from _helpers import capability as _test_capability

_MODES = [0] + ([1] if _test_capability.check_accelerator("cuda", backend=jt).enabled else [])


class TestVarStdOverflowAndRfftComplex(unittest.TestCase):
    def test_var_std_large_constant_mixed_magnitude_complex_and_invalid_dim(self):
        # Regression for #19168
        for use_cuda in _MODES:
            with self.subTest(use_cuda=use_cuda), jt.flag_scope(use_cuda=use_cuda):
                x = jt.ones((9, 1024), dtype="float32") * 1e30
                np.testing.assert_array_equal(jt.var(x, dim=1).numpy(), np.zeros(9, dtype=np.float32))
                np.testing.assert_array_equal(jt.var(x, dim=1, correction=0).numpy(), np.zeros(9, dtype=np.float32))
                np.testing.assert_array_equal(jt.var(x, dim=1, correction=1).numpy(), np.zeros(9, dtype=np.float32))
                np.testing.assert_array_equal(jt.std(x, dim=1).numpy(), np.zeros(9, dtype=np.float32))
                self.assertEqual(float(jt.var(x).numpy()), 0.0)
                self.assertEqual(float(jt.std(x).numpy()), 0.0)

                x38 = jt.ones((3,), dtype="float32") * 1e38
                self.assertEqual(float(jt.var(x38).numpy()), 0.0)

                x_small = jt.ones((4, 257), dtype="float32") * 1e30
                np.testing.assert_array_equal(jt.var(x_small, dim=1).numpy(), np.zeros(4, dtype=np.float32))
                np.testing.assert_array_equal(jt.var(x_small, dim=0).numpy(), np.zeros(257, dtype=np.float32))

                y = jt.array([1e7 + 1.0, 1e7 + 2.0, 1e7 + 3.0], dtype="float32").start_grad()
                vy = jt.var(y, unbiased=True)
                gy, = jt.grad(vy, [y])
                np.testing.assert_allclose(float(vy.numpy()), 1.0, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(gy.numpy(), [-1.0, 0.0, 1.0], rtol=1e-5, atol=1e-5)

                xm = jt.array([float(2**25), -float(2**25), 1.0, -1.0], dtype="float32").start_grad()
                vm_val = jt.var(xm, unbiased=True)
                gm, = jt.grad(vm_val, [xm])
                np.testing.assert_allclose(
                    gm.numpy()[2:], [2.0 / 3.0, -2.0 / 3.0], rtol=1e-5, atol=1e-5
                )

                zc = jt.array(np.full((4, 16), 1e30 + 1e30j, dtype=np.complex64))
                np.testing.assert_array_equal(jt.var(zc, dim=1).numpy(), np.zeros(4, dtype=np.float32))
                z2 = jt.array(np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64))
                np.testing.assert_allclose(float(jt.var(z2, unbiased=True).numpy()), 4.0, rtol=1e-5, atol=1e-5)

                mixed = jt.array(
                    [[float("nan"), 1e30, 1e30], [1e30, float("inf"), 1e30], [1e30, 1e30, 1e30]],
                    dtype="float32",
                )
                vm = jt.var(mixed, dim=1).numpy()
                self.assertTrue(np.isnan(vm[0]))
                self.assertTrue(np.isnan(vm[1]))
                self.assertEqual(float(vm[2]), 0.0)

                m2 = jt.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
                with self.assertRaises(IndexError):
                    jt.var(m2, dim=-3)
                with self.assertRaises(IndexError):
                    jt.std(m2, dim=-3)
                with self.assertRaises(RuntimeError):
                    jt.var(m2, dims=(0, 0))
                with self.assertRaises(RuntimeError):
                    jt.var(m2, dims=(0, -2))
                np.testing.assert_allclose(
                    float(jt.var(m2, dims=()).numpy()),
                    float(jt.var(m2).numpy()),
                    rtol=1e-6, atol=1e-6,
                )

        if 1 in _MODES:
            with jt.flag_scope(use_cuda=0):
                xc = (jt.ones((4, 64), dtype="float32") * 1e30).cuda()
                vc = jt.var(xc, dim=1)
                vc.sync()
                self.assertEqual(vc.location(), "device")
                np.testing.assert_array_equal(vc.numpy(), np.zeros(4, dtype=np.float32))

    def test_native_rfft_rejects_complex_inputs(self):
        # Regression for #19140
        for use_cuda in _MODES:
            with self.subTest(use_cuda=use_cuda), jt.flag_scope(use_cuda=use_cuda):
                z = jt.array(np.ones(8, dtype=np.complex64))
                with self.assertRaises(RuntimeError):
                    jt.fft.rfft(z)
                with self.assertRaises(RuntimeError):
                    jt.fft.rfft2(z.reshape(2, 4))
                with self.assertRaises(RuntimeError):
                    jt.fft.rfftn(z.reshape(2, 4))


if __name__ == "__main__":
    unittest.main()
