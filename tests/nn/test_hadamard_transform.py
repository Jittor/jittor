# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Unit tests for jittor.nn.hadamard_transform (CPU, autograd, CUDA)."""
import unittest

import numpy as np

import jittor as jt


def _fwht_numpy(x, scale=1.0):
    """Exact Sylvester Fast Walsh-Hadamard Transform reference in float64."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    width = shape[-1]
    if arr.size == 0:
        return np.zeros(shape, dtype=np.float64)
    h = arr.reshape((-1, width)).copy()
    step = 1
    while step < width:
        paired = h.reshape((-1, width // (2 * step), 2, step))
        a = paired[:, :, 0, :].copy()
        b = paired[:, :, 1, :].copy()
        paired[:, :, 0, :] = a + b
        paired[:, :, 1, :] = a - b
        h = paired.reshape((-1, width))
        step *= 2
    if scale != 1.0:
        h *= float(scale)
    return h.reshape(shape)


class TestHadamardTransform(unittest.TestCase):
    def test_cpu_widths_shapes_dtypes_and_involution(self):
        rng = np.random.RandomState(11)
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            for width in (1, 2, 4, 8, 16, 64, 256):
                x_np = rng.randn(3, width).astype("float32") * 0.25
                got = jt.nn.hadamard_transform(jt.array(x_np)).numpy()
                ref = _fwht_numpy(x_np)
                np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-5)

                # Orthonormal scale = width ** -0.5 is involutory
                inv_scale = width ** -0.5
                y = jt.nn.hadamard_transform(jt.array(x_np), scale=inv_scale)
                roundtrip = jt.nn.hadamard_transform(y, scale=inv_scale).numpy()
                np.testing.assert_allclose(roundtrip, x_np, atol=1e-4, rtol=1e-5)

            # 1D, 3D, 4D shapes, negative/zero scale, and float64 precision
            with jt.flag_scope(auto_convert_64_to_32=0):
                for shape in ((8,), (2, 3, 16), (2, 1, 2, 32)):
                    x64 = rng.randn(*shape).astype("float64") * 0.3
                    x64_j = jt.array(x64)
                    self.assertEqual(str(x64_j.dtype), "float64")
                    got64 = jt.nn.hadamard_transform(x64_j, scale=-0.5).numpy()
                    ref64 = _fwht_numpy(x64, scale=-0.5)
                    self.assertEqual(got64.dtype, np.float64)
                    np.testing.assert_allclose(got64, ref64, atol=1e-12, rtol=1e-12)

            x0 = rng.randn(2, 16).astype("float32")
            np.testing.assert_array_equal(
                jt.nn.hadamard_transform(jt.array(x0), scale=0.0).numpy(),
                np.zeros_like(x0),
            )

            # Extreme FP64 magnitude regression on CPU portable path (no pre-scale overflow)
            with jt.flag_scope(auto_convert_64_to_32=0):
                for w in (2, 64):
                    x_f64_big = np.zeros((1, w), dtype=np.float64)
                    x_f64_big[0, 0] = 2.0 ** 1023
                    x_f64_big[0, 1] = 2.0 ** 1023
                    x_f64_j = jt.array(x_f64_big)
                    got_half = jt.nn.hadamard_transform(x_f64_j, scale=0.5).numpy()
                    ref_half = np.zeros((1, w), dtype=np.float64)
                    ref_half[0, ::2] = 2.0 ** 1023
                    np.testing.assert_array_equal(got_half, ref_half)
                    np.testing.assert_array_equal(
                        jt.nn.hadamard_transform(x_f64_j, scale=0.0).numpy(),
                        np.zeros((1, w), dtype=np.float64),
                    )
                    got_small_sc = jt.nn.hadamard_transform(x_f64_j, scale=2.0 ** -1022).numpy()
                    ref_small_sc = np.zeros((1, w), dtype=np.float64)
                    ref_small_sc[0, ::2] = 4.0
                    np.testing.assert_array_equal(got_small_sc, ref_small_sc)

            # Extreme BF16 exponent regression on CPU portable path (no FP32 overflow)
            x_bf_huge = jt.full((1, 16), float(2.0 ** 125), "bfloat16")
            got_bf_div16 = jt.nn.hadamard_transform(x_bf_huge, scale=1.0 / 16.0).float32().numpy()
            np.testing.assert_allclose(got_bf_div16[0, 0], float(2.0 ** 125), rtol=2e-2, atol=0)
            np.testing.assert_array_equal(got_bf_div16[0, 1:], np.zeros((15,), dtype=np.float32))
            got_bf_zero = jt.nn.hadamard_transform(x_bf_huge, scale=0.0).float32().numpy()
            np.testing.assert_array_equal(got_bf_zero, np.zeros((1, 16), dtype=np.float32))
            got_bf_tiny_sc = jt.nn.hadamard_transform(x_bf_huge, scale=1e-39).float32().numpy()
            np.testing.assert_allclose(
                got_bf_tiny_sc[0, 0], float(16.0 * (2.0 ** 125) * 1e-39), rtol=2e-2, atol=0
            )
            np.testing.assert_array_equal(got_bf_tiny_sc[0, 1:], np.zeros((15,), dtype=np.float32))

            # Half/bfloat16 CPU portable path + non-contiguous input + AMP guard
            x_nc = rng.randn(4, 16).astype("float32").T
            for dtype, atol in (("float16", 5e-3), ("bfloat16", 2e-2)):
                x_j = jt.array(x_nc.copy()).cast(dtype).transpose(1, 0)
                x_f = x_j.float32().numpy()
                with jt.flag_scope(amp_reg=1):
                    out_h = jt.nn.hadamard_transform(x_j, scale=4 ** -0.5)
                self.assertEqual(str(out_h.dtype), dtype)
                got_h = out_h.float32().numpy()
                np.testing.assert_allclose(got_h, _fwht_numpy(x_f, scale=4 ** -0.5), atol=atol, rtol=0)

            # Empty leading dimensions preserve shape and dtype
            empty = jt.zeros((0, 16), "float32")
            out_empty = jt.nn.hadamard_transform(empty, scale=0.25)
            self.assertEqual(tuple(out_empty.shape), (0, 16))
            self.assertEqual(str(out_empty.dtype), "float32")

    def test_autograd_self_adjoint_gradient_cpu(self):
        rng = np.random.RandomState(23)
        with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0):
            for dtype, atol in (("float32", 1e-4), ("float64", 1e-11)):
                for width, scale in ((1, 1.0), (1, -0.75), (8, 8 ** -0.5), (32, 0.25)):
                    x_np = rng.randn(2, 3, width).astype(dtype) * 0.2
                    g_np = rng.randn(2, 3, width).astype(dtype) * 0.2
                    x = jt.array(x_np)
                    self.assertEqual(str(x.dtype), dtype)
                    x.start_grad()
                    y = jt.nn.hadamard_transform(x, scale=scale)
                    loss = (y * jt.array(g_np)).sum()
                    gx = jt.grad(loss, x).numpy()
                    self.assertEqual(gx.dtype, np.dtype(dtype))
                    # Sylvester Hadamard matrix is symmetric: d/dx <g, s H x> = s H g
                    expected_gx = _fwht_numpy(g_np, scale=scale)
                    np.testing.assert_allclose(gx, expected_gx, atol=atol, rtol=1e-5)

            # Empty tensor retains zero-grad connectivity
            xe = jt.zeros((0, 8), "float32")
            xe.start_grad()
            ye = jt.nn.hadamard_transform(xe)
            ge = jt.grad(ye.sum(), xe)
            self.assertEqual(tuple(ge.shape), (0, 8))

            # Extreme FP64 self-adjoint backward regression (no g * (scale * width) overflow)
            for w in (2, 64):
                x_big = np.zeros((1, w), dtype=np.float64)
                x_big[0, 0] = 2.0 ** 1023
                x_big[0, 1] = 2.0 ** 1023
                g_big = np.zeros((1, w), dtype=np.float64)
                g_big[0, 1] = 2.0 ** 1023
                signs = np.where(np.arange(w) % 2 == 0, 1.0, -1.0).reshape((1, w))
                for sc, mag in ((0.5, 2.0 ** 1022), (2.0 ** -1022, 2.0), (0.0, 0.0)):
                    xb = jt.array(x_big)
                    xb.start_grad()
                    yb = jt.nn.hadamard_transform(xb, scale=sc)
                    gxb = jt.grad((yb * jt.array(g_big)).sum(), xb).numpy()
                    self.assertEqual(gxb.dtype, np.float64)
                    expected = signs * mag if mag != 0.0 else np.zeros((1, w), dtype=np.float64)
                    np.testing.assert_array_equal(gxb, expected)

            # Second-order gradient through extreme FP64 self-adjoint backward
            # (gx2 * v2 sums finite +2**1022 and -2**1022 to 0.0, with no NaN)
            x2 = np.zeros((1, 64), dtype=np.float64)
            x2[0, 0] = 2.0 ** 1023
            x2[0, 1] = 2.0 ** 1023
            u2 = np.zeros((1, 64), dtype=np.float64)
            u2[0, 1] = 1.0
            v2 = np.zeros((1, 64), dtype=np.float64)
            v2[0, 0] = 2.0 ** 1023
            v2[0, 1] = 2.0 ** 1023
            x2_j = jt.array(x2)
            x2_j.start_grad()
            u2_j = jt.array(u2)
            u2_j.start_grad()
            y2_j = jt.nn.hadamard_transform(x2_j, scale=0.5)
            gx2_j = jt.grad((y2_j * u2_j).sum(), x2_j)
            loss2 = (gx2_j * jt.array(v2)).sum()
            self.assertEqual(float(loss2.item()), 0.0)
            gu2 = jt.grad(loss2, u2_j).numpy()
            ref_gu2 = np.zeros((1, 64), dtype=np.float64)
            ref_gu2[0, ::2] = 2.0 ** 1023
            np.testing.assert_array_equal(gu2, ref_gu2)

            # Mixed-dtype upstream grad must promote to float64 before transform
            class _InjectGrad(jt.Function):
                def __init__(self, g_var):
                    self.g_var = g_var

                def execute(self, y):
                    return y.sum()

                def grad(self, _):
                    return self.g_var

            mixed_cases = [
                ((1, 2), jt.array(np.array([[2.0 ** 127, 2.0 ** 127]], dtype=np.float32)),
                 1.0, np.array([[2.0 ** 128, 0.0]], dtype=np.float64)),
                ((1, 2), jt.array(np.array([[1.0, 1.0]], dtype=np.float32)),
                 2.0 ** -1022, np.array([[2.0 ** -1021, 0.0]], dtype=np.float64)),
                ((1, 2), jt.array(np.array([[32768.0, 0.0]], dtype=np.float32)).cast("float16"),
                 2.0, np.array([[65536.0, 65536.0]], dtype=np.float64)),
                ((1, 1), jt.array(np.array([[1.0]], dtype=np.float32)),
                 1.0, np.array([[1.0]], dtype=np.float64)),
                ((1, 1), jt.array(np.array([[2.0 ** 127]], dtype=np.float32)),
                 2.0, np.array([[2.0 ** 128]], dtype=np.float64)),
                ((1, 1), jt.array(np.array([[1.0]], dtype=np.float32)),
                 2.0 ** -1022, np.array([[2.0 ** -1022]], dtype=np.float64)),
                ((0, 8), jt.zeros((0, 8), "float32"),
                 1.0, np.zeros((0, 8), dtype=np.float64)),
            ]
            for shape_m, g_low, sc, expected_f64 in mixed_cases:
                xm = jt.zeros(shape_m, "float64")
                xm.start_grad()
                ym = jt.nn.hadamard_transform(xm, scale=sc)
                gxm = jt.grad(_InjectGrad(g_low)(ym), xm).numpy()
                self.assertEqual(gxm.dtype, np.float64)
                np.testing.assert_array_equal(gxm, expected_f64)

    def test_validation_errors(self):
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            with self.assertRaises(TypeError):
                jt.nn.hadamard_transform(np.ones((4,), dtype="float32"))
            with self.assertRaises(ValueError):
                jt.nn.hadamard_transform(jt.array(1.0).reshape(()))
            with self.assertRaises(ValueError):
                jt.nn.hadamard_transform(jt.zeros((2, 8), "int32"))
            for bad_width in (0, 3, 6, 12, 100):
                with self.assertRaises(ValueError):
                    jt.nn.hadamard_transform(jt.zeros((2, bad_width), "float32"))
            with self.assertRaises(TypeError):
                jt.nn.hadamard_transform(jt.zeros((2, 8), "float32"), scale=True)
            for bad_scale in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    jt.nn.hadamard_transform(jt.zeros((2, 8), "float32"), scale=bad_scale)

    def test_cuda_kernels_edge_cases_and_autograd(self):
        if not jt.has_cuda or not getattr(jt.compiler, "is_cuda", False):
            self.skipTest("CUDA required")
        from jittor._runtime.dispatch import override_kernel, select_kernel
        from jittor.backends.cuda.kernels.nn import hadamard_cuda as _hc

        raw_cuda = getattr(_hc._hadamard_transform_cuda, "__wrapped__", _hc._hadamard_transform_cuda)
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), jt.no_grad():
            for dt in ("float16", "bfloat16", "float32", "float64"):
                x_s = jt.ones((2, 16), dt)
                self.assertIs(select_kernel("nn.hadamard_transform.inference", x_s, scale=1.0), raw_cuda)
            x_i32 = jt.ones((2, 16), "int32")
            self.assertIsNone(select_kernel("nn.hadamard_transform.inference", x_i32, scale=1.0))

        rng = np.random.RandomState(41)
        hits = [0]

        def _spy(*args, **kwargs):
            res = raw_cuda(*args, **kwargs)
            self.assertIsNotNone(res, "hadamard_transform CUDA kernel unexpectedly returned None")
            hits[0] += 1
            return res

        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), jt.no_grad(), \
             override_kernel("nn.hadamard_transform.inference", "cuda", _spy):
            # Explicit normalization check on all-ones vector for all 4 dtypes
            for dt in ("float16", "bfloat16", "float32", "float64"):
                ones = jt.ones((1, 16), dt)
                got_unnorm = jt.nn.hadamard_transform(ones, scale=1.0).float64().numpy()
                got_ortho = jt.nn.hadamard_transform(ones, scale=16 ** -0.5).float64().numpy()
                got_neg = jt.nn.hadamard_transform(ones, scale=-(16 ** -0.5)).float64().numpy()
                ref_unnorm = np.zeros((1, 16), dtype=np.float64)
                ref_unnorm[0, 0] = 16.0
                ref_ortho = np.zeros((1, 16), dtype=np.float64)
                ref_ortho[0, 0] = 4.0
                atol = 1e-12 if dt == "float64" else 1e-2
                np.testing.assert_allclose(got_unnorm, ref_unnorm, atol=atol, rtol=0)
                np.testing.assert_allclose(got_ortho, ref_ortho, atol=atol, rtol=0)
                np.testing.assert_allclose(got_neg, -ref_ortho, atol=atol, rtol=0)

            # AMP (amp_reg=1) must preserve dtype and values across padded & unpadded shapes
            for dt in ("float16", "bfloat16"):
                x_amp = jt.ones((12, 16), dt)
                with jt.flag_scope(amp_reg=1):
                    y_amp = jt.nn.hadamard_transform(x_amp, scale=16 ** -0.5)
                self.assertEqual(str(y_amp.dtype), dt)
                ref_amp = np.zeros((12, 16), dtype=np.float32)
                ref_amp[:, 0] = 4.0
                np.testing.assert_allclose(y_amp.float32().numpy(), ref_amp, atol=1e-2, rtol=0)

            # Multi-stage FP16 intermediate overflow regression:
            # (1, 256) with first 16 entries = 32768, rest 0, scale = 1/16 -> exact 32768 at 0,16,...,240
            x_fp16_256 = np.zeros((1, 256), dtype=np.float16)
            x_fp16_256[0, :16] = np.float16(32768.0)
            got_fp16_256 = jt.nn.hadamard_transform(
                jt.array(x_fp16_256), scale=1.0 / 16.0
            ).float32().numpy()
            ref_fp16_256 = np.zeros((1, 256), dtype=np.float32)
            ref_fp16_256[0, ::16] = 32768.0
            np.testing.assert_array_equal(got_fp16_256, ref_fp16_256)

            # Extreme FP64 magnitude regression across warp (2), smem (64), and 2-pass (4096)
            for w in (2, 64, 4096):
                x_f64_big = np.zeros((1, w), dtype=np.float64)
                x_f64_big[0, 0] = 2.0 ** 1023
                x_f64_big[0, 1] = 2.0 ** 1023
                x_f64_j = jt.array(x_f64_big)
                got_half = jt.nn.hadamard_transform(x_f64_j, scale=0.5).numpy()
                ref_half = np.zeros((1, w), dtype=np.float64)
                ref_half[0, ::2] = 2.0 ** 1023
                np.testing.assert_array_equal(got_half, ref_half)
                np.testing.assert_array_equal(
                    jt.nn.hadamard_transform(x_f64_j, scale=0.0).numpy(),
                    np.zeros((1, w), dtype=np.float64),
                )
                got_small_sc = jt.nn.hadamard_transform(x_f64_j, scale=2.0 ** -1022).numpy()
                ref_small_sc = np.zeros((1, w), dtype=np.float64)
                ref_small_sc[0, ::2] = 4.0
                np.testing.assert_array_equal(got_small_sc, ref_small_sc)

            # Extreme FP16 & BF16 scaling regressions (no spurious Inf/NaN)
            x_big = jt.full((1, 16), 32768.0, "float16")
            np.testing.assert_array_equal(
                jt.nn.hadamard_transform(x_big, scale=0.0).float32().numpy(),
                np.zeros((1, 16), dtype=np.float32),
            )
            got_div16 = jt.nn.hadamard_transform(x_big, scale=1.0 / 16.0).float32().numpy()
            ref_div16 = np.zeros((1, 16), dtype=np.float32)
            ref_div16[0, 0] = 32768.0
            np.testing.assert_array_equal(got_div16, ref_div16)

            x_bf_huge = jt.full((1, 16), float(2.0 ** 125), "bfloat16")
            got_bf_div16 = jt.nn.hadamard_transform(x_bf_huge, scale=1.0 / 16.0).float32().numpy()
            np.testing.assert_allclose(got_bf_div16[0, 0], float(2.0 ** 125), rtol=2e-2, atol=0)
            np.testing.assert_array_equal(got_bf_div16[0, 1:], np.zeros((15,), dtype=np.float32))
            np.testing.assert_array_equal(
                jt.nn.hadamard_transform(x_bf_huge, scale=0.0).float32().numpy(),
                np.zeros((1, 16), dtype=np.float32),
            )
            got_bf_tiny_sc = jt.nn.hadamard_transform(x_bf_huge, scale=1e-39).float32().numpy()
            np.testing.assert_allclose(
                got_bf_tiny_sc[0, 0], float(16.0 * (2.0 ** 125) * 1e-39), rtol=2e-2, atol=0
            )
            np.testing.assert_array_equal(got_bf_tiny_sc[0, 1:], np.zeros((15,), dtype=np.float32))

            x_tiny = jt.full((1, 16), float(2.0 ** -100), "bfloat16")
            got_huge_sc = jt.nn.hadamard_transform(x_tiny, scale=1e38).float32().numpy()
            self.assertFalse(np.isnan(got_huge_sc).any() or np.isinf(got_huge_sc).any())
            expected_huge = float(16.0 * (2.0 ** -100) * 1e38)
            np.testing.assert_allclose(got_huge_sc[0, 0], expected_huge, rtol=2e-2, atol=0)
            np.testing.assert_array_equal(got_huge_sc[0, 1:], np.zeros((15,), dtype=np.float32))

            # Cover warp (2..32), shared-mem (64..2048), and two-pass Kronecker (4096..32768)
            cases = [
                ((1, 2), "float16", 1.0, 5e-3),
                ((3, 4), "float32", 4 ** -0.5, 1e-5),
                ((3, 8), "bfloat16", 1.0, 2e-2),
                ((5, 16), "float64", 16 ** -0.5, 1e-12),
                ((7, 32), "float16", 32 ** -0.5, 5e-3),
                ((7, 64), "bfloat16", 64 ** -0.5, 2e-2),
                ((5, 128), "float16", 128 ** -0.5, 5e-3),
                ((1, 128), "float32", -0.25, 1e-4),
                ((2, 256), "bfloat16", 256 ** -0.5, 2e-2),
                ((3, 256), "float16", 256 ** -0.5, 5e-3),
                ((3, 256), "bfloat16", 1.0, 0.1),
                ((2, 512), "float16", 512 ** -0.5, 5e-3),
                ((2, 1024), "bfloat16", 1024 ** -0.5, 2e-2),
                ((2, 2048), "float64", 2048 ** -0.5, 1e-11),
                ((1, 4096), "float16", 4096 ** -0.5, 5e-3),
                ((2, 8192), "float32", 8192 ** -0.5, 1e-4),
                ((1, 16384), "bfloat16", 16384 ** -0.5, 3e-2),
                ((1, 32768), "float16", 32768 ** -0.5, 5e-3),
            ]
            for shape, dtype, scale, atol in cases:
                width = shape[-1]
                amp = 0.25 / (width ** 0.5) if scale == 1.0 else 0.5
                x_np = (rng.randn(*shape) * amp).astype("float64" if dtype == "float64" else "float32")
                x_j = jt.array(x_np) if dtype == "float64" else jt.array(x_np).cast(dtype)
                x_before = x_j.float64().numpy().copy()
                out = jt.nn.hadamard_transform(x_j, scale=scale)
                self.assertEqual(str(out.dtype), dtype)
                got, x_after = jt.fetch_sync([out.float64(), x_j.float64()])
                # Out-of-place guarantee: input buffer is never mutated
                np.testing.assert_array_equal(x_after, x_before)
                ref = _fwht_numpy(x_before, scale=scale)
                self.assertFalse(np.isnan(got).any())
                self.assertGreater(float(np.max(np.abs(ref))), 2.0 * atol)
                np.testing.assert_allclose(got, ref, atol=atol, rtol=0)

            # High-signal basis-vector tests for large two-pass widths
            basis_cases = [
                (4096, "float16", 4096 ** -0.5, 5e-3),
                (16384, "bfloat16", 16384 ** -0.5, 2e-2),
                (32768, "float16", 32768 ** -0.5, 5e-3),
            ]
            for width, dtype, scale, atol in basis_cases:
                x_basis = np.zeros((1, width), dtype=np.float32)
                x_basis[0, 0] = float(width ** 0.5) * 0.5
                x_basis[0, 1] = float(width ** 0.5) * 0.25
                x_basis[0, width - 1] = -float(width ** 0.5) * 0.125
                x_j = jt.array(x_basis).cast(dtype)
                x_before = x_j.float64().numpy().copy()
                got = jt.nn.hadamard_transform(x_j, scale=scale).float64().numpy()
                ref = _fwht_numpy(x_before, scale=scale)
                self.assertGreater(float(np.max(np.abs(ref))), 0.5)
                np.testing.assert_allclose(got, ref, atol=atol, rtol=0)

            # Unaligned 1-element-offset views, DLPack zero-copy unaligned pointer,
            # non-contiguous transpose, and 0-stride broadcast views
            for total, shape, dtype, atol in (
                (256, (2, 128), "bfloat16", 2e-2),
                (512, (2, 256), "float16", 5e-3),
            ):
                buf = jt.array(rng.randn(total + 1).astype("float32") * 0.4).cast(dtype)
                x_off = buf[1:total + 1].reshape(shape)
                self.assertEqual(int(x_off._storage_offset()), 1)
                xf_off = x_off.float64().numpy()
                sc = shape[-1] ** -0.5
                got_off = jt.nn.hadamard_transform(x_off, scale=sc).float64().numpy()
                ref_off = _fwht_numpy(xf_off, scale=sc)
                self.assertGreater(float(np.max(np.abs(ref_off))), 2.0 * atol)
                np.testing.assert_allclose(got_off, ref_off, atol=atol, rtol=0)

            buf_dl = jt.array(rng.randn(257).astype("float32") * 0.4).cast("float16")
            x_dl = jt.from_dlpack(jt.to_dlpack(buf_dl[1:])).reshape((2, 128))
            self.assertEqual(int(x_dl._storage_offset()), 0)
            self.assertNotEqual(int(x_dl._storage_address) % 16, 0)
            xf_dl = x_dl.float64().numpy()
            got_dl = jt.nn.hadamard_transform(x_dl, scale=128 ** -0.5).float64().numpy()
            ref_dl = _fwht_numpy(xf_dl, scale=128 ** -0.5)
            self.assertGreater(float(np.max(np.abs(ref_dl))), 0.2)
            np.testing.assert_allclose(got_dl, ref_dl, atol=5e-3, rtol=0)

            x_t = jt.array(rng.randn(32, 3).astype("float32") * 0.4).cast("float16").transpose(1, 0)
            xf_t = x_t.float64().numpy()
            got_t = jt.nn.hadamard_transform(x_t, scale=32 ** -0.5).float64().numpy()
            np.testing.assert_allclose(got_t, _fwht_numpy(xf_t, scale=32 ** -0.5), atol=5e-3, rtol=0)

            x_bc = jt.array(rng.randn(1, 16).astype("float32") * 0.4).broadcast((4, 16))
            xf_bc = x_bc.float64().numpy()
            got_bc = jt.nn.hadamard_transform(x_bc, scale=16 ** -0.5).float64().numpy()
            np.testing.assert_allclose(got_bc, _fwht_numpy(xf_bc, scale=16 ** -0.5), atol=1e-5, rtol=0)

        expected_hits = 12 + 2 + 1 + 9 + 2 + 3 + 1 + len(cases) + len(basis_cases) + 2 + 1 + 1 + 1
        self.assertEqual(hits[0], expected_hits)

        # CUDA autograd (float32, float64, float16, bfloat16) and extreme FP64 backward
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            for dtype, atol in (("float32", 1e-4), ("float64", 1e-11), ("float16", 2e-2), ("bfloat16", 4e-2)):
                x_np = (rng.randn(2, 16) * 0.2).astype("float64" if dtype == "float64" else "float32")
                g_np = (rng.randn(2, 16) * 0.2).astype("float64" if dtype == "float64" else "float32")
                x_g = jt.array(x_np) if dtype == "float64" else jt.array(x_np).cast(dtype)
                g_g = jt.array(g_np) if dtype == "float64" else jt.array(g_np).cast(dtype)
                g_ref = g_g.float64().numpy()
                x_g.start_grad()
                y_g = jt.nn.hadamard_transform(x_g, scale=16 ** -0.5)
                gx_g = jt.grad((y_g.float64() * g_g.float64()).sum(), x_g).float64().numpy()
                np.testing.assert_allclose(gx_g, _fwht_numpy(g_ref, scale=16 ** -0.5), atol=atol, rtol=1e-4)

            for w in (2, 64):
                x_big = np.zeros((1, w), dtype=np.float64)
                x_big[0, 0] = 2.0 ** 1023
                x_big[0, 1] = 2.0 ** 1023
                g_big = np.zeros((1, w), dtype=np.float64)
                g_big[0, 1] = 2.0 ** 1023
                signs = np.where(np.arange(w) % 2 == 0, 1.0, -1.0).reshape((1, w))
                for sc, mag in ((0.5, 2.0 ** 1022), (2.0 ** -1022, 2.0), (0.0, 0.0)):
                    xb = jt.array(x_big)
                    xb.start_grad()
                    yb = jt.nn.hadamard_transform(xb, scale=sc)
                    gxb = jt.grad((yb * jt.array(g_big)).sum(), xb).numpy()
                    self.assertEqual(gxb.dtype, np.float64)
                    expected = signs * mag if mag != 0.0 else np.zeros((1, w), dtype=np.float64)
                    np.testing.assert_array_equal(gxb, expected)

    def test_cuda_direct_fp64_rounding_boundaries(self):
        if not jt.has_cuda:
            self.skipTest("CUDA not available")
        # Direct FP64 -> FP16/BF16 rounding must avoid FP64 -> FP32 -> FP16/BF16 double rounding.
        # FP16: 65504 + 16 - 2**-10 = 65519.9990234375 < 65520 (halfway to inf), so direct
        # rounding yields 65504.0 while double rounding via FP32 overflows to +inf.
        # BF16: (1 + 2**-7) + 2**-8 - 2**-25 < 1 + 2**-7 + 2**-8 (tie with odd LSB), so direct
        # rounding yields 1 + 2**-7 while double rounding via FP32 rounds up to 1 + 2**-6.
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), jt.no_grad():
            for width in (4, 64, 4096):
                fp16_row = np.zeros((1, width), dtype=np.float16)
                fp16_row[0, 0] = np.float16(65504.0)
                fp16_row[0, 1] = np.float16(16.0)
                fp16_row[0, 2] = np.float16(-(2.0 ** -10))
                y16 = jt.nn.hadamard_transform(jt.array(fp16_row), scale=1.0).float64().numpy()
                self.assertEqual(y16[0, 0], 65504.0, f"FP16 double-rounding overflow at width={width}")

                # Subnormal & negative-zero preservation for FP16
                sub16 = np.zeros((1, width), dtype=np.float16)
                sub16[0, 0] = np.float16(2.0 ** -24)
                sub16[0, 1] = np.float16(2.0 ** -24)
                y16_sub = jt.nn.hadamard_transform(jt.array(sub16), scale=0.5).float64().numpy()
                self.assertEqual(y16_sub[0, 0], 2.0 ** -24)

                # BF16 double-rounding boundary
                bf16_vals = np.zeros((1, width), dtype=np.float32)
                bf16_vals[0, 0] = np.float32(1.0 + 2.0 ** -7)
                bf16_vals[0, 1] = np.float32(2.0 ** -8)
                bf16_vals[0, 2] = np.float32(-(2.0 ** -25))
                x_bf16 = jt.array(bf16_vals).cast("bfloat16")
                y_bf16 = jt.nn.hadamard_transform(x_bf16, scale=1.0).float64().numpy()
                self.assertEqual(
                    y_bf16[0, 0],
                    1.0 + 2.0 ** -7,
                    f"BF16 double-rounding mismatch at width={width}: got {y_bf16[0, 0]!r}",
                )

                # BF16 subnormal rounding boundary
                sub_bf = np.zeros((1, width), dtype=np.float32)
                sub_bf[0, 0] = np.float32(2.0 ** -133)
                sub_bf[0, 1] = np.float32(2.0 ** -133)
                y_bf_sub = jt.nn.hadamard_transform(jt.array(sub_bf).cast("bfloat16"), scale=0.5).float64().numpy()
                self.assertEqual(y_bf_sub[0, 0], 2.0 ** -133)


if __name__ == "__main__":
    unittest.main()
