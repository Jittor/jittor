# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file "LICENSE.txt", which is part of this source code package.
# ***************************************************************
import unittest
import numpy as np
import jittor as jt
from _helpers import capability as _test_capability


def _has_cuda():
    return _test_capability.check_accelerator("cuda", backend=jt).enabled


def _generated_sources(rep):
    texts = []
    for row in rep[1:]:
        path = row[1]
        if path and path.endswith(".cc"):
            with open(path, encoding="utf-8") as f:
                texts.append(f.read())
    return "\n".join(texts)


class TestCudaReduceCodegen(unittest.TestCase):
    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_long_column_reduce_caps_reduction_grid(self):
        rng = np.random.default_rng(20270102)
        value = rng.standard_normal((8192, 256)).astype(np.float32)
        x = jt.array(value)
        x.sync()
        with jt.profile_scope(compile_options={"test_long_column_cap": 1}) as rep:
            y = jt.reduce(x, "add", (0,))
            y.sync()
        source = _generated_sources(rep)
        self.assertRegex(source, r"std::min\(std::max\(\(\d+\)/[24], 32\),65536\)")
        self.assertIn("( range0)>=8192", source)
        np.testing.assert_allclose(y.numpy(), value.sum(axis=0), rtol=3e-3, atol=5e-4)

        fused = jt.cos(x) * x
        fused = fused * 2.0 + x
        with jt.profile_scope(compile_options={"test_long_fused_column_cap": 1}) as fused_rep:
            fused_y = jt.reduce(fused, "add", (0,))
            fused_y.sync()
        fused_source = _generated_sources(fused_rep)
        self.assertIn("65536", fused_source)
        self.assertIn("( range0)>=8192", fused_source)
        fused_ref = (np.cos(value) * value * 2.0 + value).sum(axis=0)
        np.testing.assert_allclose(fused_y.numpy(), fused_ref, rtol=3e-3, atol=5e-4)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1, use_nvrtc=1, profiler_enable=0, jit_tier="1", cuda_kernel_math="strict")
    def test_nvrtc_column_write_through_split_k(self):
        for shape in ((65536, 64), (81920, 256), (1025, 33), (2049, 7),
                      (64, 33), (1025, 4096)):
            value = np.random.default_rng(sum(shape)).standard_normal(shape).astype(np.float32)
            x = jt.array(value)
            x.sync()
            before = jt.core._nvrtc_stats()[3]
            z = jt.cos(x) * x
            y = jt.reduce(z, "add", (0,))
            jt.sync([z, y])
            self.assertGreater(
                jt.core._nvrtc_stats()[3], before,
                f"expected NVRTC column_write_through launch for shape {shape}",
            )
            z_ref = np.cos(value) * value
            np.testing.assert_allclose(z.numpy(), z_ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(y.numpy(), z_ref.sum(axis=0), rtol=5e-4, atol=1e-3)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_warp_reduce_generalized_ops_and_warp_direct(self):
        rng = np.random.default_rng(2026)

        for dtype, tol in [("bfloat16", 3e-2), ("float16", 2e-2),
                           ("float32", 1e-4), ("float64", 1e-10)]:
            with jt.flag_scope(auto_convert_64_to_32=0):
                base = (rng.standard_normal((16, 129)) * 0.4 - 1.5).astype(
                    "float32" if dtype == "bfloat16" else dtype
                )
                pos = (0.9 + rng.uniform(0.0, 0.2, size=(16, 64))).astype(
                    "float32" if dtype == "bfloat16" else dtype
                )
                x = jt.array(base).cast(dtype)
                xp = jt.array(pos).cast(dtype)
                x.sync()
                xp.sync()
                x_ref = x.numpy().astype(np.float64)
                xp_ref = xp.numpy().astype(np.float64)

                for dims in [(1,), (0,)]:
                    for op, ref_fn in [("maximum", np.max), ("minimum", np.min)]:
                        y = jt.reduce(x, op, dims)
                        expected = ref_fn(x_ref, axis=dims)
                        np.testing.assert_allclose(
                            y.numpy().astype(np.float64), expected, rtol=tol, atol=tol
                        )
                    ym = jt.reduce(xp, "multiply", dims)
                    expected_m = np.prod(xp_ref, axis=dims)
                    np.testing.assert_allclose(
                        ym.numpy().astype(np.float64), expected_m, rtol=tol, atol=tol
                    )

        # Outer outputs = 512 >= 256 so warp_direct (tnum1==32) actually executes
        # and skips the init kernel.
        arr_mul = (0.98 + rng.uniform(0.0, 0.04, size=(512, 256))).astype(np.float32)
        x_mul = jt.array(arr_mul)
        x_mul.sync()
        with jt.profile_scope(compile_options={"test_cuda_red_mul_wd": 1}) as rep:
            y_mul = jt.reduce(x_mul, "multiply", (1,))
            y_mul.sync()
        src_mul = _generated_sources(rep)
        self.assertIn("__shfl_down_sync", src_mul)
        self.assertIn("==32)", src_mul)
        np.testing.assert_allclose(y_mul.numpy(), np.prod(arr_mul, axis=1), rtol=1e-4, atol=1e-4)

        # Ordered-int float32 max preserves FloatAtomicFixPass and warp shuffle.
        x_neg = jt.array((-rng.uniform(1.0, 10.0, size=(32, 256))).astype(np.float32))
        x_neg.sync()
        with jt.profile_scope(compile_options={"test_cuda_red_fmax": 1}) as rep:
            y_neg = jt.reduce(x_neg, "maximum", (1,))
            y_neg.sync()
        src_max = _generated_sources(rep)
        self.assertIn("__shfl_down_sync", src_max)
        self.assertIn("fix_float(", src_max)
        np.testing.assert_allclose(y_neg.numpy(), x_neg.numpy().max(axis=1), rtol=1e-6, atol=1e-6)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_subwarp_block_width_safety(self):
        # P0-1 regression: sub-warp cuda_thread_num (8, 16) must not enable
        # full-mask warp-direct stores or skip initialization unsafely.
        rng = np.random.default_rng(101)
        arr_i32 = rng.integers(1, 1 << 20, size=(256, 64), dtype=np.int32)
        arr_f32 = (0.98 + rng.uniform(0.0, 0.04, size=(256, 64))).astype(np.float32)
        expected_xor = np.bitwise_xor.reduce(arr_i32, axis=1)
        expected_mul = np.prod(arr_f32, axis=1)

        # Pre-dirty allocator pool with non-zero bytes to expose skipped-init bugs.
        dirty = jt.full((256, 64), 0x5A5A5A5A, dtype="int32")
        dirty.sync()
        del dirty

        for tn in (8, 16, 32, 64):
            with jt.flag_scope(compile_options={"cuda_thread_num": tn, f"test_subwarp_{tn}": 1}):
                xi = jt.array(arr_i32)
                xi.sync()
                yi = jt.reduce(xi, "bitwise_xor", (1,))
                np.testing.assert_array_equal(yi.numpy(), expected_xor)

                xf = jt.array(arr_f32)
                xf.sync()
                yf = jt.reduce(xf, "multiply", (1,))
                np.testing.assert_allclose(yf.numpy(), expected_mul, rtol=1e-4, atol=1e-4)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_para_opt_level_zero_and_exclude_pass_safety(self):
        # P0-2 regression: para_opt_level=0 must not skip initialization while
        # executing atomics on (128, 8192) axis-0 reductions.
        rng = np.random.default_rng(202)
        arr = rng.integers(1, 1 << 20, size=(128, 8192), dtype=np.int32)
        expected = np.bitwise_xor.reduce(arr, axis=0)
        dirty = jt.full((8192,), 0x5A5A5A5A, dtype="int32")
        dirty.sync()
        del dirty
        with jt.flag_scope(para_opt_level=0, compile_options={"test_para0_xor": 1}):
            x = jt.array(arr)
            x.sync()
            y = jt.reduce(x, "bitwise_xor", (0,))
            np.testing.assert_array_equal(y.numpy(), expected)

        # P1-2 regression: exclude_pass="warp_reduce" must still preserve
        # direct-store / initialization correctness.
        arr2 = rng.integers(1, 1 << 20, size=(512, 128), dtype=np.int32)
        expected2 = np.bitwise_xor.reduce(arr2, axis=1)
        dirty2 = jt.full((512,), 0x5A5A5A5A, dtype="int32")
        dirty2.sync()
        del dirty2
        with jt.flag_scope(exclude_pass="warp_reduce", compile_options={"test_excl_wr": 1}):
            x2 = jt.array(arr2)
            x2.sync()
            y2 = jt.reduce(x2, "bitwise_xor", (1,))
            np.testing.assert_array_equal(y2.numpy(), expected2)

            # Non-last-axis direct store under exclude_pass="warp_reduce"
            x3 = jt.array(arr[:64, :8192])
            x3.sync()
            y3 = jt.reduce(x3, "bitwise_xor", (0,))
            np.testing.assert_array_equal(y3.numpy(), np.bitwise_xor.reduce(arr[:64, :8192], axis=0))

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_float_mul_no_serial_overflow(self):
        # Regression: (64, 8192) floating-point products over axis 0 with half
        # large rows and half reciprocal rows must stay finite (1.0) across
        # FP16, FP32, and FP64 instead of serializing into overflow.
        cases = [
            ("float16", np.float16, 2.0, 0.5, 1e-3),
            ("float32", np.float32, 16.0, 1.0 / 16.0, 1e-4),
            ("float64", np.float64, float(2**32), float(2**-32), 1e-9),
        ]
        for dtype_name, np_dt, hi, lo, tol in cases:
            with jt.flag_scope(auto_convert_64_to_32=0):
                arr = np.empty((64, 8192), dtype=np_dt)
                arr[:32, :] = np_dt(hi)
                arr[32:, :] = np_dt(lo)
                x = jt.array(arr)
                x.sync()
                with jt.flag_scope(compile_options={f"test_{dtype_name}_mul_no_ovf": 1}):
                    y = jt.reduce(x, "multiply", (0,))
                    out = y.numpy()
                self.assertTrue(np.all(np.isfinite(out)), f"{dtype_name} multiply overflowed: {out[:8]}")
                np.testing.assert_allclose(
                    out.astype(np.float64), np.ones((8192,), dtype=np.float64), rtol=tol, atol=tol
                )

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_small_fixed_launch_budget_preserves_init(self):
        # Regression: fix_thread_num + cuda_thread_num=16 + cuda_block_num=1
        # (and fused ops with cuda_thread_num=16 + cuda_block_num=1) have total
        # thread budget < 32, so ParallelPass clamps tn0 >= 5 and can yield
        # tnum0 > 1; initialization must NOT be skipped against dirty memory.
        rng = np.random.default_rng(314)
        arr = rng.integers(0, 1 << 20, size=(64, 8192), dtype=np.int32)
        expected = np.bitwise_xor.reduce(arr, axis=0)
        x = jt.array(arr)
        x.sync()
        for tag, opts in [
            ("fix_16_1", {"fix_thread_num": 1, "cuda_thread_num": 16, "cuda_block_num": 1}),
            ("nofix_16_1", {"cuda_thread_num": 16, "cuda_block_num": 1}),
        ]:
            poison = jt.full((8192,), 0x5A5A5A5A, dtype="int32")
            poison.sync()
            del poison
            jt.gc()
            o = dict(opts)
            o[f"test_small_budget_{tag}"] = 1
            with jt.flag_scope(compile_options=o):
                y = jt.reduce(x, "bitwise_xor", (0,))
                np.testing.assert_array_equal(y.numpy(), expected)
            # Also test a fused op (> 3*n_reduce ops) so ParallelPass skips /4 clamp.
            poison2 = jt.full((8192,), 0x5A5A5A5A, dtype="int32")
            poison2.sync()
            del poison2
            jt.gc()
            o2 = dict(opts)
            o2[f"test_small_budget_fused_{tag}"] = 1
            with jt.flag_scope(compile_options=o2):
                z = (((x ^ 1) ^ 2) ^ 4) ^ 8
                yf = jt.reduce(z, "bitwise_xor", (0,))
                exp_f = np.bitwise_xor.reduce((((arr ^ 1) ^ 2) ^ 4) ^ 8, axis=0)
                np.testing.assert_array_equal(yf.numpy(), exp_f)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_float_nan_propagation_in_warp_and_block_reduce(self):
        for dtype in ("float32", "float64", "bfloat16", "float16"):
            with jt.flag_scope(auto_convert_64_to_32=0):
                for nan_val in (np.nan, -np.nan):
                    arr2 = np.full((8, 128), -2.5, dtype=np.float64)
                    arr2[3, 77] = nan_val
                    x2 = jt.array(arr2.astype(np.float32 if dtype != "float64" else np.float64)).cast(dtype)
                    x2.sync()
                    for op in ("maximum", "minimum"):
                        out = jt.reduce(x2, op, (1,)).numpy().astype(np.float64)
                        self.assertTrue(np.isnan(out[3]), f"{dtype} {op} 2D lost NaN")
                        self.assertTrue(np.all(np.isfinite(np.delete(out, 3))))

                    arr1 = np.full((4096,), -2.5, dtype=np.float64)
                    arr1[1234] = nan_val
                    x1 = jt.array(arr1.astype(np.float32 if dtype != "float64" else np.float64)).cast(dtype)
                    x1.sync()
                    for op in ("maximum", "minimum"):
                        out1 = jt.reduce(x1, op, (0,)).numpy().astype(np.float64)
                        self.assertTrue(np.isnan(out1).all(), f"{dtype} {op} 1D lost NaN")

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_bitwise_reductions_warp_and_1d_block(self):
        rng = np.random.default_rng(99)
        for dtype in ("int32", "int64"):
            with jt.flag_scope(auto_convert_64_to_32=0):
                for shape, dims in [((16, 256), (1,)), ((16, 129), (0,)), ((4097,), (0,)), ((17,), (0,))]:
                    arr = rng.integers(0, 1 << 20, size=shape, dtype=dtype)
                    x = jt.array(arr)
                    x.sync()
                    for op, ref_fn in [
                        ("bitwise_and", np.bitwise_and.reduce),
                        ("bitwise_or", np.bitwise_or.reduce),
                        ("bitwise_xor", np.bitwise_xor.reduce),
                    ]:
                        y = jt.reduce(x, op, dims)
                        expected = ref_fn(arr, axis=dims)
                        np.testing.assert_array_equal(y.numpy(), expected)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_1d_block_reduce_vectorize_and_options(self):
        rng = np.random.default_rng(7)
        for n in (1, 7, 17, 31, 32, 33, 255, 256, 257, 4097, 16384):
            arr = (rng.standard_normal(n) * 0.25).astype(np.float32)
            x = jt.array(arr)
            x.sync()
            np.testing.assert_allclose(jt.reduce(x, "add", (0,)).numpy(), np.sum(arr), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(jt.reduce(x, "maximum", (0,)).numpy(), np.max(arr), rtol=1e-5, atol=1e-5)

            xb = x.cast("bfloat16")
            xb.sync()
            np.testing.assert_allclose(
                jt.reduce(xb, "add", (0,)).numpy().astype(np.float32),
                np.sum(xb.numpy().astype(np.float32)),
                rtol=5e-2,
                atol=5e-2,
            )

        # Verify generated 1D reduction emits both 128-bit vector load and block shared fold.
        x_big = jt.randn((16384,)).cast("bfloat16")
        x_big.sync()
        with jt.profile_scope(compile_options={"test_cuda_red_1d_vec": 1}) as rep:
            y_big = jt.reduce(x_big, "add", (0,))
            y_big.sync()
        src_1d = _generated_sources(rep)
        self.assertIn("_vr_raw_", src_1d)
        self.assertIn("_wr_smem", src_1d)

        # Multiple flushes in one 1D kernel (fused sum + sum-of-squares).
        arr_multi = (rng.standard_normal(16384) * 0.2).astype(np.float32)
        xm = jt.array(arr_multi)
        xm.sync()
        with jt.profile_scope(compile_options={"test_cuda_red_1d_multi": 1}) as rep:
            ym = jt.reduce(xm, "add", (0,)) + jt.reduce(xm * xm, "add", (0,))
            ym.sync()
        np.testing.assert_allclose(
            ym.numpy(), np.sum(arr_multi) + np.sum(arr_multi * arr_multi), rtol=1e-4, atol=1e-4
        )

        # Disabled / constrained launch options must still produce exact results.
        for tag, opts in [
            ("no_wr", {"no_warp_reduce": 1}),
            ("fix_tn", {"fix_thread_num": 1}),
            ("cbn4", {"cuda_block_num": 4}),
            ("tn16", {"cuda_thread_num": 16}),
        ]:
            opts = dict(opts)
            opts[f"test_1d_opt_{tag}"] = 1
            with jt.flag_scope(compile_options=opts):
                y_opt = jt.reduce(xm, "add", (0,))
                np.testing.assert_allclose(y_opt.numpy(), np.sum(arr_multi), rtol=1e-4, atol=1e-4)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_non_last_axis_direct_store_boundaries_and_empty(self):
        rng = np.random.default_rng(42)
        # Boundary pairs around 8192 (range<=256) and 32768 (range>256) outer output elements.
        for shape in [(64, 8191), (64, 8192), (257, 32767), (257, 32768)]:
            arr = rng.integers(0, 1000, size=shape, dtype=np.int32)
            x = jt.array(arr)
            x.sync()
            y = jt.reduce(x, "bitwise_xor", (0,))
            np.testing.assert_array_equal(y.numpy(), np.bitwise_xor.reduce(arr, axis=0))

        # Verify init-skip + direct-store codegen for non-last-axis dim=1.
        arr3 = (rng.standard_normal((32, 128, 256)) * 0.5).astype(np.float32)
        x3 = jt.array(arr3)
        x3.sync()
        with jt.profile_scope(compile_options={"test_cuda_red_nonlast": 1}) as rep:
            y3 = jt.reduce(x3, "add", (1,))
            y3.sync()
        np.testing.assert_allclose(y3.numpy(), arr3.sum(axis=1), rtol=1e-4, atol=1e-4)
        src = _generated_sources(rep)
        self.assertIn("==1)", src)
        self.assertIn("if (!(", src)

        # Empty reductions must return identity values (and NaN for empty mean)
        # and guard nonpositive reduction ranges before get_thread_range_log.
        self.assertIn("<=0 ? 0 : get_thread_range_log", src)
        for out_n in (64, 8192):
            empty0 = jt.zeros((0, out_n), dtype="float32")
            empty0.sync()
            np.testing.assert_array_equal(jt.reduce(empty0, "add", (0,)).numpy(), np.zeros((out_n,), dtype=np.float32))
            np.testing.assert_array_equal(jt.reduce(empty0, "multiply", (0,)).numpy(), np.ones((out_n,), dtype=np.float32))
            self.assertTrue(np.isnan(jt.reduce(empty0, "mean", (0,)).numpy()).all())

            empty0_i = jt.zeros((0, out_n), dtype="int32")
            empty0_i.sync()
            np.testing.assert_array_equal(
                jt.reduce(empty0_i, "bitwise_xor", (0,)).numpy(), np.zeros((out_n,), dtype=np.int32)
            )

            empty1 = jt.zeros((out_n, 0), dtype="float32")
            empty1.sync()
            np.testing.assert_array_equal(jt.reduce(empty1, "add", (1,)).numpy(), np.zeros((out_n,), dtype=np.float32))
            np.testing.assert_array_equal(jt.reduce(empty1, "multiply", (1,)).numpy(), np.ones((out_n,), dtype=np.float32))
            self.assertTrue(np.isnan(jt.reduce(empty1, "mean", (1,)).numpy()).all())


if __name__ == "__main__":
    unittest.main()
