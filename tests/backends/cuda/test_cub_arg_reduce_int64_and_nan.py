# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for arg_reduce NaN propagation and int32 offset guard."""

import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability
from _helpers.assertions import expect_error


class TestArgReduceNanAndInt64Guard(unittest.TestCase):
    def _assert_matches_numpy(self, arr, op, dim, use_cuda):
        with jt.flag_scope(use_cuda=use_cuda, auto_convert_64_to_32=0):
            x = jt.array(arr, dtype=arr.dtype.name)
            self.assertEqual(str(x.dtype), arr.dtype.name)
            idx, val = jt.arg_reduce(x, op, dim, False)
            got_idx = idx.numpy()
            got_val = val.numpy()
        ref_idx = np.argmax(arr, axis=dim) if op == "max" else np.argmin(arr, axis=dim)
        ref_val = np.take_along_axis(arr, np.expand_dims(ref_idx, axis=dim), axis=dim)
        ref_val = np.squeeze(ref_val, axis=dim)
        np.testing.assert_array_equal(
            got_idx, ref_idx,
            err_msg=f"idx mismatch use_cuda={use_cuda} op={op} dtype={arr.dtype} shape={arr.shape}",
        )
        if np.issubdtype(arr.dtype, np.floating):
            np.testing.assert_array_equal(
                np.isnan(got_val), np.isnan(ref_val),
                err_msg=f"nan mask mismatch use_cuda={use_cuda} op={op} dtype={arr.dtype} shape={arr.shape}",
            )
            finite = ~np.isnan(ref_val)
            np.testing.assert_array_equal(got_val[finite], ref_val[finite])
        else:
            np.testing.assert_array_equal(got_val, ref_val)

    def _run_nan_matrix(self, use_cuda):
        for dtype in (np.float32, np.float64):
            # MC-6(b): width 34 (> warp size 32), lane 1 starts with NaN and also sees 9.0.
            x34 = np.zeros((2, 34), dtype=dtype)
            x34[:, 1] = np.nan
            x34[:, 33] = 9.0
            for op in ("max", "min"):
                self._assert_matches_numpy(x34, op, -1, use_cuda)

            # Non-last-axis NaN reduction (dim=0).
            x_t = x34.T.copy()
            for op in ("max", "min"):
                self._assert_matches_numpy(x_t, op, 0, use_cuda)

            # Multiple NaNs and finite ties: earliest NaN / smallest index wins.
            x_multi = np.array(
                [
                    [5.0, np.nan, 10.0, np.nan, -3.0],
                    [np.nan, 10.0, np.nan, -10.0, 2.0],
                    [1.0, 4.0, 4.0, -2.0, -2.0],
                ],
                dtype=dtype,
            )
            for op in ("max", "min"):
                self._assert_matches_numpy(x_multi, op, -1, use_cuda)

            # Single-segment 1-block (<= 8192) and 2-stage (> 8192).
            for width in (300, 10000):
                x1d = np.zeros((width,), dtype=dtype)
                x1d[1] = np.nan
                x1d[257] = 9.0
                x1d[width - 1] = np.nan
                for op in ("max", "min"):
                    self._assert_matches_numpy(x1d, op, 0, use_cuda)

            # Multi-segment wide (> 2048) hitting block_seg_arg_reduce.
            x_wide = np.zeros((3, 3000), dtype=dtype)
            x_wide[0, 1] = np.nan
            x_wide[0, 257] = 9.0
            x_wide[1, 2049] = np.nan
            x_wide[1, 10] = 5.0
            x_wide[2, 7] = 3.0
            x_wide[2, 2999] = 3.0
            for op in ("max", "min"):
                self._assert_matches_numpy(x_wide, op, -1, use_cuda)

        # Integer first-occurrence tie-break across int32 and int64.
        for idtype in (np.int32, np.int64):
            xi = np.array(
                [[3, 7, 7, -5, -5, 1], [0, 0, 0, 0, 0, 0]],
                dtype=idtype,
            )
            for op in ("max", "min"):
                self._assert_matches_numpy(xi, op, -1, use_cuda)

    def test_nan_and_tie_break_cpu(self):
        self._run_nan_matrix(use_cuda=0)

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "CUDA is required",
    )
    def test_nan_and_tie_break_cuda(self):
        self._run_nan_matrix(use_cuda=1)

        # Float16 shared-memory block path including >65535 segments so a single
        # block iterates across multiple segments and reuses shared memory safely.
        x16 = np.zeros((2, 40), dtype=np.float16)
        x16[:, 1] = np.nan
        x16[:, 33] = np.float16(9.0)
        for op in ("max", "min"):
            self._assert_matches_numpy(x16, op, -1, use_cuda=1)

        x16_many = np.zeros((65540, 40), dtype=np.float16)
        x16_many[0, 5] = np.float16(3.0)
        x16_many[65535, 1] = np.nan
        x16_many[65535, 33] = np.float16(9.0)
        x16_many[65539, 39] = np.float16(4.0)
        self._assert_matches_numpy(x16_many, "max", -1, use_cuda=1)

        # BFloat16 NaN propagation on CUDA.
        with jt.flag_scope(use_cuda=1):
            xbf_np = np.zeros((2, 40), dtype=np.float32)
            xbf_np[:, 1] = np.nan
            xbf_np[:, 33] = 9.0
            xbf = jt.array(xbf_np, dtype="float32").cast("bfloat16")
            for op in ("max", "min"):
                idx, val = jt.arg_reduce(xbf, op, -1, False)
                np.testing.assert_array_equal(idx.numpy(), np.array([1, 1], dtype=np.int32))
                self.assertTrue(np.all(np.isnan(val.float32().numpy())))

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "CUDA is required",
    )
    def test_cub_arg_reduce_rejects_int32_offset_overflow_directly(self):
        with jt.flag_scope(use_cuda=1):
            cub = jt.compile_extern.cub_ops
            big = jt.zeros((1, 2048), dtype="float32").broadcast((1048577, 2048))
            offsets = jt.zeros((1048578,), dtype="int32")
            expect_error(
                lambda: cub.cub_arg_reduce(big, offsets, "maximum", False),
                exc_type=RuntimeError,
                match="INT_MAX",
            )
            # Invalid direct segment offsets (out-of-range / empty) must not
            # leave output storage uninitialized or fault the GPU.
            small = jt.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
            bad_off = jt.array([0, 3, 7], dtype="int32")
            idx_b, val_b = cub.cub_arg_reduce(small, bad_off, "maximum", False)
            self.assertEqual(idx_b.numpy().tolist(), [2, 0])
            self.assertEqual(val_b.numpy().tolist(), [3.0, 0.0])

            # Empty reduction axis [2, 0] with zero offsets must deterministically
            # zero-initialize both CUDA outputs rather than leaving uninitialized memory.
            empty_x = jt.zeros((2, 0), dtype="float32")
            zero_off = jt.zeros((3,), dtype="int32")
            idx_e, val_e = cub.cub_arg_reduce(empty_x, zero_off, "maximum", False)
            self.assertEqual(idx_e.numpy().tolist(), [0, 0])
            self.assertEqual(val_e.numpy().tolist(), [0.0, 0.0])

            # Reduction extent > INT_MAX is rejected cleanly rather than truncating int32 indices.
            wide = jt.zeros((1, 1), dtype="float32").broadcast((1, (1 << 31) + 1))
            expect_error(
                lambda: jt.arg_reduce(wide, "max", 1, False),
                exc_type=RuntimeError,
                match="exceeds int32 index range",
            )

            # Runtime stays usable after rejections.
            ok = jt.array([[1.0, 3.0, 2.0]], dtype="float32")
            idx, val = jt.arg_reduce(ok, "max", -1, False)
            self.assertEqual(int(idx.item()), 1)
            self.assertEqual(float(val.item()), 3.0)

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "CUDA is required",
    )
    def test_arg_reduce_skips_cub_and_uses_cpu_fallback_when_num_exceeds_int32_max(self):
        """ArgReduceOp must not construct wrapped int32 offsets when x->num > INT_MAX."""
        with jt.flag_scope(use_cuda=1, auto_flush_ops=0):
            big = jt.zeros((1, 2048), dtype="float32").broadcast((1048577, 2048))
            idx, val = jt.arg_reduce(big, "max", -1, False)
            self.assertEqual(tuple(idx.shape), (1048577,))
            self.assertEqual(tuple(val.shape), (1048577,))
            # Oversized input must bypass cub_arg_reduce and bind generic CPU arg_reduce.
            self.assertEqual(idx._producer_name(), "arg_reduce")
            # End-to-end execution of a 2 GiB uint8 tensor (> INT_MAX elements)
            # through the 64-bit CPU fallback without CUDA offset wraparound.
            x_u8 = jt.zeros((1048577, 2048), dtype="uint8")
            x_u8[1048576, 1234] = 7
            idx_u8, val_u8 = jt.arg_reduce(x_u8, "max", -1, False)
            self.assertEqual(idx_u8._producer_name(), "arg_reduce")
            self.assertEqual(int(idx_u8[1048576].item()), 1234)
            self.assertEqual(int(val_u8[1048576].item()), 7)
            self.assertEqual(int(idx_u8[0].item()), 0)
            self.assertEqual(int(val_u8[0].item()), 0)


if __name__ == "__main__":
    unittest.main()
