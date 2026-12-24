# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""RemoveIntermediatePass must preserve narrow integer & bool dtypes when fusing."""

import os
import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


def _capture_generated_source(build_fn, tag):
    with jt.profile_scope(
        compile_options={"_mc11_narrow": tag}, enable_tuner=0
    ) as rep:
        got = build_fn()
    src = ""
    for row in rep[1:]:
        for cell in row:
            if isinstance(cell, str) and cell.endswith(".cc") and os.path.exists(cell):
                with open(cell, encoding="utf-8") as f:
                    src += f.read()
    return got, src


class TestRemoveIntermediateNarrowInt(unittest.TestCase):
    def _assert_fused_matches_materialized(self, use_cuda, use_nvrtc):
        with jt.flag_scope(use_cuda=use_cuda, use_nvrtc=use_nvrtc):
            x_u8 = jt.array(np.array([0, 1, 127, 255], dtype=np.uint8))
            x_u8.sync()
            fused = jt.bitwise_not(x_u8).int32().numpy()
            mat_tmp = jt.bitwise_not(x_u8)
            mat_tmp.sync()
            mat = mat_tmp.int32().numpy()
            expected = np.bitwise_not(np.array([0, 1, 127, 255], dtype=np.uint8)).astype(np.int32)
            np.testing.assert_array_equal(fused, expected)
            np.testing.assert_array_equal(fused, mat)

            a_u8 = jt.array(np.array([200, 255, 128, 20], dtype=np.uint8))
            b_u8 = jt.array(np.array([100, 1, 128, 20], dtype=np.uint8))
            a_u8.sync()
            b_u8.sync()
            for fn, np_fn in (
                (lambda a, b: a + b, lambda a, b: a + b),
                (lambda a, b: b - a, lambda a, b: b - a),
                (lambda a, b: a * b, lambda a, b: a * b),
            ):
                got_f = fn(a_u8, b_u8).int32().numpy()
                tmp = fn(a_u8, b_u8)
                tmp.sync()
                got_m = tmp.int32().numpy()
                ref = np_fn(
                    np.array([200, 255, 128, 20], dtype=np.uint8),
                    np.array([100, 1, 128, 20], dtype=np.uint8),
                ).astype(np.int32)
                np.testing.assert_array_equal(got_f, ref)
                np.testing.assert_array_equal(got_f, got_m)

            a_i8 = jt.array(np.array([100, -100, 0, -1], dtype=np.int8))
            b_i8 = jt.array(np.array([100, -100, 1, 1], dtype=np.int8))
            a_i8.sync()
            b_i8.sync()
            np.testing.assert_array_equal(
                (a_i8 + b_i8).int32().numpy(),
                (np.array([100, -100, 0, -1], dtype=np.int8)
                 + np.array([100, -100, 1, 1], dtype=np.int8)).astype(np.int32),
            )
            np.testing.assert_array_equal(
                jt.bitwise_not(a_i8).int32().numpy(),
                np.bitwise_not(np.array([100, -100, 0, -1], dtype=np.int8)).astype(np.int32),
            )

            a_u16 = jt.array(np.array([0, 40000, 65535, 1], dtype=np.uint16))
            b_u16 = jt.array(np.array([1, 40000, 1, 65535], dtype=np.uint16))
            a_u16.sync()
            b_u16.sync()
            np.testing.assert_array_equal(
                jt.bitwise_not(a_u16).int32().numpy(),
                np.bitwise_not(np.array([0, 40000, 65535, 1], dtype=np.uint16)).astype(np.int32),
            )
            np.testing.assert_array_equal(
                (a_u16 + b_u16).int32().numpy(),
                (np.array([0, 40000, 65535, 1], dtype=np.uint16)
                 + np.array([1, 40000, 1, 65535], dtype=np.uint16)).astype(np.int32),
            )

            a_i16 = jt.array(np.array([20000, -20000, 0, -1], dtype=np.int16))
            b_i16 = jt.array(np.array([20000, -20000, 1, 1], dtype=np.int16))
            a_i16.sync()
            b_i16.sync()
            np.testing.assert_array_equal(
                (a_i16 + b_i16).int32().numpy(),
                (np.array([20000, -20000, 0, -1], dtype=np.int16)
                 + np.array([20000, -20000, 1, 1], dtype=np.int16)).astype(np.int32),
            )

            a_bool = jt.array(np.array([True, False, False, True], dtype=np.bool_))
            a_bool.sync()
            np.testing.assert_array_equal(
                jt.bitwise_not(a_bool).int32().numpy(),
                np.array([0, 1, 1, 0], dtype=np.int32),
            )

    def test_narrow_int_fusion_cpu(self):
        self._assert_fused_matches_materialized(use_cuda=0, use_nvrtc=0)

    def test_generated_source_preserves_narrow_dtypes_and_keeps_int32_auto(self):
        with jt.flag_scope(use_cuda=0, use_nvrtc=0, auto_flush_ops=0):
            tag = 10
            for dtype, np_dtype in (
                ("uint8", np.uint8),
                ("int8", np.int8),
                ("uint16", np.uint16),
                ("int16", np.int16),
            ):
                tag += 1
                x = jt.zeros((4,), dtype=dtype)
                x.sync()
                got, src = _capture_generated_source(
                    lambda x=x: jt.bitwise_not(x).int32().numpy(), tag=tag
                )
                ref = np.bitwise_not(np.zeros((4,), dtype=np_dtype)).astype(np.int32)
                np.testing.assert_array_equal(got, ref)
                self.assertIn(f"{dtype} op0_yd =", src)

            # Bool intermediate preserves explicit bool declaration (binary op output is _zd).
            x_u8 = jt.array(np.array([0, 2, 0, 5], dtype=np.uint8))
            zero_u8 = jt.array(np.array([0, 0, 0, 0], dtype=np.uint8))
            x_u8.sync()
            zero_u8.sync()
            got_b, src_b = _capture_generated_source(
                lambda: (x_u8 > zero_u8).int32().numpy(), tag=tag + 1
            )
            np.testing.assert_array_equal(got_b, np.array([0, 1, 0, 1], dtype=np.int32))
            self.assertRegex(src_b, r"\bbool\s+op\d+_zd\s*=")

            # Wide int32 intermediate must keep `auto` so parallel_pass alias matching
            # remains intact.
            x_i32 = jt.array(np.array([1, 2, 3, 4], dtype=np.int32))
            one_i32 = jt.array(np.array([1, 1, 1, 1], dtype=np.int32))
            x_i32.sync()
            one_i32.sync()
            got_i32, src_i32 = _capture_generated_source(
                lambda: (x_i32 + one_i32).float32().numpy(), tag=tag + 2
            )
            np.testing.assert_array_equal(got_i32, np.array([2, 3, 4, 5], dtype=np.float32))
            self.assertRegex(src_i32, r"\bauto\s+op\d+_zd\s*=")

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "CUDA is required",
    )
    def test_narrow_int_fusion_cuda(self):
        # Standard CUDA nvcc fused JIT path (exercises RemoveIntermediatePass).
        self._assert_fused_matches_materialized(use_cuda=1, use_nvrtc=0)
        # Also confirm NVRTC-enabled mode agrees on all dtypes (including fallback dtypes).
        self._assert_fused_matches_materialized(use_cuda=1, use_nvrtc=1)


if __name__ == "__main__":
    unittest.main()
