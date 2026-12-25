# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for 64-bit CUDA indexing grid-stride codegen & clamping."""

import os
import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


def _collect_slice_sources(fn, tag):
    sources = []
    with jt.profile_scope(
        compile_options={"_mc5_idx64": tag},
        enable_tuner=0,
    ) as rep:
        out = fn()
        out.sync(True, False)
    for row in rep[1:]:
        for cell in row:
            if isinstance(cell, str) and cell.endswith(".cc") and os.path.exists(cell):
                with open(cell, encoding="utf-8") as f:
                    text = f.read()
                if "slice_func" in text:
                    sources.append(text)
    return out, "\n".join(sources)


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "CUDA is required",
)
class TestCudaIndexing64BitStride(unittest.TestCase):
    def test_getitem_emits_64bit_grid_stride(self):
        """Materializing getitem (negative-step slice > 4096) must emit int64 tid/tnum."""
        with jt.flag_scope(use_cuda=1, auto_flush_ops=0):
            # Negative step cannot be represented as a storage view and bypasses
            # fast_cuda_gather, entering cuda_indexing_optimize with LO0 = tx|bx|need_for.
            raw = np.arange(20000, dtype=np.float32)
            x = jt.array(raw)
            x.sync(True, False)
            got, get_src = _collect_slice_sources(lambda: x[::-2], tag=1)
            np.testing.assert_array_equal(got.numpy(), raw[::-2])
            self.assertIn("slice_func", get_src)
            self.assertIn(
                "for (int64 i0 = int64(threadIdx.x)+int64(blockDim.x)*blockIdx.x;",
                get_src,
            )
            self.assertIn("i0+=int64(blockDim.x)*gridDim.x", get_src)
            self.assertNotIn("i0+=blockDim.x*gridDim.x", get_src)

    def test_setitem_emits_64bit_grid_stride(self):
        """Setitem with var index > 4096 must emit int64 tid/tnum and loop counter."""
        with jt.flag_scope(use_cuda=1, auto_flush_ops=0):
            dst = jt.zeros((12000,), dtype="float32")
            idx = jt.arange(6000, dtype="int32") * 2
            val = jt.arange(6000, dtype="float32") + 1.0
            jt.sync([dst, idx, val], True, False)

            out, set_src = _collect_slice_sources(lambda: dst.setitem(idx, val, "add"), tag=2)
            expected = np.zeros((12000,), dtype=np.float32)
            expected[::2] = np.arange(6000, dtype=np.float32) + 1.0
            np.testing.assert_array_equal(out.numpy(), expected)
            self.assertIn("slice_func", set_src)
            self.assertIn(
                "for (int64 i0 = int64(threadIdx.x)+int64(blockDim.x)*blockIdx.x;",
                set_src,
            )
            self.assertIn("i0+=int64(blockDim.x)*gridDim.x", set_src)
            self.assertNotIn("i0+=blockDim.x*gridDim.x", set_src)

    def test_multidim_indexing_with_grid_stride_correctness(self):
        with jt.flag_scope(use_cuda=1, auto_flush_ops=0):
            rng = np.random.default_rng(20261225)
            arr = rng.normal(size=(3, 5000)).astype(np.float32)
            idx = rng.integers(0, 5000, size=(5000,), dtype=np.int32)
            x = jt.array(arr)
            i = jt.array(idx)
            jt.sync([x, i], True, False)
            got, src = _collect_slice_sources(lambda: x[:, i], tag=3)
            np.testing.assert_array_equal(got.numpy(), arr[:, idx])
            self.assertIn("slice_func", src)
            self.assertIn("for (int64 i1 = int64(threadIdx.x)+int64(blockDim.x)*blockIdx.x;", src)
            self.assertIn("i1+=int64(blockDim.x)*gridDim.x", src)


if __name__ == "__main__":
    unittest.main()
