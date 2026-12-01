# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for FusedOp loop-option isolation and keep_graph op threshold.

Covers two CUDA execution regressions encountered in UNet + BOFT graph replay:
1. ``FusedOp(const FusedOp&)`` previously shallow-copied ``loop_options`` and
   ``loop_options_origin`` pointers into the caller's reused stack-local
   ``FusedOp::loop_options_merged`` during parallel compilation. A later 4-D
   strided segment setting ``compile_shapes=1`` silently mutated earlier 2-D
   segments in ``fop_needs_compile``, emitting a shape-baked kernel under a
   shape-agnostic JIT key and causing ``cudaErrorIllegalAddress`` on later
   shapes.
2. ``Executor::submit_pending`` triggered ``run_sync`` on every new op once
   ``Op::number_of_lived_ops >= 100000``, even while ``keep_graph`` kept all
   previous ops live, causing an O(N^2) flush storm.
"""

import time
import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


_HAS_CUDA = _test_capability.check_accelerator("cuda", backend=jt).enabled


@unittest.skipUnless(_HAS_CUDA, "needs CUDA")
class TestFusedOpCompileShapesIsolation(unittest.TestCase):
    def test_parallel_compile_does_not_alias_compile_shapes_across_segments(self):
        rng = np.random.default_rng(20261202)
        with jt.flag_scope(use_cuda=1, auto_compile_shapes_rank=4):
            # Batch a 2-D shape-agnostic concat-fused op with a 4-D strided
            # elementwise op in a single parallel compile batch.
            a1 = jt.array(rng.standard_normal((16, 16)).astype("float32"))
            a2 = jt.array(rng.standard_normal((16, 1264)).astype("float32"))
            z4 = jt.array(rng.standard_normal((2, 8, 8, 16)).astype("float32"))
            jt.sync([a1, a2, z4])

            out_2d_wide = jt.concat([a1, a2], dim=1) + 1.0
            out_4d_strided = z4.transpose(0, 2, 3, 1) * 2.0 + 3.0
            jt.sync([out_2d_wide, out_4d_strided])
            np.testing.assert_allclose(
                out_2d_wide.numpy(),
                np.concatenate([a1.numpy(), a2.numpy()], axis=1) + 1.0,
                rtol=1e-5,
                atol=1e-5,
            )

            # Reuse the same 2-D fused kernel structure on smaller and larger
            # widths. Previously this crashed with cudaErrorIllegalAddress (700)
            # or corrupted output because the kernel hardcoded width=1280.
            for w1, w2 in ((16, 752), (16, 304), (16, 2032)):
                b1 = jt.array(rng.standard_normal((16, w1)).astype("float32"))
                b2 = jt.array(rng.standard_normal((16, w2)).astype("float32"))
                jt.sync([b1, b2])
                out = jt.concat([b1, b2], dim=1) + 1.0
                jt.sync_all(True)
                np.testing.assert_allclose(
                    out.numpy(),
                    np.concatenate([b1.numpy(), b2.numpy()], axis=1) + 1.0,
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_keep_graph_above_100k_lived_ops_does_not_flush_storm(self):
        # Crossing Op::number_of_lived_ops >= 100000 under keep_graph=2 must
        # not synchronously flush every newly created op.
        with jt.flag_scope(use_cuda=1, keep_graph=2, auto_flush_ops=0):
            x = jt.ones((4,), dtype="float32")
            one = jt.ones((4,), dtype="float32")
            jt.sync([x, one])
            start = time.monotonic()
            # Each `x + one` + keep_graph holds 1 op; 102000 iterations crosses
            # the 100000 lived-op threshold cleanly without allocating large buffers.
            # Build in chunks of 1000 and sync at the end so peak graph depth is
            # manageable while lived_ops exceeds 100000.
            acc = x
            kept = []
            for _ in range(105):
                cur = x
                for _ in range(1000):
                    cur = cur + one
                kept.append(cur)
                acc = acc + cur
            elapsed = time.monotonic() - start
            # Without the keep_graph guard in submit_pending, building 5000+ ops
            # above 100k lived_ops synchronously flushes thousands of times and
            # takes minutes; with the guard, construction stays well under 15s.
            self.assertLess(elapsed, 15.0)
            self.assertGreater(len(kept), 100)
        jt.gc()


if __name__ == "__main__":
    unittest.main()
