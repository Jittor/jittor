# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""cuda_fill_bytes must participate in cross-thread compute stream handoff.

Under ``async_execution=1``, the executor alternates between the caller thread
and the async worker thread, each owning its own ``cudaStreamPerThread``.
Direct byte-fill fast paths (``_cuda_fast_zeros``, ``_try_fill_zero_cuda``,
``_try_fill_bool_cuda``) run on the caller thread via ``cuda_fill_bytes()``.
Without ``backend_compute_stream_acquire()`` / ``backend_compute_stream_release()``
around the ``cudaMemsetAsync`` launch, recycled GPU buffers could be read by
the worker thread before the caller thread's zero-fill completed, leaking stale
bytes into downstream ops such as ``concat`` + ``conv3d``.
"""

from _helpers import capability as _test_capability
import time
import unittest

import numpy as np

import jittor as jt


def _alloc_fast_zeros_when_idle(shape, dtype_name, dev_id=0):
    """Call _cuda_fast_zeros once host worker dispatch settles (no device sync)."""
    for _ in range(2000):
        out = jt.core._cuda_fast_zeros(shape, dtype_name, jt.Var, dev_id)
        if out is not None:
            return out
        time.sleep(0.002)
    return jt.core._cuda_fast_zeros(shape, dtype_name, jt.Var, dev_id)


def _alloc_fast_empty_when_idle(shape, dtype_name, dev_id=0):
    for _ in range(2000):
        out = jt.core._cuda_fast_empty(shape, dtype_name, jt.Var, dev_id)
        if out is not None:
            return out
        time.sleep(0.002)
    return jt.core._cuda_fast_empty(shape, dtype_name, jt.Var, dev_id)


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "No CUDA found",
)
class TestCudaFillAsyncStreamHandoff(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        jt.sync_all(True)

    def _run_fast_zeros_concat_pipeline(self, async_on, iterations=24):
        shape = (1, 64, 1, 64, 64)
        rng = np.random.RandomState(23)
        base = jt.array(rng.randn(*shape).astype("float32"))
        weight = jt.array(rng.randn(32, 64, 2, 3, 3).astype("float32"))
        jt.sync_all(True)

        results = []
        zero_max_abs = 0.0
        batches_before = jt.core.async_exec_batches()
        with jt.flag_scope(
            use_cuda=1,
            async_execution=int(async_on),
            auto_flush_ops=6,
            async_min_caller_us=0,
            auto_graph_replay=0,
        ), jt.no_grad():
            for i in range(iterations):
                # Populate and release dirty non-zero GPU buffers of the exact same
                # size on the worker thread so the caching allocator recycles them
                # into the subsequent _cuda_fast_zeros() allocation.
                dirty = base + float(i + 1)
                for _ in range(4):
                    dirty = dirty * 1.01 + 0.5
                cache = dirty.detach()
                del dirty

                # Direct caller-thread zero allocation via cuda_fill_bytes().
                zeros = _alloc_fast_zeros_when_idle(shape, "float32", 0)
                self.assertIsNotNone(zeros)
                cat = jt.concat([zeros, cache], dim=2)
                # Consume on the async worker thread immediately without a host sync.
                out = jt.nn.conv3d(cat, weight, padding=(0, 1, 1))
                out = out + 0.25
                # Hold references until after the batch launches to avoid masking races.
                results.append((cat, out))

            jt.sync_all(True)
            batches_after = jt.core.async_exec_batches()

        out_arrays = []
        for cat, out in results:
            zero_slice = cat[:, :, 0].numpy()
            zero_max_abs = max(zero_max_abs, float(np.max(np.abs(zero_slice))))
            out_arrays.append(out.numpy())
        return out_arrays, zero_max_abs, batches_after - batches_before

    def test_cuda_fast_zeros_stream_handoff_under_async_execution(self):
        ref_outs, ref_zero_max, _ = self._run_fast_zeros_concat_pipeline(async_on=False)
        self.assertEqual(ref_zero_max, 0.0)

        async_outs, async_zero_max, async_batches = self._run_fast_zeros_concat_pipeline(
            async_on=True
        )
        self.assertGreater(
            async_batches,
            0,
            "async worker did not execute any batches; test did not exercise cross-thread handoff",
        )
        self.assertEqual(
            async_zero_max,
            0.0,
            f"stale non-zero bytes observed in _cuda_fast_zeros slice under async_execution=1 "
            f"(max_abs={async_zero_max})",
        )
        for idx, (got, want) in enumerate(zip(async_outs, ref_outs)):
            np.testing.assert_allclose(
                got, want, atol=1e-4, rtol=1e-4, err_msg=f"iteration {idx}"
            )

    def test_inplace_zero_and_bool_fill_stream_handoff_under_async_execution(self):
        shape = (1, 32, 64, 64)
        rng = np.random.RandomState(29)
        seed = jt.array(rng.randn(*shape).astype("float32"))
        weight = jt.array(np.ones((16, 32, 3, 3), dtype="float32") * (1.0 / (32 * 9)))
        jt.sync_all(True)

        batches_before = jt.core.async_exec_batches()
        checked_zero = []
        checked_bool = []
        with jt.flag_scope(
            use_cuda=1,
            async_execution=1,
            auto_flush_ops=6,
            async_min_caller_us=0,
            auto_graph_replay=0,
        ), jt.no_grad():
            for i in range(20):
                # Run non-fused conv2d work so auto_flush_ops dispatches batches to
                # the async worker thread and recycles dirty buffers of matching size.
                dirty = seed + float(i + 2)
                dirty_conv = jt.nn.conv2d(dirty, weight, padding=1)
                dirty_conv = dirty_conv + 1.0
                del dirty

                buf = _alloc_fast_empty_when_idle(shape, "float32", 0)
                self.assertIsNotNone(buf)
                # Exercise VarHolder::try_fill_zero_cuda() -> cuda_fill_bytes().
                filled_zero = buf._try_fill_zero_cuda()
                self.assertTrue(filled_zero, "_try_fill_zero_cuda() did not take CUDA fast path")
                # Immediately consume on the async worker thread.
                consumed = jt.nn.conv2d(buf, weight, padding=1)
                checked_zero.append((consumed, dirty_conv))

                # Exercise VarHolder::try_fill_bool_cuda() -> cuda_fill_bytes().
                mask = _alloc_fast_empty_when_idle(shape, "bool", 0)
                self.assertIsNotNone(mask)
                target_val = (i % 2) == 0
                filled_bool = mask._try_fill_bool_cuda(target_val)
                self.assertTrue(filled_bool, "_try_fill_bool_cuda() did not take CUDA fast path")
                m_out = jt.nn.conv2d(mask.float32(), weight, padding=1)
                checked_bool.append((target_val, m_out))

            jt.sync_all(True)
            batches_after = jt.core.async_exec_batches()

        self.assertGreater(batches_after - batches_before, 0)
        for idx, (arr, _dirty_conv) in enumerate(checked_zero):
            max_abs = float(np.max(np.abs(arr.numpy())))
            self.assertEqual(max_abs, 0.0, f"stale bytes after _try_fill_zero_cuda at iter {idx}")
        # Interior pixels (away from zero-padded border) equal 1.0 when mask=True, 0.0 when mask=False.
        for idx, (target_val, arr) in enumerate(checked_bool):
            interior = arr.numpy()[:, :, 1:-1, 1:-1]
            want = 1.0 if target_val else 0.0
            np.testing.assert_allclose(
                interior,
                want,
                atol=1e-4,
                rtol=1e-4,
                err_msg=f"stale bytes after _try_fill_bool_cuda({target_val}) at iter {idx}",
            )


if __name__ == "__main__":
    unittest.main()
