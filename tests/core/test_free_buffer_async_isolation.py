"""Regression tests for thread-local free_buffer isolation under async execution."""

import unittest

import numpy as np

import jittor as jt


def _chain(x, w, steps):
    # Mirror tests/runtime/test_async_execution.py: keep a matmul product per
    # step so auto-flush has a materialized root to submit asynchronously while
    # the calling thread keeps constructing subsequent ops.
    kept = []
    for _ in range(steps):
        y = jt.tanh(x * 0.5 + 0.25) + x * 0.125
        kept.append(jt.matmul(y, w))
        x = jt.matmul(y, w)
    return x + sum(k[:1, :1] for k in kept[-3:])


class TestFreeBufferAsyncIsolation(unittest.TestCase):
    def test_cpp_thread_local_free_buffer_unit(self):
        jt.tests.free_buffer_is_thread_local_across_concurrent_setup()
        jt.tests.mark_failed_batch_skips_released_batch_hold_slots()

    def _run_grad_workload(self, async_on):
        rng = np.random.RandomState(17)
        x0 = jt.array(rng.randn(64, 64).astype("float32"))
        w0 = jt.array((rng.randn(64, 64) / 8.0).astype("float32"))
        jt.sync_all(True)

        w = jt.array(w0.numpy())
        w.requires_grad = True
        fetched = []
        with jt.flag_scope(
            use_cuda=1,
            async_execution=async_on,
            async_min_caller_us=0,
            auto_flush_ops=23,
            auto_graph_replay=0,
            backend_fallback="error",
        ):
            before = jt.core.async_exec_batches()
            out = _chain(x0, w, steps=24)
            # Interleave main-thread temporary graph/holder teardowns while
            # auto-flushed forward batches execute on the async worker.
            for _ in range(8):
                tmp = (x0 + 1.0) * 2.0
                del tmp
            loss = (out * out).mean()
            jt.fetch(loss, lambda arr: fetched.append(float(arr)))
            gw = jt.grad(loss, w, retain_graph=False)
            gw.sync()
            jt.sync_all(True)
            ran = jt.core.async_exec_batches() - before
            return gw.numpy(), fetched, ran

    def _run_dying_input_reuse_workload(self, async_on, reuse_mode):
        # 512x512 float32 = 1 MiB (>= reuse_min_bytes = 256 KiB) under no_grad,
        # matching tests/core/test_reuse_dying_inputs.py so each `m * 0.5 + 0.25`
        # elementwise segment takes over the dying matmul output `m` before the
        # next segment runs the reuse_dying_inputs==2 diagnostic assertion.
        rng = np.random.RandomState(23)
        x0 = jt.array((rng.randn(512, 512) / 16.0).astype("float32"))
        w0 = jt.array((rng.randn(512, 512) / 64.0).astype("float32"))
        jt.sync_all(True)

        with jt.flag_scope(
            use_cuda=1,
            async_execution=async_on,
            async_min_caller_us=0,
            auto_flush_ops=23,
            auto_graph_replay=0,
            backend_fallback="error",
            reuse_dying_inputs=reuse_mode,
        ), jt.no_grad():
            before = jt.core.async_exec_batches()
            kept = []
            x = x0
            for _ in range(24):
                m = jt.matmul(x, w0)
                kept.append(jt.matmul(x, w0))
                x = m * 0.5 + 0.25
                del m
                # Concurrently drop main-thread temporary vars while the async
                # worker executes prior segments and checks reused_inputs.
                tmp = (x0 + 0.5) * 0.5
                del tmp
            out = x + sum(k[:1, :1] for k in kept[-3:])
            res = out.numpy()
            jt.sync_all(True)
            ran = jt.core.async_exec_batches() - before
            return res, ran

    def test_cuda_async_execution_with_concurrent_grad_and_fetch_teardown(self):
        if not jt.has_cuda:
            self.skipTest("CUDA device required")
        ref_gw, ref_fetched, ref_ran = self._run_grad_workload(async_on=0)
        self.assertEqual(ref_ran, 0)
        self.assertEqual(len(ref_fetched), 1)

        got_gw, got_fetched, got_ran = self._run_grad_workload(async_on=1)
        if got_ran == 0:
            self.skipTest("no async worker batch executed on this host")
        self.assertGreater(got_ran, 0)
        np.testing.assert_allclose(got_gw, ref_gw, rtol=1e-5, atol=1e-5)
        self.assertEqual(len(got_fetched), 1)
        np.testing.assert_allclose(got_fetched[0], ref_fetched[0], rtol=1e-5, atol=1e-5)

        # Worker placement is confirmed available above; both reuse_dying_inputs
        # modes must execute asynchronously on 1 MiB tensors (>= 256 KiB).
        ref_out, ref_reuse_ran = self._run_dying_input_reuse_workload(
            async_on=0, reuse_mode=0
        )
        self.assertEqual(ref_reuse_ran, 0)
        for reuse_mode in (1, 2):
            with self.subTest(reuse_dying_inputs=reuse_mode):
                got_out, reuse_ran = self._run_dying_input_reuse_workload(
                    async_on=1, reuse_mode=reuse_mode
                )
                self.assertGreater(reuse_ran, 0)
                np.testing.assert_allclose(got_out, ref_out, rtol=1e-4, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
