"""Regression tests for order_after_readers with fused-away intermediates."""

import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


class TestOrderAfterReadersFusedIntermediates(unittest.TestCase):
    def setUp(self):
        self._use_cuda = jt.flags.use_cuda

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def _run_fused_away_intermediate_update(self, use_cuda, via_view=False):
        jt.flags.use_cuda = 1 if use_cuda else 0
        if via_view:
            p = jt.ones((16,), dtype="float32")
        else:
            p = jt.ones((2, 16, 8, 8), dtype="float32")
        p.start_grad()
        v = jt.zeros_like(p).stop_grad()
        g = jt.ones_like(p).stop_grad()
        x = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        r = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        jt.sync_all(True)

        # Materialize `a` as a finished, non-_needed_by_backward input, then fuse
        # `c = a + p_view` into `d = c + r`. Syncing `d` finishes `d`, leaves `c`
        # unfinished with pending==0 (retained only for backward topology while
        # `d` is alive), and frees `a`'s storage.
        a = x + 1.0
        a.sync(False, False)
        p_use = p.reshape((1, 16, 1, 1)).expand(2, 16, 8, 8) if via_view else p
        c = a + p_use
        d = c + r
        del a, p_use, c
        d.sync(False, False)

        # Keep `d` alive while running an in-place optimizer op on `p`.
        # `order_after_readers` must not attach a control edge to dead-pending
        # `c` (whose input `a` already released its storage).
        out = jt.ops.fused_sgd([p], [v], [g], 1e-3, 0.0, 0.0, 0.0, False, False, True)
        jt.sync_all(True)
        expected = np.full(p.shape, 0.999, dtype=np.float32)
        np.testing.assert_allclose(out[0].numpy(), expected, atol=1e-6)
        np.testing.assert_allclose(p.numpy(), expected, atol=1e-6)
        # Keep `d` live across the optimizer step.
        np.testing.assert_allclose(d.numpy(), np.full((2, 16, 8, 8), 4.0, dtype=np.float32))

    def test_fused_away_intermediate_does_not_resurrect_cpu(self):
        self._run_fused_away_intermediate_update(use_cuda=False, via_view=False)
        self._run_fused_away_intermediate_update(use_cuda=False, via_view=True)

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "no usable CUDA in this build",
    )
    def test_fused_away_intermediate_does_not_resurrect_cuda(self):
        self._run_fused_away_intermediate_update(use_cuda=True, via_view=False)
        self._run_fused_away_intermediate_update(use_cuda=True, via_view=True)

        # Also exercise fused_adamw directly on CUDA.
        jt.flags.use_cuda = 1
        p = jt.ones((16,), dtype="float32")
        p.start_grad()
        m = jt.zeros_like(p).stop_grad()
        u = jt.zeros_like(p).stop_grad()
        g = jt.ones_like(p).stop_grad()
        step = jt.array(np.float32(1.0)).stop_grad()
        x = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        r = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        jt.sync_all(True)

        a = x + 1.0
        a.sync(False, False)
        c = a + p.reshape((1, 16, 1, 1)).expand(2, 16, 8, 8)
        d = c + r
        del a, c
        d.sync(False, False)

        out = jt.ops.fused_adamw([p], [m], [u], [g], step, 1e-3, 0.9, 0.999, 0.0, 1e-8)
        jt.sync_all(True)
        np.testing.assert_allclose(out[0].numpy(), np.full((16,), 0.999, dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(d.numpy(), np.full((2, 16, 8, 8), 4.0, dtype=np.float32))

    def _run_live_pending_reader_still_ordered(self, use_cuda):
        jt.flags.use_cuda = 1 if use_cuda else 0
        p = jt.ones((2, 16, 8, 8), dtype="float32")
        p.start_grad()
        v = jt.zeros_like(p).stop_grad()
        g = jt.ones_like(p).stop_grad()
        x = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        r = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        jt.sync_all(True)

        # `d` is still pending when fused_sgd is constructed; `order_after_readers`
        # must still order fused_sgd AFTER `c = a + p` so `d` sees pre-update `p`.
        a = x + 1.0
        c = a + p
        d = c + r
        del a, c
        out = jt.ops.fused_sgd([p], [v], [g], 1.0, 0.0, 0.0, 0.0, False, False, True)
        # Sync only the optimizer output so scheduling order cannot mask a
        # missing reader->writer control edge.
        out[0].sync(True, False)
        np.testing.assert_allclose(d.numpy(), np.full((2, 16, 8, 8), 4.0, dtype=np.float32))
        np.testing.assert_allclose(out[0].numpy(), np.zeros((2, 16, 8, 8), dtype=np.float32), atol=1e-6)

    def test_live_pending_reader_still_ordered_cpu_and_cuda(self):
        self._run_live_pending_reader_still_ordered(use_cuda=False)
        if _test_capability.check_accelerator("cuda", backend=jt).enabled:
            self._run_live_pending_reader_still_ordered(use_cuda=True)

    def _run_fused_away_intermediate_needed_by_backward(self, use_cuda, via_view=False):
        jt.flags.use_cuda = 1 if use_cuda else 0
        if via_view:
            p = jt.ones((16,), dtype="float32")
        else:
            p = jt.ones((2, 16, 8, 8), dtype="float32")
        p.start_grad()
        q = jt.full((2, 16, 8, 8), 3.0, dtype="float32")
        q.start_grad()
        v = jt.zeros_like(p).stop_grad()
        g = jt.ones_like(p).stop_grad()
        x = jt.ones((2, 16, 8, 8), dtype="float32").stop_grad()
        jt.sync_all(True)

        # `c = a + p_use` is fused into `d = c * q`; syncing `d` leaves `c`
        # unfinished with pending==0, while `c`'s value is still needed by
        # backward (`dq = c`). Even when `order_after_readers` skips dead-pending
        # outputs, `saved_storage_readers` must preserve pre-update `a + p`.
        a = x + 1.0
        a.sync(False, False)
        p_use = p.reshape((1, 16, 1, 1)).expand(2, 16, 8, 8) if via_view else p
        c = a + p_use
        d = c * q
        del a, p_use, c
        d.sync(False, False)

        # Update `p` in-place (1.0 -> 0.0) and sync only the optimizer output.
        out = jt.ops.fused_sgd([p], [v], [g], 1.0, 0.0, 0.0, 0.0, False, False, True)
        out[0].sync(True, False)
        np.testing.assert_allclose(p.numpy(), np.zeros(p.shape, dtype=np.float32), atol=1e-6)

        dq = jt.grad(d.sum(), q)
        np.testing.assert_allclose(dq.numpy(), np.full((2, 16, 8, 8), 3.0, dtype=np.float32), atol=1e-6)

    def test_fused_away_intermediate_needed_by_backward_cpu_and_cuda(self):
        self._run_fused_away_intermediate_needed_by_backward(use_cuda=False, via_view=False)
        self._run_fused_away_intermediate_needed_by_backward(use_cuda=False, via_view=True)
        if _test_capability.check_accelerator("cuda", backend=jt).enabled:
            self._run_fused_away_intermediate_needed_by_backward(use_cuda=True, via_view=False)
            self._run_fused_away_intermediate_needed_by_backward(use_cuda=True, via_view=True)


if __name__ == "__main__":
    unittest.main()
