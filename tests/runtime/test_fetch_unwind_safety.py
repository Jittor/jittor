"""Regression tests for FetchOp and EventQueue exception/re-entrancy safety."""

import unittest

import numpy as np

import jittor as jt


class TestFetchUnwindSafety(unittest.TestCase):
    def test_cpu_fetch_throwing_callback_does_not_poison_sync_all(self):
        with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
            x = jt.array(np.array([1.0, 2.0, 3.0], dtype="float32")).sync()
            calls = []

            def failing_cb(arr):
                calls.append(arr.tolist())
                raise RuntimeError("boom_cpu_fetch")

            with self.assertRaisesRegex(RuntimeError, "boom_cpu_fetch"):
                jt.fetch(x, failing_cb)
                jt.sync_all(True)

            self.assertEqual(len(calls), 1)

            # Subsequent sync_all() must not replay the moved-out FetchOp
            # (which previously threw std::bad_function_call).
            jt.sync_all(True)

            ok = []
            jt.fetch(x + 1.0, lambda arr: ok.append(arr.tolist()))
            jt.sync_all(True)
            self.assertEqual(ok, [[2.0, 3.0, 4.0]])

    def test_cpu_fetch_reentrant_sync_all_in_callback(self):
        with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
            x = jt.array(np.array([4.0, 5.0], dtype="float32")).sync()
            calls = []

            def reentrant_cb(arr):
                calls.append(arr.tolist())
                jt.poll_fetches()
                jt.sync_all(True)

            jt.fetch(x, reentrant_cb)
            jt.sync_all(True)
            self.assertEqual(calls, [[4.0, 5.0]])

    def test_cpu_two_pending_fetches_reentrant_sibling_poll_and_sync(self):
        for trigger in ("poll_fetches", "sync_all_false"):
            with self.subTest(trigger=trigger):
                with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
                    a = jt.array(np.array([1.0, 2.0], dtype="float32"))
                    b = jt.array(np.array([3.0, 4.0], dtype="float32"))
                    events = []

                    def cb(arr):
                        events.append(arr.tolist())
                        if len(events) == 1:
                            if trigger == "poll_fetches":
                                jt.poll_fetches()
                            else:
                                jt.sync_all(False)

                    jt.fetch(a, cb)
                    jt.fetch(b, cb)
                    jt.sync_all(True)
                    self.assertEqual(len(events), 2)
                    self.assertEqual(sorted(events), [[1.0, 2.0], [3.0, 4.0]])

    def test_cpu_two_pending_fetches_handled_nested_sibling_exception(self):
        for trigger in ("poll_fetches", "sync_all_false"):
            with self.subTest(trigger=trigger):
                with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
                    a = jt.array(np.array([1.0, 2.0], dtype="float32"))
                    b = jt.array(np.array([3.0, 4.0], dtype="float32"))
                    events = []
                    caught = []

                    def cb(arr):
                        events.append(arr.tolist())
                        if len(events) == 1:
                            try:
                                if trigger == "poll_fetches":
                                    jt.poll_fetches()
                                else:
                                    jt.sync_all(False)
                            except RuntimeError as exc:
                                caught.append(str(exc))
                        else:
                            raise RuntimeError("boom_sibling")

                    jt.fetch(a, cb)
                    jt.fetch(b, cb)
                    jt.sync_all(True)
                    self.assertEqual(len(events), 2)
                    self.assertEqual(sorted(events), [[1.0, 2.0], [3.0, 4.0]])
                    self.assertEqual(len(caught), 1)
                    self.assertIn("boom_sibling", caught[0])

    def test_cuda_fetch_throwing_callback_preserves_subsequent_fetches(self):
        if not jt.has_cuda:
            self.skipTest("CUDA device required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).sync()
            b = jt.array(np.array([3.0, 4.0], dtype="float32")).sync()
            c = jt.array(np.array([5.0, 6.0], dtype="float32")).sync()
            self.assertEqual(a.location(), "device")
            self.assertEqual(b.location(), "device")
            y1 = a + 1.0
            y2 = b + 2.0
            events = []

            def cb1(arr):
                events.append(("cb1", arr.tolist()))
                raise RuntimeError("boom_cuda_cb1")

            def cb2(arr):
                events.append(("cb2", arr.tolist()))

            # Both y1 and y2 are unfinished, so submit_pending_fetches() leaves
            # both queued until sync_all(True) executes them together.
            jt.fetch(y1, cb1)
            jt.fetch(y2, cb2)

            with self.assertRaisesRegex(RuntimeError, "boom_cuda_cb1"):
                jt.sync_all(True)

            self.assertEqual(events, [("cb1", [2.0, 3.0])])

            # EventQueue::flush() must preserve remaining queued callbacks on
            # unwind, and fetch_caller() must have popped cb1 before calling it.
            jt.sync_all(True)
            self.assertEqual(events, [("cb1", [2.0, 3.0]), ("cb2", [5.0, 6.0])])

            # A subsequent fetch must run cleanly without re-invoking cb1.
            jt.fetch(c + 3.0, lambda arr: events.append(("cb3", arr.tolist())))
            jt.sync_all(True)
            self.assertEqual(
                events,
                [("cb1", [2.0, 3.0]), ("cb2", [5.0, 6.0]), ("cb3", [8.0, 9.0])],
            )

    def test_cuda_fetch_reentrant_flush_in_callback(self):
        if not jt.has_cuda:
            self.skipTest("CUDA device required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            a = jt.array(np.array([10.0, 20.0], dtype="float32")).sync()
            b = jt.array(np.array([30.0, 40.0], dtype="float32")).sync()
            self.assertEqual(a.location(), "device")
            events = []

            def cb1(arr):
                events.append(("cb1", arr.tolist()))
                jt.sync_all(False)
                jt.poll_fetches()

            def cb2(arr):
                events.append(("cb2", arr.tolist()))

            jt.fetch(a + 1.0, cb1)
            jt.fetch(b + 2.0, cb2)
            jt.sync_all(True)
            self.assertEqual(
                events,
                [("cb1", [11.0, 21.0]), ("cb2", [32.0, 42.0])],
            )

    def test_cuda_earlier_throw_during_next_fetch_entry_flush_preserves_next_fetch(self):
        if not jt.has_cuda:
            self.skipTest("CUDA device required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            a = jt.array(np.array([7.0, 8.0], dtype="float32")).sync()
            b = jt.array(np.array([9.0, 10.0], dtype="float32")).sync()
            self.assertEqual(a.location(), "device")
            self.assertEqual(b.location(), "device")
            events = []

            def cb1(arr):
                events.append(("cb1", arr.tolist()))
                raise RuntimeError("boom_earlier_fetch")

            def cb2(arr):
                events.append(("cb2", arr.tolist()))

            # `a` is already finished, so FetchOp_1 submits its async copy now.
            jt.fetch(a, cb1)
            # Wait for copy stream completion WITHOUT flushing event_queue so
            # cb1 is guaranteed pending when FetchOp_2 enters event_queue.flush().
            jt.core._wait_for_devices()

            with self.assertRaisesRegex(RuntimeError, "boom_earlier_fetch"):
                jt.fetch(b, cb2)

            self.assertEqual(events, [("cb1", [7.0, 8.0])])
            # FetchOp_2 must have been restored to `fetcher` and run on next sync.
            jt.sync_all(True)
            self.assertEqual(
                events,
                [("cb1", [7.0, 8.0]), ("cb2", [9.0, 10.0])],
            )

    def test_cuda_reentrant_poll_fetches_during_next_fetch_entry_flush(self):
        if not jt.has_cuda:
            self.skipTest("CUDA device required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).sync()
            b = jt.array(np.array([3.0, 4.0], dtype="float32")).sync()
            self.assertEqual(a.location(), "device")
            self.assertEqual(b.location(), "device")
            events = []

            def cb1(arr):
                events.append(("cb1", arr.tolist()))
                # Re-enter poll_fetches() and sync_all(False) while FetchOp_2 is
                # paused in its entry event_queue.flush(). FetchOp_2 must stay
                # detached from `fetcher` so it is not consumed recursively.
                jt.poll_fetches()
                jt.sync_all(False)

            def cb2(arr):
                events.append(("cb2", arr.tolist()))

            jt.fetch(a, cb1)
            jt.core._wait_for_devices()
            jt.fetch(b, cb2)
            jt.sync_all(True)
            self.assertEqual(
                events,
                [("cb1", [1.0, 2.0]), ("cb2", [3.0, 4.0])],
            )


if __name__ == "__main__":
    unittest.main()
