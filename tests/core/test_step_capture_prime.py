"""Tests for StepCapture.prime(*args, **kwargs)."""
import unittest
import numpy as np

import jittor as jt
from jittor._runtime.step_capture import StepCapture
from _helpers import capability


class TestStepCapturePrime(unittest.TestCase):
    def _run_prime_contract(self, use_cuda):
        with jt.flag_scope(use_cuda=int(use_cuda)):
            # 1. Priming under jt.no_grad() skips eager warmup and captures on call 1
            calls = []

            def step(x, *, scale=2.0):
                calls.append(1)
                return x * scale + 1.0

            x0 = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32)).stop_grad()
            x1 = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32)).stop_grad()
            x2 = jt.array(np.array([7.0, 8.0, 9.0], dtype=np.float32)).stop_grad()
            jt.sync([x0, x1, x2], False, False)

            with jt.no_grad():
                cap = jt.capture_step(step, record=bool(use_cuda), record_delay=0)
                ret = cap.prime(x0, scale=2.0)
                self.assertIs(ret, cap)
                try:
                    out0 = cap(x0, scale=2.0)
                    np.testing.assert_allclose(out0.numpy(), [3.0, 5.0, 7.0], rtol=1e-5)
                    self.assertEqual(cap.stats["eager"], 0)
                    self.assertEqual(cap.stats["captured"], 1)
                    self.assertEqual(cap.stats["replayed"], 0)

                    out1 = cap(x1, scale=2.0)
                    np.testing.assert_allclose(out1.numpy(), [9.0, 11.0, 13.0], rtol=1e-5)
                    self.assertEqual(cap.stats["eager"], 0)
                    self.assertEqual(cap.stats["captured"], 1)
                    self.assertEqual(cap.stats["replayed"], 1)
                    if use_cuda and jt.core.graph_capture_supported():
                        self.assertGreater(cap.stats["graph"], 0, cap.graph_refused)

                    out2 = cap(x2, scale=2.0)
                    np.testing.assert_allclose(out2.numpy(), [15.0, 17.0, 19.0], rtol=1e-5)
                    self.assertEqual(cap.stats["replayed"], 2)
                    self.assertEqual(len(calls), 1)

                    # 2. Calling with an unprimed shape invalidates and runs eager warmup
                    y0 = jt.array(np.array([1.0, 2.0], dtype=np.float32)).stop_grad()
                    y0.sync(False, False)
                    out_y = cap(y0, scale=2.0)
                    np.testing.assert_allclose(out_y.numpy(), [3.0, 5.0], rtol=1e-5)
                    self.assertEqual(cap.stats["eager"], 1)
                    self.assertEqual(cap.stats["captured"], 1)

                    # 3. Priming a new shape while already holding a capture invalidates
                    #    the prior capture and captures the new shape on the next call.
                    cap2 = jt.capture_step(step, record=bool(use_cuda), record_delay=0)
                    try:
                        cap2.prime(x0, scale=2.0)
                        _ = cap2(x0, scale=2.0).numpy()
                        self.assertEqual(cap2.stats["captured"], 1)
                        # Re-priming the same signature also invalidates and re-captures
                        cap2.prime(x0, scale=2.0)
                        _ = cap2(x0, scale=2.0).numpy()
                        self.assertEqual(cap2.stats["eager"], 0)
                        self.assertEqual(cap2.stats["captured"], 2)
                        self.assertEqual(cap2.stats["replayed"], 0)
                        # Priming a different signature invalidates and captures the new shape
                        cap2.prime(y0, scale=3.0)
                        out_y2 = cap2(y0, scale=3.0)
                        np.testing.assert_allclose(out_y2.numpy(), [4.0, 7.0], rtol=1e-5)
                        self.assertEqual(cap2.stats["eager"], 0)
                        self.assertEqual(cap2.stats["captured"], 3)
                        out_y3 = cap2(y0, scale=3.0)
                        np.testing.assert_allclose(out_y3.numpy(), [4.0, 7.0], rtol=1e-5)
                        self.assertEqual(cap2.stats["replayed"], 1)
                    finally:
                        cap2.invalidate()

                    # 4. Aliasing sensitivity: priming (x, x) does not match distinct (x, y)
                    cap_alias = jt.capture_step(
                        lambda a, b: a + (10.0 if a is b else 1.0),
                        record=bool(use_cuda),
                        record_delay=0,
                    )
                    try:
                        cap_alias.prime(x0, x0)
                        np.testing.assert_allclose(
                            cap_alias(x0, x0).numpy(), [11.0, 12.0, 13.0], rtol=1e-5
                        )
                        self.assertEqual(cap_alias.stats["captured"], 1)
                        np.testing.assert_allclose(
                            cap_alias(x0, x1).numpy(), [2.0, 3.0, 4.0], rtol=1e-5
                        )
                        self.assertEqual(cap_alias.stats["eager"], 1)
                    finally:
                        cap_alias.invalidate()
                finally:
                    cap.invalidate()

            # 5. Grad-enabled prime() fails closed on external-backward-guarded
            #    captures and leaves any existing capture intact.
            w = jt.array(np.array([2.0, 3.0, 4.0], dtype=np.float32))
            w.requires_grad = True
            cap_guard = StepCapture(
                lambda inp: inp * w,
                record=False,
                _guard_external_backward=True,
                _record_delay=0,
            )
            try:
                with jt.no_grad():
                    cap_guard.prime(x0)
                    np.testing.assert_allclose(cap_guard(x0).numpy(), [2.0, 6.0, 12.0], rtol=1e-5)
                    self.assertEqual(cap_guard.stats["captured"], 1)
                with self.assertRaises(RuntimeError):
                    cap_guard.prime(x0)
                # Existing capture was not invalidated by the rejected grad-enabled prime
                with jt.no_grad():
                    np.testing.assert_allclose(cap_guard(x1).numpy(), [8.0, 15.0, 24.0], rtol=1e-5)
                    self.assertEqual(cap_guard.stats["replayed"], 1)
                # Grad-enabled call still triggers the external-backward refusal cleanly
                out_g = cap_guard(x0)
                g = jt.grad(out_g.sum(), w)
                np.testing.assert_allclose(g.numpy(), [1.0, 2.0, 3.0], rtol=1e-5)
                self.assertIsNotNone(cap_guard.refused)
            finally:
                cap_guard.invalidate()

            # 6. Permanently refused capture: prime() is a safe no-op returning self
            cap_refused = jt.capture_step(
                lambda inp: (jt._runtime.step_capture.refuse("forced"), inp + 1.0)[1],
                record=False,
                record_delay=0,
            )
            try:
                with jt.no_grad():
                    cap_refused.prime(x0)
                    _ = cap_refused(x0).numpy()
                    self.assertEqual(cap_refused.refused, "forced")
                    self.assertIs(cap_refused.prime(x0), cap_refused)
                    np.testing.assert_allclose(
                        cap_refused(x1).numpy(), [5.0, 6.0, 7.0], rtol=1e-5
                    )
                    self.assertEqual(cap_refused.stats["replayed"], 0)
            finally:
                cap_refused.invalidate()

            # 7. Calling prime() inside an active capture fails closed without
            #    corrupting the outer capture.
            inner_err = []

            def nested_prime_step(inp):
                try:
                    cap_nested.prime(inp)
                except RuntimeError as exc:
                    inner_err.append(str(exc))
                return inp + 2.0

            cap_nested = jt.capture_step(nested_prime_step, record=False, record_delay=0)
            try:
                with jt.no_grad():
                    cap_nested.prime(x0)
                    np.testing.assert_allclose(
                        cap_nested(x0).numpy(), [3.0, 4.0, 5.0], rtol=1e-5
                    )
                    self.assertEqual(len(inner_err), 1)
                    self.assertEqual(cap_nested.stats["captured"], 1)
                    np.testing.assert_allclose(
                        cap_nested(x1).numpy(), [6.0, 7.0, 8.0], rtol=1e-5
                    )
                    self.assertEqual(cap_nested.stats["replayed"], 1)
            finally:
                cap_nested.invalidate()

    def test_cpu_step_capture_prime(self):
        self._run_prime_contract(use_cuda=False)

    @unittest.skipUnless(
        capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required"
    )
    def test_cuda_step_capture_prime(self):
        self._run_prime_contract(use_cuda=True)


if __name__ == "__main__":
    unittest.main()
