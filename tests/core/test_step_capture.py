# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Replaying a whole training step: forward, backward and the state update.

What a step capture has to get right is that a replay *is* a step: the state
it updates moves exactly as it would have, every call, and nothing -- a
refusal, a re-capture, reading the state in between -- takes a step twice or
not at all. Each test runs the same step eagerly on a twin and compares.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from _helpers import capability as _test_capability
import unittest

import numpy as np

import jittor as jt
from jittor._runtime import step_capture


def _state(seed=0):
    rs = np.random.RandomState(seed)
    w = jt.array(rs.randn(8, 4).astype("float32"))
    b = jt.array(np.zeros(4, "float32"))
    jt.sync([w, b])
    return w, b


def _feeds(n=8):
    rs = np.random.RandomState(1)
    return [(jt.array(rs.randn(16, 8).astype("float32")),
             jt.array(rs.randn(16, 4).astype("float32"))) for _ in range(n)]


def _make_step(w, b, lr, readback=False):
    def step(x, y):
        loss = ((jt.matmul(x, w) + b - y) ** 2).mean()
        gw, gb = jt.grad(loss, [w, b])
        if readback:
            float(loss.numpy())
        # Not in place: each update is a new Var the holder is rebound to,
        # which a replay has to write back into the state the graph reads.
        w.update(w - lr() * gw)
        b.update(b - lr() * gb)
        return loss
    return step


@_test_preserve_policy(jt, "keep_graph", "auto_graph_replay")
class TestStepCapture(unittest.TestCase):

    def test_stable_feed_runs_can_recapture_after_many_signature_changes(self):
        limit = step_capture._GIVE_UP_AFTER
        state = jt.array([0.]).stop_grad()
        state.sync()

        def step(x):
            state.update(state + x.sum())
            return state + 1

        with jt.no_grad(), jt.flag_scope(use_cuda=0):
            runner = jt.capture_step(step, record=False)
            expected = 0.
            try:
                for size in range(1, limit + 3):
                    for value in range(1, limit + 3):
                        feed = jt.full((size,), float(value))
                        expected += size * value
                        np.testing.assert_array_equal(runner(feed).numpy(), [expected + 1])
                    self.assertIsNone(runner.refused)
                self.assertGreater(runner.stats['captured'], limit)
                self.assertGreaterEqual(runner.stats['replayed'], limit ** 2)
            finally:
                runner.invalidate()

    def test_short_lived_captures_still_give_up(self):
        limit = step_capture._GIVE_UP_AFTER
        with jt.no_grad(), jt.flag_scope(use_cuda=0):
            runner = jt.capture_step(lambda x: x + 1, record=False)
            try:
                for size in range(1, limit + 3):
                    for value in (1., 2.):
                        observed = runner(jt.full((size,), value))
                        np.testing.assert_array_equal(observed.numpy(), np.full(size, value + 1))
                self.assertIn('re-captured too often', runner.refused)
                self.assertEqual(runner.stats['replayed'], 0)
            finally:
                runner.invalidate()

    def test_step_capture_disables_both_automatic_submission_paths(self):
        active_policy = []

        def step(x):
            if jt.core._state_capture_active():
                active_policy.append((jt.flags.auto_flush_ops, jt.flags.async_flush_ops))
            return x * 2

        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, auto_flush_ops=3, async_flush_ops=2):
            runner = jt.capture_step(step, record=False)
            try:
                for value in (1., 2., 3.):
                    np.testing.assert_array_equal(runner(jt.array([value])).numpy(), [2 * value])
                    self.assertEqual((jt.flags.auto_flush_ops, jt.flags.async_flush_ops), (3, 2))
                self.assertEqual(active_policy, [(0, 0)])
                self.assertEqual(runner.stats["captured"], 1)
            finally:
                runner.invalidate()

    def test_step_capture_restores_automatic_submission_after_an_exception(self):
        def step(x):
            if jt.core._state_capture_active():
                raise ValueError("capture failure")
            return x * 2

        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, auto_flush_ops=3, async_flush_ops=2):
            runner = jt.capture_step(step, record=False)
            try:
                runner(jt.array([1.])).sync()
                with self.assertRaisesRegex(ValueError, "capture failure"):
                    runner(jt.array([2.]))
                self.assertEqual((jt.flags.auto_flush_ops, jt.flags.async_flush_ops), (3, 2))
            finally:
                runner.invalidate()

    def test_mixed_signatures_return_preupdate_gradient_readouts(self):
        parameter = jt.array([1., 2.]).start_grad()

        def step(x):
            loss = ((parameter * x) ** 2).mean()
            gradient = jt.grad(loss, parameter)
            readout = gradient.copy().stop_grad()
            parameter.update(parameter - .1 * gradient)
            return loss, readout

        runners = {size: jt.capture_step(step) for size in (3, 5)}
        expected = np.array([1., 2.], dtype="float32")
        try:
            for index in range(16):
                size = (3, 5)[index % 2]
                data = np.arange(size * 2, dtype="float32").reshape(size, 2) / 10 + .5
                gradient = expected * (data * data).mean(0)
                loss = ((expected * data) ** 2).mean()
                actual_loss, actual_gradient = runners[size](jt.array(data))
                np.testing.assert_allclose(actual_loss.numpy(), loss, atol=1e-6, rtol=1e-5)
                np.testing.assert_allclose(actual_gradient.numpy(), gradient,
                                           atol=1e-6, rtol=1e-5)
                expected = expected - np.float32(.1) * gradient
            for runner in runners.values():
                self.assertIsNone(runner.refused)
                self.assertGreater(runner.stats["replayed"], 2)
        finally:
            for runner in runners.values():
                runner.invalidate()

    def test_pending_no_grad_snapshots_keep_each_steps_state(self):
        for record in (False, True):
            with self.subTest(record=record):
                state, bias = _state()
                expected_state, expected_bias = state.numpy().copy(), bias.numpy().copy()
                captured = jt.capture_step(_make_step(state, bias, lambda: .1), record=record)
                rng = np.random.RandomState(1)
                snapshots, expected = [], []
                try:
                    for _ in range(8):
                        x = rng.randn(16, 8).astype("float32")
                        y = rng.randn(16, 4).astype("float32")
                        delta = x @ expected_state + expected_bias - y
                        factor = np.float32(2. / delta.size)
                        expected_state = expected_state - np.float32(.1) * (x.T @ delta * factor)
                        expected_bias = expected_bias - np.float32(.1) * (delta.sum(0) * factor)
                        captured(jt.array(x), jt.array(y))
                        # Native clone aliases; copy is the storage snapshot.
                        snapshots.append(state.copy().stop_grad())
                        expected.append(expected_state.copy())
                    # Leave copies pending across every write and the transition
                    # to a device graph. None is an autograd-saved activation.
                    for snapshot, reference in zip(snapshots, expected):
                        np.testing.assert_allclose(snapshot.numpy(), reference,
                                                   rtol=1e-5, atol=1e-6)
                    self.assertIsNone(captured.refused)
                    self.assertGreaterEqual(captured.stats["replayed"], 4)
                finally:
                    captured.invalidate()

    def test_pending_snapshot_survives_write_through_wide_alias_ring(self):
        with jt.no_grad(), jt.flag_scope(lazy_execution=1):
            state = jt.full((8,), 2.0)
            jt.sync([state])
            aliases = [jt.core._ready_step_gradient(state) for _ in range(64)]
            snapshot = aliases[-1].copy().stop_grad()
            self.assertFalse(snapshot.is_finished)
            aliases[0]._copy_into(jt.full((8,), 5.0))
            np.testing.assert_array_equal(snapshot.numpy(), np.full(8, 2.0))
            np.testing.assert_array_equal(aliases[-1].numpy(), np.full(8, 5.0))

    def test_mixed_readouts_keep_only_the_differentiable_replay_boundary(self):
        parameter = jt.array([2., 3.])

        def step(x):
            value = parameter * x
            # Native detach creates a new trainable leaf; stop_grad marks
            # the constant readout explicitly (Torch detach does both).
            return value, value.detach().stop_grad()

        captured = jt.capture_step(step)
        for index in range(6):
            x = jt.array([1. + index, 2.]).stop_grad()
            live, detached = captured(x)
            np.testing.assert_allclose(detached.numpy(), [2. * (1. + index), 6.])
            self.assertFalse(detached.requires_grad)
            outside = detached.sum() + (parameter * 3).sum()
            np.testing.assert_allclose(jt.grad(outside, parameter).numpy(), [3., 3.])
            if index:
                with self.assertRaisesRegex(RuntimeError, 'no autograd'):
                    jt.grad(live.sum(), parameter)
        self.assertGreater(captured.stats['replayed'], 0)

    def test_alternating_executor_captures_keep_state_and_readout_order(self):
        def trajectory(captured):
            weight = jt.array([1., 2.])
            bias = jt.array([.5])

            def step(x):
                loss = (weight * x).sum() + bias.sum()
                dw, db = jt.grad(loss, [weight, bias])
                weight.update(weight - .01 * dw)
                bias.update(bias - .01 * db)
                jt.sync_all()
                return loss.detach(), (weight * 2).sum().detach()

            runners = [jt.capture_step(step, record=False) for _ in range(2)] if captured else [step, step]
            values = []
            for index in range(10):
                x = jt.array(np.full((2 + index % 2, 2), 1. + .1 * index, dtype='float32')).stop_grad()
                result = runners[index % 2](x)
                values.append([*(float(value.numpy().item()) for value in result),
                               *weight.numpy().tolist(), *bias.numpy().tolist()])
            if captured:
                self.assertTrue(all(r.stats['replayed'] >= 3 for r in runners))
            return values

        np.testing.assert_allclose(trajectory(True), trajectory(False), rtol=2e-6, atol=1e-6)

    # A captured or replayed result is a copy out of the recorded step, with
    # no autograd edge to the call's input or the step's parameters. A grad
    # through it was 4, 0, 0 for x = 2, 3, 4 with only a missing-gradient
    # warning; it raises now, while the eager first call stays differentiable.
    def test_external_grad_through_a_replayed_result_raises(self):
        step = jt.capture_step(lambda x: (x * x).sum(), record=False)
        grads = []
        for value in (2.0, 3.0, 4.0, 5.0):
            x = jt.array([value])
            y = step(x)
            np.testing.assert_allclose(y.numpy(), value * value)
            if not grads:
                grads.append(jt.grad(y, x).numpy())
                continue
            with self.assertRaisesRegex(RuntimeError, "capture_step call, which has no autograd"):
                jt.grad(y, x)
        np.testing.assert_allclose(grads[0], [4.0])
        self.assertEqual(step.stats["replayed"], 2)
        self.assertIsNone(step.refused)

    def test_external_grad_to_a_closure_parameter_raises(self):
        w = jt.array([3.0])
        step = jt.capture_step(lambda x: (w * x).sum(), record=False)
        for value in (1.0, 2.0, 3.0):
            out = step(jt.array([value]).stop_grad())
        with self.assertRaisesRegex(RuntimeError, "no autograd history"):
            jt.grad(out, w)

    # The step's part of a grad that also has an ordinary path used to be
    # dropped without a word: step(x) + x.sum() gave 1 where 2x + 1 is right.
    def test_a_grad_with_another_path_into_the_target_raises(self):
        w = jt.array([3.0])
        step = jt.capture_step(lambda x: ((x * x).sum(), {"scaled": w * x}), record=False)
        for value in (2.0, 3.0, 4.0):
            x = jt.array([value])
            total, parts = step(x)
            loss = total + x.sum()
            if step.stats["captured"] == 0:
                np.testing.assert_allclose(jt.grad(loss, x).numpy(), [2 * value + 1])
                continue
            np.testing.assert_allclose(loss.numpy(), value * value + value)
            for target, grad_of in ((x, loss), (w, parts["scaled"].sum() + w.sum()),
                                    (x, parts["scaled"].sum() + total)):
                with self.assertRaisesRegex(RuntimeError, "no autograd history"):
                    jt.grad(grad_of, target)
        self.assertEqual(step.stats["replayed"], 1)

    def test_a_grad_that_does_not_reach_the_step_is_untouched(self):
        # A target the step did not read, the result itself as the target,
        # and a stop_grad result: none of them loses a gradient to the replay.
        step = jt.capture_step(lambda x: (x * x).sum(), record=False)
        y = jt.array([5.0])
        for value in (2.0, 3.0, 4.0):
            x = jt.array([value])
            out = step(x)
            np.testing.assert_allclose(jt.grad(out * y.sum() + y.sum(), y).numpy(),
                                       [value * value + 1])
            np.testing.assert_allclose(jt.grad(out * 3 + y.sum(), out).numpy(), 3.0)
            frozen = out.stop_grad()
            np.testing.assert_allclose(jt.grad(frozen * x.sum(), x).numpy(), [value * value])
        self.assertEqual(step.stats["replayed"], 1)

    def test_constant_results_stay_usable(self):
        # Nothing the step reads asks for a gradient, or the call is under
        # no_grad: the result is a constant, and a grad that also reaches a
        # trainable Var downstream of it is the ordinary one.
        feature = jt.capture_step(lambda x: x * 2, record=False)
        head = jt.array([3.0])
        for value in (1.0, 2.0, 3.0):
            out = feature(jt.array([value]).stop_grad())
            np.testing.assert_allclose(jt.grad((out * head).sum(), head).numpy(), [2 * value])
        w = jt.array([3.0])
        step = jt.capture_step(lambda x: (w * x).sum(), record=False)
        with jt.no_grad():
            for value in (1.0, 2.0, 3.0):
                out = step(jt.array([value]))
        np.testing.assert_allclose(out.numpy(), 9.0)
        self.assertEqual(step.stats["replayed"], 1)

    def test_a_step_with_its_own_backward_still_replays(self):
        p = jt.array([1.0])

        def train(x):
            loss = ((p * x) ** 2).sum()
            p.update(p - 0.1 * jt.grad(loss, p))
            return loss
        step = jt.capture_step(train, record=False)
        losses = [float(step(jt.array([1.0]).stop_grad()).numpy()) for _ in range(4)]
        np.testing.assert_allclose(losses, [1.0, 0.64, 0.4096, 0.262144], rtol=1e-5)
        self.assertEqual(step.stats["replayed"], 2)

    def test_foreign_operation_refuses_step_replay(self):
        def step(value):
            jt.graph_replay_barrier("external step callback")
            return value * 2
        captured = jt.capture_step(step, record=False)
        for start in (1., 2., 3., 4.):
            np.testing.assert_array_equal(captured(jt.array([start])).numpy(), [start * 2])
        self.assertIn("external step callback", captured.refused)
        self.assertEqual(captured.stats["replayed"], 0)

    def test_nested_device_capture_does_not_advance_step_policy(self):
        from unittest.mock import patch
        captured = jt.capture_step(lambda value: value * 2, record=False)
        with patch.object(jt.core, "graph_capture_active", return_value=True):
            np.testing.assert_array_equal(captured(jt.array([3.])).numpy(), [6.])
        self.assertEqual(captured.stats["captured"], 0)
        self.assertEqual(captured.stats["replayed"], 0)
        self.assertIsNone(captured._seen)

    def setUp(self):
        jt.flags.keep_graph = 0
        jt.flags.auto_graph_replay = 0

    def _twins(self, readback=False, lr=lambda: 0.1):
        ew, eb = _state()
        cw, cb = _state()
        eager = _make_step(ew, eb, lr, readback)
        captured = jt.capture_step(_make_step(cw, cb, lr, readback))
        return (eager, ew, eb), (captured, cw, cb)

    def _check(self, eager_state, captured_state, feeds, between=None):
        eager, ew, eb = eager_state
        captured, cw, cb = captured_state
        for i, (x, y) in enumerate(feeds):
            want = float(eager(x, y).numpy())
            got = float(captured(x, y).numpy())
            self.assertAlmostEqual(got, want, places=5, msg=f"step {i}")
            if between is not None:
                between(i, cw, ew)
        np.testing.assert_allclose(cw.numpy(), ew.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(cb.numpy(), eb.numpy(), rtol=1e-5, atol=1e-6)
        return captured

    def test_replays_update_state_like_the_step_does(self):
        eager, captured = self._twins()
        cap = self._check(eager, captured, _feeds())
        self.assertIsNone(cap.refused)
        self.assertEqual(cap.stats["captured"], 1)
        self.assertEqual(cap.stats["replayed"], len(_feeds()) - 2)

    def test_reading_the_state_between_steps_changes_nothing(self):
        # Reading a device Var back migrates it; a device recording that kept
        # the address it saw would update memory that is no longer the state.
        def between(i, cw, ew):
            np.testing.assert_allclose(cw.numpy(), ew.numpy(), rtol=1e-5, atol=1e-6)
        eager, captured = self._twins()
        self._check(eager, captured, _feeds(), between)

    def test_a_refused_step_still_steps_exactly_once(self):
        # A step that reads a value back is refused -- after it ran once
        # under capture. That call must not take a second step.
        eager, captured = self._twins(readback=True)
        cap = self._check(eager, captured, _feeds(5))
        self.assertIsNotNone(cap.refused)
        self.assertIn("read a value back", cap.refused)

    def test_a_guarded_scalar_that_changes_is_recaptured(self):
        rate = {"lr": 0.1}

        def lr():
            step_capture.guard(lambda: rate["lr"])
            return rate["lr"]
        eager, captured = self._twins(lr=lr)

        def between(i, cw, ew):
            if i == 4:
                rate["lr"] = 0.05
        cap = self._check(eager, captured, _feeds(), between)
        self.assertEqual(cap.stats["captured"], 2)

    def test_state_replaced_from_outside_is_adopted(self):
        # A cache reset between two `generate()` calls, a `load_state_dict`:
        # the caller gives the state a new value of the same shape. The
        # capture copies it in rather than capturing again.
        def between(i, cw, ew):
            if i == 3:
                value = np.full((8, 4), 0.25, np.float32)
                ew.update(jt.array(value))
                cw.update(jt.array(value))
        eager, captured = self._twins()
        cap = self._check(eager, captured, _feeds(), between)
        self.assertEqual(cap.stats["captured"], 1)

    def test_a_pending_outside_forward_reads_the_forward_time_state(self):
        # A differentiable graph built between two replays -- an unrelated
        # forward from a parameter, left pending -- saves activations whose
        # inputs are the storages the next replay writes. Its backward must
        # see the values those storages held when it was built: directly,
        # through an unsaved intermediate, and through a view.
        cases = (
            ("direct", lambda w: (w + 1).exp().sum(),
             lambda w: np.exp(w + 1)),
            ("transitive", lambda w: (w * 2 + 1).exp().sum(),
             lambda w: 2 * np.exp(2 * w + 1)),
            ("alias", lambda w: (w.view(-1) + 1).exp().sum(),
             lambda w: np.exp(w + 1)),
        )
        for name, outside_of, expected in cases:
            with self.subTest(case=name):
                w, b = _state()
                captured = jt.capture_step(_make_step(w, b, lambda: 0.1))
                feeds = _feeds(4)
                for x, y in feeds[:3]:
                    float(captured(x, y).numpy())
                self.assertIsNone(captured.refused)
                self.assertEqual(captured.stats["replayed"], 1)
                before = w.numpy().copy()
                outside = outside_of(w)
                float(captured(*feeds[3]).numpy())
                gradient, = jt.grad(outside, [w])
                np.testing.assert_allclose(gradient.numpy(), expected(before),
                                           rtol=1e-5, atol=1e-6)

    def test_invalidating_takes_no_step(self):
        eager, captured = self._twins()
        feeds = _feeds(6)

        def between(i, cw, ew):
            if i == 3:
                captured[0].invalidate()
        self._check(eager, captured, feeds, between)


    def _replay_matches(self, step, feeds):
        captured = jt.capture_step(step)
        for x in feeds:
            want = [v.numpy() for v in step(x)]
            got = [v.numpy() for v in captured(x)]
            for w, g in zip(want, got):
                np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-5)
        self.assertGreater(captured.stats["replayed"], 0)
        return captured

    def test_a_constant_built_inside_the_step_survives_a_replay(self):
        # `jt.array` hands its data to its output on the first run; a re-run
        # found nothing left and crashed, or read an uninitialized buffer --
        # the causal-LM loss of a captured Qwen3 step went to ln(vocab).
        rs = np.random.RandomState(2)

        def step(x):
            positions = jt.array(np.arange(8, dtype=np.float32))
            return [(x * positions).sum(1)]
        self._replay_matches(step, [jt.array(rs.randn(4, 8).astype("float32"))
                                    for _ in range(5)])

    def test_results_of_custom_functions_survive_a_replay(self):
        # A `jt.Function`'s result is a tape of its output, scheduled late by
        # the `Tapes` node it also depends on; a re-run could allocate it after
        # the output had given its buffer back, and it then read memory
        # nothing wrote: two such results added together replayed as 0.
        class Double(jt.Function):
            def execute(self, x):
                return x * 2

            def grad(self, g):
                return g * 2
        rs = np.random.RandomState(3)
        w = jt.array(rs.randn(64, 32).astype("float32"))
        w.sync()

        def step(x):
            return [(Double.apply(x * w) + Double.apply(x + w)).sum()]
        self._replay_matches(step, [jt.array(rs.randn(64, 32).astype("float32"))
                                    for _ in range(5)])

    def test_grouped_backward_with_shared_inputs_replays(self):
        # Grouped backward visits all input gradients at once. Repeated
        # edges and a multi-output snapshot must not consume it twice, and
        # unrelated targets must not acquire a gradient slot.
        class Pair(jt.Function):
            def execute(self, a, b):
                return a + 2 * b, 3 * a - b

            def grad(self, first, second):
                return first + 3 * second, 2 * first - second

        def step(x):
            unused = jt.ones_like(x)
            a, b = Pair.apply(x, x)
            loss = (a * a + b).sum()
            return jt.grad(loss, [x, unused])

        runner = jt.capture_step(step, record=False)
        for i in range(6):
            data = np.arange(8, dtype=np.float32) + i
            dx, unused = runner(jt.array(data))
            np.testing.assert_allclose(dx.numpy(), 18 * data + 2)
            np.testing.assert_array_equal(unused.numpy(), np.zeros_like(data))
        self.assertGreater(runner.stats["replayed"], 0)

    def test_a_cast_then_scalar_multiply_reads_the_new_input(self):
        # The copies into the captured leaves used to run outside the kept-
        # graph window. The executor then treated them as an ordinary batch
        # and released the captured intermediate behind them, so the replay
        # answered with the value that intermediate held when it was captured:
        # a half input cast to float32 and multiplied by a Python float kept
        # returning the first feed's result. SDPA's scale fold is this shape.
        rs = np.random.RandomState(4)

        def step(x):
            return [(x.float32() * 2.0).sum(1)]
        self._replay_matches(
            step,
            [jt.array(rs.randn(64, 32).astype("float32")).float16()
             for _ in range(5)])

    def test_an_input_built_from_the_last_replay_is_read_before_the_next(self):
        # `x = x - lr * g` hands each call an input that is still pending and
        # reads the previous replay's result buffers. Resolved inside the
        # replay, it ran after those buffers were overwritten: a gradient
        # descent drifted from its eager twin from the third replay on, with
        # no refusal and no re-capture to show for it.
        def step(x):
            return jt.sin(x).sum(), jt.cos(x)

        def descend(call):
            x = jt.array(np.linspace(-1, 1, 8).astype("float32"))
            losses = []
            for _ in range(8):
                loss, grad = call(x)
                x = x - 0.3 * grad
                losses.append(float(loss.numpy()))
            return losses, x.numpy()

        captured = jt.capture_step(step)
        want_losses, want_x = descend(step)
        got_losses, got_x = descend(captured)
        self.assertIsNone(captured.refused)
        self.assertGreater(captured.stats["replayed"], 3)
        np.testing.assert_allclose(got_losses, want_losses, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_x, want_x, rtol=1e-5, atol=1e-5)

    def test_random_draws_differ_on_every_replay(self):
        # A step that draws random numbers draws new ones every call, the
        # way it does when it runs as written.
        def step(x):
            return [x + jt.random(x.shape)]
        captured = jt.capture_step(step)
        x = jt.zeros((4, 4))
        draws = [captured(x)[0].numpy() for _ in range(6)]
        self.assertIsNone(captured.refused)
        self.assertGreater(captured.stats["replayed"], 0)
        for a, b in zip(draws, draws[1:]):
            self.assertFalse(np.allclose(a, b))
        for d in draws:
            self.assertTrue(((d >= 0) & (d < 1)).all())

    def test_caller_owned_argument_writes_commit_across_capture_and_replay(self):
        for record in (False, True):
            with self.subTest(record=record):
                def step_assign(x):
                    x.assign(x + 1.0)
                    return x * 2.0

                cap = jt.capture_step(step_assign, record=record)
                try:
                    for val in (0.0, 0.0, 2.0, 4.0, 6.0, 8.0):
                        a = jt.array([val])
                        a.sync(True, False)
                        y = cap(a)
                        np.testing.assert_allclose(a.numpy(), [val + 1.0], rtol=1e-5)
                        np.testing.assert_allclose(y.numpy(), [(val + 1.0) * 2.0], rtol=1e-5)
                    self.assertIsNone(cap.refused)
                    self.assertEqual(cap.stats["captured"], 1)
                    self.assertGreaterEqual(cap.stats["replayed"], 4)
                    if record and jt.flags.use_cuda:
                        self.assertGreater(cap.stats["graph"], 0, cap.graph_refused)
                finally:
                    cap.invalidate()

                # Container argument + indexed write + void return (None).
                def step_indexed(box):
                    box["buf"][0] = box["buf"][0] + 3.0
                    return None

                cap_idx = jt.capture_step(step_indexed, record=record)
                try:
                    for val in (1.0, 2.0, 3.0, 4.0, 5.0):
                        buf = jt.array([val, 10.0]).stop_grad()
                        buf.sync(True, False)
                        self.assertIsNone(cap_idx({"buf": buf}))
                        np.testing.assert_allclose(buf.numpy(), [val + 3.0, 10.0], rtol=1e-5)
                    self.assertIsNone(cap_idx.refused)
                    self.assertGreaterEqual(cap_idx.stats["replayed"], 3)
                finally:
                    cap_idx.invalidate()

                # Aliased mutated arguments: mutating `a` must be visible through `b`
                # and committed once to the caller's holder.
                def step_aliased_mutate(a, b):
                    a.assign(a + 2.0)
                    return b * 3.0

                cap_alias = jt.capture_step(step_aliased_mutate, record=record)
                try:
                    for val in (1.0, 2.0, 3.0, 4.0, 5.0):
                        x = jt.array([val]).stop_grad()
                        x.sync(True, False)
                        y = cap_alias(x, x)
                        np.testing.assert_allclose(x.numpy(), [val + 2.0], rtol=1e-5)
                        np.testing.assert_allclose(y.numpy(), [(val + 2.0) * 3.0], rtol=1e-5)
                    self.assertIsNone(cap_alias.refused)
                    self.assertGreaterEqual(cap_alias.stats["replayed"], 3)
                finally:
                    cap_alias.invalidate()

    def test_unsupported_caller_argument_mutations_fall_back_soundly(self):
        # 1. Shape/dtype change on a caller argument must refuse and still update the caller.
        def change_shape(x):
            x.update(jt.full((2, 3), 7.0, dtype="float64"))
            return x.sum()

        cap_shape = jt.capture_step(change_shape, record=False)
        try:
            for _ in range(3):
                a = jt.zeros((1,), dtype="float32")
                a.sync(True, False)
                out = cap_shape(a)
                self.assertEqual(tuple(a.shape), (2, 3))
                self.assertEqual(str(a.dtype), "float64")
                np.testing.assert_allclose(out.numpy(), 42.0)
            self.assertIsNotNone(cap_shape.refused)
            self.assertEqual(cap_shape.stats["replayed"], 0)
        finally:
            cap_shape.invalidate()

        # 2. View argument mutation must preserve write-through to the base tensor.
        def mutate_view(x):
            x.assign(x + 5.0)
            return x.sum()

        cap_view = jt.capture_step(mutate_view, record=False)
        try:
            for _ in range(3):
                base = jt.zeros((4,)).stop_grad()
                base.sync(True, False)
                view = base[:2]
                out = cap_view(view)
                np.testing.assert_allclose(base.numpy(), [5.0, 5.0, 0.0, 0.0])
                np.testing.assert_allclose(out.numpy(), 10.0)
            self.assertIsNotNone(cap_view.refused)
        finally:
            cap_view.invalidate()

        # 3. Mutated caller argument aliasing a closure variable must run once eagerly.
        shared = jt.zeros((1,)).stop_grad()
        shared.sync(True, False)
        calls = [0]

        def alias_closure(x):
            calls[0] += 1
            x.assign(x + 1.0)
            return x + shared

        cap_closure = jt.capture_step(alias_closure, record=False)
        try:
            r1 = cap_closure(shared)
            np.testing.assert_allclose(shared.numpy(), [1.0])
            np.testing.assert_allclose(r1.numpy(), [2.0])
            r2 = cap_closure(shared)
            np.testing.assert_allclose(shared.numpy(), [2.0])
            np.testing.assert_allclose(r2.numpy(), [4.0])
            r3 = cap_closure(shared)
            np.testing.assert_allclose(shared.numpy(), [3.0])
            np.testing.assert_allclose(r3.numpy(), [6.0])
            self.assertIsNotNone(cap_closure.refused)
        finally:
            cap_closure.invalidate()

        # 4. Captured on an unaliased input, then later called with the closure var:
        #    replay guard must detect aliasing and produce exact eager output.
        state = jt.array([10.0]).stop_grad()
        state.sync(True, False)

        def add_state(x):
            x.assign(x + 1.0)
            return x + state

        cap_late = jt.capture_step(add_state, record=False)
        try:
            for val in (1.0, 2.0, 3.0):
                arg = jt.array([val]).stop_grad()
                arg.sync(True, False)
                out = cap_late(arg)
                np.testing.assert_allclose(arg.numpy(), [val + 1.0])
                np.testing.assert_allclose(out.numpy(), [val + 11.0])
            self.assertGreaterEqual(cap_late.stats["replayed"], 1)
            # Now pass `state` itself!
            out = cap_late(state)
            np.testing.assert_allclose(state.numpy(), [11.0])
            np.testing.assert_allclose(out.numpy(), [22.0])
        finally:
            cap_late.invalidate()

    def test_argument_aliasing_preserves_identity_and_guards_fast_replay(self):
        for record in (False, True):
            with self.subTest(record=record):
                with jt.no_grad():
                    cap = jt.capture_step(
                        lambda a, b: a + 1.0 if a is b else a - 1.0,
                        record=record,
                    )
                    try:
                        # Drive enough calls to reach CUDA graph + fast replay for (x, x).
                        for val in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
                            x = jt.array([val]).stop_grad()
                            x.sync(True, False)
                            np.testing.assert_allclose(cap(x, x).numpy(), [val + 1.0], rtol=1e-5)
                        if record and jt.flags.use_cuda:
                            self.assertGreater(cap.stats["graph"], 0, cap.graph_refused)
                        # Switching to distinct (x, y) must NOT reuse the (x, x) fast replay.
                        for val in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
                            x = jt.array([val]).stop_grad()
                            y = jt.array([val]).stop_grad()
                            jt.sync([x, y], True, False)
                            np.testing.assert_allclose(cap(x, y).numpy(), [val - 1.0], rtol=1e-5)
                        # Switching back to aliased (x, x) must NOT reuse the (x, y) fast replay.
                        x = jt.array([9.0]).stop_grad()
                        x.sync(True, False)
                        np.testing.assert_allclose(cap(x, x).numpy(), [10.0], rtol=1e-5)
                    finally:
                        cap.invalidate()

                    # Positional-keyword and nested container aliasing.
                    cap_kw = jt.capture_step(
                        lambda pair, *, extra: pair[0] + (5.0 if pair[0] is pair[1] and pair[0] is extra["k"] else 1.0),
                        record=record,
                    )
                    try:
                        for val in (2.0, 3.0, 4.0, 5.0, 6.0):
                            x = jt.array([val]).stop_grad()
                            x.sync(True, False)
                            np.testing.assert_allclose(
                                cap_kw([x, x], extra={"k": x}).numpy(), [val + 5.0], rtol=1e-5)
                        x = jt.array([2.0]).stop_grad()
                        y = jt.array([2.0]).stop_grad()
                        jt.sync([x, y], True, False)
                        np.testing.assert_allclose(
                            cap_kw([x, x], extra={"k": y}).numpy(), [3.0], rtol=1e-5)
                    finally:
                        cap_kw.invalidate()

    def test_explicit_capture_step_tracks_module_training_mode(self):
        for record in (False, True):
            with self.subTest(record=record), jt.no_grad():
                # 1. Direct Dropout module wrapped with capture_step.
                drop = jt.nn.Dropout(p=1.0).train()
                cap = jt.capture_step(drop, record=record)
                try:
                    x = jt.ones((4,)).stop_grad()
                    x.sync(True, False)
                    for _ in range(6):
                        np.testing.assert_allclose(cap(x).numpy(), np.zeros(4), rtol=1e-5)
                    if record and jt.flags.use_cuda:
                        self.assertGreater(cap.stats["graph"], 0, cap.graph_refused)
                    drop.eval()
                    for val in (1.0, 2.0, 3.0, 4.0, 5.0):
                        v = jt.full((4,), val).stop_grad()
                        v.sync(True, False)
                        np.testing.assert_allclose(cap(v).numpy(), np.full(4, val), rtol=1e-5)
                    drop.train()
                    np.testing.assert_allclose(cap(x).numpy(), np.zeros(4), rtol=1e-5)
                finally:
                    cap.invalidate()

                # 2. Closure wrapping a module with a nested Dropout submodule.
                class _Parent(jt.Module):
                    def __init__(self):
                        super().__init__()
                        self.drop = jt.nn.Dropout(p=1.0).train()

                    def execute(self, inp):
                        return self.drop(inp) + 2.0

                parent = _Parent()
                cap_nested = jt.capture_step(lambda inp: parent(inp), record=record)
                try:
                    x = jt.ones((4,)).stop_grad()
                    x.sync(True, False)
                    for _ in range(5):
                        np.testing.assert_allclose(cap_nested(x).numpy(), np.full(4, 2.0), rtol=1e-5)
                    parent.drop.eval()
                    for _ in range(3):
                        np.testing.assert_allclose(cap_nested(x).numpy(), np.full(4, 3.0), rtol=1e-5)
                    parent.drop.train()
                    np.testing.assert_allclose(cap_nested(x).numpy(), np.full(4, 2.0), rtol=1e-5)
                finally:
                    cap_nested.invalidate()

                # 3. Bound method capture_step(m.execute).
                drop2 = jt.nn.Dropout(p=1.0).train()
                cap_bound = jt.capture_step(drop2.execute, record=record)
                try:
                    x = jt.ones((4,)).stop_grad()
                    x.sync(True, False)
                    for _ in range(3):
                        np.testing.assert_allclose(cap_bound(x).numpy(), np.zeros(4), rtol=1e-5)
                    drop2.eval()
                    np.testing.assert_allclose(cap_bound(x).numpy(), np.ones(4), rtol=1e-5)
                finally:
                    cap_bound.invalidate()

    def test_indexed_storage_write_replay_versions_match_eager(self):
        if not getattr(jt.compiler, "has_cuda", False):
            self.skipTest("accelerator storage write required")
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            if not jt.core.graph_capture_supported():
                self.skipTest("device graph capture not supported")

            # 1. Chained writes (+2 per replay, not +1) and live view version tracking.
            def run_chained(captured_mode):
                x = jt.zeros((4, 8), dtype="float32")
                x.sync()
                view = x._physical_storage_window()
                _ = view.inplace_version

                def step(v1, i1, v2, i2):
                    self.assertTrue(x._try_indexed_storage_write(v1, [i1], [0]))
                    self.assertTrue(x._try_indexed_storage_write(v2, [i2], [0]))
                    in_graph_view = x._storage_permute((1, 0))
                    return in_graph_view + 1.0

                runner = jt.capture_step(step, record=True) if captured_mode else step
                deltas = []
                try:
                    for k in range(7):
                        v1 = jt.full((1, 8), float(k + 1), dtype="float32").sync()
                        v2 = jt.full((1, 8), float(k + 10), dtype="float32").sync()
                        i1 = jt.array([k % 4]).int64().sync()
                        i2 = jt.array([(k + 1) % 4]).int64().sync()
                        sv0 = x._saved_storage_version()[2]
                        av0 = x._autograd_version()
                        vv0 = view._autograd_version()
                        out = runner(v1, i1, v2, i2)
                        out.sync()
                        if captured_mode and runner.stats["graph"] > 0:
                            jt.graph_check()
                            deltas.append((
                                x._saved_storage_version()[2] - sv0,
                                x._autograd_version() - av0,
                                view._autograd_version() - vv0,
                            ))
                        elif not captured_mode and k >= 4:
                            deltas.append((
                                x._saved_storage_version()[2] - sv0,
                                x._autograd_version() - av0,
                                view._autograd_version() - vv0,
                            ))
                    if captured_mode:
                        self.assertGreater(runner.stats["graph"], 0, runner.graph_refused)
                finally:
                    if captured_mode:
                        runner.invalidate()
                return deltas, x.numpy(), view.numpy()

            eager_deltas, eager_x, eager_v = run_chained(False)
            cap_deltas, cap_x, cap_v = run_chained(True)
            self.assertEqual(eager_deltas, [(2, 2, 2)] * len(eager_deltas))
            self.assertEqual(cap_deltas, eager_deltas)
            np.testing.assert_array_equal(cap_x, eager_x)
            np.testing.assert_array_equal(cap_v, eager_v)

            # 2. Single write with both root and view leaves bound (+1 per replay, not +2).
            base = jt.zeros((4, 8), dtype="float32")
            base.sync()
            alias_view = base._physical_storage_window()
            _ = alias_view.inplace_version

            def single_step(v, idx):
                self.assertTrue(base._try_indexed_storage_write(v, [idx], [0]))
                return base.reshape(32) + alias_view

            cap_single = jt.capture_step(single_step, record=True)
            try:
                for k in range(7):
                    v = jt.full((1, 8), float(k + 3), dtype="float32").sync()
                    idx = jt.array([k % 4]).int64().sync()
                    sv0 = base._saved_storage_version()[2]
                    av0 = alias_view._autograd_version()
                    out = cap_single(v, idx)
                    out.sync()
                    if cap_single.stats["graph"] > 0:
                        jt.graph_check()
                        self.assertEqual(base._saved_storage_version()[2] - sv0, 1)
                        self.assertEqual(alias_view._autograd_version() - av0, 1)
                self.assertGreater(cap_single.stats["graph"], 0, cap_single.graph_refused)
            finally:
                cap_single.invalidate()

    def test_rocm_rotary_fusion_rejects_kept_or_materialized_inputs(self):
        if not getattr(jt.compiler, "has_rocm", False):
            self.skipTest("ROCm rotary fusion specific")
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            dev = int(jt.current_device())
            token = jt.core._set_tensor_placement(3, dev)
            prev = jt.core._set_construction_placement(3, dev)
            try:
                x = jt.ones((2, 8, 128, 128), dtype="float16").sync()
                cos = jt.full((1, 1, 128, 128), 0.5, dtype="float16").sync()
                sin = jt.full((1, 1, 128, 128), 0.25, dtype="float16").sync()
                half = 64

                def make_branches():
                    left = jt.ops.getitem(x, (Ellipsis, slice(0, half)))
                    right = jt.ops.getitem(x, (Ellipsis, slice(half, 128)))
                    rot = jt.ops.empty(x.shape, "float16")
                    rot = jt.ops.setitem(rot, (Ellipsis, slice(0, half)), -right)
                    rot = jt.ops.setitem(rot, (Ellipsis, slice(half, 128)), left)
                    return x * cos, rot * sin

                with jt.flag_scope(keep_graph=1):
                    # Fresh pending branches fuse into the ROCm rotary CodeOp.
                    fresh_lhs, fresh_rhs = make_branches()
                    fused = fresh_lhs + fresh_rhs
                    self.assertEqual(fused._producer_name(), "code")
                    fused.sync()

                    # Once materialized under keep_graph=1 (_kept + mem_ptr != nullptr),
                    # rotary fusion must reject the kept producer chain.
                    kept_lhs, kept_rhs = make_branches()
                    kept_lhs.sync()
                    self.assertFalse(kept_lhs.is_finished)
                    unfused = kept_lhs + kept_rhs
                    self.assertEqual(unfused._producer_name(), "binary")
                    out = unfused.sync().float32().numpy()
                    np.testing.assert_allclose(out[..., :half], 0.25)
                    np.testing.assert_allclose(out[..., half:], 0.75)
            finally:
                jt.core._restore_construction_placement(prev)
                jt.core._reset_tensor_placement(token)


    def test_same_output_template_structural_matching(self):
        # Verify `_same_output_template` compares container structure without
        # triggering multi-element tensor `__eq__` on prototype dicts/dataclasses.
        from collections import namedtuple
        from dataclasses import dataclass

        Pair = namedtuple("Pair", ["a", "b"])

        @dataclass
        class Box:
            logits: object
            tag: str

        class PlainState:
            def __init__(self, x, flag):
                self.x = x
                self.flag = flag

        t1 = jt.ones((4, 4), dtype="float32")
        t2 = jt.zeros((4, 4), dtype="float32")
        passthru = object()
        other = object()
        pass_ids = {id(passthru), id(other)}

        for left, right, want in [
            ({"logits": t1}, {"logits": t2}, True),
            ({"logits": t1}, {"other": t2}, False),
            (Box(t1, "ok"), Box(t2, "ok"), True),
            (Box(t1, "ok"), Box(t2, "no"), False),
            (Pair(t1, 1), Pair(t2, 1), True),
            (PlainState(t1, True), PlainState(t2, True), True),
            (PlainState(t1, True), PlainState(t2, False), False),
            ((t1, [1, None]), (t2, [1, None]), True),
            ((t1, float("nan")), (t2, float("nan")), False),
            (passthru, passthru, True),
            (passthru, other, False),
        ]:
            l_out, r_out = [], []
            lt = step_capture._output_template(left, l_out, {}, pass_ids)
            rt = step_capture._output_template(right, r_out, {}, pass_ids)
            self.assertEqual(step_capture._same_output_template(lt, rt), want)

        # Dict with a jt.Var key must never raise during template comparison.
        k_var1 = jt.ones((2, 2), dtype="float32")
        k_var2 = jt.ones((2, 2), dtype="float32")
        self.assertTrue(step_capture._same_output_template(
            ("dict", {}, [(k_var1, ("var", 0))]),
            ("dict", {}, [(k_var1, ("var", 0))]),
        ))
        self.assertFalse(step_capture._same_output_template(
            ("dict", {}, [(k_var1, ("var", 0))]),
            ("dict", {}, [(k_var2, ("var", 0))]),
        ))
        self.assertFalse(step_capture._same_output_template(
            ("dict", {}, [((k_var1, 0), ("var", 0))]),
            ("dict", {}, [((k_var2, 0), ("var", 0))]),
        ))

    def test_warmup_exception_resets_seen_before_capture(self):
        # A transient failure during the first warmup call must not mark the
        # signature as warmed up; otherwise the next call skips warmup and
        # captures lazily-initialized state as a frozen leaf.
        def make_step():
            state = {"m": None, "first": True}

            def step(x):
                if state["first"]:
                    state["first"] = False
                    raise RuntimeError("transient first-call failure")
                if state["m"] is None:
                    state["m"] = jt.zeros_like(x)
                state["m"].update(state["m"] * 0.5 + x * 2.0)
                return state["m"] + 1.0

            return state, step

        xs = [jt.array(np.array([float(i + j) for j in range(4)], dtype="float32"))
              for i in range(5)]

        ref_state, ref_step = make_step()
        ref_outs = []
        for x in xs:
            try:
                ref_outs.append(ref_step(x).numpy().tolist())
            except RuntimeError:
                ref_outs.append(None)

        cap_state, cap_step = make_step()
        captured = jt.capture_step(cap_step, record=False)
        cap_outs = []
        for x in xs:
            try:
                cap_outs.append(captured(x).numpy().tolist())
            except RuntimeError:
                cap_outs.append(None)

        self.assertEqual(cap_outs, ref_outs)
        np.testing.assert_allclose(cap_state["m"].numpy(), ref_state["m"].numpy(), rtol=1e-5, atol=1e-5)
        self.assertEqual(captured.stats["captured"], 1)
        self.assertEqual(captured.stats["replayed"], 2)

    def test_live_rng_slot_and_exact_refusal(self):
        # Backend-agnostic CPU test for step_capture.can_use_live_rng / live_rng_slot:
        # outside capture returns False/None; inside capture returns stop_grad int64[2]
        # with incrementing draw slots and unique seeds across sequential captures;
        # exact_random=True refuses live RNG.
        self.assertFalse(step_capture.can_use_live_rng())
        self.assertIsNone(step_capture.live_rng_slot())

        seen_seeds = []
        for _ in range(2):
            captured_calls = [0]
            slot_states = []

            def step(x):
                if step_capture.active():
                    captured_calls[0] += 1
                    self.assertTrue(step_capture.can_use_live_rng())
                    s0 = step_capture.live_rng_slot()
                    s1 = step_capture.live_rng_slot()
                    self.assertIsNotNone(s0)
                    self.assertIsNotNone(s1)
                    self.assertIs(s0[0], s1[0])
                    self.assertTrue(s0[0].is_stop_grad())
                    self.assertEqual((s0[1], s1[1]), (0, 1))
                    slot_states.append(s0[0])
                    return x + s0[0].float32().sum() * 0.0
                self.assertFalse(step_capture.can_use_live_rng())
                self.assertIsNone(step_capture.live_rng_slot())
                return x * 1.0

            x = jt.ones((4,), dtype="float32").sync()
            cap = step_capture.StepCapture(step, record=False)
            try:
                _ = cap(x)  # eager
                _ = cap(x)  # capture
                _ = cap(x)  # replay 1
                self.assertEqual(captured_calls[0], 1)
                self.assertEqual(cap.stats["captured"], 1)
                self.assertEqual(cap.stats["replayed"], 1)
                st = slot_states[0].numpy()
                seen_seeds.append(int(st[0]))
                self.assertEqual(int(st[1]), 2)
            finally:
                cap.invalidate()
        self.assertNotEqual(seen_seeds[0], seen_seeds[1])

        # Verify large 64-bit seeds and immediate same-value (A -> A) explicit reseeds.
        def capture_cpu_seed(seed_val):
            jt.core.rng_manual_seed("cpu", seed_val)
            big_slots = []

            def big_step(x):
                if step_capture.active():
                    s = step_capture.live_rng_slot()
                    self.assertIsNotNone(s)
                    big_slots.append(s[0])
                    return x + s[0].float32().sum() * 0.0
                return x * 1.0

            x_big = jt.ones((4,), dtype="float32").sync()
            cap_big = step_capture.StepCapture(big_step, record=False)
            try:
                _ = cap_big(x_big)
                _ = cap_big(x_big)
                _ = cap_big(x_big)
                self.assertEqual(len(big_slots), 1)
                self.assertEqual(int(big_slots[0].numpy()[1]), 1)
                return int(big_slots[0].numpy()[0])
            finally:
                cap_big.invalidate()

        s_a1 = capture_cpu_seed((1 << 62) + 12345)
        s_a2 = capture_cpu_seed((1 << 62) + 12345)  # immediate A -> A reseed must reset
        s_b = capture_cpu_seed((1 << 63) + 12345)   # high bit above signed int64 max
        self.assertEqual(s_a1, s_a2)
        self.assertNotEqual(s_a1, s_b)

        exact_seen = []

        def exact_step(x):
            exact_seen.append((step_capture.can_use_live_rng(), step_capture.live_rng_slot()))
            return x * 2.0

        cap_ex = step_capture.StepCapture(exact_step, record=False, exact_random=True)
        try:
            x = jt.ones((4,), dtype="float32").sync()
            _ = cap_ex(x)
            _ = cap_ex(x)
            self.assertEqual(exact_seen[-1], (False, None))
        finally:
            cap_ex.invalidate()

@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
@_test_preserve_policy(jt, "keep_graph", "auto_graph_replay", "auto_flush_ops",
                       "auto_flush_bytes")
class TestStepCaptureCuda(TestStepCapture):

    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1
        super().setUp()

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def test_cuda_indexed_write_with_live_physical_windows(self):
        with jt.no_grad():
            x = jt.zeros((4, 8), dtype="float32").sync()
            first = x._physical_storage_window()
            second = x._physical_storage_window()
            row = jt.full((1, 8), 7.0, dtype="float32").sync()
            index = jt.array([2]).int64().sync()
            saved = first._saved_storage_version()[2]
            version = first._autograd_version()
            with jt.flag_scope(keep_graph=1):
                self.assertFalse(x._try_indexed_storage_write(row, [index], [0]))
            # An overlapping source is never safe, even with matching versions.
            all_rows = jt.arange(4).int64().sync()
            self.assertFalse(x._try_indexed_storage_write(x, [all_rows], [0]))
            self.assertEqual(first._saved_storage_version()[2], saved)
            self.assertEqual(first._autograd_version(), version)
            self.assertTrue(x._try_indexed_storage_write(row, [index], [0]))
            # Both version counters must advance immediately before any host readback.
            for window in (first, second):
                self.assertEqual(window._saved_storage_version()[2], saved + 1)
                self.assertEqual(window._autograd_version(), version + 1)

            # Repeated async writes through live physical windows must keep working
            # and advance both versions again before readback.
            row2 = jt.full((1, 8), 11.0, dtype="float32").sync()
            index2 = jt.array([1]).int64().sync()
            self.assertTrue(x._try_indexed_storage_write(row2, [index2], [0]))
            for window in (first, second):
                self.assertEqual(window._saved_storage_version()[2], saved + 2)
                self.assertEqual(window._autograd_version(), version + 2)

            # A non-physical shared sibling must be rejected without bumping versions.
            with jt.flag_scope(eager_storage_views=1):
                sibling = x[:2]
                self.assertFalse(x._try_indexed_storage_write(row, [index], [0]))
                self.assertEqual(first._saved_storage_version()[2], saved + 2)
                self.assertEqual(first._autograd_version(), version + 2)
                del sibling

            # With eager_storage_views=0, create and sync RHS *before* constructing
            # perm so weak-sync does not materialize perm prematurely. Test both
            # genuinely pending and materialized perm cases separately.
            col = jt.full((1, 4), 3.0, dtype="float32").sync()
            with jt.flag_scope(eager_storage_views=0):
                perm = x._storage_permute((1, 0))
                self.assertFalse(perm.is_finished)
                self.assertFalse(perm._try_indexed_storage_write(col, [index], [0]))
                self.assertFalse(x._try_indexed_storage_write(row, [index], [0]))
                self.assertEqual(first._saved_storage_version()[2], saved + 2)
                self.assertEqual(first._autograd_version(), version + 2)
                perm.sync()
                self.assertTrue(perm.is_finished)
                self.assertFalse(perm._try_indexed_storage_write(col, [index], [0]))
                self.assertFalse(x._try_indexed_storage_write(row, [index], [0]))
                self.assertEqual(first._saved_storage_version()[2], saved + 2)
                self.assertEqual(first._autograd_version(), version + 2)
                del perm

            del x
            expected = np.zeros((4, 8), dtype=np.float32)
            expected[1] = 11.0
            expected[2] = 7.0
            for window in (first, second):
                np.testing.assert_array_equal(window.numpy(), expected.ravel())
                self.assertEqual(window._saved_storage_version()[2], saved + 2)
                self.assertEqual(window._autograd_version(), version + 2)

    def test_cuda_output_snapshots_survive_replay_and_invalidation(self):
        with jt.no_grad():
            captured = jt.capture_step(lambda value: value * 2 + 1)
            feeds = [jt.array(np.arange(16, dtype=np.float32) + i) for i in range(10)]
            jt.sync(feeds, False, False)
            results = [captured(feed) for feed in feeds]
            self.assertGreater(captured.stats["graph"], 0)
            captured.invalidate()
            for i, value in enumerate(results):
                self.assertFalse(value.requires_grad)
                np.testing.assert_array_equal(value.numpy(), 2 * (np.arange(16) + i) + 1)

    def test_cuda_wide_sort_softmax_scan_preserve_each_replayed_output(self):
        def step(values):
            indices, ordered = jt.argsort(values, dim=-1, stable=True)
            return indices, jt.cumsum(jt.nn.softmax(ordered, dim=-1), dim=-1)

        rng = np.random.default_rng(415)
        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
            feeds = [jt.array(rng.normal(0, 3, (2, 65537)).astype(np.float16).astype(np.float32))
                     for _ in range(8)]
            jt.sync(feeds, False, False)
            expected = []
            for feed in feeds:
                values = step(feed)
                jt.sync(values, True, False)
                expected.append(tuple(value.numpy().copy() for value in values))

            graph_count = jt.core.graph_launch_count()
            captured = jt.capture_step(step)
            try:
                actual = [captured(feed) for feed in feeds]
                jt.sync_all(True)
                self.assertGreater(jt.core.graph_launch_count(), graph_count)
                self.assertGreater(captured.stats["graph"], 0)
            finally:
                captured.invalidate()
            for (indices, prefix), (want_indices, want_prefix) in zip(actual, expected, strict=True):
                self.assertEqual(prefix.location(), "device")
                np.testing.assert_array_equal(indices.numpy(), want_indices)
                np.testing.assert_allclose(prefix.numpy(), want_prefix, rtol=2e-6, atol=8e-7)

    def test_cuda_single_input_fallback_restores_no_grad_on_staging_failure(self):
        # Force the Python replay path, including its single-input staging
        # branch, even after the native fast replay has been constructed.
        with jt.enable_grad():
            feed = jt.array([2., 3.]).stop_grad()
            feed.sync()
            runner = jt.capture_step(lambda x: x * 2)
            stage_inputs = jt.core._try_stage_cuda_step_inputs
            try:
                with jt.no_grad():
                    for _ in range(6):
                        runner(feed).sync()
                self.assertGreater(runner.stats['graph'], 0, runner.graph_refused)

                def fail_staging(targets, sources, resolve_pending):
                    self.assertTrue(jt.flags.no_grad)
                    self.assertEqual(len(sources), 1)
                    self.assertIs(sources[0], feed)
                    raise ValueError('staging failed')

                jt.core._try_stage_cuda_step_inputs = fail_staging
                keep = jt.flags.keep_graph
                with self.assertRaisesRegex(ValueError, 'staging failed'):
                    runner(feed)
                self.assertFalse(jt.flags.no_grad)
                self.assertEqual(jt.flags.keep_graph, keep)
                jt.core._try_stage_cuda_step_inputs = stage_inputs
                np.testing.assert_array_equal(runner(feed).numpy(), [4., 6.])
            finally:
                jt.core._try_stage_cuda_step_inputs = stage_inputs
                runner.invalidate()

    def test_cuda_input_staging_checks_aliases_before_copying(self):
        with jt.no_grad():
            first = jt.array(np.arange(8, dtype=np.float32))
            second = jt.array(np.arange(8, dtype=np.float32) + 10)
            source = jt.array(np.arange(8, dtype=np.float32) + 20)
            jt.sync([first, second, source], False, False)
            self.assertFalse(jt.core._try_stage_cuda_step_inputs([first, second], [source, first]))
            np.testing.assert_array_equal(first.numpy(), np.arange(8))
            np.testing.assert_array_equal(second.numpy(), np.arange(8) + 10)
            self.assertTrue(jt.core._try_stage_cuda_step_inputs([second], [source]))
            np.testing.assert_array_equal(second.numpy(), np.arange(8) + 20)

    def test_cuda_training_replay_stages_inputs_with_prologue(self):
        weights = jt.array([1., 2.]).start_grad()
        prologue_calls = []
        staged = []
        stage_inputs = jt.core._try_stage_cuda_step_inputs

        def observe_staging(*args):
            result = stage_inputs(*args)
            if result:
                staged.append(len(prologue_calls))
            return result

        def step(left, right):
            step_capture.on_replay(lambda: prologue_calls.append(True))
            loss = (weights * left + right).sum()
            weights.update(weights - jt.grad(loss, weights) * .125)
            return loss.detach()

        feeds = [(jt.array([float(index), 2.]).stop_grad(),
                  jt.array([3., float(index)]).stop_grad()) for index in range(1, 9)]
        jt.sync([value for pair in feeds for value in pair], False, False)
        runner = jt.capture_step(step)
        expected_weights = np.array([1., 2.], dtype=np.float32)
        try:
            jt.core._try_stage_cuda_step_inputs = observe_staging
            for index, (left, right) in enumerate(feeds, 1):
                inputs = np.array([float(index), 2.], dtype=np.float32)
                output = runner(left, right)
                self.assertAlmostEqual(output.item(), (expected_weights * inputs).sum() + 3 + index)
                expected_weights -= inputs * .125
            self.assertGreater(runner.stats['graph'], 0)
            self.assertEqual(len(staged), runner.stats['graph'])
            self.assertTrue(all(call > 0 for call in staged))
            np.testing.assert_array_equal(weights.numpy(), expected_weights)
        finally:
            jt.core._try_stage_cuda_step_inputs = stage_inputs
            runner.invalidate()

    def test_cuda_input_staging_materializes_only_independent_sources(self):
        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, auto_flush_ops=0,
                                         async_flush_ops=0, backend_fallback="error"):
            data = np.arange(8, dtype=np.float32)
            first, second, seed = (jt.array(data + i) for i in (0, 10, 20))
            jt.sync([first, second, seed], False, False)
            pending = seed + 2, seed + 4
            self.assertTrue(all(not value.is_finished for value in pending))
            self.assertFalse(jt.core._try_stage_cuda_step_inputs([first, second], pending))
            depends_on_first = first + 1
            self.assertFalse(jt.core._try_stage_cuda_step_inputs(
                [first, second], [pending[0], depends_on_first], True))
            self.assertFalse(depends_on_first.is_finished)
            np.testing.assert_array_equal(depends_on_first.numpy(), data + 1)
            self.assertTrue(jt.core._try_stage_cuda_step_inputs([first, second], pending, True))
            self.assertEqual(first.location(), "device")
            self.assertEqual(second.location(), "device")
            np.testing.assert_array_equal(first.numpy(), data + 22)
            np.testing.assert_array_equal(second.numpy(), data + 24)

    def test_two_fast_path_sums_survive_a_replay(self):
        rs = np.random.RandomState(5)
        w = jt.array(rs.randn(256, 128).astype("float32"))
        w.sync()

        def step(x):
            return [((x * w) ** 2).sum() + ((x + w) ** 2).sum()]
        self._replay_matches(step, [jt.array(rs.randn(256, 128).astype("float32"))
                                    for _ in range(5)])

    def test_more_transposes_than_the_plan_cache_still_record(self):
        # A step whose cuTT working set exceeds the plan cache used to evict
        # inside the recording -- a stream sync, which a recording cannot
        # contain -- and silently gave up on the device graph for good.
        cutt = getattr(jt.compile_extern, "cutt", None)
        if cutt is None or not hasattr(cutt, "cutt_set_plan_cache_size"):
            self.skipTest("cuTT plan cache accessors not built")
        rs = np.random.RandomState(7)
        shapes = [(2, 2, 2, m) for m in (3, 5, 6, 7, 9, 10, 11, 12)]
        xs = [jt.array(rs.randn(*sh).astype("float32")) for sh in shapes]
        w = jt.array(np.ones((1,), "float32"))
        jt.sync(xs + [w])

        def step(w):
            e = 0
            for x in xs:
                e = e + ((x * w[0]).permute(3, 0, 1, 2) ** 2).sum()
            return [e, jt.grad(e, w)]
        expect = [v.numpy() for v in step(w)]
        cutt.cutt_set_plan_cache_size(4)
        self.addCleanup(cutt.cutt_set_plan_cache_size, 4096)
        captured = jt.capture_step(step)
        for _ in range(12):
            got = [v.numpy() for v in captured(w)]
            for g, e in zip(got, expect):
                np.testing.assert_allclose(g, e, rtol=1e-5)
        self.assertIsNone(captured.graph_refused)
        self.assertGreater(captured.stats["graph"], 0)
        before = cutt.cutt_plan_build_count()
        for _ in range(3):
            captured(w)[0].sync()
        self.assertEqual(cutt.cutt_plan_build_count(), before)

    def test_random_draws_differ_on_every_launch(self):
        # The device generator's offset is baked into a recorded launch; a
        # captured step draws through Philox with a position the replay
        # advances, so a device graph draws anew as well.
        def step(x):
            return [x + jt.random(x.shape, "float32", "normal")]
        captured = jt.capture_step(step)
        x = jt.zeros((256,))
        draws = [captured(x)[0].numpy() for _ in range(8)]
        self.assertIsNone(captured._graph_refused)
        self.assertGreater(captured.stats["graph"], 0)
        for a, b in zip(draws, draws[1:]):
            self.assertFalse(np.allclose(a, b))
        allofit = np.concatenate(draws)
        self.assertLess(abs(allofit.mean()), 0.15)
        self.assertLess(abs(allofit.std() - 1), 0.15)

    def test_captured_uniform_draws_are_uniform(self):
        def step(x):
            return [x + jt.random(x.shape)]
        captured = jt.capture_step(step)
        x = jt.zeros((100003,))       # not a multiple of the four a thread fills
        draws = [captured(x)[0].numpy() for _ in range(4)]
        self.assertGreater(captured.stats["replayed"], 0)
        d = draws[-1]
        self.assertTrue(((d >= 0) & (d < 1)).all())
        self.assertLess(abs(d.mean() - 0.5), 0.01)
        self.assertLess(abs(d.var() - 1 / 12), 0.005)
        self.assertFalse(np.allclose(draws[-1], draws[-2]))

    def test_a_dropout_keep_mask_is_the_draw_compared(self):
        # Drawn and compared in one kernel, and the same bits as the uniform
        # draw of the same slot compared afterwards.
        def step(x):
            keep = step_capture.random_keep(tuple(x.shape), 0.3)
            if keep is None:        # the first call runs as written
                keep = jt.random(x.shape) > 0.3
                return [keep, keep]
            step_capture._ACTIVE.random.draws -= 1      # the same slot again
            return [keep, jt.random(x.shape) > 0.3]
        captured = jt.capture_step(step)
        x = jt.zeros((1000,))
        masks = []
        for _ in range(5):
            keep, draw = (t.numpy() for t in captured(x))
            np.testing.assert_array_equal(keep, draw)
            masks.append(keep)
        self.assertGreater(captured.stats["replayed"], 0)
        self.assertFalse((masks[-1] == masks[-2]).all())
        self.assertTrue(0.6 < masks[-1].mean() < 0.8)

    def test_multiple_same_shape_draws_have_distinct_slots_and_keep_thresholds(self):
        def step(x):
            a, b = jt.random(x.shape), jt.random(x.shape)
            low = step_capture.random_keep(tuple(x.shape), .2)
            high = step_capture.random_keep(tuple(x.shape), .8)
            if low is None:
                low, high = jt.random(x.shape) > .2, jt.random(x.shape) > .8
            return [a, b, low, high]
        captured = jt.capture_step(step)
        x = jt.zeros((4099,))
        x.sync()
        try:
            for index in range(7):
                a, b, low, high = [value.numpy() for value in captured(x)]
                self.assertLess(abs(np.corrcoef(a, b)[0, 1]), .1)
                self.assertTrue(.75 < low.mean() < .85)
                self.assertTrue(.15 < high.mean() < .25)
            self.assertGreater(captured.stats['graph'], 0, captured._graph_refused)
        finally:
            captured.invalidate()

    def test_dropout_differentiates_through_its_captured_mask(self):
        w = jt.ones((4096,))
        w.sync()

        def step(x):
            y = jt.nn.dropout(x * w, 0.25, is_train=True)
            return [y, jt.grad(y.sum(), w)]
        captured = jt.capture_step(step)
        x = jt.ones((4096,))
        outs = [[t.numpy() for t in captured(x)] for _ in range(5)]
        self.assertGreater(captured.stats["replayed"], 0)
        for y, g in outs:
            np.testing.assert_allclose(y, g, rtol=1e-6)
            self.assertTrue(set(np.unique(y)) <= {0.0, np.float32(1 / 0.75)})
        self.assertFalse((outs[-1][0] == outs[-2][0]).all())

    def test_the_step_is_recorded(self):
        eager, captured = self._twins()
        cap = self._check(eager, captured, _feeds(10))
        self.assertIsNone(cap._graph_refused)
        self.assertGreater(cap.stats["graph"], 0)

    def test_batched_write_back_waits_for_the_next_step(self):
        # Two independently updated parameters exercise the batched write.
        # Capture must commit once even when every new op is flushed.
        with jt.flag_scope(auto_flush_ops=1, auto_flush_bytes=0):
            eager, captured = self._twins()
            feeds = _feeds()
            cap = self._check(eager, captured, feeds)
            self.assertIsNone(cap.refused)
            self.assertEqual(cap.stats["captured"], 1)
            self.assertEqual(cap.stats["replayed"], len(feeds) - 2)
            self.assertEqual(jt.flags.auto_flush_ops, 1)

    def test_capturing_runs_the_step_once(self):
        # CUDA launches what is pending every `auto_flush_ops` operators. In a
        # capture, each piece launched early was freed after its last use and
        # computed again when the whole step ran: a Qwen3 training step ran
        # its forward two and a half times to be captured.
        jt.flags.auto_flush_ops = 1
        jt.flags.auto_flush_bytes = 0
        rs = np.random.RandomState(6)
        w = jt.array((rs.randn(256, 256) / 16).astype("float32"))
        w.sync()

        def step(x):
            h = x
            for _ in range(12):
                h = jt.matmul(h, w)
            return [h.sum()]
        feeds = [jt.array(rs.randn(256, 256).astype("float32")) for _ in range(4)]
        jt.sync(feeds)
        allocated = step_capture._core.device_memory_allocated_total
        captured = jt.capture_step(step)
        captured(feeds[0])
        before = allocated(0)
        captured(feeds[1])[0].sync()
        capturing = allocated(0) - before
        before = allocated(0)
        captured(feeds[2])[0].sync()
        replaying = allocated(0) - before
        self.assertEqual(captured.stats["captured"], 1)
        self.assertLess(capturing, 1.5 * replaying)
        self._replay_matches(step, feeds)

    def test_a_shared_buffer_goes_after_its_last_use(self):
        # A `jt.Function` input and the tape that passes it on share one
        # buffer, neither a view of the other; a kept graph freed such a pair
        # never, and a captured training step held every Function input and
        # its embedding gradient -- 1.2 GB on a four-layer Qwen3.
        class Scale(jt.Function):
            def execute(self, x):
                return x * 3

            def grad(self, g):
                return g * 3
        rs = np.random.RandomState(7)
        w = jt.array(rs.randn(512, 512).astype("float32"))
        w.sync()

        def step(x):
            return [Scale.apply(x * w).sum()]
        feeds = [jt.array(rs.randn(512, 512).astype("float32")) for _ in range(5)]
        jt.sync(feeds)
        used = step_capture._core.device_memory_used
        jt.gc()
        before = used(0)
        # A recording holds its working set, as PyTorch's graph pools do; the
        # executor's replays are what free as they go.
        captured = jt.capture_step(step, record=False)
        for x in feeds:
            np.testing.assert_allclose(captured(x)[0].numpy(), step(x)[0].numpy(),
                                       rtol=1e-5)
        self.assertEqual(captured.stats["captured"], 1)
        self.assertGreater(captured.stats["replayed"], 0)
        jt.gc()
        # The capture keeps its private copy of the input, 1 MB, and a
        # scalar; the product, another 1 MB, goes after its last use.
        self.assertLess(used(0) - before, 1.5 * 512 * 512 * 4)

    def test_memory_a_recording_uses_is_not_handed_out(self):
        # A recording keeps its buffers' addresses, so what it freed and
        # reused must stay out of the pool while it lives -- without holding
        # every intermediate apart, which made it cost the sum of them.
        rs = np.random.RandomState(8)
        w = jt.array((rs.randn(256, 256) / 16).astype("float32"))
        w.sync()

        def step(x):
            h = x
            for _ in range(6):
                h = jt.matmul(h, w).tanh()
            return [h.sum(1)]
        feeds = [jt.array(rs.randn(256, 256).astype("float32")) for _ in range(10)]
        jt.sync(feeds)
        captured = jt.capture_step(step)
        outside = []
        for i, x in enumerate(feeds):
            want = step(x)[0].numpy()
            got = captured(x)[0].numpy()
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
            if captured.stats["graph"]:
                # Buffers of the intermediates' size, made between launches.
                made = [jt.full((256, 256), float(i)) for _ in range(6)]
                jt.sync(made)
                outside += [(float(i), v) for v in made]
        self.assertGreater(captured.stats["graph"], 1)
        for value, v in outside:
            np.testing.assert_array_equal(v.numpy(), np.full((256, 256), value, "float32"))



@unittest.skipIf(
    not (_test_capability.check_accelerator("cuda", backend=jt).enabled
         or _test_capability.check_accelerator("acl", backend=jt).enabled),
    "no usable accelerator in this build",
)
@_test_preserve_policy(jt, "keep_graph", "auto_graph_replay", "auto_flush_ops",
                       "auto_flush_bytes")
class TestStepCaptureDirectInputVariants(unittest.TestCase):

    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1
        if not step_capture._core.graph_capture_supported():
            jt.flags.use_cuda = self._use_cuda
            self.skipTest("device graph capture unsupported")

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def test_direct_input_variants_rotating_pool_and_safety(self):
        # Rotating pool of >= 1 MiB inputs records up to 4 zero-copy direct-input
        # graph variants, observes in-place input mutations, preserves outputs
        # with and without cudagraph_mark_step_begin, safely misses on
        # non-contiguous/shape/dtype-changed inputs, and releases cleanly.
        mark = getattr(step_capture._core, "_step_cudagraph_mark_step_begin", None)
        rs = np.random.RandomState(42)
        shape = (512, 512)
        pool = [jt.array(rs.randn(*shape).astype("float32")) for _ in range(4)]
        jt.sync(pool)

        def step(x):
            return jt.nn.relu(x * 2.0 + 1.0)

        with jt.no_grad():
            refs = [step(x).numpy().copy() for x in pool]
            captured = jt.capture_step(step)
            for i in range(14):
                if mark is not None:
                    mark()
                got = captured(pool[i % 4])
                jt.sync_all(True)
            self.assertEqual(len(captured._direct_variants), 4)
            self.assertFalse(captured._direct_disabled)
            # Exact numerical parity on every rotating slot via direct variant hit.
            for k, x in enumerate(pool):
                if mark is not None:
                    mark()
                hit = step_capture._core._try_fast_cuda_step_replay_any(
                    captured._direct_variant_capsules, (x,), None)
                self.assertIsNotNone(hit)
                np.testing.assert_allclose(hit.numpy(), refs[k], rtol=1e-5, atol=1e-5)

            # In-place mutation of a pool tensor is observed immediately.
            pool[0].assign(pool[0] + 3.0)
            pool[0].sync()
            want_mut = step(pool[0]).numpy().copy()
            if mark is not None:
                mark()
            got_mut = captured(pool[0])
            np.testing.assert_allclose(got_mut.numpy(), want_mut, rtol=1e-5, atol=1e-5)

            # Same-epoch CoW safety across two calls on the same input.
            if mark is not None:
                mark()
            out_a = captured(pool[1])
            snap_a = out_a.numpy().copy()
            pool[1].assign(pool[1] - 5.0)
            pool[1].sync()
            out_b = captured(pool[1])
            np.testing.assert_allclose(out_a.numpy(), snap_a, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(
                out_b.numpy(), step(pool[1]).numpy(), rtol=1e-5, atol=1e-5)

            # Non-contiguous view of the same storage must miss direct variants.
            x_t = pool[2].transpose(0, 1)
            self.assertFalse(x_t._storage_is_contiguous())
            self.assertIsNone(step_capture._core._try_fast_cuda_step_replay_any(
                captured._direct_variant_capsules, (x_t,), None))
            if mark is not None:
                mark()
            got_t = captured(x_t)
            np.testing.assert_allclose(
                got_t.numpy(), step(x_t).numpy(), rtol=1e-5, atol=1e-5)

            # Shape and dtype changes must miss populated direct variants and re-capture cleanly.
            x_dtype_miss = jt.array(rs.randn(512, 512).astype("float16")).sync()
            self.assertIsNone(step_capture._core._try_fast_cuda_step_replay_any(
                captured._direct_variant_capsules, (x_dtype_miss,), None))
            x_shape = jt.array(rs.randn(256, 512).astype("float32")).sync()
            self.assertIsNone(step_capture._core._try_fast_cuda_step_replay_any(
                captured._direct_variant_capsules, (x_shape,), None))
            got_shape = captured(x_shape)
            np.testing.assert_allclose(
                got_shape.numpy(), step(x_shape).numpy(), rtol=1e-5, atol=1e-5)

            x_f16 = jt.array(rs.randn(256, 512).astype("float16")).sync()
            got_f16 = captured(x_f16)
            np.testing.assert_allclose(
                got_f16.float32().numpy(), step(x_f16).float32().numpy(), rtol=1e-2, atol=1e-2)
            captured.invalidate()

            # Pure native jittor.Var CoW safety (without cudagraph_mark_step_begin)
            # on a fresh StepCapture with active direct variants, plus invalidate().
            cap_native = jt.capture_step(step)
            for i in range(10):
                _ = cap_native(pool[i % 2])
                jt.sync_all(True)
            self.assertEqual(len(cap_native._direct_variants), 2)
            out_native_a = cap_native(pool[0])
            jt.sync_all(True)
            snap_native_a = out_native_a.numpy().copy()
            pool[0].assign(pool[0] * 0.5)
            pool[0].sync()
            out_native_b = cap_native(pool[0])
            jt.sync_all(True)
            np.testing.assert_allclose(out_native_a.numpy(), snap_native_a, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(
                out_native_b.numpy(), step(pool[0]).numpy(), rtol=1e-5, atol=1e-5)
            cap_native.invalidate()
            self.assertEqual(len(cap_native._direct_variants), 0)
            self.assertEqual(len(cap_native._direct_variant_capsules), 0)
            jt.gc()

    def test_direct_input_variants_structured_dict_reshaped_output_and_slice_pinning(self):
        # 1. Structured dict output containing multi-element tensors must not raise
        #    during template matching (`_same_output_template`).
        # 2. Non-direct reshaped/view outputs must safely refuse direct variants
        #    (no dangling copied-source pointer across allocator reuse).
        # 3. Passing a contiguous slice of a larger closure tensor must keep the
        #    larger closure tensor pinned & guarded in `graph_bind_leaves`.
        rs = np.random.RandomState(47)
        pool = [jt.array(rs.randn(512, 512).astype("float32")).sync() for _ in range(2)]

        def dict_step(x):
            return {"logits": jt.nn.relu(x * 1.5 + 0.25)}

        with jt.no_grad():
            cap_dict = jt.capture_step(dict_step)
            for i in range(10):
                out = cap_dict(pool[i % 2])
                jt.sync_all(True)
                np.testing.assert_allclose(
                    out["logits"].numpy(),
                    np.maximum(pool[i % 2].numpy() * 1.5 + 0.25, 0.0),
                    rtol=1e-5, atol=1e-5,
                )
            self.assertEqual(len(cap_dict._direct_variants), 2)
            cap_dict.invalidate()

        def aliased_out_step(x):
            # Two distinct Vars aliasing the same buffer (`y` and `y.reshape(-1)`)
            # cannot both own zero-copy direct output ptrs.
            y = x * 2.0 + 1.0
            return (y, y.reshape(-1))

        with jt.no_grad():
            cap_r = jt.capture_step(aliased_out_step)
            for i in range(10):
                got_a, got_b = cap_r(pool[i % 2])
                jt.sync_all(True)
                _junk = [jt.full((512, 512), float(i + 7), dtype="float32").sync() for _ in range(2)]
                del _junk
                expected = pool[i % 2].numpy() * 2.0 + 1.0
                np.testing.assert_allclose(got_a.numpy(), expected, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(got_b.numpy(), expected.reshape(-1), rtol=1e-5, atol=1e-5)
            # Non-direct output must refuse direct variants cleanly instead of copying.
            self.assertEqual(len(cap_r._direct_variants), 0)
            self.assertTrue(cap_r._direct_disabled)
            cap_r.invalidate()

        # 3a. When a caller input aliases a closure/parameter leaf (`x = w` or a
        # slice of `big_w`), direct variants must refuse that aliased call so the
        # closure leaf keeps its migration guard in `leaves_by_graph`.
        big_np = rs.randn(1024, 512).astype("float32")
        big_w = jt.array(big_np).stop_grad().sync()
        other_in = jt.array(rs.randn(512, 512).astype("float32")).stop_grad().sync()
        slice_in = big_w[:512]
        tail_ref = big_np[512:].copy()

        def closure_step(x):
            return x + big_w[512:]

        with jt.no_grad():
            cap_s = jt.capture_step(closure_step)
            inputs_seq = [slice_in, other_in]
            for i in range(10):
                inp = inputs_seq[i % 2]
                got = cap_s(inp)
                jt.sync_all(True)
                np.testing.assert_allclose(
                    got.numpy(), inp.numpy() + tail_ref, rtol=1e-5, atol=1e-5)
            # Non-aliased `other_in` gets a direct variant; aliased `slice_in` does NOT.
            self.assertEqual(len(cap_s._direct_variants), 1)
            self.assertIsNotNone(step_capture._core._try_fast_cuda_step_replay_any(
                cap_s._direct_variant_capsules, (other_in,), None))
            self.assertIsNone(step_capture._core._try_fast_cuda_step_replay_any(
                cap_s._direct_variant_capsules, (slice_in,), None))
            cap_s.invalidate()

        # 3b. Exact identity `x = w` aliasing a closure tensor must also be refused.
        w_exact = jt.array(rs.randn(512, 512).astype("float32")).stop_grad().sync()
        other_exact = jt.array(rs.randn(512, 512).astype("float32")).stop_grad().sync()

        def exact_closure_step(x):
            return x + w_exact

        with jt.no_grad():
            cap_ex = jt.capture_step(exact_closure_step)
            for i in range(10):
                inp = [w_exact, other_exact][i % 2]
                got = cap_ex(inp)
                jt.sync_all(True)
                np.testing.assert_allclose(
                    got.numpy(), inp.numpy() + w_exact.numpy(), rtol=1e-5, atol=1e-5)
            self.assertEqual(len(cap_ex._direct_variants), 1)
            self.assertIsNotNone(step_capture._core._try_fast_cuda_step_replay_any(
                cap_ex._direct_variant_capsules, (other_exact,), None))
            self.assertIsNone(step_capture._core._try_fast_cuda_step_replay_any(
                cap_ex._direct_variant_capsules, (w_exact,), None))
            cap_ex.invalidate()
        jt.gc()

    def test_direct_input_variants_reentrant_invalidate_requires_grad_and_multithread(self):
        # 1. Reentrant `invalidate()` from a Python guard callback inside direct
        #    replay must NOT deadlock (deferred release after in-flight finishes).
        # 2. Default `jt.capture_step()` (`guard_external_backward=False`) must
        #    miss direct replay when called with `requires_grad=True` outside no_grad.
        # 3. Module mode switch + sequential & concurrent multi-thread safety +
        #    caller-input & view non-pinning.
        import gc
        import threading
        import weakref

        rs = np.random.RandomState(45)
        pool = [jt.array(rs.randn(512, 512).astype("float32")).sync() for _ in range(2)]

        # 1. Reentrant invalidate from guard callback on BOTH mismatching and
        #    matching guard return values, with structured dict outputs and pool[1]
        #    (2nd variant slot) -> zero deadlock, retired variant never launches,
        #    and structured dict output is preserved (never raw list).
        for return_val in (1, 0):
            guard_state = {"trigger": False, "fired": False, "calls": 0}
            cap_re = None

            def guarded_step(x):
                def read_guard():
                    guard_state["calls"] += 1
                    if guard_state["trigger"] and not guard_state["fired"]:
                        guard_state["fired"] = True
                        cap_re.invalidate()
                        return return_val
                    return 0
                step_capture.guard(read_guard)
                return {"out": jt.nn.relu(x * 2.0 + 1.0)}

            with jt.no_grad():
                cap_re = jt.capture_step(guarded_step)
                for i in range(10):
                    res = cap_re(pool[i % 2])
                    jt.sync_all(True)
                    self.assertIsInstance(res, dict)
                self.assertEqual(len(cap_re._direct_variants), 2)
                # Verify v0 misses on mem_ptr BEFORE invoking read_guard(): a
                # normal hit on pool[1] (the 2nd variant) calls read_guard once.
                calls_normal = guard_state["calls"]
                res_normal = cap_re(pool[1])
                jt.sync_all(True)
                self.assertIsInstance(res_normal, dict)
                self.assertEqual(guard_state["calls"], calls_normal + 1)
                calls_before = guard_state["calls"]
                graph_before = cap_re.stats["graph"]
                guard_state["trigger"] = True
                # Now trigger reentrant invalidate inside v1's guard: v0 still
                # skips read_guard (+0), v1 fires read_guard (+1) and retires,
                # and fallback eager execution calls step_capture.guard (+1)
                # without launching the retired graph.
                got_after = cap_re(pool[1])
                jt.sync_all(True)
                self.assertTrue(guard_state["fired"])
                self.assertEqual(guard_state["calls"], calls_before + 2)
                self.assertEqual(cap_re.stats["graph"], graph_before)
                self.assertEqual(len(cap_re._direct_variants), 0)
                self.assertIsInstance(got_after, dict)
                np.testing.assert_allclose(
                    got_after["out"].numpy(), np.maximum(pool[1].numpy() * 2.0 + 1.0, 0.0),
                    rtol=1e-5, atol=1e-5,
                )
                cap_re.invalidate()

        # 2. Direct replay misses when an input has requires_grad=True outside no_grad,
        #    even on the exact same memory address and with guard_external_backward=False.
        def simple_step(x):
            return jt.nn.relu(x * 2.0 + 1.0)

        cap_grad = jt.capture_step(simple_step)
        sg_pool = [jt.array(rs.randn(512, 512).astype("float32")).stop_grad().sync() for _ in range(2)]
        for i in range(10):
            _ = cap_grad(sg_pool[i % 2])
            jt.sync_all(True)
        self.assertEqual(len(cap_grad._direct_variants), 2)
        # Same pointer with requires_grad=True outside no_grad must miss direct replay.
        sg_pool[0].start_grad()
        self.assertTrue(sg_pool[0].requires_grad)
        self.assertIsNone(step_capture._core._try_fast_cuda_step_replay_any(
            cap_grad._direct_variant_capsules, (sg_pool[0],), None))
        cap_grad.invalidate()

        # 2b. Rejected speculative direct-variant trace rolls back state mutations.
        side_state = jt.zeros((4,), dtype="float32").sync()
        mutate_on_trace = {"arm": False}

        def maybe_stateful_step(x):
            if mutate_on_trace["arm"]:
                side_state.assign(side_state + 1.0)
            return jt.nn.relu(x * 2.0 + 1.0)

        with jt.no_grad():
            cap_rb = jt.capture_step(maybe_stateful_step)
            # Alternate pool[0]/pool[1] so neither is folded as a constant input,
            # stopping right after hit 1 on pool[0] (before hit 2 triggers recording).
            key0 = (int(pool[0]._mem_ptr_now),)
            for i in range(10):
                _ = cap_rb(pool[i % 2])
                jt.sync_all(True)
                if cap_rb._direct_ptr_hits.get(key0, 0) == 1:
                    break
            self.assertEqual(cap_rb._direct_ptr_hits.get(key0, 0), 1)
            self.assertEqual(len(cap_rb._direct_variants), 0)
            # Arm side_state mutation so hit 2's speculative direct-variant trace
            # records state_records, rejects, and rolls back side_state to 0.
            mutate_on_trace["arm"] = True
            got_rb = cap_rb(pool[0])
            jt.sync_all(True)
            self.assertTrue(cap_rb._direct_disabled)
            self.assertEqual(len(cap_rb._direct_variants), 0)
            np.testing.assert_array_equal(side_state.numpy(), np.zeros((4,), dtype="float32"))
            np.testing.assert_allclose(
                got_rb.numpy(), np.maximum(pool[0].numpy() * 2.0 + 1.0, 0.0),
                rtol=1e-5, atol=1e-5,
            )
            cap_rb.invalidate()

        # 3. Mode switch + 3-thread concurrent multi-op barrier safety (shared pool).
        class ModeNet(jt.nn.Module):
            def execute(self, x):
                if self.is_train:
                    return x * 2.0
                # Multi-op chain allocates intermediate scratch buffers in `self._pool`.
                return jt.nn.relu((x * 3.0 + 1.0) * 0.5 - 0.25)

        def eval_ref(arr):
            return np.maximum((arr * 3.0 + 1.0) * 0.5 - 0.25, 0.0)

        net = ModeNet()
        net.eval()
        dev_id = jt.core.current_device() if hasattr(jt.core, "current_device") else 0

        with jt.no_grad():
            captured = jt.capture_step(net)
            for i in range(10):
                got = captured(pool[i % 2])
                jt.sync_all(True)
                np.testing.assert_allclose(
                    got.numpy(), eval_ref(pool[i % 2].numpy()), rtol=1e-5, atol=1e-5)
            self.assertGreater(len(captured._direct_variants), 0)
            net.train()
            for _ in range(3):
                got_tr = captured(pool[0])
                jt.sync_all(True)
                np.testing.assert_allclose(got_tr.numpy(), pool[0].numpy() * 2.0, rtol=1e-5)
            net.eval()
            for i in range(10):
                _ = captured(pool[i % 2])
                jt.sync_all(True)
            self.assertGreater(len(captured._direct_variants), 0)

            barrier = threading.Barrier(3)
            conc_errors = []

            def worker_concurrent(slot):
                try:
                    jt.flags.use_cuda = 1
                    if hasattr(jt.core, "set_current_device"):
                        jt.core.set_current_device(dev_id)
                    elif hasattr(jt, "set_device"):
                        jt.set_device(dev_id)
                    with jt.no_grad():
                        barrier.wait(timeout=10)
                        for _ in range(4):
                            out_w = captured(pool[slot])
                            jt.sync_all(True)
                            np.testing.assert_allclose(
                                out_w.numpy(), eval_ref(pool[slot].numpy()),
                                rtol=1e-5, atol=1e-5)
                except BaseException as exc:
                    conc_errors.append(exc)

            threads = [
                threading.Thread(target=worker_concurrent, args=(0,)),
                threading.Thread(target=worker_concurrent, args=(1,)),
            ]
            for th in threads:
                th.start()
            barrier.wait(timeout=10)
            for _ in range(4):
                out_m = captured(pool[1])
                jt.sync_all(True)
                np.testing.assert_allclose(
                    out_m.numpy(), eval_ref(pool[1].numpy()), rtol=1e-5, atol=1e-5)
            for th in threads:
                th.join()
            self.assertEqual(conc_errors, [])
            self.assertTrue(captured._multi_thread)
            self.assertEqual(len(captured._direct_variants), 0)
            captured.invalidate()

        # 4. Caller inputs and their same-allocation transpose views are not pinned.
        def view_step(x):
            return jt.nn.relu(x.transpose(0, 1) * 1.5 + 0.25)

        with jt.no_grad():
            ephemeral = [jt.array(rs.randn(512, 512).astype("float32")).sync() for _ in range(2)]
            wrefs = [weakref.ref(v) for v in ephemeral]
            cap_view = jt.capture_step(view_step)
            for i in range(10):
                _ = cap_view(ephemeral[i % 2])
                jt.sync_all(True)
            self.assertEqual(len(cap_view._direct_variants), 2)
            del ephemeral
            gc.collect()
            self.assertTrue(all(r() is None for r in wrefs))
            cap_view.invalidate()
            jt.gc()

    def test_direct_input_variants_fresh_inputs_cap_and_disable(self):
        # Distinct fresh inputs every call must never accumulate unbounded
        # variants or leak memory; tracking disables after the key cap.
        rs = np.random.RandomState(43)
        shape = (512, 512)

        def step(x):
            return x * 1.5 - 0.25

        with jt.no_grad():
            captured = jt.capture_step(step)
            held = []
            for _ in range(72):
                x = jt.array(rs.randn(*shape).astype("float32"))
                x.sync()
                held.append(x)
                got = captured(x)
                if len(held) in (1, 10, 72):
                    np.testing.assert_allclose(
                        got.numpy(), step(x).numpy(), rtol=1e-5, atol=1e-5)
            self.assertTrue(captured._direct_disabled)
            self.assertEqual(len(captured._direct_variants), 0)
            captured.invalidate()
            del held
            jt.gc()

    def test_direct_input_variants_async_execution_bf16(self):
        # Verify direct-input variants under async_execution=1 with float32 and
        # bfloat16 (when the active accelerator supports bfloat16) match eager.
        mark = getattr(step_capture._core, "_step_cudagraph_mark_step_begin", None)
        rs = np.random.RandomState(44)
        dtypes = ["float32"]
        if getattr(jt.compiler, "has_acl", False):
            from jittor.backends.acl.kernels._soc import soc_name
            if not soc_name().startswith("Ascend310P"):
                dtypes.append("bfloat16")
        elif getattr(jt.compiler, "has_cuda", False):
            archs = getattr(jt.compiler, "cuda_archs", ()) or ()
            if any(int(a) >= 80 for a in archs):
                dtypes.append("bfloat16")
        prev_async = jt.flags.async_execution
        try:
            jt.flags.async_execution = 1
            for dtype in dtypes:
                pool = [jt.array(rs.randn(512, 512).astype("float32")).cast(dtype)
                        for _ in range(3)]
                jt.sync(pool)

                def step(x):
                    return jt.nn.relu(x * 1.25 + 0.5)

                with jt.no_grad():
                    refs = [step(x).float32().numpy().copy() for x in pool]
                    captured = jt.capture_step(step)
                    for i in range(12):
                        if mark is not None:
                            mark()
                        got = captured(pool[i % 3])
                        jt.sync_all(True)
                    self.assertEqual(len(captured._direct_variants), 3)
                    tol = 1e-5 if dtype == "float32" else 2e-2
                    graph_before = captured.stats["graph"]
                    for k, x in enumerate(pool):
                        if mark is not None:
                            mark()
                        got = captured(x)
                        np.testing.assert_allclose(
                            got.float32().numpy(), refs[k], rtol=tol, atol=tol)
                    self.assertEqual(captured.stats["graph"], graph_before + len(pool))
                    captured.invalidate()
                    jt.gc()
        finally:
            jt.flags.async_execution = prev_async


    def test_direct_input_variants_guard_mutation_container_safety_and_lifetime(self):
        # Regressions for:
        # P0-1: guard replacing last Python reference to a nested tensor in a mutable container
        # P1-2: speculative tracing must not mutate caller-owned list/dict containers
        # P1-3: input-capturing guard must not pin caller tensors in variant capsules
        # P2-4: automatic _PolicyStep captures adopt direct-input variants while preserving policy guards
        # P2-5: atomic handoff on construction failure + check_graph=1 native liveness verification
        import gc
        import weakref
        rs = np.random.RandomState(45)

        # (1) P0-1: Guard replaces last reference to nested list tensor during matching direct replay.
        holder = [None]
        replacement = jt.full((512, 512), 7.0, dtype="float32").sync()
        trigger = [False]

        def guard_mutator():
            if trigger[0]:
                # Drop the last Python reference to the original nested tensor inside caller's list!
                holder[0][0] = replacement
                gc.collect()
            return 1

        def list_step(xs):
            step_capture.guard(guard_mutator)
            return xs[0] * 2.0 + 1.0

        with jt.no_grad(), jt.flag_scope(check_graph=1):
            cap_mut = jt.capture_step(list_step)
            box = [jt.full((512, 512), 3.0, dtype="float32").sync()]
            for _ in range(8):
                got = cap_mut(box)
                jt.sync_all(True)
                np.testing.assert_allclose(got.numpy(), np.full((512, 512), 7.0, dtype=np.float32))
            self.assertEqual(len(cap_mut._direct_variants), 1)
            # Trigger container replacement mid-guard on a matching direct-variant call:
            # must NOT UAF/crash, must reject direct replay, and must compute with `replacement`.
            holder[0] = box
            trigger[0] = True
            got_after = cap_mut(box)
            jt.sync_all(True)
            np.testing.assert_allclose(got_after.numpy(), np.full((512, 512), 15.0, dtype=np.float32))
            holder[0] = None
            jt.core.graph_check()
            cap_mut.invalidate()
            jt.core.graph_check()

        # (2) P1-2: Speculative direct tracing must NOT mutate caller-owned list (`xs.pop()`).
        def pop_step(xs):
            v = xs.pop()
            return v + 1.0

        with jt.no_grad():
            cap_pop = jt.capture_step(pop_step)
            a = jt.full((512, 512), 2.0, dtype="float32").sync()
            b = jt.full((512, 512), 5.0, dtype="float32").sync()
            for step_i in range(8):
                caller_list = [a, b]
                out = cap_pop(caller_list)
                jt.sync_all(True)
                if step_i == 0:
                    # First eager warmup call runs pop_step directly once.
                    self.assertEqual(len(caller_list), 1)
                    self.assertIs(caller_list[0], a)
                else:
                    # Capture, replays, and speculative direct tracing must NOT mutate caller_list.
                    self.assertEqual(len(caller_list), 2)
                    self.assertIs(caller_list[0], a)
                    self.assertIs(caller_list[1], b)
                np.testing.assert_allclose(out.numpy(), np.full((512, 512), 6.0, dtype=np.float32))
            self.assertTrue(cap_pop._direct_disabled)
            self.assertEqual(len(cap_pop._direct_variants), 0)
            cap_pop.invalidate()

        # (3) P1-3: Input-capturing guard (`guard(lambda: x.shape[0])`) must not retain caller tensors.
        def guarded_input_step(x):
            step_capture.guard(lambda: x.shape[0])
            return x * 1.5 + 0.5

        with jt.no_grad():
            ephemeral = [jt.array(rs.randn(512, 512).astype("float32")).sync() for _ in range(2)]
            wrefs = [weakref.ref(v) for v in ephemeral]
            cap_g = jt.capture_step(guarded_input_step)
            for i in range(10):
                got = cap_g(ephemeral[i % 2])
                jt.sync_all(True)
            del ephemeral
            gc.collect()
            self.assertTrue(all(r() is None for r in wrefs), "input-capturing guard pinned caller Var")
            cap_g.invalidate()
            jt.gc()

        # (4) P2-4: _PolicyStep adopts direct-input variants while preserving module-mode policy guards.
        class _TinyLinear(jt.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = jt.array(rs.randn(512, 512).astype("float32")).sync()

            def execute(self, x):
                scale = 2.0 if self.is_training() else 0.5
                return jt.matmul(x, self.w) * scale

        with jt.no_grad(), jt.flag_scope(check_graph=1):
            mod = _TinyLinear()
            mod.eval()
            p0 = jt.array(rs.randn(512, 512).astype("float32")).sync()
            p1 = jt.array(rs.randn(512, 512).astype("float32")).sync()
            pstep = step_capture._PolicyStep(mod, None, None)
            for i in range(14):
                x = p0 if i % 2 == 0 else p1
                got = pstep(x)
                jt.sync_all(True)
                np.testing.assert_allclose(got.numpy(), mod.execute(x).numpy(), rtol=1e-3, atol=1e-3)
            self.assertEqual(len(pstep._direct_variants), 2)
            # Switching train/eval mode must invalidate/bypass the eval direct variant via policy guard.
            mod.train()
            got_train = pstep(p0)
            jt.sync_all(True)
            np.testing.assert_allclose(got_train.numpy(), mod.execute(p0).numpy(), rtol=1e-3, atol=1e-3)
            jt.core.graph_check()
            pstep.invalidate()
            jt.core.graph_check()

        # (5) P2-5: Exception during _DirectInputVariant construction must release graph cleanly under check_graph=1.
        orig_cls = step_capture._DirectInputVariant
        boom_calls = [0]

        class _BoomVariant(orig_cls):
            def __init__(self, *a, **kw):
                boom_calls[0] += 1
                raise RuntimeError("injected variant ctor failure")

        def simple_step(x):
            return x * 3.0 - 1.0

        with jt.no_grad(), jt.flag_scope(check_graph=1):
            x_in = jt.array(rs.randn(512, 512).astype("float32")).sync()
            cap_fail = jt.capture_step(simple_step)
            try:
                step_capture._DirectInputVariant = _BoomVariant
                for _ in range(8):
                    try:
                        got = cap_fail(x_in)
                    except RuntimeError as exc:
                        if "injected variant ctor failure" not in str(exc):
                            raise
                        got = simple_step(x_in)
                    jt.sync_all(True)
                    np.testing.assert_allclose(got.numpy(), simple_step(x_in).numpy(), rtol=1e-5, atol=1e-5)
                self.assertGreaterEqual(boom_calls[0], 1)
                self.assertEqual(len(cap_fail._direct_variants), 0)
                jt.core.graph_check()
            finally:
                step_capture._DirectInputVariant = orig_cls
                cap_fail.invalidate()
                jt.gc()
            jt.core.graph_check()

    def test_direct_variant_slotted_guard_object_and_bound_method_do_not_pin_caller_tensor(self):
        """P1: __slots__-backed guard callables and their bound methods must be detected."""
        import gc
        import weakref

        class _SlottedShapeGuard:
            __slots__ = ("x",)

            def __init__(self, x):
                self.x = x

            def __call__(self):
                return int(self.x.shape[0])

        for use_bound_method in (False, True):
            with jt.flag_scope(use_cuda=1, check_graph=1):
                def fn(x):
                    guard_obj = _SlottedShapeGuard(x)
                    guard_fn = guard_obj.__call__ if use_bound_method else guard_obj
                    step_capture.guard(guard_fn)
                    return x + 1.0

                cap = jt.capture_step(fn)
                try:
                    a = jt.ones((512, 512), dtype="float32")
                    b = jt.ones((512, 512), dtype="float32") * 2.0
                    a.sync()
                    b.sync()
                    for _ in range(5):
                        cap(a).sync()
                    ref = weakref.ref(b)
                    for _ in range(3):
                        cap(b).sync()
                    assert len(cap._direct_variants) == 0, (
                        f"expected slotted guard (bound={use_bound_method}) to refuse direct variant"
                    )
                    del b
                    gc.collect()
                    assert ref() is None, (
                        f"slotted guard (bound={use_bound_method}) pinned caller input tensor"
                    )
                finally:
                    cap.invalidate()


if __name__ == "__main__":
    unittest.main()
