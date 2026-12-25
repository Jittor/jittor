# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Replaying a captured inference graph instead of rebuilding it.

The timing check is off by default, so the guards below are exercised
whatever this machine would have decided about this small model. The opt-in
timing path has its own test.

The speedup is only worth anything if the answer is still right, and the
ways a captured graph can stop being right are all silent: it keeps
answering with whatever it last computed. So most of what is pinned down
here is the refusals -- every guard, and what happens when it fires.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from _helpers import capability as _test_capability
import dataclasses
import unittest

import numpy as np

import jittor as jt
from jittor import nn
from jittor._runtime.graph_replay import GraphReplay, graph_replay


class _Net(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.l1 = nn.Linear(d, d)
        self.l2 = nn.Linear(d, d)

    def execute(self, x):
        return self.l2(nn.relu(self.l1(x)))


class _Buffered(nn.Module):
    def __init__(self, scale=None, persistent=True):
        super().__init__()
        self.register_buffer("scale", jt.ones((8,)) if scale is None else scale,
                             persistent=persistent)

    def execute(self, x, cache=None):
        result = x * self.scale
        return result if cache is None else result * cache.scale


class _Random(nn.Module):
    def execute(self, x):
        return x + jt.rand(x.shape)


class _GroupNormTransposed(nn.Module):
    """GroupNorm over channels-last input, the way an attention block applies it."""

    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(2, 8)

    def execute(self, x):
        return self.norm(x.transpose(0, 2, 1)).transpose(0, 2, 1)


class _Stack(nn.Module):
    def execute(self, x):
        h = (x * 2 + 1).tanh()
        return jt.stack([h, h * 3], 0)


@dataclasses.dataclass
class _Result:
    sample: object = None
    scale: float = 1.0


class _Structured(nn.Module):
    """Keyword input, and every result shape replay has to rebuild."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)

    def execute(self, x, *, bias=None, extra=None):
        h = self.l1(x)
        y = h + bias
        z = jt.concat([h, y], 1)
        return {"y": y, "pair": (h, z), "same": [y, y],
                "result": _Result(sample=y * extra["k"], scale=2.0), "none": None}


class _Keywords(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)

    def execute(self, x=None, bias=None, scale=1.0):
        return self.l1(x) * scale + bias


class _KVCache:
    """What Transformers passes a decode step: tensors the step writes in place."""

    def __init__(self, length=6, d=8):
        self.keys = jt.zeros((length, d))
        self.scale = jt.ones((d,))
        self.length = length


class _Decoder(nn.Module):
    """One decode step: writes its row of the cache, reads all of it."""

    def __init__(self, d=8, draw=False, count=False):
        super().__init__()
        self.l1 = nn.Linear(d, d)
        self.draw = draw
        self.count = count

    def execute(self, x, position, cache=None):
        h = self.l1(x) * getattr(cache, "temperature", 1.0)
        if self.draw:
            h = h + jt.rand(h.shape)
        if self.count:
            cache.calls += 1
            h = h * cache.calls
        cache.keys[position] = h[0]
        return (cache.keys.sum(0, keepdims=True) * 0.5 + h * cache.scale).tanh()


class _FlushObserver(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def execute(self, x):
        self.seen.append(jt.flags.auto_flush_ops)
        return (x * 2 + 1).tanh()


class _Strided(nn.Module):
    """A result that is a strided view of storage the call computed."""

    def __init__(self, strided):
        super().__init__()
        self.strided = strided

    def execute(self, x):
        h = (x * 2 + 1).tanh() * 3
        if not self.strided:
            return h
        with jt.flag_scope(transpose_storage_view=1):
            return h.transpose(1, 0)


class TestCaptureFinalizers(unittest.TestCase):
    def test_collection_inherits_but_does_not_modify_the_callers_context(self):
        import gc
        import weakref
        from contextvars import ContextVar
        from jittor._runtime.graphed_module import GraphedModule
        from jittor._runtime.step_capture import StepCapture

        marker = ContextVar("replay_cleanup")
        for owner in (GraphReplay, StepCapture, GraphedModule):
            with self.subTest(owner=owner.__name__):
                observed = []

                class Capture(owner):
                    def invalidate(self):
                        super().invalidate()
                        observed.append(marker.get())
                        # Model the context write made by a nested frontend
                        # binding, without depending on a particular GC tick.
                        marker.set("cleanup")

                token = marker.set("caller")
                try:
                    capture = Capture(_Net())
                    object.__setattr__(capture, "_cycle", capture)
                    reference = weakref.ref(capture)
                    del capture
                    gc.collect()
                    self.assertIsNone(reference())
                    self.assertEqual(observed, ["caller"])
                    self.assertEqual(marker.get(), "caller")
                finally:
                    marker.reset(token)

    def test_invalidate_restores_use_cuda_and_device_id_when_cpu_caller_has_nonzero_device_id(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        class FakeFlags:
            def __init__(self):
                self.keep_graph = 0
                self.use_cuda = 0
                self.device_id = 1
                self.history = []

            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if name in ("use_cuda", "device_id", "keep_graph") and "history" in self.__dict__:
                    self.history.append((name, value))

        class FakeOutput:
            is_finished = False
            released = False

            def _release_kept(self):
                self.released = True

        fake_flags = FakeFlags()
        out = FakeOutput()
        cap = SimpleNamespace(outputs=[out], use_cuda=1, device_id=0)
        replay = GraphReplay(_Net())
        replay._capture = cap
        synced = []
        with patch.object(jt, "flags", fake_flags),              patch.object(jt, "sync", side_effect=lambda pending, *a: synced.append((fake_flags.use_cuda, fake_flags.device_id))):
            replay.invalidate()
        self.assertTrue(out.released)
        self.assertEqual(synced, [(1, 0)])
        self.assertEqual(fake_flags.use_cuda, 0)
        self.assertEqual(fake_flags.device_id, 1)
        self.assertEqual(fake_flags.keep_graph, 0)


@_test_preserve_policy(jt, 'keep_graph', 'auto_graph_replay')
class TestGraphReplay(unittest.TestCase):

    def test_nested_device_capture_uses_eager_without_advancing_policy(self):
        from unittest.mock import patch
        from jittor._runtime.graph_replay import auto_replay_for
        run = jt.graph_replay(self.model)
        with patch.object(jt.core, "graph_capture_active", return_value=True):
            np.testing.assert_allclose(run(self.feed[0]).numpy(),
                                       self._eager(self.feed[0]), rtol=1e-5, atol=1e-5)
            with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
                self.assertIsNone(auto_replay_for(self.model, (self.feed[0],), {}))
        self.assertEqual(run.stats["captured"], 0)
        self.assertEqual(run.stats["replayed"], 0)
        self.assertNotIn("_auto_graph_replay", self.model.__dict__)

    def test_explicit_barrier_refuses_nested_captures(self):
        class Foreign(nn.Module):
            def execute(self, value):
                jt.graph_replay_barrier("external callback")
                return value + 1

        inner = jt.graph_replay(Foreign())

        class Outer(nn.Module):
            def execute(self, value):
                return inner(value) * 2

        outer = jt.graph_replay(Outer())
        for start in (1., 2., 3.):
            value = jt.array([start])
            np.testing.assert_array_equal(outer(value).numpy(), [(start + 1) * 2])
        self.assertIn("external callback", inner.refused)
        self.assertIn("external callback", outer.refused)
        self.assertEqual(outer.stats["replayed"], 0)

    def test_capture_barrier_state_is_cleared_after_an_exception(self):
        class Broken(nn.Module):
            def execute(self, value):
                if jt.flags.keep_graph:
                    jt.graph_replay_barrier("failed external callback")
                    raise RuntimeError("capture callback failed")
                return value + 1

        with self.assertRaisesRegex(RuntimeError, "capture callback failed"):
            jt.graph_replay(Broken())(jt.array([1.]))
        jt.graph_replay_barrier("outside capture")
        pure = jt.graph_replay(self.model)
        pure(self.feed[0])
        pure(self.feed[1])
        self.assertIsNone(pure.refused)
        self.assertGreaterEqual(pure.stats["replayed"], 2)

    def test_another_thread_cannot_mark_this_capture(self):
        import threading

        class Pure(nn.Module):
            def execute(self, value):
                worker = threading.Thread(
                    target=jt.graph_replay_barrier,
                    args=("unrelated thread's foreign operation",))
                worker.start()
                worker.join()
                return value * 2

        run = jt.graph_replay(Pure())
        for start in (1., 2., 3.):
            np.testing.assert_array_equal(run(jt.array([start])).numpy(), [start * 2])
        self.assertIsNone(run.refused)
        self.assertGreaterEqual(run.stats["replayed"], 2)

    def setUp(self):
        jt.flags.keep_graph = 0
        self.model = _Net()
        rs = np.random.RandomState(0)
        self.feed = [jt.array(rs.randn(2, 8).astype("float32")) for _ in range(4)]
        for f in self.feed:
            f.sync(True, False)

    def _eager(self, x):
        # Genuinely eager: the automatic policy would otherwise replay the
        # reference too, and then this compares a replay against a replay.
        before = jt.flags.auto_graph_replay
        jt.flags.auto_graph_replay = 0
        try:
            with jt.no_grad():
                return self.model(x).numpy().copy()
        finally:
            jt.flags.auto_graph_replay = before

    def test_it_answers_for_each_input_not_just_the_captured_one(self):
        want = [self._eager(f) for f in self.feed]
        replay = graph_replay(self.model, self.feed[0])
        got = [replay(f).numpy().copy() for f in self.feed]
        for a, b in zip(got, want):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
        # The real failure mode is one answer repeated, so check that too.
        self.assertEqual(len({g.tobytes() for g in got}), 4)

    def test_the_returned_var_survives_the_next_call(self):
        replay = graph_replay(self.model, self.feed[0])
        held = replay(self.feed[0])
        snapshot = held.numpy().copy()
        replay(self.feed[1])
        np.testing.assert_array_equal(held.numpy(), snapshot)

    def test_a_shape_change_is_answered_correctly(self):
        replay = graph_replay(self.model, self.feed[0])
        replay(self.feed[0])
        wide = jt.array(np.random.RandomState(1).randn(5, 8).astype("float32"))
        wide.sync(True, False)
        np.testing.assert_allclose(replay(wide).numpy(), self._eager(wide),
                                   rtol=1e-5, atol=1e-5)

    def test_a_finished_capture_is_noticed_and_retaken(self):
        # Reading the captured output can finish the graph -- whether it does
        # depends on what else the batch collected, so this asserts the
        # contract rather than the mechanism: the answer stays right, and if
        # the graph did get finished, the capture was retaken rather than
        # replayed. A finished graph still answers, with the value it last
        # computed, which is exactly the silent failure the guard exists for.
        replay = graph_replay(self.model, self.feed[0])
        replay(self.feed[0])
        capture = replay._capture
        float(capture.outputs[0].numpy().sum())
        # Read the state *before* the call: the call itself finishes the graph
        # on its way to retaking it, so asking afterwards always says "finished"
        # and would demand a retake that was never needed.
        was_finished = capture.outputs[0].is_finished
        before = replay.stats["captured"]
        np.testing.assert_allclose(replay(self.feed[2]).numpy(),
                                   self._eager(self.feed[2]), rtol=1e-5, atol=1e-5)
        if was_finished:
            self.assertGreater(replay.stats["captured"], before)

    def test_a_replaced_parameter_is_noticed(self):
        replay = graph_replay(self.model, self.feed[0])
        replay(self.feed[0])
        before = replay.stats["captured"]
        # An optimizer step rebinds the holder; the captured graph still reads
        # the Var it captured, so this must not answer with the old weights.
        self.model.l1.weight.update(self.model.l1.weight * 2)
        # This Var only: a process-wide sync_all would also try to run
        # whatever another test left pending.
        self.model.l1.weight.sync(True, False)
        np.testing.assert_allclose(replay(self.feed[0]).numpy(),
                                   self._eager(self.feed[0]), rtol=1e-5, atol=1e-5)
        self.assertGreater(replay.stats["captured"], before)

    def _replace_buffer(self, model, method):
        holder, ptr = id(model.scale), model.scale.var_ptr
        replacement = jt.full((8,), 3.0)
        if method == "load_state_dict":
            model.load_state_dict({"scale": replacement})
        else:
            getattr(model.scale, method)(replacement)
        model.scale.sync(True, False)
        self.assertEqual(id(model.scale), holder)
        self.assertNotEqual(model.scale.var_ptr, ptr)

    def test_a_replaced_registered_buffer_is_noticed(self):
        # Frozen inference modules can hold all their weights as buffers.
        # A load, update, or assign then changes no parameter at all.
        for method in ("load_state_dict", "update", "assign"):
            with self.subTest(method=method):
                self.model = _Buffered(persistent=method == "load_state_dict")
                self.assertEqual(list(self.model.parameters()), [])
                replay = graph_replay(self.model, self.feed[0])
                try:
                    replay(self.feed[1]).numpy()
                    before = replay.stats["captured"]
                    self._replace_buffer(self.model, method)
                    np.testing.assert_allclose(replay(self.feed[2]).numpy(),
                                               self._eager(self.feed[2]),
                                               rtol=1e-5, atol=1e-5)
                    self.assertGreater(replay.stats["captured"], before)
                finally:
                    replay.invalidate()

    def test_nested_shared_buffers_guard_each_distinct_holder(self):
        class _SharedBuffers(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = jt.ones((8,))
                self.first = _Buffered(self.weight)
                self.second = _Buffered(self.weight)
                self.third = _Buffered()
                # Same Var, separate holder: rebinding this buffer must not
                # disappear when the shared parameter/buffers are deduplicated.
                self.third.scale.update(self.weight)

            def execute(self, x):
                return self.first(x) + self.second(x) + self.third(x)

        self.model = _SharedBuffers()
        self.assertIsNot(self.model.weight, self.model.third.scale)
        self.assertEqual(self.model.weight.var_ptr, self.model.third.scale.var_ptr)
        replay = graph_replay(self.model, self.feed[0])
        try:
            self.assertEqual(len(replay._capture.params), 2)
            before = replay.stats["captured"]
            self._replace_buffer(self.model.third, "update")
            np.testing.assert_allclose(replay(self.feed[1]).numpy(),
                                       self._eager(self.feed[1]), rtol=1e-5, atol=1e-5)
            self.assertGreater(replay.stats["captured"], before)
        finally:
            replay.invalidate()

    def test_a_stacked_result_follows_each_input(self):
        # `setitem_gopt` computes each stacked operand straight into its slice
        # of the result and makes the setitem a no-op. A replay that freed an
        # operand between runs recomputed it into a fresh buffer nothing
        # copied, and on CUDA every call answered with the first input's
        # result -- the automatic policy, which is on by default, included.
        model = _Stack()
        feeds = [jt.array(np.full((4,), float(i), np.float32)) for i in range(5)]
        expected = [np.stack([np.tanh(2.0 * i + 1), 3 * np.tanh(2.0 * i + 1)])
                    for i in range(5)]
        replay = graph_replay(model)
        for x, want in zip(feeds, expected):
            np.testing.assert_allclose(replay(x).numpy()[:, 0], want, rtol=1e-5)
        self.assertIsNone(replay.refused)
        self.assertGreaterEqual(replay.stats["replayed"], 4)
        jt.flags.auto_graph_replay = 1
        with jt.no_grad():
            for x, want in zip(feeds, expected):
                np.testing.assert_allclose(model(x).numpy()[:, 0], want, rtol=1e-5)

    def test_a_pass_through_op_follows_each_input(self):
        # GroupNorm runs through a `tape`, which shares its input's storage and
        # launches nothing. Freed between runs like any intermediate, it came
        # back in a fresh buffer nobody wrote, and every replay answered with
        # uninitialized memory.
        model = _GroupNormTransposed()
        rs = np.random.RandomState(4)
        feeds = [jt.array(rs.randn(2, 5, 8).astype("float32")) for _ in range(4)]
        jt.flags.auto_graph_replay = 0
        with jt.no_grad():
            expected = [model(x).numpy() for x in feeds]
        replay = graph_replay(model)
        for x, want in zip(feeds, expected):
            np.testing.assert_allclose(replay(x).numpy(), want, rtol=1e-5, atol=1e-5)
        self.assertIsNone(replay.refused)

    def test_keyword_arguments_and_structured_results(self):
        model = _Structured()
        rs = np.random.RandomState(3)
        calls = [(jt.array(rs.randn(2, 8).astype("float32")),
                  jt.array(rs.randn(8).astype("float32")),
                  jt.array(rs.randn(1).astype("float32"))) for _ in range(4)]

        def eager(x, b, k):
            jt.flags.auto_graph_replay = 0
            try:
                with jt.no_grad():
                    out = model(x, bias=b, extra={"k": k})
                    return (out["y"].numpy().copy(), out["pair"][1].numpy().copy(),
                            out["result"].sample.numpy().copy())
            finally:
                jt.flags.auto_graph_replay = 1

        replay = graph_replay(model)
        for x, b, k in calls + calls:
            want = eager(x, b, k)
            out = replay(x, bias=b, extra={"k": k})
            self.assertEqual(set(out), {"y", "pair", "same", "result", "none"})
            self.assertIsInstance(out["pair"], tuple)
            self.assertIsInstance(out["result"], _Result)
            self.assertEqual(out["result"].scale, 2.0)
            self.assertIsNone(out["none"])
            # One Var returned twice comes back as one Var twice.
            self.assertIs(out["same"][0], out["same"][1])
            self.assertIs(out["same"][0], out["y"])
            np.testing.assert_allclose(out["y"].numpy(), want[0], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(out["pair"][1].numpy(), want[1], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(out["result"].sample.numpy(), want[2],
                                       rtol=1e-5, atol=1e-6)
        self.assertIsNone(replay.refused)
        self.assertEqual(replay.stats["captured"], 1)

    def test_a_result_that_cannot_be_rebuilt_is_refused(self):
        class _Opaque(nn.Module):
            def execute(self, x):
                return object(), x * 2
        replay = graph_replay(_Opaque())
        _, doubled = replay(self.feed[0])
        np.testing.assert_allclose(doubled.numpy(), self.feed[0].numpy() * 2)
        self.assertIn("cannot rebuild", replay.refused)

    def test_a_random_graph_is_refused_rather_than_repeated(self):
        replay = graph_replay(_Random(), self.feed[0])
        self.assertIsNotNone(replay.refused)
        self.assertIn("random", replay.refused)
        # And it still works, eagerly: two calls must not agree.
        a = replay(self.feed[0]).numpy().copy()
        b = replay(self.feed[0]).numpy().copy()
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(replay.stats["replayed"], 0)

    def test_a_graph_that_replay_does_not_help_falls_back(self):
        # With the timing on, the verdict is the machine's to make -- what has
        # to hold either way is that the answer is right and that a refusal is
        # stated rather than silently costing the speedup.
        replay = graph_replay(self.model, self.feed[0], measure=True)
        np.testing.assert_allclose(replay(self.feed[1]).numpy(),
                                   self._eager(self.feed[1]), rtol=1e-5, atol=1e-5)
        if replay.refused is not None:
            self.assertIn("slower", replay.refused)
            self.assertEqual(replay.stats["replayed"], 0)

    def test_the_automatic_policy_replays_a_keyword_call(self):
        # Transformers calls every model by keyword. The policy used to give up
        # on any keyword argument, so no Hugging Face model was ever replayed.
        model = _Keywords()
        rs = np.random.RandomState(5)
        calls = [(jt.array(rs.randn(2, 8).astype("float32")),
                  jt.array(rs.randn(8).astype("float32"))) for _ in range(3)]
        jt.flags.auto_graph_replay = 0
        with jt.no_grad():
            want = [model(x=x, bias=b, scale=2.0).numpy().copy() for x, b in calls]
        jt.flags.auto_graph_replay = 1
        with jt.no_grad():
            for _ in range(2):
                for (x, b), expected in zip(calls, want):
                    np.testing.assert_allclose(model(x=x, bias=b, scale=2.0).numpy(),
                                               expected, rtol=1e-5, atol=1e-5)
        replay = model.__dict__["_auto_graph_replay"].replay
        self.assertIsNotNone(replay)
        self.assertGreaterEqual(replay.stats["replayed"], 3)

    def test_the_automatic_policy_leaves_an_object_argument_alone(self):
        # A KV cache is the same object on every decode step while what it
        # holds changes; matched by identity, a capture would keep answering
        # for the first step. One that is handed a new tensor every step --
        # a dynamic cache -- is never captured at all.
        class _Cache:
            def __init__(self):
                self.value = jt.zeros(8)

        class _Cached(nn.Module):
            def execute(self, x, cache=None):
                return x + cache.value

        model, cache = _Cached(), _Cache()
        x = self.feed[0]
        jt.flags.auto_graph_replay = 1
        with jt.no_grad():
            for step in range(4):
                cache.value = jt.full((8,), float(step))
                np.testing.assert_allclose(model(x, cache=cache).numpy(),
                                           x.numpy() + step, rtol=1e-6)
        state = model.__dict__["_auto_graph_replay"]
        self.assertTrue(all(e.step is None for e in state.entries.values()))

    def test_automatic_replay_waits_for_stable_parameters_and_buffers(self):
        # Diffusers casts its VAE up and down around every decode. Same-shaped
        # calls must not pay for a new capture whenever their weights change.
        for buffered in (False, True):
            with self.subTest(buffered=buffered):
                model = _Buffered() if buffered else _Net()
                leaf = model.scale if buffered else model.l1.weight
                with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
                    for step in range(6):
                        leaf.assign(jt.full(leaf.shape, 0.25 + step * 0.125))
                        x = self.feed[step % len(self.feed)]
                        with jt.flag_scope(auto_graph_replay=0):
                            want = model(x).numpy().copy()
                        got = model(x).numpy()
                        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
                        self.assertIsNone(model.__dict__["_auto_graph_replay"].replay)
                    # Stability restores the optimization, rather than
                    # permanently opting a converted model out of replay.
                    model(x).sync()
                    replay = model.__dict__["_auto_graph_replay"].replay
                    self.assertIsNotNone(replay)
                    self.assertGreater(replay.stats["replayed"], 0)
                    replay.invalidate()

    def test_automatic_replay_rechecks_stability_after_a_weight_update(self):
        model = _Buffered()
        x = self.feed[0]
        with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
            for _ in range(5):
                model(x).sync()
            old = model.__dict__["_auto_graph_replay"].replay
            self.assertIsNotNone(old)
            model.scale.assign(jt.full((8,), 3.0))
            np.testing.assert_allclose(model(x).numpy(), x.numpy() * 3,
                                       rtol=1e-5, atol=1e-5)
            self.assertIsNone(model.__dict__["_auto_graph_replay"].replay)
            self.assertIsNone(old._capture)
            model(x).sync()
            replay = model.__dict__["_auto_graph_replay"].replay
            self.assertIsNotNone(replay)
            replay.invalidate()

    def _decode(self, model, cache, flag, steps=6, reset=False, between=None):
        """Greedy-decode-shaped calls: each output is the next input."""
        before = jt.flags.auto_graph_replay
        jt.flags.auto_graph_replay = flag
        x = self.feed[0][:1]
        outs = []
        try:
            with jt.no_grad():
                for t in range(steps):
                    if reset and t == 0:
                        cache.keys.assign(jt.zeros_like(cache.keys))
                    if between is not None:
                        between(t, cache)
                    x = model(x, jt.array([t % cache.length]), cache=cache)
                    outs.append(x.numpy().copy())
        finally:
            jt.flags.auto_graph_replay = before
        return np.concatenate(outs), cache.keys.numpy().copy()

    def _stateful_steps(self, model):
        state = model.__dict__.get("_auto_graph_replay")
        if state is None:
            return []
        return [e.step for e in state.entries.values() if e.step is not None]

    def test_the_automatic_policy_notices_a_replaced_registered_buffer(self):
        for method in ("load_state_dict", "update", "assign"):
            with self.subTest(method=method):
                model, cache = _Buffered(), _KVCache()
                with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
                    for i in range(6):
                        x = self.feed[i % len(self.feed)]
                        np.testing.assert_allclose(model(x, cache=cache).numpy(),
                                                   x.numpy(), rtol=1e-5, atol=1e-5)
                    steps = self._stateful_steps(model)
                    self.assertEqual(len(steps), 1)
                    step = steps[0]
                    self.assertGreater(step.stats["replayed"], 0)
                    before = step.stats["captured"]
                    self._replace_buffer(model, method)
                    got = model(self.feed[1], cache=cache).numpy()
                with jt.flag_scope(auto_graph_replay=0), jt.no_grad():
                    want = model(self.feed[1], cache=cache).numpy()
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
                self.assertGreater(step.stats["captured"], before)
                step.invalidate()

    def test_a_registered_buffer_updated_by_the_step_keeps_replaying(self):
        class _Accumulating(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("total", jt.zeros((8,)))

            def execute(self, x, cache=None):
                self.total.update(self.total + x.sum(0))
                return (x + self.total * cache.scale).tanh()

        def run(model, flag):
            cache, results = _KVCache(), []
            with jt.flag_scope(auto_graph_replay=flag), jt.no_grad():
                for i in range(12):
                    if i == 7:
                        # Same-shaped external state is adopted before its
                        # holder guard runs, as with a decode cache reset.
                        model.total.assign(jt.full((8,), 0.25))
                    x = self.feed[i % len(self.feed)]
                    results.append(model(x, cache=cache).numpy().copy())
            return np.stack(results), model.total.numpy().copy()

        want, want_total = run(_Accumulating(), 0)
        model = _Accumulating()
        got, got_total = run(model, 1)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_total, want_total, rtol=1e-5, atol=1e-5)
        steps = self._stateful_steps(model)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].stats["captured"], 1)
        self.assertGreaterEqual(steps[0].stats["replayed"], 8)
        steps[0].invalidate()

    def test_stateful_warmup_rejects_unsupported_results_before_capture(self):
        from fractions import Fraction

        class MixedOutput(nn.Module):
            def execute(self, x, cache):
                return x + cache.keys, {"scale": Fraction(1, 3)}

        class Cache:
            pass

        model, cache = MixedOutput(), Cache()
        cache.keys = jt.ones((2, 8)).sync()
        with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
            for x in self.feed:
                value, metadata = model(x, cache)
                np.testing.assert_allclose(value.numpy(), x.numpy() + 1)
                self.assertEqual(metadata["scale"], Fraction(1, 3))
        self.assertEqual(self._stateful_steps(model), [])
        entry, = model.__dict__["_auto_graph_replay"].entries.values()
        self.assertIn("Fraction", entry.refused)

    def test_the_automatic_policy_replays_a_call_that_updates_its_cache_in_place(self):
        # Transformers' static-cache decode: the same cache object every step,
        # whose tensors the step writes in place. Captured as a step, the
        # write is replayed as a state update.
        jt.set_global_seed(3)
        model = _Decoder()
        want, want_keys = self._decode(model, _KVCache(), 0, steps=12)
        got, got_keys = self._decode(model, _KVCache(), 1, steps=12)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(got_keys, want_keys, rtol=1e-5, atol=1e-6)
        steps = self._stateful_steps(model)
        self.assertEqual(len(steps), 1)
        self.assertIsNone(steps[0].refused)
        self.assertGreaterEqual(steps[0].stats["replayed"], 6)

    def test_a_cache_reset_between_runs_is_taken_over(self):
        # `generate` resets its static cache in place before every run; the
        # capture takes the reset tensors over instead of capturing again.
        jt.set_global_seed(3)
        model = _Decoder()
        ref_cache, cache = _KVCache(), _KVCache()
        for run in range(3):
            want, want_keys = self._decode(model, ref_cache, 0, reset=True)
            got, got_keys = self._decode(model, cache, 1, reset=True)
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(got_keys, want_keys, rtol=1e-5, atol=1e-6)
        steps = self._stateful_steps(model)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].stats["captured"], 1)

    def test_a_tensor_the_cache_holds_rebound_from_outside_is_noticed(self):
        # The step reads `cache.scale` without writing it. Rebinding it from
        # outside leaves the captured graph reading the old one, unless the
        # replay notices.
        def rescale(t, cache):
            if t == 7:
                cache.scale.assign(jt.full((8,), 3.0))
        jt.set_global_seed(3)
        model = _Decoder()
        want, _ = self._decode(model, _KVCache(), 0, steps=10, between=rescale)
        got, _ = self._decode(model, _KVCache(), 1, steps=10, between=rescale)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

    def test_a_scalar_the_cache_holds_changed_from_outside_is_noticed(self):
        # The step bakes `cache.temperature` in as a constant. Set again to
        # the same value it must still replay; to another, re-capture.
        def adjust(t, cache):
            if t == 6:
                cache.temperature = float("1.0")
            if t == 8:
                cache.temperature = 0.25 * 2
        jt.set_global_seed(3)
        model = _Decoder()
        ref_cache, cache = _KVCache(), _KVCache()
        ref_cache.temperature = cache.temperature = 1.0
        want, _ = self._decode(model, ref_cache, 0, steps=11, between=adjust)
        got, _ = self._decode(model, cache, 1, steps=11, between=adjust)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        steps = self._stateful_steps(model)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].stats["captured"], 2)

    def test_a_call_that_changes_its_object_on_the_host_is_not_captured(self):
        jt.set_global_seed(3)
        model = _Decoder(count=True)
        ref_cache, cache = _KVCache(), _KVCache()
        ref_cache.calls = cache.calls = 0
        want, _ = self._decode(model, ref_cache, 0, steps=8)
        got, _ = self._decode(model, cache, 1, steps=8)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        self.assertEqual(self._stateful_steps(model), [])

    def test_a_call_with_state_that_draws_random_numbers_is_refused(self):
        # A capture would draw from its own stream, where running the call as
        # written draws from the caller's generator.
        model = _Decoder(draw=True)
        self._decode(model, _KVCache(), 1, steps=8)
        steps = self._stateful_steps(model)
        self.assertEqual(len(steps), 1)
        self.assertIn("random", steps[0].refused)
        self.assertEqual(steps[0].stats["replayed"], 0)

    def test_the_token_step_survives_the_prompt_between_runs(self):
        # `generate` calls the model on the prompt, then token by token, and
        # again on every run. One slot would throw the token step's capture
        # away at every prompt; the prompt, once a run, is not captured.
        jt.set_global_seed(3)
        model = _Decoder()
        prompt = self.feed[1]

        def run(flag, cache):
            before = jt.flags.auto_graph_replay
            jt.flags.auto_graph_replay = flag
            outs = []
            try:
                with jt.no_grad():
                    for _ in range(4):
                        cache.keys.assign(jt.zeros_like(cache.keys))
                        x = model(prompt, jt.array([0, 1]), cache=cache)[1:]
                        for t in range(2, 6):
                            x = model(x, jt.array([t]), cache=cache)
                            outs.append(x.numpy().copy())
            finally:
                jt.flags.auto_graph_replay = before
            return np.concatenate(outs)

        want = run(0, _KVCache())
        got = run(1, _KVCache())
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        steps = self._stateful_steps(model)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].stats["captured"], 1)
        self.assertGreaterEqual(steps[0].stats["replayed"], 10)

    def test_a_cache_that_is_dropped_is_not_kept_alive(self):
        # Not captured -- it changes every call -- so nothing may hold it.
        import gc
        import weakref
        model = _Decoder(count=True)
        cache = _KVCache()
        cache.calls = 0
        self._decode(model, cache, 1, steps=4)
        ref = weakref.ref(cache)
        del cache
        gc.collect()
        self.assertIsNone(ref())

    def test_the_call_is_captured_as_one_graph(self):
        # Auto-flush would launch the traced call in pieces, and each piece's
        # results would stay held for as long as the capture lives.
        model = _FlushObserver()
        before = jt.flags.auto_flush_ops
        replay = graph_replay(model, self.feed[0])
        replay(self.feed[1])
        self.assertEqual(model.seen[-1], 0)
        self.assertEqual(jt.flags.auto_flush_ops, before)

    def test_a_strided_result_is_replayed_once(self):
        x = self.feed[1]
        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
            want = (x * 2 + 1).tanh().numpy().T * 3
        counts = []
        for strided in (False, True):
            # Through the executor, never recorded: that is the path where a
            # copy that densified built on the kept graph and re-ran it.
            replay = GraphReplay(_Strided(strided), max_retained_bytes=1)
            for f in self.feed[2:]:
                replay(f).sync()
            jt.sync_all(True)
            with jt.profile() as p:
                got = replay(x)
                got.sync()
                jt.sync_all(True)
            np.testing.assert_allclose(got.numpy(), want.T if not strided else want,
                                       rtol=1e-5, atol=1e-5)
            counts.append(len(p.result.kernel_records))
        if jt.flags.use_cuda:
            # Densified inside the graph: one copy more, not the graph again.
            self.assertEqual(counts[1], counts[0] + 1, counts)

    def test_a_private_input_copy_keeps_requires_grad(self):
        # The capture computes on copies of the inputs; a copy that asked for a
        # gradient its input did not made everything built from it ask too.
        from jittor._runtime.graph_replay import _empty_like
        frozen = jt.array(np.ones((2, 3), "float32"))
        frozen.requires_grad = False
        self.assertFalse(_empty_like(frozen).requires_grad)
        live = jt.array(np.ones((2, 3), "float32"))
        self.assertTrue(_empty_like(live).requires_grad)

    def test_the_flag_is_left_as_it_was_found(self):
        self.assertEqual(jt.flags.keep_graph, 0)
        replay = graph_replay(self.model, self.feed[0])
        replay(self.feed[1])
        self.assertEqual(jt.flags.keep_graph, 0)

    def test_reassigned_buffer_parameter_and_container_bindings_are_noticed(self):
        # Replacing an attribute or container slot with a fresh Var/Module leaves
        # the old captured holder intact; replay must guard current bindings too.
        class _Rebindable(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("bias", jt.array([2.0]).stop_grad())
                self.weights = nn.ParameterList([jt.array([1.0])])
                self.layers = nn.Sequential(nn.Linear(1, 1))
                self.layers[0].weight.assign(jt.ones((1, 1)))
                self.layers[0].bias.assign(jt.zeros((1,)))
                self.drop = nn.Dropout(p=1.0).eval()
                self.extra = None
                self.tag = 1

            def execute(self, x):
                y = self.layers(self.drop(x)) * self.weights[0] + self.bias
                if self.extra is not None:
                    y = y + self.extra
                if hasattr(self, "added"):
                    y = y + self.added
                return y

        x = jt.array([[1.0]])
        x.sync(True, False)
        model = _Rebindable()
        replay = graph_replay(model, x)
        try:
            np.testing.assert_allclose(replay(x).numpy(), [[3.0]], rtol=1e-5)

            # 1. Reassign registered buffer attribute with a fresh Var.
            before = replay.stats["captured"]
            model.bias = jt.array([5.0]).stop_grad()
            np.testing.assert_allclose(replay(x).numpy(), [[6.0]], rtol=1e-5)
            self.assertGreater(replay.stats["captured"], before)

            # 2. Reassign ParameterList slot with a fresh Var.
            before = replay.stats["captured"]
            model.weights[0] = jt.array([3.0])
            np.testing.assert_allclose(replay(x).numpy(), [[8.0]], rtol=1e-5)
            self.assertGreater(replay.stats["captured"], before)

            # 3. Reassign Sequential layer with a fresh submodule.
            before = replay.stats["captured"]
            new_linear = nn.Linear(1, 1)
            new_linear.weight.assign(jt.full((1, 1), 2.0))
            new_linear.bias.assign(jt.zeros((1,)))
            model.layers[0] = new_linear
            np.testing.assert_allclose(replay(x).numpy(), [[11.0]], rtol=1e-5)
            self.assertGreater(replay.stats["captured"], before)

            # 4. Replace None attribute with a Var.
            before = replay.stats["captured"]
            model.extra = jt.array([10.0]).stop_grad()
            np.testing.assert_allclose(replay(x).numpy(), [[21.0]], rtol=1e-5)
            self.assertGreater(replay.stats["captured"], before)

            # 5. Delete an unrelated attribute while adding a brand-new Var attribute
            #    so len(model.__dict__) stays unchanged.
            before = replay.stats["captured"]
            del model.tag
            model.added = jt.array([4.0]).stop_grad()
            np.testing.assert_allclose(replay(x).numpy(), [[25.0]], rtol=1e-5)
            self.assertGreater(replay.stats["captured"], before)

            # 6. Toggle a child submodule's training mode directly.
            before = replay.stats["captured"]
            model.drop.train()
            np.testing.assert_allclose(replay(x).numpy(), [[19.0]], rtol=1e-5)
            self.assertGreater(replay.stats["captured"], before)
        finally:
            replay.invalidate()

        # Automatic replay (stateless GraphReplay and stateful _PolicyStep) must
        # also notice reassigned buffer attributes.
        auto_model = _Buffered()
        with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
            for _ in range(4):
                np.testing.assert_allclose(auto_model(self.feed[0]).numpy(),
                                           self.feed[0].numpy(), rtol=1e-5)
            self.assertIsNotNone(auto_model.__dict__["_auto_graph_replay"].replay)
            auto_model.scale = jt.full((8,), 4.0).stop_grad()
            np.testing.assert_allclose(auto_model(self.feed[0]).numpy(),
                                       self.feed[0].numpy() * 4.0, rtol=1e-5)
            if auto_model.__dict__["_auto_graph_replay"].replay is not None:
                auto_model.__dict__["_auto_graph_replay"].replay.invalidate()

        policy_model, cache = _Buffered(), _KVCache()
        with jt.flag_scope(auto_graph_replay=1), jt.no_grad():
            for i in range(6):
                np.testing.assert_allclose(policy_model(self.feed[i % len(self.feed)], cache=cache).numpy(),
                                           self.feed[i % len(self.feed)].numpy(), rtol=1e-5)
            steps = self._stateful_steps(policy_model)
            self.assertEqual(len(steps), 1)
            before = steps[0].stats["captured"]
            policy_model.scale = jt.full((8,), 5.0).stop_grad()
            np.testing.assert_allclose(policy_model(self.feed[1], cache=cache).numpy(),
                                       self.feed[1].numpy() * 5.0, rtol=1e-5)
            self.assertGreater(steps[0].stats["captured"], before)
            steps[0].invalidate()

    def test_aliased_arguments_preserve_identity_and_guard_signature(self):
        class _AliasBranch(nn.Module):
            def execute(self, a, b):
                return a + 1.0 if a is b else a - 1.0

        class _NestedAlias(nn.Module):
            def execute(self, pair, mapping):
                same_pair = pair[0] is pair[1]
                same_map = mapping["left"] is mapping["right"]
                return pair[0] + (10.0 if same_pair else 1.0) + (20.0 if same_map else 2.0)

        x = jt.array([3.0]).stop_grad()
        y = jt.array([3.0]).stop_grad()
        jt.sync([x, y], True, False)

        rep = graph_replay(_AliasBranch())
        try:
            np.testing.assert_allclose(rep(x, x).numpy(), [4.0])
            np.testing.assert_allclose(rep(x, x).numpy(), [4.0])
            self.assertEqual(rep.stats["captured"], 1)
            np.testing.assert_allclose(rep(x, y).numpy(), [2.0])
            np.testing.assert_allclose(rep(x, y).numpy(), [2.0])
            self.assertEqual(rep.stats["captured"], 2)
            np.testing.assert_allclose(rep(x, x).numpy(), [4.0])
            self.assertEqual(rep.stats["captured"], 3)
        finally:
            rep.invalidate()

        nested = graph_replay(_NestedAlias())
        try:
            np.testing.assert_allclose(nested([x, x], {"left": x, "right": x}).numpy(), [33.0])
            np.testing.assert_allclose(nested([x, x], {"left": x, "right": x}).numpy(), [33.0])
            np.testing.assert_allclose(nested([x, y], {"left": x, "right": y}).numpy(), [6.0])
            np.testing.assert_allclose(nested([x, x], {"left": x, "right": y}).numpy(), [15.0])
        finally:
            nested.invalidate()

    def test_inplace_argument_mutation_refuses_graph_replay(self):
        class _MutateArg(nn.Module):
            def execute(self, x):
                x.assign(x + 1.0)
                return x * 2.0

        rep = graph_replay(_MutateArg())
        try:
            for val in (0.0, 2.0, 4.0):
                arg = jt.array([val]).stop_grad()
                out = rep(arg)
                np.testing.assert_allclose(arg.numpy(), [val + 1.0])
                np.testing.assert_allclose(out.numpy(), [(val + 1.0) * 2.0])
            self.assertIsNotNone(rep.refused)
            self.assertEqual(rep.stats["replayed"], 0)
        finally:
            rep.invalidate()

    def test_layernorm_linear_follows_each_input_under_keep_graph(self):
        class _NormLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(8)
                self.lin = nn.Linear(8, 8)

            def execute(self, x):
                return self.lin(self.norm(x))

        model = _NormLinear().eval()
        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
            want = [model(f).numpy().copy() for f in self.feed]
        replay = graph_replay(model)
        try:
            got = [replay(f).numpy().copy() for f in self.feed]
            for actual, expected in zip(got, want):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            self.assertEqual(len({g.tobytes() for g in got}), len(self.feed))
            self.assertIsNone(replay.refused)
            self.assertGreaterEqual(replay.stats["replayed"], len(self.feed))
        finally:
            replay.invalidate()


# `check_accelerator(...).enabled`, not `machine_has_accelerator`: the
# question a gate asks is whether CUDA is usable in *this build*, not
# whether the machine has a card. The helper's own docstring says so --
# it is "the question to ask before reporting that something is
# unverifiable here". A CPU-only build on a GPU box answered yes, the
# class ran, and `jt.flags.use_cuda = 1` raised `No CUDA found`. It also
# keeps the loud path: a CUDA build that FAILED still asserts rather
# than skipping (see tests/_helpers/capability.py).
@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
@_test_preserve_policy(jt, 'keep_graph', 'auto_graph_replay')
class TestGraphReplayCuda(TestGraphReplay):

    def test_outer_cuda_capture_owns_explicit_and_automatic_replay_calls(self):
        class Pure(nn.Module):
            def execute(self, value):
                return value * 2 + 1

        for mode in ("explicit", "step", "automatic"):
            with self.subTest(mode=mode), jt.no_grad(), jt.flag_scope(auto_graph_replay=1):
                model = Pure()
                # A mutable input must be a materialized leaf before recording;
                # an unbuilt ones factory may be folded into the captured kernel.
                value = jt.array(np.ones((8,), dtype="float32"))
                value.sync(True, False)
                with jt.flag_scope(auto_graph_replay=0):
                    model(value).sync(True, False)  # Compile before recording.
                run = (jt.graph_replay(model) if mode == "explicit" else
                       jt.capture_step(model, record=False) if mode == "step" else model)
                handle = 0
                try:
                    self.assertFalse(jt.core.graph_capture_active())
                    self.assertTrue(jt.core.graph_capture_begin())
                    try:
                        self.assertTrue(jt.core.graph_capture_active())
                        output = run(value)
                        jt.sync([output], False, False)
                    finally:
                        handle = jt.core.graph_capture_end()
                    self.assertFalse(jt.core.graph_capture_active())
                    self.assertTrue(handle)
                    jt.core.graph_bind_leaves(handle, [value, output])
                    value._write_inplace(np.full((8,), 3., dtype="float32"))
                    jt.core.graph_launch(handle)
                    jt.core.graph_wait()
                    # Inspect captured bytes without reexecuting output's producer.
                    observed = jt.empty(output.shape, output.dtype)
                    observed._copy_into(output, False)
                    np.testing.assert_array_equal(observed.numpy(), np.full((8,), 7.))
                    if mode != "automatic":
                        self.assertEqual(run.stats["captured"], 0)
                    self.assertNotIn("_auto_graph_replay", model.__dict__)
                finally:
                    if handle:
                        jt.core.graph_release(handle)

    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1
        super().setUp()

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda


if __name__ == "__main__":
    unittest.main()


def test_cpu_dynamic_ternary_condition_survives_replay_input_writes():
    class Select(nn.Module):
        def execute(self, value):
            return jt.ternary(value > 0, value * 2, value - 3)
    replay = None
    with jt.flag_scope(use_cuda=0, use_acl=0, auto_graph_replay=0, check_graph=1), jt.no_grad():
        source = [np.full((4, 4), n, dtype="float32") for n in (-3, -1, 0, 1, 3, -2, 2)]
        feed = [jt.array(value) for value in source]
        for value in feed:
            value.sync(True, False)
        replay = GraphReplay(Select())
        try:
            answers = [replay(value) for value in feed]
            jt.sync(answers, True, False)
            for actual, value in zip(answers, source):
                np.testing.assert_array_equal(actual.numpy(), np.where(value > 0, value * 2, value - 3))
            assert replay.stats["replayed"] == len(feed)
        finally:
            replay.invalidate()


def test_graph_replay_specializes_4d_shapes_only_during_capture():
    observed = []

    class Probe(nn.Module):
        def execute(self, value):
            observed.append(int(jt.flags.auto_compile_shapes_rank))
            return value * 2 + 1

    with jt.flag_scope(use_cuda=0, use_acl=0, auto_graph_replay=0, auto_compile_shapes_rank=8), jt.no_grad():
        x = jt.array(np.ones((2, 2), dtype="float32"))
        replay = GraphReplay(Probe())
        try:
            out = replay(x)
            np.testing.assert_array_equal(out.numpy(), np.full((2, 2), 3., dtype="float32"))
            assert observed == [8, 4]
            assert int(jt.flags.auto_compile_shapes_rank) == 8
        finally:
            replay.invalidate()

    observed.clear()
    with jt.flag_scope(use_cuda=0, use_acl=0, auto_graph_replay=0, auto_compile_shapes_rank=0), jt.no_grad():
        x = jt.array(np.ones((2, 2), dtype="float32"))
        replay = GraphReplay(Probe())
        try:
            out = replay(x)
            np.testing.assert_array_equal(out.numpy(), np.full((2, 2), 3., dtype="float32"))
            assert observed == [0, 0]
            assert int(jt.flags.auto_compile_shapes_rank) == 0
        finally:
            replay.invalidate()


def test_graph_replay_folds_constant_parameter_and_mask_subgraphs():
    class MaskedBias(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = jt.array(np.arange(16, dtype="float32").reshape(4, 4))
            self.register_buffer("idx", jt.array(np.array([0, 2, 1, 3], dtype="int32")))

        def execute(self, x):
            bias = self.table[self.idx].transpose(1, 0).contiguous()
            mask = jt.zeros((4, 4), dtype="float32")
            mask[2:, :2] = -10.0
            return x + bias + mask

    with jt.flag_scope(use_cuda=0, use_acl=0, auto_graph_replay=0), jt.no_grad():
        model = MaskedBias()
        x1 = jt.array(np.ones((4, 4), dtype="float32"))
        x2 = jt.array(np.full((4, 4), 2.0, dtype="float32"))
        expected1 = model(x1).numpy()
        expected2 = model(x2).numpy()
        replay = GraphReplay(model)
        try:
            np.testing.assert_allclose(replay(x1).numpy(), expected1, rtol=1e-5, atol=1e-5)
            # Both constant branches (indexed/transposed bias and setitem mask)
            # must be folded into finished leaves so replay skips them.
            out = replay._capture.outputs[0]
            assert not out.is_finished
            # Output is (x + bias) + mask; mask (rhs of outer add) and bias (rhs of inner add)
            # must both be finished constant leaves.
            assert out._input(1).is_finished
            assert out._input(0)._input(1).is_finished
            # In-place mutation of a guarded parameter must invalidate the folded graph.
            before_captures = replay.stats["captured"]
            model.table._write_inplace(np.full((4, 4), 5.0, dtype="float32"))
            expected3 = model(x2).numpy()
            np.testing.assert_allclose(replay(x2).numpy(), expected3, rtol=1e-5, atol=1e-5)
            assert replay.stats["captured"] > before_captures
        finally:
            replay.invalidate()


def test_graph_replay_does_not_fold_unguarded_external_tensor():
    external = jt.array(np.full((4, 4), 3.0, dtype="float32"))
    external.sync(True, False)

    class UsesExternal(nn.Module):
        def execute(self, x):
            return x + (external * 2.0)

    with jt.flag_scope(use_cuda=0, use_acl=0, auto_graph_replay=0), jt.no_grad():
        model = UsesExternal()
        x = jt.array(np.ones((4, 4), dtype="float32"))
        replay = GraphReplay(model)
        try:
            np.testing.assert_allclose(replay(x).numpy(), np.full((4, 4), 7.0, dtype="float32"))
            external._write_inplace(np.full((4, 4), 10.0, dtype="float32"))
            np.testing.assert_allclose(replay(x).numpy(), np.full((4, 4), 21.0, dtype="float32"))
        finally:
            replay.invalidate()


def test_step_capture_folds_stateless_inference_constants_and_guards_mutation():
    from jittor._runtime.step_capture import StepCapture

    table = jt.array(np.arange(16, dtype="float32").reshape(4, 4))
    idx = jt.array(np.array([0, 2, 1, 3], dtype="int32"))
    jt.sync([table, idx], True, False)

    def forward(x):
        bias = table[idx].transpose(1, 0).contiguous()
        mask = jt.zeros((4, 4), dtype="float32")
        mask[2:, :2] = -10.0
        return x + bias + mask

    with jt.flag_scope(use_cuda=0, use_acl=0, auto_graph_replay=0), jt.no_grad():
        x1 = jt.array(np.ones((4, 4), dtype="float32"))
        x2 = jt.array(np.full((4, 4), 2.0, dtype="float32"))
        want1 = forward(x1).numpy()
        want2 = forward(x2).numpy()
        step = StepCapture(forward, record=False)
        try:
            # First call is eager warmup, second captures and folds constants.
            np.testing.assert_allclose(step(x1).numpy(), want1, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(step(x2).numpy(), want2, rtol=1e-5, atol=1e-5)
            assert step.stats["captured"] == 1
            out = step._capture.outputs[0]
            assert not out.is_finished
            assert out._input(1).is_finished
            assert out._input(0)._input(1).is_finished
            # In-place mutation of a folded leaf invalidates the capture.
            table._write_inplace(np.full((4, 4), 5.0, dtype="float32"))
            want3 = forward(x2).numpy()
            np.testing.assert_allclose(step(x2).numpy(), want3, rtol=1e-5, atol=1e-5)
            assert step.stats["captured"] == 2
        finally:
            step.invalidate()


def test_step_capture_checks_versions_only_for_folded_dependencies():
    from jittor._runtime.step_capture import StepCapture

    devices = [0]
    if _test_capability.check_accelerator("cuda", backend=jt).enabled:
        devices.append(1)
    for use_cuda in devices:
        with jt.flag_scope(use_cuda=use_cuda, use_acl=0, auto_graph_replay=0,
                           backend_fallback="error"), jt.no_grad():
            table = jt.full((4, 4), 2.0)
            live = jt.full((4, 4), 3.0)
            x = jt.full((4, 4), 1.0)
            jt.sync([table, live, x], bool(use_cuda), False)

            def forward(value):
                return (value + table * table) * live

            step = StepCapture(forward, record=bool(use_cuda))
            try:
                for _ in range(6):
                    np.testing.assert_array_equal(step(x).numpy(), np.full((4, 4), 15.0))
                assert {value.var_ptr for value, _, _ in step._capture.folded_leaves} == {table.var_ptr}
                live._write_inplace(np.full((4, 4), 5.0, dtype="float32"))
                np.testing.assert_array_equal(step(x).numpy(), np.full((4, 4), 25.0))
                assert step.stats["captured"] == 1
                table._write_inplace(np.full((4, 4), 4.0, dtype="float32"))
                np.testing.assert_array_equal(step(x).numpy(), np.full((4, 4), 85.0))
                assert step.stats["captured"] == 2
            finally:
                step.invalidate()
