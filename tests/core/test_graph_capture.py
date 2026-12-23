# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Recording a replay as a device graph instead of re-issuing its launches.

A replay still costs about 4 us of host time per operator -- the plan walk,
the per-operator scopes, the allocation check, the launch -- and a decode step
has of the order of a hundred operators. A recorded graph pays that once and
every later call is a single launch.

What is pinned down here is the ways it can be silently wrong, because they
all look like success: a recording that contains nothing answers with whatever
the buffer last held, and a recording whose input copy is left outside answers
the first input's result for every later one.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from _helpers import capability as _test_capability
import unittest

import numpy as np

import jittor as jt
from jittor import nn
from jittor._runtime.graph_replay import graph_replay


class _Net(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.l1 = nn.Linear(d, d)
        self.l2 = nn.Linear(d, d)

    def execute(self, x):
        return self.l2(nn.relu(self.l1(x)))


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
class TestGraphCapture(unittest.TestCase):

    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1
        jt.flags.keep_graph = 0
        self.model = _Net()
        rs = np.random.RandomState(0)
        self.feed = [jt.array(rs.randn(2, 16).astype("float32")) for _ in range(8)]
        for f in self.feed:
            f.sync(True, False)

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def _eager(self, x):
        before = jt.flags.auto_graph_replay
        jt.flags.auto_graph_replay = 0
        try:
            with jt.no_grad():
                return self.model(x).numpy().copy()
        finally:
            jt.flags.auto_graph_replay = before

    def test_supported_on_cuda(self):
        self.assertTrue(jt.graph_capture_supported())

    def test_capture_between_worker_batches_preserves_stream_order(self):
        from _helpers.child_process import run_child_script

        result = run_child_script(r"""
import numpy as np
import jittor as jt

with jt.flag_scope(use_cuda=1, async_execution=1, auto_graph_replay=0,
                   auto_flush_ops=1, async_flush_ops=1, async_min_caller_us=0), jt.no_grad():
    x = jt.ones((128, 128))
    x.sync()
    before = jt.core.async_exec_batches()
    inputs = [jt.matmul(x, x) for _ in range(4)]
    jt.sync_all(True)
    assert jt.core.async_exec_batches() > before

    with jt.flag_scope(auto_flush_ops=0):
        y = jt.matmul(inputs[-1], x)
        assert jt.core.graph_capture_begin()
        try:
            # Capture must observe even a previously materialized root.
            submitted = jt.runtime.exec_called
            jt.sync([x], False, False)
            assert jt.runtime.exec_called > submitted
            jt.sync([y], False, False)
        finally:
            graph = jt.core.graph_capture_end()
    assert graph
    try:
        jt.core.graph_launch(graph)
        before = jt.core.async_exec_batches()
        outputs = [jt.matmul(y, x) for _ in range(4)]
        jt.sync_all(True)
        assert jt.core.async_exec_batches() > before
        np.testing.assert_array_equal(outputs[-1].numpy(), np.full((128, 128), 128**3))
    finally:
        jt.core.graph_release(graph)
""", timeout=120, text=True, merge_stderr=True, without_torch_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_a_recorded_replay_answers_exactly_like_eager(self):
        replay = graph_replay(self.model)
        for x in self.feed:
            want = self._eager(x)
            with jt.no_grad():
                got = replay(x).numpy()
            np.testing.assert_array_equal(got, want)
        # The recording is taken on a later call, so by the end of eight calls
        # it has to have been used -- otherwise this test proves nothing about
        # graphs at all and would keep passing if recording never happened.
        self.assertGreater(replay.stats["graph"], 0)

    def test_float32_linear_with_large_contraction_replays(self):
        rng = np.random.default_rng(47)
        matrix = rng.standard_normal((768, 3072), dtype=np.float32) / 8
        inputs = [rng.standard_normal((2, 72, 3072), dtype=np.float32) / 8 for _ in range(2)]
        weight64 = matrix.astype(np.float64)
        reference = [x.astype(np.float64) @ weight64.T for x in inputs]
        with jt.no_grad(), jt.runtime.scope(auto_graph_replay=0, float32_matmul_precision="highest",
                                            use_tensorcore=0, cuda_allow_tf32=0):
            weight = jt.array(matrix)
            feed = [jt.array(x) for x in inputs]
            jt.sync([weight, *feed], True)
            replay = graph_replay(lambda x: nn.linear(x, weight))
            for index in range(8):
                slot = index % len(feed)
                output = replay(feed[slot])
                output.sync()
                self.assertEqual(output.location(), "device")
                self.assertEqual(output.dtype, "float32")
                np.testing.assert_allclose(output.numpy(), reference[slot], atol=2e-5, rtol=3e-5)
            self.assertGreater(replay.stats["graph"], 0)

    def test_each_input_gets_its_own_answer(self):
        # The failure this rules out is the loudest-looking and the most
        # silent: a recording re-issues fixed pointers, so if the input copy
        # were left out of the call path every launch would recompute the
        # capture-time input and hand back the same answer for ever.
        replay = graph_replay(self.model)
        for x in self.feed:
            with jt.no_grad():
                replay(x)
        answers = []
        for x in self.feed:
            with jt.no_grad():
                answers.append(replay(x).numpy().copy())
        for x, got in zip(self.feed, answers):
            np.testing.assert_array_equal(got, self._eager(x))
        self.assertGreater(len({a.tobytes() for a in answers}), 1)

    def test_the_returned_var_survives_the_next_call(self):
        replay = graph_replay(self.model)
        with jt.no_grad():
            for _ in range(5):
                replay(self.feed[0])
            held = replay(self.feed[0])
            kept = held.numpy().copy()
            replay(self.feed[1])
        np.testing.assert_array_equal(held.numpy(), kept)

    def test_invalidate_releases_the_recording(self):
        replay = graph_replay(self.model)
        with jt.no_grad():
            for _ in range(5):
                replay(self.feed[0])
        self.assertNotEqual(replay._cuda_graph, 0)
        replay.invalidate()
        self.assertEqual(replay._cuda_graph, 0)
        # And it still answers, by recapturing.
        with jt.no_grad():
            got = replay(self.feed[2]).numpy()
        np.testing.assert_array_equal(got, self._eager(self.feed[2]))

    def test_a_refused_recording_still_answers(self):
        replay = graph_replay(self.model)
        replay._graph_refused = "pretend the device said no"
        with jt.no_grad():
            for x in self.feed:
                np.testing.assert_array_equal(replay(x).numpy(), self._eager(x))
        self.assertEqual(replay.stats["graph"], 0)

    def test_copy_into_without_syncing_the_source_reads_what_is_there(self):
        a = jt.array(np.ones(8, "float32")); a.sync(True, False)
        b = jt.empty(a.shape, a.dtype); b.sync(False, False)
        b._copy_into(a, False)
        np.testing.assert_array_equal(b.numpy(), np.ones(8, "float32"))

    def test_copy_into_without_syncing_refuses_an_unexecuted_source(self):
        pending = jt.empty([8], "float32")
        dst = jt.empty([8], "float32"); dst.sync(False, False)
        with self.assertRaises(Exception):
            dst._copy_into(pending, False)


if __name__ == "__main__":
    unittest.main()
