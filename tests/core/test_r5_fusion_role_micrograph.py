"""Small plan reuse must preserve graph ownership and stream ordering."""

import numpy as np
import pytest

import jittor as jt
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests, onlyCUDA


def chain(x, n):
    for _ in range(n):
        x = x.abs()
    return x


def stats():
    return tuple(jt.core._micro_graph_cache_stats())


@pytest.fixture(autouse=True)
def clean_cache():
    jt.sync_all(True)
    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    jt.core._exec_plan_cache_clear()
    try:
        yield
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()


class TestMicroGraph(JittorTestCase):
    def test_producer_roles(self, device):
        with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
            x = jt.ones((4, 16)).sync(True)
            outputs = [x.abs(), jt.ones(1).broadcast((4, 16)), x.sum(1), jt.empty((4, 16))]
            before = jt.flags.exec_called
            self.assertEqual([jt.core._fusion_role(y) for y in outputs], [1, 1, 1, 0])
            self.assertEqual(jt.flags.exec_called, before)

    def test_hits_and_size_boundary(self, device):
        values = np.arange(-64, 64, dtype=np.float32)
        x = jt.array(values).stop_grad().sync(True)
        for n in (2, 4, 6, 8):
            jt.core._exec_plan_cache_set_config(0, 512, 2048)
            expected_stop = chain(x, n).sync(True).is_stop_grad()
            jt.core._exec_plan_cache_set_config(1, 512, 2048)
            jt.core._exec_plan_cache_clear()
            for _ in range(10):
                y = chain(x, n).sync(True)
            hits, misses, _ = stats()
            self.assertGreater(hits, 0)
            self.assertGreater(misses, 0)
            self.assertTrue(x.is_stop_grad())
            self.assertEqual(y.is_stop_grad(), expected_stop)
            np.testing.assert_array_equal(y.numpy(), np.abs(values))
        jt.core._exec_plan_cache_clear()
        self.assertEqual(stats(), (0, 0, 0))
        for n in (9, 32):
            chain(x, n).sync(True)
        self.assertEqual(stats(), (0, 0, 2))

    def test_aliases_and_cache_reset(self, device):
        x = jt.array([-2., 3.]).sync(True)
        y = jt.array([1., -1.]).sync(True)
        for _ in range(10):
            (x + x).abs().sync(True)
        hits = stats()[0]
        self.assertGreater(hits, 0)
        z = (x + y).abs().sync(True)
        self.assertEqual(stats()[0], hits)
        np.testing.assert_array_equal(z.numpy(), [1., 2.])
        jt.core._exec_plan_cache_clear()
        (x + x).abs().sync(True)
        self.assertEqual(stats()[0], 0)

    def test_bypass(self, device):
        x = jt.array([-2., 3.]).sync(True)
        for _ in range(10):
            chain(x, 2).sync(True)
        hits, _, bypass = stats()
        for _ in range(2):
            side = x.abs()
            y = chain(x, 2)
            y._add_dependency([side])
            y.sync(True)
        self.assertEqual(stats()[0], hits)
        self.assertGreater(stats()[2], bypass)
        bypass = stats()[2]
        jt.core.step_trace_start(1)
        try:
            chain(x, 2).sync(True)
        finally:
            jt.core.step_trace_stop()
            jt.core.step_trace_clear()
        self.assertEqual(stats()[0], hits)
        self.assertGreater(stats()[2], bypass)
        jt.core._exec_plan_cache_set_config(0, 512, 2048)
        bypass = stats()[2]
        chain(x, 2).sync(True)
        self.assertEqual(stats()[0], hits)
        self.assertGreater(stats()[2], bypass)

    def test_kept_graph_bypasses_hot_entry(self, device):
        x = jt.array([-2., 3.]).sync(True)
        for _ in range(10):
            chain(x, 2).sync(True)
        hits, _, bypass = stats()
        self.assertGreater(hits, 0)
        with jt.flag_scope(keep_graph=1):
            y = chain(x, 2).sync(True)
        try:
            self.assertEqual(stats()[0], hits)
            self.assertGreater(stats()[2], bypass)
        finally:
            y._release_kept()

    @onlyCUDA
    def test_user_stream(self, device):
        dev = jt.current_device()
        prev = jt.core._cuda_user_stream_get_current(dev)
        stream = jt.core._cuda_user_stream_create(dev)
        try:
            jt.core._cuda_user_stream_set_current(dev, stream)
            for i in range(10):
                values = np.arange(-128, 128, dtype=np.float32) + i
                x = jt.array(values).stop_grad().sync()
                y = chain(x, 4).sync()
                np.testing.assert_array_equal(y.numpy(), np.abs(values))
            self.assertGreater(stats()[0], 0)
        finally:
            jt.core._cuda_user_stream_set_current(dev, prev)
            jt.core._cuda_user_stream_destroy(dev, stream)

    def test_gradients_and_fresh_inputs(self, device):
        for i in range(10):
            values = np.array([-2. - i, 3. + i], dtype=np.float32)
            x = jt.array(values).start_grad().sync(True)
            y = chain(x, 4).sync(True)
            self.assertFalse(y.is_stop_grad())
            np.testing.assert_array_equal(y.numpy(), np.abs(values))
            np.testing.assert_array_equal(jt.grad(y.sum(), x).numpy(), np.sign(values))
        self.assertGreater(stats()[0], 0)


instantiate_device_type_tests(TestMicroGraph, globals(), only_for=("cpu", "cuda"))
