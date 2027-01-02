"""`torch.backends.cudnn.flags(...)`: set the switches, then put them back.

Missing entirely, so MiniMax-H3's reference path died with
`module 'torch.backends.cudnn' has no attribute 'flags'`.

What it does and does not do: it restores the attributes, it does **not**
change which kernels run. cudnn's four switches here are already settings
nothing acts on -- convolution picks its own path -- and this does not make
them act. What it buys is that the value read back inside the block is the one
that was set, and that the block is not an AttributeError.
"""
import unittest

import jittor as jt
import torch


class TestCudnnFlags(unittest.TestCase):
    def setUp(self):
        self.cudnn = torch.backends.cudnn
        self.before = (self.cudnn.enabled, self.cudnn.benchmark,
                       self.cudnn.deterministic)

    def tearDown(self):
        (self.cudnn.enabled, self.cudnn.benchmark,
         self.cudnn.deterministic) = self.before

    def test_it_exists(self):
        self.assertTrue(callable(self.cudnn.flags))

    def test_is_available_reports_the_native_library(self):
        capability = jt.capability.library("cudnn", load=True)
        self.assertFalse(capability.failed, capability.reason)
        self.assertIs(self.cudnn.is_available(), capability.enabled)
        with self.cudnn.flags(enabled=False):
            self.assertIs(self.cudnn.is_available(), capability.enabled)

    def test_values_apply_inside_the_block(self):
        with self.cudnn.flags(enabled=False, benchmark=True, deterministic=True):
            self.assertFalse(self.cudnn.enabled)
            self.assertTrue(self.cudnn.benchmark)
            self.assertTrue(self.cudnn.deterministic)

    def test_values_are_restored_after(self):
        with self.cudnn.flags(enabled=False, benchmark=True, deterministic=True):
            pass
        self.assertEqual(
            (self.cudnn.enabled, self.cudnn.benchmark, self.cudnn.deterministic),
            self.before)

    def test_an_exception_still_restores(self):
        with self.assertRaises(ValueError):
            with self.cudnn.flags(enabled=False, benchmark=True):
                raise ValueError("boom")
        self.assertEqual(
            (self.cudnn.enabled, self.cudnn.benchmark, self.cudnn.deterministic),
            self.before)

    def test_benchmark_limit_is_accepted(self):
        # torch's signature carries it; nothing here reads it, but a caller
        # passing it must not get a TypeError.
        with self.cudnn.flags(enabled=True, benchmark_limit=4):
            pass

    def test_nesting_unwinds_in_order(self):
        with self.cudnn.flags(enabled=False):
            self.assertFalse(self.cudnn.enabled)
            with self.cudnn.flags(enabled=True):
                self.assertTrue(self.cudnn.enabled)
            self.assertFalse(self.cudnn.enabled)
        self.assertEqual(self.cudnn.enabled, self.before[0])

    def test_benchmark_getter_reflects_live_runtime_and_setter_syncs(self):
        cudnn_rt = getattr(jt, "cudnn", None)
        if cudnn_rt is not None and hasattr(cudnn_rt, "get_benchmark") and hasattr(cudnn_rt, "set_benchmark"):
            saved_raw = cudnn_rt.get_benchmark()
            self.addCleanup(cudnn_rt.set_benchmark, saved_raw)
            cudnn_rt.set_benchmark(-1)
            self.assertIs(self.cudnn.benchmark, True)
            cudnn_rt.set_benchmark(0)
            self.assertIs(self.cudnn.benchmark, False)
            cudnn_rt.set_benchmark(1)
            self.assertIs(self.cudnn.benchmark, True)

            self.cudnn.benchmark = False
            self.assertEqual(cudnn_rt.get_benchmark(), 0)
            self.assertIs(self.cudnn.benchmark, False)
            self.cudnn.benchmark = True
            self.assertEqual(cudnn_rt.get_benchmark(), 1)
            self.assertIs(self.cudnn.benchmark, True)

            with self.cudnn.flags(benchmark=False):
                self.assertEqual(cudnn_rt.get_benchmark(), 0)
                self.assertIs(self.cudnn.benchmark, False)
            self.assertEqual(cudnn_rt.get_benchmark(), 1)
            self.assertIs(self.cudnn.benchmark, True)

    def test_benchmark_falls_back_when_native_cudnn_unavailable(self):
        import importlib
        from unittest import mock

        cuda_api = importlib.import_module("jittor.compat.torch.installers.cuda.api")
        with mock.patch.object(cuda_api, "_native_cudnn", return_value=None):
            self.cudnn.benchmark = False
            self.assertIs(self.cudnn.benchmark, False)
            self.cudnn.benchmark = True
            self.assertIs(self.cudnn.benchmark, True)
            with self.cudnn.flags(benchmark=False):
                self.assertIs(self.cudnn.benchmark, False)
            self.assertIs(self.cudnn.benchmark, True)

    def test_decorator_usage_reentrancy_and_exception_restore(self):
        import contextlib

        cm = self.cudnn.flags(allow_tf32=False, benchmark=True)
        self.assertIsInstance(cm, contextlib.ContextDecorator)
        self.assertTrue(callable(cm))

        orig_tf32 = self.cudnn.allow_tf32
        self.addCleanup(setattr, self.cudnn, "allow_tf32", orig_tf32)
        self.cudnn.allow_tf32 = True

        seen = []

        @self.cudnn.flags(allow_tf32=False, deterministic=True)
        def decorated(depth=0):
            seen.append((depth, self.cudnn.allow_tf32, self.cudnn.deterministic))
            if depth == 0:
                self.cudnn.allow_tf32 = True
                decorated(1)
                self.assertTrue(self.cudnn.allow_tf32)
            return depth

        # Repeated and recursive calls each apply and restore cleanly.
        self.assertEqual(decorated(), 0)
        self.assertTrue(self.cudnn.allow_tf32)
        self.assertEqual(self.cudnn.deterministic, self.before[2])
        self.assertEqual(seen, [(0, False, True), (1, False, True)])

        @self.cudnn.flags(allow_tf32=False, enabled=False)
        def failing():
            self.assertFalse(self.cudnn.allow_tf32)
            self.assertFalse(self.cudnn.enabled)
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            failing()
        self.assertTrue(self.cudnn.allow_tf32)
        self.assertEqual(self.cudnn.enabled, self.before[0])

        # Direct nested re-entry on the same instance unwinds in LIFO order.
        shared = self.cudnn.flags(allow_tf32=False)
        with shared:
            self.assertFalse(self.cudnn.allow_tf32)
            self.cudnn.allow_tf32 = True
            with shared:
                self.assertFalse(self.cudnn.allow_tf32)
            self.assertTrue(self.cudnn.allow_tf32)
        self.assertTrue(self.cudnn.allow_tf32)

        # Sibling backend context managers remain callable ContextDecorators.
        self.assertIsInstance(
            torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]),
            contextlib.ContextDecorator,
        )


if __name__ == "__main__":
    unittest.main()
