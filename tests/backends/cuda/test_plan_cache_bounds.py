# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""cuFFT and cuTT plan caches must stay bounded.

Both caches used to keep one plan per distinct shape forever, and each plan
owns device memory, so a workload that keeps meeting new shapes never stopped
growing.  The cuFFT op leaked a second plan on top of that: ``cufftCreate``
produced a handle that the following ``cufftPlanMany`` immediately overwrote
and nothing ever destroyed.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy

from _helpers import capability as _test_capability
import ctypes
import threading
import unittest

import numpy as np

import jittor as jt
from jittor.nn.legacy_complex import _fft2


cufft = getattr(jt, "cufft", None)
cutt = getattr(jt.compile_extern, "cutt", None)

_HAS_CUFFT = cufft is not None and hasattr(cufft, "cufft_plan_cache_size")
_HAS_CUTT = cutt is not None and hasattr(cutt, "cutt_plan_cache_size")


def _complex_input(batch, n1, n2):
    real = np.random.RandomState(n1 * 1000 + n2).rand(batch, n1, n2)
    return jt.array(np.stack([real, np.zeros_like(real)], axis=-1).astype("float32"))


def _reference_fft2(x):
    real = x.numpy()[..., 0]
    spectrum = np.fft.fft2(real, axes=(1, 2))
    return np.stack([spectrum.real, spectrum.imag], axis=-1)


@_test_preserve_policy(jt, 'use_cuda')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
@unittest.skipIf(not _HAS_CUFFT, "cuFFT plan cache accessors not built")
class TestCufftPlanCacheBounds(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._use_cuda = jt.introspection.policy.runtime.use_cuda
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all()
            cufft.cufft_set_plan_cache_size(32)
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=self._use_cuda))

    def test_same_shape_reuses_one_plan(self):
        cufft.cufft_set_plan_cache_size(8)
        before = cufft.cufft_plan_cache_size()
        for _ in range(4):
            _fft2(_complex_input(2, 12, 12)).sync()
        self.assertEqual(cufft.cufft_plan_cache_size(), before + 1)

    def test_many_shapes_stay_within_the_limit(self):
        cufft.cufft_set_plan_cache_size(4)
        for n in range(6, 24):
            x = _complex_input(1, n, n)
            got = _fft2(x).numpy()
            np.testing.assert_allclose(got, _reference_fft2(x), atol=1e-2,
                                       rtol=1e-2)
            self.assertLessEqual(cufft.cufft_plan_cache_size(), 4)

    def test_evicted_shape_is_rebuilt_and_still_correct(self):
        cufft.cufft_set_plan_cache_size(1)
        first = _complex_input(1, 8, 8)
        _fft2(first).sync()
        _fft2(_complex_input(1, 16, 16)).sync()   # evicts the 8x8 plan
        np.testing.assert_allclose(_fft2(first).numpy(),
                                   _reference_fft2(first), atol=1e-2, rtol=1e-2)
        self.assertEqual(cufft.cufft_plan_cache_size(), 1)


@_test_preserve_policy(jt, 'use_cuda')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestCuttPlanCacheBounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # cuTT is built on first use, so the module-level lookup above finds
        # nothing at collection and used to skip every test in this class.
        global cutt
        from _helpers.cutt import require_cutt_ops
        require_cutt_ops()
        cutt = jt.compile_extern.cutt

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._use_cuda = jt.introspection.policy.runtime.use_cuda
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all()
            cutt.cutt_set_plan_cache_size(4096)
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=self._use_cuda))

    def test_many_shapes_stay_within_the_limit(self):
        cutt.cutt_set_plan_cache_size(4)
        for n in range(3, 20):
            a = np.arange(n * (n + 1) * 2).reshape(n, n + 1, 2).astype("float32")
            got = cutt.ops.cutt_transpose(jt.array(a), (2, 0, 1)).numpy()
            np.testing.assert_allclose(got, np.transpose(a, (2, 0, 1)))
            self.assertLessEqual(cutt.cutt_plan_cache_size(), 4)

    def test_evicted_shape_is_rebuilt_and_still_correct(self):
        cutt.cutt_set_plan_cache_size(1)
        a = np.arange(4 * 5 * 6).reshape(4, 5, 6).astype("float32")
        b = np.arange(7 * 8 * 9).reshape(7, 8, 9).astype("float32")
        cutt.ops.cutt_transpose(jt.array(a), (2, 0, 1)).sync()
        cutt.ops.cutt_transpose(jt.array(b), (2, 0, 1)).sync()   # evicts the first plan
        np.testing.assert_allclose(
            cutt.ops.cutt_transpose(jt.array(a), (2, 0, 1)).numpy(),
            np.transpose(a, (2, 0, 1)))
        self.assertEqual(cutt.cutt_plan_cache_size(), 1)

    def test_a_hit_keeps_its_plan_over_older_ones(self):
        # Least recently used, not least recently created: a step that reuses
        # one transpose between others keeps that plan.
        cutt.cutt_set_plan_cache_size(2)
        a, b, c = (np.arange(n * (n + 1) * 2).reshape(n, n + 1, 2).astype("float32")
                   for n in (4, 5, 6))
        for x in (a, b, a, c):
            cutt.ops.cutt_transpose(jt.array(x), (2, 0, 1)).sync()
        before = cutt.cutt_plan_build_count()
        np.testing.assert_allclose(
            cutt.ops.cutt_transpose(jt.array(a), (2, 0, 1)).numpy(),
            np.transpose(a, (2, 0, 1)))
        self.assertEqual(cutt.cutt_plan_build_count(), before)
        cutt.ops.cutt_transpose(jt.array(b), (2, 0, 1)).sync()
        self.assertEqual(cutt.cutt_plan_build_count(), before + 1)

    def test_plan_miss_does_not_drain_an_unrelated_stream(self):
        # Compile the transpose kernel before the timeline starts. The shape is
        # different from the measured miss, so only the JIT binary is warmed.
        cutt.ops.cutt_transpose(jt.ones((2, 3, 5), "float32"), (2, 0, 1)).sync()
        jt.sync_all(True)

        # This kernel runs for long enough on Jittor's non-blocking
        # communication stream to remain pending while a cuTT plan is built on
        # the compute stream. A device-wide sync in the miss path drains it.
        delay = jt.code(
            (1,),
            "int32",
            cuda_header='''
#include "runtime/cuda_streams.h"
__global__ void cutt_plan_miss_delay(unsigned long long clocks) {
    unsigned long long start = clock64();
    while (clock64() - start < clocks) {}
}
''',
            cuda_src='''
    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream_handle(CUDA_COMMUNICATION_STREAM, 0));
    cutt_plan_miss_delay<<<1, 1, 0, stream>>>(700000000ull);
    cudaMemsetAsync(out0_p, 0, sizeof(int32), 0);
''',
        )
        delay.sync()

        runtime = ctypes.CDLL(None)
        runtime.cudaStreamQuery.argtypes = [ctypes.c_void_p]
        runtime.cudaStreamQuery.restype = ctypes.c_int
        stream = ctypes.c_void_p(jt.core._cuda_stream_handle(1, 0))
        self.assertEqual(runtime.cudaStreamQuery(stream), 600)  # cudaErrorNotReady

        before = cutt.cutt_plan_build_count()
        cutt.ops.cutt_transpose(jt.ones((37, 41, 43), "float32"), (2, 0, 1)).sync()
        self.assertEqual(cutt.cutt_plan_build_count(), before + 1)
        self.assertEqual(runtime.cudaStreamQuery(stream), 600)

    def test_cutt_user_stream_destroy_and_cross_thread_clear(self):
        cutt.cutt_clear_plan_cache(0)
        failures_before = cutt.cutt_plan_destroy_failures(0)
        a = np.arange(5 * 7 * 3, dtype="float32").reshape(5, 7, 3)

        # Warm delay helper on PTDS first (writes output so nvcc cannot DCE spin).
        def _delay_ptds(clocks):
            jt.code(
                (1,), "int32", [],
                cuda_header="""
__global__ static void jt_cutt_ptds_delay(int* out, unsigned long long clocks) {
    unsigned long long start = clock64();
    unsigned long long now = start;
    while (now - start < clocks) { now = clock64(); }
    out[0] = static_cast<int>(now - start);
}
""",
                cuda_src="""
    jt_cutt_ptds_delay<<<1, 1, 0, cudaStreamPerThread>>>(
        out0_p, static_cast<unsigned long long>(data["clocks"]));
""",
                data={"clocks": float(int(clocks))},
            ).sync(device_sync=False)

        _delay_ptds(1000)
        jt.sync_all(True)

        previous = jt.core._cuda_user_stream_get_current(0)
        s_tmp = jt.core._cuda_user_stream_create(0)
        try:
            jt.core._cuda_user_stream_set_current(0, s_tmp)
            out = cutt.ops.cutt_transpose(jt.array(a), (2, 0, 1))
            out.sync(device_sync=False)
            jt.core._cuda_user_stream_synchronize(0, s_tmp)
            jt.core._cuda_user_stream_set_current(0, previous)
            np.testing.assert_array_equal(out.numpy(), a.transpose(2, 0, 1))
        finally:
            jt.core._cuda_user_stream_set_current(0, previous)
            jt.core._cuda_user_stream_destroy(0, s_tmp)

        self.assertEqual(cutt.cutt_plan_destroy_failures(0), failures_before)

        # Cross-thread PTDS teardown: warm worker's PTDS plan first, then enqueue
        # delayed work + transpose + completion event on worker's PTDS and prove
        # the event is pending before main-thread clear and complete immediately after.
        ev = jt.core._cuda_user_event_create(0, False)
        worker_err = []
        worker_out = []
        ready_ev = threading.Event()
        clear_done = threading.Event()
        try:
            def worker():
                try:
                    with jt.flag_scope(use_cuda=1, device_id=0):
                        # Pre-materialize input and warm plan on worker PTDS before timed delay.
                        x_v = jt.array(a)
                        x_v.sync(device_sync=True)
                        w = cutt.ops.cutt_transpose(x_v, (2, 0, 1))
                        w.sync(device_sync=True)
                        _delay_ptds(500000000)
                        y = cutt.ops.cutt_transpose(x_v, (2, 0, 1))
                        y.sync(device_sync=False)
                        jt.core._cuda_user_event_record(0, ev, 0, 0)
                        ready_ev.set()
                        self.assertTrue(clear_done.wait(timeout=30.0))
                        worker_out.append(y.numpy())
                except BaseException as exc:
                    worker_err.append(exc)
                finally:
                    ready_ev.set()

            t = threading.Thread(target=worker)
            t.start()
            try:
                self.assertTrue(ready_ev.wait(timeout=30.0))
                self.assertFalse(worker_err, f"worker failed before clear: {worker_err}")
                # Worker's PTDS event must still be pending before cross-thread clear.
                self.assertFalse(jt.core._cuda_user_event_query(0, ev))
                cutt.cutt_clear_plan_cache(0)
                # Cross-thread PTDS teardown must have drained worker's PTDS stream.
                self.assertTrue(jt.core._cuda_user_event_query(0, ev))
            finally:
                clear_done.set()
                t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), "worker thread deadlocked")
            self.assertFalse(worker_err, f"worker failed: {worker_err}")
            np.testing.assert_array_equal(worker_out[0], a.transpose(2, 0, 1))
            self.assertEqual(cutt.cutt_plan_destroy_failures(0), failures_before)
        finally:
            jt.core._cuda_user_event_destroy(0, ev)


@_test_preserve_policy(jt, 'use_cuda')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestCufftStreamPlanCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cufft
        from jittor._runtime.backend_libraries import get_library
        cufft = get_library("cufft", load=True)
        if cufft is None or not hasattr(cufft, "cufft_eager_rfft_1d"):
            raise unittest.SkipTest("cuFFT eager library not built")

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._use_cuda = jt.introspection.policy.runtime.use_cuda
        self._prev_stream = jt.core._cuda_user_stream_get_current(0)
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.core._cuda_user_stream_set_current(0, self._prev_stream)
            jt.sync_all(True)
            cufft.cufft_clear_plan_cache()
            cufft.cufft_set_plan_cache_size(32)
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=self._use_cuda))

    @staticmethod
    def _cuda_rt():
        rt = ctypes.CDLL(None)
        rt.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        rt.cudaStreamCreateWithFlags.restype = ctypes.c_int
        rt.cudaStreamQuery.argtypes = [ctypes.c_void_p]
        rt.cudaStreamQuery.restype = ctypes.c_int
        rt.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        rt.cudaStreamSynchronize.restype = ctypes.c_int
        rt.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaStreamDestroy.restype = ctypes.c_int
        return rt

    @staticmethod
    def _launch_delay_fill_on_stream(var_x, stream_handle, val_f32, clocks):
        jt.code(
            (1,),
            "int32",
            [var_x],
            cuda_header="""
__global__ static void jt_cufft_stream_delay_fill(
        float* dst, int n, float val, unsigned long long clocks) {
    if (threadIdx.x == 0) {
        unsigned long long start = clock64();
        while (clock64() - start < clocks) {}
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = val;
}
""",
            cuda_src="""
    cudaStream_t s = reinterpret_cast<cudaStream_t>(
        (uint64_t(uint32_t(data["s_hi"])) << 32) | uint64_t(uint32_t(data["s_lo"])));
    jt_cufft_stream_delay_fill<<<1, 256, 0, s>>>(
        const_cast<float*>(in0_p), (int)in0->num, float(data["val"]),
        static_cast<unsigned long long>(data["clocks"]));
""",
            data={
                "s_lo": float(int(stream_handle) & 0xFFFFFFFF),
                "s_hi": float((int(stream_handle) >> 32) & 0xFFFFFFFF),
                "val": float(val_f32),
                "clocks": float(int(clocks)),
            },
        ).sync(device_sync=False)

    def test_eager_cufft_respects_active_user_stream_after_other_stream_warmup(self):
        cufft.cufft_clear_plan_cache(0)
        rt = self._cuda_rt()
        s_a = jt.core._cuda_user_stream_create(0)
        s_b = jt.core._cuda_user_stream_create(0)
        try:
            with jt.no_grad():
                # Warm R2C, C2R, and C2C plans on stream A first.
                jt.core._cuda_user_stream_set_current(0, s_a)
                warm_r = jt.zeros((128,), "float32")
                warm_r.sync(device_sync=True)
                warm_c = cufft.cufft_eager_rfft_1d(warm_r, 1.0)
                _ = cufft.cufft_eager_irfft_1d(warm_c, 128, 1.0 / 128.0)
                _ = cufft.cufft_eager_fft_real_1d(warm_r, False, 1.0)
                _ = cufft.cufft_eager_c2c_1d(warm_c, False, 1.0)
                jt.core._cuda_user_stream_synchronize(0, s_a)

                # Warm delay-fill kernel and stream-B plans outside the timed window.
                x_warm = jt.zeros((128,), "float32")
                x_warm.sync(device_sync=True)
                jt.core._cuda_user_stream_set_current(0, 0)
                self._launch_delay_fill_on_stream(x_warm, s_b, 1.0, 1000)
                jt.core._cuda_user_stream_set_current(0, s_b)
                warm_b_c = cufft.cufft_eager_rfft_1d(x_warm, 1.0)
                _ = cufft.cufft_eager_irfft_1d(warm_b_c, 128, 1.0 / 128.0)
                _ = cufft.cufft_eager_fft_real_1d(x_warm, False, 1.0)
                _ = cufft.cufft_eager_c2c_1d(warm_b_c, False, 1.0)
                jt.core._cuda_user_stream_synchronize(0, s_b)

                binds_before = cufft.cufft_stream_bind_count(0)

                # Delayed write 0 -> 1 on stream B, then run eager cuFFT on stream B.
                x = jt.zeros((128,), "float32")
                x.sync(device_sync=True)
                jt.core._cuda_user_stream_set_current(0, 0)
                self._launch_delay_fill_on_stream(x, s_b, 1.0, 350000000)
                self.assertEqual(rt.cudaStreamQuery(ctypes.c_void_p(s_b)), 600)

                jt.core._cuda_user_stream_set_current(0, s_b)
                rfft_out = cufft.cufft_eager_rfft_1d(x, 1.0)
                irfft_out = cufft.cufft_eager_irfft_1d(rfft_out, 128, 1.0 / 128.0)
                full_out = cufft.cufft_eager_fft_real_1d(x, False, 1.0)
                c2c_out = cufft.cufft_eager_c2c_1d(rfft_out, False, 1.0)
                # Eager cuFFT on stream B must stay async behind the delayed fill.
                self.assertEqual(rt.cudaStreamQuery(ctypes.c_void_p(s_b)), 600)
                # Same-stream cache hits must not rebind cufftSetStream.
                self.assertEqual(cufft.cufft_stream_bind_count(0), binds_before)

                jt.core._cuda_user_stream_synchronize(0, s_b)
                jt.core._cuda_user_stream_synchronize(0, s_a)
                jt.core._cuda_user_stream_set_current(0, 0)

                rfft_np = rfft_out.numpy()
                irfft_np = irfft_out.numpy()
                full_np = full_out.numpy()
                c2c_np = c2c_out.numpy()
                self.assertAlmostEqual(float(rfft_np[0].real), 128.0, places=3)
                np.testing.assert_allclose(irfft_np, np.ones(128, dtype="float32"), atol=1e-4, rtol=1e-4)
                self.assertAlmostEqual(float(full_np[0].real), 128.0, places=3)
                np.testing.assert_allclose(c2c_np, np.fft.fft(rfft_np), atol=1e-2, rtol=1e-2)
        finally:
            jt.core._cuda_user_stream_set_current(0, self._prev_stream)
            jt.core._cuda_user_stream_destroy(0, s_a)
            jt.core._cuda_user_stream_destroy(0, s_b)

    def test_destroying_initial_user_stream_evicts_plans_without_dangling_handle(self):
        cufft.cufft_clear_plan_cache(0)
        failures_before = cufft.cufft_plan_destroy_failures(0)
        s_tmp = jt.core._cuda_user_stream_create(0)
        try:
            with jt.no_grad():
                jt.core._cuda_user_stream_set_current(0, s_tmp)
                x = jt.ones((64,), "float32")
                x.sync(device_sync=True)
                out = cufft.cufft_eager_rfft_1d(x, 1.0)
                jt.core._cuda_user_stream_synchronize(0, s_tmp)
                self.assertAlmostEqual(float(out.numpy()[0].real), 64.0, places=3)
                self.assertEqual(cufft.cufft_plan_cache_size(0), 1)
        finally:
            jt.core._cuda_user_stream_set_current(0, self._prev_stream)
            jt.core._cuda_user_stream_destroy(0, s_tmp)

        # Destroying s_tmp must evict its cached plan before cudaStreamDestroy.
        self.assertEqual(cufft.cufft_plan_cache_size(0), 0)
        self.assertEqual(cufft.cufft_plan_destroy_failures(0), failures_before)

        # Subsequent default-stream FFT and cache clear must succeed with 0 failures.
        ref_in = _complex_input(1, 8, 8)
        got = _fft2(ref_in).numpy()
        np.testing.assert_allclose(got, _reference_fft2(ref_in), atol=1e-2, rtol=1e-2)
        cufft.cufft_clear_plan_cache(0)
        self.assertEqual(cufft.cufft_plan_destroy_failures(0), failures_before)

    def test_external_streams_serialize_workspace_and_clear_safely_after_destroy(self):
        cufft.cufft_clear_plan_cache(0)
        failures_before = cufft.cufft_plan_destroy_failures(0)
        rt = self._cuda_rt()

        ext1 = ctypes.c_void_p()
        ext2 = ctypes.c_void_p()
        self.assertEqual(rt.cudaStreamCreateWithFlags(ctypes.byref(ext1), 1), 0)
        self.assertEqual(rt.cudaStreamCreateWithFlags(ctypes.byref(ext2), 1), 0)
        try:
            with jt.no_grad():
                shape = (16, 1009)
                warm_x = jt.zeros(shape, "float32")
                warm_x.sync(device_sync=True)
                self._launch_delay_fill_on_stream(warm_x, int(ext1.value), 1.0, 1000)
                jt.core._cuda_user_stream_set_current(0, int(ext1.value))
                _ = cufft.cufft_eager_rfft_1d(warm_x, 1.0)
                self.assertEqual(rt.cudaStreamSynchronize(ext1), 0)

                builds_after_warm = cufft.cufft_plan_build_count(0)
                x1 = jt.zeros(shape, "float32")
                x2 = jt.full(shape, 2.0, "float32")
                x1.sync(device_sync=True)
                x2.sync(device_sync=True)

                jt.core._cuda_user_stream_set_current(0, 0)
                self._launch_delay_fill_on_stream(x1, int(ext1.value), 1.0, 350000000)
                self.assertEqual(rt.cudaStreamQuery(ext1), 600)

                jt.core._cuda_user_stream_set_current(0, int(ext1.value))
                o1 = cufft.cufft_eager_rfft_1d(x1, 1.0)
                self.assertEqual(rt.cudaStreamQuery(ext1), 600)

                # Switch to ext2 while ext1 is still pending; must reuse the same
                # external-tagged plan and wait on ext1's completion event.
                jt.core._cuda_user_stream_set_current(0, int(ext2.value))
                o2 = cufft.cufft_eager_rfft_1d(x2, 1.0)
                self.assertEqual(cufft.cufft_plan_build_count(0), builds_after_warm)

                # Synchronizing ext2 first must prove ext2 waited for ext1 to finish
                # (with no further work enqueued on ext1 after its FFT).
                self.assertEqual(rt.cudaStreamSynchronize(ext2), 0)
                self.assertEqual(rt.cudaStreamQuery(ext1), 0)
                jt.core._cuda_user_stream_set_current(0, 0)

                o1_np = o1.numpy()
                o2_np = o2.numpy()
                ref1 = np.fft.rfft(np.ones(shape, dtype="float32"), axis=-1)
                ref2 = np.fft.rfft(np.full(shape, 2.0, dtype="float32"), axis=-1)
                np.testing.assert_allclose(o1_np, ref1, atol=1e-2, rtol=1e-3)
                np.testing.assert_allclose(o2_np, ref2, atol=1e-2, rtol=1e-3)
        finally:
            jt.core._cuda_user_stream_set_current(0, self._prev_stream)
            self.assertEqual(rt.cudaStreamDestroy(ext1), 0)
            self.assertEqual(rt.cudaStreamDestroy(ext2), 0)

        # Clearing cache AFTER external streams were destroyed must not touch destroyed handles.
        cufft.cufft_clear_plan_cache(0)
        self.assertEqual(cufft.cufft_plan_destroy_failures(0), failures_before)

    def test_cross_thread_ptds_plan_teardown_waits_safely(self):
        cufft.cufft_clear_plan_cache(0)
        failures_before = cufft.cufft_plan_destroy_failures(0)
        warm = jt.zeros((128,), "float32")
        warm.sync(device_sync=True)
        self._launch_delay_fill_on_stream(warm, 2, 1.0, 1000)  # cudaStreamPerThread = 2
        jt.sync_all(True)

        ev = jt.core._cuda_user_event_create(0, False)
        worker_err = []
        worker_out = []
        ready_ev = threading.Event()
        clear_done = threading.Event()
        try:
            def worker():
                try:
                    with jt.flag_scope(use_cuda=1, device_id=0), jt.no_grad():
                        # Warm worker PTDS plan first so cold plan build cannot
                        # consume the delay window.
                        xw = jt.zeros((128,), "float32")
                        xw.sync(device_sync=True)
                        _ = cufft.cufft_eager_rfft_1d(xw, 1.0)
                        jt.core._cuda_user_stream_synchronize(0, 0)

                        x = jt.zeros((128,), "float32")
                        x.sync(device_sync=True)
                        self._launch_delay_fill_on_stream(x, 2, 1.0, 300000000)
                        out = cufft.cufft_eager_rfft_1d(x, 1.0)
                        jt.core._cuda_user_event_record(0, ev, 0, 0)
                        ready_ev.set()
                        self.assertTrue(clear_done.wait(timeout=30.0))
                        worker_out.append(out.numpy())
                except BaseException as exc:
                    worker_err.append(exc)
                finally:
                    ready_ev.set()

            t = threading.Thread(target=worker)
            t.start()
            try:
                self.assertTrue(ready_ev.wait(timeout=30.0))
                self.assertFalse(worker_err, f"worker failed before clear: {worker_err}")
                # Prove worker's PTDS FFT is genuinely pending before clear.
                self.assertFalse(jt.core._cuda_user_event_query(0, ev))
                cufft.cufft_clear_plan_cache(0)
                # Cross-thread PTDS teardown must have drained worker's PTDS stream.
                self.assertTrue(jt.core._cuda_user_event_query(0, ev))
            finally:
                clear_done.set()
                t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), "worker thread deadlocked")
            self.assertFalse(worker_err, f"worker failed: {worker_err}")
            self.assertAlmostEqual(float(worker_out[0][0].real), 128.0, places=3)
            self.assertEqual(cufft.cufft_plan_destroy_failures(0), failures_before)
        finally:
            jt.core._cuda_user_event_destroy(0, ev)

    def test_concurrent_clear_and_owned_stream_destroy(self):
        cufft.cufft_clear_plan_cache(0)
        failures_before = cufft.cufft_plan_destroy_failures(0)
        warm = jt.zeros((128,), "float32")
        warm.sync(device_sync=True)
        self._launch_delay_fill_on_stream(warm, 2, 1.0, 1000)
        jt.sync_all(True)

        for _ in range(8):
            s = jt.core._cuda_user_stream_create(0)
            with jt.no_grad():
                x = jt.zeros((128,), "float32")
                x.sync(device_sync=True)
                self._launch_delay_fill_on_stream(x, s, 1.0, 120000000)
                jt.core._cuda_user_stream_set_current(0, s)
                out = cufft.cufft_eager_rfft_1d(x, 1.0)
                jt.core._cuda_user_stream_set_current(0, 0)

            barrier = threading.Barrier(2)
            errors = []

            def do_clear():
                try:
                    barrier.wait(timeout=10.0)
                    cufft.cufft_clear_plan_cache(0)
                except BaseException as exc:
                    errors.append(exc)

            def do_destroy():
                try:
                    barrier.wait(timeout=10.0)
                    jt.core._cuda_user_stream_destroy(0, s)
                except BaseException as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=do_clear)
            t2 = threading.Thread(target=do_destroy)
            t1.start()
            t2.start()
            t1.join(timeout=30.0)
            t2.join(timeout=30.0)
            self.assertFalse(t1.is_alive(), "clear thread deadlocked")
            self.assertFalse(t2.is_alive(), "stream-destroy thread deadlocked")
            self.assertFalse(errors, f"concurrent teardown errors: {errors}")
            self.assertAlmostEqual(float(out.numpy()[0].real), 128.0, places=3)

        self.assertEqual(cufft.cufft_plan_cache_size(0), 0)
        self.assertEqual(cufft.cufft_plan_destroy_failures(0), failures_before)


    def test_stale_tls_owned_stream_rejected_after_cross_thread_destroy(self):
        cufft.cufft_clear_plan_cache(0)
        failures_before = cufft.cufft_plan_destroy_failures(0)
        x = jt.ones((64,), "float32")
        x.sync(device_sync=True)

        builds_before = cufft.cufft_plan_build_count(0)
        s = jt.core._cuda_user_stream_create(0)
        tls_armed = threading.Event()
        stream_destroyed = threading.Event()
        caught = []

        def worker():
            prev = jt.core._cuda_user_stream_get_current(0)
            try:
                with jt.flag_scope(use_cuda=1, device_id=0), jt.no_grad():
                    jt.core._cuda_user_stream_set_current(0, s)
                    tls_armed.set()
                    self.assertTrue(stream_destroyed.wait(timeout=30.0))
                    # Stream `s` was destroyed and pruned on the main thread
                    # before any plan was acquired for `s`; stale TLS must
                    # still be rejected by runtime live-generation validation.
                    try:
                        cufft.cufft_eager_rfft_1d(x, 1.0)
                    except Exception as exc:
                        caught.append(exc)
            finally:
                jt.core._cuda_user_stream_set_current(0, prev)
                tls_armed.set()

        t = threading.Thread(target=worker)
        t.start()
        try:
            self.assertTrue(tls_armed.wait(timeout=30.0))
            jt.core._cuda_user_stream_destroy(0, s)
            # Perform >64 create/destroy cycles while the worker stays blocked
            # so `s`'s entry in `retired_owned_stream_tags` is pruned before
            # the worker attempts acquisition with its stale TLS handle.
            for _ in range(70):
                s_churn = jt.core._cuda_user_stream_create(0)
                jt.core._cuda_user_stream_destroy(0, s_churn)
        finally:
            stream_destroyed.set()
            t.join(timeout=30.0)
        self.assertFalse(t.is_alive(), "worker thread deadlocked")
        self.assertEqual(len(caught), 1, f"expected stale TLS rejection, got {caught}")
        self.assertRegex(
            str(caught[0]),
            r"Cannot use cuFFT on a CUDA stream.*(destroyed|retired)",
        )
        self.assertEqual(cufft.cufft_plan_build_count(0), builds_before)
        self.assertEqual(cufft.cufft_plan_cache_size(0), 0)
        self.assertEqual(cufft.cufft_plan_destroy_failures(0), failures_before)

if __name__ == "__main__":
    unittest.main()
