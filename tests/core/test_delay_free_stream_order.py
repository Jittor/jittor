"""Regression tests for DelayFree completion-identity tracking across CUDA streams.

Exercises real out-of-order stream completion on `DelayFree` (enabled when
`use_cuda=1` and `use_cuda_host_allocator=0`):
  - Stream S1 (slow, gated on-GPU via a 1-thread NVRTC spin kernel that does
    NOT occupy CUDA's host-callback thread) queues a read of `DelayFree` tensor
    A and deletes A, registering A's delayed-free callback on S1.
  - Stream S2 / PTDS (fast) deletes `DelayFree` tensor B and completes first.
  - Only B's dual allocation may be reclaimed; A's buffer must remain live and
    uncorrupted when a same-sized tensor C is allocated and written on the fast
    stream before S1 is released.
"""

import contextlib
import ctypes
import gc
import time
import numpy as np
import pytest

import jittor as jt


pytestmark = pytest.mark.cuda

_SPIN_GATE_SRC = r"""
extern "C" __global__ void jt_delay_free_spin_gate(unsigned long long flag_addr) {
    volatile int* flags = reinterpret_cast<volatile int*>(flag_addr);
    flags[0] = 1;
    __threadfence_system();
    unsigned long long start = clock64();
    while (flags[1] == 0) {
        if (clock64() - start > 25000000000ULL) {
            flags[2] = 1;
            __threadfence_system();
            break;
        }
    }
}
"""

_CU_MEMHOSTALLOC_PORTABLE = 0x01
_CU_MEMHOSTALLOC_DEVICEMAP = 0x02
_CU_STREAM_PER_THREAD = 2


@pytest.fixture(autouse=True)
def _require_cuda_nvrtc_streams():
    if not getattr(jt.compiler, "has_cuda", False):
        pytest.skip("CUDA backend required")
    required = (
        "_cuda_user_stream_create",
        "_cuda_user_stream_destroy",
        "_cuda_user_stream_synchronize",
        "_cuda_user_stream_get_current",
        "_cuda_user_stream_set_current",
        "_nvrtc_compile_raw_kernel",
        "_nvrtc_raw_kernel_func",
    )
    if not all(hasattr(jt.core, name) for name in required):
        pytest.skip("CUDA user-stream and NVRTC runtime required")


@contextlib.contextmanager
def _user_stream_scope(device, stream_handle):
    prev = int(jt.core._cuda_user_stream_get_current(device))
    jt.core._cuda_user_stream_set_current(device, int(stream_handle))
    try:
        yield
    finally:
        jt.core._cuda_user_stream_set_current(device, prev)


class _GpuSpinGate:
    """On-GPU single-thread stream barrier that leaves CUDA's callback thread free."""

    def __init__(self, device=0):
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.device = device
        handle_id, _, _ = jt.core._nvrtc_compile_raw_kernel(
            _SPIN_GATE_SRC, "jt_delay_free_spin_gate", [], False
        )
        func_u64, _, _ = jt.core._nvrtc_raw_kernel_func(handle_id, device)
        self.func = ctypes.c_void_p(int(func_u64))
        self.host_ptr = ctypes.c_void_p()
        rc = self.driver.cuMemHostAlloc(
            ctypes.byref(self.host_ptr),
            ctypes.c_size_t(16),
            ctypes.c_uint(_CU_MEMHOSTALLOC_PORTABLE | _CU_MEMHOSTALLOC_DEVICEMAP),
        )
        assert rc == 0 and self.host_ptr.value, f"cuMemHostAlloc failed rc={rc}"
        self.dev_ptr = ctypes.c_uint64()
        rc = self.driver.cuMemHostGetDevicePointer_v2(
            ctypes.byref(self.dev_ptr), self.host_ptr, ctypes.c_uint(0)
        )
        assert rc == 0 and self.dev_ptr.value, f"cuMemHostGetDevicePointer_v2 failed rc={rc}"
        self.flags = (ctypes.c_int * 4).from_address(self.host_ptr.value)

    def launch(self, stream_handle):
        self.flags[0] = 0
        self.flags[1] = 0
        self.flags[2] = 0
        arg0 = ctypes.c_uint64(self.dev_ptr.value)
        params = (ctypes.c_void_p * 1)(ctypes.addressof(arg0))
        rc = self.driver.cuLaunchKernel(
            self.func,
            ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(0),
            ctypes.c_void_p(int(stream_handle)),
            params,
            ctypes.c_void_p(0),
        )
        assert rc == 0, f"cuLaunchKernel failed rc={rc}"
        deadline = time.monotonic() + 5.0
        while self.flags[0] == 0:
            if time.monotonic() >= deadline:
                self.flags[1] = 1
                raise RuntimeError("GPU spin gate did not enter within 5s")
            time.sleep(0.0005)

    def release(self):
        self.flags[1] = 1

    def expired(self):
        return bool(self.flags[2])

    def close(self):
        self.flags[1] = 1
        if self.host_ptr.value:
            self.driver.cuMemFreeHost(self.host_ptr)
            self.host_ptr = ctypes.c_void_p(0)


def test_delay_free_out_of_order_stream_completion_preserves_live_buffer():
    """Fast-stream DelayFree completion must never free a still-busy slow-stream buffer."""
    with jt.flag_scope(
        use_cuda=1,
        use_cuda_host_allocator=0,
        auto_graph_replay=0,
        backend_fallback="error",
    ):
        warm_in = jt.array(np.ones((64,), dtype=np.float32)).stop_grad()
        warm_out = (warm_in + 1.0).stop_grad()
        warm_out.sync(True, False)
        del warm_in, warm_out
        jt.sync_all(True)

        gate = _GpuSpinGate(0)
        prev_stream = int(jt.core._cuda_user_stream_get_current(0))
        s_slow = int(jt.core._cuda_user_stream_create(0))
        a = b = c = out_a = None
        try:
            numel = 256 * 1024  # 1 MiB
            val_a = np.full((numel,), 13.5, dtype=np.float32)
            val_b = np.full((numel,), 27.25, dtype=np.float32)
            poison = np.full((numel,), -999.0, dtype=np.float32)

            with _user_stream_scope(0, 0):
                a = jt.array(val_a).stop_grad()
                a.sync(True, False)
                b = jt.array(val_b).stop_grad()
                b.sync(True, False)
                a_ptr = int(a._mem_ptr_now)
                b_ptr = int(b._mem_ptr_now)
                assert a_ptr != 0 and b_ptr != 0 and a_ptr != b_ptr

                gate.launch(s_slow)
                try:
                    with _user_stream_scope(0, s_slow):
                        out_a = (a + 1.0).stop_grad()
                        out_a.sync(False, False)
                        a = None
                        gc.collect()

                    b = None
                    gc.collect()
                    rc = gate.driver.cuStreamSynchronize(ctypes.c_void_p(_CU_STREAM_PER_THREAD))
                    assert rc == 0, f"cuStreamSynchronize(PTDS) failed rc={rc}"

                    c = jt.array(poison).stop_grad()
                    c.sync(False, False)
                    rc = gate.driver.cuStreamSynchronize(ctypes.c_void_p(_CU_STREAM_PER_THREAD))
                    assert rc == 0
                    c_ptr = int(c._mem_ptr_now)
                    assert c_ptr != a_ptr, (
                        f"DelayFree reclaimed still-live slow-stream buffer A ({hex(a_ptr)}) "
                        f"when fast-stream buffer B ({hex(b_ptr)}) completed first!"
                    )
                finally:
                    gate.release()

            jt.core._cuda_user_stream_synchronize(0, s_slow)
            assert not gate.expired(), "GPU spin gate timed out"

            np.testing.assert_allclose(out_a.numpy(), val_a + 1.0, atol=1e-5)
            np.testing.assert_allclose(c.numpy(), poison, atol=1e-5)
        finally:
            a = b = c = out_a = None
            gc.collect()
            jt.core._cuda_user_stream_set_current(0, prev_stream)
            jt.sync_all(True)
            jt.core._cuda_user_stream_destroy(0, s_slow)
            gate.close()


def test_delay_free_alternating_streams_repeated_out_of_order_stress():
    """Repeated out-of-order completions across two user streams stay exact and leak-free."""
    with jt.flag_scope(
        use_cuda=1,
        use_cuda_host_allocator=0,
        auto_graph_replay=0,
        backend_fallback="error",
    ):
        # Pre-warm the stream-native binary add kernel at the exact shape so
        # neither slow_s nor fast_s falls back to PTDS relay while gated.
        numel = 128 * 1024  # 512 KiB
        w = jt.array(np.ones((numel,), dtype=np.float32)).stop_grad()
        w1 = (w + 1.0).stop_grad()
        w1.sync(True, False)
        del w, w1
        jt.sync_all(True)

        gate = _GpuSpinGate(0)
        prev_stream = int(jt.core._cuda_user_stream_get_current(0))
        s1 = int(jt.core._cuda_user_stream_create(0))
        s2 = int(jt.core._cuda_user_stream_create(0))
        a = b = c = out_a = out_b = None
        seen_dual_ptrs = set()
        total_allocs = 0
        try:
            for step in range(6):
                slow_s, fast_s = (s1, s2) if (step % 2 == 0) else (s2, s1)
                val_a = np.full((numel,), float(step + 1) * 3.0, dtype=np.float32)
                val_b = np.full((numel,), float(step + 1) * 5.0, dtype=np.float32)
                poison = np.full((numel,), -100.0 - float(step), dtype=np.float32)

                with _user_stream_scope(0, fast_s):
                    a = jt.array(val_a).stop_grad()
                    a.sync(True, False)
                    b = jt.array(val_b).stop_grad()
                    b.sync(True, False)
                    a_ptr = int(a._mem_ptr_now)
                    b_ptr = int(b._mem_ptr_now)
                    seen_dual_ptrs.add(a_ptr)
                    seen_dual_ptrs.add(b_ptr)
                    total_allocs += 2

                gate.launch(slow_s)
                try:
                    with _user_stream_scope(0, slow_s):
                        out_a = (a + 1.0).stop_grad()
                        out_a.sync(False, False)
                        a = None
                        gc.collect()

                    with _user_stream_scope(0, fast_s):
                        out_b = (b + 2.0).stop_grad()
                        out_b.sync(False, False)
                        b = None
                        gc.collect()
                    jt.core._cuda_user_stream_synchronize(0, fast_s)

                    with _user_stream_scope(0, fast_s):
                        c = jt.array(poison).stop_grad()
                        c.sync(False, False)
                    jt.core._cuda_user_stream_synchronize(0, fast_s)
                    c_ptr = int(c._mem_ptr_now)
                    assert c_ptr != a_ptr
                    seen_dual_ptrs.add(c_ptr)
                    total_allocs += 1
                finally:
                    gate.release()

                jt.core._cuda_user_stream_synchronize(0, slow_s)
                assert not gate.expired()
                np.testing.assert_allclose(out_a.numpy(), val_a + 1.0, atol=1e-5)
                np.testing.assert_allclose(out_b.numpy(), val_b + 2.0, atol=1e-5)
                np.testing.assert_allclose(c.numpy(), poison, atol=1e-5)
                out_a = out_b = c = None
                gc.collect()
                jt.sync_all(True)
            # 6 steps x 3 dual allocations = 18 allocations; with completed
            # releases drained after each step, buffers must be reused instead
            # of leaking a fresh block on every iteration.
            assert total_allocs == 18
            assert len(seen_dual_ptrs) < total_allocs, (
                f"Expected DelayFree dual buffers to be reclaimed and reused across "
                f"steps, but observed {len(seen_dual_ptrs)} distinct addresses across "
                f"{total_allocs} allocations"
            )
        finally:
            a = b = c = out_a = out_b = None
            gc.collect()
            jt.core._cuda_user_stream_set_current(0, prev_stream)
            jt.sync_all(True)
            jt.core._cuda_user_stream_destroy(0, s1)
            jt.core._cuda_user_stream_destroy(0, s2)
            gate.close()
