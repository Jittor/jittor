"""Native multi-device async-worker device-state isolation tests (no torch shim)."""

import unittest

import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability


def _has_cuda():
    return _test_capability.check_accelerator("cuda", backend=jt).enabled


def test_scoped_thread_device_override_nesting_and_isolation():
    """ScopedThreadDeviceOverride isolates one thread without mutating global state."""
    out = jt.code(
        [7], "int32",
        cpu_header='#include "runtime/device.h"\n#include <thread>',
        cpu_src='''
        int v0 = jittor::thread_execution_device_override();
        int i0 = jittor::thread_execution_device_isolated() ? 1 : 0;
        int v1 = -99, v2 = -99, v3 = -99, other_v = -99;
        {
            jittor::ScopedThreadDeviceOverride outer(1);
            v1 = jittor::thread_execution_device_override();
            std::thread t([&] {
                other_v = jittor::thread_execution_device_override();
            });
            t.join();
            {
                jittor::ScopedThreadDeviceOverride inner(3);
                v2 = jittor::thread_execution_device_override();
                jittor::set_thread_execution_device_override(2);
                v3 = jittor::thread_execution_device_override();
            }
            if (jittor::thread_execution_device_override() != 1) v1 = -50;
        }
        int v4 = jittor::thread_execution_device_override();
        int i4 = jittor::thread_execution_device_isolated() ? 1 : 0;
        @out(0) = v0;
        @out(1) = i0;
        @out(2) = v1;
        @out(3) = other_v;
        @out(4) = v2;
        @out(5) = v3;
        @out(6) = (v4 == -2 && i4 == 0) ? 1 : 0;
        ''',
    ).numpy()
    np.testing.assert_array_equal(out, [-2, 0, 1, -2, 3, 2, 1])


@pytest.mark.skipif(
    not _has_cuda() or jt.get_device_count() < 2,
    reason="At least 2 CUDA devices required",
)
def test_multi_device_async_worker_isolates_main_thread_device_state():
    """An async worker executing foreign-device ops (device 1) must never mutate
    the main thread's current_device()/device_id or hijack newly constructed Vars;
    concurrent main-thread driver on_device(1) calls must stay isolated too."""
    saved_dev = jt.current_device()
    try:
        jt.set_device(0)
        with jt.flag_scope(
            use_cuda=1,
            async_execution=1,
            auto_flush_ops=13,
            async_min_caller_us=0,
            auto_graph_replay=0,
            backend_fallback="error",
        ):
            rng = np.random.RandomState(19)
            x0 = jt.array(rng.randn(256, 256).astype("float32"))
            w0 = jt.array((rng.randn(256, 256) / 16.0).astype("float32"))
            jt.set_device(1)
            x1 = jt.array(rng.randn(512, 512).astype("float32"))
            w1 = jt.array((rng.randn(512, 512) / 32.0).astype("float32"))
            jt.sync_all(True)
            jt.set_device(0)
            assert jt.current_device() == 0
            assert jt.flags.device_id == 0

            def run_mixed(async_on):
                observed_bad_dev = []
                observed_bad_var_dev = []
                with jt.flag_scope(async_execution=async_on), jt.no_grad():
                    before = jt.core.async_exec_batches()
                    a0, a1 = x0, x1
                    kept0, kept1 = [], []
                    for i in range(40):
                        y1 = jt.tanh(a1 * 0.5 + 0.125) + a1 * 0.0625
                        a1 = jt.matmul(y1, w1)
                        kept1.append(a1)
                        y0 = jt.tanh(a0 * 0.5 + 0.25) + a0 * 0.125
                        a0 = jt.matmul(y0, w0)
                        kept0.append(a0)
                        if jt.current_device() != 0 or jt.flags.device_id != 0:
                            observed_bad_dev.append((i, jt.current_device(), jt.flags.device_id))
                        probe = jt.ones((16, 16))
                        if probe.device_id != 0:
                            observed_bad_var_dev.append((i, probe.device_id))
                        if i % 5 == 0:
                            # Exercise native CUDA driver on_device(1) concurrently with worker.
                            h = jt.core._cuda_user_stream_create(1)
                            assert h != 0
                            jt.core._cuda_user_stream_destroy(1, h)
                            if jt.current_device() != 0 or jt.flags.device_id != 0:
                                observed_bad_dev.append(("after_stream", jt.current_device(), jt.flags.device_id))
                    ran = jt.core.async_exec_batches() - before
                    res0 = (a0 + sum(k[:1, :1] for k in kept0[-2:])).numpy()
                    res1 = (a1 + sum(k[:1, :1] for k in kept1[-2:])).numpy()
                    return res0, res1, ran, observed_bad_dev, observed_bad_var_dev

            ref0, ref1, ran_sync, bad_dev_sync, bad_var_sync = run_mixed(0)
            assert ran_sync == 0
            assert bad_dev_sync == []
            assert bad_var_sync == []

            got0, got1, ran_async, bad_dev_async, bad_var_async = run_mixed(1)
            if not ran_async:
                pytest.skip("no sibling core in caller L3 domain to place async worker")
            assert bad_dev_async == [], f"main thread observed worker device switch: {bad_dev_async}"
            assert bad_var_async == [], f"main thread Vars hijacked onto wrong device: {bad_var_async}"
            assert jt.current_device() == 0
            assert jt.flags.device_id == 0
            np.testing.assert_array_equal(got0, ref0)
            np.testing.assert_array_equal(got1, ref1)
    finally:
        jt.set_device(saved_dev if saved_dev >= 0 else 0)
        jt.sync_all(True)


@pytest.mark.skipif(
    not _has_cuda() or jt.get_device_count() < 2,
    reason="At least 2 CUDA devices required",
)
def test_set_device_drains_inflight_async_worker():
    """Calling jt.set_device(1) while an async worker batch is deterministically
    in flight on device 0 must wait for the worker first and preserve device 1."""
    saved_dev = jt.current_device()
    try:
        jt.set_device(0)
        with jt.flag_scope(
            use_cuda=1,
            async_execution=1,
            auto_flush_ops=11,
            async_min_caller_us=0,
            auto_graph_replay=0,
            backend_fallback="error",
        ):
            rng = np.random.RandomState(23)
            x0 = jt.array(rng.randn(512, 512).astype("float32"))
            w0 = jt.array((rng.randn(512, 512) / 32.0).astype("float32"))
            jt.sync_all(True)

            # Warm up kernels so cold compilation cannot mask async worker handoff.
            with jt.flag_scope(async_execution=0), jt.no_grad():
                def build_heavy(x):
                    kept = []
                    for _ in range(36):
                        y = jt.tanh(x * 0.5 + 0.25) + x * 0.125
                        # Keep an unconsumed matmul leaf per step so auto_flush()
                        # always sees a non-elementwise leaf eligible for worker handover.
                        kept.append(jt.matmul(y, w0))
                        x = jt.matmul(y, w0)
                    return x + sum(k[:1, :1] for k in kept[-2:])

                expected = build_heavy(x0).numpy()

            # Deterministic worker-in-flight rendezvous using real C++ std::atomic<int32_t>
            # objects with matching memory_order_release/acquire loads via a tiny native helper.
            import ctypes
            import os
            import subprocess
            import tempfile
            import time

            tmp_parent = "/tmp" if os.path.isdir("/tmp") else None
            with tempfile.TemporaryDirectory(dir=tmp_parent, ignore_cleanup_errors=True) as td:
                src_p = os.path.join(td, "atomic_flags.cc")
                so_p = os.path.join(td, "libatomic_flags.so")
                with open(src_p, "w", encoding="utf-8") as f:
                    f.write(
                        "#include <atomic>\n"
                        "#include <cstdint>\n"
                        "extern \"C\" std::atomic<int32_t>* alloc_flags() {\n"
                        "    auto* p = new std::atomic<int32_t>[2];\n"
                        "    p[0].store(0, std::memory_order_relaxed);\n"
                        "    p[1].store(0, std::memory_order_relaxed);\n"
                        "    return p;\n"
                        "}\n"
                        "extern \"C\" int32_t load_flag(std::atomic<int32_t>* p, int idx) {\n"
                        "    return p[idx].load(std::memory_order_acquire);\n"
                        "}\n"
                        "extern \"C\" void free_flags(std::atomic<int32_t>* p) { delete[] p; }\n"
                    )
                subprocess.run(
                    [os.environ.get("CXX", "g++"), "-std=c++14", "-shared", "-fPIC", src_p, "-o", so_p],
                    check=True,
                )
                lib = ctypes.CDLL(so_p)
                lib.alloc_flags.restype = ctypes.c_void_p
                lib.load_flag.argtypes = [ctypes.c_void_p, ctypes.c_int]
                lib.load_flag.restype = ctypes.c_int32
                lib.free_flags.argtypes = [ctypes.c_void_p]

                flags_ptr = lib.alloc_flags()
                try:
                    def slow_host_cuda_identity(inp, addr):
                        return jt.code(
                            inp.shape, inp.dtype, [inp],
                            data={"addr": addr},
                            cuda_header='#include <atomic>\n#include <chrono>\n#include <thread>\n#include "runtime/async_exec.h"',
                            cuda_src='''
                            auto* slots = reinterpret_cast<std::atomic<int32_t>*>(static_cast<uintptr_t>(data["addr"]));
                            if (jittor::on_async_worker()) {
                                slots[0].store(1, std::memory_order_release);
                                std::this_thread::sleep_for(std::chrono::milliseconds(120));
                                slots[1].store(1, std::memory_order_release);
                            }
                            cudaMemcpyAsync(out0_p, in0_p, in0->size, cudaMemcpyDeviceToDevice, 0);
                            ''',
                        )

                    # Warm-compile slow_host_cuda_identity synchronously first (flags stay 0).
                    with jt.flag_scope(async_execution=0), jt.no_grad():
                        _ = slow_host_cuda_identity(x0, int(flags_ptr)).numpy()
                    assert lib.load_flag(flags_ptr, 0) == 0 and lib.load_flag(flags_ptr, 1) == 0

                    jt.set_device(0)
                    with jt.no_grad():
                        before = jt.core.async_exec_batches()
                        cur = slow_host_cuda_identity(x0, int(flags_ptr))
                        kept = [cur]
                        for _ in range(20):
                            y = jt.tanh(cur * 0.5 + 0.25) + cur * 0.125
                            kept.append(jt.matmul(y, w0))
                            cur = jt.matmul(y, w0)
                            if lib.load_flag(flags_ptr, 0) == 1:
                                break
                        deadline = time.monotonic() + 2.0
                        while lib.load_flag(flags_ptr, 0) == 0 and time.monotonic() < deadline:
                            if jt.core.async_exec_batches() > before:
                                break
                            time.sleep(0.001)
                        if lib.load_flag(flags_ptr, 0) == 0 and jt.core.async_exec_batches() == before:
                            _ = cur.numpy()
                            if jt.core.async_exec_batches() == before:
                                pytest.skip("no sibling core in caller L3 domain to place async worker")
                        saw_inflight = (
                            lib.load_flag(flags_ptr, 0) == 1
                            and lib.load_flag(flags_ptr, 1) == 0
                        )
                        jt.set_device(1)
                        # Before calling .numpy(), jt.set_device(1) MUST have drained the worker.
                        if saw_inflight:
                            assert lib.load_flag(flags_ptr, 1) == 1, (
                                "jt.set_device(1) returned before in-flight async worker finished"
                            )
                        assert jt.current_device() == 1
                        assert jt.flags.device_id == 1
                        got = cur.numpy()
                        total_ran = jt.core.async_exec_batches() - before
                        if not total_ran:
                            pytest.skip("no sibling core in caller L3 domain to place async worker")
                        assert saw_inflight, "worker never observed in-flight before set_device(1)"
                        assert jt.current_device() == 1
                        assert jt.flags.device_id == 1
                        assert np.isfinite(got).all()
                finally:
                    jt.sync_all(True)
                    lib.free_flags(flags_ptr)

            # Repeat with standard heavy matmul chain to verify numerical parity too.
            jt.set_device(0)
            with jt.no_grad():
                before = jt.core.async_exec_batches()
                out = build_heavy(x0)
                jt.set_device(1)
                assert jt.current_device() == 1
                assert jt.flags.device_id == 1
                got2 = out.numpy()
                assert jt.current_device() == 1
                assert jt.flags.device_id == 1
                np.testing.assert_array_equal(got2, expected)
                if not (jt.core.async_exec_batches() - before):
                    pytest.skip("no sibling core in caller L3 domain to place async worker")
    finally:
        jt.set_device(saved_dev if saved_dev >= 0 else 0)
        jt.sync_all(True)


@pytest.mark.skipif(
    not _has_cuda() or jt.get_device_count() < 2,
    reason="At least 2 CUDA devices required",
)
def test_throwing_switch_hook_restores_device_on_unwind():
    """If a device switch hook throws after cudaSetDevice(target), FastEagerCudaScope's
    pre-armed DeviceSwitchGuard must still restore the previous device during unwinding."""
    saved_dev = jt.current_device()
    try:
        jt.set_device(0)
        res = jt.code(
            [3], "int32",
            cpu_header='#include "runtime/device.h"\n#include "runtime/device_state.h"\n#include <stdexcept>',
            cpu_src='''
            static bool arm_throw = false;
            auto hook = [](int dev) {
                if (arm_throw && dev == 1) {
                    arm_throw = false;
                    throw std::runtime_error("injected switch hook failure");
                }
            };
            auto& hooks = jittor::runtime_device_state().switch_hooks;
            const size_t saved_size = hooks.size();
            hooks.push_back(hook);
            int caught = 0;
            try {
                jittor::ScopedDeviceSwitchGuard guard;
                arm_throw = true;
                guard.switch_to(1, jittor::current_device());
            } catch (const std::runtime_error&) {
                caught = 1;
            }
            const int after_throw_dev = jittor::current_device();
            hooks.resize(saved_size);
            @out(0) = caught;
            @out(1) = after_throw_dev;
            @out(2) = jittor::runtime_device_state().device_id;
            ''',
        ).numpy()
        np.testing.assert_array_equal(res, [1, 0, 0])
    finally:
        jt.set_device(saved_dev if saved_dev >= 0 else 0)
        jt.sync_all(True)

if __name__ == "__main__":
    unittest.main()
