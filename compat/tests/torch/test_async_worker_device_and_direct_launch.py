"""Torch-mode tests for direct-eager outstanding-device publication and multi-GPU async worker parity."""

import unittest

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import jittor as jt
from _helpers import capability as _test_capability


def _has_cuda():
    return _test_capability.check_accelerator("cuda", backend=jt).enabled


def _pending_outstanding_mask_cpu():
    """Read pending_outstanding_accelerator_devices() on CPU without device_sync."""
    with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
        arr = jt.code(
            [1], "uint64",
            cpu_header='#include "core/exec_runner.h"',
            cpu_src='@out(0) = jittor::pending_outstanding_accelerator_devices();',
        ).numpy()
    return int(arr[0])


@pytest.mark.skipif(not _has_cuda(), reason="CUDA accelerator required")
def test_direct_eager_routes_publish_outstanding_device_under_use_cuda_zero():
    """Both FastEagerCudaScope and try_eager_cuda_code must publish
    outstanding_accelerator_devices under use_cuda=0 so jt.sync_all(True) drains
    the GPU without any pending lazy graph, while allocation-only empty() must not."""
    saved_use_cuda = jt.flags.use_cuda
    default_s = torch.cuda.default_stream()
    try:
        # Warm up CPU reader + CUDA tensors/kernels first.
        _ = _pending_outstanding_mask_cpu()
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            x = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
            y = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
            with torch.no_grad():
                _ = (x + y).cpu().numpy()
                _ = F.silu(x).cpu().numpy()
                z_warm = x.clone()
                z_warm.add_(y)
                _ = z_warm.cpu().numpy()
            jt.sync_all(True)

        dev = int(x.device_id)
        bit = 1 << dev

        # 1. Allocation-only FastEagerCudaScope(dev, false) runs under use_cuda=1:
        #    torch.empty allocates directly without launching kernels and must NOT
        #    publish outstanding device work.
        jt.flags.use_cuda = 1
        jt.sync_all(True)
        assert _pending_outstanding_mask_cpu() == 0
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            exec_before = jt.flags.exec_called
            empty_t = torch.empty((1024,), device="cuda", dtype=torch.float32)
            assert empty_t.is_finished
            assert not jt.core._has_pending_graph()
            assert jt.flags.exec_called == exec_before
            assert (_pending_outstanding_mask_cpu() & bit) == 0

        jt.flags.use_cuda = 0

        # 2. FastEagerCudaScope(dev, true): in-place add_ (cuda_fast_inplace_arith_impl)
        #    and F.silu launch directly without Executor::run_sync.
        jt.sync_all(True)
        assert _pending_outstanding_mask_cpu() == 0
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            dst = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)
            dst.copy_(x)
            jt.sync_all(True)
            assert _pending_outstanding_mask_cpu() == 0

            exec_before = jt.flags.exec_called
            dst.add_(y)
            assert dst.is_finished
            assert not jt.core._has_pending_graph()
            assert jt.flags.exec_called == exec_before, "expected direct FastEagerCudaScope route"
            mask_after_fast_scope = _pending_outstanding_mask_cpu()
            assert (mask_after_fast_scope & bit) != 0, (
                f"FastEagerCudaScope did not publish device {dev} in outstanding mask: {mask_after_fast_scope:#x}"
            )
            jt.sync_all(True)
            assert _pending_outstanding_mask_cpu() == 0
            assert default_s.query()
            np.testing.assert_allclose(
                dst.cpu().numpy(), x.cpu().numpy() + y.cpu().numpy(), atol=1e-5, rtol=1e-5
            )

        # 3. try_eager_cuda_code route: binary float32 add (`x + y`) under no_grad
        #    launches directly via try_eager_cuda_code without Executor::run_sync.
        jt.sync_all(True)
        assert _pending_outstanding_mask_cpu() == 0
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            exec_before = jt.flags.exec_called
            out_add = x + y
            assert out_add.is_finished
            assert not jt.core._has_pending_graph()
            assert jt.flags.exec_called == exec_before, "expected direct try_eager_cuda_code route"
            mask_after_eager_code = _pending_outstanding_mask_cpu()
            assert (mask_after_eager_code & bit) != 0, (
                f"try_eager_cuda_code did not publish device {dev} in outstanding mask: {mask_after_eager_code:#x}"
            )
            jt.sync_all(True)
            assert _pending_outstanding_mask_cpu() == 0
            assert default_s.query()
            np.testing.assert_allclose(
                out_add.cpu().numpy(), x.cpu().numpy() + y.cpu().numpy(), atol=1e-5, rtol=1e-5
            )
    finally:
        jt.flags.use_cuda = saved_use_cuda
        jt.sync_all(True)


@pytest.mark.skipif(
    not _has_cuda() or jt.get_device_count() < 2,
    reason="At least 2 CUDA devices required",
)
def test_torch_cuda_set_device_and_stream_with_async_worker():
    """torch.cuda.set_device(1) and torch.cuda.Stream(device=1) stay isolated and
    ordered cleanly against an active async worker on device 0."""
    saved_dev = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        with jt.flag_scope(
            use_cuda=1,
            async_execution=1,
            auto_flush_ops=11,
            async_min_caller_us=0,
            auto_graph_replay=0,
            backend_fallback="error",
        ):
            rng = np.random.RandomState(29)
            x0 = torch.tensor(rng.randn(256, 256).astype("float32"), device="cuda:0")
            w0 = torch.tensor((rng.randn(256, 256) / 16.0).astype("float32"), device="cuda:0")
            x1 = torch.tensor(rng.randn(256, 256).astype("float32"), device="cuda:1")
            w1 = torch.tensor((rng.randn(256, 256) / 16.0).astype("float32"), device="cuda:1")
            jt.sync_all(True)
            torch.cuda.set_device(0)

            with jt.flag_scope(async_execution=0), torch.no_grad():
                a0, a1 = x0, x1
                for _ in range(25):
                    a1 = torch.matmul(torch.tanh(a1 * 0.5 + 0.125), w1)
                    a0 = torch.matmul(torch.tanh(a0 * 0.5 + 0.25), w0)
                ref0 = a0.cpu().numpy()
                ref1 = a1.cpu().numpy()

            with torch.no_grad():
                before = jt.core.async_exec_batches()
                a0, a1 = x0, x1
                for i in range(25):
                    a1 = torch.matmul(torch.tanh(a1 * 0.5 + 0.125), w1)
                    a0 = torch.matmul(torch.tanh(a0 * 0.5 + 0.25), w0)
                    assert torch.cuda.current_device() == 0
                    if i % 5 == 0:
                        s1 = torch.cuda.Stream(device=1)
                        assert s1.device == torch.device("cuda", 1)
                        assert torch.cuda.current_device() == 0
                        del s1
                torch.cuda.set_device(1)
                assert torch.cuda.current_device() == 1
                got0 = a0.cpu().numpy()
                got1 = a1.cpu().numpy()
                assert torch.cuda.current_device() == 1
                np.testing.assert_allclose(got0, ref0, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(got1, ref1, atol=1e-5, rtol=1e-5)
                if not (jt.core.async_exec_batches() - before):
                    pytest.skip("no sibling core in caller L3 domain to place async worker")
    finally:
        torch.cuda.set_device(saved_dev)
        jt.sync_all(True)


if __name__ == "__main__":
    unittest.main()
