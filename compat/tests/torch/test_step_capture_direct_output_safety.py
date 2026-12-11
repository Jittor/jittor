"""Regression tests for StepCapture / CUDA Graph direct-output safety."""
import numpy as np
import pytest
import torch

import jittor as jt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs are required")
def test_cudagraph_mark_step_begin_same_step_multiple_calls_preserve_outputs():
    def fn(x):
        return (x * 2.0 + 1.0).relu()

    runner = torch.compile(fn, mode="reduce-overhead")
    try:
        with torch.no_grad():
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                runner(torch.full((32, 64), float(i), device="cuda"))
            assert runner.stats["graph"] > 0 and runner.refused is None

            # Multiple calls within one cudagraph_mark_step_begin() epoch must not
            # overwrite earlier live outputs or their slice views.
            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(torch.full((32, 64), 3.0, device="cuda"))
            s1 = y1[:4]
            y2 = runner(torch.full((32, 64), 7.0, device="cuda"))
            y3 = runner(torch.full((32, 64), 11.0, device="cuda"))

            np.testing.assert_allclose(y1.cpu().numpy(), np.full((32, 64), 7.0), rtol=1e-6)
            np.testing.assert_allclose(s1.cpu().numpy(), np.full((4, 64), 7.0), rtol=1e-6)
            np.testing.assert_allclose(y2.cpu().numpy(), np.full((32, 64), 15.0), rtol=1e-6)
            np.testing.assert_allclose(y3.cpu().numpy(), np.full((32, 64), 23.0), rtol=1e-6)

            # Subsequent 1-call-per-step epochs still reuse the static output buffer.
            torch.compiler.cudagraph_mark_step_begin()
            step_a = runner(torch.full((32, 64), 2.0, device="cuda"))
            ptr_a = step_a.data_ptr()
            np.testing.assert_allclose(step_a.cpu().numpy(), np.full((32, 64), 5.0), rtol=1e-6)

            torch.compiler.cudagraph_mark_step_begin()
            step_b = runner(torch.full((32, 64), 4.0, device="cuda"))
            ptr_b = step_b.data_ptr()
            np.testing.assert_allclose(step_b.cpu().numpy(), np.full((32, 64), 9.0), rtol=1e-6)
            assert ptr_a == ptr_b
    finally:
        runner.invalidate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs are required")
def test_cudagraph_mark_step_begin_materializes_pending_lazy_consumers():
    def fn(x):
        return (x * 3.0 + 2.0).relu()

    runner = torch.compile(fn, mode="reduce-overhead")
    try:
        with torch.no_grad():
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                runner(torch.full((16, 32), float(i), device="cuda"))
            assert runner.stats["graph"] > 0 and runner.refused is None

            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(torch.full((16, 32), 2.0, device="cuda"))
            # Build a pending lazy Jittor consumer without syncing before the next step.
            z1 = jt.ops.add(y1, 100.0)

            torch.compiler.cudagraph_mark_step_begin()
            y2 = runner(torch.full((16, 32), 9.0, device="cuda"))

            np.testing.assert_allclose(z1.cpu().numpy(), np.full((16, 32), 108.0), rtol=1e-6)
            np.testing.assert_allclose(y2.cpu().numpy(), np.full((16, 32), 29.0), rtol=1e-6)
    finally:
        runner.invalidate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs are required")
def test_cudagraph_mark_step_begin_direct_output_requires_grad_mutation_does_not_corrupt_capture():
    def fn(x):
        return (x * 2.0 + 1.0).relu()

    runner = torch.compile(fn, mode="reduce-overhead")
    try:
        with torch.no_grad():
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                runner(torch.full((16, 32), float(i), device="cuda"))
            assert runner.stats["graph"] > 0 and runner.refused is None

            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(torch.full((16, 32), 3.0, device="cuda"))

        # Mutating requires_grad_ on the returned tensor must not leak into
        # the capture's internal graph_outs Var.
        y1.requires_grad_(True)
        assert y1.requires_grad is True

        with torch.no_grad():
            torch.compiler.cudagraph_mark_step_begin()
            y2 = runner(torch.full((16, 32), 5.0, device="cuda"))
            assert y2.requires_grad is False
            assert runner.refused is None
            np.testing.assert_allclose(y2.cpu().numpy(), np.full((16, 32), 11.0), rtol=1e-6)
    finally:
        runner.invalidate()
