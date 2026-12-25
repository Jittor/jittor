"""Runtime-owned executor access from Python-generated CUDA code."""

from _helpers import capability as _test_capability

import numpy as np
import pytest


def test_unique_generated_cuda_uses_runtime_executor_allocator():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    data = np.array([4, 1, 4, 2, 1, 3], dtype=np.int32)
    reference, inverse, counts = np.unique(data, return_inverse=True, return_counts=True)
    with jt.flag_scope(use_cuda=1):
        values, actual_inverse, actual_counts = jt.unique(
            jt.array(data), return_inverse=True, return_counts=True
        )
        values.sync()
        assert values.device_id == 0
        assert values.location() == "device"
        np.testing.assert_array_equal(values.numpy(), reference)
        np.testing.assert_array_equal(actual_inverse.numpy(), inverse)
        np.testing.assert_array_equal(actual_counts.numpy(), counts)


def test_scatter_add_on_deferred_dynamic_shape_cuda():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    with jt.flag_scope(use_cuda=1, lazy_execution=1):
        mask = jt.array([1, 0, 1, 1, 0, 1], dtype="bool")
        dyn_idx = jt.where(mask)[0]
        assert any(s < 0 for s in dyn_idx.uncertain_shape)
        counts = dyn_idx * 0
        indices = jt.array([0, 2, 1, 2, 3, 0], dtype="int32")
        ones = jt.ones((6,), dtype=counts.dtype)
        # Out-of-place and in-place scatter_add onto a deferred dynamic-shape target
        out = jt.scatter(counts, 0, indices, ones, reduce="add")
        jt.scatter_(counts, 0, indices, ones, reduce="add")
        expected = np.array([2, 1, 2, 1], dtype=np.int32)
        np.testing.assert_array_equal(out.numpy(), expected)
        np.testing.assert_array_equal(counts.numpy(), expected)


def _fast_op_references(x_np, w_np, b_np, ln_eps=1e-5, rms_eps=1e-6):
    mean = x_np.mean(axis=-1, keepdims=True)
    var = ((x_np - mean) ** 2).mean(axis=-1, keepdims=True)
    ln_ref = ((x_np - mean) / np.sqrt(var + ln_eps)) * w_np + b_np
    rms_ref = (x_np / np.sqrt((x_np ** 2).mean(axis=-1, keepdims=True) + rms_eps)) * w_np
    shifted = x_np - x_np.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    sm_ref = ex / ex.sum(axis=-1, keepdims=True)
    return ln_ref, rms_ref, sm_ref


def test_accelerator_only_ops_rejected_when_cuda_disabled():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    rng = np.random.RandomState(0)
    x_np = rng.randn(2, 16).astype(np.float32)
    w_np = (1.0 + 0.1 * rng.randn(16)).astype(np.float32)
    b_np = (0.1 * rng.randn(16)).astype(np.float32)
    ln_ref, rms_ref, sm_ref = _fast_op_references(x_np, w_np, b_np)

    # Construct and flush all three accelerator-only ops directly while
    # accelerator execution is disabled (`use_cuda=0`). Each must fail cleanly
    # in exec_runner instead of launching a device kernel on host memory.
    with jt.no_grad(), jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0, async_flush_ops=0):
        x = jt.array(x_np).sync()
        w = jt.array(w_np).sync()
        b = jt.array(b_np).sync()
        assert x.placement_backend == -1
        pending = [
            ("fast_layer_norm", jt.ops.fast_layer_norm(x, w, b, 1e-5)),
            ("fast_rms_norm", jt.ops.fast_rms_norm(x, w, 1e-6)),
            ("fast_softmax", jt.ops.fast_softmax(x, -1, False)),
        ]
        for expected_name, y in pending:
            assert y._producer_name() == expected_name
            assert not y.is_finished
            with pytest.raises(RuntimeError, match=rf"Accelerator-only operator\s+{expected_name}\b"):
                y.sync()

    # Subsequent CUDA execution must remain healthy for every operator.
    with jt.no_grad(), jt.flag_scope(use_cuda=1):
        recovered = [
            (jt.ops.fast_layer_norm(x, w, b, 1e-5), ln_ref),
            (jt.ops.fast_rms_norm(x, w, 1e-6), rms_ref),
            (jt.ops.fast_softmax(x, -1, False), sm_ref),
        ]
        for z, ref in recovered:
            z.sync()
            assert z.location() == "device"
            np.testing.assert_allclose(z.numpy(), ref, rtol=1e-5, atol=1e-5)


def test_accelerator_only_ops_allowed_on_explicit_cuda_tensors_when_use_cuda_disabled():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    rng = np.random.RandomState(1)
    x_np = rng.randn(2, 16).astype(np.float32)
    w_np = (1.0 + 0.1 * rng.randn(16)).astype(np.float32)
    b_np = (0.1 * rng.randn(16)).astype(np.float32)
    ln_ref, rms_ref, sm_ref = _fast_op_references(x_np, w_np, b_np)

    # Tensors with explicit CUDA placement must still execute accelerator-only
    # ops on CUDA even when the ambient use_cuda flag is 0.
    with jt.no_grad(), jt.flag_scope(use_cuda=0):
        x = jt.array(x_np).cuda(0).sync()
        w = jt.array(w_np).cuda(0).sync()
        b = jt.array(b_np).cuda(0).sync()
        assert x.placement_backend > 0 and w.placement_backend > 0 and b.placement_backend > 0
        with jt.flag_scope(lazy_execution=1, auto_flush_ops=0, async_flush_ops=0):
            ops_and_refs = [
                ("fast_layer_norm", jt.ops.fast_layer_norm(x, w, b, 1e-5), ln_ref),
                ("fast_rms_norm", jt.ops.fast_rms_norm(x, w, 1e-6), rms_ref),
                ("fast_softmax", jt.ops.fast_softmax(x, -1, False), sm_ref),
            ]
            for expected_name, y, _ in ops_and_refs:
                assert y._producer_name() == expected_name
        for _, y, ref in ops_and_refs:
            y.sync()
            assert y.location() == "device"
            assert y.device_id == 0
            np.testing.assert_allclose(y.numpy(), ref, rtol=1e-5, atol=1e-5)
