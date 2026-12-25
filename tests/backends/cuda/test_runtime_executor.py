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


def test_accelerator_only_ops_rejected_when_cuda_disabled():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")

    rng = np.random.RandomState(20261225)
    x_np = rng.randn(2, 16).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
    b_np = rng.randn(16).astype(np.float32)

    # Materialize ambient GPU inputs first so rejection must fire before any
    # device-to-host migration in exec_runner.
    with jt.no_grad(), jt.flag_scope(use_cuda=1):
        x = jt.array(x_np).sync()
        w = jt.array(w_np).sync()
        b = jt.array(b_np).sync()
        assert x.location() == "device"

    # 1. Negative path: accelerator-only ops queued without explicit device
    #    placement while ambient use_cuda=0 must be rejected cleanly on the CPU
    #    execution path before migrating GPU inputs to host memory.
    builders = (
        ("fast_layer_norm", lambda: jt.ops.fast_layer_norm(x, w, b, 1e-5)),
        ("fast_rms_norm", lambda: jt.ops.fast_rms_norm(x, w, 1e-6)),
        ("fast_softmax", lambda: jt.ops.fast_softmax(x, -1, False)),
    )
    with jt.no_grad(), jt.flag_scope(use_cuda=0, lazy_execution=1):
        for expected_name, build in builders:
            y = build()
            assert y._producer_name() == expected_name
            with pytest.raises(RuntimeError, match=f"Accelerator-only operator {expected_name} cannot run"):
                y.sync()
            del y
            jt.gc()
            assert x.location() == "device"

    # 2. Positive path: explicit device="cuda" operands still execute these
    #    accelerator-only ops on CUDA even when ambient use_cuda=0.
    mean = x_np.mean(axis=-1, keepdims=True)
    var = x_np.var(axis=-1, keepdims=True)
    ref_ln = ((x_np - mean) / np.sqrt(var + 1e-5)) * w_np + b_np
    ref_rms = (x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6)) * w_np
    shifted = x_np - x_np.max(axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    ref_sm = exp_x / exp_x.sum(axis=-1, keepdims=True)

    with jt.no_grad(), jt.flag_scope(use_cuda=0):
        x_dev = jt.array(x_np).to(device="cuda")
        w_dev = jt.array(w_np).to(device="cuda")
        b_dev = jt.array(b_np).to(device="cuda")
        assert jt.flags.use_cuda == 0
        assert all(v.placement_backend > 0 for v in (x_dev, w_dev, b_dev))
        ln_out = jt.ops.fast_layer_norm(x_dev, w_dev, b_dev, 1e-5)
        rms_out = jt.ops.fast_rms_norm(x_dev, w_dev, 1e-6)
        sm_out = jt.ops.fast_softmax(x_dev, -1, False)
        for expected_name, out, ref in (
            ("fast_layer_norm", ln_out, ref_ln),
            ("fast_rms_norm", rms_out, ref_rms),
            ("fast_softmax", sm_out, ref_sm),
        ):
            assert out._producer_name() == expected_name
            out.sync()
            assert out.location() == "device"
            np.testing.assert_allclose(out.numpy(), ref, rtol=1e-4, atol=1e-4)

    # 3. Subsequent ambient CUDA execution remains healthy.
    with jt.no_grad(), jt.flag_scope(use_cuda=1):
        z = jt.ops.fast_layer_norm(x, w, b, 1e-5)
        z.sync()
        np.testing.assert_allclose(z.numpy(), ref_ln, rtol=1e-4, atol=1e-4)
