"""Regression tests for all-negative float max/min reductions on CPU and CUDA."""
import numpy as np
import pytest
import jittor as jt


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(2, 3), (4, 3), (16, 64), (512, 8)])
def test_all_negative_float_max_min_reduce(dtype, shape):
    rng = np.random.RandomState(42)
    arr = -(rng.rand(*shape).astype(dtype) + 0.01)
    expected_max = arr.max(axis=1, keepdims=True)
    expected_min = arr.min(axis=1, keepdims=True)

    devices = [0]
    if jt.has_cuda:
        devices.append(1)

    for use_cuda in devices:
        with jt.flag_scope(use_cuda=use_cuda):
            x = jt.array(arr)
            got_max = x.max(dim=1, keepdims=True).numpy()
            got_min = x.min(dim=1, keepdims=True).numpy()
            np.testing.assert_allclose(got_max, expected_max, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(got_min, expected_min, rtol=1e-6, atol=1e-6)


def test_cross_entropy_3d_all_negative_row_weighted():
    logits_np = np.array(
        [[[-0.04509056, 0.1853654, -0.06328955, 0.00373756],
          [-0.02237703, 0.1225910, -0.10473998, 0.04069990],
          [-0.03706662, -0.09955065, 0.07972915, 0.33297400]]],
        dtype=np.float32,
    )
    target_np = np.array([[1, 0, 2, 2]], dtype=np.int64)
    weight_np = np.array([1.0, 1.0, 0.1], dtype=np.float32)

    with jt.flag_scope(use_cuda=0):
        cpu_loss = float(
            jt.nn.cross_entropy_loss(
                jt.array(logits_np), jt.array(target_np), weight=jt.array(weight_np)
            ).item()
        )
    assert np.isfinite(cpu_loss)
    if jt.has_cuda:
        with jt.flag_scope(use_cuda=1):
            cuda_loss = float(
                jt.nn.cross_entropy_loss(
                    jt.array(logits_np), jt.array(target_np), weight=jt.array(weight_np)
                ).item()
            )
        assert np.isfinite(cuda_loss)
        np.testing.assert_allclose(cuda_loss, cpu_loss, rtol=1e-5, atol=1e-5)
