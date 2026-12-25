"""Adaptive pooling retains native shape objects and integer-like sizes."""
import numpy as np
import pytest
import jittor as jt

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_native_shape_and_numpy_integer_output_sizes(device):
    if device == "npu":
        require_accelerator("acl")
    with jt.flag_scope(use_cuda=int(device == "npu")), forbid_backend_fallbacks():
        source = np.arange(20, dtype=np.float32).reshape(1, 1, 4, 5)
        x = jt.array(source)
        for size in (x.shape[-2:], [4, 5], (np.int64(4), np.int32(5))):
            output = jt.nn.adaptive_avg_pool2d(x, size)
            gradient = jt.grad(output.sum(), x)
            output.sync()
            assert output.location() == ("device" if device == "npu" else "cpu")
            np.testing.assert_array_equal(output.numpy(), source)
            np.testing.assert_array_equal(gradient.numpy(), np.ones_like(source))
        # A NumPy scalar is also a valid integer output-size argument.
        np.testing.assert_allclose(
            jt.nn.adaptive_avg_pool2d(x, np.int64(1)).numpy(),
            source.mean(axis=(-2, -1), keepdims=True))
        for invalid in (True, (False, 2), (np.float64(2), 3)):
            with pytest.raises(ValueError, match="positive integers"):
                jt.nn.adaptive_avg_pool2d(x, invalid)


def test_adaptive_windows_replay_with_new_inputs():
    """Shape-only window metadata is safe to retain across replays."""
    shape, size = (1, 2, 5, 7), (3, 4)
    value = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    with jt.flag_scope(use_cuda=0, auto_graph_replay=0), jt.no_grad():
        step = jt.capture_step(lambda x: jt.nn.adaptive_avg_pool2d(x, size), record=False)
        try:
            for offset in range(5):
                source = value + offset
                expected = np.empty(shape[:-2] + size, dtype=source.dtype)
                for i in range(size[0]):
                    h0 = i * shape[-2] // size[0]
                    h1 = ((i + 1) * shape[-2] + size[0] - 1) // size[0]
                    for j in range(size[1]):
                        w0 = j * shape[-1] // size[1]
                        w1 = ((j + 1) * shape[-1] + size[1] - 1) // size[1]
                        expected[..., i, j] = source[..., h0:h1, w0:w1].mean(axis=(-2, -1))
                np.testing.assert_allclose(step(jt.array(source)).numpy(), expected, atol=1e-6, rtol=1e-6)
            assert step.refused is None
            assert step.stats['replayed'] >= 2
        finally:
            step.invalidate()
