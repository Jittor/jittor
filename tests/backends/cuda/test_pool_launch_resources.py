"""The NHWC max-pool launch fits device limits in forward and backward."""

import numpy as np
import pytest
import jittor as jt

from _helpers.capability import require_accelerator
from jittor.nn.functional.pooling import core_2d
from jittor.nn.functional.pooling.core_2d import _max_pool2d_nhwc


@pytest.mark.cuda
def test_wide_nhwc_pool_has_exact_values_and_gradients():
    require_accelerator('cuda')
    shape = (2, 112, 112, 64)
    data = np.arange(np.prod(shape), dtype='float32').reshape(shape) * 2**-20
    with jt.flag_scope(use_cuda=1, backend_fallback='error'):
        x = jt.array(data).start_grad()
        y = _max_pool2d_nhwc(x, 'maximum', (3, 3), (2, 2), (1, 1), 56, 56)
        gradient = jt.grad(y.sum(), x)
        jt.sync([y, gradient])
        assert y.location() == gradient.location() == 'device'
        # Strictly increasing rows/columns put every maximum at an odd
        # row and column; every selected element receives exactly one unit.
        expected = data[:, 1::2, 1::2, :].transpose(0, 3, 1, 2)
        expected_gradient = np.zeros(shape, dtype='float32')
        expected_gradient[:, 1::2, 1::2, :] = 1
        np.testing.assert_array_equal(y.numpy(), expected)
        np.testing.assert_array_equal(gradient.numpy(), expected_gradient)


@pytest.mark.cuda
def test_pool_fuses_channel_affine_relu_without_changing_rounding(monkeypatch):
    require_accelerator("cuda")
    rng = np.random.default_rng(5)
    data = rng.normal(size=(2, 65, 67, 128)).astype("float16")
    data[0, 0, :3, 0] = [np.nan, -np.inf, np.inf]
    scale = rng.normal(size=128).astype("float16")
    shift = rng.normal(size=128).astype("float16")

    with jt.no_grad(), jt.flag_scope(use_cuda=1, backend_fallback="error"):
        value = core_2d.channels_last_view(jt.array(data))
        weight, bias = jt.array(scale), jt.array(shift)
        jt.sync([value, weight, bias])

        def relu():
            dims = [0, 2, 3]
            return jt.nn.relu(value * weight.broadcast(value, dims) + bias.broadcast(value, dims))

        separate = relu()
        separate.sync()
        expected = jt.nn.max_pool2d(separate, (3, 2), stride=(2, 1), padding=(1, 0))
        expected.sync()

        calls = []
        fused = core_2d._max_pool2d_affine_relu_nhwc

        def trace(*args):
            calls.append(1)
            return fused(*args)

        monkeypatch.setattr(core_2d, "_max_pool2d_affine_relu_nhwc", trace)
        result = jt.nn.max_pool2d(relu(), (3, 2), stride=(2, 1), padding=(1, 0))
        assert calls == [1]
        result.sync()
        assert result.location() == "device"
        np.testing.assert_array_equal(result.numpy(), expected.numpy())
