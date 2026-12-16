"""Depthwise signal convolution and its two adjoints against FP32 sums."""

import jittor as jt
import numpy as np
import pytest

from _helpers import capability


@pytest.mark.parametrize("cuda", [False, pytest.param(True, marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("batch,width,kernel,padding,stride,dilation,transposed", [
    (1, 512, 4, 3, 1, 1, True),
    (1, 129, 3, 1, 1, 1, False),
    (2, 129, 3, 1, 1, 1, False),
    (2, 257, 5, 2, 2, 2, True),
    (1, 7, 3, 0, 1, 1, False),
])
def test_depthwise_signal_gradients(cuda, dtype, batch, width, kernel, padding,
                                    stride, dilation, transposed):
    if cuda:
        capability.require_accelerator("cuda")
    channels = 17
    rng = np.random.default_rng(478)
    # Dyadic operands keep the short dot products exact in all three dtypes.
    def values(shape):
        return rng.integers(-3, 4, size=shape).astype(np.float32) / 8

    data = values((batch, channels, width))
    filters = values((channels, 1, kernel))
    length = (width + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    dy = values((batch, channels, length))
    y = np.zeros_like(dy)
    dx = np.zeros_like(data)
    dw = np.zeros_like(filters)
    for k in range(kernel):
        pos = np.arange(length) * stride + k * dilation - padding
        valid = (pos >= 0) & (pos < width)
        idx = pos[valid]
        tap = filters[:, :, k]
        y[:, :, valid] += data[:, :, idx] * tap
        dx[:, :, idx] += dy[:, :, valid] * tap
        dw[:, 0, k] = (data[:, :, idx] * dy[:, :, valid]).sum(axis=(0, 2))

    with jt.flag_scope(use_cuda=int(cuda), amp_reg=0, backend_fallback="error"):
        if transposed:
            x = jt.array(data.swapaxes(1, 2).copy()).cast(dtype).transpose(0, 2, 1)
        else:
            x = jt.array(data).cast(dtype)
        w = jt.array(filters).cast(dtype)
        result = jt.nn.conv1d(x, w, padding=padding, stride=stride,
                              dilation=dilation, groups=channels)
        grads = jt.grad((result * jt.array(dy).cast(dtype)).sum(), [x, w])
        jt.sync([result, *grads], device_sync=True)
        for actual, expected in zip([result, *grads], [y, dx, dw]):
            if cuda:
                assert actual.location() == "device"
            assert str(actual.dtype) == dtype
            np.testing.assert_allclose(actual.float32().numpy(), expected,
                                       atol=0, rtol=0.004 if dtype == "bfloat16" else 0)
