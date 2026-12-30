"""ACL volume transpose convolution uses native rank-sized convolution attributes."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels import neural
from jittor.backends.acl.kernels._soc import soc_name


def test_output_shape_recovers_only_valid_transpose_padding(monkeypatch):
    monkeypatch.setattr(neural, "soc_name", lambda: "Ascend910B")
    monkeypatch.setattr(neural, "supports_fp32_cube", lambda: True)
    monkeypatch.setattr(neural, "kernel_available", lambda op: op == "ConvTranspose2dBackward")
    with jt.runtime.scope(use_cuda=0):
        x, w = jt.ones((1, 2, 5, 4, 3)), jt.ones((2, 3, 2, 2, 2))
        args = ((2, 2, 2), (1, 1, 1), (1, 1, 1))
        target = (9, 6, 5)
        assert neural._volume_output_padding(x, w, target, *args) == (1, 0, 1)
        assert neural.conv_transpose3d_supported(x, w, target, *args, 1)
        for invalid in ((7, 6, 5), (10, 6, 5), (9, 6), (9, False, 5), (9., 6, 5)):
            assert not neural.conv_transpose3d_supported(x, w, invalid, *args, 1)
        assert not neural.conv_transpose3d_supported(x, w, target, *args, 3)
        assert not neural.conv_transpose3d_supported(x, w.float16(), target, *args, 1)
        assert not neural.conv_transpose3d_supported(x[0], w, target, *args, 1)
        with jt.enable_grad():
            monkeypatch.setattr(neural, "kernel_available", lambda op: False)
            assert not neural.conv_transpose3d_supported(x, w, target, *args, 1)
        monkeypatch.setattr(neural, "soc_name", lambda: "Ascend310P")
        with jt.no_grad():
            assert not neural.conv_transpose3d_supported(x, w, target, *args, 1)


def _reference(x, w, b, dy, stride, padding, dilation, groups):
    # Scatter each input into the output, and differentiate that same sum.
    y = np.zeros_like(dy, dtype=np.float64)
    dx = np.zeros_like(x, dtype=np.float64)
    dw = np.zeros_like(w, dtype=np.float64)
    channels = x.shape[1] // groups
    for n, c, *pos in np.ndindex(x.shape):
        start = c // channels * w.shape[1]
        ic = (n, c, *pos)
        for k, *offset in np.ndindex(w.shape[1:]):
            dst = tuple(i * s - p + j * d for i, s, p, j, d in zip(
                pos, stride, padding, offset, dilation))
            if any(z < 0 or z >= size for z, size in zip(dst, y.shape[2:])):
                continue
            oc = (n, start + k, *dst)
            wc = (c, k, *offset)
            y[oc] += x[ic] * w[wc]
            dx[ic] += dy[oc] * w[wc]
            dw[wc] += x[ic] * dy[oc]
    return y + b.reshape(1, -1, 1, 1, 1), dx, dw, dy.sum((0, 2, 3, 4))


@pytest.mark.parametrize("stride,pad,out_pad,dilation,groups,dtype,shape", [
    ((1, 1, 1), (0, 0, 0), (0, 0, 0), (1, 1, 1), 1, "float32", (4, 4, 4)),
    ((2, 2, 2), (1, 1, 1), (1, 0, 1), (1, 1, 1), 1, "float32", (5, 4, 5)),
    ((1, 2, 1), (0, 1, 0), (0, 1, 0), (1, 1, 1), 2, "float32", (4, 5, 4)),
    ((1, 1, 1), (0, 0, 0), (0, 0, 0), (2, 1, 2), 1, "float32", (5, 4, 5)),
    ((2, 2, 2), (1, 1, 1), (1, 0, 1), (1, 1, 1), 1, "float16", (5, 4, 5)),
])
def test_910b_volume_transpose_matches_scatter_and_gradients(
    monkeypatch, stride, pad, out_pad, dilation, groups, dtype, shape,
):
    if not capability.check_accelerator("acl", backend=jt).enabled or not soc_name().startswith("Ascend910B"):
        pytest.skip("requires Ascend 910B")
    from jittor.nn.functional import _convolution_reference
    from jittor.backends.acl.kernels.ops import conv_op as acl_conv_op

    def _forbid_ref(*args, **kwargs):
        raise AssertionError("conv_transpose3d unexpectedly fell back to _convolution_reference")

    monkeypatch.setattr(_convolution_reference, "conv_transpose3d", _forbid_ref)
    native_bwd_calls = []
    orig_bwd_prog = acl_conv_op._conv_transpose_bwd_program

    def _track_bwd(*args, **kwargs):
        native_bwd_calls.append(args)
        return orig_bwd_prog(*args, **kwargs)

    monkeypatch.setattr(acl_conv_op, "_conv_transpose_bwd_program", _track_bwd)
    rng = np.random.default_rng(73)
    np_dtype = np.float16 if dtype == "float16" else np.float32

    def values(*dims):
        return (rng.integers(-7, 8, size=dims).astype(np.float32) / 16).astype(np_dtype)

    x = values(1, 2, 3, 3, 3)
    w = values(2, 2, 2, 2, 2)
    b = values(2 * groups)
    dy = values(1, 2 * groups, *shape)
    expected = _reference(
        x.astype(np.float64), w.astype(np.float64), b.astype(np.float64),
        dy.astype(np.float64), stride, pad, dilation, groups,
    )
    tol = 2e-2 if dtype == "float16" else 1e-5
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        inputs = [jt.array(value, dtype=dtype).start_grad() for value in (x, w, b)]

        def forward():
            return jt.nn.conv_transpose3d(
                *inputs, stride=stride, padding=pad,
                output_padding=out_pad, dilation=dilation, groups=groups,
            )

        with jt.no_grad():
            inference = forward()
            inference.sync()
        with jt.enable_grad():
            y = forward()
            grads = jt.grad((y * jt.array(dy, dtype=dtype)).sum(), inputs)
        jt.sync_all(True)
        assert native_bwd_calls, "native ACL conv_transpose3d backward runner was not selected"
        for value, target in zip((inference, y, *grads), (expected[0], *expected)):
            assert value.location() == "device"
            np.testing.assert_allclose(value.float32().numpy(), target, rtol=tol, atol=tol)
