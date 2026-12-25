"""Regression coverage for the Python convolution dispatch paths."""
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from jittor._runtime import dispatch
from jittor.nn.functional import convolution


class Index:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


@pytest.mark.parametrize("padding", [0, 1, "same", "valid"])
def test_geometry_and_gradients(padding):
    x = jt.array(np.arange(100, dtype="float32").reshape(1, 4, 5, 5))
    w = jt.ones((4, 2, 3, 3))
    b = jt.ones((4,))

    def run(stride, pad, dilation, groups):
        y = jt.nn.conv2d(x, w, b, stride, pad, dilation, groups)
        return jt.fetch_sync([y, *jt.grad(y.sum(), [x, w, b])])

    p = {"same": 1, "valid": 0}.get(padding, padding)
    expected = run(1, p, 1, 2)
    for actual in (run((1, 1), padding, (1, 1), 2),
                   run(Index(1), [Index(p), Index(p)], (Index(1), 1), Index(2))):
        for a, b_ref in zip(actual, expected):
            np.testing.assert_array_equal(a, b_ref)


@pytest.mark.parametrize("options, error, message", [
    ({"stride": (1,)}, ValueError, "must each have two entries"),
    ({"dilation": (1, 0)}, ValueError, "must be positive and padding non-negative"),
    ({"padding": -1}, ValueError, "padding non-negative"),
    ({"padding": "bad"}, RuntimeError, "Invalid padding string: 'bad'"),
    ({"padding": "same", "stride": 2}, RuntimeError, "not supported for strided"),
    ({"groups": 0}, ValueError, "groups must be a positive integer"),
    ({"groups": 3}, ValueError, "output channels must be divisible"),
    ({"groups": 2}, jt.JittorShapeError, "expected input with 4 channels"),
    ({"stride": 1.5}, TypeError, "cannot be interpreted as an integer"),
    ({}, jt.JittorShapeError, "non-positive \\(oh=0, ow=0\\)"),
])
def test_geometry_errors(options, error, message):
    with pytest.raises(error, match=message):
        jt.nn.conv2d(jt.ones((1, 2, 2, 2)), jt.ones((2, 2, 3, 3)), **options)


def test_rank_errors():
    with pytest.raises(jt.JittorShapeError, match="expected a 4-D weight"):
        jt.nn.conv2d(jt.ones((1, 2, 2, 2)), jt.ones((2, 2, 2)))
    with pytest.raises(jt.JittorShapeError, match="expected a 3-D or 4-D input"):
        jt.nn.conv2d(jt.ones((2, 2)), jt.ones((2, 2, 1, 1)))


@pytest.mark.parametrize("owner", [convolution, dispatch])
def test_kernel_selection_keeps_normalized_arguments(owner):
    x, w = jt.ones((2, 2, 4, 4)), jt.ones((2, 1, 3, 3))
    with patch.object(owner, "select_kernel", return_value=lambda *a, **kw: x) as select:
        assert jt.nn.conv2d(x, w, None, Index(1), 1, (1, 1), 2, _depthwise_fast_path=False) is x
        select.assert_called_once_with("conv2d", x, w, None, (1, 1), (1, 1), (1, 1), 2,
                                       _depthwise_fast_path=False)


def test_bias_only_gradient_keeps_filter_eligible():
    from _helpers import capability
    from jittor.nn.backends import cudnn

    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    with jt.flag_scope(use_cuda=1):
        x = jt.ones((2, 8, 5, 5), dtype="float16").stop_grad()
        w = jt.ones((8, 8, 3, 3), dtype="float16").stop_grad()
        bias = jt.ones((8,), dtype="float16").start_grad()
        jt.sync([x, w])
        with patch.object(cudnn, "_inference_filter", wraps=cudnn._inference_filter) as pack:
            y = jt.nn.conv2d(x, w, bias)
            pack.assert_called_once_with(x, w, 1)
        assert y.requires_grad
        np.testing.assert_array_equal(jt.grad(y.sum(), bias).numpy(), np.full((8,), 18))


def test_live_cudnn_lookup():
    from jittor.nn.backends import cudnn

    x = jt.ones((1, 2, 4, 4))
    w = jt.ones((3, 2, 1, 1))
    args = (x, w, None, 1, 0, 1, 1)
    with patch.object(cudnn, "get_library_ops", side_effect=[object(), None]):
        assert cudnn._supports_conv2d(*args)
        assert cudnn._try_cudnn_conv2d.__wrapped__(*args) is None


def test_frontend_in_fresh_process():
    # tests/nn is collected in native mode. Never install the shim in that worker.
    from _helpers.child_process import run_python_child

    run_python_child([__file__], check=True, env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""})


def _frontend():
    import torch
    import torch.nn.functional as functional
    from jittor.compat.torch.installers.cuda import api
    from jittor.compat.torch.installers.nn import convolution as frontend

    assert hasattr(torch, "_torch_compat_install_context")
    for d in (1, 2, 3):
        fn = getattr(functional, f"conv{d}d")
        x = torch.ones((2,) + (4,) * d)
        w = torch.ones((3, 2) + (2,) * d)
        np.testing.assert_array_equal(fn(x, w).numpy(), fn(x.unsqueeze(0), w)[0].numpy())

    class Override(torch.Tensor):
        @classmethod
        def __torch_function__(cls, fn, types, args=(), kwargs=None):
            return types

    class Wrapper(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, op, types, args, kwargs):
            return op

    layer = torch.nn.Conv2d(2, 3, 3)
    x = torch.ones((2, 2, 4, 4))
    wrapped = torch.Tensor._make_subclass(Override, x, False)
    assert functional.conv2d(wrapped, layer.weight) == (Override,)
    wrapper = torch.Tensor._make_wrapper_subclass(Wrapper, x.shape, dtype=x.dtype,
                                                   device=x.device, requires_grad=False)
    assert functional.conv2d(wrapper, layer.weight) is torch.ops.aten.conv2d.default
    with patch.object(functional, "conv2d", return_value=x):
        assert layer(x) is x
    with patch.object(layer, "_conv_forward", return_value=x):
        assert layer(x) is x
    with patch.object(frontend, "_with_batch", return_value=x):
        assert frontend.conv2d(x, layer.weight, layer.bias) is x
    with patch.object(api, "_torch_function_override", wraps=api._torch_function_override) as hook:
        frontend.conv2d(x, layer.weight, layer.bias)
        assert hook.called
    with patch.object(torch.Tensor, "__torch_function__", classmethod(lambda cls, *args: 42)):
        assert frontend.conv2d(x, layer.weight) == 42

    if torch.cuda.is_available():
        _cuda(torch, functional)


def _cuda(torch, functional):
    from jittor.nn.functional._layout import channels_last_source

    with jt.flag_scope(use_cuda=1):
        x = torch.ones((1, 8, 5, 5), device="cuda")
        w = torch.ones((8, 8, 1, 1), device="cuda")
        with torch.no_grad(), patch.object(jt.nn, "matmul", wraps=jt.nn.matmul) as gemm:
            y = jt.nn.conv2d(x, w)
            assert gemm.called and y.device.type == "cuda"
            np.testing.assert_array_equal(y.cpu().numpy(), np.full(y.shape, 8.0))
        for dtype in (torch.float16, torch.bfloat16):
            with torch.autocast("cuda", dtype=dtype):
                y = functional.conv2d(x, w)
                assert y.dtype == dtype and y.device.type == "cuda"
                np.testing.assert_array_equal(y.float().cpu().numpy(), np.full(y.shape, 8.0))
            with torch.no_grad():
                y = jt.nn.conv2d(x.to(dtype), w.to(dtype))
                assert channels_last_source(y) is not None
                assert "_jt_conv_affine" in y.__dict__
                z = functional.relu(y)
                np.testing.assert_array_equal(z.float().cpu().numpy(), np.full(z.shape, 8.0))


if __name__ == "__main__":
    _frontend()
