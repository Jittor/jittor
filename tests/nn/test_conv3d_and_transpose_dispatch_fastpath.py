"""Regression coverage for conv3d/conv_transpose/conv1d dispatch fast paths."""
import os
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from jittor._runtime import dispatch
from jittor.nn.functional import convolution


class _IndexArg:
    __slots__ = ("_value",)

    def __init__(self, value):
        self._value = int(value)

    def __index__(self):
        return self._value

    def __repr__(self):
        return f"_IndexArg({self._value!r})"


class SizeTuple(tuple):
    """Tuple subclass mirroring torch.Size for normalization tests."""


def test_conv3d_geometry_and_gradients():
    x = jt.array(np.arange(1 * 4 * 3 * 3 * 3, dtype="float32").reshape(1, 4, 3, 3, 3))
    w = jt.ones((4, 2, 2, 2, 2))
    b = jt.ones((4,))

    def run(stride, pad, dilation, groups):
        y = jt.nn.conv3d(x, w, b, stride, pad, dilation, groups)
        return jt.fetch_sync([y, *jt.grad(y.sum(), [x, w, b])])

    expected = run(1, 1, 1, 2)
    for actual in (
        run((1, 1, 1), (1, 1, 1), (1, 1, 1), 2),
        run(_IndexArg(1), [_IndexArg(1), _IndexArg(1), _IndexArg(1)], (_IndexArg(1), 1, 1), _IndexArg(2)),
    ):
        for a, b_ref in zip(actual, expected):
            np.testing.assert_allclose(a, b_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("options, error, message", [
    ({"stride": (1, 1)}, ValueError, "positive kernel, stride and dilation"),
    ({"dilation": (1, 0, 1)}, ValueError, "positive kernel, stride and dilation"),
    ({"padding": -1}, ValueError, "nonnegative padding"),
    ({"groups": 0}, ValueError, "groups must be a positive integer"),
    ({"groups": 3}, jt.JittorShapeError, "channel mismatch"),
    ({"stride": 1.5}, TypeError, "cannot be interpreted as an integer"),
    ({}, jt.JittorShapeError, "conv3d output is non-positive"),
])
def test_conv3d_geometry_errors(options, error, message):
    with pytest.raises(error, match=message):
        jt.nn.conv3d(jt.ones((1, 2, 2, 2, 2)), jt.ones((2, 2, 3, 3, 3)), **options)


@pytest.mark.parametrize("owner", [convolution, dispatch])
def test_conv3d_kernel_selection_keeps_normalized_arguments(owner):
    x, w = jt.ones((1, 2, 4, 4, 4)), jt.ones((2, 1, 3, 3, 3))
    with patch.object(owner, "select_kernel", return_value=lambda *a: x) as select:
        assert jt.nn.conv3d(x, w, None, _IndexArg(1), 1, (1, 1, 1), 2) is x
        select.assert_called_once_with("conv3d", x, w, (1, 1, 1), (1, 1, 1), (1, 1, 1), 2)


@pytest.mark.parametrize("dilation", [2, (2,), [2], SizeTuple((2,))])
def test_conv1d_same_padding_with_sequence_dilation(dilation):
    x = jt.ones((1, 2, 8))
    w = jt.ones((3, 2, 3))
    expected = jt.nn.conv1d(x, w, padding="same", dilation=2).numpy()
    actual = jt.nn.conv1d(x, w, padding="same", dilation=dilation).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("groups", [1, 2])
def test_conv_transpose2d_accepts_tuple_subclasses(groups):
    x = jt.ones((1, 4, 4, 4))
    w = jt.ones((4, 4 // groups, 3, 3))
    ref = jt.nn.conv_transpose2d(
        x, w, stride=(2, 2), padding=(1, 1), output_padding=(1, 1),
        groups=groups, dilation=(1, 1),
    ).numpy()
    got = jt.nn.conv_transpose2d(
        x, w,
        stride=SizeTuple((2, 2)),
        padding=SizeTuple((1, 1)),
        output_padding=SizeTuple((1, 1)),
        groups=groups,
        dilation=SizeTuple((1, 1)),
    ).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_live_cudnn_lookup_for_conv3d_and_transposed():
    from jittor.nn.backends import cudnn

    x2 = jt.ones((1, 2, 4, 4))
    w2 = jt.ones((2, 3, 3, 3))
    t2_args = (x2, w2, None, SizeTuple((2, 2)), SizeTuple((1, 1)),
               SizeTuple((0, 0)), SizeTuple((1, 1)), 1)
    with patch.object(cudnn, "get_library_ops", side_effect=[object(), None]):
        assert cudnn._supports_conv_transpose2d(*t2_args)
        assert cudnn._try_cudnn_conv_transpose2d.__wrapped__(*t2_args) is None

    x3 = jt.ones((1, 2, 4, 4, 4))
    w3 = jt.ones((3, 2, 3, 3, 3))
    c3_args = (x3, w3, (1, 1, 1), (1, 1, 1), (1, 1, 1), 1)
    with patch.object(cudnn, "get_library_ops", side_effect=[object(), None]):
        assert cudnn._supports_conv3d(*c3_args)
        assert cudnn._try_cudnn_conv3d.__wrapped__(*c3_args) is None

    # Non-overlapping patch helper must gracefully return None when cudnn ops disappear.
    xp = jt.ones((1, 8, 4, 4, 4), dtype="float16").stop_grad()
    wp = jt.ones((8, 8, 2, 2, 2), dtype="float16").stop_grad()
    with patch.object(cudnn, "get_library_ops", return_value=None):
        assert cudnn._conv3d_nonoverlapping_patches(xp, wp, (2, 2, 2), (0, 0, 0), (1, 1, 1), 1) is None

    w3t = jt.ones((2, 3, 3, 3, 3))
    t3_args = (x3, w3t, (6, 6, 6), (2, 2, 2), (1, 1, 1), (1, 1, 1), 1)
    with patch.object(cudnn, "get_library_ops", side_effect=[object(), None]):
        assert cudnn._supports_conv_transpose3d(*t3_args)
        assert cudnn._try_cudnn_conv_transpose3d.__wrapped__(*t3_args) is None


def test_conv3d_fp16_safe_env_fallback():
    from jittor.nn.backends import cudnn

    seen = []

    def fake_op(x, w, *args):
        seen.append((str(x.dtype), str(w.dtype), args))
        return jt.ones((1, 2, 2, 2, 2), dtype=x.dtype)

    x = jt.ones((1, 2, 2, 2, 2), dtype="bfloat16")
    w = jt.ones((2, 2, 1, 1, 1), dtype="bfloat16")
    with patch.dict(os.environ, {"JITTOR_CUDNN3D_HALF_NATIVE": "0"}):
        assert cudnn._cudnn3d_half_fallback_enabled()
        y = cudnn._cudnn_conv3d_fp16_safe(fake_op, x, w, 1, 1, 1)
    with patch.dict(os.environ, {"JITTOR_CUDNN3D_HALF_NATIVE": "1"}):
        assert not cudnn._cudnn3d_half_fallback_enabled()
    env_unset = {k: v for k, v in os.environ.items() if k != "JITTOR_CUDNN3D_HALF_NATIVE"}
    with patch.dict(os.environ, env_unset, clear=True):
        assert not cudnn._cudnn3d_half_fallback_enabled()
    assert str(y.dtype) == "bfloat16"
    assert seen == [("float32", "float32", (1, 1, 1))]

    # Replacing os.environ entirely must still be observed.
    with patch.object(os, "environ", {"JITTOR_CUDNN3D_HALF_NATIVE": "0"}):
        assert cudnn._cudnn3d_half_fallback_enabled()


def test_cuda_native_selection_and_nonoverlapping_patch_parity():
    from _helpers import capability
    from jittor.nn.backends import cudnn

    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    capability.require_library("cudnn")
    with jt.flag_scope(use_cuda=1):
        x3 = jt.ones((1, 8, 4, 4, 4), dtype="float16").stop_grad()
        w3 = jt.ones((8, 8, 2, 2, 2), dtype="float16").stop_grad()
        # Eligible non-overlapping patch geometry should match CPU/standard conv3d.
        y_patch = jt.nn.conv3d(x3, w3, None, 2, 0, 1, 1)
        np.testing.assert_allclose(y_patch.float32().numpy(), np.full((1, 8, 2, 2, 2), 64.0), rtol=1e-3, atol=1e-3)

        # Native selection followed by unavailable library ops falls back cleanly.
        x_f = jt.ones((1, 2, 4, 4, 4), dtype="float32")
        w_f = jt.ones((2, 2, 3, 3, 3), dtype="float32")
        kernel = dispatch.select_kernel("conv3d", x_f, w_f, (1, 1, 1), (1, 1, 1), (1, 1, 1), 1)
        assert kernel is cudnn._try_cudnn_conv3d.__wrapped__
        with patch.object(cudnn, "get_library_ops", return_value=None):
            assert kernel(x_f, w_f, (1, 1, 1), (1, 1, 1), (1, 1, 1), 1) is None

        x2 = jt.ones((1, 2, 4, 4), dtype="float32")
        w2 = jt.ones((2, 2, 3, 3), dtype="float32")
        tk = dispatch.select_kernel("conv_transpose2d", x2, w2, None, (2, 2), (1, 1), (0, 0), (1, 1), 1)
        assert tk is cudnn._try_cudnn_conv_transpose2d.__wrapped__
        with patch.object(cudnn, "get_library_ops", return_value=None):
            assert tk(x2, w2, None, (2, 2), (1, 1), (0, 0), (1, 1), 1) is None


def test_frontend_kwargs_and_transpose_hooks_in_fresh_process():
    # tests/nn is collected in native mode. Never install the shim in that worker.
    from _helpers.child_process import run_python_child

    result = run_python_child(
        [__file__, "--run-frontend"],
        check=True,
        env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""},
    )
    assert result.returncode == 0


def _frontend():
    import torch
    import torch.nn.functional as F
    from jittor.compat.torch.installers.cuda import api
    from jittor.compat.torch.installers.nn import convolution as frontend

    class Duck:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return ("duck", func.__name__, kwargs)

    class Wrapper(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, op, types, args, kwargs):
            return op

    x3 = torch.ones((1, 2, 4, 4, 4))
    w3 = torch.ones((2, 2, 3, 3, 3))
    b = torch.ones((2,))
    y3 = F.conv3d(x3, w3, padding=1)
    assert tuple(y3.shape) == (1, 2, 4, 4, 4)
    y3b = F.conv3d(x3, w3, bias=b, padding=1)
    assert tuple(y3b.shape) == (1, 2, 4, 4, 4)

    # Keyword duck-type bias must still trigger __torch_function__.
    res = F.conv3d(x3, w3, bias=Duck(), padding=1)
    assert res[0] == "duck" and res[1] == "conv3d"

    # Keyword __torch_dispatch__ subclass bias and monkeypatched Tensor.__torch_dispatch__.
    w_bias = torch.Tensor._make_wrapper_subclass(
        Wrapper, b.shape, dtype=b.dtype, device=b.device, requires_grad=False)
    assert F.conv3d(x3, w3, bias=w_bias, padding=1) is torch.ops.aten.conv3d.default
    with patch.object(torch.Tensor, "__torch_dispatch__",
                      classmethod(lambda cls, op, types, args, kwargs: ("patched", op)), create=True):
        out_patched = F.conv3d(x3, w3, padding=1)
        assert out_patched[0] == "patched" and out_patched[1] is torch.ops.aten.conv3d.default

    # Patching _torch_function_override or Tensor.__torch_function__ must bypass fast path.
    with patch.object(api, "_torch_function_override", wraps=api._torch_function_override) as hook:
        F.conv3d(x3, w3, padding=1)
        assert hook.called
    with patch.object(torch.Tensor, "__torch_function__", classmethod(lambda cls, *a, **kw: 99)):
        assert F.conv3d(x3, w3, padding=1) == 99

    # Torch Conv1d module with padding="same" and dilation=2 (tuple dilation forwarding).
    m1 = torch.nn.Conv1d(2, 3, 3, padding="same", dilation=2)
    y1m = m1(torch.ones((1, 2, 8)))
    assert tuple(y1m.shape) == (1, 3, 8)

    # Batched & unbatched conv_transpose2d, torch.Size params, and _with_batch patch.
    x2 = torch.ones((1, 2, 4, 4))
    w2 = torch.ones((2, 2, 4, 4))
    yt = F.conv_transpose2d(
        x2, w2, stride=torch.Size([2, 2]), padding=torch.Size([1, 1]),
        output_padding=torch.Size([0, 0]), dilation=torch.Size([1, 1]),
    )
    assert tuple(yt.shape) == (1, 2, 8, 8)
    yt_unbatched = F.conv_transpose2d(x2[0], w2, stride=2, padding=1)
    assert tuple(yt_unbatched.shape) == (2, 8, 8)
    with patch.object(frontend, "_with_batch", return_value=x2):
        assert F.conv_transpose2d(x2, w2, stride=2, padding=1) is x2

    if torch.cuda.is_available():
        _cuda_frontend(torch, F)


def _cuda_frontend(torch, F):
    with jt.flag_scope(use_cuda=1):
        # Single-channel conv1d (Cin == Cout == groups == 1) under half-precision autocast.
        x1 = torch.ones((1, 1, 64), device="cuda", dtype=torch.float32)
        w1 = torch.ones((1, 1, 3), device="cuda", dtype=torch.float32)
        for dtype in (torch.float16, torch.bfloat16):
            with torch.autocast("cuda", dtype=dtype):
                y1 = F.conv1d(x1, w1, padding=1, groups=1)
                assert y1.dtype == dtype and y1.device.type == "cuda"

        # Equal-dtype and mixed-dtype CUDA autocast for conv3d and conv_transpose2d.
        x3 = torch.ones((1, 4, 4, 4, 4), device="cuda", dtype=torch.float32)
        w3 = torch.ones((4, 4, 3, 3, 3), device="cuda", dtype=torch.float32)
        x2 = torch.ones((1, 4, 4, 4), device="cuda", dtype=torch.float32)
        w2 = torch.ones((4, 4, 4, 4), device="cuda", dtype=torch.float32)
        for dtype in (torch.float16, torch.bfloat16):
            with torch.autocast("cuda", dtype=dtype):
                y3 = F.conv3d(x3, w3, padding=1)
                assert y3.dtype == dtype and y3.device.type == "cuda"
                y3m = F.conv3d(x3, w3.to(dtype), padding=1)
                assert y3m.dtype == dtype and y3m.device.type == "cuda"
                yt2 = F.conv_transpose2d(x2, w2, stride=2, padding=1)
                assert yt2.dtype == dtype and yt2.device.type == "cuda"
                yt2m = F.conv_transpose2d(x2, w2.to(dtype), stride=2, padding=1)
                assert yt2m.dtype == dtype and yt2m.device.type == "cuda"


if __name__ == "__main__":
    import sys

    assert sys.argv[1:] == ["--run-frontend"]
    _frontend()
