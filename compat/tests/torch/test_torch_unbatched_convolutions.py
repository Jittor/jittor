"""Torch's unbatched ConvNd APIs share the ordinary batched convolution."""
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from _device_assertions import DEVICES, require_physical_device, require_residency


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('ndim', [1, 2, 3])
@pytest.mark.parametrize('transposed', [False, True])
def test_unbatched_function_module_alias_and_keywords(device, ndim, transposed):
    name = f'conv{"_transpose" if transposed else ""}{ndim}d'
    cls = getattr(torch.nn, f'Conv{"Transpose" if transposed else ""}{ndim}d')
    spatial = (5, 4, 3)[:ndim]
    kw = {'stride': 2, 'padding': 1, 'groups': 1}
    if transposed:
        kw['output_padding'] = 1
    require_physical_device(device)
    with jt.flag_scope(use_cuda=int(device != 'cpu')), torch.no_grad():
        layer = cls(2, 3, 2, **kw).to(device)
        x = torch.tensor(np.arange(2 * np.prod(spatial), dtype='float32').reshape((2,) + spatial) / 13, device=device)
        fn = getattr(F, name)
        top = getattr(torch, name)
        assert fn is top and fn is getattr(torch.nn, name)
        base = fn(x.unsqueeze(0), layer.weight, layer.bias, **kw)
        reference = base.detach().cpu().numpy()[0]
        calls = []
        canonical = getattr(jt.nn, name)
        def observe(input, *args, **kwargs):
            calls.append(tuple(input.shape))
            return canonical(input, *args, **kwargs)
        with patch.object(jt.nn, name, observe):
            keyword = dict(input=x, weight=layer.weight, bias=layer.bias, **kw)
            outputs = [fn(**keyword), top(x, layer.weight, layer.bias, **kw), layer(input=x), layer.forward(x), layer.execute(x)]
            if transposed:
                outputs.append(layer(x, output_size=tuple(base.shape[1:])))
            assert calls == [(1, 2, *spatial)] * len(outputs)
        for out in outputs:
            assert out.device.type == device and out.dtype == x.dtype
            require_residency(out, device)
            np.testing.assert_allclose(out.detach().cpu().numpy(), reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_unbatched_module_padding_mode(device, ndim):
    cls = getattr(torch.nn, f'Conv{ndim}d')
    require_physical_device(device)
    with jt.flag_scope(use_cuda=int(device != 'cpu')), torch.no_grad():
        layer = cls(2, 2, 3, padding=1, padding_mode='replicate').to(device)
        x = torch.randn((2,) + (4,) * ndim, device=device)
        expected = layer(x.unsqueeze(0))[0]
        actual = layer(x)
        require_residency(actual, device)
        np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=1e-5, atol=1e-5)


def test_conv2d_native_rank_and_module_override_are_preserved():
    class CustomConv(torch.nn.Conv2d):
        def _conv_forward(self, input, weight, bias):
            return input
    with jt.flag_scope(use_cuda=0):
        x = torch.ones((2, 4, 5))
        assert CustomConv(2, 3, 1)(x) is x
        y = jt.nn.conv2d(x, torch.ones((3, 2, 1, 1)))
        assert tuple(y.shape) == (3, 4, 5)
        with pytest.raises(jt.JittorShapeError, match='3-D or 4-D input'):
            jt.nn.conv2d(torch.ones((4, 5)), torch.ones((3, 2, 1, 1)))


@pytest.mark.parametrize("name", ["conv1d", "conv2d"])
def test_aliases_pass_the_same_public_function_to_subclasses(name):
    class Override:
        @classmethod
        def __torch_function__(cls, fn, types, args=(), kwargs=None):
            return fn, args, kwargs

    x = Override()
    public = getattr(F, name)
    assert getattr(jt.nn, name) is not public
    for namespace in (torch, torch.nn, F):
        fn, args, kwargs = getattr(namespace, name)(x, weight=x, padding=2)
        assert fn is public and args == (x,)
        assert kwargs == {"weight": x, "padding": 2}


def test_installing_fast_convolution_keeps_independent_overrides():
    from types import SimpleNamespace
    from jittor.compat.torch.installers.nn import convolution

    original, override, fast = object(), object(), object()
    target = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace()))
    convolution._publish(target, "conv1d", original)
    target.nn.conv1d = override
    convolution._publish(target, "conv1d", fast, replacing=original)
    assert target.conv1d is target.nn.functional.conv1d is fast
    assert target.nn.conv1d is override


def test_conv_overrides_run_before_unbatching_and_can_delegate():
    class Override:
        @classmethod
        def __torch_function__(cls, fn, types, args=(), kwargs=None):
            return fn, types, args, kwargs
    value = Override()
    fn, types, args, kwargs = F.conv2d(input=value, weight=value, padding=1)
    assert fn is F.conv2d and types == (Override,) and args == ()
    assert kwargs == dict(input=value, weight=value, padding=1)
    class Wrapped(torch.Tensor):
        @classmethod
        def __torch_function__(cls, fn, types, args=(), kwargs=None):
            return fn, types

    with jt.flag_scope(use_cuda=0), torch.no_grad():
        x = torch.ones((1, 3, 3))
        w = torch.Tensor._make_subclass(Wrapped, torch.ones((1, 1, 1, 1)), False)
        assert F.conv2d(x, w) == (F.conv2d, (Wrapped,))
        with torch._C.DisableTorchFunctionSubclass():
            output = F.conv2d(x, w)
        np.testing.assert_array_equal(output.cpu().numpy(), np.ones((1, 3, 3)))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('ndim', [1, 2, 3])
@pytest.mark.parametrize('transposed', [False, True])
def test_unbatched_gradients_match_explicit_batch(device, ndim, transposed):
    fn = getattr(F, f'conv{"_transpose" if transposed else ""}{ndim}d')
    require_physical_device(device)
    with jt.flag_scope(use_cuda=int(device != 'cpu')), torch.enable_grad():
        x = torch.randn((2,) + (3,) * ndim, device=device, requires_grad=True)
        w = torch.randn((2, 2) + (2,) * ndim, device=device, requires_grad=True)
        b = torch.randn((2,), device=device, requires_grad=True)
        def grads(v):
            loss = fn(v, w, b).square().sum()
            return torch.autograd.grad(loss, (x, w, b))
        first = grads(x); second = grads(x.unsqueeze(0))
        for a, b_grad in zip(first, second):
            require_residency(a, device)
            require_residency(b_grad, device)
            np.testing.assert_allclose(a.detach().cpu().numpy(), b_grad.detach().cpu().numpy(), rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm autocast required')
def test_unbatched_convolutions_observe_the_batched_autocast_policy():
    with torch.no_grad():
        # Exact dyadic values keep the check about autocast and batch handling
        # even on backends that parallelize the transposed scatter reduction.
        x = torch.arange(40, device='cuda', dtype=torch.float32).reshape(2, 4, 5) / 8
        weight = torch.full((2, 2, 2, 2), 0.25, device='cuda')
        for fn in (F.conv2d, F.conv_transpose2d):
            def compare():
                output = fn(x, weight)
                expected = fn(x.unsqueeze(0), weight)[0]
                assert output.dtype == expected.dtype
                np.testing.assert_array_equal(output.cpu().numpy(), expected.cpu().numpy())
                return output.dtype
            with torch.autocast('cuda', dtype=torch.float16):
                compare()
                with torch.autocast('cuda', enabled=False):
                    assert compare() == torch.float32


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('ndim,transposed', [(1, False), (2, False), (3, False), (1, True), (2, True)])
def test_unbatched_grouped_convolution(device, ndim, transposed):
    cls = getattr(torch.nn, f'Conv{"Transpose" if transposed else ""}{ndim}d')
    fn = getattr(F, f'conv{"_transpose" if transposed else ""}{ndim}d')
    require_physical_device(device)
    with jt.flag_scope(use_cuda=int(device != 'cpu')), torch.no_grad():
        layer = cls(4, 4, 2, groups=2).to(device)
        x = torch.randn((4,) + (4,) * ndim, device=device)
        expected = fn(x.unsqueeze(0), layer.weight, layer.bias, groups=2)[0]
        np.testing.assert_allclose(layer(x).cpu().numpy(), expected.cpu().numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('transpose', [False, True])
@pytest.mark.parametrize('sequence', [False, True])
def test_logical_1d_convolution_metadata(device, transpose, sequence):
    # Wrappers such as audio encoders derive their padding from kernel_size[0]
    # and stride[0] before invoking the module. These are logical 1-D tuples.
    def arg(value):
        return (value,) if sequence else value

    cls = torch.nn.ConvTranspose1d if transpose else torch.nn.Conv1d
    function = F.conv_transpose1d if transpose else F.conv1d
    kw = dict(stride=arg(2), padding=arg(1), dilation=arg(2), groups=2)
    if transpose:
        kw['output_padding'] = arg(1)
    require_physical_device(device)
    with jt.flag_scope(use_cuda=int(device != 'cpu')), torch.no_grad():
        layer = cls(4, 6, arg(3), **kw).to(device)
        assert layer.kernel_size == (3,)
        assert layer.stride == (2,) and layer.padding == (1,) and layer.dilation == (2,)
        if transpose:
            assert layer.output_padding == (1,)
        raw = np.arange(40, dtype=np.float32).reshape(1,4,10) / 16
        shape = tuple(layer.weight.shape)
        weights = (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) - 12) / 32
        bias = np.arange(6, dtype=np.float32) / 16
        layer.weight.copy_(torch.tensor(weights, device=device))
        layer.bias.copy_(torch.tensor(bias, device=device))
        x = torch.tensor(raw, device=device)
        for name in ('stride', 'padding', 'dilation', 'output_padding'):
            if name in kw:
                kw[name] = getattr(layer, name)
        expected = function(x,layer.weight,layer.bias, **kw).cpu().numpy()
        actual = layer(x).cpu().numpy()
        np.testing.assert_array_equal(actual, expected)
        assert tuple(layer(x[0]).shape) == tuple(expected.shape[1:])
        # Native Conv1d keeps its physical inner Conv2d geometry; frontend
        # normalization must not mutate the native API or internal adapter.
        native = jt.nn.Conv1d(4, 6, 3)
        assert native.kernel_size == (3, 1)


@pytest.mark.parametrize('device', DEVICES)
def test_undersized_conv2d_input_rejected_across_all_torch_aliases(device):
    """P1-2: 2x2 input with 3x3 kernel and stride 2 must raise across F.conv2d, torch.conv2d, and nn.Conv2d."""
    require_physical_device(device)
    with jt.flag_scope(use_cuda=int(device != 'cpu')):
        x = torch.ones((1, 2, 2, 2), device=device)
        w = torch.ones((3, 2, 3, 3), device=device)
        layer = torch.nn.Conv2d(2, 3, 3, stride=2, bias=False).to(device)
        for fn in (
            lambda: torch.nn.functional.conv2d(x, w, stride=2),
            lambda: torch.conv2d(x, w, stride=2),
            lambda: torch.nn.conv2d(x, w, stride=2),
            lambda: layer(x),
        ):
            with pytest.raises((RuntimeError, ValueError)):
                out = fn()
                out.sync()


def test_device_assertions_map_all_three_accelerators_including_rocm(monkeypatch):
    """P1-4: _device_assertions maps cpu->cpu, cuda->cuda/rocm (by has_rocm), and npu->acl."""
    from types import SimpleNamespace
    import jittor as jt
    import _device_assertions as da

    assert da.expected_native_backend("cpu", compiler=SimpleNamespace(has_rocm=False)) == "cpu"
    assert da.expected_native_backend("cuda", compiler=SimpleNamespace(has_rocm=False)) == "cuda"
    assert da.expected_native_backend("cuda", compiler=SimpleNamespace(has_rocm=True)) == "rocm"
    assert da.expected_native_backend("npu", compiler=SimpleNamespace(has_rocm=False)) == "acl"

    fake = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        sync=lambda: None,
        location=lambda: "device",
    )
    monkeypatch.setattr(jt.compiler, "has_rocm", True, raising=False)
    monkeypatch.setattr(jt.core, "dispatch_context", lambda vals: ("rocm",))
    da.require_residency(fake, "cuda")


@pytest.mark.parametrize('device', DEVICES)
def test_dilated_conv_transpose_output_padding_ge_stride_forward_and_grad(device):
    """P1-1: valid dilated conv_transpose{1,2}d with stride <= output_padding < dilation must succeed with exact grads."""
    require_physical_device(device)
    from jittor.nn.backends import cudnn as jt_cudnn, onednn as jt_onednn

    with jt.flag_scope(use_cuda=int(device != 'cpu')):
        x2 = torch.tensor(
            np.arange(1, 9, dtype=np.float32).reshape(1, 2, 2, 2) / 4.0,
            device=device,
            requires_grad=True,
        )
        w2 = torch.tensor(
            np.arange(1, 25, dtype=np.float32).reshape(2, 3, 2, 2) / 8.0,
            device=device,
            requires_grad=True,
        )
        b2 = torch.tensor([0.25, -0.5, 0.75], dtype=torch.float32, device=device, requires_grad=True)

        assert not jt_cudnn._supports_conv_transpose2d(x2, w2, b2, (1, 1), (0, 0), (1, 1), (2, 2), 1)
        assert not jt_onednn._supports_conv_transpose2d(x2, w2, b2, (1, 1), (0, 0), (1, 1), (2, 2), 1)

        y2 = torch.nn.functional.conv_transpose2d(x2, w2, b2, stride=1, dilation=2, output_padding=1)
        assert tuple(y2.shape) == (1, 3, 5, 5)
        go2 = np.arange(1, 76, dtype=np.float32).reshape(1, 3, 5, 5) / 16.0
        (y2 * torch.tensor(go2, device=device)).sum().backward()

        # Analytical reference for dilated transposed 2D conv (stride=1, pad=0, dilation=2, output_padding=1)
        x2_np = x2.detach().cpu().numpy()
        w2_np = w2.detach().cpu().numpy()
        b2_np = b2.detach().cpu().numpy()
        ref_y2 = np.broadcast_to(b2_np[None, :, None, None], (1, 3, 5, 5)).copy()
        ref_dx2 = np.zeros_like(x2_np)
        ref_dw2 = np.zeros_like(w2_np)
        for ci in range(2):
            for co in range(3):
                for ih in range(2):
                    for iw in range(2):
                        for kh in range(2):
                            for kw in range(2):
                                oh = ih + 2 * kh
                                ow = iw + 2 * kw
                                ref_y2[0, co, oh, ow] += x2_np[0, ci, ih, iw] * w2_np[ci, co, kh, kw]
                                ref_dx2[0, ci, ih, iw] += go2[0, co, oh, ow] * w2_np[ci, co, kh, kw]
                                ref_dw2[ci, co, kh, kw] += go2[0, co, oh, ow] * x2_np[0, ci, ih, iw]
        ref_db2 = go2.sum(axis=(0, 2, 3))
        np.testing.assert_allclose(y2.detach().cpu().numpy(), ref_y2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(x2.grad.cpu().numpy(), ref_dx2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(w2.grad.cpu().numpy(), ref_dw2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b2.grad.cpu().numpy(), ref_db2, rtol=1e-5, atol=1e-5)

        # 1D dilated transposed convolution (stride=1, dilation=2, output_padding=1)
        x1 = torch.tensor(
            np.arange(1, 5, dtype=np.float32).reshape(1, 2, 2) / 4.0,
            device=device,
            requires_grad=True,
        )
        w1 = torch.tensor(
            np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2) / 8.0,
            device=device,
            requires_grad=True,
        )
        b1 = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, device=device, requires_grad=True)
        y1 = torch.nn.functional.conv_transpose1d(x1, w1, b1, stride=1, dilation=2, output_padding=1)
        assert tuple(y1.shape) == (1, 3, 5)
        go1 = np.arange(1, 16, dtype=np.float32).reshape(1, 3, 5) / 8.0
        (y1 * torch.tensor(go1, device=device)).sum().backward()

        x1_np = x1.detach().cpu().numpy()
        w1_np = w1.detach().cpu().numpy()
        b1_np = b1.detach().cpu().numpy()
        ref_y1 = np.broadcast_to(b1_np[None, :, None], (1, 3, 5)).copy()
        ref_dx1 = np.zeros_like(x1_np)
        ref_dw1 = np.zeros_like(w1_np)
        for ci in range(2):
            for co in range(3):
                for il in range(2):
                    for kl in range(2):
                        ol = il + 2 * kl
                        ref_y1[0, co, ol] += x1_np[0, ci, il] * w1_np[ci, co, kl]
                        ref_dx1[0, ci, il] += go1[0, co, ol] * w1_np[ci, co, kl]
                        ref_dw1[ci, co, kl] += go1[0, co, ol] * x1_np[0, ci, il]
        ref_db1 = go1.sum(axis=(0, 2))
        np.testing.assert_allclose(y1.detach().cpu().numpy(), ref_y1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(x1.grad.cpu().numpy(), ref_dx1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(w1.grad.cpu().numpy(), ref_dw1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b1.grad.cpu().numpy(), ref_db1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('device', DEVICES)
def test_conv_out_of_int32_stride_does_not_narrow(device):
    """P1-2: 2**32 + 1 stride/dilation in scalar/tuple/list forms must not narrow to 1 on fast paths."""
    require_physical_device(device)
    huge = (1 << 32) + 1  # 4294967297 -> wraps to 1 if narrowed unchecked to int32

    def check_or_exact(call, expected_shape):
        try:
            out = call()
            out.sync()
        except (OverflowError, ValueError, RuntimeError):
            return
        assert tuple(out.shape) == expected_shape

    with jt.flag_scope(use_cuda=int(device != 'cpu')):
        x2 = torch.ones((1, 2, 5, 5), device=device)
        w2 = torch.ones((3, 2, 3, 3), device=device)
        for stride, expected in ((huge, (1, 3, 1, 1)), ((huge, 1), (1, 3, 1, 3)), ([huge, 1], (1, 3, 1, 3))):
            check_or_exact(lambda s=stride: torch.nn.functional.conv2d(x2, w2, stride=s), expected)
            layer2 = torch.nn.Conv2d(2, 3, 3, stride=stride, bias=False).to(device)
            check_or_exact(lambda m=layer2: m(x2), expected)
        # Huge dilation yields negative output size and must raise, never narrow to dilation=1.
        for dilation in (huge, (huge, 1), [huge, 1]):
            with pytest.raises((OverflowError, ValueError, RuntimeError)):
                out = torch.nn.functional.conv2d(x2, w2, dilation=dilation)
                out.sync()

        x1 = torch.ones((1, 2, 5), device=device)
        w1 = torch.ones((3, 2, 3), device=device)
        for stride in (huge, (huge,), [huge]):
            check_or_exact(lambda s=stride: torch.nn.functional.conv1d(x1, w1, stride=s), (1, 3, 1))
            layer1 = torch.nn.Conv1d(2, 3, 3, stride=stride, bias=False).to(device)
            check_or_exact(lambda m=layer1: m(x1), (1, 3, 1))
        for dilation in (huge, (huge,), [huge]):
            with pytest.raises((OverflowError, ValueError, RuntimeError)):
                out = torch.nn.functional.conv1d(x1, w1, dilation=dilation)
                out.sync()
