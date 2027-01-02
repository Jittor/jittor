"""Regression tests for nn.Module precision casts, to(), and type() contracts."""

import pytest
import torch
import torch.nn as nn


class _MixedModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.fp = nn.Parameter(torch.ones(2))
        self.dp = nn.Parameter(torch.ones(2, dtype=torch.float64))
        self.hp = nn.Parameter(torch.ones(2, dtype=torch.float16))
        self.cp = nn.Parameter(torch.ones(2, dtype=torch.complex64))
        self.register_buffer("ibuf", torch.arange(3, dtype=torch.int64))
        self.register_buffer("bbuf", torch.tensor([True, False]))
        self.register_buffer("fbuf", torch.ones(2))
        self.register_buffer("cbuf", torch.ones(2, dtype=torch.complex64))


def _make_mixed(with_grads=False):
    mod = _MixedModule()
    if with_grads:
        mod.fp.grad = torch.ones_like(mod.fp) * 3
        mod.cp.grad = torch.ones_like(mod.cp) * 2
    return mod


def _dtypes(mod):
    return (
        mod.fp.dtype, mod.dp.dtype, mod.hp.dtype, mod.cp.dtype,
        mod.ibuf.dtype, mod.bbuf.dtype, mod.fbuf.dtype, mod.cbuf.dtype,
    )


@pytest.mark.parametrize(
    "method_name,target_dtype",
    [
        ("float", torch.float32),
        ("double", torch.float64),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_float_precision_methods_preserve_complex_and_convert_grads(method_name, target_dtype):
    mod = _make_mixed(with_grads=True)
    ret = getattr(mod, method_name)()
    assert ret is mod
    assert _dtypes(mod) == (
        target_dtype, target_dtype, target_dtype, torch.complex64,
        torch.int64, torch.bool, target_dtype, torch.complex64,
    )
    assert mod.fp.grad.dtype == target_dtype
    assert mod.cp.grad.dtype == torch.complex64


def test_module_to_validates_arguments_and_overloads():
    mod = _make_mixed()

    with pytest.raises(RuntimeError, match="Invalid device string"):
        mod.to("float32")
    with pytest.raises(TypeError, match="invalid combination of arguments"):
        mod.to(dtype="float32")
    with pytest.raises(RuntimeError, match=r"\.to\(\) does not accept copy argument"):
        mod.to(copy=True)
    with pytest.raises(RuntimeError, match=r"\.to\(\) does not accept copy argument"):
        mod.to(copy=False)
    with pytest.raises(RuntimeError, match=r"\.to\(\) does not accept copy argument"):
        mod.to("cpu", copy=True)
    with pytest.raises(RuntimeError, match=r"\.to\(\) does not accept copy argument"):
        mod.to("cpu", torch.float64, True, False)
    with pytest.raises(TypeError, match="desired dtype=torch.bool"):
        mod.to(True)
    with pytest.raises(TypeError, match="invalid combination of arguments"):
        mod.to(torch.float32, torch.float64)
    with pytest.raises(TypeError, match="invalid combination of arguments"):
        mod.to(torch.float32, "cpu")
    with pytest.raises(TypeError, match="invalid combination of arguments"):
        mod.to(memory_format="channels_last")
    with pytest.raises(TypeError, match="invalid combination of arguments"):
        mod.to(foo=1)
    with pytest.raises(TypeError, match="desired dtype=torch.int64"):
        mod.to(torch.int64)
    with pytest.raises(TypeError, match="desired dtype=torch.int64"):
        mod.to(torch.ones(2, dtype=torch.int64))

    # Valid controls continue to work cleanly.
    assert mod.to(None) is mod
    assert mod.to(non_blocking=True) is mod
    assert mod.to("cpu") is mod
    assert mod.to("cpu", torch.float64) is mod
    assert mod.cp.dtype == torch.float64
    assert mod.ibuf.dtype == torch.int64


def test_module_to_applies_memory_format_on_4d_and_5d_tensors():
    lin = nn.Linear(2, 2)
    assert lin.to(memory_format=torch.channels_last) is lin
    assert tuple(lin.weight.stride()) == (2, 1)

    conv = nn.Conv2d(2, 3, 3)
    conv.weight.grad = torch.ones_like(conv.weight)
    conv.register_buffer("buf4d", torch.ones(2, 3, 3, 3))
    conv.register_buffer("ibuf4d", torch.ones(2, 3, 3, 3, dtype=torch.int64))
    x = torch.randn(1, 2, 5, 5)
    ref = conv(x).detach().clone()

    assert tuple(conv.weight.stride()) == (18, 9, 3, 1)
    assert conv.to(memory_format=torch.channels_last) is conv
    assert tuple(conv.weight.stride()) == (18, 1, 6, 2)
    assert tuple(conv.weight.grad.stride()) == (18, 1, 6, 2)
    assert tuple(conv.buf4d.stride()) == (27, 1, 9, 3)
    assert tuple(conv.ibuf4d.stride()) == (27, 1, 9, 3)
    assert conv.ibuf4d.dtype == torch.int64
    assert torch.allclose(conv(x).detach(), ref, atol=1e-5, rtol=1e-5)

    assert conv.to(memory_format=torch.contiguous_format) is conv
    assert tuple(conv.weight.stride()) == (18, 9, 3, 1)
    assert torch.allclose(conv(x).detach(), ref, atol=1e-5, rtol=1e-5)

    assert conv.to(dtype=torch.float64, memory_format=torch.channels_last) is conv
    assert tuple(conv.weight.stride()) == (18, 1, 6, 2)
    assert conv.weight.dtype == torch.float64
    assert conv.ibuf4d.dtype == torch.int64

    with pytest.raises(RuntimeError, match="required rank 5 tensor to use channels_last_3d format"):
        conv.to(memory_format=torch.channels_last_3d)

    conv3d = nn.Conv3d(2, 3, 3)
    assert conv3d.to(memory_format=torch.channels_last_3d) is conv3d
    assert tuple(conv3d.weight.stride()) == (54, 1, 18, 6, 2)
    with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
        conv3d.to(memory_format=torch.channels_last)

    meta_conv = nn.Conv2d(2, 3, 3, device="meta")
    assert meta_conv.to(memory_format=torch.channels_last) is meta_conv
    assert tuple(meta_conv.weight.stride()) == (18, 1, 6, 2)


def test_module_type_requires_dst_type_and_rejects_integer_requires_grad_params():
    mod = _make_mixed()
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'dst_type'"):
        mod.type()

    before = _dtypes(mod)
    for dst in (torch.int64, "torch.LongTensor", torch.LongTensor):
        with pytest.raises(
            RuntimeError,
            match="data set to a tensor that requires gradients must be floating point or complex dtype",
        ):
            mod.type(dst)
        assert _dtypes(mod) == before

    # Frozen parameters and buffers can be cast to integer dtypes cleanly.
    frozen = nn.Module()
    frozen.register_buffer("fbuf", torch.ones(2))
    frozen.w = nn.Parameter(torch.ones(2), requires_grad=False)
    assert frozen.type(torch.int64) is frozen
    assert frozen.w.dtype == torch.int64
    assert frozen.fbuf.dtype == torch.int64

    # Floating target casts parameters, buffers, and gradients.
    mod_grad = _make_mixed(with_grads=True)
    assert mod_grad.type("torch.DoubleTensor") is mod_grad
    assert all(dt == torch.float64 for dt in _dtypes(mod_grad))
    assert mod_grad.fp.grad.dtype == torch.float64
    assert mod_grad.cp.grad.dtype == torch.float64
