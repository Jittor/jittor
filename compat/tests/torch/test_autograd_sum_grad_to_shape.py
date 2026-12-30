"""Custom backward gradients must reduce to the corresponding input shape."""
import os
import re
import warnings

import numpy as np
import pytest

import jittor as jt
import torch
from jittor.compat.torch.autograd import _sum_grad_to, function_grad


@pytest.fixture(params=os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("api", ["backward", "torch.autograd.grad", "jt.grad"])
@pytest.mark.parametrize("target,returned", [
    ((2, 3), (3, 2)),
    ((2, 3), (6,)),
    ((2, 1, 3), (2, 3, 1)),
    ((2, 3), (4, 3)),  # divisible, but 2 cannot expand to 4
    ((3,), (5,)),
    ((2, 3), (7, 5)),
    ((1, 3), (3,)),  # even a leading singleton cannot be omitted
    ((0, 3), (0, 2)),
])
def test_invalid_trainable_gradient(device, api, target, returned):
    class Bad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, placeholder, x):
            return x.sum()

        @staticmethod
        def backward(ctx, grad):
            return None, torch.ones(returned, device=device)

    x = torch.ones(target, device=device, requires_grad=True)
    loss = Bad.apply(None, x)
    # PyTorch counts tensor arguments only (excluding non-tensor placeholders).
    message = ("Function Bad returned an invalid gradient at index 0 - "
               f"got {list(returned)} but expected shape compatible with {list(target)}")
    with pytest.raises(RuntimeError, match=re.escape(message)):
        if api == "backward":
            loss.backward()
        elif api == "torch.autograd.grad":
            torch.autograd.grad(loss, x)
        else:
            jt.grad(loss, [x])


def test_invalid_trainable_gradient_counts_frozen_tensors(device):
    class BadWithFrozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, non_tensor, frozen, x):
            return x.sum()

        @staticmethod
        def backward(ctx, grad):
            return None, torch.ones((7, 5), device=device), torch.ones((3, 2), device=device)

    frozen = torch.ones((2, 3), device=device, requires_grad=False)
    x = torch.ones((2, 3), device=device, requires_grad=True)
    message = ("Function BadWithFrozen returned an invalid gradient at index 1 - "
               "got [3, 2] but expected shape compatible with [2, 3]")
    with pytest.raises(RuntimeError, match=re.escape(message)):
        BadWithFrozen.apply("meta", frozen, x).backward()


@pytest.mark.parametrize("target,returned,axes", [
    ((2, 3), (4, 2, 3), (0,)),
    ((1, 3), (4, 2, 3), (0, 1)),
    ((1, 3, 1), (2, 3, 4), (0, 2)),
    ((), (2, 3), (0, 1)),
    ((0, 3), (4, 0, 3), (0,)),
    ((1, 3), (0, 3), (0,)),
])
def test_reduce_broadcast_gradient(device, target, returned, axes):
    values = np.arange(np.prod(returned), dtype=np.float32).reshape(returned)

    class Broadcast(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.sum()

        @staticmethod
        def backward(ctx, grad):
            return torch.tensor(values, device=device)

    x = torch.ones(target, device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        Broadcast.apply(x).backward()
    assert tuple(x.grad.shape) == target
    assert x.grad.device == x.device
    expected = values.sum(axis=axes).reshape(target)
    np.testing.assert_array_equal(x.grad.detach().cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_single_pass_narrow_dtype_cancellation(device, dtype):
    # Sequential leading-then-singleton sum overflows FP16 to +/-inf -> NaN;
    # a single-pass reduction matches PyTorch and returns exact 0.
    vals = np.array([[[40000.0], [-40000.0]], [[40000.0], [-40000.0]]], dtype=np.float32)

    class Cancel(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.sum()

        @staticmethod
        def backward(ctx, grad):
            return torch.tensor(vals, device=device, dtype=dtype)

    x = torch.ones((1, 1), device=device, dtype=dtype, requires_grad=True)
    Cancel.apply(x).backward()
    assert tuple(x.grad.shape) == (1, 1)
    assert x.grad.dtype == dtype
    out = x.grad.detach().float().cpu().numpy()
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, np.zeros((1, 1), dtype=np.float32), atol=0.0)


@pytest.mark.parametrize("target", [(), (0,), (0, 3), (2, 3)])
def test_frozen_placeholder_and_higher_order_gradient(device, target):
    class Mixed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, frozen, unused, x, offset=0):
            ctx.save_for_backward(x)
            return (x * x).sum() * 2 + offset

        @staticmethod
        def backward(ctx, grad):
            x, = ctx.saved_tensors
            rows = torch.ones((2, 3), device=device)
            return torch.ones((7, 5), device=device), None, rows * (2 * x) * grad, None

    frozen = torch.ones(target, device=device, requires_grad=False)
    x = torch.tensor([[1., 2., 3.]], device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        first, = torch.autograd.grad(Mixed.apply(frozen, None, x), x, create_graph=True)
    assert first.requires_grad and first.device == x.device
    second, = torch.autograd.grad(first.sum(), x)
    np.testing.assert_array_equal(first.detach().cpu().numpy(), [[4., 8., 12.]])
    np.testing.assert_array_equal(second.detach().cpu().numpy(), [[4., 4., 4.]])

    Mixed.apply(frozen, None, x, 1).backward()
    assert frozen.grad is None
    np.testing.assert_array_equal(x.grad.detach().cpu().numpy(), [[4., 8., 12.]])


class _PlainTensorSubclass(torch.Tensor):
    pass


@pytest.mark.parametrize("target", [(), (0,), (0, 3), (2, 3)])
@pytest.mark.parametrize("dtype", [
    torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64,
])
def test_sum_grad_to_defaults_and_frozen_zero_dtypes(device, target, dtype):
    grad = torch.ones((3, 2), dtype=dtype, device=device, requires_grad=True)
    if target == ():
        # Every shape broadcast-reduces to a 0-D scalar target.
        reduced = _sum_grad_to(grad, target)
        assert tuple(reduced.shape) == ()
        assert reduced.dtype == grad.dtype and reduced.device == grad.device
        return
    with pytest.raises(RuntimeError, match="invalid gradient"):
        _sum_grad_to(grad, target)
    zero = _sum_grad_to(grad, target, requires_grad=False)
    assert not zero.requires_grad
    assert tuple(zero.shape) == target
    assert zero.dtype == grad.dtype and zero.device == grad.device
    assert isinstance(zero.device, torch.device)
    assert {grad.device: 1}[zero.device] == 1
    np.testing.assert_array_equal(zero.float().cpu().numpy() if dtype == torch.bfloat16 else zero.cpu().numpy(),
                                  np.zeros(target, dtype=np.float32 if dtype == torch.bfloat16 else zero.cpu().numpy().dtype))


def test_sum_grad_to_raw_var_subclass_and_missing_needs(device):
    # Raw jt.Var and Tensor subclass inputs
    raw = jt.ones((3, 2), dtype="float32")
    if device == "cuda":
        raw = raw.cuda()
    with pytest.raises(RuntimeError, match="invalid gradient"):
        _sum_grad_to(raw, (2, 3))
    zero_raw = _sum_grad_to(raw, (2, 3), requires_grad=False)
    assert tuple(zero_raw.shape) == (2, 3) and not zero_raw.requires_grad

    sub = torch.Tensor._make_subclass(_PlainTensorSubclass, torch.ones((3, 2), device=device), True)
    with pytest.raises(RuntimeError, match="invalid gradient"):
        _sum_grad_to(sub, (2, 3))
    zero_sub = _sum_grad_to(sub, (2, 3), requires_grad=False)
    assert tuple(zero_sub.shape) == (2, 3) and zero_sub.device == sub.device

    # Conservative fallback when needs_input_grad is missing or shorter than shapes
    class _DummyFn:
        @staticmethod
        def backward(ctx, g):
            return torch.ones((3, 2), device=device), torch.ones((3, 2), device=device)

    for needs in (None, (False,)):
        ctx = _DummyFn()
        ctx._fwd_input_shapes = [(2, 3), (2, 3)]
        if needs is not None:
            ctx.needs_input_grad = needs
        with pytest.raises(RuntimeError, match="invalid gradient"):
            function_grad(ctx, torch.ones((1,), device=device))
