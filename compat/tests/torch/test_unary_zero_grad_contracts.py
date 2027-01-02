"""Regression tests for unary zero-derivative autograd contracts on CPU and CUDA.

Covers ``sign``, ``floor``, ``ceil``, ``round`` (including ``decimals!=0``),
``trunc``, and their in-place variants ``sign_``, ``floor_``, ``ceil_``,
``round_``, ``trunc_`` against PyTorch 2.11 autograd semantics.
"""

import warnings

import pytest
import torch


def _devices():
    return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def _float_dtypes():
    return (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _grad_fn_name(t):
    return type(t.grad_fn).__name__ if t.grad_fn is not None else None


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", _float_dtypes())
def test_sign_module_method_and_autograd_grad(device, dtype):
    for use_method in (False, True):
        x = torch.tensor([-2.0, 0.0, 2.0], device=device, dtype=dtype, requires_grad=True)
        y = x.sign() if use_method else torch.sign(x)
        assert y.requires_grad is True
        assert y.is_leaf is False
        assert _grad_fn_name(y) == "SignBackward0"
        assert y.dtype == dtype
        assert y.device.type == device
        torch.testing.assert_close(
            y.detach().float(),
            torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.float32),
        )

        y.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert x.grad.dtype == dtype
        assert x.grad.device.type == device
        torch.testing.assert_close(x.grad, torch.zeros_like(x))

    # Post-backward grad_fn access (without pre-backward caching) should stay SignBackward0.
    x_post = torch.tensor([-2.0, 0.0, 2.0], device=device, dtype=dtype, requires_grad=True)
    y_post = torch.sign(x_post)
    y_post.sum().backward()
    assert _grad_fn_name(y_post) == "SignBackward0"

    # torch.autograd.grad must return zero tensor rather than raising.
    x_ag = torch.tensor([-2.0, 0.0, 2.0], device=device, dtype=dtype, requires_grad=True)
    y_ag = torch.sign(x_ag)
    (g,) = torch.autograd.grad(y_ag.sum(), x_ag)
    assert g.shape == x_ag.shape
    assert g.dtype == dtype
    assert g.device.type == device
    torch.testing.assert_close(g, torch.zeros_like(x_ag))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", _float_dtypes())
@pytest.mark.parametrize(
    "op_name,expected_grad_fn,expected_vals",
    (
        ("floor", "FloorBackward0", [-5.0, 0.0, 3.0]),
        ("ceil", "CeilBackward0", [-4.0, 0.0, 4.0]),
        ("round", "RoundBackward0", [-5.0, 0.0, 3.0]),
        ("trunc", "TruncBackward0", [-4.0, 0.0, 3.0]),
    ),
)
def test_rounding_ops_module_method_chain_and_autograd_grad(
    device, dtype, op_name, expected_grad_fn, expected_vals
):
    raw = [-2.375, 0.0, 1.625]  # * 2.0 -> [-4.75, 0.0, 3.25], exact in fp16/bf16/fp32/fp64
    expected = torch.tensor(expected_vals, device=device, dtype=torch.float32)

    for use_method in (False, True):
        x = torch.tensor(raw, device=device, dtype=dtype, requires_grad=True)
        inp = x * 2.0
        y = getattr(inp, op_name)() if use_method else getattr(torch, op_name)(inp)
        assert y.requires_grad is True
        assert y.is_leaf is False
        assert _grad_fn_name(y) == expected_grad_fn
        torch.testing.assert_close(y.detach().float(), expected)

        y.sum().backward()
        assert x.grad is not None, f"{op_name} ({device}, {dtype}) left x.grad=None"
        assert x.grad.dtype == dtype
        assert x.grad.device.type == device
        torch.testing.assert_close(x.grad, torch.zeros_like(x))

    # torch.autograd.grad must return zero tensor rather than raising "not used".
    x_ag = torch.tensor(raw, device=device, dtype=dtype, requires_grad=True)
    y_ag = getattr(torch, op_name)(x_ag * 2.0)
    (g,) = torch.autograd.grad(y_ag.sum(), x_ag)
    assert g.dtype == dtype
    assert g.device.type == device
    torch.testing.assert_close(g, torch.zeros_like(x_ag))

    # Chained graph: z = op(x * 2) * 3
    x_ch = torch.tensor(raw, device=device, dtype=dtype, requires_grad=True)
    y_ch = getattr(torch, op_name)(x_ch * 2.0)
    z_ch = y_ch * 3.0
    assert _grad_fn_name(y_ch) == expected_grad_fn
    assert z_ch.grad_fn is not None
    if dtype in (torch.float32, torch.float64):
        assert _grad_fn_name(z_ch) == "MulBackward0"
    z_ch.sum().backward()
    assert x_ch.grad is not None
    torch.testing.assert_close(x_ch.grad, torch.zeros_like(x_ch))


@pytest.mark.parametrize("device", _devices())
def test_abs_nonzero_grad_control(device):
    x = torch.tensor([1.5, -1.5], device=device, dtype=torch.float32, requires_grad=True)
    y = torch.abs(x * 2.0)
    assert y.requires_grad is True
    assert y.is_leaf is False
    assert _grad_fn_name(y) == "AbsBackward0"
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([2.0, -2.0], device=device))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "op_name,expected_grad_fn,expected_vals",
    (
        ("floor_", "FloorBackward0", [-5.0, 0.0, 3.0]),
        ("ceil_", "CeilBackward0", [-4.0, 0.0, 4.0]),
        ("round_", "RoundBackward0", [-5.0, 0.0, 3.0]),
        ("trunc_", "TruncBackward0", [-4.0, 0.0, 3.0]),
        ("sign_", "SignBackward0", [-1.0, 0.0, 1.0]),
    ),
)
def test_inplace_unary_zero_grad_non_leaf_and_leaf_rejection(
    device, op_name, expected_grad_fn, expected_vals
):
    raw = [-2.375, 0.0, 1.625]
    x = torch.tensor(raw, device=device, dtype=torch.float32, requires_grad=True)
    y = x * 2.0
    r = getattr(y, op_name)()
    assert r is y
    assert y.requires_grad is True
    assert y.is_leaf is False
    assert _grad_fn_name(y) == expected_grad_fn
    torch.testing.assert_close(
        y.detach().float(),
        torch.tensor(expected_vals, device=device, dtype=torch.float32),
    )
    y.sum().backward()
    assert x.grad is not None, f"{op_name} ({device}) dropped x.grad"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert y.grad is None
    torch.testing.assert_close(x.grad, torch.zeros_like(x))

    # Non-leaf view in-place mutation should also backpropagate zero gradient to leaf.
    xv = torch.tensor(raw, device=device, dtype=torch.float32, requires_grad=True)
    base = xv * 2.0
    sub = base[:2]
    rv = getattr(sub, op_name)()
    assert rv is sub
    base.sum().backward()
    assert xv.grad is not None
    # Elements 0 and 1 went through zero-grad inplace op; element 2 kept slope 2.0.
    torch.testing.assert_close(
        xv.grad, torch.tensor([0.0, 0.0, 2.0], device=device, dtype=torch.float32)
    )

    # Leaf tensor requiring grad must still reject in-place mutation.
    xl = torch.tensor(raw, device=device, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf Variable"):
        getattr(xl, op_name)()


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ("floor", "ceil", "round", "trunc", "sign"))
def test_zero_grad_ops_do_not_save_input_for_version_check(device, op_name):
    x = torch.tensor([-2.375, 1.625], device=device, dtype=torch.float32, requires_grad=True)
    y = x * 2.0
    z = getattr(torch, op_name)(y)
    # In-place mutation of y after a zero-derivative op must not trip saved-tensor version checks.
    y.mul_(3.0)
    z.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("decimals", (1, -1))
def test_round_with_decimals_backward_and_grad_fn(device, decimals):
    x = torch.tensor([-2.34, 0.0, 1.76], device=device, dtype=torch.float32, requires_grad=True)
    y = torch.round(x * 2.0, decimals=decimals)
    assert y.requires_grad is True
    assert y.is_leaf is False
    assert _grad_fn_name(y) == "RoundBackward1"
    y.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("device", _devices())
def test_create_graph_no_grad_scalar_and_signbit(device):
    for op_name in ("sign", "floor", "ceil", "round", "trunc"):
        # create_graph=True returns a non-differentiable zero tensor matching PyTorch 2.11.
        x = torch.tensor([-2.375, 0.0, 1.625], device=device, dtype=torch.float32, requires_grad=True)
        y = getattr(torch, op_name)(x * 2.0)
        (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        assert g1.requires_grad is False
        assert g1.grad_fn is None
        torch.testing.assert_close(g1, torch.zeros_like(x))

        # no_grad produces a detached leaf tensor.
        with torch.no_grad():
            y_ng = getattr(torch, op_name)(x)
        assert y_ng.requires_grad is False
        assert y_ng.is_leaf is True
        assert y_ng.grad_fn is None

        # 0-d scalar tensor backward preserves 0-d shape.
        xs = torch.tensor(1.625, device=device, dtype=torch.float32, requires_grad=True)
        ys = getattr(torch, op_name)(xs * 2.0)
        assert ys.shape == ()
        ys.backward()
        assert xs.grad is not None
        assert xs.grad.shape == ()
        assert float(xs.grad.item()) == 0.0

    # signbit returns a bool tensor and stays non-differentiable.
    xb = torch.tensor([-2.0, 0.0, 2.0], device=device, dtype=torch.float32, requires_grad=True)
    yb = torch.signbit(xb)
    assert yb.dtype == torch.bool
    assert yb.requires_grad is False
    assert yb.is_leaf is True
    assert yb.grad_fn is None


@pytest.mark.parametrize("device", _devices())
def test_zero_grad_ops_preserve_torch_function_dispatch(device):
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    for op_name in ("sign", "floor", "ceil", "round", "trunc"):
        fn = getattr(torch, op_name)
        x = torch.tensor([-2.375, 0.0, 1.625], device=device, dtype=torch.float32, requires_grad=True)
        sub = x.as_subclass(Rec)
        events.clear()
        y = fn(sub)
        call_events = list(events)
        assert type(y) is Rec
        assert len(call_events) == 1 and call_events[0][0] is fn
        assert y.requires_grad is True
        y.as_subclass(torch.Tensor).sum().backward()
        assert x.grad is not None
        torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ("floor", "ceil", "round", "trunc", "sign"))
def test_saved_tensors_hooks_and_disable_pack_zero_tensors(device, op_name):
    packed = []

    def _pack(t):
        packed.append(tuple(t.shape))
        return t

    x = torch.tensor([-2.375, 1.625], device=device, dtype=torch.float32, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        y = getattr(torch, op_name)(x)
    assert packed == [], f"{op_name} ({device}) unexpectedly packed saved tensors: {packed}"
    y.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.zeros_like(x))

    x2 = torch.tensor([-2.375, 1.625], device=device, dtype=torch.float32, requires_grad=True)
    with torch.autograd.graph.disable_saved_tensors_hooks("saved tensors forbidden"):
        y2 = getattr(torch, op_name)(x2)
    y2.sum().backward()
    assert x2.grad is not None
    torch.testing.assert_close(x2.grad, torch.zeros_like(x2))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ("floor_", "ceil_", "round_", "trunc_", "sign_"))
def test_inplace_zero_grad_under_torch_dispatch_mode(device, op_name):
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class RecordMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    x = torch.tensor([-2.375, 0.0, 1.625], device=device, dtype=torch.float32, requires_grad=True)
    y = x * 2.0
    base = op_name[:-1]
    with RecordMode():
        r = getattr(y, op_name)()
    assert r is y
    assert any(f"aten.{op_name}.default" in ev for ev in seen), seen
    assert not any(f"aten.{base}.default" in ev for ev in seen), seen
    y.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "op_name,expected_grad_fn",
    (
        ("floor_", "FloorBackward0"),
        ("ceil_", "CeilBackward0"),
        ("round_", "RoundBackward0"),
        ("trunc_", "TruncBackward0"),
        ("sign_", "SignBackward0"),
    ),
)
def test_inplace_uncached_post_backward_grad_fn(device, op_name, expected_grad_fn):
    x = torch.tensor([-2.375, 0.0, 1.625], device=device, dtype=torch.float32, requires_grad=True)
    y = x * 2.0
    getattr(y, op_name)()
    # Deliberately do NOT touch y.grad_fn before backward().
    y.sum().backward()
    assert _grad_fn_name(y) == expected_grad_fn
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
