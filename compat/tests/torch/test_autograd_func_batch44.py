"""Batch 44 parity regressions for autograd and functional transforms."""

import operator

import pytest
import numpy as np
import torch
import torch.nn as nn


def test_grad_assignment_contract_and_valid_step():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(TypeError, match="expected to be a Tensor or None"):
        x.grad = 5
    with pytest.raises(RuntimeError, match="gradient of size"):
        x.grad = torch.ones(3)
    with pytest.raises(RuntimeError, match="gradient with dtype"):
        x.grad = torch.ones(2, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="gradient with dtype"):
        x.grad = torch.ones(2, dtype=torch.int32)
    x.grad = torch.ones(2)
    assert torch.equal(x.grad, torch.ones(2))
    x.grad = None
    assert x.grad is None

    p = nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    p.grad = torch.ones_like(p)
    opt.step()
    assert p.tolist() == pytest.approx([0.9, 1.9], rel=1e-6)


def test_custom_function_mark_dirty_and_save_contracts():
    class Dirty(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.mark_dirty(x)
            x.mul_(2.0)
            return x

        @staticmethod
        def backward(ctx, grad):
            return grad * 2.0

    x = torch.tensor([2.0, 3.0], requires_grad=True)
    base = x * 1.0
    y = Dirty.apply(base)
    y.sum().backward()
    assert x.grad.tolist() == pytest.approx([2.0, 2.0])
    assert hasattr(torch.autograd.Function, "mark_dirty")
    assert hasattr(torch.autograd.function.FunctionCtx(), "mark_dirty")

    class LeafDirty(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.mark_dirty(value)
            value.mul_(2.0)
            return value

        @staticmethod
        def backward(ctx, grad):
            return grad

    with pytest.raises(RuntimeError, match="leaf Variable"):
        LeafDirty.apply(torch.ones(2, requires_grad=True))

    class MissingOutput(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.mark_dirty(value)
            value.mul_(2.0)
            return value + 1.0

        @staticmethod
        def backward(ctx, grad):
            return grad

    with pytest.raises(RuntimeError, match="marked as dirty"):
        MissingOutput.apply(torch.ones(2, requires_grad=True) * 1.0)

    class SaveBad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value, 5)
            return value * 2.0

        @staticmethod
        def backward(ctx, grad):
            return grad * 2.0

    with pytest.raises(TypeError, match="can only save variables"):
        SaveBad.apply(torch.ones(2, requires_grad=True))

    class SaveEarly(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return ctx.saved_tensors[0] * 2.0

        @staticmethod
        def backward(ctx, grad):
            return grad * 2.0

    with pytest.raises(IndexError):
        SaveEarly.apply(torch.ones(2, requires_grad=True))


def test_custom_function_backward_arity_and_missing_backward():
    class ShortBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, scale):
            ctx.scale = scale
            return value * scale

        @staticmethod
        def backward(ctx, grad):
            return (grad * float(ctx.scale),)

    value = torch.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError, match="incorrect number of gradients"):
        ShortBackward.apply(value, 3.0).sum().backward()

    class NoBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value * 2.0

    result = NoBackward.apply(torch.ones(2, requires_grad=True))
    assert result.requires_grad and result.grad_fn is not None
    result.sum().backward()


def test_forward_mode_jacobian_and_hessian_cpu():
    x = torch.tensor([1.5, -2.0, 3.0])
    fn = lambda t: torch.stack([t[0] * t[1], t[1] * t[2], t[2] ** 2])
    jac = torch.autograd.functional.jacobian(fn, x, strategy="forward-mode", vectorize=True)
    np.testing.assert_allclose(jac.tolist(), [[-2.0, 1.5, 0.0], [0.0, 3.0, -2.0], [0.0, 0.0, 6.0]])
    scalar = lambda t: (t ** 3).sum() - 2.0 * t[0] * t[1] + t[2] ** 2
    hess = torch.autograd.functional.hessian(
        scalar, x, outer_jacobian_strategy="forward-mode", vectorize=True
    )
    np.testing.assert_allclose(hess.tolist(), [[9.0, -2.0, 0.0], [-2.0, -12.0, 0.0], [0.0, 0.0, 20.0]])


def test_func_grad_jacobian_contracts():
    x = torch.tensor([1.5, -2.0, 3.0])
    with pytest.raises(RuntimeError, match=r"Expected f\(\*args\) to return a scalar"):
        torch.func.grad(lambda t: torch.stack([t[0] * t[1], t[1] * t[2], t[2] ** 2]))(x)
    grad, aux = torch.func.grad(lambda t: ((t * t).sum(), t.sum()), has_aux=True)(x)
    assert grad.tolist() == pytest.approx([3.0, -4.0, 6.0])
    assert aux.item() == pytest.approx(2.5)

    y = torch.tensor([2.0, 0.5, -1.0])
    both = torch.func.jacrev(lambda a, b: (a * b).sum(), argnums=(0, 1))(x, y)
    assert both[0].tolist() == pytest.approx(y.tolist())
    assert both[1].tolist() == pytest.approx(x.tolist())
    out = torch.func.jacrev(lambda t: (t * t, t.sum()))(x)
    assert out[0].shape == (3, 3) and out[1].shape == (3,)
    tree = torch.func.jacfwd(lambda t: {"a": t * t, "b": t.sum()})(x)
    assert tree["a"].shape == (3, 3) and tree["b"].shape == (3,)
    aux_jac, aux_value = torch.func.jacrev(lambda t: (t * t, t.sum()), has_aux=True)(x)
    assert aux_jac.shape == (3, 3)
    assert aux_value.item() == pytest.approx(2.5)
    assert torch.func.jacrev(lambda t: t * t, chunk_size=1)(x).shape == (3, 3)


def test_vmap_pytree_inputs_and_controls():
    batch = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    expected = (batch * 2).tolist()
    np.testing.assert_allclose(torch.vmap(lambda item: item["a"] * 2)({"a": batch}).tolist(), expected)
    nested = torch.func.vmap(lambda item: item["a"] + item["b"]["c"])(
        {"a": batch, "b": {"c": batch}}
    )
    np.testing.assert_allclose(nested.tolist(), (batch * 2).tolist())
    np.testing.assert_allclose(torch.func.vmap(lambda item: item[0] + item[1])((batch, batch)).tolist(), (batch * 2).tolist())
    np.testing.assert_allclose(torch.func.vmap(lambda item: item[0] + item[1])([batch, batch]).tolist(), (batch * 2).tolist())


def test_associative_scan_exports_callable_function():
    import torch._higher_order_ops as hops
    from torch._higher_order_ops import associative_scan

    assert callable(hops.associative_scan)
    assert callable(associative_scan)
    values = associative_scan(operator.add, torch.tensor([1.0, 2.0, 3.0, 4.0]), 0, combine_mode="generic")
    assert values.tolist() == pytest.approx([1.0, 3.0, 6.0, 10.0])


def test_functional_call_accepts_plain_tensor_parameter_override():
    module = nn.Linear(2, 2)
    with torch.no_grad():
        module.weight.copy_(torch.eye(2) * 2)
        module.bias.zero_()
    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    replacement = torch.eye(2) * 3
    output = torch.func.functional_call(module, {"weight": replacement}, (inputs,))
    np.testing.assert_allclose(output.tolist(), [[3.0, 6.0], [9.0, 12.0]])
    np.testing.assert_allclose(module.weight.tolist(), [[2.0, 0.0], [0.0, 2.0]])


def test_batch44_sparse_grad_vjp_and_transform_errors():
    parameter = torch.tensor([1.0, 2.0])
    sparse = torch.sparse_coo_tensor(
        torch.tensor([[0, 1]]), torch.tensor([1.0, 2.0]), (2,)
    )
    parameter.grad = sparse
    assert parameter.grad.is_sparse
    with pytest.raises(RuntimeError, match="gradient of size"):
        parameter.grad = torch.sparse_coo_tensor(
            torch.tensor([[0]]), torch.tensor([1.0]), (1,)
        )

    x = torch.tensor([1.0, 2.0])
    outputs, pullback = torch.func.vjp(lambda t: (t * t, t.sum()), x)
    assert isinstance(outputs, tuple)
    np.testing.assert_allclose(pullback((torch.ones(2), torch.tensor(1.0)))[0].tolist(), [3.0, 5.0])
    outputs, pullback, aux = torch.func.vjp(
        lambda t: ((t * t), t.sum()), x, has_aux=True
    )
    assert outputs.shape == (2,)
    assert aux.item() == pytest.approx(3.0)
    np.testing.assert_allclose(pullback(torch.ones(2))[0].tolist(), [2.0, 4.0])

    with pytest.raises(ValueError, match="greater than 0"):
        torch.func.jacrev(lambda t: t * t, chunk_size=0)(x)
    with pytest.raises(ValueError, match="greater than 0"):
        torch.func.jacrev(lambda t: t * t, chunk_size=-1)(x)
    with pytest.raises(RuntimeError, match="only 1 positional"):
        torch.func.jacrev(lambda t: t * t, argnums=2)(x)
    with pytest.raises(RuntimeError, match="must be unique"):
        torch.func.jacrev(lambda a, b: a * b, argnums=(0, 0))(x, x)
    with pytest.raises(RuntimeError, match="argnums must be int"):
        torch.func.jacrev(lambda t: t * t, argnums="x")(x)

    batch = torch.ones(2, 3)
    with pytest.raises(ValueError, match="in_dim=2"):
        torch.vmap(lambda t: t * 2, in_dims=2)(batch)
    with pytest.raises(ValueError, match="at least one mapped"):
        torch.vmap(lambda t: t * 2, in_dims=None)(batch)


def test_batch44_scan_export_is_callable():
    scan = torch._higher_order_ops.scan
    assert callable(scan)
    carry, outputs = scan(
        lambda state, item: (state + item, state + item),
        torch.tensor(0.0), torch.tensor([1.0, 2.0, 3.0]),
    )
    assert carry.item() == pytest.approx(6.0)
    assert outputs.tolist() == pytest.approx([1.0, 3.0, 6.0])
