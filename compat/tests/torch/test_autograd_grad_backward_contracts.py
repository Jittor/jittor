"""Regression tests for ``torch.autograd.grad`` and ``torch.autograd.backward`` contracts."""

import inspect
import warnings

import pytest
import torch


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _x(device):
    return torch.tensor([1.0, 2.0], device=device, requires_grad=True)


def _unused(device):
    return torch.tensor([3.0, 4.0], device=device, requires_grad=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_grad_empty_outputs_and_inputs(device):
    x = _x(device)

    with pytest.raises(
        RuntimeError,
        match=r"One of the differentiated Tensors appears to not have been used in the graph\. "
        r"Set allow_unused=True if this is the desired behavior\.",
    ):
        torch.autograd.grad([], x)

    assert torch.autograd.grad([], x, allow_unused=True) == (None,)

    (mat,) = torch.autograd.grad([], x, materialize_grads=True)
    assert isinstance(mat, torch.Tensor)
    assert tuple(mat.shape) == (2,)
    assert not mat.requires_grad
    assert mat.detach().cpu().tolist() == [0.0, 0.0]

    with pytest.raises(ValueError, match=r"grad requires non-empty inputs\."):
        torch.autograd.grad((x * 2).sum(), [])

    with pytest.raises(ValueError, match=r"grad requires non-empty inputs\."):
        torch.autograd.grad([], [])

    with pytest.raises(RuntimeError, match=r"One of the differentiated Tensors does not require grad"):
        torch.autograd.grad([], torch.tensor([1.0, 2.0], device=device))


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_grad_outputs_pairing_and_error_messages(device):
    x = _x(device)
    z = _unused(device)

    # Extra grad_outputs are ignored via zip semantics.
    (g1,) = torch.autograd.grad(
        (x * 2).sum(),
        x,
        grad_outputs=[torch.tensor(1.0, device=device), torch.tensor(2.0, device=device)],
    )
    assert g1.detach().cpu().tolist() == [2.0, 2.0]

    (g1_ignored,) = torch.autograd.grad(
        (x * 2).sum(),
        x,
        grad_outputs=[torch.tensor(1.0, device=device), "ignored"],
    )
    assert g1_ignored.detach().cpu().tolist() == [2.0, 2.0]

    (g2,) = torch.autograd.grad(
        [x * 2, (x * 3).sum()],
        x,
        grad_outputs=[
            torch.ones(2, device=device),
            torch.tensor(1.0, device=device),
            torch.tensor(5.0, device=device),
        ],
    )
    assert g2.detach().cpu().tolist() == [5.0, 5.0]

    # Fewer grad_outputs than outputs raises the engine message.
    with pytest.raises(RuntimeError, match=r"^got 2 tensors and 1 gradients$"):
        torch.autograd.grad(
            [x * 2, (x * 3).sum()],
            x,
            grad_outputs=[torch.ones(2, device=device)],
        )

    # Non-scalar implicit gradient and non-Tensor grad_outputs messages.
    with pytest.raises(
        RuntimeError,
        match=r"^grad can be implicitly created only for scalar outputs$",
    ):
        torch.autograd.grad(x * 2, x)

    with pytest.raises(
        RuntimeError,
        match=r"^grad can be implicitly created only for scalar outputs$",
    ):
        torch.autograd.grad(x * 2, x, grad_outputs=[None])

    with pytest.raises(
        TypeError,
        match=r"^gradients can be either Tensors or None, but got float$",
    ):
        torch.autograd.grad((x * 2).sum(), x, grad_outputs=[1.0])

    with pytest.raises(
        RuntimeError,
        match=r"Set allow_unused=True if this is the desired behavior\.$",
    ):
        torch.autograd.grad((x * 2).sum(), [x, z])


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_grad_type_validation_element_index_and_only_inputs_warning(device):
    x = _x(device)

    with pytest.raises(AssertionError, match=r"^Expected output to be a torch\.Tensor$"):
        torch.autograd.grad([(x * 2).sum(), 3], x)

    with pytest.raises(
        RuntimeError,
        match=r"^all inputs have to be Tensors or GradientEdges, but got int$",
    ):
        torch.autograd.grad((x * 2).sum(), [x, 3])

    with pytest.raises(
        RuntimeError,
        match=r"^all inputs have to be Tensors or GradientEdges, but got str$",
    ):
        torch.autograd.grad((x * 2).sum(), {"a": x})

    with pytest.raises(
        RuntimeError,
        match=r"^element 1 of tensors does not require grad and does not have a grad_fn$",
    ):
        torch.autograd.grad([(x * 2).sum(), x.detach() * 3], x)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        (g,) = torch.autograd.grad((x * 2).sum(), x, only_inputs=False)
    assert g.detach().cpu().tolist() == [2.0, 2.0]
    assert any(
        issubclass(item.category, FutureWarning)
        and "only_inputs argument is deprecated" in str(item.message)
        for item in caught
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_grad_batched_contracts(device):
    x = _x(device)
    z = _unused(device)

    (g_extra,) = torch.autograd.grad(
        (x * 2).sum(),
        x,
        grad_outputs=[torch.ones(3, device=device), torch.ones(3, device=device)],
        is_grads_batched=True,
    )
    assert tuple(g_extra.shape) == (3, 2)
    assert g_extra.detach().cpu().tolist() == [[2.0, 2.0]] * 3

    with pytest.raises(ValueError, match=r"vmap\(vjp, in_dims=0"):
        torch.autograd.grad((x * 2).sum(), x, is_grads_batched=True)

    with pytest.raises(ValueError, match=r"vmap\(vjp, in_dims=0"):
        torch.autograd.grad((x * 2).sum(), x, grad_outputs=[None], is_grads_batched=True)

    with pytest.raises(RuntimeError, match=r"^grad can be implicitly created only for scalar outputs$"):
        torch.autograd.grad(x * 2, x, is_grads_batched=True)

    with pytest.raises(
        ValueError,
        match=r"Expected all tensors to have the same size in the mapped dimension, got sizes \[3, 2\]",
    ):
        torch.autograd.grad(
            [x * 2, (x * 3).sum()],
            x,
            grad_outputs=[torch.ones(3, 2, device=device), torch.ones(2, device=device)],
            is_grads_batched=True,
        )

    with pytest.raises(
        RuntimeError,
        match=r"Set allow_unused=True if this is the desired behavior\.$",
    ):
        torch.autograd.grad(
            (x * 2).sum(),
            [x, z],
            grad_outputs=torch.ones(3, device=device),
            is_grads_batched=True,
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_backward_signature_grad_variables_and_pairing(device):
    assert list(inspect.signature(torch.autograd.backward).parameters) == [
        "tensors",
        "grad_tensors",
        "retain_graph",
        "create_graph",
        "grad_variables",
        "inputs",
    ]

    x = _x(device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.autograd.backward(
            (x * 2).sum(),
            grad_variables=[torch.tensor(2.0, device=device)],
        )
    assert x.grad.detach().cpu().tolist() == [4.0, 4.0]
    assert any(
        issubclass(item.category, FutureWarning)
        and "`grad_variables` is deprecated. Use `grad_tensors` instead." in str(item.message)
        for item in caught
    )

    x_conflict = _x(device)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(
            RuntimeError,
            match=r"`grad_tensors` and `grad_variables` \(deprecated\) arguments both passed to `backward\(\)`",
        ):
            torch.autograd.backward(
                (x_conflict * 2).sum(),
                grad_tensors=[torch.tensor(1.0, device=device)],
                grad_variables=[torch.tensor(2.0, device=device)],
            )

    # Extra grad_tensors ignored on single and multi outputs.
    x_single = _x(device)
    torch.autograd.backward(
        (x_single * 2).sum(),
        grad_tensors=[torch.tensor(1.0, device=device), torch.tensor(2.0, device=device)],
    )
    assert x_single.grad.detach().cpu().tolist() == [2.0, 2.0]

    x_multi = _x(device)
    torch.autograd.backward(
        [(x_multi * 2).sum(), (x_multi * 3).sum()],
        grad_tensors=[
            torch.tensor(1.0, device=device),
            torch.tensor(2.0, device=device),
            torch.tensor(5.0, device=device),
        ],
    )
    assert x_multi.grad.detach().cpu().tolist() == [8.0, 8.0]

    # Fewer grad_tensors raises engine message.
    x_few = _x(device)
    with pytest.raises(RuntimeError, match=r"^got 2 tensors and 1 gradients$"):
        torch.autograd.backward(
            [(x_few * 2).sum(), (x_few * 3).sum()],
            grad_tensors=[torch.tensor(1.0, device=device)],
        )

    # Non-Tensor grad_tensors element raises TypeError matching PyTorch.
    x_float = _x(device)
    with pytest.raises(
        TypeError,
        match=r"^gradients can be either Tensors or None, but got float$",
    ):
        torch.autograd.backward((x_float * 2).sum(), grad_tensors=[1.0])


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_backward_output_inputs_and_index_validation(device):
    x = _x(device)

    with pytest.raises(AssertionError, match=r"^Expected output to be a torch\.Tensor$"):
        torch.autograd.backward([3])

    with pytest.raises(AssertionError, match=r"^Expected output to be a torch\.Tensor$"):
        torch.autograd.backward([(x * 2).sum(), 3])

    with pytest.raises(
        RuntimeError,
        match=r"^`inputs` argument to `backward\(\)` cannot be empty\.$",
    ):
        torch.autograd.backward((x * 2).sum(), inputs=[])

    with pytest.raises(
        RuntimeError,
        match=r"^`inputs` argument to `backward\(\)` cannot be empty\.$",
    ):
        torch.autograd.backward([], inputs=[])

    with pytest.raises(
        RuntimeError,
        match=r"^all inputs have to be Tensors or GradientEdges, but got int$",
    ):
        torch.autograd.backward((x * 2).sum(), inputs=[x, 3])

    with pytest.raises(
        RuntimeError,
        match=r"^can't retain_grad on Tensor that has requires_grad=False$",
    ):
        torch.autograd.backward(
            (x * 2).sum(),
            inputs=[torch.tensor([3.0, 4.0], device=device)],
        )

    with pytest.raises(
        RuntimeError,
        match=r"^element 1 of tensors does not require grad and does not have a grad_fn$",
    ):
        torch.autograd.backward([(x * 2).sum(), x.detach() * 3])
