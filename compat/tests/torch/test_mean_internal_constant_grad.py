"""A mean's internal divisor is constant, never a differentiable Tensor input."""
import pytest
import torch


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('requires_grad', [False, True])
def test_mean_follows_only_real_input_gradient_policy(dtype, requires_grad):
    value = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]], dtype=dtype,
                         device='cpu', requires_grad=requires_grad)
    result = value.mean(dim=-1, keepdim=True)
    assert result.requires_grad is requires_grad
    torch.testing.assert_close(result, torch.tensor([[2.5], [6.5]], dtype=dtype), rtol=0, atol=0)
    if requires_grad:
        result.sum().backward()
        torch.testing.assert_close(value.grad, torch.full_like(value, 0.25), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_mean_does_not_activate_no_grad_strided_destination(dtype):
    source = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]], dtype=dtype, device='cpu')
    with torch.no_grad():
        backing = torch.empty((2, 6), dtype=dtype, device='cpu')
        view = backing[:, :4]
        view.copy_(source)
    averaged = source.mean(dim=-1, keepdim=True)
    assert not averaged.requires_grad
    view.copy_(averaged)
    assert not view.requires_grad and not backing.requires_grad
    # This actual use must preserve upstream's grad-mode view safety checks.
    torch.testing.assert_close(view + 1, torch.tensor([[3.5]*4, [7.5]*4], dtype=dtype), rtol=0, atol=0)
