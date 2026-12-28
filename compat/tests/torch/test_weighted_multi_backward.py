"""A weighted multi-root VJP uses one traversal and one accumulation per leaf."""

import pytest
import torch


@pytest.mark.parametrize("filtered", [False, True])
def test_weighted_backward_accumulates_once_and_honours_inputs(filtered):
    x = torch.tensor([2., 3.], requires_grad=True)
    other = torch.tensor([1., 4.], requires_grad=True)
    seen = []
    handle = x.register_hook(lambda grad: seen.append(grad.tolist()))
    seeds = (torch.tensor([2., -1.]), torch.tensor([.25, 2.]))
    first, second = x * x, x * other
    try:
        torch.autograd.backward([first, second], seeds, inputs=(x,) if filtered else None)
    finally:
        handle.remove()
    assert seen == [[8.25, 2.]]
    assert x.grad.tolist() == seen[0]
    if filtered:
        assert other.grad is None
    else:
        assert other.grad.tolist() == [.5, 6.]


def test_weighted_backward_reuses_the_graph_only_when_requested():
    x = torch.tensor([2., 3.], requires_grad=True)
    y = 2 * x
    weights = [torch.tensor([1., 0.]), torch.tensor([0., -1.])]
    torch.autograd.backward([y, y], weights, retain_graph=True)
    assert x.grad.tolist() == [2., -2.]
    torch.autograd.backward([y, y], weights)
    assert x.grad.tolist() == [4., -4.]


def test_invalid_second_seed_leaves_the_shared_leaf_untouched():
    x = torch.tensor([2.], requires_grad=True)
    y = x * x
    with pytest.raises(RuntimeError, match="Mismatch in shape"):
        torch.autograd.backward([y, y], [torch.full_like(y, 2.), torch.tensor(1.)])
    assert x.grad is None
