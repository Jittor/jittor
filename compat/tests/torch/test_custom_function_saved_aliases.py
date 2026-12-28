"""Rebind input aliases without dropping caller identity or mutation checks."""

import os

import numpy as np
import pytest
import torch


@pytest.fixture(params=os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("ready", [False, True])
def test_mixed_saved_alias_and_direct_input_keep_higher_derivatives(device, ready):
    class Cubic(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.old_id = value.id
            alias = value._alias()
            if ready:
                alias.sync()
            ctx.save_for_backward(value, alias, None, alias)
            return value * value * value

        @staticmethod
        def backward(ctx, dy):
            direct, alias, unused, repeated = ctx.saved_tensors
            assert direct is x
            assert alias is repeated and unused is None
            assert alias.id == direct.id
            assert ctx._taped_input_rebinds == {ctx.old_id: direct.id}
            return 3 * dy * direct * alias

    x = torch.tensor([2., -3.], device=device, requires_grad=True)
    first, = torch.autograd.grad(Cubic.apply(x).sum(), x, create_graph=True)
    second, = torch.autograd.grad(first.sum(), x)
    np.testing.assert_array_equal(first.detach().cpu().numpy(), [12., 27.])
    np.testing.assert_array_equal(second.detach().cpu().numpy(), [12., -18.])


def test_saved_alias_alone_still_checks_the_original_storage_version(device):
    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value._alias())
            return value * value

        @staticmethod
        def backward(ctx, dy):
            saved, = ctx.saved_tensors
            return 2 * dy * saved

    x = torch.tensor([2., 3.], device=device, requires_grad=True)
    y = Square.apply(x)
    with torch.no_grad():
        x.add_(1.)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()
