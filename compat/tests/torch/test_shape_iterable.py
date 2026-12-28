"""Shape arguments remain reusable in Python and autocast consumers."""
from collections.abc import Iterable, Iterator

import pytest
import torch


@pytest.mark.parametrize("dims", [(), (0, 3), (2, 3, 4)])
def test_shape_supports_repeatable_iteration(dims):
    shape = torch.empty(dims).shape
    assert isinstance(shape, Iterable)
    assert not isinstance(shape, Iterator)
    assert tuple(shape) == tuple(shape) == dims
    assert len(shape) == len(dims)


def test_amp_cast_does_not_consume_shape_arguments():
    class Context:
        pass

    @torch.amp.custom_fwd(device_type="cpu", cast_inputs=torch.float32)
    def observe(ctx, x, shape):
        return x.dtype, tuple(shape), tuple(shape)

    x = torch.ones((2, 3), dtype=torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        assert observe(Context(), x, x.shape) == (torch.float32, (2, 3), (2, 3))
