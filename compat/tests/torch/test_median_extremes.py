"""Full medians keep their selected value independent of the gradient rule."""

import os

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("values,expected,grad", [
    ([-np.inf, 2., 3.], 2., [0., 1., 0.]),
    ([np.inf, 1., 2.], 2., [0., 0., 1.]),
    ([1., np.inf, np.inf], np.inf, [0., .5, .5]),
    ([1., 2., np.nan], np.nan, [0., 0., 1.]),
    ([1., np.nan, np.nan], np.nan, [0., .5, .5]),
    ([1., 2., 2., 5.], 2., [0., .5, .5, 0.]),
    ([5e37] * 8, 5e37, [.125] * 8),
    ([], np.nan, []),
])
def test_full_median_selects_before_backpropagating(values, expected, grad):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    x = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
    with torch.no_grad():
        frozen = x.median()
    m = torch.median(x)
    assert tuple(m.shape) == tuple(frozen.shape) == ()
    assert m.device.type == frozen.device.type == device
    assert m.dtype == frozen.dtype == torch.float32
    assert m.requires_grad and not frozen.requires_grad
    np.testing.assert_equal(m.item(), np.float32(expected))
    np.testing.assert_equal(frozen.item(), np.float32(expected))
    m.backward()
    assert x.grad.device.type == device
    np.testing.assert_array_equal(x.grad.cpu().numpy(), np.asarray(grad, dtype=np.float32))
