"""Both FusedSgdOp registrations share one argument and storage contract."""
from unittest.mock import patch

import pytest

import jittor as jt
from jittor.backends.cuda.kernels.optim.fused_sgd_cuda import (
    _fused_sgd_cuda, _supports_fused_sgd,
)
from jittor.optim.algorithms.sgd import _fused_sgd_cpu, _supports_fused_sgd_cpu


@pytest.mark.parametrize("kernel", [_fused_sgd_cpu, _fused_sgd_cuda], ids=["cpu", "cuda"])
@pytest.mark.parametrize("step,momentum", [(1, 0.), (2, 0.75)])
@pytest.mark.parametrize("live", [False, True])
def test_fused_update_preserves_argument_order_and_write_dependencies(kernel, step, momentum, live):
    entries = [(object(), object(), object()) for _ in range(2)]
    params, gradients, velocities = map(list, zip(*entries))
    results = [object() for _ in range(4)]
    rate = jt.array([0.25]).stop_grad() if live else 0.25
    with patch.object(jt, "fused_sgd", return_value=results) as launch:
        pairs = kernel(entries, rate, momentum, 0.125, 0., False, step, maximize=True)
    launch.assert_called_once_with(
        params, velocities, gradients, 0. if live else rate, momentum,
        0.125, 0., False, True, step == 1, [rate] if live else [],
    )
    assert pairs == list(zip(results[:2], results[2:] if momentum else velocities))
    assert kernel.accepts_live_lr and kernel.supports_maximize


def test_layout_is_shared_but_device_dtype_policies_stay_independent():
    for dtype, supports_cuda in (("float32", True), ("float64", False)):
        p, g, v = [jt.ones((4,), dtype=dtype).stop_grad() for _ in range(3)]
        jt.sync([p, g, v])
        assert _supports_fused_sgd_cpu([p, g, v])
        assert _supports_fused_sgd([p, g, v]) is supports_cuda
        for supports in (_supports_fused_sgd_cpu, _supports_fused_sgd):
            assert not supports([p, g, p])
            assert not supports([p, p, v])
            assert not supports([p, g])
