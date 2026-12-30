"""Native slice accumulation for split backward and pitched updates."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(params=("cpu", "acl"))
def device(request):
    if request.param == "acl":
        capability.require_accelerator("acl")
    with jt.flag_scope(use_cuda=int(request.param == "acl")), forbid_backend_fallbacks():
        yield request.param


@pytest.mark.parametrize("key,shape", [
    (np.s_[1:3], (2, 4, 6)),
    (np.s_[:, 1:3, 1:5], (3, 2, 4)),
    (np.s_[..., 1::2], (1, 1, 3)),
    (np.s_[1, :, 2], (4,)),
    (np.s_[1:1], (0, 4, 6)),
])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_native_accumulation_preserves_the_base(device, key, shape, dtype):
    source = np.arange(72, dtype=dtype).reshape(3, 4, 6)
    delta = np.arange(np.prod(shape), dtype=dtype).reshape(shape) / 4 + 1
    expected = source.copy()
    expected[key] += delta
    base = jt.array(source.copy())
    update = jt.array(delta.copy())
    result = jt.core.ops.setitem(base, key, update, "add")
    jt.sync([result, base, update])
    if device == "acl":
        assert result.location() == "device"
    np.testing.assert_array_equal(result.numpy(), expected)
    np.testing.assert_array_equal(base.numpy(), source)
    np.testing.assert_array_equal(update.numpy(), delta)


@pytest.mark.parametrize("disabled", [0, 1])
def test_split_grad_accumulates_distinct_seeds(device, disabled):
    with jt.flag_scope(gopt_disable=disabled):
        data = np.arange(36, dtype=np.float32).reshape(3, 12)
        x = jt.array(data.copy()).start_grad()
        first, middle, last = x.split(4, dim=1)
        loss = first.sum() * 2 + middle.sum() * 3 + last.sum() * 5 + x.sum()
        grad = jt.grad(loss, x)
        grad.sync()
        if device == "acl":
            assert grad.location() == "device"
        expected = np.repeat(np.array([3., 4., 6.], dtype=np.float32), 4)
        np.testing.assert_array_equal(grad.numpy(), np.broadcast_to(expected, data.shape))
