"""Device floor remainder, including scalar metadata arithmetic and broadcasting."""

import numpy as np
import pytest
import jittor as jt

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _acl_device():
    require_accelerator("acl")
    with jt.flag_scope(use_acl=1, use_cuda=1):
        yield
        jt.sync_all(True)


def _remainder(left, right):
    before = jt.core.backend_fallback_count()
    with forbid_backend_fallbacks():
        # Native Jittor can otherwise narrow NumPy int64 inputs to int32.
        output = (jt.array(left, dtype=left.dtype.name)
                  % jt.array(right, dtype=right.dtype.name))
        output.sync()
        assert output.location() == "device"
        assert str(output.dtype) == np.result_type(left, right).name
        actual = output.numpy()
    assert jt.core.backend_fallback_count() == before
    assert tuple(output.shape) == np.broadcast_shapes(left.shape, right.shape)
    np.testing.assert_array_equal(actual, np.remainder(left, right))


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_signed_floor_remainder_broadcast(dtype):
    left = np.array([-7, -5, -4, -1, 0, 1, 4, 5, 7], dtype=dtype)[:, None]
    right = np.array([2, 3, -2, -3], dtype=dtype)[None, :]
    _remainder(left, right)


@pytest.mark.npu
def test_int64_scalar_remainder_and_padding_width():
    for value, divisor in [(7, 4), (-7, 4), (7, -4), (8, 4)]:
        left, right = np.array(value, np.int64), np.array(divisor, np.int64)
        _remainder(left, right)
        with forbid_backend_fallbacks():
            # The result stays scalar on ACL until the explicit item read.
            width = divisor - jt.array(left, dtype="int64") % divisor
            width.sync()
            assert tuple(width.shape) == () and width.location() == "device"
            assert str(width.dtype) == "int64"
            assert width.item() == divisor - value % divisor


@pytest.mark.npu
def test_int64_remainder_keeps_low_bits():
    left = np.array([2**53 + 1, -(2**53 + 1), 2**62 + 1, -(2**62 + 1)], np.int64)
    for divisor in (3, -3):
        _remainder(left, np.array(divisor, np.int64))


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_floating_floor_remainder(dtype):
    left = np.array([-7.5, -4.0, -0.5, 0., 0.5, 4., 7.5], dtype=dtype)[:, None]
    right = np.array([2., -2.], dtype=dtype)[None, :]
    _remainder(left, right)
