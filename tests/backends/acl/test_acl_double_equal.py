"""FP64 Equal on Ascend uses EqTensor even for a Python number."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(params=[0, 1], ids=["optimized", "unoptimized"])
def acl_fp64(request):
    capability.require_accelerator("acl")
    with jt.flag_scope(use_acl=1, use_cuda=1, auto_convert_64_to_32=0,
                       gopt_disable=request.param), forbid_backend_fallbacks():
        yield


def _check_equal(result, expected):
    result.sync()
    assert result.location() == "device"
    assert str(result.dtype) == "bool"
    assert tuple(result.shape) == np.shape(expected)
    np.testing.assert_array_equal(result.numpy(), expected)


def test_acl_double_equal_dense(acl_fp64):
    tiny = np.nextafter(0., 1.)
    a = np.array([0., -0., 1., 1., -1., tiny, tiny, np.inf, -np.inf,
                  np.nan, np.nan, 1e300, .1], dtype=np.float64)
    b = np.array([-0., 0., 1., np.nextafter(1., 2.), -1., 0., tiny, np.inf,
                  np.inf, np.nan, 1., np.nextafter(1e300, np.inf), .1], dtype=np.float64)
    for shape in [(13,), (1, 13)]:
        x, y = jt.array(a.reshape(shape)), jt.array(b.reshape(shape))
        assert str(x.dtype) == str(y.dtype) == "float64"
        _check_equal(x == y, (a == b).reshape(shape))


def test_acl_double_equal_scalar(acl_fp64):
    value = jt.array(np.array(1., dtype=np.float64))
    assert str(value.dtype) == "float64" and tuple(value.shape) == ()
    _check_equal(value == 1, True)
    _check_equal(1 == value, True)
    _check_equal(value == float(np.nextafter(1., 2.)), False)
