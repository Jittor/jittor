"""One-hot router masks must stay on the real ACL device with fallback forbidden."""

import jittor as jt
import numpy as np
import pytest

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("shape,classes", [((4, 8), 128), ((), 5), ((0, 8), 128)])
def test_acl_one_hot_values_and_router_mean(shape, classes):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    values = (np.arange(np.prod(shape, dtype=int), dtype="int64") % classes).reshape(shape)
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_cuda=1, use_acl=1), forbid_backend_fallbacks():
        result = jt.nn.one_hot(jt.array(values, dtype="int64"), classes)
        result.sync()
        assert result.location() == "device" and str(result.dtype) == "int64"
        np.testing.assert_array_equal(result.numpy(), (values[..., None] == np.arange(classes)).astype("int64"))
        if shape == (4, 8):
            mean = result.float32().mean(0)
            mean.sync()
            assert mean.location() == "device"
            np.testing.assert_array_equal(mean.numpy(), (values[..., None] == np.arange(classes)).mean(0))
    assert jt.core.backend_fallback_count() == before


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("size", [0, 10, 8201])
def test_acl_histc_integer_classes(dtype, size):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    ids = np.resize(np.array([-1, 0, 1, 7, 7, 12, 126, 127, 127, 128], dtype=dtype), size)
    expected = np.bincount(ids[(ids >= 0) & (ids < 128)], minlength=128)
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_cuda=1, use_acl=1), forbid_backend_fallbacks():
        counts = jt.histc(jt.array(ids, dtype=dtype), bins=128, min=0, max=127)
        counts.sync()
        assert counts.location() == "device" and str(counts.dtype) == dtype
        np.testing.assert_array_equal(counts.numpy(), expected)
    assert jt.core.backend_fallback_count() == before
