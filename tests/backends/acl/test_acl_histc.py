"""Empty ACL histograms preserve the output contract of nonempty inputs."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.tensor import histc_acl


@pytest.mark.parametrize("dtype", ["int32", "int64", "float32"])
def test_empty_histogram_does_not_require_a_kernel(dtype):
    x = jt.empty((2, 0, 3), dtype=dtype)
    counts = histc_acl(x, 7, 0., 6.)
    assert counts.dtype == x.dtype
    np.testing.assert_array_equal(counts.numpy(), np.zeros(7, dtype=dtype))


@pytest.mark.parametrize("dtype", ["int32", "int64", "float32"])
@pytest.mark.parametrize("size", [0, 10, 8201])
def test_histogram_is_device_resident_and_includes_upper_bound(dtype, size):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL hardware")
    values = np.array([-1, 0, 1, 7, 7, 12, 126, 127, 127, 128], dtype=dtype)
    ids = np.resize(values, size)
    expected = np.bincount(ids[(ids >= 0) & (ids < 128)].astype(np.int64), minlength=128)
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(ids, dtype=dtype)
        counts = jt.histc(x, bins=128, min=0, max=127)
        counts.sync()
        assert counts.location() == "device"
        assert str(counts.dtype) == dtype
        np.testing.assert_array_equal(counts.numpy(), expected)
