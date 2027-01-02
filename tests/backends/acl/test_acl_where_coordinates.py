"""Dynamic coordinate shapes for native ACL where."""
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("lazy", [0, 1])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("data", [
    [0, 0, 0],
    [2, -3, 4],
    [[0, 1, 0], [4, 0, -1]],
    [[[1, 0], [0, 1]], [[0, 0], [-2, 0]]],
])
def test_acl_native_where_dynamic_coordinates(lazy, dtype, data):
    if not getattr(jt.compiler, "has_acl", False):
        pytest.skip("requires Ascend ACL")
    with jt.flag_scope(use_cuda=1, lazy_execution=lazy), forbid_backend_fallbacks():
        reference = np.asarray(data)
        expected = np.nonzero(reference)
        coords = jt.where(data, dtype=dtype)
        assert isinstance(coords, tuple) and len(coords) == reference.ndim
        initial = [-reference.size] if lazy else [expected[0].size]
        assert all(c.uncertain_shape == initial for c in coords)
        for actual, wanted in zip(coords, expected):
            assert str(actual.dtype) == dtype
            np.testing.assert_array_equal(actual.numpy(), wanted)
            assert actual.uncertain_shape == [wanted.size]
