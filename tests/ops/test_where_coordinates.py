"""Coordinate overloads retain the public shape and tuple contract."""
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("lazy", [0, 1])
def test_where_sequence_uses_native_shape_inference(lazy):
    with jt.flag_scope(lazy_execution=lazy), forbid_backend_fallbacks():
        coords = jt.where([[1, 0, 0], [0, 1, 1]], dtype="int32")
        assert isinstance(coords, tuple)
        assert len(coords) == 2
        for axis in coords:
            assert axis.uncertain_shape == ([-6] if lazy else [3])
        for axis, expected in zip(coords, ([0, 1, 1], [0, 1, 2])):
            np.testing.assert_array_equal(axis.numpy(), expected)
            assert axis.uncertain_shape == [3]
            assert str(axis.dtype) == "int32"


@pytest.mark.parametrize("dtype", [None, "int32", "int64"])
def test_where_tensor_returns_one_vector_per_axis(dtype):
    data = np.array([[1, 0, -1], [0, 0, 0]], dtype=np.int32)
    with forbid_backend_fallbacks():
        coords = jt.where(jt.array(data), dtype=dtype)
        assert isinstance(coords, tuple)
        assert len(coords) == data.ndim
        for axis, reference in zip(coords, np.nonzero(data)):
            assert str(axis.dtype) == (dtype or "int64")
            np.testing.assert_array_equal(axis.numpy(), reference)
