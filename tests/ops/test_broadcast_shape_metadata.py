"""Broadcasting is independent of storage placement and payload size."""

from itertools import product

import numpy as np
import pytest

import jittor as jt
from jittor._core.shapes import broadcast_shape


def test_shape_combinations_match_numpy():
    cases = [(), (0,), (1,), (2,), (3, 1), (1, 2), (0, 2), (2, 1, 1)]
    assert broadcast_shape() == ()
    for shapes in product(cases, repeat=3):
        try:
            expected = np.broadcast_shapes(*shapes)
        except ValueError:
            expected = None
        assert broadcast_shape(*shapes) == expected, shapes


def test_acl_index_metadata_for_empty_scalar_and_nested_indices():
    from jittor.backends.acl.kernels.ops._indexing import indexed_shape

    for op in ("getitem", "setitem"):
        assert indexed_shape((2, 3, 4), ([],), op) == (0, 3, 4)
        assert indexed_shape((2, 3, 4), (1, [0, 2]), op) == (2, 4)
        assert indexed_shape((2, 3, 4), ([[0], [1]], (2, 0, 1)), op) == (2, 3, 4)
        assert indexed_shape((2, 3, 4), (jt.array([[0], [1]]), [1, 2]), op) == (2, 2, 4)
        with pytest.raises(ValueError, match=op + " indices cannot be broadcast"):
            indexed_shape((2, 3), ([0, 1], [0, 1, 2]), op)
        with pytest.raises(ValueError, match="ragged"):
            indexed_shape((2, 3), ([[0], [1, 1]],), op)


def test_atan2_broadcast_shapes_and_values():
    y = np.array([[1.0], [-2.0]], dtype=np.float32)
    x = np.array([3.0, 1.0, 4.0], dtype=np.float32)
    actual = jt.atan2(jt.array(y), jt.array(x))
    np.testing.assert_allclose(actual.numpy(), np.arctan2(y, x), rtol=1e-5)


@pytest.mark.parametrize("ragged", [[0, [1, 2]], [[1, 2], 0]])
def test_acl_ragged_scalar_and_sequence_indices(ragged):
    from jittor.backends.acl.kernels.ops._indexing import indexed_shape

    with pytest.raises(ValueError, match="ragged"):
        indexed_shape((3, 4), (ragged,), "getitem")
