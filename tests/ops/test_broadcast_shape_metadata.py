"""Broadcasting is independent of storage placement and payload size."""

from itertools import product

import numpy as np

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
