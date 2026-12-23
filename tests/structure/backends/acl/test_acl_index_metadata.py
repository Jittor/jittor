"""ACL shape analysis must only inspect metadata, even for device indices."""
from itertools import product, zip_longest
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest


OPS = Path(__file__).resolve().parents[4] / "backends/acl/kernels/ops"
indexing = SimpleNamespace(**runpy.run_path(str(OPS / "_indexing.py")))


def _broadcast_reference(a, b):
    result = []
    for x, y in zip_longest(reversed(a), reversed(b), fillvalue=1):
        if x != 1 and y != 1 and x != y:
            return None
        result.append(y if x == 1 else x)
    return tuple(reversed(result))


def test_all_short_broadcasts_including_empty_axes():
    shapes = [shape for rank in range(4) for shape in product(range(4), repeat=rank)]
    for a, b in product(shapes, repeat=2):
        pair = SimpleNamespace(shape=a), SimpleNamespace(shape=b)
        assert indexing.broadcast_indices(pair) == _broadcast_reference(a, b), (a, b)


@pytest.mark.parametrize("op", ["getitem", "setitem"])
def test_advanced_indices_preserve_tail_and_match_errors(op):
    assert indexing.indexed_shape((2, 3, 4), ([[0], [1]], [1, 2, 0]), op) == [2, 3, 4]
    assert indexing.indexed_shape((2, 3, 4), ([],), op) == [0, 3, 4]
    assert indexing.indexed_shape((2, 3, 4), (1,), op) == [3, 4]
    with pytest.raises(ValueError, match=op + " indices cannot be broadcast"):
        indexing.indexed_shape((2, 3), ([0, 1], [0, 1, 2]), op)
    with pytest.raises(ValueError, match="ragged"):
        indexing.index_shape([[0], [1, 2]])
