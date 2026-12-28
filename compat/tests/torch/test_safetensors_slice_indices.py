"""A byte range must select the same elements as indexing the original tensor."""

import numpy as np
import pytest
import torch

safetensors = pytest.importorskip("safetensors")
st = pytest.importorskip("safetensors.torch")

ALL = slice(None)


@pytest.fixture
def lazy_rows(tmp_path):
    array = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    path = str(tmp_path / "index.safetensors")
    st.save_file({"x": torch.tensor(array)}, path)
    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        yield array, handle.get_slice("x")


@pytest.mark.parametrize("index", [
    (),
    np.array([2, 0]),
    (ALL, np.array([3, 0])),
    (np.array([0, 1]), Ellipsis, np.array([2, 4])),
    (np.array([False, True, True]), 0),
    (Ellipsis, 2),
    (1, 2, Ellipsis),
    (1, -1, 4),
    (1, -1, slice(2, 4)),
    (1, slice(3, 1)),
    (1, slice(1, 3), ALL),
    (1, slice(1, 3), 2),
])
def test_eager_and_lazy_selection_agree(lazy_rows, index):
    array, rows = lazy_rows
    expected = array[index]
    got = rows[index]
    assert tuple(got.shape) == expected.shape
    np.testing.assert_array_equal(got.numpy(), expected)


@pytest.mark.parametrize("index", [
    (ALL, ALL, ALL, ALL),
    (0, Ellipsis, ALL, ALL, ALL),
    (3, 0),
    (1, -5),
])
def test_out_of_bounds_indices_do_not_read_a_different_valid_range(lazy_rows, index):
    _, rows = lazy_rows
    with pytest.raises(IndexError):
        rows[index]
