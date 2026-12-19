import jittor as jt
import numpy as np
import pytest

from jittor.dataset import Dataset
from jittor.dataset.utils import collate_batch


@pytest.mark.parametrize("first, second", [
    ([1, 2], [3]),
    ((1,), (2, 3)),
    ([], [1]),
])
def test_nested_sequences_cannot_silently_drop_fields(first, second):
    samples = [{"labels": first}, {"labels": second}]
    with pytest.raises(ValueError, match="length"):
        collate_batch(samples)


@pytest.mark.parametrize("second", [{"x": 3, "z": 4}, {"y": 3}, {}])
def test_nested_mappings_require_the_same_keys(second):
    with pytest.raises(ValueError, match="keys"):
        collate_batch([({"x": 1},), (second,)])


@pytest.mark.parametrize("samples", [
    [{"x": 1}, (2,)],
    [(1,), {"x": 2}],
    (["a"], "b"),
])
def test_non_matching_container_types_are_not_transposed(samples):
    with pytest.raises(TypeError, match="sample 1"):
        collate_batch(samples)


def test_custom_collation_can_still_handle_ragged_samples():
    samples = [[1], [2, 3]]
    dataset = Dataset(collate_fn=lambda batch: [len(row) for row in batch])
    assert dataset.collate_batch(samples) == [1, 2]


def test_matching_fields_follow_the_first_mapping_order():
    data = collate_batch([
        {"ids": ([1], 2), "name": "first"},
        {"name": "second", "ids": ([3], 4)},
    ])
    assert list(data) == ["ids", "name"]
    assert data["name"] == ["first", "second"]
    assert isinstance(data["ids"], tuple)
    assert isinstance(data["ids"][0], list)
    np.testing.assert_array_equal(data["ids"][0][0], [1, 3])
    np.testing.assert_array_equal(data["ids"][1], [2, 4])


class _WideSampleDataset(Dataset):
    def __getitem__(self, index):
        return {
            "id": 3_000_000_000 + index,
            "features": [np.float64(1 + index * 2**-40),
                         np.array([2**63 + index], dtype=np.uint64)],
        }


@pytest.mark.parametrize("workers", [0, 1])
def test_iteration_preserves_collated_values_with_or_without_workers(workers):
    dataset = _WideSampleDataset(batch_size=2, num_workers=workers,
                                 buffer_size=1 << 20).set_attrs(total_len=2)
    try:
        with jt.flag_scope(auto_convert_64_to_32=1):
            batch, = dataset
            assert jt.flags.auto_convert_64_to_32 == 1
        expected = (
            np.array([3_000_000_000, 3_000_000_001], np.int64),
            np.array([1, 1 + 2**-40], np.float64),
            np.array([[2**63], [2**63 + 1]], np.uint64),
        )
        value, unsigned = batch["features"]
        for field, reference in zip((batch["id"], value, unsigned), expected):
            actual = field.numpy()
            assert actual.dtype == reference.dtype
            np.testing.assert_array_equal(actual, reference)
    finally:
        dataset.terminate()
