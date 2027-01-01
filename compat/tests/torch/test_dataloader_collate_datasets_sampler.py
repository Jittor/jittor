"""CPU contracts for torch.utils.data, checked against PyTorch 2.11."""
from collections import OrderedDict, UserDict, UserList, defaultdict, namedtuple
from collections.abc import Mapping, Sequence
import random
from types import MappingProxyType

import numpy as np
import pytest
import torch
from torch.utils.data import (
    ConcatDataset, DataLoader, Dataset, IterableDataset, StackDataset, Subset,
    WeightedRandomSampler, default_collate, default_convert, get_worker_info,
)


class ReadOnlyMap(Mapping):
    def __init__(self, values):
        self.values_by_key = dict(values)

    def __getitem__(self, key):
        return self.values_by_key[key]

    def __iter__(self):
        return iter(self.values_by_key)

    def __len__(self):
        return len(self.values_by_key)


class ReadOnlySequence(Sequence):
    def __init__(self, values):
        self.data = tuple(values)

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


Point = namedtuple("Point", "x name")


@pytest.mark.parametrize("values,dtype,expected", [
    ([1, 2.5], torch.float32, [1., 2.5]),
    ([True, 2], torch.int64, [1, 2]),
    ([False, True], torch.bool, [False, True]),
    ([1.5, 2], torch.float64, [1.5, 2.]),
])
def test_numeric_promotion(values, dtype, expected):
    out = default_collate(values)
    assert out.dtype == dtype and out.tolist() == expected


def test_mixed_tensor_and_numpy_promotion():
    for make in (torch.tensor, np.array):
        rows = [make([1, 2]), make(np.array([1.5, 2.5], dtype=np.float32))]
        out = default_collate(rows)
        assert out.dtype == torch.float32
        assert out.tolist() == [[1., 2.], [1.5, 2.5]]


@pytest.mark.parametrize("value", [None, {1}, object(), np.array(["x"]),
                                    np.array([b"x"]), np.array([{}], dtype=object)])
def test_unsupported_samples(value):
    with pytest.raises(TypeError) as exc:
        default_collate([value, value])
    found = value.dtype if isinstance(value, np.ndarray) else type(value)
    assert str(exc.value) == (
        "default_collate: batch must contain tensors, numpy arrays, numbers, "
        f"dicts or lists; found {found}"
    )
    assert default_convert(value) is value


@pytest.mark.parametrize("make", [OrderedDict, UserDict, MappingProxyType, ReadOnlyMap,
                                   lambda obj: defaultdict(int, obj)])
def test_mapping_preserves_metadata_and_nested_types(make):
    source = make({"p": Point(np.array([1, 2]), "a")})
    converted = default_convert(source)
    batch = default_collate([source, source])
    for result in (converted, batch):
        assert type(result) is type(source)
        assert type(result["p"]) is Point
        assert isinstance(result["p"].x, torch.Tensor)
        if isinstance(source, defaultdict):
            assert result.default_factory is int
    assert isinstance(source["p"].x, np.ndarray)
    assert converted["p"].x.tolist() == [1, 2]
    assert batch["p"].x.tolist() == [[1, 2], [1, 2]]
    assert batch["p"].name == ("a", "a")


@pytest.mark.parametrize("make", [list, UserList, ReadOnlySequence, tuple])
def test_sequence_and_unbatched_conversion(make):
    row = make([np.int32(4), np.array([5.]), "tag"])
    converted = next(iter(DataLoader([row], batch_size=None)))
    batch = default_collate([row, row])
    for result in (converted, batch):
        assert type(result) is (list if make is tuple else make)
        assert result[0].dtype == torch.int32
        assert result[1].dtype == torch.float64
    assert converted[0].item() == 4 and converted[2] == "tag"
    assert batch[0].tolist() == [4, 4] and batch[2] == ("tag", "tag")
    assert isinstance(row[0], np.int32)


def test_ranges_strings_and_ragged_sequences():
    assert default_convert(range(2)) == [0, 1]
    assert [x.tolist() for x in default_collate([range(2)] * 2)] == [[0, 0], [1, 1]]
    for text in ("a", b"a", np.str_("a")):
        assert default_collate([text, text]) == [text, text]
        assert default_convert(text) is text
    tensor = torch.tensor(3)
    assert default_convert(tensor) is tensor
    with pytest.raises(RuntimeError, match="equal size"):
        default_collate([[1], [1, 2]])


class Stream(IterableDataset):
    def __iter__(self):
        return iter([1, 2])


def test_loader_iterator_and_attributes():
    from torch.utils.data.dataloader import _DatasetKind

    loader = DataLoader(range(5), batch_size=2)
    it = iter(loader)
    assert len(it) == 3 and next(it).tolist() == [0, 1] and len(it) == 3
    assert loader.in_order is True and loader.pin_memory_device == ""
    assert loader._dataset_kind == _DatasetKind.Map == 0 and not hasattr(loader, "shuffle")
    assert loader.prefetch_factor is None
    assert len(iter(DataLoader(range(3), batch_size=None))) == 3
    assert DataLoader(Stream())._dataset_kind == _DatasetKind.Iterable == 1
    with pytest.raises(TypeError):
        len(iter(DataLoader(Stream())))
    for device in ("cuda:0", 123):
        multi = DataLoader(range(4), num_workers=2, pin_memory_device=device, in_order=False)
        assert multi.pin_memory_device == device and multi.in_order is False
        assert multi.prefetch_factor == 2
    assert DataLoader(range(4), num_workers=1, prefetch_factor=3).prefetch_factor == 3
    with pytest.warns(UserWarning, match="pin_memory_device is deprecated"):
        iter(DataLoader([1], pin_memory=True, pin_memory_device="cuda:0"))
    with pytest.raises(TypeError) as exc:
        DataLoader([1], foo=1)
    assert str(exc.value) == "DataLoader.__init__() got an unexpected keyword argument 'foo'"


@pytest.mark.parametrize("options,reason", [
    (dict(multiprocessing_context="fork"), "multi-process loading"),
    (dict(multiprocessing_context=123), "multi-process loading"),
    (dict(prefetch_factor=1), "multiprocessing"),
    (dict(num_workers=1, prefetch_factor=-1), "non-negative"),
    (dict(num_workers=-1), "num_workers"),
    (dict(timeout=-1), "timeout"),
    (dict(persistent_workers=True), "persistent_workers"),
])
def test_loader_validation(options, reason):
    with pytest.raises(ValueError, match=reason):
        DataLoader(range(3), **options)


def test_concat_and_subset():
    with pytest.raises(AssertionError, match="empty iterable"):
        ConcatDataset(iter([]))
    with pytest.raises(AssertionError, match="does not support IterableDataset"):
        ConcatDataset([range(2), Stream()])
    concat = ConcatDataset([range(2), range(3)])
    with pytest.warns(FutureWarning, match="cumulative_sizes"):
        assert concat.cummulative_sizes is concat.cumulative_sizes
    assert concat.cumulative_sizes == [2, 5]

    class OverrideSubset(Subset):
        def __getitem__(self, index):
            return 10 * super().__getitem__(index)

    with pytest.raises(NotImplementedError, match="OverrideSubset overrides __getitem__"):
        OverrideSubset(range(4), [1, 3])

    class Valid(OverrideSubset):
        def __getitems__(self, indices):
            return [self[i] for i in indices]

    assert next(iter(DataLoader(Valid(range(4), [1, 3]), batch_size=2))).tolist() == [10, 30]


class Parent:
    def __init__(self):
        self.calls = []

    def __len__(self):
        return 4

    def __getitem__(self, index):
        raise AssertionError("batched fetch expected")

    def __getitems__(self, indices):
        self.calls.append(list(indices))
        return list(indices)


def test_stack_dataset_batch_protocol():
    left, right = Parent(), Parent()
    batches = list(DataLoader(StackDataset(left, right), batch_size=2))
    assert left.calls == right.calls == [[0, 1], [2, 3]]
    assert batches[1][1].tolist() == [2, 3]
    assert StackDataset(left, range(4)).__getitems__([3, 1]) == [(3, 3), (1, 1)]
    assert StackDataset(x=left, y=range(4)).__getitems__([1, 1]) == [{"x": 1, "y": 1}] * 2
    left.__getitems__ = lambda indices: []
    for stack in (StackDataset(left), StackDataset(x=left)):
        with pytest.raises(ValueError, match="Nested dataset's output size mismatch. Expected 1, got 0"):
            stack.__getitems__([0])


class Anchor(Dataset):
    def __init__(self):
        self.anchor = torch.zeros(2, requires_grad=True)
        self.init = []

    def __len__(self):
        return 8

    def __getitem__(self, index):
        worker = get_worker_info()
        return (index, worker.id, worker.seed, torch.initial_seed(),
                random.random(), float(np.random.rand()), torch.rand(1).item(), len(self.init))


def record_init(worker_id):
    info = get_worker_info()
    assert info.id == worker_id and info.seed == torch.initial_seed()
    info.dataset.init = info.dataset.init + [worker_id]


@pytest.mark.parametrize("collate", [tuple, None])
@pytest.mark.parametrize("init", [None, record_init])
def test_worker_rng_replay_and_isolation(collate, init):
    def replay():
        torch.manual_seed(123)
        loader = DataLoader(Anchor(), batch_size=2, num_workers=2,
                            worker_init_fn=init, collate_fn=collate)
        it = iter(loader)
        assert len(it) == 4
        rows = []
        for batch in it:
            rows.extend(batch if collate else zip(*(v.tolist() for v in batch)))
        assert get_worker_info() is None and torch.initial_seed() == 123
        return rows

    py_state, np_state = random.getstate(), np.random.get_state()
    rows = replay()
    assert rows == replay()
    assert random.getstate() == py_state
    np.testing.assert_equal(np.random.get_state(), np_state)
    assert [r[1] for r in rows] == [0, 0, 1, 1] * 2
    for i, wid, seed, initial, *_, count in rows:
        assert seed == initial == rows[0][2] + wid
        assert count == int(init is not None)
    for column in (4, 5, 6):
        assert len({r[column] for r in rows}) == 8


def test_weighted_sampler_zero_weights_and_tensor():
    torch.manual_seed(0)
    sampler = WeightedRandomSampler([1., 0., 0.], 2, replacement=False)
    assert isinstance(sampler.weights, torch.Tensor) and sampler.weights.dtype == torch.float64
    assert list(sampler) == [0, 1]
    assert list(WeightedRandomSampler([0., 1., 0.], 5)) == [1] * 5
    assert sorted(WeightedRandomSampler([0., 1., 2.], 3, False)) == [0, 1, 2]


@pytest.mark.parametrize("weights,n,replace,reason", [
    ([-1., 2.], 1, True, "element < 0"),
    ([float("nan"), 2.], 1, True, "nan"),
    ([float("inf"), 2.], 1, True, "inf"),
    ([], 1, True, "min"),
    ([0., 0.], 1, True, "sum of probabilities"),
    ([1., 2.], 3, False, "without replacement"),
])
def test_invalid_weights_fail_on_first_draw(weights, n, replace, reason):
    sampler = WeightedRandomSampler(weights, n, replace)
    draws = iter(sampler)
    with pytest.raises(RuntimeError, match=reason):
        next(draws)


@pytest.mark.parametrize("value,error,reason", [
    (5., ValueError, "shape ()"),
    ([[1, 2], [3, 4]], ValueError, "shape (2, 2)"),
    ("abc", TypeError, "invalid data type 'str'"),
    (None, TypeError, "must be real number, not NoneType"),
])
def test_invalid_weight_input(value, error, reason):
    with pytest.raises(error) as exc:
        WeightedRandomSampler(value, 1)
    assert reason in str(exc.value)


def test_mixed_scalar_and_tensor_errors():
    for scalar in (np.float32(1), np.int32(1)):
        result = default_collate([scalar, 2.5])
        assert result.dtype == torch.float32 and result.tolist() == [1., 2.5]
    with pytest.raises(TypeError, match="expected Tensor as element 1"):
        default_collate([torch.tensor([1]), [2]])
    with pytest.raises(RuntimeError, match="equal size"):
        default_collate([np.array([1]), np.array([2, 3])])


def test_weighted_sampler_reads_live_weights():
    weights = torch.tensor([1., 0.], dtype=torch.float64)
    sampler = WeightedRandomSampler(weights, 3)
    assert sampler.weights is weights
    draws = iter(sampler)
    weights[0] = 0
    weights[1] = 1
    assert list(draws) == [1, 1, 1]


class SeedStream(IterableDataset):
    def __init__(self):
        self.anchor = torch.zeros(1, requires_grad=True)
        self.init = []

    def __iter__(self):
        info = get_worker_info()
        yield (info.id, info.seed, torch.initial_seed(), len(self.init),
               random.random(), float(np.random.rand()), torch.rand(1).item())


def test_persistent_worker_streams_and_explicit_generator():
    def epochs():
        loader = DataLoader(SeedStream(), batch_size=None, num_workers=2, collate_fn=tuple,
                            worker_init_fn=record_init, persistent_workers=True,
                            generator=torch.Generator().manual_seed(321))
        return list(loader), list(loader)

    state = torch.get_rng_state()
    first, second = epochs()
    assert (first, second) == epochs()
    assert torch.equal(state, torch.get_rng_state())
    assert [row[0] for row in first] == [0, 1]
    for a, b in zip(first, second):
        assert a[:4] == b[:4]
        assert a[1] == a[2] and a[3] == 1
        assert all(x != y for x, y in zip(a[4:], b[4:]))
