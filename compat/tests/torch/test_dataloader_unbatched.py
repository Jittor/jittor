"""Unbatched collation and sized iterable datasets share loader semantics."""

import pytest
import torch


class SizedStream(torch.utils.data.IterableDataset):
    def __len__(self):
        return 3

    def __iter__(self):
        return iter((1, 2, 3))


class ShardedStream(SizedStream):
    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        samples = tuple(super().__iter__())
        return iter(samples if worker is None else samples[worker.id::worker.num_workers])


@pytest.mark.parametrize("workers", (0, 2))
@pytest.mark.parametrize("dataset", ([1, 2, 3], SizedStream()))
def test_unbatched_loader_calls_collate_on_each_sample(workers, dataset):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=workers,
        collate_fn=lambda sample: ("sample", sample * 10))
    # Each worker gets its own copy of an unsharded iterator.
    repeats = workers if workers and isinstance(dataset, SizedStream) else 1
    assert list(loader) == [("sample", value) for value in (10, 20, 30) for _ in range(repeats)]


@pytest.mark.parametrize("workers", (0, 2))
def test_sized_iterable_dataset_batches_without_indexing(workers):
    loader = torch.utils.data.DataLoader(
        SizedStream(), batch_size=2, num_workers=workers, collate_fn=tuple)
    expected = [(1, 2), (1, 2), (3,), (3,)] if workers else [(1, 2), (3,)]
    assert list(loader) == expected


@pytest.mark.parametrize("workers", (0, 2))
def test_explicit_worker_sharding_yields_each_sample_once(workers):
    loader = torch.utils.data.DataLoader(
        ShardedStream(), batch_size=None, num_workers=workers,
        collate_fn=lambda sample: ("sample", sample * 10))
    assert list(loader) == [("sample", 10), ("sample", 20), ("sample", 30)]
    batched = torch.utils.data.DataLoader(
        ShardedStream(), batch_size=2, num_workers=workers, collate_fn=tuple)
    expected = [(1, 3), (2,)] if workers else [(1, 2), (3,)]
    assert list(batched) == expected


@pytest.mark.parametrize("factory,source", (
    (torch.utils.data.BatchSampler, range(3)),
    (torch.utils.data.DataLoader, range(3)),
    (torch.utils.data.DataLoader, SizedStream()),
))
@pytest.mark.parametrize("batch_size,drop_last,option", (
    (0, False, "batch_size"),
    (-1, False, "batch_size"),
    (True, False, "batch_size"),
    (2.5, False, "batch_size"),
    ("2", False, "batch_size"),
    (2, 0, "drop_last"),
    (2, "False", "drop_last"),
))
def test_invalid_batch_options_raise_at_construction(factory, source, batch_size, drop_last, option):
    with pytest.raises(ValueError, match=option):
        factory(source, batch_size=batch_size, drop_last=drop_last)


def test_batch_sampler_requires_size_even_when_loader_can_disable_batching():
    with pytest.raises(ValueError, match="batch_size"):
        torch.utils.data.BatchSampler(range(3), batch_size=None, drop_last=False)


# Each worker gets its own copy of the unsharded stream.
@pytest.mark.parametrize("dataset,workers,expected", (
    ([1, 2, 3], 0, [10, 20, 30]),
    ([1, 2, 3], 2, [10, 20, 30]),
    (SizedStream(), 0, [10, 20, 30]),
    (SizedStream(), 2, [10, 10, 20, 20, 30, 30]),
))
def test_unbatched_loader_explicit_worker_order(dataset, workers, expected):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=workers,
        collate_fn=lambda sample: ("sample", sample * 10))
    assert list(loader) == [("sample", value) for value in expected]


@pytest.mark.parametrize("workers,drop_last,expected", (
    (0, False, [(1, 2), (3,)]),
    (0, True, [(1, 2)]),
    (2, False, [(1, 2), (1, 2), (3,), (3,)]),
    (2, True, [(1, 2), (1, 2)]),
))
def test_sized_iterable_dataset_drop_last(workers, drop_last, expected):
    loader = torch.utils.data.DataLoader(
        SizedStream(), batch_size=2, num_workers=workers, drop_last=drop_last, collate_fn=tuple)
    assert list(loader) == expected


def test_unbatched_default_preserves_sample_structure():
    samples = [{"value": 1}, {"value": 2}]
    assert list(torch.utils.data.DataLoader(samples, batch_size=None)) == samples


class BatchMap(torch.utils.data.Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return ('scalar', index)

    def __getitems__(self, indices):
        return [('batch', index * 10) for index in indices]


@pytest.mark.parametrize('workers', (0, 2))
def test_map_batch_hook_preserves_sampler_order_duplicates_and_tail(workers):
    loader = torch.utils.data.DataLoader(
        BatchMap(), batch_sampler=[[3, 1, 3], [2]], num_workers=workers,
        collate_fn=tuple)
    assert list(loader) == [(('batch', 30), ('batch', 10), ('batch', 30)),
                            (('batch', 20),)]


def test_unbatched_loader_does_not_call_map_batch_hook():
    loader = torch.utils.data.DataLoader(BatchMap(), batch_size=None, collate_fn=tuple)
    assert list(loader) == [('scalar', index) for index in range(4)]


def test_batch_hook_exception_is_not_replaced_by_scalar_fetch():
    class BrokenBatch(BatchMap):
        def __getitems__(self, indices):
            raise RuntimeError('batch fetch failed')

    with pytest.raises(RuntimeError, match='batch fetch failed'):
        next(iter(torch.utils.data.DataLoader(BrokenBatch(), batch_size=2)))


def test_iterable_loader_does_not_call_map_batch_hook():
    class StreamWithHook(SizedStream):
        def __getitems__(self, indices):
            raise AssertionError('iterable streams must be consumed through their iterator')

    loader = torch.utils.data.DataLoader(StreamWithHook(), batch_size=2, collate_fn=tuple)
    assert list(loader) == [(1, 2), (3,)]
