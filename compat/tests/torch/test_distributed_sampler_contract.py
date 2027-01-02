"""Regression tests for torch.utils.data.DistributedSampler contracts."""
import math
import pytest
import torch
from torch.utils.data import DistributedSampler


def _expected_indices(n, *, num_replicas, rank, shuffle=True, seed=0, epoch=0, drop_last=False):
    if shuffle:
        g = torch.Generator()
        g.manual_seed(seed + epoch)
        indices = torch.randperm(n, generator=g).tolist()
    else:
        indices = list(range(n))
    if drop_last and n % num_replicas != 0:
        num_samples = math.ceil((n - num_replicas) / num_replicas)
    else:
        num_samples = math.ceil(n / num_replicas)
    total_size = num_samples * num_replicas
    if not drop_last:
        padding_size = total_size - len(indices)
        if padding_size <= len(indices):
            indices += indices[:padding_size]
        else:
            indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]
    else:
        indices = indices[:total_size]
    return indices[rank:total_size:num_replicas]


def test_distributed_sampler_requires_initialized_process_group():
    dataset = list(range(6))
    for kwargs in ({}, {"num_replicas": 2}, {"rank": 0}):
        with pytest.raises(
            ValueError,
            match="Default process group has not been initialized",
        ):
            DistributedSampler(dataset, **kwargs)


@pytest.mark.parametrize(
    "n,num_replicas,rank,seed,epoch,drop_last",
    [
        (6, 2, 0, 0, 0, False),
        (6, 2, 1, 0, 0, False),
        (6, 3, 2, 0, 0, False),
        (6, 2, 0, 1, 0, False),
        (6, 2, 0, 7, 1, False),
        (5, 2, 0, 0, 0, False),
        (5, 2, 1, 0, 0, False),
        (10, 3, 1, 0, 0, False),
        (5, 2, 0, 0, 0, True),
        (0, 2, 0, 0, 0, False),
        (0, 2, 0, 0, 0, True),
    ],
)
def test_distributed_sampler_shuffle_matches_torch_generator_randperm(
    n, num_replicas, rank, seed, epoch, drop_last
):
    sampler = DistributedSampler(
        list(range(n)),
        num_replicas=num_replicas,
        rank=rank,
        shuffle=True,
        seed=seed,
        drop_last=drop_last,
    )
    if epoch:
        sampler.set_epoch(epoch)
    expected = _expected_indices(
        n,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=True,
        seed=seed,
        epoch=epoch,
        drop_last=drop_last,
    )
    assert list(sampler) == expected
    assert len(sampler) == len(expected)


def test_distributed_sampler_preserves_arg_values_and_validation_contracts():
    dataset = list(range(6))

    s = DistributedSampler(dataset, num_replicas=2, rank=0)
    s.set_epoch(1.9)
    assert s.epoch == 1.9
    s.set_epoch("x")
    assert s.epoch == "x"

    with pytest.raises(TypeError):
        DistributedSampler(dataset, num_replicas="2", rank=0)

    with pytest.raises(TypeError):
        list(DistributedSampler(dataset, num_replicas=2.0, rank=0))

    with pytest.raises(TypeError):
        list(DistributedSampler(dataset, num_replicas=2, rank=1.9))

    with pytest.raises(TypeError):
        list(DistributedSampler(dataset, num_replicas=2, rank=0, seed="1"))

    with pytest.raises(
        ValueError,
        match=r"Invalid rank 0, rank should be in the interval \[0, -1\]",
    ):
        DistributedSampler(dataset, num_replicas=0, rank=0)

    with pytest.raises(
        ValueError,
        match=r"Invalid rank -1, rank should be in the interval \[0, 1\]",
    ):
        DistributedSampler(dataset, num_replicas=2, rank=-1)

    with pytest.raises(
        ValueError,
        match=r"Invalid rank 2, rank should be in the interval \[0, 1\]",
    ):
        DistributedSampler(dataset, num_replicas=2, rank=2)


def test_distributed_sampler_public_class_identity():
    assert DistributedSampler.__name__ == "DistributedSampler"
    assert DistributedSampler.__qualname__ == "DistributedSampler"
    assert DistributedSampler.__module__ == "torch.utils.data.distributed"
    assert torch.utils.data.distributed.DistributedSampler is DistributedSampler
    assert torch.utils.data.DistributedSampler is DistributedSampler
