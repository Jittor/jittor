"""Public random_split dataset views, rounding and generator ownership."""

import inspect
import pickle
import types
import warnings

import pytest
import torch
from torch.utils.data import Dataset, Subset, random_split
from torch.utils.data.dataset import random_split as dataset_random_split


class _UnreadDataset(Dataset):
    def __init__(self, length):
        self.length = length
        self.reads = []
        self.tag = "sample"

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self.reads.append(index)
        return (self.tag, index)


def _indices(parts):
    return [index for part in parts for index in part.indices]


def test_random_split_exports_real_subset_views_without_reading_samples():
    assert random_split is dataset_random_split
    dataset = _UnreadDataset(11)
    parts = random_split(dataset, [3, 0, 8], generator=torch.Generator().manual_seed(9))
    assert [len(part) for part in parts] == [3, 0, 8]
    assert all(isinstance(part, Subset) and part.dataset is dataset for part in parts)
    assert dataset.reads == []
    assert sorted(_indices(parts)) == list(range(11))
    index = parts[0].indices[0]
    assert parts[0][0] == ("sample", index)
    assert dataset.reads == [index]
    dataset.tag = "mutated"
    assert parts[0][0] == ("mutated", index)


def test_fraction_lengths_distribute_remainder_and_preserve_input():
    lengths = [0.2, 0.3, 0.5]
    parts = random_split(range(11), lengths, generator=torch.Generator().manual_seed(3))
    assert [len(part) for part in parts] == [3, 3, 5]
    assert lengths == [0.2, 0.3, 0.5]
    assert sorted(_indices(parts)) == list(range(11))
    with pytest.warns(UserWarning, match="Length of split"):
        rounded = random_split(range(2), [0.25] * 4)
    assert [len(part) for part in rounded] == [1, 1, 0, 0]


def test_fraction_zero_split_warnings_and_integer_zero_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parts = random_split(range(5), [0.0, 0.0, 1.0])
    assert [len(part) for part in parts] == [0, 0, 5]
    assert len(caught) == 2
    assert all(item.category is UserWarning for item in caught)
    assert "index 0 is 0" in str(caught[0].message)
    assert "index 1 is 0" in str(caught[1].message)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parts = random_split(range(5), [0, 5])
    assert [len(part) for part in parts] == [0, 5]
    assert caught == []


@pytest.mark.parametrize("lengths", [[2, 2], [2, 4], [-0.1, 1.1], [1.1, -0.1]])
def test_invalid_lengths_raise_value_error(lengths):
    with pytest.raises(ValueError):
        random_split(range(5), lengths)


def test_empty_dataset_and_zero_integer_lengths():
    assert random_split([], []) == []
    parts = random_split([], [0, 0])
    assert [len(part) for part in parts] == [0, 0]
    assert all(part.dataset == [] for part in parts)


def test_explicit_generator_matches_one_randperm_and_leaves_global_stream_alone():
    before_global = torch.get_rng_state()
    generator = torch.Generator().manual_seed(725)
    reference = torch.Generator().manual_seed(725)
    expected = torch.randperm(17, generator=reference).tolist()
    parts = random_split(range(17), [4, 13], generator=generator)
    assert _indices(parts) == expected
    assert torch.equal(generator.get_state(), reference.get_state())
    assert torch.equal(torch.get_rng_state(), before_global)
    state = generator.get_state()
    first = _indices(random_split(range(17), [10, 7], generator=generator))
    generator.set_state(state)
    assert _indices(random_split(range(17), [10, 7], generator=generator)) == first


@pytest.mark.parametrize("mode", ["omitted", "none", "default_generator"])
def test_global_generator_modes_match_direct_randperm(mode):
    original = torch.get_rng_state()
    try:
        torch.manual_seed(818)
        initial = torch.get_rng_state()
        expected = torch.randperm(13).tolist()
        final = torch.get_rng_state()
        torch.set_rng_state(initial)
        kwargs = {} if mode == "omitted" else {
            "generator": None if mode == "none" else torch.default_generator,
        }
        parts = random_split(range(13), [3, 10], **kwargs)
        assert _indices(parts) == expected
        assert torch.equal(torch.get_rng_state(), final)
    finally:
        torch.set_rng_state(original)


def test_public_signature_has_the_actual_default_generator_and_pickles():
    parameter = inspect.signature(random_split).parameters["generator"]
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameter.default is torch.default_generator
    assert random_split.__defaults__[-1] is torch.default_generator
    assert not hasattr(random_split, "__wrapped__")
    assert pickle.loads(pickle.dumps(random_split)) is random_split


def test_frontend_binding_identity_reentry_and_transaction_restoration():
    if not hasattr(torch, "_torch_compat_install_context"):
        pytest.skip("Jittor installer binding and transaction contract")
    from jittor.compat import torch as compatibility
    from jittor.compat.transaction import InstallTransaction
    from jittor.compat.torch.fidelity import fidelity_of
    from jittor.compat.torch.installers import data

    original = torch.utils.data.random_split
    original_default = torch.default_generator
    record = fidelity_of("torch.utils.data.random_split")
    assert compatibility.install(torch) is torch
    assert torch.utils.data.random_split is original
    assert inspect.signature(original).parameters["generator"].default is original_default

    # A second publication binding is inspected while retained; it is not
    # executed as an inactive frontend. Factory owner routing is unchanged.
    second_namespace = types.SimpleNamespace(
        default_generator=torch.Generator().manual_seed(482), randperm=torch.randperm,
    )
    transaction = InstallTransaction("test.random_split.binding_restore")
    transaction.acquire()
    try:
        second = data._bind_random_split(second_namespace)
        transaction.mutate_attr(torch.utils.data, "random_split", second)
        transaction.mutate_attr(torch.utils.data.dataset, "random_split", second)
        assert torch.utils.data.random_split is torch.utils.data.dataset.random_split
        assert second is not original
        assert inspect.signature(second).parameters["generator"].default is second_namespace.default_generator
        assert inspect.signature(original).parameters["generator"].default is original_default
        assert second.__defaults__[-1] is second_namespace.default_generator
        assert not hasattr(second, "__wrapped__")
    finally:
        try:
            transaction.rollback()
        finally:
            transaction.release()
    assert torch.utils.data.random_split is torch.utils.data.dataset.random_split is original
    assert fidelity_of("torch.utils.data.random_split") is record
    assert inspect.signature(second).parameters["generator"].default is second_namespace.default_generator
    assert inspect.signature(original).parameters["generator"].default is torch.default_generator
    parts = original(range(8), [3, 5], torch.Generator().manual_seed(41))
    assert [len(part) for part in parts] == [3, 5]
    assert sorted(_indices(parts)) == list(range(8))
