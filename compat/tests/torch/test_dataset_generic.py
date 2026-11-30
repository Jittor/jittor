"""Dataset's typing aliases retain Native Torch's real Generic semantics."""
from typing import Generic, TypeVar, get_args, get_origin
import pytest
import torch
from torch.utils.data import Dataset, IterableDataset, ConcatDataset, Subset, DataLoader, TensorDataset

T = TypeVar("T")


class Samples(Dataset[int]):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return index + 10


@pytest.mark.parametrize("base", [Dataset, IterableDataset, ConcatDataset, Subset])
def test_dataset_alias_has_real_origin_and_covariant_parameter(base):
    alias = base[int]
    assert alias is not base
    assert get_origin(alias) is base
    assert get_args(alias) == (int,)
    assert len(base.__parameters__) == 1
    assert base.__parameters__[0].__covariant__
    assert issubclass(base, Generic)


@pytest.mark.parametrize("base", [Dataset, ConcatDataset, Subset])
def test_generic_rejects_wrong_parameter_arity(base):
    with pytest.raises(TypeError):
        base[int, str]
    with pytest.raises(TypeError):
        base[()]


def test_generic_subclass_preserves_typevar_and_specializes():
    class Typed(Dataset[T]):
        def __getitem__(self, index):
            return index
    assert Typed.__parameters__ == (T,)
    assert get_origin(Typed.__orig_bases__[0]) is Dataset
    assert get_args(Typed.__orig_bases__[0]) == (T,)
    assert get_origin(Typed[str]) is Typed
    assert issubclass(Typed, Dataset)
    assert isinstance(Typed[str](), Dataset)
    assert Typed[str]()[5] == 5


def test_runtime_checks_do_not_accept_subscripted_generic():
    assert isinstance(Samples(), Dataset)
    with pytest.raises(TypeError):
        isinstance(Samples(), Dataset[int])
    with pytest.raises(TypeError):
        issubclass(Samples, Dataset[int])
    with pytest.raises(TypeError):
        Samples[str]


def test_dataset_abstract_getitem_still_fails():
    with pytest.raises(NotImplementedError):
        Dataset[int]()[0]


def test_map_dataset_real_loader_batches_and_tensor_storage():
    assert [batch.tolist() for batch in DataLoader(Samples(), batch_size=2)] == [[10, 11], [12]]
    tensor = torch.tensor([[1, 2], [3, 4], [5, 6]], device="cpu")
    batches = list(DataLoader(TensorDataset(tensor), batch_size=2))
    assert [batch[0].tolist() for batch in batches] == [[[1, 2], [3, 4]], [[5, 6]]]


def test_subset_concat_and_iterable_keep_data_behavior():
    samples = Samples()
    subset = Subset[int](samples, [2, 0])
    assert [subset[i] for i in range(len(subset))] == [12, 10]
    concat = ConcatDataset[int]([samples, samples])
    assert [concat[i] for i in range(len(concat))] == [10, 11, 12, 10, 11, 12]
    class Stream(IterableDataset[int]):
        def __iter__(self):
            return iter((3, 4, 5))
    assert [batch.tolist() for batch in DataLoader(Stream(), batch_size=2)] == [[3, 4], [5]]

