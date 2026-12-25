"""Iterable dataset identity and streaming behavior across import paths."""
import importlib

import torch


def test_iterable_dataset_and_loader_exports():
    data = torch.utils.data
    loaders = importlib.import_module("torch.utils.data.dataloader")
    datasets = importlib.import_module("torch.utils.data.dataset")
    assert loaders.IterableDataset is datasets.IterableDataset is data.IterableDataset
    assert loaders.DataLoader is data.DataLoader

    class Stream(loaders.IterableDataset):
        def __iter__(self):
            return iter([2, 3, 5])

    assert [b.tolist() for b in loaders.DataLoader(Stream(), batch_size=2)] == [[2, 3], [5]]
