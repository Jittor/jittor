"""Test the public import path used to pickle DistributedDataParallel."""

import pickle

import pytest


def test_ddp_pickles_as_public_class():
    import torch
    from torch.nn.parallel.distributed import DistributedDataParallel

    assert DistributedDataParallel is torch.nn.parallel.DistributedDataParallel
    assert DistributedDataParallel.__module__ == "torch.nn.parallel.distributed"
    assert DistributedDataParallel.__qualname__ == "DistributedDataParallel"
    assert pickle.loads(pickle.dumps(DistributedDataParallel)) is DistributedDataParallel


def test_ddp_class_captured_by_cloudpickle():
    cloudpickle = pytest.importorskip("cloudpickle")
    from torch.nn.parallel import DistributedDataParallel

    def get_wrapper():
        return DistributedDataParallel

    assert cloudpickle.loads(cloudpickle.dumps(get_wrapper))() is DistributedDataParallel


def test_data_parallel_pickles_as_public_class():
    import torch
    from torch.nn.parallel.data_parallel import DataParallel

    assert DataParallel is torch.nn.DataParallel
    assert DataParallel is torch.nn.parallel.DataParallel
    assert DataParallel.__module__ == "torch.nn.parallel.data_parallel"
    assert DataParallel.__qualname__ == "DataParallel"
    assert pickle.loads(pickle.dumps(DataParallel)) is DataParallel


def test_data_parallel_class_captured_by_cloudpickle():
    cloudpickle = pytest.importorskip("cloudpickle")
    from torch.nn import DataParallel

    def get_wrapper():
        return DataParallel

    assert cloudpickle.loads(cloudpickle.dumps(get_wrapper))() is DataParallel
