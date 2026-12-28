"""FULL checkpoint imports cannot silently enable sharded checkpoint planning."""

import importlib

import pytest
import torch

from jittor.compat.torch.fidelity import Fidelity, fidelity_of


@pytest.mark.parametrize("name", ["DefaultSavePlanner", "DefaultLoadPlanner"])
def test_default_planner_import_is_explicitly_unsupported(name, monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_ALLOW_STUB", "1")
    module = importlib.import_module("torch.distributed.checkpoint.default_planner")
    assert torch.distributed.checkpoint.default_planner is module
    planner = getattr(module, name)
    record = fidelity_of("torch.distributed.checkpoint.default_planner." + name)
    assert record.level is Fidelity.UNIMPLEMENTED
    assert record.implementation is planner
    with pytest.raises(NotImplementedError, match="sharded checkpoint planning"):
        planner()


@pytest.mark.parametrize("allow_stub", ["0", "1"])
def test_hf_storage_annotations_never_create_or_read_files(tmp_path, monkeypatch, allow_stub):
    import pickle

    monkeypatch.setenv("JITTOR_TORCH_ALLOW_STUB", allow_stub)
    from torch.distributed.checkpoint.hf_storage import (
        HuggingFaceStorageReader, HuggingFaceStorageWriter,
    )

    path = "torch.distributed.checkpoint.hf_storage"
    module = importlib.import_module(path)
    assert torch.distributed.checkpoint.hf_storage is module
    target = tmp_path / "model"
    for cls, opts in [(HuggingFaceStorageReader, {}),
                      (HuggingFaceStorageWriter, dict(save_distributed=True, enable_consolidation=False))]:
        assert getattr(module, cls.__name__) is cls
        assert pickle.loads(pickle.dumps(cls)) is cls
        record = fidelity_of(path + "." + cls.__name__)
        assert record.implementation is cls and record.level is Fidelity.UNIMPLEMENTED
        with pytest.raises(NotImplementedError, match=cls.__name__):
            cls(path=target, **opts)
        assert not target.exists()
