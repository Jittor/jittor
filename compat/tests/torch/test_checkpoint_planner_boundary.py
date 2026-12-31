"""DCP exposes built-in planners and rejects unsupported custom planners before I/O."""

import importlib

import pytest
import torch

from jittor.compat.torch.fidelity import Fidelity, fidelity_of


@pytest.mark.parametrize("name", ["DefaultSavePlanner", "DefaultLoadPlanner"])
def test_default_planner_import_and_custom_planner_boundary(name, monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_ALLOW_STUB", "1")
    module = importlib.import_module("torch.distributed.checkpoint.default_planner")
    dcp = torch.distributed.checkpoint
    assert dcp.default_planner is module
    planner = getattr(module, name)
    assert getattr(dcp, name) is planner
    for namespace in (dcp, module):
        record = fidelity_of(namespace.__name__ + "." + name)
        assert record.level is Fidelity.APPROXIMATE
        assert record.implementation is planner
    assert isinstance(planner(), planner)
    call = dcp.save if name == "DefaultSavePlanner" else dcp.load
    with pytest.raises(NotImplementedError, match="custom planner"):
        call({}, planner=object())
