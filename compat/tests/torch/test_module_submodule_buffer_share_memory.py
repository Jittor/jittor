"""Regression tests for nn.Module get/set_submodule, None buffers, and share_memory."""

import pytest
import torch
import torch.nn as nn


class _PathRoot(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.sub = nn.Module()
        self.sub.lin = nn.Linear(2, 2)
        self.num = 3


def test_get_submodule_validates_module_type_and_empty_segments():
    root = _PathRoot()
    assert root.get_submodule("") is root
    assert root.get_submodule("sub.lin") is root.sub.lin

    with pytest.raises(AttributeError, match="`weight` is not an nn.Module"):
        root.get_submodule("lin.weight")
    with pytest.raises(AttributeError, match="`num` is not an nn.Module"):
        root.get_submodule("num")
    with pytest.raises(AttributeError, match="`training` is not an nn.Module"):
        root.get_submodule("lin.training")
    with pytest.raises(AttributeError, match="has no attribute ``"):
        root.get_submodule("lin.")
    with pytest.raises(AttributeError, match="has no attribute ``"):
        root.get_submodule(".")
    with pytest.raises(AttributeError, match="has no attribute ``"):
        root.get_submodule("lin..weight")
    with pytest.raises(AttributeError, match="has no attribute ``"):
        root.get_submodule(".lin")
    with pytest.raises(AttributeError, match="has no attribute `nope`"):
        root.get_submodule("nope")

    holder = nn.Module()
    holder.child = None
    with pytest.raises(AttributeError, match="`child` is not an nn.Module"):
        holder.get_submodule("child")


def test_set_submodule_trailing_dot_and_validation():
    root = _PathRoot()
    child = nn.Linear(2, 2)
    assert root.set_submodule("lin.", child) is None
    assert "" in root.lin._modules
    assert list(root.lin._modules.keys()) == [""]
    assert root.get_submodule("lin.") is child

    with pytest.raises(AttributeError, match="has no attribute ``"):
        _PathRoot().set_submodule("lin.", nn.ReLU(), strict=True)

    with pytest.raises(ValueError, match="Cannot set the submodule without a target name!"):
        root.set_submodule("", nn.ReLU())
    with pytest.raises(ValueError, match="`module` is not an nn.Module"):
        root.set_submodule("x", 1)
    with pytest.raises(AttributeError, match="`num` is not an nn.Module"):
        root.set_submodule("num", nn.ReLU())
    with pytest.raises(AttributeError, match="`num` is not an nn.Module"):
        root.set_submodule("num.x", nn.ReLU())
    with pytest.raises(AttributeError, match="`weight` is not an nn.Module"):
        root.set_submodule("lin.weight", nn.ReLU())
    with pytest.raises(AttributeError, match="has no attribute `missing`"):
        root.set_submodule("missing", nn.ReLU(), strict=True)


def test_get_buffer_supports_registered_none_and_rejects_bad_paths():
    mod = nn.Module()
    mod.register_buffer("first", torch.ones(2))
    mod.register_buffer("nb", None)
    mod.register_buffer("last", torch.zeros(2), persistent=False)
    mod.plain_none = None

    assert "nb" in mod._buffers
    assert mod._buffers["nb"] is None
    assert list(mod._buffers.keys()) == ["first", "nb", "last"]
    assert mod.get_buffer("nb") is None
    assert mod.get_buffer("first") is mod.first
    assert [n for n, _ in mod.named_buffers()] == ["first", "last"]
    assert list(mod.state_dict().keys()) == ["first"]

    with pytest.raises(AttributeError, match="`plain_none` is not a buffer"):
        mod.get_buffer("plain_none")

    del mod._buffers["nb"]
    assert "nb" not in mod._buffers
    with pytest.raises(AttributeError, match="has no attribute `nb`"):
        mod.get_buffer("nb")

    # Dotted paths with empty segments fail consistently in get_buffer and get_parameter.
    root = _PathRoot()
    root.lin.register_buffer("b", torch.ones(2))
    assert root.get_buffer("lin.b") is root.lin.b
    with pytest.raises(AttributeError, match="has no attribute ``"):
        root.get_buffer("lin..b")
    with pytest.raises(AttributeError, match="has no attribute ``"):
        root.get_parameter("lin..weight")

    # Registered None parameter is rejected by get_parameter matching PyTorch.
    pm = nn.Module()
    pm.register_parameter("np", None)
    with pytest.raises(AttributeError, match="`np` is not an nn.Parameter"):
        pm.get_parameter("np")


def test_module_share_memory_shares_parameters_and_buffers():
    assert hasattr(nn.Module, "share_memory")
    mod = nn.Linear(2, 2)
    mod.register_buffer("buf", torch.ones(2))
    mod.register_buffer("nb", None)
    returned = mod.share_memory()
    assert returned is mod
    assert mod.weight.is_shared()
    assert mod.bias.is_shared()
    assert mod.buf.is_shared()
    assert mod.get_buffer("nb") is None
