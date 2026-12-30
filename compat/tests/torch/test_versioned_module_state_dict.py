"""Versioned child modules migrate legacy checkpoint keys before loading."""

from collections import OrderedDict

import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_nested_custom_save_exports_packed_state(device):
    class Packed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, device=device))
            self.register_buffer("scale", torch.ones(1, device=device), persistent=False)
            self.calls = []

        def _save_to_state_dict(self, destination, prefix, keep_vars):
            self.calls.append((prefix, keep_vars))
            super()._save_to_state_dict(destination, prefix, keep_vars)
            destination[prefix + "weight.aux"] = self.scale

    child = Packed()
    model = torch.nn.Sequential(child)
    for keep in (False, True):
        dest = OrderedDict([("old", None)])
        result = model.state_dict(destination=dest, prefix="model.", keep_vars=keep)
        assert result is dest
        assert list(result) == ["old", "model.0.weight", "model.0.weight.aux"]
        assert result["model.0.weight.aux"] is child.scale
        assert (result["model.0.weight"] is child.weight) == keep
    assert child.calls == [("model.0.", False), ("model.0.", True)]


def test_custom_save_can_replace_local_keys_without_skipping_children(device):
    class Packed(torch.nn.Module):
        def _save_to_state_dict(self, destination, prefix, keep_vars):
            destination[prefix + "packed"] = self.weight.detach()

    parent = Packed()
    parent.weight = torch.nn.Parameter(torch.ones(1, device=device))
    parent.child = torch.nn.Linear(2, 1, device=device)
    result = parent.state_dict()
    assert list(result) == ["packed", "child.weight", "child.bias"]


class Versioned(torch.nn.Module):
    _version = 2

    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(3, device=device, dtype=torch.float64))
        self.pre_hooks = []
        self.register_load_state_dict_pre_hook(self.record_load)

    def record_load(self, module, state, prefix, metadata, strict, missing, unexpected, errors):
        self.pre_hooks.append((prefix, tuple(state)))

    def _load_from_state_dict(self, state, prefix, metadata, strict, missing, unexpected, errors):
        self.seen = (prefix, metadata.get("version"))
        old = prefix + "legacy"
        if metadata.get("version", 1) < 2 and old in state:
            state[prefix + "weight"] = state.pop(old)
        super()._load_from_state_dict(state, prefix, metadata, strict, missing, unexpected, errors)
        self.loaded = self.weight.detach().clone()


@pytest.mark.parametrize("has_metadata", [False, True])
def test_nested_version_migration_preserves_storage_and_input(device, has_metadata):
    child = Versioned(device)
    model = torch.nn.Sequential(child)
    original = child.weight
    alias = original.detach()
    state = OrderedDict([("0.legacy", torch.tensor([1., 2., 3.], device=device))])
    if has_metadata:
        state._metadata = {"0": {"version": 1}}
    result = model.load_state_dict(state)
    assert not result.missing_keys and not result.unexpected_keys
    assert child.seen == ("0.", 1 if has_metadata else None)
    assert child.pre_hooks == [("0.", ("0.weight",))]
    assert tuple(state) == ("0.legacy",)
    assert child.weight is original
    assert alias.data_ptr() == child.weight.data_ptr()
    assert child.weight.requires_grad
    assert child.weight.device.type == device and child.weight.dtype == torch.float64
    expect = torch.tensor([1., 2., 3.], device=device, dtype=torch.float64)
    torch.testing.assert_close(child.loaded, expect)
    torch.testing.assert_close(alias, expect)


def test_nested_migration_keeps_strict_and_shape_errors(device):
    model = torch.nn.Sequential(Versioned(device), Versioned(device))
    state = {"0.legacy": torch.ones(3, device=device), "bogus": torch.ones(1, device=device)}
    result = model.load_state_dict(state, strict=False)
    assert result.missing_keys == ["1.weight"]
    assert result.unexpected_keys == ["bogus"]
    with pytest.raises(RuntimeError, match="Missing key.*1.weight"):
        model.load_state_dict(state)
    with pytest.raises(RuntimeError, match="size mismatch for 0.weight"):
        model.load_state_dict({"0.legacy": torch.ones(2, device=device)}, strict=False)


def test_assign_after_migration_keeps_checkpoint_dtype(device):
    child = Versioned(device)
    state = {"legacy": torch.ones(3, device=device, dtype=torch.float32)}
    result = child.load_state_dict(state, assign=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert child.weight.dtype == torch.float32 and child.weight.requires_grad
    assert child.weight.device.type == device
    torch.testing.assert_close(child.loaded, state["legacy"])


def test_override_can_load_custom_values_without_calling_the_base(device):
    class Custom(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1, device=device))

        def _load_from_state_dict(self, state, prefix, metadata, strict, missing, unexpected, errors):
            with torch.no_grad():
                self.weight.copy_(state[prefix + "custom"] * 2.)

    model = torch.nn.Sequential(Custom(), Versioned(device))
    result = model.load_state_dict({
        "0.custom": torch.tensor([4.], device=device),
        "1.legacy": torch.ones(3, device=device),
    })
    assert not result.missing_keys and not result.unexpected_keys
    assert model[0].weight.item() == 8.
    assert model[1].weight.sum().item() == 3.


def test_custom_state_dict_and_load_state_dict_override_extra_key():
    import pytest
    import torch
    import torch.nn as nn

    class Custom(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(2, 2)
            self.register_buffer("step", torch.tensor(0, dtype=torch.int64))
            self.extra_loaded = None

        def state_dict(self, *args, **kwargs):
            sd = super().state_dict(*args, **kwargs)
            sd["extra"] = torch.tensor([1.0], device=self.fc.weight.device)
            return sd

        def load_state_dict(self, sd, strict=True, assign=False):
            sd = dict(sd)
            self.extra_loaded = sd.pop("extra", None)
            return super().load_state_dict(sd, strict=strict, assign=assign)

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        m1, m2 = Custom().to(dev), Custom().to(dev)
        with torch.no_grad():
            m1.fc.weight.fill_(3.0)
            m1.step.fill_(7)
        sd = m1.state_dict()
        assert "extra" in sd
        res = m2.load_state_dict(sd, strict=True)
        assert res.missing_keys == []
        assert res.unexpected_keys == []
        assert m2.extra_loaded is not None
        assert m2.extra_loaded.cpu().tolist() == [1.0]
        assert m2.fc.weight.cpu().tolist() == [[3.0, 3.0], [3.0, 3.0]]
        assert int(m2.step.item()) == 7

        # Genuine missing/unexpected keys must still fail under strict=True.
        bad = dict(sd)
        bad.pop("fc.bias")
        with pytest.raises(RuntimeError, match="Missing key"):
            m2.load_state_dict(bad, strict=True)
        bad2 = dict(sd)
        bad2["bogus"] = torch.tensor([0.0], device=dev)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            m2.load_state_dict(bad2, strict=True)
