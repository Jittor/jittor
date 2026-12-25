"""CPU bool iteration produces independent scalar views on demand."""
import pytest
import torch


def test_bool_iteration_short_circuits_without_materializing_every_view():
    import jittor as jt

    values = torch.arange(4096, dtype=torch.float32, device="cpu")
    mask = torch.isclose(values, values).flatten().detach().cpu()
    mask[0] = False
    before = jt.liveness_info()["lived_vars"]
    items = iter(mask)
    assert not all(items)
    # A tuple of every slice would keep at least 4096 additional Vars alive.
    assert jt.liveness_info()["lived_vars"] - before < 32
    assert all(items)
    with pytest.raises(StopIteration):
        next(items)


def test_bool_iteration_shares_storage_in_both_directions():
    mask = torch.tensor([True, False, True], dtype=torch.bool, device="cpu")
    items = iter(mask)
    first = next(items)
    second = next(items)
    assert first is not second
    for value in (first, second):
        assert isinstance(value, torch.Tensor)
        assert value.ndim == 0 and value.dtype == torch.bool
        assert value.device.type == "cpu"
    second.fill_(True)
    assert bool(mask[1])
    mask[0] = False
    assert not bool(first)
    mask[2] = False
    assert not bool(next(items))
    assert bool(second)


def test_bool_iteration_keeps_the_original_storage():
    mask = torch.tensor([True, False], dtype=torch.bool, device="cpu")
    items = iter(mask)
    mask.data = torch.tensor([False, True], dtype=torch.bool, device="cpu")
    assert [bool(x) for x in items] == [True, False]


def test_explicit_unbind_and_iteration_edge_cases():
    empty = torch.empty(0, device="cpu", dtype=torch.bool)
    assert list(empty) == []
    assert all(empty) and not any(empty)
    with pytest.raises(TypeError, match="0-d"):
        iter(torch.tensor(True, device="cpu"))
    matrix = torch.tensor([[False, True], [True, False]], device="cpu")
    assert [x.tolist() for x in matrix] == [[False, True], [True, False]]
    mask = matrix[:, 1]
    assert [bool(x) for x in mask] == [True, False]
    parts = mask.unbind(0)
    assert isinstance(parts, tuple)
    assert [bool(x) for x in parts] == [True, False]


def test_bool_iteration_respects_user_overridden_unbind(monkeypatch):
    mask = torch.tensor([True, False, True], dtype=torch.bool, device="cpu")
    calls = []

    # 1. Instance-level unbind override must not be bypassed.
    mask.unbind = lambda dim=0: (calls.append(("instance", dim)) or ("a", "b"))
    assert list(mask) == ["a", "b"]
    assert calls == [("instance", 0)]

    # 2. Class-level Tensor.unbind override must not be bypassed.
    mask2 = torch.tensor([True, False], dtype=torch.bool, device="cpu")
    def custom_unbind(self, dim=0):
        calls.append(("class", dim))
        return ("x", "y")
    monkeypatch.setattr(torch.Tensor, "unbind", custom_unbind)
    assert list(mask2) == ["x", "y"]
    assert calls[-1] == ("class", 0)


def test_bool_iteration_respects_functools_wraps_unbind_override(monkeypatch):
    import functools
    import types

    calls = []
    original = torch.Tensor.unbind

    @functools.wraps(original)
    def wrapped_class_unbind(self, dim=0):
        calls.append(("wrapped_class", dim))
        return ("w1", "w2")

    mask = torch.tensor([True, False], dtype=torch.bool, device="cpu")
    monkeypatch.setattr(torch.Tensor, "unbind", wrapped_class_unbind)
    assert list(mask) == ["w1", "w2"]
    assert calls == [("wrapped_class", 0)]

    monkeypatch.undo()

    @functools.wraps(original)
    def wrapped_instance_unbind(self, dim=0):
        calls.append(("wrapped_instance", dim))
        return ("i1", "i2")

    mask2 = torch.tensor([False, True], dtype=torch.bool, device="cpu")
    mask2.unbind = types.MethodType(wrapped_instance_unbind, mask2)
    assert list(mask2) == ["i1", "i2"]
    assert calls == [("wrapped_class", 0), ("wrapped_instance", 0)]
