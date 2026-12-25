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
    assert not isinstance(items, type(iter(())))
    assert not all(items)
    # A tuple of every slice would keep at least 4096 additional Vars alive.
    assert jt.liveness_info()["lived_vars"] - before < 32
    assert all(items)
    with pytest.raises(StopIteration):
        next(items)


def test_bool_iteration_works_with_pure_python_unbind_fallback(monkeypatch):
    import jittor as jt
    from jittor.compat.torch.installers.tensor.shape_api import _torch_unbind

    monkeypatch.setattr(torch.Tensor, "unbind", _torch_unbind)
    mask = torch.ones(2048, dtype=torch.bool, device="cpu")
    mask[0] = False
    before = jt.liveness_info()["lived_vars"]
    items = iter(mask)
    assert not isinstance(items, type(iter(())))
    assert not all(items)
    assert jt.liveness_info()["lived_vars"] - before < 32


def test_bool_iteration_respects_custom_unbind_override(monkeypatch):
    calls = []
    original_unbind = torch.Tensor.unbind

    def custom_unbind(self, dim=0):
        calls.append((type(self), dim))
        return original_unbind(self, dim)

    monkeypatch.setattr(torch.Tensor, "unbind", custom_unbind)
    mask = torch.tensor([True, False, True], dtype=torch.bool, device="cpu")
    assert [bool(x) for x in mask] == [True, False, True]
    assert calls == [(torch.Tensor, 0)]

    class CustomTensor(torch.Tensor):
        def unbind(self, dim=0):
            calls.append((CustomTensor, dim))
            return original_unbind(self, dim)

    monkeypatch.setattr(torch.Tensor, "unbind", original_unbind)
    sub = torch.tensor([False, True], dtype=torch.bool, device="cpu").as_subclass(CustomTensor)
    assert [bool(x) for x in sub] == [False, True]
    assert calls[-1] == (CustomTensor, 0)


def test_noncontiguous_1d_bool_iteration_is_lazy_and_shares_storage():
    import jittor as jt

    base = torch.ones(4096, dtype=torch.bool, device="cpu")
    strided = base[::2]
    strided[0] = False
    before = jt.liveness_info()["lived_vars"]
    items = iter(strided)
    assert not isinstance(items, type(iter(())))
    assert not all(items)
    assert jt.liveness_info()["lived_vars"] - before < 32

    matrix = torch.tensor([[False, True], [True, False], [False, True]], device="cpu")
    col = matrix[:, 1]
    it = iter(col)
    first = next(it)
    second = next(it)
    first.fill_(False)
    assert not bool(matrix[0, 1])
    matrix[2, 1] = False
    assert not bool(next(it))
    assert not bool(second)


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
