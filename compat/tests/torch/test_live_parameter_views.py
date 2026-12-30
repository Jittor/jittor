"""A partially consumed public parameter or buffer iterator follows live slots."""
import pytest
import torch


def _leaf():
    leaf = torch.nn.Module()
    leaf.weight = torch.nn.Parameter(torch.tensor([2.0]))
    leaf.register_buffer("scale", torch.tensor([3.0]))
    return leaf


@pytest.mark.parametrize("api", ["parameters", "named_parameters", "named_buffers", "named_modules"])
@pytest.mark.parametrize("sequential", [False, True])
def test_later_child_is_looked_up_after_yield(api, sequential):
    a, b = _leaf(), _leaf()
    if sequential:
        root = torch.nn.Sequential(a, b)
    else:
        root = torch.nn.Module()
        root.first, root.last = a, b
    it = iter(getattr(root, api)())
    if api == "named_modules":
        assert next(it) == ("", root)
    first = next(it)
    replacement = _leaf()
    if sequential:
        root[1] = replacement
        key = "1"
    else:
        root.last = replacement
        key = "last"
    if api == "parameters":
        assert first is a.weight
        assert next(it) is replacement.weight
    else:
        expected = {"named_parameters": (key + ".weight", replacement.weight),
                    "named_buffers": (key + ".scale", replacement.scale),
                    "named_modules": (key, replacement)}
        name, value = next(it)
        assert name == expected[api][0]
        assert value is expected[api][1]
    with pytest.raises(StopIteration):
        next(it)


@pytest.mark.parametrize("api", ["named_parameters", "named_buffers"])
def test_later_alias_respects_deduplication_and_prefix(api):
    shared = _leaf()
    root = torch.nn.Sequential(shared, _leaf())
    items = getattr(root, api)()
    next(items)
    root[1] = shared
    assert list(items) == []
    both = list(getattr(root, api)(prefix="m", remove_duplicate=False))
    suffix = ".weight" if api == "named_parameters" else ".scale"
    assert [name for name, _ in both] == ["m.0" + suffix, "m.1" + suffix]
    assert both[0][1] is both[1][1]


def test_modules_delegates_to_the_replacement_and_deduplicates_its_children():
    shared, extra = torch.nn.ReLU(), torch.nn.ReLU()

    class Replacement(torch.nn.Module):
        def named_modules(self):
            yield "", self
            yield "shared", shared
            yield "extra", extra

    root = torch.nn.Sequential(shared, torch.nn.Module())
    walk = root.modules()
    assert next(walk) is root
    assert next(walk) is shared
    replacement = Replacement()
    root[1] = replacement
    assert list(walk) == [replacement, extra]
