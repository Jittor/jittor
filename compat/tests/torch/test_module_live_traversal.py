"""Live module enumeration used by checkpoint capture and parameter views."""

import torch
import jittor as jt


def test_children_keep_alias_order_and_follow_replacement():
    root = torch.nn.Module()
    a, b = torch.nn.Module(), torch.nn.Module()
    root.a, root.b, root.alias = a, b, a
    assert list(root.children()) == [a, b]
    root.a = b
    assert list(root.children()) == [b, a]
    assert [k for k, _ in root.named_modules()] == ["", "a", "alias"]


def test_custom_child_dfs_is_observed():
    visited = []

    class Child(torch.nn.Module):
        def dfs(self, *args, **kwargs):
            visited.append(self)
            return super().dfs(*args, **kwargs)

    root = torch.nn.Module()
    root.child = Child()
    assert list(root.children()) == [root.child]
    assert visited == [root.child]


def test_attribute_filter_honors_proxies_and_registration():
    class Proxy:
        @property
        def __class__(self):
            return jt.Module

    proxy = Proxy()
    assert jt.core._module_attr_pairs({"p": proxy, "other": 3}, jt.Module) == [("p", proxy)]
    root = torch.nn.Module()
    root.register_buffer("_cache", torch.ones(1))
    root.register_parameter("_scale", torch.nn.Parameter(torch.ones(1)))
    root.child = torch.nn.Linear(1, 1, bias=False)
    it = root.named_parameters()
    assert next(it)[0] == "_scale"
    root.child = torch.nn.Linear(1, 1, bias=False)
    assert next(it)[1] is root.child.weight
    assert [n for n, _ in root.named_buffers()] == ["_cache"]
    assert [id(v) for v in root.parameters()] == [id(root._scale), id(root.child.weight)]
