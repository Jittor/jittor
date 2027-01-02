"""Regression tests for nn.Module traversal return types, dedup, memo, and apply order."""

import inspect
import types

import pytest
import torch
import torch.nn as nn


def _make_buffer_root(shared=False):
    root = nn.Module()
    own = torch.ones(2)
    root.register_buffer("own", own)
    child = nn.Module()
    child.register_buffer("cbuf", own if shared else torch.ones(3))
    root.child = child
    return root


def _make_shared_root():
    shared = nn.Linear(2, 2)
    root = nn.Module()
    root.a = shared
    root.b = shared
    return root, shared


def test_buffers_returns_generator_and_honors_recurse():
    root = _make_buffer_root()
    gen = root.buffers()
    assert isinstance(gen, types.GeneratorType)
    assert tuple(next(gen).shape) == (2,)
    assert [tuple(t.shape) for t in gen] == [(3,)]

    assert [tuple(t.shape) for t in root.buffers(recurse=False)] == [(2,)]
    with pytest.raises(TypeError, match="not subscriptable"):
        _ = root.buffers()[0]


def test_parameters_returns_single_pass_generator():
    root, _ = _make_shared_root()
    gen = root.parameters()
    assert isinstance(gen, types.GeneratorType)
    first = next(gen)
    assert type(first).__name__ == "Parameter"
    assert tuple(first.shape) == (2, 2)
    assert len(list(gen)) == 1
    assert list(gen) == []
    assert (root.parameters() == list(root.parameters())) is False
    with pytest.raises(TypeError, match="not subscriptable"):
        _ = root.parameters()[0]
    with pytest.raises(TypeError, match="has no len"):
        len(root.parameters())


def test_named_children_returns_generator_across_module_and_containers():
    root, shared = _make_shared_root()
    gen = root.named_children()
    assert isinstance(gen, types.GeneratorType)
    assert next(gen) == ("a", shared)
    assert list(gen) == []

    for container in (
        nn.Sequential(shared, shared),
        nn.ModuleList([shared, shared]),
        nn.ModuleDict({"x": shared, "y": shared}),
    ):
        cgen = container.named_children()
        assert isinstance(cgen, types.GeneratorType)
        items = list(cgen)
        assert len(items) == 1
        assert items[0][1] is shared


def test_modules_remove_duplicate_and_named_modules_memo():
    root, shared = _make_shared_root()
    assert list(inspect.signature(nn.Module.modules).parameters) == ["self", "remove_duplicate"]
    assert isinstance(root.modules(), types.GeneratorType)
    assert [type(m).__name__ for m in root.modules()] == ["Module", "Linear"]
    assert [type(m).__name__ for m in root.modules(remove_duplicate=False)] == [
        "Module", "Linear", "Linear"
    ]

    assert [n for n, _ in root.named_modules(memo={root})] == []
    assert [n for n, _ in root.named_modules(memo={root}, remove_duplicate=False)] == []
    assert [(n, type(m).__name__) for n, m in root.named_modules(memo={shared})] == [
        ("", "Module")
    ]
    assert [
        (n, type(m).__name__)
        for n, m in root.named_modules(memo={shared}, remove_duplicate=False)
    ] == [("", "Module")]
    assert [(n, type(m).__name__) for n, m in root.named_modules(remove_duplicate=False)] == [
        ("", "Module"), ("a", "Linear"), ("b", "Linear")
    ]


def test_apply_visits_shared_descendant_per_branch_and_dedups_direct_siblings():
    leaf = nn.Linear(2, 2)

    class Wrap(nn.Module):
        def __init__(self, child):
            super().__init__()
            self.child = child

    class Root2(nn.Module):
        def __init__(self, p1, p2):
            super().__init__()
            self.p1 = p1
            self.p2 = p2

    diamond = Root2(Wrap(leaf), Wrap(leaf))
    order = []
    assert diamond.apply(lambda m: order.append(type(m).__name__)) is diamond
    assert order == ["Linear", "Wrap", "Linear", "Wrap", "Root2"]

    siblings = nn.Module()
    siblings.a = leaf
    siblings.b = leaf
    sib_order = []
    assert siblings.apply(lambda m: sib_order.append(type(m).__name__)) is siblings
    assert sib_order == ["Linear", "Module"]


def test_parameters_uses_fast_collector_on_materialization_and_clip_grad_norm(monkeypatch):
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2))
    orig = nn.Module._collect_param_vars_fast
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(self)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "_collect_param_vars_fast", spy)

    # Reading only the first parameter stays lazy and does not invoke the fast collector.
    gen_lazy = model.parameters()
    assert isinstance(gen_lazy, types.GeneratorType)
    assert next(gen_lazy) is model[0].weight
    assert calls == []

    # Full materialization switches to _collect_param_vars_fast and exhausts single-pass.
    gen_full = model.parameters()
    assert isinstance(gen_full, types.GeneratorType)
    materialized = list(gen_full)
    assert len(materialized) == 4
    assert list(gen_full) == []
    assert calls == [model]

    # clip_grad_norm_(model.parameters(), ...) hits _collect_param_vars_fast directly
    # and closes the generator so single-pass exhaustion holds.
    calls.clear()
    for p in model.parameters():
        p.grad = torch.ones_like(p) * 3.0
    calls.clear()
    gen_clip = model.parameters()
    assert isinstance(gen_clip, types.GeneratorType)
    norm = torch.nn.utils.clip_grad_norm_(gen_clip, 1.0)
    assert norm.item() > 0
    assert calls == [model]
    assert list(gen_clip) == []

    # A partially consumed generator passed to clip_grad_norm_ clips only remaining params.
    for p in model.parameters():
        p.grad = torch.ones_like(p) * 4.0
    gen_partial = model.parameters()
    skipped = next(gen_partial)
    torch.nn.utils.clip_grad_norm_(gen_partial, 1.0)
    assert list(gen_partial) == []
    assert skipped.grad.detach().cpu().tolist() == [[4.0, 4.0], [4.0, 4.0]]

