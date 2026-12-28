"""Torch child traversal yields distinct direct modules once per iterator."""
import pytest
import torch


def test_children_consumes_one_level_and_deduplicates_shared_modules():
    first = torch.nn.Sequential(torch.nn.Linear(2, 1))
    second = torch.nn.ReLU()
    root = torch.nn.Sequential(first, second, first)
    children = root.children()
    assert iter(children) is children
    assert next(children) is first
    assert list(children) == [second]
    with pytest.raises(StopIteration):
        next(children)
    assert list(root.children()) == [first, second]
    assert list(first.children()) == [first[0]]
    assert next(second.children(), None) is None


def test_independent_iterators_follow_registered_child_order():
    model = torch.nn.Module()
    model.add_module("first", torch.nn.Linear(2, 2))
    model.add_module("second", torch.nn.ReLU())
    left, right = model.children(), model.children()
    assert next(left) is model.first
    assert next(right) is model.first
    assert list(right) == [model.second]
    assert list(left) == [model.second]


def test_children_reads_registration_when_iteration_starts():
    root = torch.nn.Module()
    it = root.children()
    root.layer = torch.nn.ReLU()
    assert next(it) is root.layer
    assert list(it) == []


def test_repeated_train_respects_overridden_child_traversal():
    calls = []

    class Container(torch.nn.Module):
        def children(self):
            calls.append(self.training)
            yield from super().children()

    model = Container()
    model.layer = torch.nn.ReLU()
    model.train().train().eval().eval()
    assert calls == [True, True, False, False]
