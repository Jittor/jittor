"""Torch utility contracts covered by Issue Batch 34."""
import copy
import pickle
from collections import OrderedDict
from dataclasses import FrozenInstanceError

import pytest
import torch
from torch.utils import _pytree as pytree
from torch.utils import checkpoint
from torch.utils._ordered_set import OrderedSet
from torch.utils.hooks import RemovableHandle
from torch.utils.weak import WeakIdKeyDictionary


def test_ordered_set_stack_and_public_set_operations():
    values = OrderedSet([3, 1, 2])
    assert values.pop() == 2
    assert list(values) == [3, 1]
    with pytest.raises(KeyError, match="pop from an empty set"):
        OrderedSet().pop()
    assert OrderedSet([1, 2]).issubset([3, 2, 1])
    assert OrderedSet([1, 2, 3]).issuperset([2, 3])
    assert list(OrderedSet([1, 2, 3]).symmetric_difference(OrderedSet([2, 3, 4]))) == [1, 4]
    values = OrderedSet([1, 2, 3])
    values.symmetric_difference_update(OrderedSet([2, 3, 4]))
    assert list(values) == [1, 4]
    values = OrderedSet([1, 2, 3])
    values.difference_update(values)
    assert list(values) == []


def test_ordered_set_copy_and_iterable_wrapping():
    values = OrderedSet([1, 2])
    copied = values.copy()
    assert copied == values and copied is not values
    assert values.issubset(iter([1, 2, 3]))
    assert values.issuperset(iter([1]))


def test_checkpoint_default_inference_and_meta_module():
    prev = checkpoint.DefaultDeviceType._default_device_type
    try:
        checkpoint.DefaultDeviceType._default_device_type = None
        assert checkpoint.DefaultDeviceType.get_device_type() == "cpu"
        cpu = torch.zeros(2)
        meta = torch.zeros(2, device="meta")
        assert checkpoint._infer_device_type(cpu) == "cpu"
        assert checkpoint._infer_device_type(meta) == "meta"
        assert checkpoint._infer_device_type([meta, {"x": meta}]) == "meta"
        assert str(checkpoint._get_device_module("meta")) == "meta"
        assert checkpoint.get_device_states(cpu, meta) == ([], [])
    finally:
        checkpoint.DefaultDeviceType._default_device_type = prev


def test_checkpoint_get_device_states_non_cuda_accelerator(monkeypatch):
    import types
    import contextlib
    import jittor as jt

    seen_devices = []
    fake_state = torch.tensor([7, 11], dtype=torch.uint8)

    @contextlib.contextmanager
    def _dev_ctx(idx):
        seen_devices.append(idx)
        yield

    fake_mod = types.SimpleNamespace(
        current_device=lambda: 0,
        device=_dev_ctx,
        get_rng_state=lambda: fake_state,
    )
    monkeypatch.setattr(torch, "fakeaccel", fake_mod, raising=False)

    t = torch.zeros(2)
    fake_dev = types.SimpleNamespace(type="fakeaccel", index=1)
    t_cls = type(t)
    orig_dev = t_cls.device
    monkeypatch.setattr(
        t_cls,
        "device",
        property(lambda self: fake_dev if self is t else orig_dev.__get__(self, type(self))),
    )
    assert isinstance(t, jt.Var)
    devices, states = checkpoint.get_device_states([{"x": t}])
    assert devices == [1]
    assert seen_devices == [1]
    assert len(states) == 1 and states[0].tolist() == [7, 11]

    # Multi-device warning matches PyTorch 2.11 note
    meta = torch.zeros(2, device="meta")
    with pytest.warns(UserWarning, match="CUDA devices are among the devices detected"):
        assert checkpoint._infer_device_type(t, meta) == "fakeaccel"


def test_pytree_treespec_repr_string_context():
    class _StrCtxBox:
        def __init__(self, v):
            self.v = v

    pytree.register_pytree_node(
        _StrCtxBox,
        lambda b: ([b.v], "abc"),
        lambda vals, ctx: _StrCtxBox(vals[0]),
    )
    _, spec = pytree.tree_flatten(_StrCtxBox(1))
    assert repr(spec) == "TreeSpec(_StrCtxBox, abc, [*])"


def test_checkpoint_autocast_kwargs_and_errors():
    device_kwargs, cpu_kwargs = checkpoint._get_autocast_kwargs("cpu")
    assert device_kwargs["enabled"] is False
    assert device_kwargs["dtype"] is torch.bfloat16
    assert type(device_kwargs["dtype"]) is type(torch.bfloat16)
    assert cpu_kwargs["dtype"] is torch.bfloat16
    assert checkpoint._get_autocast_kwargs("meta")[0] is None
    checkpoint.set_device_states([], [], device_type="meta")
    with pytest.raises(AttributeError):
        checkpoint.set_device_states([], [], device_type="bogus")
    with pytest.raises(RuntimeError) as error:
        checkpoint.detach_variable([1])
    assert error.value.args == (
        "Only tuple of tensors is supported. Got Unsupported input type: ",
        "list",
    )


def test_treespec_object_contract_and_roundtrip():
    spec = pytree.tree_flatten({"a": 1})[1]
    leaf = pytree.tree_flatten(5)[1]
    assert repr(spec) == "TreeSpec(dict, ['a'], [*])"
    assert repr(leaf) == "*"
    assert isinstance(leaf, pytree.TreeSpec)
    assert issubclass(pytree.LeafSpec, pytree.TreeSpec)
    assert pytree.PyTreeSpec is pytree.TreeSpec
    assert (leaf.type, leaf.context) == (None, None)
    assert leaf is pytree.tree_flatten(6)[1] is pytree.treespec_leaf()
    assert (spec.is_leaf(), leaf.is_leaf()) == (False, True)
    assert (spec.num_nodes, leaf.num_nodes) == (2, 1)
    assert (spec.num_children, leaf.num_children) == (1, 0)
    assert spec.child(0) is leaf
    assert spec.children() == [leaf]
    assert spec.unflatten([9]) == {"a": 9}
    with pytest.raises(FrozenInstanceError):
        spec.type = int
    with pytest.raises(ValueError, match="Unknown protocol 2"):
        pytree.treespec_dumps(spec, protocol=2)
    assert pytree.treespec_loads(pytree.treespec_dumps(spec)) == spec


def test_treespec_nested_repr_and_leaf_unflatten():
    spec = pytree.tree_flatten([1, 2])[1]
    assert repr(spec) == "TreeSpec(list, None, [*,\n  *])"
    assert spec.unflatten([3, 4]) == [3, 4]
    leaf_unflatten = pytree.treespec_leaf().unflatten([7])
    assert leaf_unflatten == 7


class _Key:
    """Weak-referenceable test key."""


def test_weak_dictionary_popitem_union_and_copy_protocols():
    first, second = _Key(), _Key()
    values = WeakIdKeyDictionary()
    values[first] = "a"
    values[second] = "b"
    key, value = values.popitem()
    assert key is second and value == "b"
    assert list(values.values()) == ["a"]
    other = WeakIdKeyDictionary()
    other[second] = "b"
    merged = values | other
    assert type(merged) is WeakIdKeyDictionary
    assert sorted(merged.values()) == ["a", "b"]
    values |= other
    assert sorted(values.values()) == ["a", "b"]
    reverse = {first: 1} | other
    assert type(reverse) is WeakIdKeyDictionary
    assert list(reverse.values()) == [1, "b"]
    assert (values.__or__(object()) is NotImplemented)
    with pytest.raises(KeyError):
        WeakIdKeyDictionary().popitem()


def test_weak_dictionary_deepcopy_and_shallow_copy_isolation():
    first, second = _Key(), _Key()
    values = WeakIdKeyDictionary()
    values[first] = {"nested": [1]}
    deep = copy.deepcopy(values)
    assert deep is not values
    deep[first]["nested"].append(2)
    assert values[first]["nested"] == [1]
    shallow = copy.copy(values)
    shallow[second] = 2
    del values[first]
    assert len(values) == 0
    assert len(shallow) == 2
    assert shallow[second] == 2


def test_removable_handle_pickle_and_context_exit():
    hooks = OrderedDict()
    extras = OrderedDict()
    handle = RemovableHandle(hooks, extra_dict=extras)
    hooks[handle.id] = "hook"
    extras[handle.id] = "extra"
    restored = pickle.loads(pickle.dumps(handle))
    assert restored.id == handle.id
    restored.remove()
    assert hooks[handle.id] == "hook" and extras[handle.id] == "extra"
    assert handle.__exit__(None, None, None) is None


def test_removable_handle_pickle_after_owner_collection():
    hooks = OrderedDict()
    handle = RemovableHandle(hooks)
    del hooks
    restored = pickle.loads(pickle.dumps(handle))
    restored.remove()
