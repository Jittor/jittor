"""Native traversal follows explicit child registration, including old state."""
import copy
import pickle

import jittor as jt


class _WithoutSuper(jt.Module):
    def __init__(self):
        self.child = jt.nn.Linear(2, 2)


def test_hidden_children_do_not_enter_native_traversals():
    root = _WithoutSuper()
    child = root.child
    hidden = jt.nn.Linear(2, 2)
    root.__dict__["hidden"] = hidden
    object.__setattr__(root, "other_hidden", hidden)
    assert root.named_children() == [("child", child)]
    assert root.children() == [child]
    assert root.modules() == [root, child]
    assert [n for n, _ in root.named_parameters()] == ["child.weight", "child.bias"]
    assert set(root.state_dict()) == {"child.weight", "child.bias"}


def test_native_registered_aliases_containers_and_serialization():
    root = _WithoutSuper()
    child = root.child
    root.__dict__["hidden"] = jt.nn.Linear(2, 2)
    storage = root._modules
    root.alias = child
    del root.child
    root.alias = None
    assert dict(storage) == {"alias": None}
    storage["child"] = child
    root.alias = child
    root.layers = jt.nn.ModuleList([child, root.hidden])
    assert list(storage) == ["alias", "child", "layers"]
    for restored in (copy.deepcopy(root), pickle.loads(pickle.dumps(root))):
        assert [n for n, _ in restored.named_children()] == ["alias", "child", "layers"]
        assert restored.child is restored.alias is restored.layers[0]
        assert "hidden" not in restored._modules
        assert restored.layers[1] is restored.hidden


def test_old_native_checkpoint_reconstructs_registered_children():
    child = jt.nn.Linear(2, 2)
    restored = jt.Module.__new__(jt.Module)
    restored.__setstate__({"first": child, "empty": None,
                           "_module_none_names": {"empty"}, "_modules": None})
    assert list(restored._modules) == ["first", "empty"]
    assert restored.named_children() == [("first", child)]
    replacement = jt.nn.Linear(2, 2)
    restored._modules["first"] = replacement
    assert restored.first is replacement
