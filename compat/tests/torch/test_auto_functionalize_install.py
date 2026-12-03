"""Real publication/rollback behavior of the bounded functionalization leaf."""
import types
import pytest
from jittor.compat.torch.auto_functionalize import install, auto_functionalized
from jittor.compat.torch.context import InstallContext, ModuleRegistry
from jittor.compat.transaction import InstallTransaction


@pytest.mark.parametrize("existing_parent", [False, True])
@pytest.mark.parametrize("existing_path", [False, True])
def test_publication_rollback_preserves_existing_parent(existing_parent, existing_path):
    root = types.ModuleType("torch")
    modules = {"torch": root}
    parent = types.ModuleType("torch._higher_order_ops")
    path = ["original-owner-path"]
    if existing_path: parent.__path__ = path
    if existing_parent:
        root._higher_order_ops = parent
        modules[parent.__name__] = parent
    before_parent = dict(vars(parent))
    before_root = dict(vars(root))
    before_modules = dict(modules)
    context = InstallContext(root, ModuleRegistry(root, modules))
    # InstallContext adds owned marker metadata before our leaf transaction.
    before_root = dict(vars(root))
    transaction = InstallTransaction(context)
    context.state["_install_transaction"] = transaction
    transaction.acquire()
    try:
        install(context)
        assert root._higher_order_ops.auto_functionalize.auto_functionalized is auto_functionalized
        assert "torch._higher_order_ops.auto_functionalize" in modules
        if existing_parent and existing_path:
            assert parent.__path__ is path
        install(context)  # A repeated call preserves the same owned leaf.
        transaction.rollback()
    finally:
        transaction.release()
    assert modules == before_modules
    assert vars(root) == before_root
    assert vars(parent) == before_parent
    assert context.registry._published == {}


@pytest.mark.parametrize("where", ["module", "parent_attribute"])
def test_foreign_leaf_is_rejected_without_publication(where):
    root = types.ModuleType("torch")
    parent = types.ModuleType("torch._higher_order_ops")
    foreign = types.ModuleType("torch._higher_order_ops.auto_functionalize")
    modules = {"torch": root, parent.__name__: parent}
    if where == "module": modules[foreign.__name__] = foreign
    else: parent.auto_functionalize = foreign
    context = InstallContext(root, ModuleRegistry(root, modules))
    before_modules, before_parent = dict(modules), dict(vars(parent))
    transaction = InstallTransaction(context)
    context.state["_install_transaction"] = transaction
    transaction.acquire()
    try:
        with pytest.raises(RuntimeError, match="different"):
            install(context)
        transaction.rollback()
    finally:
        transaction.release()
    assert modules == before_modules and vars(parent) == before_parent
    assert context.registry._published == {}
