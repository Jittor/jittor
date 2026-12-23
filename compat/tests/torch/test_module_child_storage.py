"""Direct child registry writes must change the live Module, never a snapshot."""
import copy
import gc
import pickle
import weakref

import numpy as np
import torch

from _helpers.device_types import instantiate_device_type_tests


class TestModuleChildStorage:
    def test_native_child_adoption_rebinds_an_existing_view(self, device):
        import jittor as jt
        from jittor.compat.torch.context import get_install_context
        from jittor.compat.torch.frontend import tensor_frontend
        from jittor.compat.torch.nn_adoption import adopt_owned_children
        context = get_install_context(jt)
        owner = context.state["nn_frontend_owner"]
        with tensor_frontend(owner.tensor_type):
            original = context.native_backend.nn.Linear(2, 1)
        old_view = original._modules
        root = torch.nn.Module()
        root.child = original
        adopt_owned_children(owner, root, set())
        assert root.child is not original
        assert root.child._modules is root.child.__dict__["_modules"]
        assert root.child._modules is not old_view
        root.to(device)
        root.child.weight.data.fill_(2)
        root.child.bias.data.zero_()
        value = torch.tensor([[1., 1.]], device=device, requires_grad=True)
        output = root.child(value)
        output.sum().backward()
        assert output.device.type == device
        np.testing.assert_array_equal(output.detach().cpu().numpy(), [[4.]])
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [[2., 2.]])
        assert set(root.state_dict()) == {"child.weight", "child.bias"}

    def test_direct_storage_changes_forward_gradients_and_checkpoint_keys(self, device):
        root = torch.nn.Module()
        storage = root.__dict__["_modules"]
        old = torch.nn.Linear(2, 1, bias=False).to(device)
        new = torch.nn.Linear(2, 1, bias=False).to(device)
        with torch.no_grad():
            old.weight.fill_(2)
            new.weight.fill_(3)
        storage["child"] = old
        assert root.child is old and root._modules is storage
        assert list(root.children()) == [old]
        storage["child"] = new
        value = torch.tensor([[1., 4.]], device=device, requires_grad=True)
        output = root.child(value)
        assert output.device.type == device
        output.sum().backward()
        np.testing.assert_array_equal(output.detach().cpu().numpy(), [[15.]])
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [[3., 3.]])
        np.testing.assert_array_equal(new.weight.grad.cpu().numpy(), [[1., 4.]])
        assert old.weight.grad is None
        assert list(root.parameters()) == [new.weight]
        assert set(root.state_dict()) == {"child.weight"}
        root.extra = old
        assert storage["extra"] is old
        del root.extra
        assert "extra" not in storage
        del storage["child"]
        assert not hasattr(root, "child") and not list(root.parameters())

    def test_register_module_replaces_child_through_live_registry(self, device):
        root = torch.nn.Module()
        original = torch.nn.Linear(2, 1, bias=False).to(device)
        root.add_module("layer", original)
        storage = root._modules

        class CheckpointWrapper(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self._checkpoint_wrapped_module = module

            def execute(self, *args, **kwargs):
                return self._checkpoint_wrapped_module(*args, **kwargs)

        wrapped = CheckpointWrapper(original)

        assert root.register_module("layer", wrapped) is root
        assert root.layer is wrapped
        assert storage["layer"] is wrapped
        assert list(root.children()) == [wrapped]
        assert list(wrapped.children()) == [original]

    def test_none_aliases_and_held_views(self, device):
        root = torch.nn.Module()
        storage = root.__dict__["_modules"]
        child = torch.nn.Linear(2, 1).to(device)
        storage["first"] = child
        storage["alias"] = child
        assert list(root.children()) == [child]
        assert [n for n, _ in root.named_modules()] == ["", "first"]
        assert [n for n, _ in root.named_modules(remove_duplicate=False)] == ["", "first", "alias"]
        assert set(root.state_dict()) == {"first.weight", "first.bias", "alias.weight", "alias.bias"}
        storage["first"] = None
        assert root.first is None and "first" in storage
        assert [n for n, _ in root.named_modules()] == ["", "alias"]
        root.alias = None
        assert storage["alias"] is None and not list(root.children())

    def test_deepcopy_and_pickle_embedding_restore_leaf_across_dtypes(self, device):
        # PEFT's ModulesToSaveWrapper deep-copies frozen BF16/FP32 modules and
        # re-enables gradients on the copy. Rebuilt tensors must always be
        # detached leaves with no construction grad_fn.
        for dtype in (torch.float32, torch.bfloat16):
            for initial_requires_grad in (False, True):
                module = torch.nn.Embedding(8, 4).to(device=device, dtype=dtype)
                module.weight.requires_grad_(initial_requires_grad)
                with torch.enable_grad():
                    restored_variants = (
                        copy.deepcopy(module),
                        pickle.loads(pickle.dumps(module)),
                    )
                for restored in restored_variants:
                    weight = restored.weight
                    assert weight is not module.weight
                    assert weight.device.type == device
                    assert weight.dtype == dtype
                    assert weight.is_leaf
                    assert weight.grad_fn is None
                    assert weight.requires_grad is initial_requires_grad
                    if not initial_requires_grad:
                        weight.requires_grad_(True)
                    assert weight.is_leaf and weight.requires_grad
                    for expected in (3.0, 6.0):
                        (weight * 3.0).sum().backward()
                        np.testing.assert_allclose(
                            weight.grad.float().cpu().numpy(), expected, rtol=1e-2, atol=1e-2
                        )
                    assert module.weight.grad is None

    def test_pickle_and_copy_rebind_child_storage(self, device):
        root = torch.nn.Module()
        root.child = torch.nn.Linear(2, 1).to(device)
        root._modules["empty"] = None
        for restored in (copy.deepcopy(root), pickle.loads(pickle.dumps(root))):
            assert restored._modules is restored.__dict__["_modules"]
            assert restored.child is not root.child
            assert restored.empty is None
            replacement = torch.nn.Linear(2, 1).to(device)
            restored.__dict__["_modules"]["child"] = replacement
            assert restored.child is replacement and root.child is not replacement

    def test_registry_does_not_keep_parent_alive(self, device):
        root = torch.nn.Module()
        root.child = torch.nn.Linear(2, 1).to(device)
        storage = root.__dict__["_modules"]
        reference = weakref.ref(root)
        del root
        gc.collect()
        assert reference() is None
        del storage

    def test_copying_parameter_and_buffer_views_keeps_the_owner_unchanged(self, device):
        root = torch.nn.Module()
        root.weight = torch.nn.Parameter(torch.ones(2, device=device))
        root.register_buffer("running", torch.zeros(2, device=device))
        assert root._parameters is vars(root)["_parameters"]
        assert root._buffers is vars(root)["_buffers"]
        for warm in (False, True):
            if warm:
                list(root.parameters())
            keys = tuple(vars(root))
            snapshot = copy.deepcopy(vars(root))
            assert tuple(vars(root)) == keys
            assert snapshot["_parameters"]["weight"] is snapshot["weight"]
            assert snapshot["_buffers"]["running"] is snapshot["running"]
            assert snapshot["weight"] is not root.weight
            assert snapshot["running"] is not root.running

    def test_copying_cold_parameter_view_does_not_modify_owner(self, device):
        root = torch.nn.Module()
        root.weight = torch.nn.Parameter(torch.ones((2,), device=device))
        before = tuple(vars(root))
        snapshot = copy.deepcopy(vars(root))
        assert tuple(vars(root)) == before
        assert snapshot["_parameters"]["weight"] is snapshot["weight"]
        assert snapshot["weight"] is not root.weight
        assert snapshot["weight"].device == root.weight.device
        np.testing.assert_array_equal(snapshot["weight"].cpu().detach().numpy(), [1, 1])

    def test_detached_registry_copy_and_pickle_remain_usable(self, device):
        root = torch.nn.Module()
        root.child = torch.nn.Linear(2, 1).to(device)
        root._modules["empty"] = None
        for snapshot in (copy.copy(root._modules), copy.deepcopy(root._modules),
                         pickle.loads(pickle.dumps(root._modules)),
                         copy.deepcopy(root.__dict__)["_modules"]):
            assert set(snapshot) == {"child", "empty"}
            assert snapshot["empty"] is None
            output = snapshot["child"](torch.ones((1, 2), device=device))
            assert output.device.type == device and output.shape == (1, 1)
        # An actual reference cycle must not hang a module-name traversal.
        root._modules["cycle"] = root
        assert [n for n, _ in root.named_modules()] == ["", "child"]
        del root._modules["cycle"]


instantiate_device_type_tests(TestModuleChildStorage, globals(), only_for=("cpu", "cuda"))
