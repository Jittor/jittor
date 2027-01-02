"""Custom Module state conversion and differentiable scalar accumulation."""
import operator

import numpy as np
import torch

from _helpers.device_types import instantiate_device_type_tests


class _Stateful(torch.nn.Module):
    """Unregistered state is owned by the subclass's _apply protocol."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0]))
        self.register_buffer("count", torch.tensor([3], dtype=torch.int64))
        self.state = torch.tensor([4.0])
        self.history = [torch.tensor([5.0])]
        self.apply_count = 0

    def _apply(self, fn):
        self.apply_count += 1
        result = super()._apply(fn)
        self.state = fn(self.state)
        self.history = [fn(value) for value in self.history]
        return result


class TestCustomModuleState:
    def test_to_dispatches_to_root_and_child_override(self, device):
        root = _Stateful()
        root.child = _Stateful()
        root.child_alias = root.child
        parameters = list(root.parameters())
        assert root.to(device=device, dtype=torch.float64) is root
        for module in (root, root.child):
            assert module.apply_count == 1
            assert module.state.dtype == torch.float64
            assert module.history[0].dtype == torch.float64
            assert module.count.dtype == torch.int64
            for value in (module.state, module.history[0], module.count, module.weight):
                assert value.device.type == device
        assert all(old is new for old, new in zip(parameters, root.parameters()))
        assert all(value.requires_grad for value in parameters)
        result = root.weight * root.state + root.child.weight * root.child.state
        result.sum().backward()
        for value in parameters:
            np.testing.assert_array_equal(value.grad.cpu().numpy(), [4.0])

    def test_float_conversion_dispatches_override(self, device):
        root = _Stateful().to(device=device, dtype=torch.float64)
        root.child = _Stateful().to(device=device, dtype=torch.float64)
        root.apply_count = root.child.apply_count = 0
        assert root.float() is root
        for module in (root, root.child):
            assert module.apply_count == 1
            assert module.state.dtype == torch.float32
            assert module.history[0].dtype == torch.float32
            assert module.weight.dtype == torch.float32

    def test_apply_recurse_false_converts_only_immediate_tensors(self, device):
        root = torch.nn.Module()
        root.weight = torch.nn.Parameter(torch.tensor([2.0], device=device))
        root.child = _Stateful().to(device)
        root._apply(lambda value: value.to(dtype=torch.float64), recurse=False)
        assert root.weight.dtype == torch.float64
        assert root.child.weight.dtype == torch.float32
        assert root.child.state.dtype == torch.float32
        assert root.child.apply_count == 1

    def test_inplace_augmented_arithmetic_keeps_input_gradient(self, device):
        cases = ((operator.iadd, [2.0, 4.0]),
                 (operator.isub, [-2.0, -4.0]),
                 (operator.imul, [8.0, 16.0]),
                 (operator.itruediv, [-0.32, -0.64]))
        for operation, expected in cases:
            value = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
            state = torch.tensor(4.0, device=device)
            original = state
            state = operation(state, value.square().sum())
            assert state is original
            assert state.requires_grad
            state.backward()
            assert value.grad is not None
            np.testing.assert_allclose(value.grad.cpu().numpy(), expected, rtol=1e-6)

    def test_state_reduction_does_not_detach_cached_batch_result(self, device):
        prediction = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        target = torch.tensor([0.0, 0.0], device=device, requires_grad=True)
        state = torch.tensor(0.0, device=device)
        with torch.set_grad_enabled(True):
            state += (prediction - target).square().sum()
        batch = (state / 2).clone()
        with torch.no_grad():
            state = state + torch.tensor(3.0, device=device)
        assert not state.requires_grad
        batch.backward()
        assert prediction.grad is not None and target.grad is not None
        np.testing.assert_array_equal(prediction.grad.cpu().numpy(), [1.0, 2.0])
        np.testing.assert_array_equal(target.grad.cpu().numpy(), [-1.0, -2.0])

    def test_detached_cloned_state_gains_input_gradient(self, device):
        value = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        state = torch.zeros(1, device=device).detach().clone()
        state += value.square().sum()
        assert state.requires_grad
        state.sum().backward()
        assert value.grad is not None
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [2.0, 4.0])

    def test_augmented_arithmetic_under_no_grad_stays_frozen(self, device):
        value = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        state = torch.tensor(0.0, device=device)
        with torch.no_grad():
            state += value.square().sum()
        assert not state.requires_grad
        leaf = torch.tensor(1.0, device=device, requires_grad=True)
        (state + leaf).backward()
        assert value.grad is None
        np.testing.assert_array_equal(leaf.grad.cpu().numpy(), 1.0)

    def test_replicate_for_data_parallel_shallow_clones_module_state(self, device):
        root = _Stateful().to(device)
        root.register_buffer("temp", torch.tensor([7.0], device=device), persistent=False)
        root.child = torch.nn.Linear(2, 2).to(device)
        root.cache = {"shared": True}

        replica = root._replicate_for_data_parallel()
        assert type(replica) is type(root)
        assert replica is not root
        assert getattr(replica, "_is_replica", False) is True
        assert getattr(root, "_is_replica", False) is False
        assert replica.cache is root.cache
        assert dict(replica._parameters) == {}
        assert list(replica.named_parameters(recurse=False)) == []
        assert [name for name, _ in replica.named_parameters(recurse=True)] == [
            "child.weight", "child.bias",
        ]
        assert not hasattr(replica, "weight")
        assert list(root._parameters.keys()) == ["weight"]
        assert "count" in replica._buffers and "temp" in replica._buffers
        assert "temp" in replica._non_persistent_buffers_set
        assert replica._buffers is not root._buffers
        assert replica._modules is not root._modules

        replica._buffers["count"] = torch.tensor([99], dtype=torch.int64, device=device)
        np.testing.assert_array_equal(root.count.cpu().numpy(), [3])
        np.testing.assert_array_equal(replica.count.cpu().numpy(), [99])

        replica._modules["child"] = torch.nn.Identity()
        assert isinstance(root.child, torch.nn.Linear)
        assert isinstance(replica.child, torch.nn.Identity)

    def test_replicate_for_data_parallel_containers(self, device):
        seq = torch.nn.Sequential(torch.nn.Linear(2, 2).to(device))
        seq_rep = seq._replicate_for_data_parallel()
        assert seq_rep._is_replica is True
        assert seq_rep._modules is not seq._modules
        seq_rep._modules["0"] = torch.nn.Identity()
        assert isinstance(seq[0], torch.nn.Linear)
        assert isinstance(seq_rep[0], torch.nn.Identity)

        mlist = torch.nn.ModuleList([torch.nn.Linear(2, 2).to(device)])
        mlist_rep = mlist._replicate_for_data_parallel()
        mlist_rep._modules["0"] = torch.nn.Identity()
        assert isinstance(mlist[0], torch.nn.Linear)
        assert isinstance(mlist_rep[0], torch.nn.Identity)

        mdict = torch.nn.ModuleDict({"a": torch.nn.Linear(2, 2).to(device)})
        mdict_rep = mdict._replicate_for_data_parallel()
        mdict_rep._modules["a"] = torch.nn.Identity()
        assert isinstance(mdict["a"], torch.nn.Linear)
        assert isinstance(mdict_rep["a"], torch.nn.Identity)

        plist = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(2, device=device))])
        plist_rep = plist._replicate_for_data_parallel()
        assert len(plist_rep) == 1
        assert dict(plist_rep._parameters) == {}
        assert list(plist_rep.named_parameters()) == []
        assert len(list(plist.named_parameters())) == 1
        plist_rep[0] = torch.full((2,), 9.0, device=device)
        np.testing.assert_array_equal(plist[0].detach().cpu().numpy(), [1.0, 1.0])
        np.testing.assert_array_equal(plist_rep[0].detach().cpu().numpy(), [9.0, 9.0])
        plist_t = torch.full((2,), 11.0, device=device)
        plist_rep._parameters["0"] = plist_t
        assert plist_rep[0] is plist_t
        assert plist_rep._parameters["0"] is plist_t
        np.testing.assert_array_equal(plist[0].detach().cpu().numpy(), [1.0, 1.0])

        pdict = torch.nn.ParameterDict({"k": torch.nn.Parameter(torch.ones(2, device=device))})
        pdict_rep = pdict._replicate_for_data_parallel()
        assert len(pdict_rep) == 1
        assert dict(pdict_rep._parameters) == {}
        assert list(pdict_rep.named_parameters()) == []
        assert len(list(pdict.named_parameters())) == 1
        pdict_rep["k"] = torch.full((2,), 7.0, device=device)
        np.testing.assert_array_equal(pdict["k"].detach().cpu().numpy(), [1.0, 1.0])
        np.testing.assert_array_equal(pdict_rep["k"].detach().cpu().numpy(), [7.0, 7.0])
        pdict_t = torch.full((2,), 13.0, device=device)
        pdict_rep._parameters["k"] = pdict_t
        assert pdict_rep["k"] is pdict_t
        assert pdict_rep._parameters["k"] is pdict_t
        np.testing.assert_array_equal(pdict["k"].detach().cpu().numpy(), [1.0, 1.0])

    def test_replicate_for_data_parallel_parameter_write_paths_and_dict_views(self, device):
        for factory in (
            lambda: _Stateful().to(device),
            lambda: torch.nn.Linear(2, 2).to(device),
        ):
            root = factory()
            orig_weight = root.weight
            orig_vals = orig_weight.detach().cpu().numpy().copy()

            # Direct __dict__ view entries must exist without override dict
            rep_map = root._replicate_for_data_parallel()
            assert "_parameters" in rep_map.__dict__
            assert "_buffers" in rep_map.__dict__
            assert "_modules" in rep_map.__dict__
            assert "_torch_parameter_mapping_override" not in rep_map.__dict__
            assert rep_map.__dict__["_parameters"] is rep_map._parameters
            assert rep_map.__dict__["_buffers"] is rep_map._buffers
            assert rep_map.__dict__["_modules"] is rep_map._modules

            # Write path 1: replica._parameters["weight"] = tensor
            new_t = torch.full_like(orig_weight.detach(), 5.0)
            rep_map._parameters["weight"] = new_t
            assert rep_map.weight is new_t
            assert rep_map._parameters["weight"] is new_t
            assert dict(rep_map.named_parameters(recurse=False))["weight"] is new_t
            assert root.weight is orig_weight
            np.testing.assert_array_equal(root.weight.detach().cpu().numpy(), orig_vals)

            # Write path 2: replica.register_parameter("weight", param)
            rep_reg = root._replicate_for_data_parallel()
            new_p = torch.nn.Parameter(torch.full_like(orig_weight.detach(), 6.0))
            rep_reg.register_parameter("weight", new_p)
            assert rep_reg.weight is new_p
            assert rep_reg._parameters["weight"] is new_p
            assert dict(rep_reg.named_parameters(recurse=False))["weight"] is new_p
            assert root.weight is orig_weight
            np.testing.assert_array_equal(root.weight.detach().cpu().numpy(), orig_vals)

            # Write path 3: setattr(replica, "weight", plain_tensor) (DataParallel broadcast)
            rep_attr = root._replicate_for_data_parallel()
            plain_t = torch.full_like(orig_weight.detach(), 8.0)
            setattr(rep_attr, "weight", plain_t)
            assert rep_attr.weight is plain_t
            assert dict(rep_attr._parameters) == {}
            assert list(rep_attr.named_parameters(recurse=False)) == []
            assert root.weight is orig_weight
            np.testing.assert_array_equal(root.weight.detach().cpu().numpy(), orig_vals)


instantiate_device_type_tests(TestCustomModuleState, globals(), only_for=("cpu", "cuda"))
