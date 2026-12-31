"""Fresh backward slots and custom Python gradient accessors stay coherent."""
import os
from unittest import mock

import numpy as np
import pytest
import torch
import jittor as jt

from jittor.compat.torch import tensor_object_state as state


@pytest.fixture(params=os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _array(value):
    return value.detach().cpu().numpy().copy()


def _prepared(device):
    parameter = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
    optimizer = torch.optim.SGD([parameter], lr=.125)
    parameter.grad = None
    return parameter, optimizer


def _observe():
    native = jt.core._try_publish_fresh_gradients
    decisions = []

    def observed(*args):
        result = native(*args)
        decisions.append(result)
        return result

    return decisions, mock.patch.object(jt.core, "_try_publish_fresh_gradients", observed)


def test_fresh_backward_and_accumulation_keep_slots_and_gradient_identity(device):
    parameter, optimizer = _prepared(device)
    decisions, observer = _observe()
    with observer:
        parameter.square().sum().backward()
        first = parameter.grad
        assert optimizer.param_groups[0]["grads"][0] is first
        np.testing.assert_array_equal(_array(first), [2., 4.])
        parameter.square().sum().backward()
        assert parameter.grad is first
        np.testing.assert_array_equal(_array(first), [4., 8.])
        parameter.grad = None
        parameter.square().sum().backward()
        assert parameter.grad is not first
        np.testing.assert_array_equal(_array(parameter.grad), [2., 4.])
    assert decisions == [False, False, True]
    optimizer.step()
    np.testing.assert_array_equal(_array(parameter), [.75, 1.5])
    assert parameter.grad.device.type == device


@pytest.mark.parametrize("change", ["property", "closure", "helper", "state-slot"])
def test_custom_gradient_accessors_keep_their_python_protocol(device, monkeypatch, change):
    parameter, optimizer = _prepared(device)
    events = []
    if change == "property":
        original = torch.Tensor._torch_grad

        def read(value):
            events.append("read")
            return original.fget(value)

        def write(value, gradient):
            events.append("write")
            original.fset(value, gradient)

        monkeypatch.setattr(torch.nn.Parameter, "_torch_grad", property(read, write))
    elif change == "closure":
        # Identical accessor bytecode with a different backing slot must not
        # accidentally publish to the ordinary grad slot.
        descriptor = state._state_property("_torch_grad", "data_owner", None)
        monkeypatch.setattr(torch.nn.Parameter, "_torch_grad", descriptor)
    elif change == "helper":
        original = state.get_tensor_object_state

        def observed(value, create=False):
            events.append("helper")
            return original(value, create=create)

        monkeypatch.setattr(state, "get_tensor_object_state", observed)
    else:
        original = state.TensorObjectState.grad

        def read(value):
            events.append("slot-read")
            return original.__get__(value)

        def write(value, gradient):
            events.append("slot-write")
            original.__set__(value, gradient)

        monkeypatch.setattr(state.TensorObjectState, "grad", property(read, write))
    decisions, observer = _observe()
    with observer:
        parameter.square().sum().backward()
    assert decisions and not any(decisions)
    gradient = parameter.grad
    np.testing.assert_array_equal(_array(gradient), [2., 4.])
    assert optimizer.param_groups[0]["grads"][0] is gradient
    if change != "closure":
        assert events
    optimizer.step()
    np.testing.assert_array_equal(_array(parameter), [.75, 1.5])


@pytest.mark.parametrize("clear_first", [False, True])
def test_disconnected_optimizer_keeps_its_slot_during_fresh_backward(device, clear_first):
    first, left = _prepared(device)
    second, right = _prepared(device)
    first.grad = torch.ones_like(first)
    second.grad = torch.ones_like(second)
    if clear_first:
        left.zero_grad(set_to_none=True)
    right.zero_grad(set_to_none=True)
    previous = first.grad
    decisions, observer = _observe()
    with observer:
        second.square().sum().backward()
    assert decisions == [False, True]
    assert first.grad is previous
    assert left.param_groups[0]["grads"][0] is previous
    if previous is not None:
        np.testing.assert_array_equal(_array(previous), [1., 1.])
    assert right.param_groups[0]["grads"][0] is second.grad
    np.testing.assert_array_equal(_array(second.grad), [2., 4.])


@pytest.mark.parametrize("create_graph", [False, True])
def test_unrelated_leaf_preserves_an_uninitialized_optimizer(device, create_graph):
    parameter, optimizer = _prepared(device)
    group = optimizer.param_groups[0]
    group.pop("grads", None)
    previous_map = optimizer._grad_map
    assert optimizer._Optimizer__zero_grad
    other = torch.tensor([2., -1.], device=device, requires_grad=True)
    other.square().sum().backward(create_graph=create_graph)
    # Reading a missing .grad is itself allowed to rebuild the lazy map.
    assert optimizer._grad_map is previous_map
    assert optimizer._Optimizer__zero_grad
    assert "grads" not in group
    np.testing.assert_array_equal(_array(other.grad), [4., -2.])
    assert parameter.grad is None


def test_filtered_backward_leaves_idle_groups_uninitialized(device):
    first = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
    second = torch.nn.Parameter(torch.tensor([3., 4.], device=device))
    optimizer = torch.optim.SGD([{"params": [first]}, {"params": [second]}], lr=.125)
    left, right = optimizer.param_groups
    left.pop("grads", None)
    right.pop("grads", None)
    previous_map = optimizer._grad_map
    (first.square() + second.square()).sum().backward(inputs=[second])
    assert first.grad is None
    assert "grads" not in left
    assert right["grads"][0] is second.grad
    assert not optimizer._Optimizer__zero_grad
    assert optimizer._grad_map is not previous_map
    np.testing.assert_array_equal(_array(second.grad), [6., 8.])
    optimizer.step()
    np.testing.assert_array_equal(_array(first), [1., 2.])
    np.testing.assert_array_equal(_array(second), [2.25, 3.])


def test_shared_parameter_is_accumulated_once_and_reaches_both_optimizers(device):
    parameter, left = _prepared(device)
    right = torch.optim.SGD([parameter], lr=.125)
    for scale in (1., 2.):
        parameter.square().sum().backward()
        np.testing.assert_array_equal(_array(parameter.grad), [2. * scale, 4. * scale])
        for optimizer in (left, right):
            assert optimizer.param_groups[0]["grads"][0] is parameter.grad
            assert not optimizer._Optimizer__zero_grad


def test_empty_optimizer_group_keeps_its_unpublished_state(device):
    _, optimizer = _prepared(device)
    group = optimizer.param_groups[0]
    group["params"] = []
    group["grads"] = []
    previous_map = optimizer._grad_map
    other = torch.tensor([2.], device=device, requires_grad=True)
    other.square().sum().backward()
    assert optimizer._grad_map is previous_map
    assert optimizer._Optimizer__zero_grad
    assert group["grads"] == []
    np.testing.assert_array_equal(_array(other.grad), [4.])


def test_sparse_embedding_keeps_optimizer_slot_and_rejects_mixed_accumulation(device):
    weight = torch.nn.Parameter(torch.ones((3, 2), device=device))
    optimizer = torch.optim.SGD([weight], lr=.125)
    indices = torch.tensor([1, 1], dtype=torch.int64, device=device)

    def backward_sparse():
        torch.nn.functional.embedding(indices, weight, sparse=True).sum().backward()

    backward_sparse()
    sparse = weight.grad
    backward_sparse()
    assert sparse.is_sparse and weight.grad is sparse
    assert optimizer.param_groups[0]["grads"][0] is sparse
    with pytest.raises(RuntimeError, match="dense gradient into a sparse gradient"):
        weight.square().sum().backward()
    assert weight.grad is sparse
    np.testing.assert_array_equal(_array(sparse.to_dense()), [[0., 0.], [4., 4.], [0., 0.]])

    optimizer.zero_grad(set_to_none=True)
    weight.square().sum().backward()
    dense = weight.grad
    with pytest.raises(RuntimeError, match="sparse gradient into a dense gradient"):
        backward_sparse()
    assert weight.grad is dense
    assert optimizer.param_groups[0]["grads"][0] is dense
    np.testing.assert_array_equal(_array(dense), np.full((3, 2), 2.))
