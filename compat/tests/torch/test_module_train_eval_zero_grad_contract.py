"""Regression tests for nn.Module.train(), eval(), and zero_grad() contracts."""

import unittest

import pytest
import torch
import torch.nn as nn

from _helpers.device_types import instantiate_device_type_tests


class _Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 2)
        self.b = nn.Sequential(nn.Linear(2, 2), nn.ReLU())


class _RootTrainOverride(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.calls = []

    def train(self, mode=True):
        self.calls.append(("root", mode))
        return super().train(mode)


class _ChildTrainOverride(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.calls = []

    def train(self, mode=True):
        self.calls.append(("child", mode))
        return super().train(mode)


class _ParentOfOverride(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = _ChildTrainOverride()


@pytest.mark.parametrize("bad_mode", [1, 0, "x", None, 1.0, []])
def test_train_rejects_non_bool_mode_positional_and_keyword(bad_mode):
    module = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="training mode is expected to be boolean"):
        module.train(bad_mode)
    with pytest.raises(ValueError, match="training mode is expected to be boolean"):
        module.train(mode=bad_mode)


def test_train_invalid_mode_preserves_eval_state_across_tree():
    module = _Chain()
    module.eval()
    assert not module.training
    assert not module.a.training
    assert not module.b.training
    assert not module.b[0].training

    with pytest.raises(ValueError, match="training mode is expected to be boolean"):
        module.train(1)

    assert not module.training
    assert not module.a.training
    assert not module.b.training
    assert not module.b[0].training


def test_eval_dispatches_through_subclass_train_override():
    root = _RootTrainOverride()
    assert root.eval() is root
    assert not root.training
    assert not root.lin.training
    assert root.calls == [("root", False)]

    parent = _ParentOfOverride()
    assert parent.eval() is parent
    assert not parent.training
    assert not parent.child.training
    assert parent.child.calls == [("child", False)]


class TestModuleZeroGradAutogradContract(unittest.TestCase):
    def test_zero_grad_false_clears_leaf_grad_requires_grad(self, device):
        module = nn.Linear(2, 2).to(device)
        grad = torch.ones_like(module.bias).requires_grad_(True)
        module.bias.grad = grad
        self.assertIsNone(module.zero_grad(set_to_none=False))
        self.assertIs(module.bias.grad, grad)
        self.assertFalse(module.bias.grad.requires_grad)
        self.assertTrue(module.bias.grad.is_leaf)
        self.assertEqual(module.bias.grad.cpu().tolist(), [0.0, 0.0])

    def test_zero_grad_false_detaches_nonleaf_grad(self, device):
        module = nn.Linear(2, 2).to(device)
        base = torch.ones_like(module.weight).requires_grad_(True)
        grad = base * 2
        module.weight.grad = grad
        self.assertFalse(grad.is_leaf)
        self.assertIsNotNone(grad.grad_fn)

        self.assertIsNone(module.zero_grad(set_to_none=False))
        self.assertIs(module.weight.grad, grad)
        self.assertTrue(module.weight.grad.is_leaf)
        self.assertFalse(module.weight.grad.requires_grad)
        self.assertIsNone(module.weight.grad.grad_fn)
        self.assertEqual(module.weight.grad.cpu().tolist(), [[0.0, 0.0], [0.0, 0.0]])

    def test_zero_grad_falsy_non_bool_also_clears_autograd_flags(self, device):
        module = nn.Linear(2, 2).to(device)
        base = torch.ones_like(module.weight).requires_grad_(True)
        grad = base * 3
        module.weight.grad = grad
        leaf_grad = torch.ones_like(module.bias).requires_grad_(True)
        module.bias.grad = leaf_grad

        self.assertIsNone(module.zero_grad(0))
        self.assertIs(module.weight.grad, grad)
        self.assertTrue(module.weight.grad.is_leaf)
        self.assertFalse(module.weight.grad.requires_grad)
        self.assertIs(module.bias.grad, leaf_grad)
        self.assertFalse(module.bias.grad.requires_grad)
        self.assertEqual(module.weight.grad.cpu().tolist(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(module.bias.grad.cpu().tolist(), [0.0, 0.0])

    def test_zero_grad_false_rejects_view_grad_with_grad_fn(self, device):
        module = nn.Linear(2, 2).to(device)
        base = torch.ones_like(module.weight).requires_grad_(True)
        module.weight.grad = base.view_as(module.weight)
        with self.assertRaises(RuntimeError):
            module.zero_grad(set_to_none=False)


instantiate_device_type_tests(TestModuleZeroGradAutogradContract, globals())
