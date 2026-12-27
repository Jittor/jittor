"""Tensor hooks observe complete node gradients without changing the graph."""
import gc
import weakref
from unittest.mock import patch

import numpy as np
import pytest
import torch

from _helpers.device_types import instantiate_device_type_tests


class TestTensorGradientHooks:
    def test_leaf_late_registration_and_order(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        loss = (value.square() + value * 3).sum()
        events = []
        first = value.register_hook(lambda gradient: (events.append("first"), gradient * 2)[1])
        second = value.register_hook(lambda gradient: (events.append("second"), gradient + 1)[1])
        assert value.is_leaf and value.grad_fn is None
        loss.backward()
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [15., 19.])
        assert events == ["first", "second"]
        first.remove()
        second.remove()
        value.grad = None
        value.square().sum().backward()
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [4., 6.])

    def test_grad_passes_the_same_gradient_through_hooks(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        loss = value.square().sum()
        seen = []

        def passthrough(gradient):
            seen.append(gradient)
            return gradient

        with value.register_hook(passthrough), value.register_hook(seen.append):
            first, = torch.autograd.grad(loss, value, retain_graph=True)
            assert len(seen) == 2 and first is seen[0] is seen[1]
            assert not first.requires_grad and first.grad_fn is None
            np.testing.assert_array_equal(first.cpu().numpy(), [4., 6.])

            second, = torch.autograd.grad(loss, value, create_graph=True)
            assert len(seen) == 4 and second is seen[2] is seen[3]
            assert second.requires_grad and second.grad_fn is not None
        derivative, = torch.autograd.grad(second.sum(), value)
        np.testing.assert_array_equal(derivative.cpu().numpy(), [2., 2.])
        assert not derivative.requires_grad and value.grad is None

    def test_grad_hook_sees_stopped_input_before_replacement(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        middle = value * 3
        seen = []

        def replace(gradient):
            seen.append(gradient)
            return gradient * 2

        with middle.register_hook(replace):
            gm, gx = torch.autograd.grad(middle.square().sum(), (middle, value))
        assert gm is seen[0] and not gm.requires_grad and gm.grad_fn is None
        np.testing.assert_array_equal(gm.cpu().numpy(), [12.])
        np.testing.assert_array_equal(gx.cpu().numpy(), [72.])

    def test_grad_preserves_hook_result_history(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        source = torch.tensor([4., 5.], device=device, requires_grad=True)
        result = source.square()
        with value.register_hook(lambda gradient: result):
            hooked, ordinary = torch.autograd.grad((value * source).sum(), (value, source))
        assert hooked is result
        assert hooked.requires_grad and hooked.grad_fn is not None
        assert not ordinary.requires_grad and ordinary.grad_fn is None
        assert value.grad is None and source.grad is None
        derivative, = torch.autograd.grad(hooked.sum(), source)
        np.testing.assert_array_equal(derivative.cpu().numpy(), [8., 10.])
        np.testing.assert_array_equal(ordinary.cpu().numpy(), [2., 3.])

    def test_grad_hook_computation_does_not_create_history(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        with value.register_hook(lambda gradient: gradient * value):
            result, = torch.autograd.grad(value.square().sum(), value)
        assert not result.requires_grad and result.grad_fn is None
        np.testing.assert_array_equal(result.cpu().numpy(), [8., 18.])

    def test_grad_add_passes_replacement_to_upstream_hook(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        bias = torch.tensor([1.], device=device)
        middle = value + bias
        source = torch.tensor([4.], device=device, requires_grad=True)
        replacement = source.square()
        seen = []

        def upstream(gradient):
            seen.append(gradient)
            with torch.enable_grad():
                return gradient * 2

        with middle.register_hook(lambda g: replacement), value.register_hook(upstream):
            result, = torch.autograd.grad(middle.square().sum(), value)
        assert seen[0] is replacement
        derivative, = torch.autograd.grad(result.sum(), source)
        np.testing.assert_array_equal(derivative.cpu().numpy(), [16.])

    def test_grad_add_passes_replacement_to_unhooked_target(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        bias = torch.tensor([1.], device=device)
        middle = value + bias
        source = torch.tensor([4.], device=device, requires_grad=True)
        replacement = source.square()
        with middle.register_hook(lambda g: replacement):
            result, = torch.autograd.grad(middle.square().sum(), value)
        assert result is replacement
        derivative, = torch.autograd.grad(result.sum(), source)
        np.testing.assert_array_equal(derivative.cpu().numpy(), [8.])

    def test_grad_propagates_rebound_hook_argument(self, device):
        value = torch.tensor([-2.], device=device, requires_grad=True)
        middle = value * 3
        with middle.register_hook(lambda g: g.relu_()):
            result, = torch.autograd.grad(middle.square().sum(), value)
        np.testing.assert_array_equal(result.cpu().numpy(), [0.])

    def test_grad_validates_rebound_hook_argument_shape(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        with value.register_hook(lambda g: g.assign(g.expand(2))):
            with pytest.raises(RuntimeError, match="shape"):
                torch.autograd.grad(value.square().sum(), value)

    def test_grad_ignores_cached_holder_rebound_by_callback(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        replacement = torch.tensor([7.], device=device)
        other = torch.tensor([9.], device=device)
        engine = torch.autograd.Variable._execution_engine

        def replace(gradient):
            engine.queue_callback(lambda: replacement.assign(other))
            return replacement

        with value.register_hook(replace):
            result, = torch.autograd.grad(value.square().sum(), value, create_graph=True)
        assert result is not replacement
        np.testing.assert_array_equal(replacement.cpu().numpy(), [9.])
        np.testing.assert_array_equal(result.cpu().numpy(), [7.])

    def test_grad_ignores_rebound_pre_hook_observation(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        middle = value * 3
        seen = []

        def upstream(gradient):
            seen[0].assign(gradient)

        with middle.register_hook(seen.append), value.register_hook(upstream):
            gm, gx = torch.autograd.grad(middle.square().sum(), (middle, value))
        assert gm is not seen[0]
        np.testing.assert_array_equal(gm.cpu().numpy(), [12.])
        np.testing.assert_array_equal(gx.cpu().numpy(), [36.])

    def test_grad_skips_removed_hook_dispatch(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        value.register_hook(lambda g: g * 2).remove()
        hooks = value._jittor_gradient_hooks
        with patch.object(hooks, "_run", wraps=hooks._run) as run:
            result, = torch.autograd.grad(value.square().sum(), value)
        run.assert_not_called()
        np.testing.assert_array_equal(result.cpu().numpy(), [4.])

    def test_nonleaf_hook_changes_upstream_and_requested_target(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        middle = value * 3
        events = []
        middle.register_hook(lambda gradient: (events.append(float(gradient.item())), gradient * 2)[1])
        gx, gm = torch.autograd.grad(middle.square().sum(), (value, middle))
        np.testing.assert_array_equal(gm.cpu().numpy(), [12.])
        np.testing.assert_array_equal(gx.cpu().numpy(), [72.])
        assert events == [12.] and value.grad is None
        middle = value * 3
        middle.register_hook(lambda gradient: gradient * 2)
        gm, = torch.autograd.grad(middle.square().sum(), (middle,))
        np.testing.assert_array_equal(gm.cpu().numpy(), [24.])

    def test_loss_hook_and_leaf_callback_run_once_per_backward(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        loss = value.square().sum()
        events = []
        value.register_hook(lambda gradient: events.append(("leaf", float(gradient.item()))))
        loss.register_hook(lambda gradient: (events.append(("loss", float(gradient.item()))), gradient * 3)[1])
        loss.backward(retain_graph=True)
        loss.backward()
        assert events == [("loss", 1.), ("leaf", 12.)] * 2
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [24.])

    def test_disconnected_hook_does_not_fire(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        absent = torch.tensor([3.], device=device, requires_grad=True)
        absent.register_hook(lambda gradient: pytest.fail("disconnected hook ran"))
        gx, ga = torch.autograd.grad(value.square().sum(), (value, absent), allow_unused=True)
        assert ga is None
        np.testing.assert_array_equal(gx.cpu().numpy(), [4.])

    def test_hook_survives_deleted_nonleaf_wrapper(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        middle = value * 3
        events = []
        middle.register_hook(lambda gradient: (events.append("middle"), gradient * 2)[1])
        loss = middle.square().sum()
        del middle
        gc.collect()
        loss.backward()
        assert events == ["middle"]
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [72.])

    def test_removable_handle_does_not_retain_tensor(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        reference = weakref.ref(value)
        handle = value.register_hook(lambda gradient: gradient)
        del value
        gc.collect()
        assert reference() is None
        handle.remove()
        handle.remove()

    def test_closed_hook_cycle_is_collected(self, device):
        def create():
            value = torch.tensor([2.], device=device, requires_grad=True)
            value.register_hook(lambda gradient: gradient + value.detach() * 0)
            return weakref.ref(value)
        reference = create()
        gc.collect()
        assert reference() is None

    def test_leaf_hook_survives_data_rebinding(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        events = []
        value.register_hook(lambda gradient: (events.append(float(gradient.item())), gradient * 2)[1])
        value.data = torch.tensor([3.], device=device)
        value.square().sum().backward()
        assert events == [6.]
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [12.])

    def test_hook_failure_and_bad_replacements_are_visible(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        handle = value.register_hook(lambda gradient: "invalid")
        with pytest.raises((TypeError, RuntimeError), match="(Tensor|tensor|Variable|variable)"):
            value.square().sum().backward()
        assert value.grad is None
        handle.remove()
        handle = value.register_hook(lambda gradient: gradient.expand(2))
        with pytest.raises(RuntimeError, match="(shape|size)"):
            value.square().sum().backward()
        handle.remove()
        value.square().sum().backward()
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [4.])

    def test_requires_grad_validation(self, device):
        value = torch.tensor([2.], device=device)
        with pytest.raises(RuntimeError, match="require"):
            value.register_hook(lambda gradient: gradient)
        value.requires_grad_(True)

    def test_post_accumulate_observes_accumulation_and_final_order(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        events = []
        engine = torch.autograd.Variable._execution_engine
        def before(gradient):
            events.append(("gradient", float(gradient.item())))
            engine.queue_callback(lambda: events.append(("final", float(value.grad.item()))))
        def after(parameter):
            assert parameter is value and not torch.is_grad_enabled()
            events.append(("post", float(parameter.grad.item())))
            parameter.grad.mul_(2)
        value.register_hook(before)
        handle = value.register_post_accumulate_grad_hook(after)
        value.square().sum().backward()
        assert events == [("gradient", 4.), ("post", 4.), ("final", 8.)]
        events.clear()
        value.square().sum().backward()
        assert events == [("gradient", 4.), ("post", 12.), ("final", 24.)]
        handle.remove()

    def test_post_accumulate_optimizer_write_through_and_clear(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        optimizer = torch.optim.SGD([value], lr=.1)
        def double(parameter):
            parameter.grad.mul_(2)
        handle = value.register_post_accumulate_grad_hook(double)
        value.square().sum().backward()
        optimizer.step()
        np.testing.assert_allclose(value.detach().cpu().numpy(), [1.2], rtol=1e-6)
        handle.remove()
        optimizer.zero_grad(set_to_none=True)
        value.register_post_accumulate_grad_hook(lambda parameter: setattr(parameter, "grad", None))
        value.square().sum().backward()
        assert value.grad is None
        optimizer.step()
        np.testing.assert_allclose(value.detach().cpu().numpy(), [1.2], rtol=1e-6)

    def test_post_accumulate_rejects_nonleaf_and_grad_does_not_call_it(self, device):
        value = torch.tensor([2.], device=device, requires_grad=True)
        with pytest.raises(RuntimeError, match="non-leaf"):
            (value * 2).register_post_accumulate_grad_hook(lambda parameter: None)
        value.register_post_accumulate_grad_hook(lambda parameter: pytest.fail("autograd.grad accumulated"))
        result, = torch.autograd.grad(value.square().sum(), (value,))
        np.testing.assert_array_equal(result.cpu().numpy(), [4.])
        assert value.grad is None


instantiate_device_type_tests(TestTensorGradientHooks, globals(), only_for=("cpu", "cuda"))
