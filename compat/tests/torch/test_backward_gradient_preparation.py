"""Ordinary backward prepares fresh gradients without changing AD semantics."""
from unittest.mock import patch

import numpy as np
import torch
import jittor as jt

from _helpers.device_types import instantiate_device_type_tests


class HalfGradient(jt.Function):
    def execute(self, value):
        return value * 2

    def grad(self, gradient):
        return (gradient * 2).cast('float16')


class TestBackwardGradientPreparation:
    def test_missing_target_and_stopped_gradient(self, device):
        first = torch.tensor([2., 3.], device=device, requires_grad=True)
        unused = torch.tensor([7.], device=device, requires_grad=True)
        gradients, prepared = jt.core._grad_optional_prepare(
            first.square().sum(), [first, unused], False, False)
        assert prepared and gradients[1] is None
        assert not gradients[0].requires_grad
        np.testing.assert_array_equal(gradients[0].cpu().numpy(), [4., 6.])

    def test_public_dtype_fallback(self, device):
        value = torch.tensor([1., 2.], device=device, requires_grad=True)
        results = []
        native = jt.core._grad_optional_prepare

        def observe(*args):
            result = native(*args)
            results.append(result[1])
            return result

        with patch.object(jt.core, '_grad_optional_prepare', observe):
            HalfGradient.apply(value).sum().backward()
        assert results == [False]
        assert value.grad.dtype == value.dtype
        assert not value.grad.requires_grad
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [2., 2.])

    def test_hook_gradient_keeps_its_autograd_history(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        source = torch.tensor([4., 5.], device=device, requires_grad=True)
        result = source.square()
        handle = value.register_hook(lambda gradient: result)
        try:
            value.sum().backward()
            assert not value.grad.requires_grad and value.grad.grad_fn is None
            assert result.requires_grad and result.grad_fn is not None
            (derivative,) = torch.autograd.grad(result.sum(), source)
            np.testing.assert_array_equal(value.grad.cpu().numpy(), [16., 25.])
            np.testing.assert_array_equal(derivative.cpu().numpy(), [8., 10.])
        finally:
            handle.remove()

    def test_scalar_gradient_and_fresh_calls(self, device):
        value = torch.tensor(3., device=device, requires_grad=True)
        value.square().backward()
        retained = value.grad
        assert tuple(retained.shape) == tuple(value.shape) == ()
        assert not retained.requires_grad and float(retained) == 6.
        value.grad = None
        with torch.no_grad():
            value.fill_(4.)
        value.square().backward()
        assert value.grad is not retained and float(value.grad) == 8.
        assert float(retained) == 6.

    def test_second_order_backward(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        value.pow(3).sum().backward(create_graph=True)
        first = value.grad
        assert first.requires_grad
        second, = torch.autograd.grad(first.sum(), value)
        np.testing.assert_array_equal(second.cpu().numpy(), [12., 18.])

    def test_default_backward_keeps_trainable_existing_gradient(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        existing = torch.tensor([1., 2.], device=device, requires_grad=True)
        value.grad = existing
        alias = existing.detach()
        pointer = existing.data_ptr()
        value.square().sum().backward()
        assert value.grad is existing
        assert existing.data_ptr() == pointer == alias.data_ptr()
        np.testing.assert_array_equal(existing.detach().cpu().numpy(), [5., 8.])
        np.testing.assert_array_equal(alias.cpu().numpy(), [5., 8.])
        assert existing.requires_grad and existing.is_leaf
        assert existing.grad_fn is None
        existing.square().sum().backward()
        np.testing.assert_array_equal(existing.grad.cpu().numpy(), [10., 16.])

    def test_model_clear_keeps_input_gradient_accumulation(self, device):
        model = torch.nn.Linear(2, 1, bias=False, device=device)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1., 2.]], device=device))
        value = torch.tensor([[3., 4.]], device=device, requires_grad=True)
        retained = alias = None
        for step in range(1, 4):
            model.zero_grad()
            model(value).sum().backward()
            if retained is None:
                retained = value.grad
                alias = retained.detach()
            assert value.grad is retained
            np.testing.assert_array_equal(
                alias.cpu().numpy(), [[float(step), float(2 * step)]])
            np.testing.assert_array_equal(
                model.weight.grad.cpu().numpy(), [[3., 4.]])
            assert not retained.requires_grad and retained.grad_fn is None

    def test_hooks_and_retained_graph_accumulate(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        observed = []
        handle = value.register_hook(lambda gradient: gradient * 3)
        value.register_post_accumulate_grad_hook(
            lambda parameter: observed.append(parameter.grad.cpu().numpy().copy()))
        loss = value.square().sum()
        loss.backward(retain_graph=True)
        retained = value.grad
        loss.backward()
        assert value.grad is retained
        np.testing.assert_array_equal(observed[0], [12., 18.])
        np.testing.assert_array_equal(observed[1], [24., 36.])
        handle.remove()

    def test_tracing_uses_original_gradient_route(self, device):
        from jittor._runtime import step_capture
        value = torch.tensor([3.], device=device, requires_grad=True)
        with patch.object(step_capture, 'tracing', return_value=True), \
                patch.object(jt.core, '_grad_optional_prepare') as native:
            value.square().sum().backward()
        native.assert_not_called()
        assert not value.grad.requires_grad
        np.testing.assert_array_equal(value.grad.cpu().numpy(), [6.])


    def test_full_slice_shared_upstream_gradients_have_isolated_storage(self, device):
        """P0-H: independent leaves sharing an upstream gradient must not alias storage."""
        w = torch.arange(1, 13, device=device, dtype=torch.float32).reshape(3, 4)

        # 1. Full-slice sum: independent data_ptr, selective zero_(), repeated backward,
        # disconnected second backward, and SGD update isolation.
        for make_expr in (
            lambda a, b: a[0] + b[0],
            lambda a, b: a.reshape(3, 4) + b.reshape(3, 4),
            lambda a, b: (a + b).reshape(3, 4),
        ):
            x = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
            y = torch.nn.Parameter(torch.full((1, 3, 4), 7., device=device))
            (make_expr(x, y) * w).sum().backward()
            assert x.grad.data_ptr() != y.grad.data_ptr()
            assert x.grad.data_ptr() != w.data_ptr()
            assert y.grad.data_ptr() != w.data_ptr()
            np.testing.assert_array_equal(x.grad.cpu().numpy().reshape(3, 4), w.cpu().numpy())
            np.testing.assert_array_equal(y.grad.cpu().numpy().reshape(3, 4), w.cpu().numpy())

            # Repeat same backward -> (2w, 2w), not (3w, 3w)
            (make_expr(x, y) * w).sum().backward()
            np.testing.assert_array_equal(x.grad.cpu().numpy().reshape(3, 4), 2.0 * w.cpu().numpy())
            np.testing.assert_array_equal(y.grad.cpu().numpy().reshape(3, 4), 2.0 * w.cpu().numpy())

            # Disconnected second backward through x only -> (3w, 2w)
            (x[0] * w).sum().backward()
            np.testing.assert_array_equal(x.grad.cpu().numpy().reshape(3, 4), 3.0 * w.cpu().numpy())
            np.testing.assert_array_equal(y.grad.cpu().numpy().reshape(3, 4), 2.0 * w.cpu().numpy())

            # Selective zero_() on x.grad must not corrupt y.grad or w
            x.grad.zero_()
            np.testing.assert_array_equal(x.grad.cpu().numpy(), np.zeros((1, 3, 4), dtype=np.float32))
            np.testing.assert_array_equal(y.grad.cpu().numpy().reshape(3, 4), 2.0 * w.cpu().numpy())
            np.testing.assert_array_equal(w.cpu().numpy(), np.arange(1, 13, dtype=np.float32).reshape(3, 4))

        # 2. Optimizer-managed leaves (SGD): zeroing x.grad must not suppress y update
        x_opt = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        y_opt = torch.nn.Parameter(torch.full((1, 3, 4), 7., device=device))
        opt = torch.optim.SGD([x_opt, y_opt], lr=0.1)
        ((x_opt[0] + y_opt[0]) * w).sum().backward()
        assert x_opt.grad.data_ptr() != y_opt.grad.data_ptr()
        x_opt.grad.zero_()
        opt.step()
        np.testing.assert_allclose(x_opt.detach().cpu().numpy(), np.full((1, 3, 4), 3.0, dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(
            y_opt.detach().cpu().numpy().reshape(3, 4),
            7.0 - 0.1 * np.arange(1, 13, dtype=np.float32).reshape(3, 4),
            atol=1e-5,
        )

        # 2b. AdamW optimizer-managed leaves (_try_publish_fresh_gradients path)
        x_aw = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        y_aw = torch.nn.Parameter(torch.full((1, 3, 4), 7., device=device))
        opt_aw = torch.optim.AdamW([x_aw, y_aw], lr=0.1, weight_decay=0.0)
        ((x_aw[0] + y_aw[0]) * w).sum().backward()
        assert x_aw.grad.data_ptr() != y_aw.grad.data_ptr()
        x_aw.grad.zero_()
        opt_aw.step()
        np.testing.assert_allclose(x_aw.detach().cpu().numpy(), np.full((1, 3, 4), 3.0, dtype=np.float32), atol=1e-6)
        assert float(y_aw.detach().cpu().numpy()[0, 0, 0]) < 6.95

        # 3. Explicit external grad_output w must not be corrupted by x.grad.zero_()
        x_ext = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        w_ext = torch.arange(1, 13, device=device, dtype=torch.float32).reshape(3, 4)
        x_ext[0].backward(w_ext)
        assert x_ext.grad.data_ptr() != w_ext.data_ptr()
        x_ext.grad.zero_()
        np.testing.assert_array_equal(w_ext.cpu().numpy(), np.arange(1, 13, dtype=np.float32).reshape(3, 4))

        # 4. torch.autograd.grad, create_graph=True, retain_grad(), and lazy sibling isolation
        x_ag = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        y_ag = torch.nn.Parameter(torch.full((1, 3, 4), 7., device=device))
        gx, gy = torch.autograd.grad(((x_ag[0] + y_ag[0]) * w).sum(), (x_ag, y_ag))
        assert gx.data_ptr() != gy.data_ptr()
        gx.zero_()
        np.testing.assert_array_equal(gy.cpu().numpy().reshape(3, 4), w.cpu().numpy())

        x_cg = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        y_cg = torch.nn.Parameter(torch.full((1, 3, 4), 7., device=device))
        ((x_cg[0] * x_cg[0] + y_cg[0]) * w).sum().backward(create_graph=True)
        assert x_cg.grad.data_ptr() != y_cg.grad.data_ptr()
        g2x, = torch.autograd.grad(x_cg.grad.sum(), x_cg)
        np.testing.assert_allclose(g2x.cpu().numpy().reshape(3, 4), 2.0 * w.cpu().numpy(), atol=1e-5)

        x_ret = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        row_ret = x_ret[0]
        row_ret.retain_grad()
        (row_ret * w).sum().backward()
        assert row_ret.grad.data_ptr() != x_ret.grad.data_ptr()
        row_ret.grad.zero_()
        np.testing.assert_array_equal(x_ret.grad.cpu().numpy().reshape(3, 4), w.cpu().numpy())

        # Mixed sibling consumer: x.grad zero_() before y.grad sync
        x_sib = torch.nn.Parameter(torch.full((1, 3, 4), 3., device=device))
        y_sib = torch.nn.Parameter(torch.full((1, 3, 4), 7., device=device))
        ((x_sib[0] + y_sib[0] * 2.0) * w).sum().backward()
        x_sib.grad.zero_()
        np.testing.assert_allclose(y_sib.grad.cpu().numpy().reshape(3, 4), 2.0 * w.cpu().numpy(), atol=1e-5)

instantiate_device_type_tests(TestBackwardGradientPreparation, globals(), only_for=('cpu', 'cuda'))
