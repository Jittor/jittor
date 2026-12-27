"""Ordinary backward prepares fresh gradients without changing AD semantics."""
import pytest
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
    def test_grad_reuses_prepared_results(self, device):
        value = torch.tensor([2., 3.], device=device, requires_grad=True)
        unused = torch.tensor([7.], device=device, requires_grad=True)
        prepared = []
        native = jt.core._grad_optional_prepare

        def observe(*args):
            gradients, ready = native(*args)
            if ready:
                prepared.extend(gradients)
            return gradients, ready

        with patch.object(jt.core, '_grad_optional_prepare', observe):
            grad, missing = torch.autograd.grad(
                value.square().sum(), (value, unused), allow_unused=True)
        assert len(prepared) == 2 and grad is prepared[0] and missing is None
        assert not grad.requires_grad and grad.grad_fn is None
        np.testing.assert_array_equal(grad.cpu().numpy(), [4., 6.])

    def test_grad_normalizes_unprepared_results(self, device):
        value = torch.tensor([1., 2.], device=device, requires_grad=True)
        grad, = torch.autograd.grad(HalfGradient.apply(value).sum(), value)
        assert grad.dtype == value.dtype and not grad.requires_grad
        np.testing.assert_array_equal(grad.cpu().numpy(), [2., 2.])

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
            grad, = torch.autograd.grad(value.square().sum(), value)
        native.assert_not_called()
        assert not grad.requires_grad
        np.testing.assert_array_equal(grad.cpu().numpy(), [6.])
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

    def test_passthrough_hook_preserves_only_its_own_gradient(self, device):
        for create_graph in (False, True):
            x = torch.ones(2, device=device, requires_grad=True)
            y = torch.ones(2, device=device, requires_grad=True)
            weight = torch.tensor([3., 5.], device=device)
            seen = []
            with x.register_hook(seen.append):
                gx, gy = torch.autograd.grad(
                    ((x + y) * weight).sum(), (x, y), create_graph=create_graph)
            assert gx is seen[0]
            assert gx.data_ptr() != gy.data_ptr()
            with torch.no_grad():
                gy.zero_()
            np.testing.assert_array_equal(gx.cpu().numpy(), [3., 5.])

    def test_ordinary_backward_disables_grad_in_custom_function_and_hooks(self, device):
        """Astra P0-2: ordinary Tensor.backward() must establish is_grad_enabled()==False
        inside custom Function.backward, tensor grad hooks, and module full backward hooks,
        while preserving create_graph=True, nested transitions, and exception unwinding."""
        from jittor.compat.torch.autograd import _backward_create_graph

        class _ModeProbeFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 1.0

            @staticmethod
            def backward(ctx, g):
                return g * (7.0 if torch.is_grad_enabled() else 3.0)

        # 1) Ordinary Tensor.backward() without hook -> [3, 3]
        x = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
        _ModeProbeFn.apply(x).sum().backward()
        np.testing.assert_allclose(x.grad.cpu().numpy(), [3.0, 3.0], atol=1e-6)
        assert torch.is_grad_enabled()
        assert _backward_create_graph.get() is None

        # 2) Ordinary Tensor.backward() with tensor grad hook + post-accumulate hook -> [15, 15]
        x2 = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
        y2 = _ModeProbeFn.apply(x2)
        hook_seen = []
        post_seen = []
        y2.register_hook(
            lambda g: (hook_seen.append(torch.is_grad_enabled()),
                       g * (11.0 if torch.is_grad_enabled() else 5.0))[1]
        )
        x2.register_post_accumulate_grad_hook(lambda p: post_seen.append(torch.is_grad_enabled()))
        y2.sum().backward()
        np.testing.assert_allclose(x2.grad.cpu().numpy(), [15.0, 15.0], atol=1e-6)
        assert hook_seen == [False]
        assert post_seen == [False]
        assert torch.is_grad_enabled()
        assert _backward_create_graph.get() is None

        # 3) torch.autograd.grad() (create_graph=False) -> [15, 15]
        x3 = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
        y3 = _ModeProbeFn.apply(x3)
        hook_seen3 = []
        y3.register_hook(
            lambda g: (hook_seen3.append(torch.is_grad_enabled()),
                       g * (11.0 if torch.is_grad_enabled() else 5.0))[1]
        )
        (g3,) = torch.autograd.grad(y3.sum(), (x3,))
        np.testing.assert_allclose(g3.cpu().numpy(), [15.0, 15.0], atol=1e-6)
        assert hook_seen3 == [False]
        assert _backward_create_graph.get() is None

        # 4) with torch.no_grad(): backward() -> [15, 15] and ambient no_grad preserved
        x4 = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
        y4 = _ModeProbeFn.apply(x4)
        hook_seen4 = []
        y4.register_hook(
            lambda g: (hook_seen4.append(torch.is_grad_enabled()),
                       g * (11.0 if torch.is_grad_enabled() else 5.0))[1]
        )
        loss4 = y4.sum()
        with torch.no_grad():
            loss4.backward()
            assert not torch.is_grad_enabled()
            assert _backward_create_graph.get() is None
        np.testing.assert_allclose(x4.grad.cpu().numpy(), [15.0, 15.0], atol=1e-6)
        assert hook_seen4 == [False]
        assert torch.is_grad_enabled()

        # 5) create_graph=True (both inside enable_grad and inside no_grad) -> [77, 77]
        for outer_no_grad in (False, True):
            x5 = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
            y5 = _ModeProbeFn.apply(x5)
            hook_seen5 = []
            y5.register_hook(
                lambda g: (hook_seen5.append(torch.is_grad_enabled()),
                           g * (11.0 if torch.is_grad_enabled() else 5.0))[1]
            )
            loss5 = y5.sum()
            cm = torch.no_grad() if outer_no_grad else torch.enable_grad()
            with cm:
                loss5.backward(create_graph=True)
                assert torch.is_grad_enabled() is (not outer_no_grad)
                assert _backward_create_graph.get() is None
            np.testing.assert_allclose(x5.grad.detach().cpu().numpy(), [77.0, 77.0], atol=1e-6)
            assert hook_seen5 == [True]

        # 5b) Module full backward hook sees is_grad_enabled()==create_graph
        for cg in (False, True):
            mod = torch.nn.Identity()
            mod_seen = []
            mod.register_full_backward_hook(lambda m, gi, go: mod_seen.append(torch.is_grad_enabled()))
            xm = torch.tensor([2.0], device=device, requires_grad=True)
            mod(xm).sum().backward(create_graph=cg)
            assert mod_seen == [cg]
            assert _backward_create_graph.get() is None

        # 6) Nested backward: True -> False, False -> True, and False -> enable_grad -> False
        nested_trace = []

        class _InnerProbe(torch.autograd.Function):
            @staticmethod
            def forward(ctx, t):
                return t * 1.0

            @staticmethod
            def backward(ctx, g):
                nested_trace.append(("inner", torch.is_grad_enabled()))
                return g

        class _OuterTrueToFalse(torch.autograd.Function):
            @staticmethod
            def forward(ctx, t):
                return t * 1.0

            @staticmethod
            def backward(ctx, g):
                nested_trace.append(("outer_before", torch.is_grad_enabled()))
                z = torch.tensor([1.0], device=device, requires_grad=True)
                _InnerProbe.apply(z).sum().backward()
                nested_trace.append(("outer_after", torch.is_grad_enabled()))
                return g

        xtf = torch.tensor([1.0], device=device, requires_grad=True)
        _OuterTrueToFalse.apply(xtf).sum().backward(create_graph=True)
        assert nested_trace == [("outer_before", True), ("inner", False), ("outer_after", True)]
        assert _backward_create_graph.get() is None

        nested_trace.clear()

        class _OuterFalseToTrue(torch.autograd.Function):
            @staticmethod
            def forward(ctx, t):
                return t * 1.0

            @staticmethod
            def backward(ctx, g):
                nested_trace.append(("outer_before", torch.is_grad_enabled()))
                with torch.enable_grad():
                    z = torch.tensor([1.0], device=device, requires_grad=True)
                    _InnerProbe.apply(z).sum().backward(create_graph=True)
                    z2 = torch.tensor([1.0], device=device, requires_grad=True)
                    _InnerProbe.apply(z2).sum().backward()
                nested_trace.append(("outer_after", torch.is_grad_enabled()))
                return g

        xft = torch.tensor([1.0], device=device, requires_grad=True)
        _OuterFalseToTrue.apply(xft).sum().backward()
        assert nested_trace == [
            ("outer_before", False),
            ("inner", True),
            ("inner", False),
            ("outer_after", False),
        ]
        assert torch.is_grad_enabled()
        assert _backward_create_graph.get() is None

        # 7) Exception unwinding inside both Function.backward and tensor grad hook
        class _BoomFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, t):
                return t * 1.0

            @staticmethod
            def backward(ctx, g):
                raise RuntimeError("boom_fn")

        for outer_no_grad in (False, True):
            for cg in (False, True):
                xb = torch.tensor([1.0], device=device, requires_grad=True)
                yb = _BoomFn.apply(xb)
                lossb = yb.sum()
                cm = torch.no_grad() if outer_no_grad else torch.enable_grad()
                with cm:
                    with pytest.raises(RuntimeError, match="boom_fn"):
                        lossb.backward(create_graph=cg)
                    assert torch.is_grad_enabled() is (not outer_no_grad)
                    assert _backward_create_graph.get() is None

                xh = torch.tensor([1.0], device=device, requires_grad=True)
                yh = xh * 2.0
                yh.register_hook(lambda g: (_ for _ in ()).throw(RuntimeError("boom_hook")))
                lossh = yh.sum()
                with cm:
                    with pytest.raises(RuntimeError, match="boom_hook"):
                        lossh.backward(create_graph=cg)
                    assert torch.is_grad_enabled() is (not outer_no_grad)
                    assert _backward_create_graph.get() is None

instantiate_device_type_tests(TestBackwardGradientPreparation, globals(), only_for=('cpu', 'cuda'))


def test_autograd_function_no_grad_detaches_returned_and_enabled_outputs():
    class IdFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, g):
            return g

    class EnableGradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            with torch.enable_grad():
                return x * 2.0

        @staticmethod
        def backward(ctx, g):
            return g * 2.0

    class TupleFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            with torch.enable_grad():
                return x, x * 3.0

        @staticmethod
        def backward(ctx, g1, g2):
            return g1 + g2 * 3.0

    for dev in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        x = torch.randn(4, device=dev, requires_grad=True)
        with torch.no_grad():
            y = IdFn.apply(x)
            y2 = EnableGradFn.apply(x)
            t1, t2 = TupleFn.apply(x)
        assert x.requires_grad is True
        assert y.requires_grad is False
        assert y is not x
        assert y2.requires_grad is False
        assert t1.requires_grad is False and t1 is not x
        assert t2.requires_grad is False


@pytest.mark.parametrize("phase", ["active", "tracing"])
def test_autograd_grad_skips_grad_optional_prepare_during_step_capture(phase):
    from jittor._runtime import step_capture

    x = torch.randn(4, requires_grad=True)
    with patch.object(jt.core, "_grad_optional_prepare", wraps=jt.core._grad_optional_prepare) as prepare, \
            patch.object(step_capture, phase, return_value=True):
        (g,) = torch.autograd.grad((x * x).sum(), (x,))
    prepare.assert_not_called()
    assert torch.allclose(g, 2.0 * x.detach())


def test_autograd_function_frozen_identity_does_not_alias_caller():
    class IdFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, g):
            return g

    for dev in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        x = torch.ones(4, device=dev, requires_grad=False)
        y = IdFn.apply(x)
        assert y is not x
        assert y.requires_grad is False
        y.requires_grad_(True)
        assert x.requires_grad is False
        assert y.requires_grad is True


def test_autograd_function_no_grad_with_mark_non_differentiable_detaches_all():
    class MixFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            with torch.enable_grad():
                a = x
                b = x * 3.0
                c = torch.zeros_like(x)
            ctx.mark_non_differentiable(c)
            return a, b, c

        @staticmethod
        def backward(ctx, g1, g2, g3):
            return g1

    for dev in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        x = torch.ones(4, device=dev, requires_grad=True)
        with torch.no_grad():
            a, b, c = MixFn.apply(x)
        assert x.requires_grad is True
        assert a is not x and a.requires_grad is False
        assert b.requires_grad is False
        assert c.requires_grad is False


def test_autograd_grad_vjp_validates_meta_device_mismatch_and_unused_aux_grad():
    xm = torch.ones(3, device="meta", requires_grad=True)
    wc = torch.ones(3, device="cpu")
    with pytest.raises(RuntimeError):
        torch.autograd.grad(xm, xm, grad_outputs=wc)

    xc = torch.ones(3, device="cpu", requires_grad=True)
    wm = torch.ones(3, device="meta")
    with pytest.raises(RuntimeError):
        torch.autograd.grad(xc, xc, grad_outputs=wm)

    (gm,) = torch.autograd.grad(xm, xm, grad_outputs=wm)
    assert gm.device.type == "meta"

    seen = []

    class AuxMetaFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0, torch.empty_like(x), torch.empty((3,), device="meta", dtype=x.dtype)

        @staticmethod
        def backward(ctx, g1, g2, g3):
            seen.append((
                (g1.device.type, bool(g1.requires_grad)),
                (g2.device.type, bool(g2.requires_grad)),
                (g3.device.type, bool(g3.requires_grad)),
            ))
            return g1 * 2.0

    for cg in (False, True):
        seen.clear()
        xm2 = torch.ones(3, device="meta", requires_grad=True)
        o1, _o2, _o3 = AuxMetaFn.apply(xm2)
        (gm2,) = torch.autograd.grad(o1.sum(), (xm2,), create_graph=cg)
        assert gm2.device.type == "meta"
        assert seen == [(("meta", False), ("meta", False), ("meta", False))]

        for dev in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
            seen.clear()
            xc2 = torch.ones(3, device=dev, requires_grad=True)
            c1, _c2, _c3 = AuxMetaFn.apply(xc2)
            (gc2,) = torch.autograd.grad(c1.sum(), (xc2,), create_graph=cg)
            assert gc2.device.type == dev
            assert len(seen) == 1
            g1_info, g2_info, g3_info = seen[0]
            assert g1_info[0] == dev
            assert g2_info == (dev, False)
            assert g3_info == ("meta", False)


def test_unused_auxiliary_gradient_preserves_explicit_device():
    # Keep backward on the CPU and create the unused output elsewhere.
    if getattr(jt.compiler, "has_acl", False):
        aux_device = "npu:0"
    elif torch.cuda.is_available():
        aux_device = "cuda:0"
    else:
        aux_device = "meta"
    seen = []

    class WithAux(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2, torch.empty(3, dtype=x.dtype, device=aux_device)

        @staticmethod
        def backward(ctx, grad, unused):
            seen.append(unused)
            return grad * 2

    with jt.flag_scope(use_cuda=0):
        x = torch.ones(3, device="cpu", requires_grad=True)
        primary, auxiliary = WithAux.apply(x)
        torch.autograd.grad(primary.sum(), x)
        assert len(seen) == 1
        assert seen[0].device == auxiliary.device == torch.device(aux_device)
        assert not seen[0].requires_grad
        if aux_device != "meta":
            np.testing.assert_array_equal(seen[0].cpu().numpy(), np.zeros(3))


def test_autograd_function_namedtuple_output_grad_and_no_grad():
    from collections import namedtuple

    Pair = namedtuple("Pair", ["a", "b"])

    class PairAliasFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return Pair(x, x + 1.0)

        @staticmethod
        def backward(ctx, ga, gb):
            return ga + gb

    class PairFreshFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return Pair(x * 2.0, x + 1.0)

        @staticmethod
        def backward(ctx, ga, gb):
            return ga * 2.0 + gb

    for dev in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        for rg in (True, False):
            for ng in (False, True):
                x = torch.ones(3, device=dev, requires_grad=rg)
                ctx_mgr = torch.no_grad() if ng else torch.enable_grad()
                with ctx_mgr:
                    o_alias = PairAliasFn.apply(x)
                    o_fresh = PairFreshFn.apply(x)
                assert isinstance(o_alias, (tuple, list)) and len(o_alias) == 2
                assert isinstance(o_fresh, (tuple, list)) and len(o_fresh) == 2
                if ng or not rg:
                    assert type(o_alias) is tuple
                    assert type(o_fresh) is tuple
                assert o_alias[0] is not x
                expect_rg = bool(rg and not ng)
                assert bool(o_alias[0].requires_grad) is expect_rg
                assert bool(o_alias[1].requires_grad) is expect_rg
                assert bool(o_fresh[0].requires_grad) is expect_rg
                assert bool(o_fresh[1].requires_grad) is expect_rg
                if expect_rg:
                    (ga,) = torch.autograd.grad((o_alias[0] + 2.0 * o_alias[1]).sum(), (x,))
                    np.testing.assert_allclose(ga.detach().cpu().numpy(), np.full(3, 3.0, dtype="float32"), atol=1e-5)
                    (gf,) = torch.autograd.grad((o_fresh[0] + o_fresh[1]).sum(), (x,))
                    np.testing.assert_allclose(gf.detach().cpu().numpy(), np.full(3, 3.0, dtype="float32"), atol=1e-5)
