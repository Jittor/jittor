"""Public library device-type registration, NPU dispatch policy, and kwarg autograd contracts."""

import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from jittor.compat.torch import library as library_mod


class TestLibraryDeviceTypes(unittest.TestCase):
    def namespace(self):
        return 'jittor_device_types_' + uuid4().hex

    def test_module_define_and_lowercase_cpu_kernel(self):
        ns = self.namespace()
        self.assertIsNone(torch.library.define(ns+'::f', '(Tensor x) -> Tensor'))

        @torch.library.register_kernel(ns+'::f', 'cpu')
        def cpu(x):
            return x + 1

        x = torch.tensor([2.0], device='cpu')
        self.assertEqual(getattr(torch.ops, ns).f(x).numpy().tolist(), [3.0])

    def test_device_specific_registration_beats_lowercase_default(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        torch.library.impl(ns+'::f', 'default', lambda x: x + 9)
        torch.library.impl(ns+'::f', 'cpu', lambda x: x + 1)
        x = torch.tensor([2.0], device='cpu')
        self.assertEqual(getattr(torch.ops, ns).f(x).numpy().tolist(), [3.0])

    def test_raw_dispatch_keys_keep_their_meaning(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        torch.library.impl(ns+'::f', 'CompositeExplicitAutograd', lambda x: x + 1)
        x = torch.tensor([2.0], device='cpu')
        self.assertEqual(getattr(torch.ops, ns).f(x).numpy().tolist(), [3.0])

    def test_metadata_fixture_npu_policy_never_selects_cuda(self):
        # This checks dispatcher policy on the host, not a physical NPU run.
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        called = []
        for device in ('cpu', 'cuda', 'npu'):
            def kernel(x, selected=device):
                called.append(selected)
                return x
            torch.library.register_kernel(ns+'::f', device, kernel)
        x = torch.tensor([2.0], device='cpu')
        with patch.object(library_mod, '_argument_residency', return_value='npu'):
            self.assertIs(getattr(torch.ops, ns).f(x), x)
        self.assertEqual(called, ['npu'])

    def test_metadata_fixture_npu_refuses_cuda_only_operator(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        torch.library.register_kernel(ns+'::f', 'cuda', lambda x: x)
        x = torch.tensor([2.0], device='cpu')
        with patch.object(library_mod, '_argument_residency', return_value='npu'):
            with self.assertRaisesRegex(NotImplementedError, 'no kernel for npu'):
                getattr(torch.ops, ns).f(x)

    def test_metadata_fixture_cuda_refuses_npu_only_operator(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        torch.library.register_kernel(ns+'::f', 'npu', lambda x: x)
        x = torch.tensor([2.0], device='cpu')
        with patch.object(library_mod, '_argument_residency', return_value='cuda'):
            with self.assertRaisesRegex(NotImplementedError, 'no kernel for cuda'):
                getattr(torch.ops, ns).f(x)

    def test_metadata_fixture_cuda_uses_default_when_only_npu_is_registered(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        called = []

        @torch.library.register_kernel(ns+'::f', 'default')
        def default(x):
            called.append('default')
            return x

        @torch.library.register_kernel(ns+'::f', 'npu')
        def npu(x):
            called.append('npu')
            return x

        x = torch.tensor([2.0], device='cpu')
        with patch.object(library_mod, '_argument_residency', return_value='cuda'):
            self.assertIs(getattr(torch.ops, ns).f(x), x)
        self.assertEqual(called, ['default'])

    def test_lowercase_meta_kernel_is_never_executed_for_real_cpu(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        torch.library.register_kernel(ns+'::f', 'meta', lambda x: x)
        x = torch.tensor([2.0], device='cpu')
        with self.assertRaisesRegex(NotImplementedError, 'meaningless contents'):
            getattr(torch.ops, ns).f(x)

    def test_overload_definition_and_single_tag(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        torch.library.define(ns+'::f.out', '(Tensor x, Tensor! out) -> ()',
                             tags=torch.Tag.needs_fixed_stride_order)
        packet = getattr(torch.ops, ns).f
        self.assertEqual(packet.overloads(), ['default', 'out'])
        self.assertEqual(packet.out._tags, (torch.Tag.needs_fixed_stride_order,))

    def test_duplicate_and_invalid_schema_are_rejected(self):
        ns = self.namespace()
        torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        with self.assertRaisesRegex(RuntimeError, 'already defined'):
            torch.library.define(ns+'::f', '(Tensor x) -> Tensor')
        for schema in ('f(Tensor x) -> Tensor', '(Tensor x)', '(Tensor x) wrong -> Tensor'):
            with self.assertRaises(ValueError):
                torch.library.define(ns+'::bad', schema)

    def test_custom_op_direct_call_routes_through_device_kernel(self):
        ns = self.namespace()
        called = []

        @torch.library.custom_op(ns + '::route', mutates_args=())
        def route(x: torch.Tensor) -> torch.Tensor:
            called.append('default')
            return x + 1

        @route.register_kernel('cpu')
        def route_cpu(x):
            called.append('cpu')
            return x + 10

        x = torch.tensor([2.0], device='cpu')
        self.assertEqual(route(x).item(), 12.0)
        self.assertEqual(called, ['cpu'])

    def test_custom_op_autograd_positional_as_keyword_and_defaults(self):
        ns = self.namespace()

        @torch.library.custom_op(ns + '::scale', mutates_args=())
        def scale(x: torch.Tensor, factor: float = 2.0) -> torch.Tensor:
            return x.detach() * factor

        def setup(ctx, inputs, output):
            ctx.factor = inputs[1]

        def backward(ctx, grad):
            return grad * ctx.factor, None

        scale.register_autograd(backward, setup_context=setup)
        op_dispatch = getattr(torch.ops, ns).scale
        for fn in (scale, op_dispatch):
            for call_args, call_kwargs, expected_factor in (
                ((3.0,), {}, 3.0),
                ((), {'factor': 3.0}, 3.0),
                ((), {}, 2.0),
            ):
                with self.subTest(fn=fn, call_args=call_args, call_kwargs=call_kwargs):
                    x = torch.tensor([2.0], requires_grad=True, device='cpu')
                    if call_args:
                        y = fn(x, *call_args)
                    else:
                        y = fn(x=x, **call_kwargs)
                    self.assertEqual(y.item(), 2.0 * expected_factor)
                    grad, = torch.autograd.grad(y.sum(), (x,))
                    self.assertEqual(grad.item(), expected_factor)

    def test_custom_op_autograd_keyword_only_tensor_arguments(self):
        ns = self.namespace()

        @torch.library.custom_op(ns + '::kw_mul', mutates_args=())
        def kw_mul(a: torch.Tensor, *, b: torch.Tensor, factor: float = 2.0) -> torch.Tensor:
            return (a.detach() * b.detach()) * factor

        def setup(ctx, inputs, output):
            a, b, factor = inputs
            ctx.save_for_backward(a, b)
            ctx.factor = factor

        def backward(ctx, grad):
            a, b = ctx.saved_tensors
            return grad * b * ctx.factor, grad * a * ctx.factor, None

        kw_mul.register_autograd(backward, setup_context=setup)
        op_dispatch = getattr(torch.ops, ns).kw_mul
        for fn in (kw_mul, op_dispatch):
            a = torch.tensor([3.0], requires_grad=True, device='cpu')
            b = torch.tensor([5.0], requires_grad=True, device='cpu')
            y = fn(a=a, b=b, factor=4.0)
            self.assertEqual(y.item(), 60.0)
            ga, gb = torch.autograd.grad(y.sum(), (a, b))
            self.assertEqual(ga.item(), 20.0)
            self.assertEqual(gb.item(), 12.0)

            # Also when only the keyword-only tensor requires grad.
            a_frozen = torch.tensor([3.0], requires_grad=False, device='cpu')
            b_only = torch.tensor([5.0], requires_grad=True, device='cpu')
            y2 = fn(a_frozen, b=b_only)
            self.assertEqual(y2.item(), 30.0)
            gb2, = torch.autograd.grad(y2.sum(), (b_only,))
            self.assertEqual(gb2.item(), 6.0)


if __name__ == '__main__':
    unittest.main()


def test_custom_op_autograd_positional_omitted_default():
    seen = []

    @torch.library.custom_op("jittor_test_pos_def::scale_def", mutates_args=())
    def scale_def(x: torch.Tensor, factor: float = 2.5) -> torch.Tensor:
        return x * factor

    def setup_context(ctx, inputs, output):
        seen.append((len(inputs), inputs[1]))
        ctx.factor = inputs[1]

    def backward(ctx, grad_out):
        return grad_out * ctx.factor, None

    scale_def.register_autograd(backward, setup_context=setup_context)
    x1 = torch.tensor([1.0, 2.0], requires_grad=True)
    y1 = scale_def(x1)
    y1.sum().backward()
    np.testing.assert_allclose(x1.grad.cpu().numpy(), [2.5, 2.5])

    x2 = torch.tensor([1.0, 2.0], requires_grad=True)
    y2 = torch.ops.jittor_test_pos_def.scale_def(x2)
    y2.sum().backward()
    np.testing.assert_allclose(x2.grad.cpu().numpy(), [2.5, 2.5])
    assert seen == [(2, 2.5), (2, 2.5)]
