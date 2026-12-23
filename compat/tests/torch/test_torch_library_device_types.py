"""Public library device-type registration and NPU dispatch policy contracts."""

import unittest
from unittest.mock import patch
from uuid import uuid4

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


if __name__ == '__main__':
    unittest.main()
