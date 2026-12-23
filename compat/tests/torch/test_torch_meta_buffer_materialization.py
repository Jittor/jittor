"""Genuine meta buffers allocate fresh storage only on explicit materialization."""
import unittest

import numpy as np

import jittor as jt
import torch
import torch.nn as nn

from _helpers import capability as _test_capability


class TestMetaBufferMaterialization(unittest.TestCase):
    def test_registered_meta_buffer_has_no_storage(self):
        with jt.flag_scope(use_cuda=0):
            with torch.device("meta"):
                module = nn.Module()
                module.register_buffer(
                    "position_ids", torch.arange(6).expand((1, -1)), persistent=False)
            self.assertTrue(module.position_ids._is_meta)
            self.assertEqual(module.position_ids._storage_address, 0)
            self.assertIs(dict(module.named_buffers())["position_ids"], module.position_ids)
            self.assertNotIn("position_ids", module.state_dict())
            with self.assertRaisesRegex(RuntimeError, "meta"):
                module.position_ids.numpy()

    def test_empty_like_of_meta_buffer_allocates_fresh_cpu_storage(self):
        with jt.flag_scope(use_cuda=0):
            with torch.device("meta"):
                module = nn.Module()
                module.register_buffer(
                    "position_ids", torch.arange(6).expand((1, -1)), persistent=False)
            materialized = torch.empty_like(module.position_ids, device="cpu")
            self.assertFalse(materialized._is_meta)
            self.assertEqual(materialized.device.type, "cpu")
            self.assertEqual(tuple(materialized.shape), tuple(module.position_ids.shape))
            self.assertEqual(materialized.dtype, module.position_ids.dtype)
            materialized.fill_(17)
            np.testing.assert_array_equal(materialized.numpy(), np.full((1, 6), 17))
            self.assertTrue(module.position_ids._is_meta)
            self.assertEqual(module.position_ids._storage_address, 0)

    def test_materialization_round_trip_through_module_attribute(self):
        with jt.flag_scope(use_cuda=0):
            with torch.device("meta"):
                module = nn.Module()
                module.register_buffer(
                    "ids", torch.arange(5).expand((1, -1)), persistent=False)
            # transformers' _move_missing_keys_from_meta_to_device: empty_like
            # the non-persistent buffer and assign it back.
            module.ids = torch.empty_like(module.ids, device="cpu")
            module.ids.copy_(torch.arange(5).expand((1, -1)))
            np.testing.assert_array_equal(module.ids.numpy().ravel(), np.arange(5))

    def test_plain_empty_like_stays_uninitialized(self):
        with jt.flag_scope(use_cuda=0):
            source = torch.arange(6)
            out = torch.empty_like(source)
            self.assertEqual(tuple(out.shape), (6,))
            self.assertFalse(source._is_meta)


class TestMetaBufferPlacement(unittest.TestCase):
    """Materialized meta buffers must follow the requested device."""

    def test_meta_buffer_copy_to_cpu_rejects_missing_values(self):
        with torch.device("meta"):
            module = nn.Module()
            module.register_buffer("inv_freq", torch.arange(4), persistent=False)
        with self.assertRaisesRegex(RuntimeError, "meta"):
            module.inv_freq.to("cpu")
        self.assertEqual(module.inv_freq._storage_address, 0)

    def test_module_to_casts_a_non_persistent_buffer(self):
        # torch's Module.to touches _buffers, which includes non-persistent
        # entries; the dtype cast is observable without a second device.
        with jt.flag_scope(use_cuda=0):
            module = nn.Module()
            module.register_buffer(
                "inv_freq", torch.arange(4, dtype=torch.float32),
                persistent=False)
            module.to(torch.float64)
            self.assertEqual(str(module.inv_freq.dtype), "torch.float64")

    @unittest.skipUnless(
        _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "requires CUDA",
    )
    def test_meta_buffer_materializes_on_the_requested_cuda_device(self):
        with jt.flag_scope(use_cuda=1):
            with torch.device("meta"):
                module = nn.Module()
                module.register_buffer(
                    "inv_freq", torch.arange(4, dtype=torch.float32),
                    persistent=False)
            materialized = torch.empty_like(
                module.inv_freq, device=torch.device("cuda", 0))
            self.assertTrue(materialized.is_cuda)
            materialized.copy_(torch.arange(4, dtype=torch.float32, device="cuda"))
            np.testing.assert_array_equal(
                materialized.numpy(), np.arange(4, dtype="float32"))

    @unittest.skipUnless(
        _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "requires CUDA",
    )
    def test_module_to_moves_a_non_persistent_buffer(self):
        module = nn.Module()
        module.register_buffer(
            "inv_freq", torch.arange(4, dtype=torch.float32), persistent=False)
        module.to("cuda")
        self.assertTrue(module.inv_freq.is_cuda)


class TestMetaDeviceContextSemantics(unittest.TestCase):
    """``with torch.device('meta')`` marks newly constructed tensors accurately."""

    def test_tensor_and_factories_honor_meta_context_and_nesting(self):
        with jt.flag_scope(use_cuda=0):
            pre_existing = torch.zeros((2,))
            with torch.device("meta"):
                # Pre-existing tensors must keep their original device.
                self.assertEqual(pre_existing.device.type, "cpu")
                self.assertFalse(pre_existing.is_meta)

                # Transformers probes ``torch.tensor([]).device`` to detect
                # meta construction and skip eager weight init.
                probe = torch.tensor([])
                self.assertEqual(probe.device, torch.device("meta"))
                self.assertTrue(probe.is_meta)

                non_empty = torch.tensor([1.0, 2.0])
                self.assertEqual(non_empty.device, torch.device("meta"))
                self.assertTrue(non_empty.is_meta)

                created = torch.empty((3, 4))
                self.assertEqual(created.device, torch.device("meta"))
                self.assertTrue(created.is_meta)

                # Explicit real devices override the ambient meta context.
                explicit_cpu = torch.linspace(0.0, 1.0, 5, device="cpu")
                self.assertEqual(explicit_cpu.device.type, "cpu")
                self.assertFalse(explicit_cpu.is_meta)

                # Nested real-device context overrides outer meta context.
                with torch.device("cpu"):
                    nested = torch.tensor([])
                    self.assertEqual(nested.device.type, "cpu")
                    self.assertFalse(nested.is_meta)

            # Tensors built under meta keep their meta identity after exit,
            # while fresh allocations outside the block are on CPU.
            self.assertEqual(created.device, torch.device("meta"))
            self.assertTrue(created.is_meta)
            materialized = torch.empty_like(created, device="cpu")
            self.assertEqual(materialized.device.type, "cpu")
            self.assertFalse(materialized.is_meta)

    def test_module_to_empty_clears_meta_mark_on_cpu(self):
        with jt.flag_scope(use_cuda=0):
            module = nn.Module()
            with torch.device("meta"):
                module.register_buffer("w", torch.empty((2, 3)))
            self.assertTrue(module.w.is_meta)
            module.to_empty(device="cpu")
            self.assertFalse(module.w.is_meta)
            self.assertEqual(module.w.device.type, "cpu")


class TestGenuineMetaMaterialization(unittest.TestCase):
    def test_empty_tensor_explicit_and_context_meta(self):
        for data in ([], ()):
            explicit = torch.tensor(data, device="meta", dtype=torch.float64)
            with torch.device("meta"):
                implicit = torch.tensor(data, dtype=torch.float64)
                cpu = torch.tensor(data, device="cpu")
            for value in (explicit, implicit):
                self.assertTrue(value._is_meta)
                self.assertEqual(value._storage_address, 0)
                self.assertEqual(tuple(value.shape), (0,))
                self.assertEqual(value.dtype, torch.float64)
            self.assertFalse(cpu._is_meta)

    def test_to_empty_native_parameter_replacement_and_recurse(self):
        module = nn.Module()
        module.child = nn.Module()
        with torch.device("meta"):
            module.weight = nn.Parameter(torch.empty((2, 3)))
            module.tied = module.weight
            module.weight.grad = torch.empty_like(module.weight)
            module.register_buffer("ids", torch.empty((2,)), persistent=False)
            module.child.weight = nn.Parameter(torch.empty((1,)))
        old_weight = module.weight
        module.to_empty(device="cpu", recurse=False)
        self.assertFalse(module.weight._is_meta)
        self.assertIsNot(module.weight, module.tied)
        self.assertTrue(module.weight.requires_grad)
        self.assertFalse(module.weight.grad._is_meta)
        self.assertEqual(tuple(module.weight.grad.shape), (2, 3))
        self.assertIsInstance(module.weight, nn.Parameter)
        self.assertTrue(old_weight._is_meta)
        self.assertTrue(module.child.weight._is_meta)
        self.assertNotIn("ids", module.state_dict())
        self.assertFalse(module.ids._is_meta)
        with torch.no_grad():
            module.weight.fill_(7)
            module.weight.grad.fill_(2)
            module.tied.fill_(9)
            module.ids.fill_(3)
        np.testing.assert_array_equal(module.weight.detach().numpy(), np.full((2,3),7))
        np.testing.assert_array_equal(module.tied.detach().numpy(), np.full((2,3),9))
        self.assertNotEqual(module.weight._storage_address, module.tied._storage_address)
        self.assertTrue(old_weight._is_meta)
        self.assertEqual(old_weight._storage_address, 0)
        self.assertTrue(old_weight.grad._is_meta)
        module.to_empty(device="cpu")
        self.assertFalse(module.child.weight._is_meta)
        self.assertIsNot(module.weight, module.tied)
        # Recursing into the meta child must not discard initialized state.
        np.testing.assert_array_equal(module.weight.detach().numpy(), np.full((2, 3), 7))
        np.testing.assert_array_equal(module.weight.grad.numpy(), np.full((2, 3), 2))
        np.testing.assert_array_equal(module.tied.detach().numpy(), np.full((2, 3), 9))
        np.testing.assert_array_equal(module.ids.numpy(), np.full((2,), 3))
