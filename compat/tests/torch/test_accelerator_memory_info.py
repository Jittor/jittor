"""The device-agnostic memory query must retain the driver's memory semantics."""
import unittest
from unittest import mock

import jittor
import torch
from jittor.compat.torch.installers import npu
from jittor.compat.torch.installers.cuda import api


class TestAcceleratorMemoryInfo(unittest.TestCase):
    def test_driver_values_are_returned(self):
        with mock.patch.object(
            jittor.core, "_device_driver_mem_info",
            side_effect=[[4096, 8192], [2048, 8192]],
        ) as query, mock.patch.object(api, "set_device") as switch:
            self.assertEqual(torch.accelerator.get_memory_info(0), (4096, 8192))
            self.assertEqual(torch.cuda.mem_get_info("cuda:2"), (2048, 8192))
            self.assertEqual(query.call_args_list, [mock.call(0), mock.call(2)])
            switch.assert_not_called()

    def test_driver_failure_is_not_hidden(self):
        with mock.patch.object(
            jittor.core, "_device_driver_mem_info",
            side_effect=[RuntimeError("memory query failed"), [], []],
        ), mock.patch.dict(api._cuda_props_cache, clear=True):
            with self.assertRaisesRegex(RuntimeError, "memory query failed"):
                torch.accelerator.get_memory_info(0)
            with self.assertRaisesRegex(RuntimeError, "memory query failed"):
                torch.cuda.mem_get_info(0)
            with self.assertRaisesRegex(RuntimeError, "memory query failed"):
                api._cuda_total_memory(0)

    def test_properties_cache_only_capacity_per_ordinal(self):
        with mock.patch.object(
            jittor.core, "_device_driver_mem_info",
            side_effect=[[1, 8], [2, 10], [3, 8]],
        ) as query, mock.patch.dict(api._cuda_props_cache, clear=True):
            self.assertEqual(api._cuda_total_memory(1), 8)
            self.assertEqual(api._cuda_total_memory(2), 10)
            self.assertEqual(api._cuda_total_memory(1), 8)
            self.assertEqual(torch.cuda.mem_get_info(1), (3, 8))
            self.assertEqual(query.call_args_list, [mock.call(1), mock.call(2), mock.call(1)])

    def test_npu_memory_uses_the_validated_device(self):
        with mock.patch.object(npu, "device_count", return_value=2), mock.patch.object(
            jittor.core, "_device_driver_mem_info", return_value=[2048, 8192],
        ) as query:
            self.assertEqual(torch.npu.mem_get_info("npu:1"), (2048, 8192))
            with self.assertRaises(ValueError):
                torch.npu.mem_get_info(2)
            query.assert_called_once_with(1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a real CUDA device")
    def test_real_device_total_and_current_device_are_preserved(self):
        index = torch.cuda.current_device()
        free, total = torch.accelerator.get_memory_info(torch.device("cuda", index))
        self.assertGreater(free, 0)
        self.assertLessEqual(free, total)
        self.assertEqual(total, torch.cuda.get_device_properties(index).total_memory)
        self.assertEqual(torch.cuda.current_device(), index)

    @mock.patch.object(jittor.compiler, "has_acl", 0)
    @mock.patch.object(torch.npu, "is_available", return_value=False)
    def test_current_accelerator_honors_check_available(self, _no_npu):
        # D-12: check_available=True must return None when no accelerator is
        # available, and check_available=False must never return device('cpu').
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(jittor, "has_cuda", False), \
                mock.patch.object(jittor, "has_npu", False, create=True), \
                mock.patch.object(jittor, "has_acl", False, create=True):
            self.assertFalse(torch.accelerator.is_available())
            self.assertIsNone(torch.accelerator.current_accelerator(check_available=True))
            self.assertIsNone(torch.accelerator.current_accelerator(check_available=False))

        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(jittor, "has_cuda", True), \
                mock.patch.object(jittor, "has_npu", False, create=True), \
                mock.patch.object(jittor, "has_acl", False, create=True):
            self.assertIsNone(torch.accelerator.current_accelerator(check_available=True))
            self.assertEqual(torch.accelerator.current_accelerator(check_available=False),
                             torch.device("cuda"))

        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(torch.accelerator.current_accelerator(check_available=True),
                             torch.device("cuda"))
            self.assertEqual(torch.accelerator.current_accelerator(check_available=False),
                             torch.device("cuda"))

    @mock.patch.object(jittor.compiler, "has_acl", 1)
    @mock.patch.object(torch.cuda, "is_available", return_value=True)
    def test_acl_discovery_does_not_report_the_cuda_alias(self, _alias):
        with mock.patch.object(torch.npu, "is_available", return_value=True):
            self.assertTrue(torch.accelerator.is_available())
            self.assertEqual(torch.accelerator.current_accelerator(), torch.device("npu"))
            self.assertEqual(torch._utils._get_available_device_type(), "npu")
            self.assertIs(torch.get_device_module(), torch.npu)
            self.assertIs(torch.get_device_module("cuda"), torch.cuda)
        with mock.patch.object(torch.npu, "is_available", return_value=False):
            self.assertFalse(torch.accelerator.is_available())
            self.assertIsNone(torch.accelerator.current_accelerator(check_available=True))
            self.assertEqual(torch.accelerator.current_accelerator(), torch.device("npu"))

    def test_get_device_module_tracks_availability_and_explicit_override(self):
        with mock.patch.object(torch.accelerator, "current_accelerator",
                               side_effect=[torch.device("cuda"), None]) as current:
            assert torch.get_device_module() is torch.cuda
            assert torch.get_device_module("cpu") is torch.cpu
            assert torch.get_device_module() is torch.cpu
            assert current.call_args_list == [mock.call(check_available=True)] * 2


if __name__ == "__main__":
    unittest.main()
