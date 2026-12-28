"""The device-agnostic memory query must retain the driver's memory semantics."""
import unittest
from unittest import mock

import jittor
import torch
from jittor.compat.torch.installers.cuda import api


class TestAcceleratorMemoryInfo(unittest.TestCase):
    def test_driver_values_are_returned(self):
        with mock.patch.object(api, "_cuda_mem_get_info_fn", return_value=lambda: (4096, 8192)), \
                mock.patch.object(api, "current_device", return_value=0):
            self.assertEqual(torch.accelerator.get_memory_info(0), (4096, 8192))

    def test_driver_failure_is_not_hidden(self):
        def fail():
            raise RuntimeError("memory query failed")
        with mock.patch.object(api, "_cuda_mem_get_info_fn", return_value=fail), \
                mock.patch.object(api, "current_device", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "memory query failed"):
                torch.accelerator.get_memory_info(0)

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
