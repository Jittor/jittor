# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Native Var device-method contracts that do not need accelerator hardware."""

from _helpers import capability as _test_capability

import unittest

import numpy as np

import jittor as jt


class TestVarToSignature(unittest.TestCase):

    def test_device_and_dtype_keywords_are_order_independent(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.array([1.25, 2.5], dtype="float32"))
            device_first = x.to(device="cpu", dtype=jt.float16)
            dtype_first = x.to(dtype=jt.float16, device="cpu")
            jt.sync([device_first, dtype_first])

        self.assertEqual(str(device_first.dtype), "float16")
        self.assertEqual(str(dtype_first.dtype), "float16")
        self.assertEqual(device_first.location(), "cpu")
        self.assertEqual(dtype_first.location(), "cpu")

    def test_unavailable_npu_is_not_silently_cuda(self):
        if _test_capability.check_accelerator('acl', backend=jt).enabled:
            self.skipTest("this check is for a build without the ACL backend")
        with jt.flag_scope(use_cuda=0):
            x = jt.ones((2,))
            with self.assertRaisesRegex(RuntimeError, "NPU backend is unavailable"):
                x.npu(2)
            with self.assertRaisesRegex(RuntimeError, "NPU backend is unavailable"):
                x.to(device="npu:2", dtype=jt.float16)
            with self.assertRaisesRegex(RuntimeError, "NPU backend is unavailable"):
                jt.nn.Linear(2, 2).npu(2)

    def test_to_rejects_non_dtype_nanostring_and_operator_names(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.array([4.0, 9.0], dtype="float32"))
            for bad in ("sqrt", jt.sqrt, jt.NanoString("sqrt"), "add"):
                with self.assertRaises(TypeError):
                    x.to(dtype=bad)
                with self.assertRaises(TypeError):
                    x.to(bad)
            with self.assertRaises(TypeError):
                jt.nn.Linear(2, 2).to(dtype="sqrt")

    def test_to_positional_overloads_and_duplicate_flag_rejection(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.array([1.25, 2.5], dtype="float32"))
            y_none_dtype = x.to(None, "float16")
            y_dtype_device = x.to("float16", "cpu")
            y_device_none = x.to("cpu", None)
            y_none = x.to(None)
            jt.sync([y_none_dtype, y_dtype_device, y_device_none, y_none])
            self.assertEqual(str(y_none_dtype.dtype), "float16")
            self.assertEqual(str(y_dtype_device.dtype), "float16")
            self.assertEqual(y_dtype_device.device, "cpu")
            self.assertEqual(y_device_none.device, "cpu")
            self.assertEqual(str(y_none.dtype), "float32")
            with self.assertRaises(TypeError):
                x.to("cpu", True, False, copy=True)
            with self.assertRaises(TypeError):
                x.to("cpu", True, non_blocking=False)

    def test_rejected_accelerator_kind_does_not_mutate_use_cuda(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.ones((2,))
            with self.assertRaises(RuntimeError):
                x.cuda("cpu")
            self.assertEqual(jt.flags.use_cuda, 0)
            with self.assertRaises(RuntimeError):
                x.cuda("npu:0")
            self.assertEqual(jt.flags.use_cuda, 0)
            with self.assertRaises(RuntimeError):
                x.npu("cuda:0")
            self.assertEqual(jt.flags.use_cuda, 0)
            with self.assertRaises(RuntimeError):
                jt.nn.Linear(2, 2).cuda("cpu")
            self.assertEqual(jt.flags.use_cuda, 0)

    def test_native_cpu_stamps_explicit_cpu_placement(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.array([1.0, 2.0], dtype="float32"))
            x.sync()
            c = x.cpu()
            self.assertEqual(c.placement_backend, 0)
            self.assertEqual(c.device, "cpu")
            self.assertIs(c.cpu(), c)


class _MixedOwnedModule(jt.Module):
    def __init__(self, view_buffer):
        self.weight = jt.array(np.array([1.0, 2.0], dtype="float32"))
        self.register_buffer("scale", jt.array(np.array([0.5, 1.5], dtype="float32")))
        self.register_buffer("steps", jt.array(np.array([3, 4], dtype="int64"), dtype="int64"))
        self.register_buffer("phase", jt.array(np.array([1 + 2j], dtype="complex64")))
        self.register_buffer("sliced", view_buffer)

    def execute(self, x):
        return x * self.weight * self.scale


class TestNativeModuleCpuAndTo(unittest.TestCase):

    def test_module_cpu_and_to_preserve_identity_and_dtype_policy(self):
        with jt.flag_scope(use_cuda=0):
            base = jt.array(np.array([1.0, 1.0001], dtype="float32"))
            base.sync()
            module = _MixedOwnedModule(base[1:])
            weight_ref = module.weight
            scale_ref = module.scale
            steps_ref = module.steps
            sliced_ref = module.sliced

            # Direct cast of a registered view (without prior module.cpu())
            # must detach the buffer without writing rounded values into base.
            self.assertIs(module.to(dtype="float16"), module)
            jt.sync([module.weight, module.scale, module.steps, module.sliced, module.phase, base])
            self.assertIs(module.weight, weight_ref)
            self.assertIs(module.scale, scale_ref)
            self.assertIs(module.steps, steps_ref)
            self.assertIs(module.sliced, sliced_ref)
            self.assertEqual(str(module.weight.dtype), "float16")
            self.assertEqual(str(module.scale.dtype), "float16")
            self.assertEqual(str(module.steps.dtype), "int64")
            self.assertEqual(str(module.sliced.dtype), "float16")
            self.assertEqual(str(module.phase.dtype), "float16")
            self.assertEqual(str(base.dtype), "float32")
            np.testing.assert_allclose(base.numpy(), np.array([1.0, 1.0001], dtype="float32"), rtol=0, atol=0)

            self.assertIs(module.cpu(), module)
            self.assertIs(module.weight, weight_ref)
            self.assertEqual(module.weight.placement_backend, 0)
            self.assertEqual(module.scale.placement_backend, 0)

            # Complex <-> real conversions apply uniformly across floating and complex buffers.
            complex_mod = jt.Module()
            complex_mod.register_buffer("phase", jt.array(np.array([1.5 + 2.0j], dtype="complex64")))
            complex_mod.to(dtype="complex128")
            self.assertEqual(str(complex_mod.phase.dtype), "complex128")
            complex_mod.to(dtype="float32")
            self.assertEqual(str(complex_mod.phase.dtype), "float32")
            np.testing.assert_allclose(complex_mod.phase.numpy(), np.array([1.5], dtype="float32"))

            # Integer/bool target dtypes are rejected on Module.to.
            with self.assertRaises(TypeError):
                module.to(dtype="int32")
            with self.assertRaises(TypeError):
                jt.nn.Linear(2, 2).to(dtype="int32")


if __name__ == "__main__":
    unittest.main()
