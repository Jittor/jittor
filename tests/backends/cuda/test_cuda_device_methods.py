# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Native ``Var``/``Module`` device methods on two real CUDA devices."""

from _helpers import capability as _test_capability

import ctypes
import unittest

import numpy as np

import jittor as jt


_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9
_libcuda = None


def _device_count():
    return int(_test_capability.device_count('cuda', backend=jt))


def _pointer_device(var):
    global _libcuda
    if _libcuda is None:
        try:
            _libcuda = ctypes.CDLL("libcuda.so.1")
        except OSError:
            _libcuda = False
    if _libcuda is False:
        return None
    device = ctypes.c_int(-1)
    result = _libcuda.cuPointerGetAttribute(
        ctypes.byref(device), _CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        ctypes.c_void_p(var.device_raw_ptr))
    return device.value if result == 0 else None


class _TwoDeviceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _test_capability.check_accelerator('cuda', backend=jt).enabled or _device_count() < 2:
            raise unittest.SkipTest("two CUDA devices are required")

    def setUp(self):
        self._scope = jt.flag_scope(use_cuda=1, device_id=0)
        self._scope.__enter__()

    def tearDown(self):
        jt.sync_all(True)
        self._scope.__exit__(None, None, None)


class TestVarDeviceMethods(_TwoDeviceCase):

    def test_to_applies_device_and_dtype_in_either_keyword_order(self):
        x = jt.array(np.arange(8, dtype="float32"))
        x.sync()
        device_first = x.to(device="cuda:1", dtype=jt.float16)
        dtype_first = x.to(dtype=jt.float16, device="cuda:1")
        device_first.sync()
        dtype_first.sync()

        for value in (device_first, dtype_first):
            self.assertEqual(str(value.dtype), "float16")
            self.assertEqual(value.device_id, 1)
            self.assertEqual(_pointer_device(value), 1)
            np.testing.assert_array_equal(
                value.numpy(), np.arange(8, dtype="float16"))

    def test_cuda_index_moves_to_the_requested_device(self):
        x = jt.arange(8).float32()
        x.sync()
        moved = x.cuda(1)
        moved.sync()
        self.assertEqual(_pointer_device(x), 0)
        self.assertEqual(moved.device_id, 1)
        self.assertEqual(_pointer_device(moved), 1)

    def test_cpu_returns_host_resident_copy(self):
        x = jt.arange(8).float32()
        x.sync()
        host = x.cpu()
        host_via_to = x.to("cpu")
        host.sync()
        host_via_to.sync()
        self.assertIsNot(host, x)
        self.assertEqual(x.location(), "device")
        self.assertEqual(host.location(), "cpu")
        self.assertEqual(host_via_to.location(), "cpu")
        np.testing.assert_array_equal(host.numpy(), np.arange(8, dtype="float32"))

        # Host residency and accelerator ownership are separate. The host copy
        # remembers device 0; cuda(0) must still upload it instead of treating
        # the matching device_id as proof that it is already in device memory.
        round_trip = host.cuda(0)
        round_trip.sync()
        self.assertEqual(host.location(), "cpu")
        self.assertEqual(_pointer_device(round_trip), 0)


class _WithBuffer(jt.Module):
    def __init__(self):
        self.weight = jt.ones((4,))
        self.register_buffer("scale", jt.ones((4,)) * 2)

    def execute(self, x):
        return x * self.weight * self.scale


class TestModuleDeviceMethods(_TwoDeviceCase):

    def test_cuda_index_moves_parameters_and_buffers_in_place(self):
        module = _WithBuffer()
        weight = module.weight
        scale = module.scale
        jt.sync([weight, scale], device_sync=True)

        returned = module.cuda(1)
        jt.sync([module.weight, module.scale], device_sync=True)

        self.assertIs(returned, module)
        self.assertIs(module.weight, weight)
        self.assertIs(module.scale, scale)
        self.assertEqual(_pointer_device(module.weight), 1)
        self.assertEqual(_pointer_device(module.scale), 1)
        with jt.flag_scope(device_id=1):
            output = module(jt.ones((4,)))
            output.sync()
        self.assertEqual(_pointer_device(output), 1)
        np.testing.assert_array_equal(output.numpy(), np.full(4, 2.0, "float32"))

    def test_native_module_cpu_stays_on_host_under_use_cuda(self):
        module = _WithBuffer()
        module.weight = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype="float32"))
        module.cpu()
        y = module.weight + 1
        y.sync()
        self.assertEqual(module.weight.placement_backend, 0)
        self.assertEqual(module.weight.location(), "cpu")
        self.assertEqual(y.placement_backend, 0)
        self.assertEqual(y.location(), "cpu")
        np.testing.assert_array_equal(y.numpy(), np.array([2.0, 3.0, 4.0, 5.0], dtype="float32"))

    def test_native_module_to_moves_and_casts_in_place_across_devices(self):
        module = _WithBuffer()
        weight_ref = module.weight
        scale_ref = module.scale
        module.to("cuda:1", "float16")
        jt.sync([module.weight, module.scale], device_sync=True)
        self.assertIs(module.weight, weight_ref)
        self.assertIs(module.scale, scale_ref)
        self.assertEqual(str(module.weight.dtype), "float16")
        self.assertEqual(_pointer_device(module.weight), 1)
        self.assertEqual(_pointer_device(module.scale), 1)

        module.to("cpu")
        jt.sync([module.weight, module.scale], device_sync=True)
        self.assertEqual(module.weight.location(), "cpu")
        self.assertEqual(module.weight.placement_backend, 0)
        self.assertEqual(module.scale.location(), "cpu")

    def test_module_cross_device_view_buffer_detaches_from_base(self):
        base = jt.array(np.array([1.0, 2.0, 3.0], dtype="float32")).cuda(0)
        base.sync()
        module = jt.Module()
        module.register_buffer("view_buf", base[1:])
        buf_ref = module.view_buf

        module.cuda(1)
        jt.sync([module.view_buf, base], device_sync=True)
        self.assertIs(module.view_buf, buf_ref)
        self.assertEqual(_pointer_device(module.view_buf), 1)
        self.assertEqual(_pointer_device(base), 0)
        np.testing.assert_array_equal(module.view_buf.numpy(), np.array([2.0, 3.0], dtype="float32"))
        np.testing.assert_array_equal(base.numpy(), np.array([1.0, 2.0, 3.0], dtype="float32"))


class TestExplicitPlacementInvariants(_TwoDeviceCase):

    def test_explicit_cuda_move_works_under_use_cuda_zero_without_flipping_flag(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.array([1.0, 2.0], dtype="float32"))
            moved_raw = x.to_device(0)
            moved_cuda = x.cuda(1)
            jt.sync([moved_raw, moved_cuda], device_sync=True)
            self.assertEqual(jt.flags.use_cuda, 0)
            self.assertEqual(moved_raw.location(), "device")
            self.assertEqual(_pointer_device(moved_raw), 0)
            self.assertEqual(moved_cuda.location(), "device")
            self.assertEqual(_pointer_device(moved_cuda), 1)
            with self.assertRaises(RuntimeError):
                x.cuda("cpu")
            self.assertEqual(jt.flags.use_cuda, 0)

    def test_cast_preserves_published_placement_against_scalar_retarget(self):
        a = jt.ones((2,), "float32").cuda(1)
        b = jt.ones((2,), "float16").cuda(0)
        with self.assertRaises(RuntimeError):
            _ = b + a.float16()
        self.assertEqual(a.device_id, 1)
        self.assertEqual(a.device, "cuda:1")

    def test_construction_scope_conflict_with_input_does_not_split_metadata(self):
        x = jt.array(np.array([1.0, 2.0], dtype="float32"))
        token = jt.core._set_construction_placement(1, 1)
        try:
            with self.assertRaises(RuntimeError):
                _ = jt.ops.unary(x, "float16")
        finally:
            jt.core._restore_construction_placement(token)

        # An unsynced constant that retargets to the construction scope must
        # carry consistent device_id and dispatch_context metadata.
        c = jt.ones((2,), "float32")
        token = jt.core._set_construction_placement(1, 1)
        try:
            y = jt.ops.unary(c, "float16")
        finally:
            jt.core._restore_construction_placement(token)
        self.assertEqual(y.device_id, 1)
        self.assertEqual(jt.core.dispatch_context([y]), ("cuda", 1))
        y.sync()
        self.assertEqual(_pointer_device(y), 1)

    def test_device_raw_ptr_returns_device_storage_under_use_cuda_zero(self):
        x = jt.ones((4,), "float32").cuda(1)
        x.sync()
        x.migrate_to_cpu()
        self.assertEqual(x.location(), "cpu")
        self.assertEqual(x.device, "cuda:1")
        with jt.flag_scope(use_cuda=0):
            ptr = x.device_raw_ptr
            self.assertNotEqual(ptr, 0)
            self.assertEqual(x.location(), "device")
            self.assertEqual(_pointer_device(x), 1)
            ref_copy = jt.ones((4,), "float32").to(x)
            self.assertEqual(ref_copy.device, "cuda:1")

    def test_dispatch_context_matches_graph_rejection_on_mixed_placement(self):
        a = jt.ones((2,), "float32").cuda(1)
        b = jt.array(np.array([1.0, 2.0], dtype="float32"))
        with self.assertRaises(RuntimeError):
            jt.core.dispatch_context([a, b])
        with self.assertRaises(RuntimeError):
            jt.ops.binary(a, b, "add")

        b.sync()
        c = jt.ones((2,), "float32").cpu()
        with self.assertRaises(RuntimeError):
            jt.core.dispatch_context([c, b])
        with self.assertRaises(RuntimeError):
            jt.ops.binary(c, b, "add")

    def test_batched_slice_grad_uses_differentiated_tensor_placement(self):
        x_gpu1 = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")).cuda(1)
        x_gpu1.start_grad()
        g_gpu1 = jt.grad(x_gpu1[0] + x_gpu1[1] + x_gpu1[2] + x_gpu1[3], x_gpu1)
        g_gpu1.sync()
        self.assertEqual(_pointer_device(g_gpu1), 1)
        np.testing.assert_array_equal(g_gpu1.numpy(), np.ones(4, dtype="float32"))

        x_cpu = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")).cpu()
        x_cpu.start_grad()
        g_cpu = jt.grad(x_cpu[0] + x_cpu[1] + x_cpu[2] + x_cpu[3], x_cpu)
        g_cpu.sync()
        self.assertEqual(g_cpu.location(), "cpu")
        self.assertEqual(g_cpu.placement_backend, 0)
        np.testing.assert_array_equal(g_cpu.numpy(), np.ones(4, dtype="float32"))

    def test_second_device_sync_waits_for_explicit_cuda_root_under_use_cuda_zero(self):
        with jt.flag_scope(use_cuda=0):
            a = jt.ones((512, 512), "float32").cuda(1)
            b = jt.ones((512, 512), "float32").cuda(1)
            y = jt.matmul(a, b)
            y.sync(False, False)
            y.sync(True, False)
            self.assertEqual(_pointer_device(y), 1)
            np.testing.assert_allclose(y.numpy()[0, 0], 512.0, rtol=1e-4, atol=1e-4)

    def test_execution_error_on_other_device_restores_current_device(self):
        jt.set_device(0)
        x = jt.ones((4,), "float32").cuda(1)
        x.sync()
        with jt.flag_scope(backend_fallback="error"):
            y = jt.code(
                x.shape, x.dtype, [x],
                cpu_src="""
                    @alias(x, in0)
                    @alias(y, out)
                    for (int i = 0; i < in0_shape0; ++i) @y(i) = @x(i) + 1;
                """,
            )
            with self.assertRaises(RuntimeError):
                y.sync()
        self.assertEqual(jt.current_device(), 0)

    def test_adam_and_adamw_realign_accumulated_grads_and_moments_across_moves(self):
        for opt_cls in (jt.optim.Adam, jt.optim.AdamW):
            module = _WithBuffer()
            opt = opt_cls(module.parameters(), lr=0.1)

            # Step 1: accumulate grad on card 0, move to card 1, step.
            x0 = jt.ones((4,), "float32")
            opt.backward((module(x0) ** 2).sum())
            module.cuda(1)
            opt.step()
            module.weight.sync()
            self.assertEqual(_pointer_device(module.weight), 1)

            # Step 2: accumulate grad on card 1, move to card 0, accumulate again, step.
            with jt.flag_scope(device_id=1):
                opt.backward((module(jt.ones((4,), "float32")) ** 2).sum())
            module.cuda(0)
            opt.backward((module(jt.ones((4,), "float32")) ** 2).sum())
            opt.step()
            module.weight.sync()
            self.assertEqual(_pointer_device(module.weight), 0)

            # Step 3: accumulate grad on card 0, move to CPU, step under use_cuda=1.
            opt.backward((module(jt.ones((4,), "float32")) ** 2).sum())
            module.cpu()
            opt.step()
            module.weight.sync()
            self.assertEqual(module.weight.location(), "cpu")
            self.assertEqual(module.weight.placement_backend, 0)


if __name__ == "__main__":
    unittest.main()
