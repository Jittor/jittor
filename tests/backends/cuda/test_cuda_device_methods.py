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
        # Same-card .cuda(0) on a materialized implicit CUDA tensor must stamp
        # explicit CUDA placement so subsequent ops stay on CUDA under use_cuda=0.
        implicit_gpu0 = jt.array(np.array([3.0, 4.0], dtype="float32"))
        implicit_gpu0.sync()
        with jt.flag_scope(use_cuda=0):
            pinned = implicit_gpu0.cuda(0)
            out = pinned + 1
            out.sync()
            self.assertGreater(pinned.placement_backend, 0)
            self.assertEqual(out.location(), "device")
            self.assertEqual(_pointer_device(out), 0)
            np.testing.assert_array_equal(out.numpy(), np.array([4.0, 5.0], dtype="float32"))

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
            with self.assertRaises(RuntimeError):
                jt.Module().cuda(99)
            with self.assertRaises(RuntimeError):
                jt.Module().to("cuda:99")
            self.assertEqual(jt.flags.use_cuda, 0)

    def test_shared_lazy_constant_and_atomic_rejection_preserve_consumers(self):
        with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
            a0 = jt.array(np.array([1.0, 2.0], dtype="float32")).cuda(0)
            a1 = jt.array(np.array([3.0, 4.0], dtype="float32")).cuda(1)
            c = jt.ones((2,), "float32").stop_fuse()
            y0 = a0 + c
            with self.assertRaises(RuntimeError):
                _ = a1 + c
            c.sync()
            y0.sync()
            self.assertEqual(_pointer_device(c), 0)
            self.assertEqual(_pointer_device(y0), 0)
            np.testing.assert_array_equal(y0.numpy(), np.array([2.0, 3.0], dtype="float32"))

            # Multi-input rejection must be atomic: earlier pending constant is untouched.
            fresh_c = jt.ones((2,), "float32")
            non_scalar_0 = jt.array(np.array([5.0, 6.0], dtype="float32"))
            with self.assertRaises(RuntimeError):
                _ = jt.code(
                    a1.shape, a1.dtype, [a1, fresh_c, non_scalar_0],
                    cuda_src="""
                        @alias(a, in0) @alias(b, in1) @alias(c, in2) @alias(y, out)
                        for (int i = 0; i < in0_shape0; ++i) @y(i) = @a(i) + @b(i) + @c(i);
                    """,
                )
            self.assertEqual(fresh_c.device_id, 0)
            self.assertEqual(fresh_c.placement_backend, -1)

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
            # Test .to(x) BEFORE reading device_raw_ptr (while x is still host-parked).
            ref_copy = jt.ones((4,), "float32").to(x)
            self.assertEqual(ref_copy.device, "cuda:1")
            self.assertEqual(x.location(), "cpu")
            ptr = x.device_raw_ptr
            self.assertNotEqual(ptr, 0)
            self.assertEqual(x.location(), "device")
            self.assertEqual(_pointer_device(x), 1)

        # Implicit native CUDA tensor parked via migrate_to_cpu() under use_cuda=1
        # still reports logical CUDA placement for .to(other) and DeviceCopyOp::grad.
        native = jt.array(np.array([2.0, 3.0, 4.0, 5.0], dtype="float32"))
        native.start_grad()
        native.sync()
        native.migrate_to_cpu()
        self.assertEqual(native.location(), "cpu")
        self.assertEqual(native.device, "cuda:0")
        self.assertEqual(jt.ones((4,), "float32").to(native).device, "cuda:0")
        grad_native = jt.grad(native.cuda(1).sqr().sum(), native)
        grad_native.sync()
        self.assertEqual(_pointer_device(grad_native), 0)
        np.testing.assert_allclose(grad_native.numpy(), np.array([4.0, 6.0, 8.0, 10.0], dtype="float32"))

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

        # Implicit 0-D CPU scalar under use_cuda=0 matches dispatch_context and
        # binary op construction via differentiable scalar copy.
        with jt.flag_scope(use_cuda=0):
            s = jt.array(2.0)
            s.sync()
            self.assertEqual(jt.core.dispatch_context([a, s]), ("cuda", 1))
            added = jt.ops.binary(a, s, "add")
            added.sync()
            self.assertEqual(_pointer_device(added), 1)
            np.testing.assert_array_equal(added.numpy(), np.array([3.0, 3.0], dtype="float32"))

    def test_batched_slice_grad_uses_differentiated_tensor_placement(self):
        for host_alloc in (1, 0):
            with jt.flag_scope(use_cuda=1, use_cuda_host_allocator=host_alloc, batch_slice_grads=4):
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

    def test_second_device_sync_and_sync_all_wait_for_explicit_cuda_under_use_cuda_zero(self):
        import glob, os
        libcudart = None
        for candidate in ("libcudart.so.12", "libcudart.so"):
            try:
                libcudart = ctypes.CDLL(candidate)
                break
            except OSError:
                pass
        if libcudart is None:
            try:
                import nvidia.cuda_runtime as _cr
                for base in getattr(_cr, "__path__", ()):
                    for path in glob.glob(os.path.join(base, "lib", "libcudart.so*")):
                        libcudart = ctypes.CDLL(path)
                        break
                    if libcudart is not None:
                        break
            except Exception:
                pass
        if libcudart is None:
            libcudart = ctypes.CDLL(None)
        libcudart.cudaSetDevice.argtypes = [ctypes.c_int]
        libcudart.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        libcudart.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libcudart.cudaEventQuery.argtypes = [ctypes.c_void_p]
        libcudart.cudaEventDestroy.argtypes = [ctypes.c_void_p]

        with jt.flag_scope(use_cuda=0):
            a = jt.ones((1024, 1024), "float32").cuda(1)
            b = jt.ones((1024, 1024), "float32").cuda(1)
            jt.sync([a, b], device_sync=True)

            # Case 1: second y.sync(True, False) waits on card 1 (verified via CUDA event query).
            y = jt.matmul(a, b)
            y.sync(False, False)
            ev1 = ctypes.c_void_p()
            self.assertEqual(libcudart.cudaSetDevice(1), 0)
            self.assertEqual(libcudart.cudaEventCreate(ctypes.byref(ev1)), 0)
            self.assertEqual(libcudart.cudaEventRecord(ev1, None), 0)
            self.assertEqual(libcudart.cudaSetDevice(0), 0)
            y.sync(True, False)
            self.assertEqual(libcudart.cudaEventQuery(ev1), 0)
            libcudart.cudaEventDestroy(ev1)
            np.testing.assert_allclose(y.numpy()[0, 0], 1024.0, rtol=1e-4, atol=1e-4)

            # Case 2: jt.sync_all(True) waits on card 1 even after the Python holder is dropped.
            z = jt.matmul(a, b)
            z.sync(False, False)
            ev2 = ctypes.c_void_p()
            self.assertEqual(libcudart.cudaSetDevice(1), 0)
            self.assertEqual(libcudart.cudaEventCreate(ctypes.byref(ev2)), 0)
            self.assertEqual(libcudart.cudaEventRecord(ev2, None), 0)
            self.assertEqual(libcudart.cudaSetDevice(0), 0)
            del z
            jt.sync_all(True)
            self.assertEqual(libcudart.cudaEventQuery(ev2), 0)
            libcudart.cudaEventDestroy(ev2)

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
            # Reference module stays on card 0 for exact numerical comparison.
            ref_mod = _WithBuffer()
            ref_opt = opt_cls(ref_mod.parameters(), lr=0.1)
            module = _WithBuffer()
            opt = opt_cls(module.parameters(), lr=0.1)

            # Step 1: accumulate grad on card 0, move to card 1, step.
            x0 = jt.ones((4,), "float32")
            ref_opt.backward((ref_mod(x0) ** 2).sum())
            ref_opt.step()
            opt.backward((module(x0) ** 2).sum())
            module.cuda(1)
            opt.step()
            jt.sync([module.weight, ref_mod.weight], device_sync=True)
            self.assertEqual(_pointer_device(module.weight), 1)
            np.testing.assert_allclose(module.weight.numpy(), ref_mod.weight.numpy(), rtol=1e-5, atol=1e-5)

            # Step 2: accumulate grad on card 1, move to card 0, accumulate again, step.
            ref_opt.backward((ref_mod(jt.ones((4,), "float32")) ** 2).sum())
            ref_opt.backward((ref_mod(jt.ones((4,), "float32")) ** 2).sum())
            ref_opt.step()
            with jt.flag_scope(device_id=1):
                opt.backward((module(jt.ones((4,), "float32")) ** 2).sum())
            module.cuda(0)
            opt.backward((module(jt.ones((4,), "float32")) ** 2).sum())
            opt.step()
            jt.sync([module.weight, ref_mod.weight], device_sync=True)
            self.assertEqual(_pointer_device(module.weight), 0)
            np.testing.assert_allclose(module.weight.numpy(), ref_mod.weight.numpy(), rtol=1e-5, atol=1e-5)

            # Step 3: park moment on host via migrate_to_cpu(), move module to CPU, step under use_cuda=1.
            ref_opt.backward((ref_mod(jt.ones((4,), "float32")) ** 2).sum())
            ref_opt.step()
            opt.backward((module(jt.ones((4,), "float32")) ** 2).sum())
            opt.param_groups[0]["m"][0].sync()
            opt.param_groups[0]["m"][0].migrate_to_cpu()
            module.cpu()
            opt.step()
            jt.sync([module.weight, ref_mod.weight], device_sync=True)
            self.assertEqual(module.weight.location(), "cpu")
            self.assertEqual(module.weight.placement_backend, 0)
            np.testing.assert_allclose(module.weight.numpy(), ref_mod.weight.numpy(), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
