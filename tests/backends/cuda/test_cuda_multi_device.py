# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Placement: one process, every visible CUDA device.

Every Var carries ``device_id``, the device it lives on or will be computed
on.  ``jt.set_device(i)`` / ``jt.flags.device_id`` pick the device new Vars go
to -- in place, no process restart.  An op runs where its inputs are, and
mixing two devices in one op is refused at graph-construction time, as torch
refuses it.

Reading ``x.device_id`` only says what jittor *believes*.
``_pointer_device`` below asks the CUDA driver where the bytes actually are,
which is the claim these tests have to make: the second device is really in
use, not merely recorded.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy

from _helpers import capability as _test_capability
import ctypes
import unittest

import numpy as np

import jittor as jt


def _device_count():
    return int(_test_capability.device_count('cuda', backend=jt))


# CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, from cuda.h. The driver API is used
# rather than the runtime's cudaPointerGetAttributes because that struct's
# layout changed between CUDA versions while cuPointerGetAttribute's signature
# has not, and libcuda.so.1 ships with the driver, so it is there whenever a
# GPU is. Get the number right: 15 is IS_GPU_DIRECT_RDMA_CAPABLE, which
# answers 0 for every pointer and so reports every tensor on device 0.
_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9
_libcuda = None


def _pointer_device(ptr):
    """The device index the driver says ``ptr`` is allocated on, or None.

    ``ptr`` must be a device pointer (``Var.device_raw_ptr``). Returns None
    when the driver library cannot be loaded or the query fails, so a test can
    say so instead of silently passing.
    """
    global _libcuda
    if _libcuda is None:
        try:
            _libcuda = ctypes.CDLL("libcuda.so.1")
        except OSError:
            _libcuda = False
    if _libcuda is False:
        return None
    value = ctypes.c_int(-1)
    res = _libcuda.cuPointerGetAttribute(
        ctypes.byref(value), _CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        ctypes.c_void_p(ptr))
    if res != 0:
        return None
    return value.value


@_test_preserve_policy(jt, 'use_cuda')
class _DeviceCase(unittest.TestCase):
    #: How many visible CUDA devices this class needs. Checked in
    #: ``setUpClass``, not in a module-level ``skipIf``: asking the backend how
    #: many devices there are during *collection* makes collection itself fail
    #: on a machine without CUDA, and these files have to be collectable
    #: everywhere and skipped where the hardware is missing
    #: (tests/structure/test_pytest_contract.py).
    min_devices = 1

    @classmethod
    def setUpClass(cls):
        if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
            raise unittest.SkipTest("this machine has no CUDA build")
        if _device_count() < cls.min_devices:
            raise unittest.SkipTest(
                "this machine has %d visible CUDA device(s), the test needs %d"
                % (_device_count(), cls.min_devices))

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._saved = (jt.introspection.policy.runtime.use_cuda, jt.current_device())
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))
        jt.set_device(0)

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all(True)
            if self._saved[1] >= 0:
                jt.set_device(self._saved[1])
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=self._saved[0]))


class TestCurrentDevice(_DeviceCase):
    def test_current_device_is_the_flag(self):
        self.assertEqual(jt.current_device(), 0)
        self.assertEqual(jt.introspection.policy.runtime.device_id, 0)

    def test_new_vars_take_the_current_device(self):
        x = jt.array(np.ones(4, "float32"))
        self.assertEqual(x.device_id, 0)
        self.assertEqual((x + 1).device_id, 0)

    def test_invalid_device_is_rejected(self):
        with self.assertRaises(Exception):
            jt.set_device(_device_count() + 5)
        # ... and the current device is unchanged, not left half-switched.
        self.assertEqual(jt.current_device(), 0)

    def test_set_device_does_not_restart_the_process(self):
        # The old setter re-exec'd the interpreter with CUDA_VISIBLE_DEVICES
        # rewritten, so everything built before the switch was gone. Nothing
        # may be lost across a switch now.
        marker = jt.array(np.array([42.0], "float32"))
        marker.sync()
        jt.set_device(0)
        self.assertEqual(float(marker.numpy()[0]), 42.0)


class TestSecondDevice(_DeviceCase):
    min_devices = 2

    def test_data_really_lands_on_the_second_device(self):
        with jt.flag_scope(device_id=1):
            x = jt.array(np.ones(1024, "float32"))
            x.sync()
            self.assertEqual(x.device_id, 1)
            where = _pointer_device(x.device_raw_ptr)
        self.assertIsNotNone(where, "cuPointerGetAttribute unavailable")
        self.assertEqual(where, 1)
        y = jt.array(np.ones(1024, "float32"))
        y.sync()
        self.assertEqual(_pointer_device(y.device_raw_ptr), 0)

    def test_compute_runs_on_the_second_device(self):
        a = np.arange(12, dtype="float32").reshape(3, 4)
        with jt.flag_scope(device_id=1):
            x = jt.array(a)
            y = (x * 2 + 1).sum(1)
            self.assertEqual(y.device_id, 1)
            y.sync()
            self.assertEqual(_pointer_device(y.device_raw_ptr), 1)
            got = y.numpy()
        np.testing.assert_allclose(got, (a * 2 + 1).sum(1))
        # the scope gave the caller's device back
        self.assertEqual(jt.current_device(), 0)

    def test_scope_restores_the_current_device(self):
        with jt.flag_scope(device_id=1):
            self.assertEqual(jt.current_device(), 1)
        self.assertEqual(jt.current_device(), 0)
        self.assertEqual(jt.introspection.policy.runtime.device_id, 0)

    def test_pending_scalar_follows_its_operand(self):
        # The 3 and the 1 are built while device 0 is current, but they are
        # pending one-element sources with no data anywhere -- torch's CPU
        # scalars. They follow x rather than making this an error.
        with jt.flag_scope(device_id=1):
            x = jt.ones((5,), "float32")
        y = x * 3 + 1
        self.assertEqual(y.device_id, 1)
        np.testing.assert_array_equal(y.numpy(), np.full(5, 4.0))

    def test_a_placed_pending_tensor_is_not_retargeted(self):
        # This is the case the scalar exemption must NOT cover, and it is why
        # pendingness alone is not the rule: `big` was deliberately placed on
        # device 0 and merely has not been executed yet. Letting it follow
        # whatever it meets would move a user's data to another device without
        # a word, where torch raises.
        big = jt.array(np.ones(1000, "float32"))
        self.assertEqual(big.device_id, 0)
        with jt.flag_scope(device_id=1):
            other = jt.array(np.ones(1000, "float32"))
        with self.assertRaises(Exception):
            (big + other).sync()

    def test_a_pending_broadcast_constant_does_follow(self):
        # The documented edge of the rule. jt.zeros(n) / jt.ones(n) are
        # `unary(0).broadcast(n)`: a one-element constant with the _is_scalar
        # flag carried through the broadcast, holding no data anywhere until
        # it runs. So it follows its operand exactly as the `3` in `x * 3`
        # does, even though the caller named it. Nothing is lost: a constant
        # produced on the other device is bit-identical, and every path that
        # actually carries data (jt.array of more than one element, or any
        # value already computed) is refused by the two tests above.
        with jt.flag_scope(device_id=1):
            x = jt.array(np.ones(1000, "float32"))
        z = jt.zeros((1000,), "float32")
        self.assertEqual(z.device_id, 0)
        both = z + x
        self.assertEqual(both.device_id, 1)
        np.testing.assert_array_equal(both.numpy(), np.ones(1000, "float32"))

    def test_a_one_element_tensor_is_not_a_scalar(self):
        # Element count alone would exempt this; it is a real user tensor
        # placed on device 0 and must be refused just like the 1000-element
        # one above.
        one = jt.array(np.ones(1, "float32"))
        one.sync()
        with jt.flag_scope(device_id=1):
            other = jt.array(np.ones(1, "float32"))
            other.sync()
        with self.assertRaises(Exception):
            (one + other).sync()

    def test_mixed_devices_are_refused_with_torch_s_message(self):
        x = jt.array(np.ones(4, "float32"))
        x.sync()
        with jt.flag_scope(device_id=1):
            y = jt.array(np.ones(4, "float32"))
            y.sync()
        with self.assertRaises(Exception) as caught:
            (x + y).sync()
        self.assertIn("same CUDA device", str(caught.exception))

    def test_backward_stays_on_the_forward_s_device(self):
        # jt.grad builds new ops; they have to follow the same rule, or a
        # forward that was checked would be followed by a silently mixed
        # backward.
        rng = np.random.RandomState(3)
        w = rng.randn(32, 16).astype("float32")
        x = rng.randn(8, 32).astype("float32")
        with jt.flag_scope(device_id=1):
            wv = jt.array(w)
            xv = jt.array(x)
            loss = (jt.matmul(xv, wv) ** 2).sum()
            self.assertEqual(loss.device_id, 1)
            gw = jt.grad(loss, wv)
            self.assertEqual(gw.device_id, 1)
            gw.sync()
            self.assertEqual(_pointer_device(gw.device_raw_ptr), 1)
            got = gw.numpy()
        np.testing.assert_allclose(got, 2 * x.T @ (x @ w), rtol=1e-3, atol=1e-3)

    def test_backward_of_a_mixed_graph_is_refused_too(self):
        a = jt.array(np.ones((4, 4), "float32"))
        a.sync()
        with jt.flag_scope(device_id=1):
            b = jt.array(np.ones((4, 4), "float32"))
            b.sync()
        with self.assertRaises(Exception):
            jt.grad((a * b).sum(), a).sync()

    def test_cudnn_and_cublas_have_a_handle_per_device(self):
        # A cuDNN/cuBLAS handle only works on the device it was created on, so
        # this is what catches a missing handle swap.
        rng = np.random.RandomState(2)
        x = rng.randn(2, 3, 8, 8).astype("float32")
        w = rng.randn(4, 3, 3, 3).astype("float32")
        with jt.flag_scope(device_id=1):
            y = jt.nn.conv2d(jt.array(x), jt.array(w), None, 1, 1)
            self.assertEqual(y.device_id, 1)
            got_conv = y.numpy()
            m = jt.matmul(jt.array(x.reshape(6, 64)), jt.array(x.reshape(6, 64)).transpose())
            got_mm = m.numpy()
        with jt.flag_scope(use_cuda=0):
            ref_conv = jt.nn.conv2d(jt.array(x), jt.array(w), None, 1, 1).numpy()
        np.testing.assert_allclose(got_conv, ref_conv, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(
            got_mm, x.reshape(6, 64) @ x.reshape(6, 64).T, rtol=1e-3, atol=1e-3)

    def test_curand_has_a_generator_per_device(self):
        with jt.flag_scope(device_id=1):
            r = jt.rand(4096)
            self.assertEqual(r.device_id, 1)
            r.sync()
            self.assertEqual(_pointer_device(r.device_raw_ptr), 1)
            v = r.numpy()
        self.assertTrue(0.0 <= v.min() and v.max() <= 1.0)
        self.assertTrue(0.4 < v.mean() < 0.6, v.mean())

    def test_an_explicit_copy_is_never_retargeted(self):
        """`.cuda(N)` names a device; a pending scalar exemption may not undo it.

        `jt.ones(n)` is `unary(1).broadcast(n)` and carries `_is_scalar`
        through the broadcast, and `device_copy` used to carry that flag onto
        its *output* too. So the result of an explicit `.cuda(2)` was still a
        movable pending scalar, and `Op::propagate_device` retargeted it --
        and the whole pending chain behind it -- onto the other operand's
        device. Measured before the fix:

            a = jt.ones(3).cuda(1); b = jt.ones(3).cuda(2)   # neither synced
            (a + b).sync()      -> ran on cuda:1, and b.device read "cuda:1"

        The same expression with both operands synced raised, so whether the
        device you asked for was honoured depended on whether you happened to
        sync. `.cpu()` lost the same way:
        `jt.ones(3).cpu() + jt.ones(3).cuda(2)` put everything on cuda:0.
        """
        a = jt.ones((3,), "float32").cuda(1)
        b = jt.ones((3,), "float32").cuda(0)
        self.assertEqual(a.device_id, 1)
        self.assertEqual(b.device_id, 0)
        with self.assertRaises(Exception) as caught:
            (a + b).sync()
        self.assertIn("same CUDA device", str(caught.exception))
        # ...and neither operand was moved by the attempt.
        self.assertEqual(a.device_id, 1)
        self.assertEqual(b.device_id, 0)
        a.sync()
        self.assertEqual(_pointer_device(a.device_raw_ptr), 1)

    def test_an_implicit_tensor_is_refused_next_to_an_explicitly_placed_one(self):
        # A DLPack import carries an explicit placement. An implicitly placed
        # tensor on another card used to pass the explicit-placement check
        # unnoticed, and the kernel on the import's card then read the other
        # card's pointer; a Python number is still moved.
        with jt.flag_scope(device_id=1):
            source = jt.array(np.arange(6, dtype="float32"))
            source.sync()
        imported = jt.from_dlpack(source)
        self.assertEqual(imported.device_id, 1)
        local = jt.array(np.ones(6, "float32"))
        local.sync()
        with self.assertRaises(Exception) as caught:
            imported + local
        self.assertIn("same CUDA device", str(caught.exception))
        self.assertEqual(local.device_id, 0)
        shifted = imported * 3 + 1
        self.assertEqual(shifted.device_id, 1)
        np.testing.assert_array_equal(shifted.numpy(), np.arange(6) * 3 + 1)

    def test_a_gradient_lands_on_its_target_s_device(self):
        # The seed `make_number(1, loss)` and every gradient grown from it
        # used to be made on the current device: an x on cuda:0 differentiated
        # under cuda:1 got its gradient on cuda:1, where torch keeps it on
        # cuda:0. Both directions, a native and a DLPack (explicitly placed)
        # target, and a constant-zero gradient.
        chains = {
            "x": lambda x: x,
            "sum": lambda x: x.sum(),
            "sum real": lambda x: x.real.sum(),
            "sum real clone": lambda x: x.clone().real.sum(),
            "pow 1": lambda x: (x ** (1 + 0j)).real.sum(),
            "times 0": lambda x: (x * 0).real.sum(),
        }
        for target, ambient in ((0, 1), (1, 0)):
            for origin in ("native", "dlpack"):
                for name, chain in chains.items():
                    with self.subTest(target=target, ambient=ambient, origin=origin, chain=name):
                        dtype = "float64" if name in ("x", "sum") else "complex128"
                        shape = () if name == "x" else (3,)
                        with jt.flag_scope(device_id=target):
                            x = jt.array(np.full(shape, 1.5), dtype=dtype)
                            x.sync()
                            if origin == "dlpack":
                                x = jt.from_dlpack(x)
                        with jt.flag_scope(device_id=ambient):
                            g = jt.grad(chain(x), x)
                            g.sync()
                            self.assertEqual(jt.current_device(), ambient)
                        self.assertEqual(g.device_id, target)
                        self.assertEqual(_pointer_device(g.device_raw_ptr), target)
                        expected = 0.0 if name == "times 0" else 1.0
                        np.testing.assert_array_equal(g.numpy(), np.full(shape, expected))

    def test_a_pending_host_copy_is_not_retargeted_either(self):
        host = jt.ones((3,), "float32").cpu()
        other = jt.ones((3,), "float32").cuda(1)
        with self.assertRaises(Exception):
            (host + other).sync()

    def test_dtype_promotion_still_crosses_an_explicit_copy(self):
        # `_is_scalar` is kept on the copy's output for promotion; only its
        # use as a *movable* pending scalar was removed. `x.cuda(1) * 2` must
        # still promote exactly as `x * 2` does.
        half = jt.ones((3,), "float16").cuda(1)
        self.assertEqual(str((half * 2).dtype), "float16")
        self.assertEqual(str((jt.ones((3,), "float16") * 2).dtype), "float16")

    def test_a_pending_copy_to_the_host_reports_the_host(self):
        """`x.cpu()` says "cpu" before it is materialized, not its old device.

        A Var with no allocation yet has no residency to report, so `device`
        answers with where it will land. For a host copy that destination is
        already decided, but `device_id` cannot say so -- it deliberately
        keeps the source device so the Var can go back there. Reading
        `device_id` alone made a fresh `x.cuda(3).cpu()` report `cuda:3` right
        up to the sync that put it in host memory.
        """
        source = jt.ones((4,), "float32").cuda(3)
        source.sync()
        host = source.cpu()
        self.assertEqual(host.location(), "none")
        self.assertEqual(host.device, "cpu")
        # device_id still names the device it came from, as documented.
        self.assertEqual(host.device_id, 3)
        host.sync()
        self.assertEqual(host.location(), "cpu")
        self.assertEqual(host.device, "cpu")
        np.testing.assert_array_equal(host.numpy(), np.ones(4, "float32"))

    def test_to_another_var_takes_its_device_before_it_is_materialized(self):
        """`x.to(other)` copies `other`'s device even when `other` is pending.

        The device was read from `other.location()` alone, which is `"none"`
        until the Var is executed -- so `jt.ones(2).to(jt.ones(2).cuda(7))`
        dropped the device entirely and the result stayed on the ambient one.
        """
        second = _device_count() - 1
        reference = jt.ones((2,), "float32").cuda(second)
        self.assertEqual(reference.location(), "none")
        moved = jt.ones((2,), "float32").to(reference)
        self.assertEqual(moved.device_id, second)
        moved.sync()
        self.assertEqual(_pointer_device(moved.device_raw_ptr), second)
        # and the host direction, which was dropped the same way
        host_reference = jt.ones((2,), "float32").cpu()
        self.assertEqual(host_reference.location(), "none")
        self.assertEqual(jt.ones((2,), "float32").to(host_reference).device, "cpu")

    def test_memory_is_accounted_per_device(self):
        """`device_memory_used(N)` is device N's, not the process total.

        `MemInfo.total_cuda_used` sums every device's pool, so it cannot
        answer "how much is on device N" -- the torch facade's
        `memory_allocated(0)` reported the 256 MiB that was on cuda:1.
        """
        megabyte = 1024 * 1024
        before_zero = jt.core.device_memory_used(0)
        before_one = jt.core.device_memory_used(1)
        block = jt.ones((64, 1024, 1024), "float32").cuda(1)   # 256 MiB
        block.sync()
        grew_one = jt.core.device_memory_used(1) - before_one
        grew_zero = jt.core.device_memory_used(0) - before_zero
        self.assertGreater(grew_one, 200 * megabyte)
        self.assertLess(grew_zero, 200 * megabyte)
        self.assertGreaterEqual(jt.core.device_memory_reserved(1),
                                jt.core.device_memory_used(1))
        del block
        jt.sync_all(True)

    def test_optimizer_state_follows_its_parameter_s_device(self):
        """State buffers are allocated on the parameter, and realigned on a move.

        `jt.zeros(p.shape, p.dtype)` allocates on the *ambient* device, so an
        optimizer built for a model that is not on it put its momentum buffer
        on the wrong card and died in the fused kernel on the first step with
        "Expected all tensor inputs on the same backend and device". The same
        thing happened to an optimizer that was built first and whose model
        then moved -- which is the ordinary `opt = SGD(...); model.cuda(1)`
        order. torch avoids it by creating state lazily at the first step.
        """
        with jt.flag_scope(device_id=1):
            layer = jt.nn.Linear(4, 2)
            layer.weight.sync()
        self.assertEqual(layer.weight.device_id, 1)
        # built while device 0 is current, for parameters on device 1
        optimizer = jt.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9)
        for group in optimizer.param_groups:
            for buffer in group["values"]:
                self.assertEqual(buffer.device_id, 1)
        with jt.flag_scope(device_id=1):
            x = jt.array(np.ones((3, 4), "float32"))
            optimizer.step((layer(x) ** 2).sum())
        self.assertEqual(layer.weight.device_id, 1)

        # ...and the other order: state built on device 0, parameters moved
        # to device 1 afterwards.
        moved = jt.nn.Linear(4, 2)
        moved.weight.sync()
        self.assertEqual(moved.weight.device_id, 0)
        later = jt.optim.SGD(moved.parameters(), lr=0.1, momentum=0.9)
        held = later.param_groups[0]["values"][0]
        moved.cuda(1)
        self.assertEqual(moved.weight.device_id, 1)
        with jt.flag_scope(device_id=1):
            x = jt.array(np.ones((3, 4), "float32"))
            later.step((moved(x) ** 2).sum())
        self.assertEqual(moved.weight.device_id, 1)
        for group in later.param_groups:
            for buffer in group["values"]:
                self.assertEqual(buffer.device_id, 1)
        # the realignment keeps the buffer object, which the algorithms' own
        # in-place kernels and `optimizer.state[p]` both rely on
        self.assertIs(later.param_groups[0]["values"][0], held)
        self.assertTrue(bool(np.isfinite(moved.weight.numpy()).all()))

    def test_every_native_device_spelling_this_layer_accepts(self):
        """What `.cuda`/`.to` take natively, and what they refuse.

        Native jittor does not have to copy torch's spelling, but it does have
        to be one coherent set. These are the accepted forms and the refusals;
        `docs/notes/device-placement.md` states the same table.
        """
        x = jt.ones((3,), "float32")
        x.sync()
        self.assertEqual(x.cuda(1).device, "cuda:1")
        self.assertEqual(x.cuda("cuda:2").device, "cuda:2")
        self.assertEqual(x.to("cuda:1").device, "cuda:1")
        self.assertEqual(x.to(device="cuda:1").device, "cuda:1")
        self.assertEqual(x.to("cuda:1", "float16").dtype, "float16")
        self.assertEqual(x.to("cuda:1", "float16").device, "cuda:1")
        self.assertEqual(x.cuda(1).cpu().device, "cpu")
        # A bare "cuda" is *this Var's own* device natively -- "make sure it
        # is on its accelerator" -- not the current one. The torch facade
        # resolves the same spelling to the current device, which is what
        # torch does; the two rules live side by side in one process because
        # a native Var and a torch.Tensor are different types. Both are in
        # docs/notes/device-placement.md.
        on_two = x.cuda(2)
        on_two.sync()
        jt.set_device(1)
        try:
            self.assertEqual(on_two.to("cuda").device, "cuda:2")
            self.assertEqual(on_two.cuda().device, "cuda:2")
            self.assertIs(on_two.cuda(), on_two)
        finally:
            jt.set_device(0)
        # ...and the refusals, each of which used to be, or could be, a silent
        # misplacement instead.
        with self.assertRaises(TypeError):
            x.to(1)                       # torch raises on a bare int here too
        with self.assertRaises(TypeError):
            x.to("cuda1")                 # a typo is not a dtype
        with self.assertRaises(RuntimeError):
            x.cuda(-1)
        with self.assertRaises(RuntimeError):
            x.cuda(_device_count() + 5)

    def test_both_devices_in_one_run(self):
        # Two independent graphs in one sync: the executor has to switch per
        # op and wait on both devices at the end, not only on the current one.
        a = np.random.RandomState(4).randn(128, 128).astype("float32")
        x0 = jt.array(a)
        y0 = jt.matmul(x0, x0)
        with jt.flag_scope(device_id=1):
            x1 = jt.array(a)
            y1 = jt.matmul(x1, x1)
        jt.sync([y0, y1], device_sync=True)
        np.testing.assert_allclose(y0.numpy(), y1.numpy(), rtol=1e-4, atol=1e-3)
        self.assertEqual(y0.device_id, 0)
        self.assertEqual(y1.device_id, 1)


    @staticmethod
    def _launch_delay_overwrite(var_x, val_f32, clocks, stream_handle=0):
        jt.code(
            (1,),
            "int32",
            [var_x],
            cuda_header="""
#include "runtime/cuda_streams.h"
__global__ static void jt_peer_copy_delay_overwrite(
        float* ptr, int n, float val, unsigned long long clocks) {
    if (threadIdx.x == 0) {
        unsigned long long start = clock64();
        while (clock64() - start < clocks) {}
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) ptr[i] = val;
}
""",
            cuda_src="""
    uint64_t raw_h = (uint64_t(uint32_t(data["s_hi"])) << 32) | uint64_t(uint32_t(data["s_lo"]));
    cudaStream_t s = raw_h
        ? reinterpret_cast<cudaStream_t>(raw_h)
        : reinterpret_cast<cudaStream_t>(
              backend_stream({BackendId::Cuda, current_device()}, BackendStreamKind::Compute).handle);
    jt_peer_copy_delay_overwrite<<<1, 256, 0, s>>>(
        const_cast<float*>(in0_p), (int)in0->num, float(data["val"]),
        static_cast<unsigned long long>(data["clocks"]));
""",
            data={
                "s_lo": float(int(stream_handle) & 0xFFFFFFFF),
                "s_hi": float((int(stream_handle) >> 32) & 0xFFFFFFFF),
                "val": float(val_f32),
                "clocks": float(int(clocks)),
            },
        ).sync(device_sync=False)

    @staticmethod
    def _peer_copy_gpu0_to_gpu1(src_ptr_int, dst1, ordered):
        # Directly exercise CUDA driver `copy(..., ordered)` across devices
        # without reading `src.device_raw_ptr` (which calls device_sync).
        jt.code(
            (1,),
            "int32",
            [dst1],
            cuda_header="""
#include "runtime/backend.h"
""",
            cuda_src="""
    void* src_ptr = reinterpret_cast<void*>(
        (uint64_t(uint32_t(data["src_hi"])) << 32) | uint64_t(uint32_t(data["src_lo"])));
    backend_copy(const_cast<float*>(in0_p), {BackendId::Cuda, 1},
                 src_ptr, {BackendId::Cuda, 0}, in0->size, bool(data["ordered"] != 0.0));
""",
            data={
                "src_lo": float(int(src_ptr_int) & 0xFFFFFFFF),
                "src_hi": float((int(src_ptr_int) >> 32) & 0xFFFFFFFF),
                "ordered": 1.0 if ordered else 0.0,
            },
        ).sync(device_sync=False)

    def test_ordered_peer_copy_waits_for_prior_destination_compute(self):
        """Ordered peer copy must wait on target compute before overwriting destination."""
        src0 = jt.full((1024,), 7.0, "float32")
        src0.sync(device_sync=True)
        src0_ptr = int(src0.device_raw_ptr)

        # Warm peer enablement, Copy stream creation, device_copy, and helpers
        # outside the timed window.
        warm_peer = src0.cuda(1)
        warm_peer.sync(device_sync=True)
        with jt.flag_scope(device_id=1):
            warm1 = jt.zeros((1024,), "float32")
            warm1.sync(device_sync=True)
            self._launch_delay_overwrite(warm1, 3.0, 1000)
            self._peer_copy_gpu0_to_gpu1(src0_ptr, warm1, ordered=True)
            jt.sync_all(True)

        # 1. Direct preallocated-destination ordered peer copy (allocator-independent):
        #    GPU 1 has a pending delayed write 0->3 to dst1; ordered peer copy of 7
        #    must execute strictly after the delayed write so dst1 ends at 7, not 3.
        with self.subTest(mode="direct_preallocated"):
            with jt.flag_scope(device_id=1):
                dst1 = jt.zeros((1024,), "float32")
                dst1.sync(device_sync=True)
                self._launch_delay_overwrite(dst1, 3.0, 450000000)
                self.assertFalse(jt.core._cuda_user_stream_query(1, 0))
                self._peer_copy_gpu0_to_gpu1(src0_ptr, dst1, ordered=True)
            jt.sync_all(True)
            np.testing.assert_array_equal(dst1.numpy(), np.full(1024, 7.0, dtype="float32"))

        # 2. SFRL fast-bin storage reuse via high-level `src0.cuda(1)`.
        with self.subTest(mode="sfrl_reuse"):
            with jt.flag_scope(device_id=1):
                tmp1 = jt.zeros((1024,), "float32")
                tmp1.sync(device_sync=True)
                tmp1_ptr = int(tmp1.device_raw_ptr)
                self._launch_delay_overwrite(tmp1, 3.0, 450000000)
                self.assertFalse(jt.core._cuda_user_stream_query(1, 0))
                del tmp1
            y1 = src0.cuda(1)
            y1.sync(device_sync=False)
            if not jt.flags.use_cuda_managed_allocator:
                self.assertEqual(int(y1.device_raw_ptr), tmp1_ptr)
            jt.sync_all(True)
            np.testing.assert_array_equal(y1.numpy(), np.full(1024, 7.0, dtype="float32"))

    def test_unordered_peer_copy_waits_for_source_compute(self):
        """Unordered cross-device copy must wait on source compute before reading."""
        with jt.flag_scope(device_id=0):
            warm0 = jt.zeros((1024,), "float32")
            warm0.sync(device_sync=True)
            self._launch_delay_overwrite(warm0, 9.0, 1000)
            warm_ptr = int(warm0.device_raw_ptr)
        with jt.flag_scope(device_id=1):
            warm_dst1 = jt.zeros((1024,), "float32")
            warm_dst1.sync(device_sync=True)
            self._peer_copy_gpu0_to_gpu1(warm_ptr, warm_dst1, ordered=False)
            jt.sync_all(True)

        # Test both default PTDS and an active owned user stream on source GPU 0.
        for use_user_stream in (False, True):
            with self.subTest(use_user_stream=use_user_stream):
                with jt.flag_scope(device_id=0):
                    x0 = jt.full((1024,), 7.0, "float32")
                    x0.sync(device_sync=True)
                    # Pre-cache pointer BEFORE delayed launch so copying never
                    # triggers an implicit device_sync via VarHolder::device_raw_ptr.
                    src_ptr = int(x0.device_raw_ptr)
                with jt.flag_scope(device_id=1):
                    dst1 = jt.zeros((1024,), "float32")
                    dst1.sync(device_sync=True)

                previous = jt.core._cuda_user_stream_get_current(0)
                s0 = jt.core._cuda_user_stream_create(0) if use_user_stream else 0
                try:
                    jt.core._cuda_user_stream_set_current(0, 0)
                    with jt.flag_scope(device_id=0):
                        self._launch_delay_overwrite(x0, 9.0, 450000000, stream_handle=s0)
                        self.assertFalse(jt.core._cuda_user_stream_query(0, s0))
                    jt.core._cuda_user_stream_set_current(0, s0)
                    with jt.flag_scope(device_id=1):
                        self._peer_copy_gpu0_to_gpu1(src_ptr, dst1, ordered=False)
                finally:
                    jt.core._cuda_user_stream_set_current(0, previous)
                    if s0:
                        try:
                            jt.core._cuda_user_stream_synchronize(0, s0)
                        finally:
                            jt.core._cuda_user_stream_destroy(0, s0)
                jt.sync_all(True)
                self.assertEqual(_pointer_device(dst1.device_raw_ptr), 1)
                np.testing.assert_array_equal(
                    dst1.numpy(), np.full(1024, 9.0, dtype="float32"))

    def test_unordered_peer_copy_rejects_stream_capture(self):
        """Unordered cross-device copy must fail closed if source or destination is capturing."""
        rt = ctypes.CDLL(None)
        rt.cudaSetDevice.argtypes = [ctypes.c_int]
        rt.cudaSetDevice.restype = ctypes.c_int
        rt.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        rt.cudaStreamBeginCapture.restype = ctypes.c_int
        rt.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        rt.cudaStreamEndCapture.restype = ctypes.c_int
        rt.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
        rt.cudaGraphDestroy.restype = ctypes.c_int

        with jt.flag_scope(device_id=0):
            x0 = jt.full((256,), 5.0, "float32")
            x0.sync(device_sync=True)
            src_ptr = int(x0.device_raw_ptr)
        with jt.flag_scope(device_id=1):
            dst1 = jt.zeros((256,), "float32")
            dst1.sync(device_sync=True)
            # Warm the helper kernel before starting any capture.
            self._peer_copy_gpu0_to_gpu1(src_ptr, dst1, ordered=False)
            jt.sync_all(True)

        for capture_dev in (0, 1):
            with self.subTest(capture_device=capture_dev):
                side = "source" if capture_dev == 0 else "destination"
                previous = jt.core._cuda_user_stream_get_current(capture_dev)
                s = jt.core._cuda_user_stream_create(capture_dev)
                graph = ctypes.c_void_p()
                capturing = False
                try:
                    self.assertEqual(rt.cudaSetDevice(capture_dev), 0)
                    # cudaStreamCaptureModeRelaxed = 2
                    self.assertEqual(rt.cudaStreamBeginCapture(ctypes.c_void_p(s), 2), 0)
                    capturing = True
                    jt.core._cuda_user_stream_set_current(capture_dev, s)
                    with jt.flag_scope(device_id=1):
                        with self.assertRaisesRegex(
                            Exception,
                            rf"Unordered cross-device CUDA copy.*{side}.*capturing",
                        ):
                            self._peer_copy_gpu0_to_gpu1(src_ptr, dst1, ordered=False)
                    self.assertEqual(rt.cudaSetDevice(capture_dev), 0)
                    end_rc = rt.cudaStreamEndCapture(ctypes.c_void_p(s), ctypes.byref(graph))
                    capturing = False
                    # Guard must reject cleanly without poisoning the capture.
                    self.assertEqual(end_rc, 0)
                    self.assertTrue(bool(graph.value))
                finally:
                    jt.core._cuda_user_stream_set_current(capture_dev, previous)
                    try:
                        if capturing:
                            rt.cudaSetDevice(capture_dev)
                            rt.cudaStreamEndCapture(ctypes.c_void_p(s), ctypes.byref(graph))
                        if graph.value:
                            rt.cudaGraphDestroy(graph)
                    finally:
                        jt.core._cuda_user_stream_destroy(capture_dev, s)
                        jt.set_device(0)


class TestFetchDeviceSync(_DeviceCase):
    min_devices = 2

    def _check_finished_fetch(self, mixed):
        before = int(jt.core.backend_fallback_count())
        with jt.flag_scope(backend_fallback="error"):
            jt.set_device(1)
            expected = np.arange(1 << 22, dtype="float32")
            value = jt.array(expected).cuda(1)
            host = jt.array(np.array([7, 9], dtype="int64")).cpu()
            values = [value, host]
            expected_values = [expected, np.array([7, 9], dtype="int64")]
            if mixed:
                on_zero = jt.array(np.array([3., 5.], dtype="float32")).cuda(0)
                values.append(on_zero)
                expected_values.append(np.array([3., 5.], dtype="float32"))
            for tensor in values:
                tensor.sync()
            jt.sync_all(True)
            self.assertEqual(_pointer_device(value.device_raw_ptr), 1)
            self.assertEqual(jt.current_device(), 1)
            fetched = []
            def capture(*arrays):
                fetched.append([np.array(array, copy=True) for array in arrays])
            # Finished sources let fetch submit before sync_all builds its
            # next (possibly empty) plan. Its copy stream belongs to device 0.
            jt.fetch(*values, capture)
            jt.sync_all(True)
            self.assertEqual(len(fetched), 1)
            self.assertEqual(jt.current_device(), 1)
            for actual, reference in zip(fetched[0], expected_values):
                np.testing.assert_array_equal(actual, reference)
            self.assertEqual(_pointer_device(value.device_raw_ptr), 1)
            if mixed:
                self.assertEqual(_pointer_device(on_zero.device_raw_ptr), 0)
        self.assertEqual(int(jt.core.backend_fallback_count()), before)

    def test_finished_nondefault_source_callback_completes_on_sync(self):
        self._check_finished_fetch(False)

    def test_mixed_device_sources_complete_in_one_callback(self):
        self._check_finished_fetch(True)


if __name__ == "__main__":
    unittest.main()
