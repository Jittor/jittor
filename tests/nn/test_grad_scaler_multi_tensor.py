"""CUDA AMP must check the original values and mutate each gradient once."""
import unittest

import numpy as np

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks


class _Optimizer:
    def __init__(self, *groups):
        self.param_groups = [{"grads": list(gs)} for gs in groups]
        self.steps = 0

    def step(self):
        self.steps += 1

    def zero_grad(self):
        for group in self.param_groups:
            group["grads"].clear()


def _grad(values, dtype="float32"):
    data = np.asarray(values, np.float64 if dtype == "float64" else np.float32)
    return jt.array(data, dtype=dtype).stop_grad().sync()


class TestMultiTensorUnscale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        capability.require_accelerator("cuda")

    def setUp(self):
        self.enterContext(jt.flag_scope(use_cuda=1))
        self.enterContext(forbid_backend_fallbacks())

    def test_mixed_groups_and_late_nonfinite(self):
        for device in (False, True):
            for last in (4., np.inf, np.nan, 1e300):
                with self.subTest(device=device, last=last):
                    gs = [_grad([8., -4., 1.], d) for d in
                          ("float16", "bfloat16", "float32", "float64")]
                    gs += [_grad([2.]) for _ in range(124)]
                    tail = _grad([last], "float64")
                    opt = _Optimizer([None, gs[0], _grad([])], gs + [tail])
                    sc = jt.amp.GradScaler(init_scale=4., growth_interval=1)
                    if device:
                        sc._device_state(gs[0])
                    pointers = [g._mem_ptr_now for g in gs]
                    sc.unscale_(opt)
                    if device:
                        self.assertEqual(sc._found_inf_var.sync().location(), "device")
                    sc.step(opt)
                    sc.update()
                    jt.sync(gs, False, False)
                    self.assertEqual([g._mem_ptr_now for g in gs], pointers)
                    self.assertEqual(opt.steps, int(last == 4.))
                    self.assertEqual(sc.get_scale(), 8. if last == 4. else 2.)
                    for g in gs[:4]:
                        self.assertEqual(g.location(), "device")
                        np.testing.assert_array_equal(g.float32().numpy(), [2., -1., .25])
                    np.testing.assert_allclose(tail.numpy(), [last / 4.], rtol=1e-15)

    def test_reciprocal_and_check_before_overflow(self):
        for device in (False, True):
            for scale in (0., np.inf, np.nan, 2. ** 26, .25, 3., 1.e38):
                with self.subTest(device=device, scale=scale), np.errstate(all="ignore"):
                    values = np.array([0., 1024., 65504.], np.float32)
                    half = _grad(values, "float16")
                    single = _grad([1., 1.e38])
                    double = _grad([1.000000000123], "float64")
                    sc = jt.amp.GradScaler(init_scale=scale)
                    if device:
                        sc._device_state(half)
                    opt = _Optimizer([half, single, double])
                    sc.step(opt)
                    self.assertEqual(opt.steps, 1)
                    inv = np.float32(1. / np.float64(np.float32(scale) if device else scale))
                    np.testing.assert_array_equal(half.numpy(), (values * inv).astype(np.float16))
                    np.testing.assert_array_equal(single.numpy(), np.array([1., 1.e38], np.float32) * inv)
                    np.testing.assert_array_equal(double.numpy(), [1.000000000123 * float(inv)])

    def test_large_half_with_odd_tail_and_empty_group(self):
        values = np.arange(65537, dtype=np.float32) % 997 - 500.
        for n in (65536, 65537):
            grad = _grad(values[:n], "float16")
            sc = jt.amp.GradScaler(init_scale=3.)
            sc.unscale_(_Optimizer([], [grad]))
            self.assertFalse(sc._found_inf)
            self.assertEqual(grad.location(), "device")
            np.testing.assert_array_equal(
                grad.numpy(), (values[:n] * np.float32(1. / 3.)).astype(np.float16))

    def test_pending_reader_and_views(self):
        g = _grad([2., 4., 6.])
        before = g * 3
        jt.amp.GradScaler(init_scale=2.).unscale_(_Optimizer([g]))
        np.testing.assert_array_equal(before.numpy(), [6., 12., 18.])
        np.testing.assert_array_equal(g.numpy(), [1., 2., 3.])
        for view in (lambda x: x[1:], lambda x: x.transpose(1, 0)):
            base = _grad([[2., 4.], [6., 8.], [10., 12.]])
            grad = view(base)
            expected = grad.numpy().copy() / 2.
            jt.amp.GradScaler(init_scale=2.).unscale_(_Optimizer([grad]))
            np.testing.assert_array_equal(grad.numpy(), expected)

    def test_dlpack_aliases_use_portable_unscale(self):
        from jittor.amp.grad_scaler import _try_unscale

        for device_state in (False, True):
            with self.subTest(device_state=device_state):
                source = _grad([8., -16., 4.])
                # Each capsule creates an independent ForeignAllocator record.
                grads = [jt.from_dlpack(source, copy=False).stop_grad() for _ in range(2)]
                self.assertNotEqual(grads[0].var_ptr, grads[1].var_ptr)
                for g in grads:
                    self.assertEqual(g._mem_ptr_now, source._mem_ptr_now)
                sc = jt.amp.GradScaler(init_scale=4.)
                scale = sc._device_state(source)[0] if device_state else None
                self.assertIsNone(_try_unscale(grads, scale, .25, True))
                sc.unscale_(_Optimizer(grads))
                for g in grads:
                    np.testing.assert_array_equal(g.numpy(), [2., -4., 1.])
                np.testing.assert_array_equal(source.numpy(), [8., -16., 4.])

    def test_graph_flag_follows_noncurrent_device(self):
        from jittor.amp.grad_scaler import _try_unscale

        if capability.device_count("cuda", backend=jt) < 2:
            self.skipTest("requires two CUDA devices")
        caller = jt.current_device()
        target = (caller + 1) % 2
        with jt.flag_scope(device_id=target):
            scale = _grad([4.])
            grad = _grad([8., np.inf])
        self.assertEqual(jt.current_device(), caller)
        flag = _try_unscale([grad], scale, 0., True)
        self.assertIsNotNone(flag)
        self.assertEqual(jt.current_device(), caller)
        self.assertEqual(flag.device_id, target)
        self.assertEqual(grad.device_id, target)
        self.assertEqual(flag.item(), 1)
        np.testing.assert_array_equal(grad.numpy(), [2., np.inf])
        self.assertEqual(jt.current_device(), caller)

    def test_concurrent_holder_rebind(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from jittor.amp.grad_scaler import _try_unscale

        # Hold executor entry across a GIL-free device wait. The unscale
        # thread must acquire entry before borrowing the holder's current Var.
        def delay():
            return jt.code((1,), "int32", [], cuda_src=r"""
                __global__ static void amp_hold(int* out) {
                    const auto start = clock64();
                    unsigned long long elapsed;
                    do { elapsed = clock64() - start; } while (elapsed < 8000000ULL);
                    out[0] = int(elapsed);
                }
                amp_hold<<<1, 1>>>(out0_p);
            """)

        def contend(pending, waiting):
            waiting.set()
            pending.sync(True, False)

        def unscale(g, entering):
            entering.set()
            return _try_unscale([g], None, .5, True)

        delay().sync(True)
        self.assertEqual(_try_unscale([_grad([1.])], None, 1., True).item(), 0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(32):
                grad = _grad([np.inf])
                replacement = [_grad([16.])]
                waiting, entering = Event(), Event()
                wait = pool.submit(contend, delay().sync(False, False), waiting)
                self.assertTrue(waiting.wait(30))
                launch = pool.submit(unscale, grad, entering)
                self.assertTrue(entering.wait(30))
                grad.assign(replacement.pop())
                flag = launch.result(timeout=30)
                wait.result(timeout=30)
                self.assertIsNotNone(flag)
                # Either legal ordering is fine. Seeing the infinite original
                # means the finite replacement must remain untouched.
                self.assertEqual(grad.item(), 16. if flag.item() else 8.)

    def test_capture_reads_updated_scale_and_flag(self):
        sc = jt.amp.GradScaler(init_scale=2., growth_interval=1)
        sc._device_state(_grad([1.]))

        def body(x):
            grad = (x * 2.).stop_grad()
            sc.unscale_(_Optimizer([grad]))
            flag = sc._found_inf_var
            sc.update()
            return grad, flag

        run = jt.capture_step(body)
        for value, expected in [(8., 8.), (8., 4.), (8., 2.), (np.inf, np.inf), (8., 2.)]:
            g, flag = run(_grad([value]))
            self.assertEqual(g.item(), expected)
            self.assertEqual(bool(flag.item()), not np.isfinite(value))
        self.assertGreater(run.stats["replayed"], 0)
        self.assertGreater(run.stats["graph"], 0, run.graph_refused)
