# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""The fused CUDA SGD must answer exactly what the portable update answers.

One kernel launch for the whole parameter list instead of two elementwise ops
and a holder rebind each. That is only worth having if every option
combination agrees with the update it replaces, and if everything it cannot
serve falls back instead of failing.
"""

from _helpers import capability as _test_capability
import itertools
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

import jittor as jt
from jittor import nn


def _model(seed=0):
    jt.set_global_seed(seed)
    return nn.Sequential(nn.Linear(6, 5), nn.Relu(), nn.Linear(5, 4))


# `check_accelerator(...).enabled`, not `machine_has_accelerator`: the
# question a gate asks is whether CUDA is usable in *this build*, not
# whether the machine has a card. The helper's own docstring says so --
# it is "the question to ask before reporting that something is
# unverifiable here". A CPU-only build on a GPU box answered yes, the
# class ran, and `jt.flags.use_cuda = 1` raised `No CUDA found`. It also
# keeps the loud path: a CUDA build that FAILED still asserts rather
# than skipping (see tests/_helpers/capability.py).
@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestFusedSgdCuda(unittest.TestCase):

    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1
        self.x = jt.array(np.linspace(-1, 1, 18, dtype="float32").reshape(3, 6))

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def _trajectory(self, fused, **opts):
        model = _model()
        opt = nn.SGD(model.parameters(), lr=0.05, fused=fused, **opts)
        out = []
        for _ in range(4):
            opt.step((model(self.x) ** 2).mean())
            out.append([p.numpy().copy() for p in model.parameters()])
        return out

    def test_every_option_combination_matches_the_portable_update(self):
        for momentum, weight_decay, dampening, nesterov in itertools.product(
                (0.0, 0.9), (0.0, 0.01), (0.0, 0.1), (False, True)):
            if nesterov and (momentum == 0 or dampening != 0):
                continue          # torch forbids it and so does jittor
            opts = dict(momentum=momentum, weight_decay=weight_decay,
                        dampening=dampening, nesterov=nesterov)
            with self.subTest(**opts):
                want = self._trajectory(False, **opts)
                got = self._trajectory(True, **opts)
                for step, (a, b) in enumerate(zip(got, want)):
                    for u, v in zip(a, b):
                        np.testing.assert_allclose(
                            u, v, rtol=1e-5, atol=1e-6,
                            err_msg=f"step {step} with {opts}")

    @jt.flag_scope(cuda_kernel_math="strict")
    def test_maximize_rounds_like_portable_sgd(self):
        # Non-dyadic coefficients expose contraction and scalar-cast differences.
        rng = np.random.default_rng(7)
        for size, options in ((64, dict(dampening=.6)), (65, dict(nesterov=True))):
            initial = rng.standard_normal(size).astype("float32")
            params = [jt.array(initial.copy()) for _ in range(2)]
            opts = [nn.SGD([p], lr=.01, momentum=.9, weight_decay=.03,
                           maximize=True, fused=fused, **options)
                    for p, fused in zip(params, (False, True))]
            for _ in range(3):
                grad = jt.array(rng.standard_normal(size).astype("float32")).stop_grad()
                for opt in opts:
                    opt.param_groups[0]["grads"] = [grad]
                    opt.step()
                for left, right in (params, [o.param_groups[0]["values"][0] for o in opts]):
                    np.testing.assert_array_equal(jt.device_copy(left, -1).numpy(),
                                                  jt.device_copy(right, -1).numpy())

    def test_maximize_rejects_duplicate_and_overlapping_writes(self):
        def run(kind, fused):
            base = jt.array([1., 2., 3., 4.]).sync()
            if kind == "duplicate":
                params = [base, base]
            else:
                params = [base[:3].start_grad(), base[1:].start_grad()]
                if kind == "ready":
                    jt.sync(params)
            warning = self.assertWarnsRegex(UserWarning, "duplicate parameters")
            with warning if kind == "duplicate" else nullcontext():
                opt = nn.SGD(params, lr=.125, momentum=.5, maximize=True, fused=fused)
            grad = jt.array([.5] * params[0].numel()).stop_grad()
            opt.param_groups[0]["grads"] = [grad, grad]
            with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
                opt.step()
                launch.assert_not_called()
            return [jt.device_copy(p, -1).numpy().copy() for p in params]

        for kind in ("duplicate", "pending", "ready"):
            with self.subTest(kind=kind):
                np.testing.assert_array_equal(run(kind, True), run(kind, False))

    def test_maximize_tensor_rate_alias_across_blocks(self):
        # A block writing p[0] must not change the rate read by later blocks.
        ones = np.ones(4_194_304, dtype="float32")
        p = jt.array(ones).sync()
        rate = p[:1].sync()
        self.assertEqual(rate._mem_ptr_now, p._mem_ptr_now)
        opt = nn.SGD([p], lr=rate, maximize=True, fused=True)
        opt.param_groups[0]["grads"] = [jt.array(ones.copy()).stop_grad().sync()]
        with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
            opt.step()
            p.sync()
            launch.assert_not_called()
        self.assertEqual(p.location(), "device")
        self.assertEqual(np.count_nonzero(jt.device_copy(p, -1).numpy() != 2.), 0)

    def test_maximize_capture_tracks_tensor_rate_rebinding(self):
        p = jt.array([1., -1.])
        rate = jt.array([.125]).stop_grad().sync()
        opt = nn.SGD([p], lr=rate, maximize=True)

        def step(g):
            loss = (p * g).sum()
            opt.step(loss)
            return loss.detach().stop_grad()

        run = jt.capture_step(step)
        try:
            def advance(count):
                for _ in range(count):
                    run(jt.array([1., 2.]).stop_grad()).sync()

            advance(6)
            self.assertGreater(run.stats["replayed"], 0)
            captures = run.stats["captured"]
            original = rate.var_ptr
            rate._copy_into(jt.array([.25]).stop_grad())
            self.assertEqual(rate.var_ptr, original)
            advance(2)
            self.assertEqual(run.stats["captured"], captures)
            np.testing.assert_array_equal(jt.device_copy(p, -1).numpy(), [2.25, 1.5])

            rate.update(jt.array([.5]).stop_grad().sync())
            self.assertNotEqual(rate.var_ptr, original)
            advance(4)
            self.assertIsNone(run.refused)
            self.assertGreater(run.stats["captured"], captures)
            np.testing.assert_array_equal(jt.device_copy(p, -1).numpy(), [4.25, 5.5])
        finally:
            run.invalidate()

    def test_maximize_capture_replays_live_lr_and_guards_direction(self):
        p = jt.array([1., -1.])
        opt = nn.SGD([p], lr=.125, momentum=.5, maximize=True)
        group = opt.param_groups[0]

        def step(g):
            loss = (p * g).sum()
            opt.step(loss)
            return loss.detach().stop_grad()

        run = jt.capture_step(step)
        grad = np.array([.5, -.25], dtype="float32")
        expected = np.array([1., -1.], dtype="float32")
        velocity = np.zeros_like(expected)
        try:
            for lr in (.125, .125, .25, .0625, .125, .25):
                group["lr"] = lr
                run(jt.array(grad).stop_grad()).sync()
                velocity = .5 * velocity - grad
                expected -= lr * velocity
            self.assertIsNone(run.refused)
            self.assertEqual(run.stats["captured"], 1, run.stats)
            self.assertGreaterEqual(run.stats["replayed"], 4, run.stats)
            np.testing.assert_array_equal(jt.device_copy(p, -1).numpy(), expected)
            for maximize in (False, True, False, True):
                group["maximize"] = maximize
                for lr in (.25, .125, .0625):
                    group["lr"] = lr
                    run(jt.array(grad).stop_grad()).sync()
                    velocity = .5 * velocity + (-grad if maximize else grad)
                    expected -= lr * velocity
                np.testing.assert_array_equal(jt.device_copy(p, -1).numpy(), expected)
        finally:
            run.invalidate()

    def test_maximize_mixed_devices_bypass_dispatch(self):
        params = [jt.device_copy(jt.array([1.]), d).start_grad() for d in (-1, 0)]
        grads = [jt.device_copy(jt.array([.5]), d).stop_grad() for d in (-1, 0)]
        opt = nn.SGD(params, lr=.125, maximize=True, momentum=.5)
        opt.param_groups[0]["grads"] = grads
        with patch("jittor.optim.algorithms.sgd.select_kernel") as select:
            opt.step()
            select.assert_not_called()
        for p, location in zip(params, ("cpu", "device")):
            p.sync()
            self.assertEqual(p.location(), location)
            self.assertEqual(p.item(), 1.0625)

    def test_maximize_unsupported_dtypes_use_portable_rounding(self):
        for dtype, grad_dtype in (("float16", "float16"), ("bfloat16", "bfloat16"),
                                  ("float64", "float64"), ("float32", "float16")):
            with self.subTest(dtype=dtype, grad_dtype=grad_dtype):
                results = []
                for fused in (False, True):
                    p = jt.array([.123, -.456], dtype=dtype)
                    opt = nn.SGD([p], lr=.01, momentum=.9, weight_decay=.03,
                                 maximize=True, fused=fused, torch_math=True)
                    with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
                        for _ in range(3):
                            g = jt.array([.37, -.29], dtype=grad_dtype).stop_grad()
                            opt.param_groups[0]["grads"] = [g]
                            opt.step()
                        launch.assert_not_called()
                    p.sync()
                    self.assertEqual(p.location(), "device")
                    self.assertEqual(str(p.dtype), dtype)
                    values = [p, opt.param_groups[0]["values"][0]]
                    results.append([jt.device_copy(v.float32() if dtype == "bfloat16" else v,
                                                   -1).numpy().copy() for v in values])
                np.testing.assert_array_equal(*results)

    @jt.flag_scope(cuda_kernel_math="default")
    def test_maximize_default_math_pause_and_resume(self):
        p = jt.array([1., -2.])
        opt = nn.SGD([p], lr=.125, maximize=True)
        group = opt.param_groups[0]
        with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
            for momentum, expected, buffer in ((.5, 1.25, -2.), (0., 1.5, -2.), (.5, 1.875, -3.)):
                group.update(momentum=momentum, grads=[jt.array([2., 0.])])
                opt.step()
                np.testing.assert_array_equal(jt.device_copy(p, -1).numpy(), [expected, -2.])
                np.testing.assert_array_equal(jt.device_copy(group["values"][0], -1).numpy(),
                                              [buffer, 0.])
            self.assertEqual([c.args[8] for c in launch.call_args_list], [True] * 3)

    def test_maximize_special_values_and_non_dyadic_lr(self):
        results = []
        for fused in (False, True):
            p = jt.array([0., -0., 1., 1., 1., .7, .25, -.875])
            g = jt.array([-0., -0., np.inf, -np.inf, np.nan, .37, -.4, .57])
            opt = nn.SGD([p], lr=.123456789, maximize=True, fused=fused)
            opt.param_groups[0]["grads"] = [g]
            with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
                opt.step()
                self.assertEqual(launch.call_count, int(fused))
            results.append(jt.device_copy(p, -1).numpy().copy())
        np.testing.assert_array_equal(*results)
        np.testing.assert_array_equal(np.signbit(results[0][:2]), np.signbit(results[1][:2]))

    def test_a_dtype_it_cannot_serve_falls_back(self):
        model = nn.Linear(6, 5)
        model.weight.update(model.weight.float16())
        model.bias.update(model.bias.float16())
        opt = nn.SGD(model.parameters(), lr=0.05, fused=True)
        before = model.weight.numpy().copy()
        opt.step((model(self.x.float16()) ** 2).mean())
        self.assertFalse(np.array_equal(model.weight.numpy(), before))

    def test_it_is_off_when_asked(self):
        want = self._trajectory(False)
        got = self._trajectory(False)
        for a, b in zip(got, want):
            for u, v in zip(a, b):
                np.testing.assert_array_equal(u, v)

    def test_a_parameter_list_longer_than_one_chunk(self):
        # The argument table bounds a launch (`kTensors`, 48, in
        # src/ops/composite/fused_sgd_op.cc), so a long list is split; the
        # split must not change the answer.
        chunk = 48
        model = nn.Sequential(*[nn.Linear(4, 4) for _ in range(chunk // 2 + 4)])
        self.assertGreater(len(list(model.parameters())), chunk)
        x = jt.array(np.ones((2, 4), dtype="float32"))
        opt_f = nn.SGD(model.parameters(), lr=0.01, fused=True)
        start = [p.numpy().copy() for p in model.parameters()]
        loss = (model(x) ** 2).mean()
        grads = [g.numpy().copy() for g in jt.grad(loss, list(model.parameters()))]
        opt_f.step(loss)
        for p, s, g in zip(model.parameters(), start, grads):
            np.testing.assert_allclose(p.numpy(), s - 0.01 * g, rtol=1e-4, atol=1e-6)

    def test_a_restored_optimizer_does_not_share_state_with_its_source(self):
        # `load_state_dict` used to `clone()` the buffers, and a clone is a
        # view of the same storage: the kernel writes velocities in place, so
        # B, restored from A, and A then stepped each other's momentum.
        def loss(w):
            return ((w - 0.2) ** 2).sum()

        def reference(x, steps):
            buf = None
            for _ in range(steps):
                g = 2 * (x - 0.2)
                buf = g.copy() if buf is None else 0.8 * buf + g
                x = x - 0.06 * buf
            return x, buf

        a = jt.array(np.array([1.0, -0.5], "float32"))
        opt_a = nn.SGD([a], lr=0.06, momentum=0.8)
        for _ in range(2):
            opt_a.step(loss(a))
        b = jt.array(np.array([3.0, 2.0], "float32"))
        opt_b = nn.SGD([b], lr=0.06, momentum=0.8)
        opt_b.load_state_dict(opt_a.state_dict())
        for _ in range(2):
            opt_a.step(loss(a))
            opt_b.step(loss(b))

        _, buf_a = reference(np.array([1.0, -0.5]), 2)
        expect_a, _ = reference(np.array([1.0, -0.5]), 4)
        # B continues A's buffer from step 2 on its own parameter.
        x, buf = np.array([3.0, 2.0]), buf_a
        for _ in range(2):
            buf = 0.8 * buf + 2 * (x - 0.2)
            x = x - 0.06 * buf
        np.testing.assert_allclose(a.numpy(), expect_a, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(b.numpy(), x, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
