"""Regression tests for CPU FusedSgdOp parity and fallback behavior."""

import itertools
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np

import jittor as jt
from jittor import nn
from jittor._runtime.dispatch import override_kernel
from jittor.optim.algorithms import sgd as sgd_mod


def _model(seed=0):
    jt.set_global_seed(seed)
    return nn.Sequential(nn.Linear(6, 5), nn.Relu(), nn.Linear(5, 4))


class TestFusedSgdCpu(unittest.TestCase):
    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 0
        self.x = jt.array(np.linspace(-1, 1, 18, dtype="float32").reshape(3, 6))

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def _trajectory(self, fused, dtype="float32", **opts):
        model = _model()
        if dtype != "float32":
            for p in model.parameters():
                p.update(p.cast(dtype))
        opt = nn.SGD(model.parameters(), lr=0.05, fused=fused, **opts)
        x = self.x.cast(dtype)
        out = []
        for _ in range(4):
            opt.step((model(x) ** 2).mean())
            out.append([p.numpy().copy() for p in model.parameters()])
        return out

    def test_every_option_combination_matches_portable_update(self):
        for dtype in ("float32", "float64"):
            for momentum, weight_decay, dampening, nesterov in itertools.product(
                (0.0, 0.9), (0.0, 0.01), (0.0, 0.1), (False, True)
            ):
                if nesterov and (momentum == 0 or dampening != 0):
                    continue
                opts = dict(
                    momentum=momentum,
                    weight_decay=weight_decay,
                    dampening=dampening,
                    nesterov=nesterov,
                )
                with self.subTest(dtype=dtype, **opts):
                    want = self._trajectory(False, dtype=dtype, **opts)
                    got = self._trajectory(True, dtype=dtype, **opts)
                    for step, (a, b) in enumerate(zip(got, want)):
                        for u, v in zip(a, b):
                            np.testing.assert_allclose(
                                u,
                                v,
                                rtol=1e-5 if dtype == "float32" else 1e-12,
                                atol=1e-6 if dtype == "float32" else 1e-12,
                                err_msg=f"step {step} dtype={dtype} opts={opts}",
                            )

    def test_maximize_seeds_only_new_buffers_and_keeps_missing_grads_idle(self):
        for dtype in ("float32", "float64"):
            with self.subTest(dtype=dtype):
                p, q = [jt.array([x], dtype=dtype) for x in (1., 2.)]
                opt = nn.SGD([p, q], lr=.125, momentum=.5, dampening=.25, maximize=True)
                group = opt.param_groups[0]
                g = jt.array([.5], dtype=dtype).stop_grad()
                with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as fused:
                    group["grads"] = [g, None]
                    opt.step()
                    self.assertEqual(q.item(), 2.)
                    self.assertEqual(group["momentum_initialized"], [True, False])
                    group["grads"] = [g, g]
                    opt.step()
                self.assertEqual([(c.args[8], c.args[9]) for c in fused.call_args_list],
                                 [(True, True), (True, True), (True, False)])
                self.assertEqual([v.item() for v in group["values"]], [-.625, -.5])
                self.assertEqual([p.item(), q.item()], [1.140625, 2.0625])

    def test_maximize_momentum_with_materialized_gradients_is_exact(self):
        for dtype in ("float32", "float64"):
            rng = np.random.default_rng(1054)
            initial = rng.standard_normal(128).astype(dtype)
            grad = jt.array(rng.standard_normal(128).astype(dtype), dtype=dtype).stop_grad()
            grad.sync()
            results = []
            for fused in (False, True):
                p = jt.array(initial.copy(), dtype=dtype)
                opt = nn.SGD([p], lr=.01, momentum=.9, maximize=True, fused=fused)
                group = opt.param_groups[0]
                for _ in range(3):
                    group["grads"] = [grad]
                    opt.step()
                    jt.sync_all(True)
                results.append([p.numpy().copy(), group["values"][0].numpy().copy()])
            np.testing.assert_array_equal(*results)

    def test_maximize_dampening_subtracts_before_float32_cast(self):
        p = jt.array([1.])
        opt = nn.SGD([p], lr=.125, momentum=.5, dampening=.6, maximize=True)
        group = opt.param_groups[0]
        for grad in (0., 1.):
            group["grads"] = [jt.array([grad])]
            opt.step()
        self.assertEqual(group["values"][0].item(), np.float32(-.4))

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

    def test_storage_guard_rechecks_aliases_without_sync(self):
        p, v, q, w, g = [jt.array([1., 2.]).sync() for _ in range(5)]
        tensors = [p, g, v, q, g, w]
        supports = sgd_mod._supports_fused_sgd_cpu
        pending = jt.array([1., 2., 3.])[:2]
        before = pending._mem_ptr_now
        with patch.object(jt, "sync") as sync, patch.object(jt, "sync_all") as sync_all:
            self.assertTrue(supports(tensors))  # overlapping reads
            self.assertTrue(supports(tensors))
            tensors[3] = pending
            self.assertFalse(supports(tensors))
            self.assertEqual(pending._mem_ptr_now, before)
            tensors[3] = g
            self.assertFalse(supports(tensors))
            tensors[3] = q
            tensors[5] = p
            self.assertFalse(supports(tensors))
            sync.assert_not_called()
            sync_all.assert_not_called()

    def test_maximize_float64_capture_keeps_scalar_precision(self):
        p = jt.array([1.], dtype="float64")
        opt = nn.SGD([p], lr=.1234567890123, maximize=True)

        def step(grad):
            loss = (p * grad).sum()
            opt.step(loss)
            return loss.detach().stop_grad()

        run = jt.capture_step(step, record=False)
        expected = 1.
        try:
            for lr in (.1234567890123, .037891234567):
                opt.param_groups[0]["lr"] = lr
                for _ in range(4):
                    run(jt.array([1.], dtype="float64").stop_grad()).sync()
                    expected += lr
                self.assertEqual(p.item(), expected)
            self.assertIsNone(run.refused)
            self.assertGreaterEqual(run.stats["replayed"], 2)
        finally:
            run.invalidate()

    def test_maximize_tensor_rate_contract(self):
        for dtype, values, fused in (("float64", [.1234567890123], False),
                                      ("float32", [.5, .25], False),
                                      ("float32", [.125], True)):
            with self.subTest(dtype=dtype, values=values):
                p = jt.array([1., 2.], dtype=dtype)
                opt = nn.SGD([p], lr=jt.array(values, dtype=dtype), maximize=True)
                opt.param_groups[0]["grads"] = [jt.array([1., 1.], dtype=dtype)]
                with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
                    opt.step()
                    self.assertEqual(launch.called, fused)
                np.testing.assert_array_equal(p.numpy(), np.array([1., 2.]) + values)

    def test_maximize_tensor_rate_storage_contract(self):
        p, v, g = [jt.array([1., 2.]).sync() for _ in range(3)]
        tensors = [p, g, v]
        # The last element checks overlap inside the region, beyond its start.
        for writer in (p, v):
            self.assertFalse(sgd_mod._sgd_dispatchable(tensors, writer[1:].sync()))
        self.assertTrue(sgd_mod._sgd_dispatchable(tensors, g[1:].sync()))

        with jt.flag_scope(lazy_execution=1):
            pending = jt.array([.125, .25])[:1]
            self.assertFalse(sgd_mod._sgd_dispatchable(tensors, pending))
            self.assertFalse(pending.is_finished)
            scalar = jt.array([.125])
            self.assertFalse(sgd_mod._sgd_dispatchable([scalar, g, v], scalar))

    def test_maximize_tiny_coefficients_preserve_branch_decisions(self):
        p = jt.array([1.])
        opt = nn.SGD([p], lr=.125, momentum=1e-50, maximize=True)
        group = opt.param_groups[0]
        for momentum, expected in ((1e-50, -2.), (.5, -3.)):
            group.update(momentum=momentum, grads=[jt.array([2.])])
            opt.step()
            self.assertEqual(group["values"][0].item(), expected)
        self.assertEqual(p.item(), 1.625)
        # The rounded coefficient is zero, but inf * 0 still contributes NaN.
        p = jt.array([float("inf")])
        opt = nn.SGD([p], lr=.125, weight_decay=1e-50, maximize=True)
        opt.param_groups[0]["grads"] = [jt.array([1.])]
        opt.step()
        self.assertTrue(np.isnan(p.item()))

    def test_legacy_kernel_only_handles_minimize(self):
        calls = []

        def legacy(entries, lr, momentum, weight_decay, dampening, nesterov, step):
            calls.append(len(entries))
            return sgd_mod._fused_sgd_cpu(
                entries, lr, momentum, weight_decay, dampening, nesterov, step
            )

        p = jt.array([1.])
        opt = nn.SGD([p], lr=.125, fused=True, maximize=True)
        # Mock creates a truthy child for any undeclared capability.
        with override_kernel("optim.sgd_fused", "cpu", Mock(wraps=legacy)):
            for maximize, expected in ((True, 1.25), (False, 1.)):
                opt.param_groups[0].update(maximize=maximize, grads=[jt.array([2.])])
                opt.step()
                self.assertEqual(p.item(), expected)
        self.assertEqual(calls, [1])

    def test_default_cpu_sgd_uses_fused_kernel_with_zero_jit_compile(self):
        model = _model()
        opt = nn.SGD(model.parameters(), lr=0.05)
        calls = []
        original = sgd_mod._fused_sgd_cpu

        def counted(*args, **kwargs):
            calls.append(len(args[0]))
            return original(*args, **kwargs)

        with override_kernel(
            "optim.sgd_fused",
            "cpu",
            counted,
            dtypes=("float32", "float64"),
            supports=sgd_mod._supports_fused_sgd_cpu,
        ):
            opt.step((model(self.x) ** 2).mean())
            jt.sync_all(True)
            with jt.profile(device=False, memory=False, python=False, shapes=False, sync=True, nvml=False) as prof:
                opt.step((model(self.x) ** 2).mean())
        self.assertEqual(calls, [4, 4])
        self.assertEqual(sum(r["compile_ns"] for r in prof.op_records), 0)

    def test_scalar_read_runs_pending_fused_update_before_reading_shared_storage(self):
        for through_view in (False, True):
            with self.subTest(through_view=through_view):
                weight = jt.array([1.0]).sync()
                opt = nn.SGD([weight], lr=0.125, fused=True)
                for expected in (1.5, 2.0):
                    opt.step((-4 * weight).sum())
                    # Read first, before any operation that would force the pending write.
                    value = weight.reshape((1, 1)) if through_view else weight
                    self.assertEqual(value.item(), expected)
                    self.assertEqual(weight.numpy().item(), expected)

    def test_large_tensor_and_many_parameters(self):
        # Exercises OpenMP path (numel >= 65536) and multi-parameter batch (> 48 params)
        big_p = jt.array(np.linspace(-0.5, 0.5, 70000, dtype="float32"))
        small_ps = [jt.array(np.full((8,), float(i + 1) * 0.1, dtype="float32")) for i in range(55)]
        params_fused = [big_p.clone(), *[p.clone() for p in small_ps]]
        params_port = [big_p.clone(), *[p.clone() for p in small_ps]]
        for p in params_fused + params_port:
            p.start_grad()
        opt_f = nn.SGD(params_fused, lr=0.01, momentum=0.8, weight_decay=1e-3, nesterov=True)
        opt_p = nn.SGD(params_port, lr=0.01, momentum=0.8, weight_decay=1e-3, nesterov=True, fused=False)
        for _ in range(3):
            loss_f = sum((p * p).sum() for p in params_fused) * 0.001
            loss_p = sum((p * p).sum() for p in params_port) * 0.001
            opt_f.step(loss_f)
            opt_p.step(loss_p)
        for a, b in zip(params_fused, params_port):
            np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5, atol=1e-6)

    def test_unsupported_dtype_falls_back_cleanly(self):
        model = nn.Linear(6, 5)
        model.weight.update(model.weight.float16())
        model.bias.update(model.bias.float16())
        opt = nn.SGD(model.parameters(), lr=0.05, fused=True)
        before = model.weight.numpy().copy()
        opt.step((model(self.x.float16()) ** 2).mean())
        self.assertFalse(np.array_equal(model.weight.numpy(), before))

    def test_mixed_f32_param_and_f64_grad_falls_back_cleanly(self):
        p_fused = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype="float32"))
        p_port = p_fused.clone()
        p_fused.start_grad()
        p_port.start_grad()
        g64 = jt.array(np.array([0.5, -0.25, 1.0, 0.75], dtype="float64"))
        opt_f = nn.SGD([p_fused], lr=0.1, momentum=0.5, fused=True)
        opt_p = nn.SGD([p_port], lr=0.1, momentum=0.5, fused=False)
        opt_f.param_groups[0]["grads"] = [g64.clone()]
        opt_p.param_groups[0]["grads"] = [g64.clone()]
        opt_f.step()
        opt_p.step()
        np.testing.assert_allclose(p_fused.numpy(), p_port.numpy(), rtol=1e-6, atol=1e-6)

    def test_unshared_foreign_storage_reads_source_values(self):
        # Foreign/DLPack buffers cannot be shared by FusedSgdOp::infer_shape;
        # the CPU path must read from the input param/velocity pointers rather
        # than the freshly allocated output buffers.
        arr_p = np.array([2.0, 4.0, 6.0, 8.0], dtype="float32")
        arr_v = np.array([1.0, 1.0, 1.0, 1.0], dtype="float32")
        p = jt.from_dlpack(arr_p)
        v = jt.from_dlpack(arr_v)
        g = jt.array(np.array([0.5, 1.0, 1.5, 2.0], dtype="float32"))
        new_p, new_v = jt.fused_sgd(
            [p], [v], [g], 0.1, 0.5, 0.0, 0.0, False, False, False, []
        )
        np.testing.assert_allclose(new_v.numpy(), [1.0, 1.5, 2.0, 2.5], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(new_p.numpy(), [1.9, 3.85, 5.8, 7.75], rtol=1e-6, atol=1e-6)

    def test_env_config_lookup_respects_rebound_os_environ(self):
        import os
        from jittor.build.utils import env_config

        saved = os.environ
        try:
            os.environ = {"JT_BUILD_USE_MKL": "0"}
            self.assertEqual(env_config.lookup("use_mkl", "build", default="1"), "0")
        finally:
            os.environ = saved


if __name__ == "__main__":
    unittest.main()
