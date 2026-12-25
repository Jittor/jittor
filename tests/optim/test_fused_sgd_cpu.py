"""Regression tests for CPU FusedSgdOp parity and fallback behavior."""

import itertools
import unittest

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
