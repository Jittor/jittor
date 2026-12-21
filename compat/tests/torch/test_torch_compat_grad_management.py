"""Gradient clipping and AMP-scaler correctness/synchronization regressions."""

from _helpers import capability as _test_capability

import json
import math
import unittest

import numpy as np
import jittor as jt
import torch
from jittor.compat.torch import _GradScaler, _clip_grad_norm_device


_DEVICES = [("cpu", 0)] + ([ ("cuda", 1) ] if _test_capability.any_accelerator_enabled(backend=jt) else [])


def both_devices(fn):
    for name, use_cuda in _DEVICES:
        with jt.flag_scope(use_cuda=use_cuda):
            fn(name)


class _FakeOptimizer:
    def __init__(self, grads):
        self.param_groups = [{"grads": grads}]
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return self.steps


class TestGradientManagement(unittest.TestCase):
    def test_public_clip_grad_norm_returns_detached_torch_tensor(self):
        def check(device):
            with torch.enable_grad():
                parameter = torch.tensor(
                    np.array([3.0, 4.0], dtype="float32"),
                    device=device,
                    requires_grad=True,
                )
                (parameter * parameter).sum().backward()

                total_norm = torch.nn.utils.clip_grad_norm_([parameter], 1.0)
                self.assertIsInstance(total_norm, torch.Tensor)
                self.assertFalse(total_norm.requires_grad)
                self.assertTrue(total_norm.is_leaf)
                self.assertIsNone(total_norm.grad_fn)
                logged_value = (total_norm.item()
                                if isinstance(total_norm, torch.Tensor)
                                else total_norm)
                self.assertIsInstance(logged_value, (int, float))
                json.dumps({"grad_norm": logged_value})
                self.assertAlmostEqual(float(logged_value), 10.0, places=5)

                empty_norm = torch.nn.utils.clip_grad_norm_([], 1.0)
                self.assertIsInstance(empty_norm, torch.Tensor)
                self.assertFalse(empty_norm.requires_grad)
                self.assertTrue(empty_norm.is_leaf)
                self.assertIsNone(empty_norm.grad_fn)
                self.assertEqual(float(empty_norm.item()), 0.0)

                empty_total = torch.nn.utils.clip_grad._get_total_norm([])
                self.assertIsInstance(empty_total, torch.Tensor)
                self.assertFalse(empty_total.requires_grad)
                self.assertTrue(empty_total.is_leaf)
                self.assertIsNone(empty_total.grad_fn)
                self.assertEqual(float(empty_total.item()), 0.0)

                for norm_type in (2.0, 3.5):
                    native_param = torch.nn.Parameter(
                        torch.zeros(2, dtype=torch.float32, device=device))
                    raw = jt.array(np.array([3.0, 4.0], dtype="float32"))
                    native_param.grad = raw.cuda() if device == "cuda" else raw.cpu()
                    norm = torch.nn.utils.clip_grad_norm_(
                        [native_param], max_norm=2.5, norm_type=norm_type)
                    self.assertIsInstance(norm, torch.Tensor)
                    self.assertFalse(norm.requires_grad)
                    self.assertTrue(norm.is_leaf)
                    self.assertIsNone(norm.grad_fn)
                    self.assertEqual(norm.dtype, torch.float32)
                    self.assertEqual(norm.device.type, device)
                    expected_norm = (3.0 ** norm_type + 4.0 ** norm_type) ** (1.0 / norm_type)
                    self.assertAlmostEqual(float(norm.item()), expected_norm, places=4)
                    expected_scale = 2.5 / (expected_norm + 1e-6)
                    np.testing.assert_allclose(
                        native_param.grad.cpu().numpy(),
                        np.array([3.0, 4.0], dtype="float32") * expected_scale,
                        rtol=1e-4, atol=1e-4,
                    )

        both_devices(check)

    def test_autograd_grad_unused_semantics(self):
        def make_graph():
            # torch.autograd.grad, so torch tensors: ``grad`` and the
            # requires-grad bookkeeping it reads live on the torch frontend.
            used = torch.tensor(np.array([1.0, 2.0], dtype="float32"),
                                requires_grad=True)
            unused = torch.tensor(np.array([3.0, 4.0], dtype="float32"),
                                  requires_grad=True)
            return used, unused, (used * used).sum()

        used, unused, loss = make_graph()
        grads = torch.autograd.grad(loss, (used, unused), allow_unused=True)
        self.assertIsNotNone(grads[0])
        self.assertIsNone(grads[1])

        used, unused, loss = make_graph()
        with self.assertRaisesRegex(RuntimeError, "allow_unused=True"):
            torch.autograd.grad(loss, (used, unused))

        used, unused, loss = make_graph()
        grads = torch.autograd.grad(
            loss, (used, unused), materialize_grads=True)
        np.testing.assert_array_equal(grads[1].numpy(), np.zeros(2, dtype="float32"))

        used, unused, loss = make_graph()
        with self.assertRaisesRegex(ValueError, "allow_unused"):
            torch.autograd.grad(
                loss, (used, unused), allow_unused=False,
                materialize_grads=True)

        used, unused, loss = make_graph()
        grads = torch.autograd.grad(
            loss, (used, unused), create_graph=True,
            materialize_grads=True)
        self.assertTrue(grads[1].requires_grad)

    def test_clip_grad_norm_values_and_no_item(self):
        def body(dev):
            for p, expected in ((1.0, 10.0), (2.0, math.sqrt(34.0)),
                                (float("inf"), 4.0), (3.0, 118.0 ** (1.0 / 3.0))):
                grads = [jt.array(np.array([3.0, 4.0], dtype="float32")),
                         jt.array(np.array([0.0, -3.0], dtype="float32"))]
                calls = []
                original = jt.Var.item

                def counted(var, *args, **kwargs):
                    calls.append(1)
                    return original(var, *args, **kwargs)

                jt.Var.item = counted
                try:
                    total = _clip_grad_norm_device(grads, 1.0, p)
                    values = jt.fetch_sync([total] + grads)
                finally:
                    jt.Var.item = original
                self.assertEqual(len(calls), 0, f"clip_grad_norm_ synced on {dev}, p={p}")
                self.assertAlmostEqual(float(values[0].reshape(-1)[0]), expected, places=5)
                clipped = np.concatenate([values[1].reshape(-1), values[2].reshape(-1)])
                if p == float("inf"):
                    got_norm = np.abs(clipped).max()
                else:
                    got_norm = np.linalg.norm(clipped, ord=p)
                self.assertLessEqual(float(got_norm), 1.00001)

        both_devices(body)

    def test_clip_grad_norm_nonfinite_error(self):
        def body(dev):
            grad = jt.array(np.array([1.0, np.inf], dtype="float32"))
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                _clip_grad_norm_device([grad], 1.0, 2.0, error_if_nonfinite=True)

        both_devices(body)

    def test_clip_grad_norm_nonfinite_propagates_when_allowed(self):
        def body(dev):
            for value in (np.inf, np.nan):
                grad = jt.array(np.array([1.0, value], dtype="float32"))
                total = _clip_grad_norm_device(
                    [grad], 1.0, 2.0, error_if_nonfinite=False)
                total_np, grad_np = jt.fetch_sync([total, grad])
                self.assertFalse(np.isfinite(total_np).all(), f"total {value} on {dev}")
                if np.isnan(value):
                    self.assertTrue(np.isnan(grad_np).all(), f"NaN propagation on {dev}")
                else:
                    self.assertEqual(float(grad_np[0]), 0.0, f"Inf finite entry on {dev}")
                    self.assertTrue(np.isnan(grad_np[1]), f"Inf*0 on {dev}")

        both_devices(body)

    def test_clip_grad_norm_zero_and_negative_inf(self):
        def body(dev):
            for p, expected in ((0.0, 2.0), (float("-inf"), 0.0)):
                grads = [jt.array(np.array([3.0, 0.0], dtype="float32")),
                         jt.array(np.array([4.0], dtype="float32"))]
                total = _clip_grad_norm_device(grads, float("inf"), p)
                got = float(total.item())
                self.assertEqual(got, expected, f"p={p} on {dev}")

        both_devices(body)

    def test_grad_scaler_uses_one_item_and_skips_inf_step(self):
        def body(dev):
            finite = [jt.array(np.array([8.0, -4.0], dtype="float32")),
                      jt.array(np.array([2.0], dtype="float32"))]
            opt = _FakeOptimizer(finite)
            scaler = _GradScaler(init_scale=2.0)
            scaler.scale(torch.tensor(1.0, device=dev))
            calls = []
            original = jt.Var.item

            def counted(var, *args, **kwargs):
                calls.append(1)
                return original(var, *args, **kwargs)

            jt.Var.item = counted
            try:
                scaler.unscale_(opt)
            finally:
                jt.Var.item = original
            self.assertEqual(len(calls), 1, f"GradScaler item count on {dev}")
            self.assertFalse(scaler._found_inf)
            self.assertEqual(scaler.step(opt), 1)
            np.testing.assert_allclose(finite[0].numpy(), [4.0, -2.0], atol=1e-6)

            bad = _FakeOptimizer([
                jt.array(np.array([2.0, np.inf], dtype="float32")),
                jt.array(np.array([np.nan], dtype="float32")),
            ])
            scaler = _GradScaler(init_scale=2.0)
            scaler.scale(torch.tensor(1.0, device=dev))
            scaler.unscale_(bad)
            self.assertTrue(scaler._found_inf)
            self.assertIsNone(scaler.step(bad))
            self.assertEqual(bad.steps, 0)

        both_devices(body)


if __name__ == "__main__":
    unittest.main()
