# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""``jt.amp.GradScaler``: the loss scaler float16 training needs.

Before this class existed, native fp16 training meant writing the scaling by
hand at every call site -- multiply the loss, walk ``opt_grad`` for every
parameter, divide, and hope no gradient overflowed, because there was nowhere
to put the skip. ``tests/nn/test_mixed_precision_training.py`` still does that
by hand on purpose: it pins the *numerics* of a fixed scale, independent of
this class. What is checked here is the policy -- that the scale moves the way
it is supposed to, and that a step with a non-finite gradient does not happen.
"""
import unittest

import numpy as np

import jittor as jt
from jittor import nn

from _helpers import capability as _test_capability

#: The devices this box can actually run on, in the shape the sibling
#: end-to-end test uses: (name, use_cuda).
_DEVICES = [("cpu", 0)] + (
    [("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else [])


class _Tiny(nn.Module):
    def __init__(self, d=8):
        self.l1 = nn.Linear(d, d)
        self.l2 = nn.Linear(d, 1)

    def execute(self, x):
        return self.l2(nn.relu(self.l1(x)))


def _model_and_optimizer(dtype="float32", seed=3):
    jt.set_global_seed(0)
    model = _Tiny()
    rng = np.random.RandomState(seed)
    for p in model.parameters():
        value = (rng.randn(*p.shape) * 0.1).astype(np.float32)
        p.assign(jt.array(value) if dtype == "float32"
                 else jt.array(value).cast(dtype))
    return model, jt.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


class TestGradScalerPolicy(unittest.TestCase):
    """The scale, and what moves it. No device needed."""

    def test_a_disabled_scaler_is_the_identity(self):
        scaler = jt.amp.GradScaler(init_scale=1024.0, enabled=False)
        x = jt.ones(3)
        self.assertIs(scaler.scale(x), x)
        self.assertEqual(scaler.get_scale(), 1.0)
        # torch returns {} for a disabled scaler, and refuses to load one.
        self.assertEqual(scaler.state_dict(), {})

    def test_scale_walks_containers(self):
        scaler = jt.amp.GradScaler(init_scale=4.0)
        a, b = jt.ones(2), jt.full((2,), 3.0)
        scaled = scaler.scale([a, b])
        self.assertIsInstance(scaled, list)
        np.testing.assert_allclose(scaled[0].numpy(), [4.0, 4.0])
        np.testing.assert_allclose(scaled[1].numpy(), [12.0, 12.0])
        with self.assertRaises(ValueError):
            scaler.scale(object())

    def test_growth_needs_a_clean_run_of_growth_interval(self):
        scaler = jt.amp.GradScaler(init_scale=2.0, growth_factor=2.0,
                                   growth_interval=3)
        for _ in range(2):
            scaler.update()
            self.assertEqual(scaler.get_scale(), 2.0)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 4.0)

    def test_backoff_may_go_below_one_and_resets_the_clean_run(self):
        scaler = jt.amp.GradScaler(init_scale=2.0, backoff_factor=0.5,
                                   growth_interval=2)
        for expected in (1.0, 0.5):
            scaler._found_inf = True
            scaler.update()
            self.assertEqual(scaler.get_scale(), expected)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 0.5)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 1.0)

    def test_state_dict_round_trips_and_carries_the_policy(self):
        a = jt.amp.GradScaler(init_scale=512.0, growth_factor=4.0,
                              backoff_factor=0.25, growth_interval=7)
        a.update()
        b = jt.amp.GradScaler()
        b.load_state_dict(a.state_dict())
        self.assertEqual(b.state_dict(), a.state_dict())
        self.assertEqual(b.get_growth_factor(), 4.0)
        self.assertEqual(b.get_backoff_factor(), 0.25)
        self.assertEqual(b.get_growth_interval(), 7)
        with self.assertRaises(RuntimeError):
            jt.amp.GradScaler().load_state_dict({})


class _BoundaryOptimizer:
    def __init__(self, gradient):
        self.param_groups = [{"grads": [gradient]}]
        self.steps = 0

    def step(self):
        self.steps += 1

    def zero_grad(self):
        self.param_groups[0]["grads"] = []


class TestGradScalerBoundaryArithmetic(unittest.TestCase):
    def test_host_and_device_state_use_the_same_ieee_policy(self):
        from jittor._runtime import forbid_backend_fallbacks
        cases = ((0., 0., 1, 0.), (0.25, np.inf, 0, 0.125),
                 (1e-10, 1e38, 1, float(np.float32(1e-10)) * 4),
                 (float(np.float32(1e38)), 1., 1, float(np.float32(1e38))))
        for name, use_cuda in _DEVICES:
            for device_state in (False, True):
                for scale, value, steps, updated in cases:
                    with self.subTest(device=name, device_state=device_state, scale=scale), \
                            jt.flag_scope(use_cuda=use_cuda), forbid_backend_fallbacks():
                        grad = jt.array(np.array([value], np.float32))
                        optimizer = _BoundaryOptimizer(grad)
                        scaler = jt.amp.GradScaler(init_scale=scale, growth_factor=4.,
                                                   growth_interval=1)
                        if device_state:
                            scaler._device_state(grad)
                        scaler.scale(jt.ones(1))
                        scaler.step(optimizer)
                        scaler.update()
                        self.assertEqual(optimizer.steps, steps)
                        if updated:
                            self.assertAlmostEqual(scaler.get_scale() / updated, 1., places=6)
                        else:
                            self.assertEqual(scaler.get_scale(), 0.)
                        grad.sync()
                        self.assertEqual(grad.location(), "device" if use_cuda else "cpu")
                        if scale == 0.:
                            self.assertTrue(np.isnan(grad.numpy()).all())
                        elif value == np.inf or scale < 1e-9:
                            self.assertTrue(np.isinf(grad.numpy()).all())
                        else:
                            self.assertTrue(np.isfinite(grad.numpy()).all())


class TestGradScalerStep(unittest.TestCase):
    """What ``step`` does to the optimizer, on whichever device is selected."""

    def test_captured_scale_tracks_external_state_changes(self):
        from jittor._runtime import forbid_backend_fallbacks

        for name, use_cuda in _DEVICES:
            for restore in (False, True):
                with self.subTest(device=name, restore=restore), \
                        jt.flag_scope(use_cuda=use_cuda), forbid_backend_fallbacks():
                    scaler = jt.amp.GradScaler(init_scale=8.)
                    run = jt.capture_step(lambda x: scaler.scale(x))
                    x = jt.ones(1)
                    for _ in range(4):
                        self.assertEqual(run(x).item(), 8.)
                    replays = run.stats["replayed"]
                    self.assertGreater(replays, 0)

                    if restore:
                        scaler.load_state_dict({**scaler.state_dict(), "scale": 32.})
                    else:
                        scaler.update(32.)
                    for _ in range(4):
                        result = run(x).sync()
                        self.assertEqual(result.location(), "device" if use_cuda else "cpu")
                        self.assertEqual(result.item(), 32.)
                    self.assertGreater(run.stats["replayed"], replays)

    def test_step_unscales_the_gradients_it_hands_the_optimizer(self):
        for name, use_cuda in _DEVICES:
            with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
                model, opt = _model_and_optimizer()
                scaler = jt.amp.GradScaler(init_scale=128.0)
                x = jt.array(
                    np.random.RandomState(0).randn(4, 8).astype("float32"))
                opt.backward(scaler.scale((model(x) ** 2).mean()))
                scaled = {id(p): p.opt_grad(opt).numpy().copy()
                          for p in model.parameters()}
                scaler.unscale_(opt)
                for p in model.parameters():
                    np.testing.assert_allclose(
                        p.opt_grad(opt).numpy(), scaled[id(p)] / 128.0,
                        rtol=1e-6, atol=1e-7)

    def test_a_non_finite_gradient_skips_the_step_and_backs_off(self):
        for name, use_cuda in _DEVICES:
            with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
                model, opt = _model_and_optimizer()
                scaler = jt.amp.GradScaler(init_scale=1024.0,
                                           backoff_factor=0.5)
                x = jt.array(
                    np.random.RandomState(1).randn(4, 8).astype("float32"))
                opt.backward((model(x) ** 2).mean())
                # Poison one gradient the way an overflow would.
                g = model.parameters()[0].opt_grad(opt)
                g.update(g + np.float32("inf"))
                before = [p.numpy().copy() for p in model.parameters()]
                self.assertIsNone(scaler.step(opt))
                for p, was in zip(model.parameters(), before):
                    np.testing.assert_array_equal(p.numpy(), was)
                scaler.update()
                self.assertEqual(scaler.get_scale(), 512.0)

    def test_a_skipped_step_does_not_poison_the_next_one(self):
        """The skip has to clear the gradients the step would have consumed.

        ``Optimizer.backward`` *accumulates* into ``pg["grads"]`` and
        ``post_step`` is what normally empties them, so a skip that left them
        in place adds the next iteration's gradients on top -- including the inf
        that caused the skip. One overflow then poisons every later step, the
        scale backs off to 1 and stays there, and training silently does not
        happen. This is the one thing about the scaler that jittor needs and
        torch does not, because torch's callers zero the gradients themselves.
        """
        for name, use_cuda in _DEVICES:
            with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
                model, opt = _model_and_optimizer()
                scaler = jt.amp.GradScaler(init_scale=8.0)
                x = jt.array(
                    np.random.RandomState(4).randn(4, 8).astype("float32"))
                opt.backward((model(x) ** 2).mean())
                g = model.parameters()[0].opt_grad(opt)
                g.update(g + np.float32("inf"))
                self.assertIsNone(scaler.step(opt))
                scaler.update()
                # Next iteration: ordinary gradients, and the step must happen.
                before = [p.numpy().copy() for p in model.parameters()]
                opt.backward(scaler.scale((model(x) ** 2).mean()))
                for p in model.parameters():
                    grad = p.opt_grad(opt)
                    self.assertTrue(
                        np.isfinite(grad.float32().numpy()).all(),
                        "the skipped step left an inf in %s" % p.shape)
                scaler.step(opt)
                scaler.update()
                jt.sync_all()
                moved = any(not np.array_equal(p.numpy(), was)
                            for p, was in zip(model.parameters(), before))
                self.assertTrue(moved, "the step after a skip did nothing")
                self.assertGreater(scaler.get_scale(), 1.0)

    def test_scaling_a_float16_loss_directly_is_reported(self):
        """The default scale does not fit in float16, and the failure is silent.

        65536 > float16's 65504, so `scale(loss)` on a float16 loss is inf
        before the backward even starts; every step then skips and the scale
        collapses. torch has the same behaviour -- its callers rarely meet it
        because autocast keeps loss functions in float32 -- so this warns
        rather than diverging, and the fix is `scale(loss.float32())`.
        """
        import warnings
        scaler = jt.amp.GradScaler()
        half = jt.ones(2).float16()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scaled = scaler.scale(half)
            # Read it *at* float16. `scaled.float32().numpy()` fuses the widen
            # into the multiply, so the float16 intermediate is never
            # materialised and the overflow does not happen -- 65536.0 comes
            # back finite, which is a true statement about a float32
            # computation and a false one about this Var.
            scaled.sync()
            self.assertFalse(np.isfinite(scaled.numpy()).all())
        self.assertEqual(len(caught), 1)
        self.assertIn("float32", str(caught[0].message))
        # A float32 copy, and a scale that fits, are both quiet.
        for quiet in (half.float32(), None):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if quiet is None:
                    jt.amp.GradScaler(init_scale=1024.0).scale(half)
                else:
                    scaler.scale(quiet)
            self.assertEqual(len(caught), 0)

    def test_a_clean_step_updates_the_parameters(self):
        for name, use_cuda in _DEVICES:
            with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
                model, opt = _model_and_optimizer()
                scaler = jt.amp.GradScaler(init_scale=256.0)
                x = jt.array(
                    np.random.RandomState(2).randn(4, 8).astype("float32"))
                opt.backward(scaler.scale((model(x) ** 2).mean()))
                before = [p.numpy().copy() for p in model.parameters()]
                scaler.step(opt)
                jt.sync_all()
                moved = any(not np.array_equal(p.numpy(), was)
                            for p, was in zip(model.parameters(), before))
                self.assertTrue(moved,
                                "a clean step left every parameter alone")

    def test_unscale_fp16_and_bf16_large_scale_preserves_precision(self):
        for name, use_cuda in _DEVICES:
            for device_state in (False, True):
                for dtype in ("float16", "bfloat16"):
                    with self.subTest(device=name, device_state=device_state, dtype=dtype), \
                            jt.flag_scope(use_cuda=use_cuda):
                        grad = jt.array(np.array([16384.0], np.float32)).cast(dtype)
                        grad.sync()
                        opt = _BoundaryOptimizer(grad)
                        scaler = jt.amp.GradScaler(init_scale=float(2 ** 26))
                        if device_state:
                            scaler._device_state(grad)
                        scaler.unscale_(opt)
                        grad.sync()
                        self.assertEqual(str(grad.dtype), dtype)
                        np.testing.assert_allclose(
                            grad.float32().numpy(), [2.0 ** -12], rtol=1e-3, atol=0.0
                        )

    def test_multi_optimizer_overflow_not_overwritten_by_later_finite_optimizer(self):
        for name, use_cuda in _DEVICES:
            for device_state in (False, True):
                for explicit_unscale in (False, True):
                    with self.subTest(
                        device=name,
                        device_state=device_state,
                        explicit_unscale=explicit_unscale,
                    ), jt.flag_scope(use_cuda=use_cuda):
                        g_inf = jt.array(np.array([np.inf], np.float32))
                        g_fin = jt.array(np.array([8.0], np.float32))
                        opt_a = _BoundaryOptimizer(g_inf)
                        opt_b = _BoundaryOptimizer(g_fin)
                        scaler = jt.amp.GradScaler(
                            init_scale=8.0, growth_factor=2.0,
                            backoff_factor=0.5, growth_interval=1,
                        )
                        if device_state:
                            scaler._device_state(g_inf)
                        if explicit_unscale:
                            scaler.unscale_(opt_a)
                            scaler.unscale_(opt_b)
                        self.assertIsNone(scaler.step(opt_a))
                        scaler.step(opt_b)
                        scaler.update()
                        self.assertEqual(opt_a.steps, 0)
                        self.assertEqual(opt_b.steps, 1)
                        # Verify opt_b was unscaled once (8.0 / 8.0 == 1.0), not twice.
                        np.testing.assert_allclose(g_fin.numpy(), [1.0], rtol=1e-6)
                        self.assertEqual(scaler.get_scale(), 4.0)


class TestGradScalerTraining(unittest.TestCase):
    """The reason the class exists: fp16 training that converges."""

    STEPS = 40

    def _train(self, dtype, scaler):
        model, opt = _model_and_optimizer(dtype)
        rng = np.random.RandomState(7)
        x_np = rng.randn(32, 8).astype("float32")
        y_np = (x_np[:, :1] * 0.5 + 0.1).astype("float32")
        x, y = jt.array(x_np), jt.array(y_np)
        if dtype != "float32":
            x, y = x.cast(dtype), y.cast(dtype)
        losses = []
        for _ in range(self.STEPS):
            loss = ((model(x) - y) ** 2).mean()
            losses.append(float(loss.float32().numpy()))
            opt.backward(scaler.scale(loss.float32()))
            scaler.step(opt)
            scaler.update()
        return losses

    def test_float16_with_the_scaler_tracks_float32(self):
      for name, use_cuda in _DEVICES:
       with self.subTest(device=name), jt.flag_scope(use_cuda=use_cuda):
        reference = self._train("float32", jt.amp.GradScaler(enabled=False))
        half = self._train("float16", jt.amp.GradScaler(init_scale=2.0 ** 12))
        self.assertLess(half[-1], half[0],
                        "fp16 run did not converge at all")
        # Same task, same initialisation: the fp16 run should land within a
        # few percent of the fp32 one. Without scaling the small gradients
        # flush to zero and the loss plateaus instead.
        self.assertLess(abs(half[-1] - reference[-1]),
                        0.1 * max(reference[-1], 1e-6) + 1e-3,
                        "fp16 final loss %.6f vs fp32 %.6f"
                        % (half[-1], reference[-1]))

if __name__ == "__main__":
    unittest.main()
