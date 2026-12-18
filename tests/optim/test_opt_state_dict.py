# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Native optimizer state_dict carries and restores per-parameter buffers.

This case used to be an empty expected failure (KI-TEST-001).  The native
optimizers keep momentum/accumulator Vars in ``param_groups``; the state dict
must round-trip those Vars, not just the hyperparameters, or a resumed run
restarts every buffer at zero.
"""

import unittest

import numpy as np

import jittor as jt
from jittor import nn


def _model():
    model = nn.Linear(2, 2)
    initial = model.state_dict()
    return model, initial


def _state_buffers(optimizer):
    exclude = {"params", "grads"}
    found = {}
    for index, group in enumerate(optimizer.param_groups):
        for key, value in group.items():
            if key in exclude:
                continue
            if isinstance(value, jt.Var):
                found[(index, key)] = value
            elif isinstance(value, (list, tuple)):
                for item_index, item in enumerate(value):
                    if isinstance(item, jt.Var):
                        found[(index, key, item_index)] = item
    return found


class TestOptStateDict(unittest.TestCase):
    def test_opt_state_dict(self):
        x = jt.array(np.arange(8, dtype="float32").reshape(4, 2) / 8)
        configurations = (
            (jt.nn.SGD, {"lr": .1, "momentum": .9}),
            (jt.nn.RMSprop, {"lr": .1}),
            (jt.nn.Adam, {"lr": .1}),
            (jt.nn.AdamW, {"lr": .1, "weight_decay": .01}),
        )
        for factory, kwargs in configurations:
            with self.subTest(optimizer=factory.__name__):
                model, initial = _model()
                optimizer = factory(model.parameters(), **kwargs)
                for _ in range(3):
                    optimizer.step(model(x).sum())

                saved = optimizer.state_dict()
                before = {key: value.numpy().copy()
                          for key, value in _state_buffers(optimizer).items()}
                self.assertTrue(before, "optimizer produced no state buffers")

                resumed_model, _ = _model()
                resumed_model.load_state_dict(initial)
                resumed = factory(resumed_model.parameters(), **kwargs)
                resumed.load_state_dict(saved)
                after = _state_buffers(resumed)
                self.assertEqual(set(after), set(before))
                for key, value in before.items():
                    np.testing.assert_array_equal(after[key].numpy(), value)

                # A resumed step must match the uninterrupted one, which only
                # holds if the buffers (not merely the hyperparameters) were
                # restored.
                optimizer.step(model(x).sum())
                resumed.step(resumed_model(x).sum())
                np.testing.assert_allclose(
                    resumed_model.weight.numpy(), model.weight.numpy(),
                    rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(
                    resumed_model.bias.numpy(), model.bias.numpy(),
                    rtol=1e-6, atol=1e-6)

    def test_load_state_dict_validates_groups_and_buffers_atomically(self):
        p1 = jt.array([1.0, 2.0])
        p2 = jt.array([3.0, 4.0])
        opt_one = jt.optim.SGD([p1], lr=0.1, momentum=0.9)
        opt_one.step((p1 ** 2).sum())
        saved_one = opt_one.state_dict()

        opt_two = jt.optim.SGD([{"params": [p1]}, {"params": [p2]}], lr=0.25, momentum=0.9)
        opt_two.step((p1 ** 2 + p2 ** 2).sum())
        before_lr = opt_two.lr
        before_v0 = opt_two.param_groups[0]["values"][0].numpy().copy()

        # Fewer groups in checkpoint must raise ValueError and leave opt_two untouched.
        with self.assertRaisesRegex(ValueError, "different number of parameter groups"):
            opt_two.load_state_dict(saved_one)
        self.assertEqual(opt_two.lr, before_lr)
        np.testing.assert_array_equal(opt_two.param_groups[0]["values"][0].numpy(), before_v0)

        # More groups in checkpoint must raise ValueError and leave opt_one untouched.
        saved_two = opt_two.state_dict()
        before_one_lr = opt_one.lr
        with self.assertRaisesRegex(ValueError, "different number of parameter groups"):
            opt_one.load_state_dict(saved_two)
        self.assertEqual(opt_one.lr, before_one_lr)

        # Parameter-count mismatch within a group must raise ValueError atomically.
        opt_pair = jt.optim.SGD([p1, p2], lr=0.5, momentum=0.9)
        with self.assertRaisesRegex(ValueError, "expected 2"):
            opt_pair.load_state_dict(saved_one)
        self.assertEqual(opt_pair.lr, 0.5)

        # Invalid top-level structure raises ValueError.
        with self.assertRaises(ValueError):
            opt_one.load_state_dict({"not_defaults": {}})

        # Corrupted per-param buffers (None, wrong length on _adagrad_steps / param_steps /
        # _momentum_initialized / grads) must be rejected atomically before mutating.
        bad_values = opt_one.state_dict()
        bad_values = {"defaults": {**bad_values["defaults"], "param_groups": [{**bad_values["defaults"]["param_groups"][0], "values": None}]}}
        with self.assertRaisesRegex(ValueError, "values"):
            opt_one.load_state_dict(bad_values)

        bad_steps = {"defaults": {**saved_one["defaults"], "param_groups": [{**saved_one["defaults"]["param_groups"][0], "_adagrad_steps": []}]}}
        with self.assertRaisesRegex(ValueError, "_adagrad_steps"):
            opt_one.load_state_dict(bad_steps)

        bad_psteps = {"defaults": {**saved_one["defaults"], "param_groups": [{**saved_one["defaults"]["param_groups"][0], "param_steps": [0, 0]}]}}
        with self.assertRaisesRegex(ValueError, "param_steps"):
            opt_one.load_state_dict(bad_psteps)

        bad_mom_init = {"defaults": {**saved_one["defaults"], "param_groups": [{**saved_one["defaults"]["param_groups"][0], "momentum_initialized": [True, False]}]}}
        with self.assertRaisesRegex(ValueError, "momentum_initialized"):
            opt_one.load_state_dict(bad_mom_init)

        # Tuple per-param state (e.g. param_steps=(4, 1)) normalizes to list without losing values.
        pa, pb = jt.array([1.0]), jt.array([2.0])
        adamw_opt = jt.optim.AdamW([pa, pb], lr=0.1)
        adamw_opt.step((pa ** 2 + pb ** 2).sum())
        adamw_sd = adamw_opt.state_dict()
        adamw_sd["defaults"]["param_groups"][0]["param_steps"] = (4, 1)
        adamw_restored = jt.optim.AdamW([jt.array([1.0]), jt.array([2.0])], lr=0.1)
        adamw_restored.load_state_dict(adamw_sd)
        self.assertEqual(adamw_restored.param_groups[0]["param_steps"], [4, 1])

        # add_param_group() must not introduce a param_groups cycle in state_dict().
        for factory in (jt.optim.SGD, jt.optim.AdamW):
            with self.subTest(add_group_state_dict=factory.__name__):
                g1 = jt.array([1.0, 2.0])
                g2 = jt.array([3.0, 4.0])
                opt_ag = factory([g1], lr=0.1)
                opt_ag.add_param_group({"params": [g2], "lr": 0.2})
                opt_ag.step((g1 ** 2 + g2 ** 2).sum())
                sd_ag = opt_ag.state_dict()
                self.assertNotIn("param_groups", sd_ag["defaults"]["param_groups"][1])
                opt_ag2 = factory([jt.array([1.0, 2.0])], lr=0.1)
                opt_ag2.add_param_group({"params": [jt.array([3.0, 4.0])], "lr": 0.2})
                opt_ag2.load_state_dict(sd_ag)
                self.assertEqual(opt_ag2.param_groups[1]["lr"], 0.2)

        # Legacy empty grads=[] on a non-empty group normalizes to None so next backward() succeeds.
        legacy_empty_grads = {"defaults": {**saved_one["defaults"], "param_groups": [{**saved_one["defaults"]["param_groups"][0], "grads": []}]}}
        opt_legacy = jt.optim.SGD([p1], lr=0.1, momentum=0.9)
        opt_legacy.load_state_dict(legacy_empty_grads)
        self.assertIsNone(opt_legacy.param_groups[0]["grads"])
        opt_legacy.step((p1 ** 2).sum())

        # find_grad() cache (_grad_map) must be invalidated by load_state_dict.
        p_fg = jt.array([1.0, 2.0])
        opt_fg1 = jt.optim.SGD([p_fg], lr=0.1)
        opt_fg1.backward((p_fg * 2.0).sum())
        saved_fg = opt_fg1.state_dict()
        opt_fg2 = jt.optim.SGD([p_fg], lr=0.1)
        opt_fg2.backward((p_fg * 1.0).sum())
        old_g = opt_fg2.find_grad(p_fg)
        np.testing.assert_allclose(old_g.numpy(), [1.0, 1.0])
        opt_fg2.load_state_dict(saved_fg)
        new_g = opt_fg2.find_grad(p_fg)
        np.testing.assert_allclose(new_g.numpy(), [2.0, 2.0])

    def test_load_state_dict_and_zero_clip_preserve_absent_grad_tracking(self):
        # Post-step checkpoint resume must NOT lose _absent_grads tracking on the
        # next step when a parameter does not participate in the loss (e.g. AdamW
        # must not apply weight decay or advance state on an absent parameter).
        p1 = jt.array([2.0, 3.0], dtype="float32")
        p2 = jt.array([4.0, 5.0], dtype="float32")
        opt1 = jt.optim.AdamW([p1, p2], lr=0.1, weight_decay=0.5)
        opt1.step((p1 ** 2 + p2 ** 2).sum())
        saved_opt = opt1.state_dict()
        saved_p1 = p1.numpy().copy()
        saved_p2 = p2.numpy().copy()

        # Uninterrupted step where only p1 participates in loss: p2 must stay untouched.
        opt1.step((p1 ** 2).sum())
        np.testing.assert_array_equal(p2.numpy(), saved_p2)

        # Resumed step from saved checkpoint where only p1 participates: p2 must stay untouched.
        r1 = jt.array(saved_p1)
        r2 = jt.array(saved_p2)
        opt2 = jt.optim.AdamW([r1, r2], lr=0.1, weight_decay=0.5)
        opt2.load_state_dict(saved_opt)
        opt2.step((r1 ** 2).sum())
        np.testing.assert_array_equal(r2.numpy(), saved_p2)
        np.testing.assert_allclose(r1.numpy(), p1.numpy(), rtol=1e-6, atol=1e-6)

        # Calling clip_grad_norm right after zero_grad (untouched zero buffers)
        # must also preserve absent-grad tracking on the next backward/step.
        z1 = jt.array(saved_p1)
        z2 = jt.array(saved_p2)
        opt3 = jt.optim.AdamW([z1, z2], lr=0.1, weight_decay=0.5)
        opt3.step((z1 ** 2 + z2 ** 2).sum())
        z2_before = z2.numpy().copy()
        opt3.clip_grad_norm(1.0, 2)
        opt3.step((z1 ** 2).sum())
        np.testing.assert_array_equal(z2.numpy(), z2_before)

        # Load post-step checkpoint -> clip_grad_norm -> step with absent param.
        c1 = jt.array(saved_p1)
        c2 = jt.array(saved_p2)
        opt4 = jt.optim.AdamW([c1, c2], lr=0.1, weight_decay=0.5)
        opt4.load_state_dict(saved_opt)
        opt4.clip_grad_norm(1.0, 2)
        opt4.step((c1 ** 2).sum())
        np.testing.assert_array_equal(c2.numpy(), saved_p2)

        # Load post-step checkpoint into an optimizer that previously had pending grads.
        d1 = jt.array(saved_p1)
        d2 = jt.array(saved_p2)
        opt5 = jt.optim.AdamW([d1, d2], lr=0.1, weight_decay=0.5)
        opt5.backward((d1 ** 2 + d2 ** 2).sum())
        opt5.load_state_dict(saved_opt)
        opt5.step((d1 ** 2).sum())
        np.testing.assert_array_equal(d2.numpy(), saved_p2)

        # Load mid-accumulation checkpoint (non-zero grads) -> zero_grad() actually clears them.
        m1 = jt.array([1.0, 2.0], dtype="float32")
        opt_mid = jt.optim.SGD([m1], lr=0.1)
        opt_mid.backward((m1 * 5.0).sum())
        mid_sd = opt_mid.state_dict()
        opt_fresh = jt.optim.SGD([jt.array([1.0, 2.0], dtype="float32")], lr=0.1)
        opt_fresh.load_state_dict(mid_sd)
        np.testing.assert_allclose(opt_fresh.param_groups[0]["grads"][0].numpy(), [5.0, 5.0])
        opt_fresh.zero_grad()
        np.testing.assert_array_equal(
            opt_fresh.param_groups[0]["grads"][0].numpy(),
            np.zeros(2, dtype=np.float32),
        )

        # Post-step restore -> backward -> zero_grad() must still zero out grads
        # (no aliasing between _zero_grad_cache and live pg["grads"]), AND
        # post-step restore -> manual g.update(...) -> clip_grad_norm() must clip.
        zr = jt.array([3.0, 4.0], dtype="float32")
        opt_zr = jt.optim.SGD([zr], lr=0.1)
        opt_zr.step((zr ** 2).sum())
        zr_sd = opt_zr.state_dict()
        zr2 = jt.array([3.0, 4.0], dtype="float32")
        opt_zr2 = jt.optim.SGD([zr2], lr=0.1)
        opt_zr2.load_state_dict(zr_sd)
        opt_zr2.backward((zr2 * 5.0).sum())
        np.testing.assert_allclose(opt_zr2.param_groups[0]["grads"][0].numpy(), [5.0, 5.0])
        opt_zr2.zero_grad()
        np.testing.assert_array_equal(
            opt_zr2.param_groups[0]["grads"][0].numpy(),
            np.zeros(2, dtype=np.float32),
        )
        opt_zr2.load_state_dict(zr_sd)
        opt_zr2.param_groups[0]["grads"][0].update(jt.array([30.0, 40.0], dtype="float32"))
        opt_zr2.clip_grad_norm(1.0, 2)
        self.assertAlmostEqual(
            float(opt_zr2.param_groups[0]["grads"][0].norm().item()), 1.0, places=4
        )

        # Mid-accumulation checkpoint with an absent parameter preserves _absent_grads
        # so resuming and calling step() does not apply weight decay to the absent param.
        ma1 = jt.array([2.0, 3.0], dtype="float32")
        ma2 = jt.array([4.0, 5.0], dtype="float32")
        opt_ma1 = jt.optim.AdamW([ma1, ma2], lr=0.1, weight_decay=0.5)
        opt_ma1.step((ma1 ** 2 + ma2 ** 2).sum())
        ma2_saved = ma2.numpy().copy()
        ma1_saved = ma1.numpy().copy()
        opt_ma1.backward((ma1 ** 2).sum())
        mid_absent_sd = opt_ma1.state_dict()
        opt_ma1.step()
        np.testing.assert_array_equal(ma2.numpy(), ma2_saved)

        mb1 = jt.array(ma1_saved)
        mb2 = jt.array(ma2_saved)
        opt_ma2 = jt.optim.AdamW([mb1, mb2], lr=0.1, weight_decay=0.5)
        opt_ma2.load_state_dict(mid_absent_sd)
        opt_ma2.step()
        np.testing.assert_array_equal(mb2.numpy(), ma2_saved)
        np.testing.assert_allclose(mb1.numpy(), ma1.numpy(), rtol=1e-6, atol=1e-6)

        # Legacy checkpoint without '_zero_grad' containing non-zero grads must NOT wipe them.
        pl = jt.array([1.0], dtype="float32")
        opt_l1 = jt.optim.SGD([pl], lr=0.1)
        opt_l1.backward((pl * 5.0).sum())
        legacy_sd = {"defaults": opt_l1.state_dict()["defaults"]}
        pl2 = jt.array([1.0], dtype="float32")
        opt_l2 = jt.optim.SGD([pl2], lr=0.1)
        opt_l2.load_state_dict(legacy_sd)
        opt_l2.step()
        np.testing.assert_allclose(pl2.numpy(), [0.5], rtol=1e-6, atol=1e-6)
        # post_step() zeroed the restored legacy grad cleanly.
        np.testing.assert_array_equal(opt_l2.param_groups[0]["grads"][0].numpy(), [0.0])

        # Manual grad written after zero_grad() survives state_dict() -> load_state_dict() -> step().
        pm = jt.array([1.0], dtype="float32")
        opt_m1 = jt.optim.SGD([pm], lr=0.1)
        opt_m1.zero_grad()
        opt_m1.param_groups[0]["grads"] = [jt.array([5.0], dtype="float32")]
        manual_sd = opt_m1.state_dict()
        self.assertFalse(manual_sd["_zero_grad"])
        pm2 = jt.array([1.0], dtype="float32")
        opt_m2 = jt.optim.SGD([pm2], lr=0.1)
        opt_m2.load_state_dict(manual_sd)
        opt_m2.step()
        np.testing.assert_allclose(pm2.numpy(), [0.5], rtol=1e-6, atol=1e-6)

        # Legacy all-zero post-step checkpoint -> clip_grad_norm -> step with absent param
        # preserves absent-grad tracking (no weight decay on absent param).
        lz1 = jt.array(saved_p1)
        lz2 = jt.array(saved_p2)
        opt_lz = jt.optim.AdamW([lz1, lz2], lr=0.1, weight_decay=0.5)
        legacy_zero_sd = {"defaults": saved_opt["defaults"]}
        opt_lz.load_state_dict(legacy_zero_sd)
        opt_lz.clip_grad_norm(1.0, 2)
        opt_lz.step((lz1 ** 2).sum())
        np.testing.assert_array_equal(lz2.numpy(), saved_p2)

        # Replacing pg["grads"] list before step() (which uses _zero_grad_lists batch path)
        # still records _zero_grad=True in state_dict() after post_step() zeros them.
        bz1 = jt.array([2.0, 3.0], dtype="float32")
        bz2 = jt.array([4.0, 5.0], dtype="float32")
        opt_bz = jt.optim.AdamW([bz1, bz2], lr=0.1, weight_decay=0.5)
        opt_bz.step((bz1 ** 2 + bz2 ** 2).sum())
        opt_bz.param_groups[0]["grads"] = [
            jt.array([1.0, 1.0], dtype="float32"),
            jt.array([1.0, 1.0], dtype="float32"),
        ]
        opt_bz.step()
        bz_sd = opt_bz.state_dict()
        self.assertTrue(bz_sd["_zero_grad"])
        bz2_saved = bz2.numpy().copy()
        bz1_r = jt.array(bz1.numpy().copy())
        bz2_r = jt.array(bz2_saved)
        opt_bz2 = jt.optim.AdamW([bz1_r, bz2_r], lr=0.1, weight_decay=0.5)
        opt_bz2.load_state_dict(bz_sd)
        opt_bz2.step((bz1_r ** 2).sum())
        np.testing.assert_array_equal(bz2_r.numpy(), bz2_saved)

    def test_clip_grad_norm_clips_manual_grads_after_zero_grad(self):
        for use_cuda in (0, 1):
            if use_cuda and not jt.has_cuda:
                continue
            with self.subTest(use_cuda=use_cuda), jt.runtime.scope(use_cuda=use_cuda):
                p = jt.array([3.0, 4.0], dtype="float32")
                opt = jt.optim.SGD([p], lr=0.1)
                opt.zero_grad()
                # Case A: replace pg["grads"] list directly.
                opt.param_groups[0]["grads"] = [jt.array([30.0, 40.0], dtype="float32")]
                opt.clip_grad_norm(1.0, 2)
                norm = float(opt.param_groups[0]["grads"][0].norm().item())
                self.assertAlmostEqual(norm, 1.0, places=4)
                opt.zero_grad()
                np.testing.assert_array_equal(
                    opt.param_groups[0]["grads"][0].numpy(),
                    np.zeros(2, dtype=np.float32),
                )

                # Case B: mutate existing grad buffer in place via .update() after zero_grad().
                opt.param_groups[0]["grads"][0].update(jt.array([30.0, 40.0], dtype="float32"))
                opt.clip_grad_norm(2.0, 2)
                norm2 = float(opt.param_groups[0]["grads"][0].norm().item())
                self.assertAlmostEqual(norm2, 2.0, places=4)
                opt.zero_grad()
                np.testing.assert_array_equal(
                    opt.param_groups[0]["grads"][0].numpy(),
                    np.zeros(2, dtype=np.float32),
                )


if __name__ == "__main__":
    unittest.main()
