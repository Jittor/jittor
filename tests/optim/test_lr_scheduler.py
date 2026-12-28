
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np
import random
from _helpers.torch_runtime import import_torch_modules, modules_available

skip_this_test = not modules_available("torch")
torch = None


def setUpModule():
    global torch
    if not skip_this_test:
        (torch,) = import_torch_modules("torch")
    
def check_equal(q,k,v,tatt,jatt):
    tq=torch.from_numpy(q)
    jq=jt.array(q)
    tk=torch.from_numpy(k)
    jk=jt.array(k)
    tv=torch.from_numpy(v)
    jv=jt.array(v)

    jatt.load_parameters(tatt.state_dict())
    ty, tw = tatt(tq, tk, tv)
    jy, jw = jatt(jq, jk, jv)
    assert np.allclose(ty.detach().numpy(), jy.numpy(), rtol=1e-3)
    assert np.allclose(tw.detach().numpy(), jw.numpy(), rtol=1e-3)

@unittest.skipIf(skip_this_test, "No Torch found")
class TestAttention(unittest.TestCase):
    def test_attention(self):
        j_opt = jt.optim.SGD([jt.array([1])], 1.0)
        t_opt = torch.optim.SGD([torch.ones([1])], 1.0)
        j_scheduler = jt.lr_scheduler.ReduceLROnPlateau(j_opt)
        t_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(t_opt)
        for i in range(100):
            loss=random.random()
            j_scheduler.step(loss)
            t_scheduler.step(loss)
            assert j_opt.lr == t_opt.state_dict()['param_groups'][0]['lr']

class TestReduceLROnPlateauGroups(unittest.TestCase):
    """A reduction must lower the shared lr exactly once, not once per group."""

    def _plateau_opt(self, n_groups):
        params = [{"params": [jt.array([1.0])]} for _ in range(n_groups)]
        opt = jt.optim.SGD(params, 1.0)
        # No group carries its own "lr", so every group falls back to the
        # optimizer-wide lr -- this is jittor's default param group layout.
        # (Drop the key explicitly: a torch-mode session installs an optimizer
        # that seeds one per group, which is a different code path.)
        for pg in opt.param_groups:
            pg.pop("lr", None)
        opt.lr = 1.0
        return opt, jt.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.1, patience=1, threshold=0.0)

    def test_shared_lr_drops_once_per_reduction(self):
        for n_groups in (1, 2, 3):
            opt, sched = self._plateau_opt(n_groups)
            sched.step(1.0)
            sched.step(1.0)
            sched.step(1.0)
            np.testing.assert_allclose(opt.lr, 0.1, rtol=1e-6)

    def test_min_lr_respected_for_shared_lr(self):
        opt, sched = self._plateau_opt(3)
        sched.min_lrs = [0.5] * 3
        sched.step(1.0)
        sched.step(1.0)
        sched.step(1.0)
        np.testing.assert_allclose(opt.lr, 0.5, rtol=1e-6)

    def test_per_group_lr_still_scales_per_group(self):
        params = [{"params": [jt.array([1.0])], "lr": 1.0},
                  {"params": [jt.array([1.0])], "lr": 2.0}]
        opt = jt.optim.SGD(params, 1.0)
        sched = jt.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.1, patience=1, threshold=0.0)
        sched.step(1.0)
        sched.step(1.0)
        sched.step(1.0)
        np.testing.assert_allclose(opt.param_groups[0]["lr"], 0.1, rtol=1e-6)
        np.testing.assert_allclose(opt.param_groups[1]["lr"], 0.2, rtol=1e-6)
        np.testing.assert_allclose(opt.lr, 1.0, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()


class TestLegacySchedulerSingleLRStore(unittest.TestCase):
    """The legacy schedulers must write one lr store per group, not two.

    ``jt.optim.LRScheduler`` (the new-style base, e.g. ``LambdaLR``) stamps an
    ``"lr"`` key into every param group at construction and never removes it.
    The legacy schedulers branch on whether that key exists, so merely having
    used a LambdaLR once flipped them from "update the shared optimizer.lr" to
    "update the shared optimizer.lr *and* every group's own lr", each from a
    different base. The two stores then drift and disagree about what the
    learning rate is -- while training silently follows the per-group one.
    """

    def _opt(self, n_groups=2, lr=1.0):
        opt = jt.optim.SGD(
            [{"params": [jt.array([1.0])]} for _ in range(n_groups)], lr)
        # jittor's default layout: no group carries its own "lr", so all of
        # them fall back to the single optimizer-wide value.
        for pg in opt.param_groups:
            pg.pop("lr", None)
        opt.lr = lr
        return opt

    def _effective(self, opt):
        # exactly what Optimizer.step reads: pg.get("lr", self.lr)
        return [float(pg.get("lr", opt.lr)) for pg in opt.param_groups]

    def test_optimizer_lr_agrees_with_the_lr_training_actually_uses(self):
        # The common recipe that triggers it: a LambdaLR warmup, then a
        # legacy scheduler for the decay.
        for name, make in (
                ("StepLR",
                 lambda o: jt.lr_scheduler.StepLR(o, step_size=1, gamma=0.5)),
                ("MultiStepLR",
                 lambda o: jt.lr_scheduler.MultiStepLR(
                     o, milestones=[1, 2], gamma=0.5)),
                ("ExponentialLR",
                 lambda o: jt.lr_scheduler.ExponentialLR(o, gamma=0.5)),
        ):
            with self.subTest(scheduler=name):
                opt = self._opt(2)
                jt.optim.LambdaLR(opt, lambda epoch: 0.5)   # warmup
                sched = make(opt)
                for _ in range(3):
                    sched.step()
                for lr in self._effective(opt):
                    self.assertAlmostEqual(
                        float(opt.lr), lr, places=9,
                        msg="%s: optimizer.lr reports %r but the optimizer "
                            "trains with %r" % (name, float(opt.lr), lr))

    def test_decay_is_applied_once_per_step_not_once_per_group(self):
        # group count must not change the trajectory
        for name, make, expect in (
                ("StepLR",
                 lambda o: jt.lr_scheduler.StepLR(o, step_size=1, gamma=0.5),
                 [1.0, 0.5, 0.25]),
                ("ExponentialLR",
                 lambda o: jt.lr_scheduler.ExponentialLR(o, gamma=0.5),
                 [1.0, 0.5, 0.25]),
        ):
            for n_groups in (1, 2, 3):
                with self.subTest(scheduler=name, groups=n_groups):
                    opt = self._opt(n_groups)
                    sched = make(opt)
                    got = []
                    for _ in range(3):
                        sched.step()
                        got.append(self._effective(opt)[0])
                    np.testing.assert_allclose(got, expect, rtol=1e-9)

    def test_closed_form_schedulers_handle_groups_added_after_decay(self):
        for make, scale in (
                (lambda opt: jt.lr_scheduler.ExponentialLR(opt, gamma=0.5),
                 lambda epoch: 0.5 ** epoch),
                (lambda opt: jt.lr_scheduler.CosineAnnealingLR(opt, T_max=4),
                 lambda epoch: (1 + np.cos(np.pi * epoch / 4)) / 2)):
            opt = self._opt(1)
            scheduler = make(opt)
            scheduler.step()
            scheduler.step()
            opt.add_param_group({"params": [jt.array([2.])], "lr": 4.})
            opt.add_param_group({"params": [jt.array([3.])], "lr": 0.2, "initial_lr": 3.})
            opt.add_param_group({"params": [jt.array([4.])]})
            opt.param_groups[-1].pop("lr", None)
            bases = np.array([1., 4., 3., 1.])
            with self.subTest(scheduler=type(scheduler).__name__):
                before = scheduler.state_dict()
                self.assertEqual(len(scheduler.get_lr()), len(opt.param_groups))
                np.testing.assert_allclose(scheduler.get_lr(), bases * scale(1))
                self.assertEqual(before, scheduler.state_dict())
                scheduler.update_lr()
                np.testing.assert_allclose(self._effective(opt), bases * scale(1))
                state = scheduler.state_dict()
                restored = make(opt)
                restored.load_state_dict(state)
                state["base_lrs"][1] = -100.
                restored.step()
                np.testing.assert_allclose(self._effective(opt), bases * scale(2))
                self.assertNotIn("lr", opt.param_groups[-1])

    def test_get_lr_returns_what_update_lr_will_set(self):
        """One get_lr contract, matching jt.optim.LRScheduler.get_lr.

        StepLR.get_lr used to return optimizer.lr with gamma never applied
        (and update_lr never called it -- it was dead code), while
        MultiStepLR.get_lr applied gamma on top of an update_lr that applied
        it again from its own separate read of optimizer.lr.

        The invariant is that ``update_lr()`` applies exactly ``get_lr()``:
        gamma lands once, and get_lr is a pure query. (This pairs get_lr with
        update_lr rather than step(), because some of these schedulers bump
        last_epoch inside step() before computing -- as torch's do too.)
        """
        for name, make in (
                ("StepLR",
                 lambda o: jt.lr_scheduler.StepLR(o, step_size=1, gamma=0.5)),
                ("MultiStepLR",
                 lambda o: jt.lr_scheduler.MultiStepLR(
                     o, milestones=[0, 1, 2], gamma=0.5)),
                ("ExponentialLR",
                 lambda o: jt.lr_scheduler.ExponentialLR(o, gamma=0.5)),
                ("CosineAnnealingLR",
                 lambda o: jt.lr_scheduler.CosineAnnealingLR(o, T_max=4)),
        ):
            with self.subTest(scheduler=name):
                opt = self._opt(2)
                sched = make(opt)
                for _ in range(3):
                    predicted = sched.get_lr()
                    self.assertEqual(len(predicted), len(opt.param_groups))
                    # a pure query: asking twice must not move the lr
                    self.assertEqual(predicted, sched.get_lr())
                    sched.update_lr()
                    np.testing.assert_allclose(
                        self._effective(opt), predicted, rtol=1e-9,
                        err_msg="%s.update_lr() did not apply exactly "
                                "get_lr()" % name)
                    sched.last_epoch = getattr(sched, "last_epoch", 0) + 1
                    if hasattr(sched, "cur_epoch"):
                        sched.cur_epoch += 1

    def test_cosine_and_multistep_last_epoch_resume_matches_uninterrupted(self):
        # CosineAnnealingLR resume (including at T_max boundary where old recurrence divided by 0).
        opt_full = self._opt(2, lr=1.0)
        sched_full = jt.lr_scheduler.CosineAnnealingLR(opt_full, T_max=10, eta_min=0.1)
        full_trace = []
        for _ in range(15):
            sched_full.step()
            full_trace.append(self._effective(opt_full))

        for resume_at in (4, 10):
            with self.subTest(scheduler="CosineAnnealingLR", resume_at=resume_at):
                opt_res = self._opt(2, lr=1.0)
                sched_res = jt.lr_scheduler.CosineAnnealingLR(
                    opt_res, T_max=10, eta_min=0.1, last_epoch=resume_at
                )
                for step_idx in range(resume_at + 1, 15):
                    sched_res.step()
                    np.testing.assert_allclose(
                        self._effective(opt_res), full_trace[step_idx], rtol=1e-9, atol=1e-12
                    )

        # MultiStepLR resume + non-shared default milestones list.
        opt_ms_full = self._opt(2, lr=1.0)
        sched_ms_full = jt.lr_scheduler.MultiStepLR(opt_ms_full, milestones=[2, 5], gamma=0.5)
        ms_trace = []
        for _ in range(8):
            sched_ms_full.step()
            ms_trace.append(self._effective(opt_ms_full))

        opt_ms_res = self._opt(2, lr=1.0)
        sched_ms_res = jt.lr_scheduler.MultiStepLR(
            opt_ms_res, milestones=[2, 5], gamma=0.5, last_epoch=3
        )
        for step_idx in range(4, 8):
            sched_ms_res.step()
            np.testing.assert_allclose(
                self._effective(opt_ms_res), ms_trace[step_idx], rtol=1e-9
            )

        s_a = jt.lr_scheduler.MultiStepLR(self._opt(1, lr=1.0))
        s_b = jt.lr_scheduler.MultiStepLR(self._opt(1, lr=1.0))
        s_a.milestones.append(7)
        self.assertEqual(s_b.milestones, [])

        # MultiStepLR preserves manual LR edits and groups added via add_param_group().
        opt_dyn = jt.optim.SGD([{"params": [jt.array([1.0])], "lr": 1.0}], lr=1.0)
        sched_dyn = jt.lr_scheduler.MultiStepLR(opt_dyn, milestones=[2], gamma=0.5)
        opt_dyn.param_groups[0]["lr"] = 0.8
        opt_dyn.add_param_group({"params": [jt.array([2.0])], "lr": 2.0})
        sched_dyn.step()  # last_epoch=0
        sched_dyn.step()  # last_epoch=1
        np.testing.assert_allclose(self._effective(opt_dyn), [0.8, 2.0], rtol=1e-9)
        sched_dyn.step()  # last_epoch=2 (milestone)
        np.testing.assert_allclose(self._effective(opt_dyn), [0.4, 1.0], rtol=1e-9)

        # LambdaLR handles C builtins without __dict__ (e.g. math.exp) and callable
        # types with read-only mappingproxy __dict__ (e.g. float), rejecting non-callables.
        import math as _math
        for fn in (_math.exp, float):
            with self.subTest(builtin_lambda=fn):
                opt_bi = self._opt(1, lr=1.0)
                sched_bi = jt.optim.LambdaLR(opt_bi, fn)
                sd_bi = sched_bi.state_dict()
                self.assertEqual(sd_bi["lr_lambdas"], [None])
                sched_bi.load_state_dict(sd_bi)
        with self.assertRaises(TypeError):
            jt.optim.LambdaLR(self._opt(1, lr=1.0), 0.5)

        # Fresh CosineAnnealingLR after LambdaLR warmup starts from the warmed LR, not old initial_lr.
        opt_wu = self._opt(2, lr=1.0)
        jt.optim.LambdaLR(opt_wu, lambda epoch: 0.5)
        cos_after = jt.lr_scheduler.CosineAnnealingLR(opt_wu, T_max=4)
        cos_after.step()
        np.testing.assert_allclose(self._effective(opt_wu), [0.5, 0.5], rtol=1e-9)

        # Direct get_lr() on MultiStepLR constructed with last_epoch on a milestone must not double-decay.
        opt_ms_hit = self._opt(1, lr=1.0)
        ms_hit = jt.lr_scheduler.MultiStepLR(opt_ms_hit, milestones=[2, 5], gamma=0.5, last_epoch=2)
        np.testing.assert_allclose(ms_hit.get_lr(), [0.5], rtol=1e-9)
        ms_hit.update_lr()
        np.testing.assert_allclose(self._effective(opt_ms_hit), [0.5], rtol=1e-9)

    def test_native_and_legacy_scheduler_state_dict_roundtrip(self):
        import tempfile
        from pathlib import Path

        class _StatefulScale:
            def __init__(self, rate):
                self.rate = rate
            def __call__(self, epoch):
                return self.rate ** epoch

        # 1. Native jt.optim.LambdaLR checkpoint (including pickle/jt.save with lambda + stateful callable).
        opt1 = self._opt(2, lr=1.0)
        s1 = jt.optim.LambdaLR(opt1, [lambda e: 0.9 ** e, _StatefulScale(0.5)])
        for _ in range(4):
            s1.step()
        saved = s1.state_dict()
        self.assertNotIn("optimizer", saved)
        self.assertEqual(saved["lr_lambdas"], [None, {"rate": 0.5}])

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "sched.pkl"
            jt.save(saved, ckpt)
            reloaded = jt.load(ckpt)

        opt2 = self._opt(2, lr=1.0)
        target_callable = _StatefulScale(0.99)
        s2 = jt.optim.LambdaLR(opt2, [lambda e: 0.9 ** e, target_callable])
        s2.load_state_dict(reloaded)
        self.assertIs(s2.optimizer, opt2)
        self.assertEqual(target_callable.rate, 0.5)
        self.assertEqual(s2.get_last_lr(), s1.get_last_lr())
        for _ in range(3):
            s1.step()
            s2.step()
            np.testing.assert_allclose(self._effective(opt2), self._effective(opt1), rtol=1e-9)

        # Missing _last_lr in loaded state dict falls back cleanly without crashing.
        reloaded_no_last = dict(reloaded)
        reloaded_no_last.pop("_last_lr", None)
        s2.load_state_dict(reloaded_no_last)
        self.assertEqual(len(s2.get_last_lr()), 2)

        # 2. All legacy schedulers round-trip state_dict cleanly.
        for name, make in (
            ("CosineAnnealingLR", lambda o: jt.lr_scheduler.CosineAnnealingLR(o, T_max=8, eta_min=0.05)),
            ("ExponentialLR", lambda o: jt.lr_scheduler.ExponentialLR(o, gamma=0.8)),
            ("StepLR", lambda o: jt.lr_scheduler.StepLR(o, step_size=2, gamma=0.5)),
            ("MultiStepLR", lambda o: jt.lr_scheduler.MultiStepLR(o, milestones=[2, 5], gamma=0.5)),
        ):
            with self.subTest(legacy_roundtrip=name):
                o_a = self._opt(2, lr=1.0)
                o_b = self._opt(2, lr=1.0)
                sc_a = make(o_a)
                sc_b = make(o_b)
                for _ in range(3):
                    sc_a.step()
                o_b.load_state_dict(o_a.state_dict())
                sc_b.load_state_dict(sc_a.state_dict())
                self.assertIs(sc_b.optimizer, o_b)
                for _ in range(4):
                    sc_a.step()
                    sc_b.step()
                    np.testing.assert_allclose(self._effective(o_b), self._effective(o_a), rtol=1e-9)

        # ReduceLROnPlateau state_dict round-trip.
        o_p1 = self._opt(1, lr=1.0)
        o_p2 = self._opt(1, lr=1.0)
        p1 = jt.lr_scheduler.ReduceLROnPlateau(o_p1, factor=0.5, patience=2, threshold=0.0)
        p2 = jt.lr_scheduler.ReduceLROnPlateau(o_p2, factor=0.5, patience=2, threshold=0.0)
        for v in (1.0, 1.0, 1.0):
            p1.step(v)
        o_p2.load_state_dict(o_p1.state_dict())
        p2.load_state_dict(p1.state_dict())
        p1.step(1.0)
        p2.step(1.0)
        np.testing.assert_allclose(self._effective(o_p2), self._effective(o_p1), rtol=1e-9)
