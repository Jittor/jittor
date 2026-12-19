"""Historical Jittor learning-rate scheduler contracts."""

# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers:
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************

import bisect
import copy
import jittor as jt
from jittor.optim import Optimizer
import math


def _legacy_state_dict(scheduler):
    return {
        key: copy.deepcopy(value)
        for key, value in scheduler.__dict__.items()
        if key != "optimizer"
    }


def _legacy_load_state_dict(scheduler, state_dict):
    if not isinstance(state_dict, dict):
        raise TypeError("scheduler state_dict must be a dictionary")
    scheduler.__dict__.update(
        {
            key: copy.deepcopy(value)
            for key, value in state_dict.items()
            if key != "optimizer"
        }
    )


def _effective_lr(optimizer, param_group):
    """The lr this param group actually trains with.

    Mirrors ``Optimizer.step``, which reads ``pg.get("lr", self.lr)``: a group
    without its own ``"lr"`` key shares the single optimizer-wide value. Every
    scheduler in this module reads through here so that "the current lr" has
    one definition instead of one per class.
    """
    lr = param_group.get("lr")
    return float(optimizer.lr if lr is None else lr)


def _apply_lrs(optimizer, new_lrs):
    """Write each group's new lr back to wherever that group reads it from.

    This is the whole fix for the two-scheduler cross-contamination. The
    schedulers here used to write **both** stores on every update: first
    ``optimizer.lr *= gamma``, then ``pg["lr"] *= gamma`` for any group that
    happened to have its own key. Whether a group had that key depended on
    history -- constructing any new-style :class:`jittor.optim.LRScheduler`
    (``LambdaLR``) stamps ``"lr"`` into every param group and never removes it.
    So after a LambdaLR warmup the two stores decayed from different bases and
    drifted apart: ``optimizer.lr`` would report 0.25 while the optimizer was
    training with 0.125.

    Writing one store per group keeps them in agreement no matter what ran
    before. Groups that share ``optimizer.lr`` collapse to a single write, so a
    reduction is applied once rather than once per group.
    """
    groups = optimizer.param_groups
    shared = [lr for pg, lr in zip(groups, new_lrs) if pg.get("lr") is None]
    for pg, lr in zip(groups, new_lrs):
        if pg.get("lr") is not None:
            pg["lr"] = lr
    if shared:
        # One shared value has to satisfy every sharing group, so keep the
        # largest candidate (this is what min_lr floors need).
        optimizer.lr = max(shared)
    elif new_lrs and all(lr == new_lrs[0] for lr in new_lrs):
        # No group reads optimizer.lr any more, but it is still the documented
        # way to ask "what is the learning rate". Keep it truthful while there
        # is one unambiguous answer, instead of letting it go stale.
        optimizer.lr = new_lrs[0]


class ReduceLROnPlateau(object):
    def __init__(self, optimizer, mode='min', factor=0.1, patience=10, verbose=False, threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-8):
        if factor >= 1.0:
            raise ValueError("factor should be < 1.0.")
        if not isinstance(optimizer, Optimizer):
            raise TypeError('{} is not an Optimizer'.format(type(optimizer).__name__))
        if mode not in {'min', 'max'}:
            raise ValueError('mode ' + mode + ' is unknown!')
        if threshold_mode not in {'rel', 'abs'}:
            raise ValueError('threshold mode ' + threshold_mode + ' is unknown!')

        if isinstance(min_lr, list) or isinstance(min_lr, tuple):
            if len(min_lr) != len(optimizer.param_groups):
                raise ValueError("expected {} min_lrs, got {}".format(len(optimizer.param_groups), len(min_lr)))
            self.min_lrs = list(min_lr)
        else:
            self.min_lrs = [min_lr] * len(optimizer.param_groups)
        self.factor = factor
        self.optimizer = optimizer
        self.patience = patience
        self.verbose = verbose
        self.cooldown = cooldown
        self.n_cd = 0
        self.mode = mode
        self.threshold = threshold
        self.threshold_mode = threshold_mode
        self.loss_best = None
        self.n_bad = 0
        self.eps = eps
        self.last_epoch = 0
        self.loss_best = math.inf if mode=="min" else -math.inf
        
    def step(self, loss, epoch=None):
        # convert `metrics` to float, in case it's a zero-dim Tensor
        loss_now = float(loss)
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        if self.better(loss_now, self.loss_best):
            self.loss_best = loss_now
            self.n_bad = 0
        else:
            self.n_bad += 1

        if self.n_cd > 0:
            self.n_cd -= 1
            self.n_bad = 0

        if self.n_bad > self.patience:
            self.update_lr(epoch)
            self.n_cd = self.cooldown
            self.n_bad = 0
            
    def update_lr(self, epoch):
        opt = self.optimizer
        new_lrs = []
        for i, param_group in enumerate(opt.param_groups):
            old_lr = _effective_lr(opt, param_group)
            new_lr = max(old_lr * self.factor, self.min_lrs[i])
            if old_lr - new_lr <= self.eps:
                new_lr = old_lr          # change too small to be worth making
            elif self.verbose:
                print('Epoch {:5d}: reducing learning rate of group {} from {:.4e} to {:.4e}.'.format(epoch, i, old_lr, new_lr))
            new_lrs.append(new_lr)
        _apply_lrs(opt, new_lrs)

    def better(self, a, b):
        if self.mode == 'min' and self.threshold_mode == 'rel':
            save = 1.0 - self.threshold
            return a < b * save
        elif self.mode == 'min' and self.threshold_mode == 'abs':
            return a < b - self.threshold
        elif self.mode == 'max' and self.threshold_mode == 'rel':
            save = self.threshold + 1.0
            return a > b * save
        else:
            return a > b + self.threshold

    def state_dict(self):
        return _legacy_state_dict(self)

    def load_state_dict(self, state_dict):
        _legacy_load_state_dict(self, state_dict)


class CosineAnnealingLR(object):
    """Cosine annealing learning-rate scheduler.

    When resuming via ``last_epoch >= 0``, each param group's ``"initial_lr"``
    is used as its base LR when present (otherwise the group's current effective
    LR). When resuming from a saved optimizer whose LR is already decayed, use
    ``state_dict()`` / ``load_state_dict()`` (or supply ``"initial_lr"``).
    """

    def __init__(self, optimizer, T_max, eta_min=0, last_epoch=-1):
        if T_max <= 0:
            raise ValueError("T_max must be positive, got {}".format(T_max))
        self.T_max = T_max
        self.eta_min = eta_min
        self.optimizer = optimizer
        self.last_epoch = last_epoch
        # One base lr per group, read through the single _effective_lr rule.
        # (Was: a separate self.base_lr for optimizer.lr plus a self.base_lr_pg
        # list, which is what let the two stores decay independently.)
        self.base_lrs = [
            float(pg["initial_lr"])
            if (last_epoch >= 0 and "initial_lr" in pg)
            else _effective_lr(optimizer, pg)
            for pg in optimizer.param_groups
        ]

    def _next_lr(self, base_lr, now_lr=None):
        del now_lr
        return (
            self.eta_min
            + (base_lr - self.eta_min)
            * (1.0 + math.cos(math.pi * self.last_epoch / self.T_max))
            / 2.0
        )

    def get_lr(self):
        """The lr each param group will train with after the next update.

        Same contract as :meth:`jittor.optim.LRScheduler.get_lr`: no arguments,
        one value per param group, and exactly what ``step()`` goes on to set.
        """
        opt = self.optimizer
        base_lrs = list(self.base_lrs)
        if len(base_lrs) < len(opt.param_groups):
            for pg in opt.param_groups[len(base_lrs):]:
                base_lrs.append(
                    float(pg["initial_lr"]) if "initial_lr" in pg else _effective_lr(opt, pg)
                )
        return [
            self.eta_min
            + (base - self.eta_min)
            * (1.0 + math.cos(math.pi * self.last_epoch / self.T_max))
            / 2.0
            for base in base_lrs[: len(opt.param_groups)]
        ]

    def step(self):
        self.last_epoch += 1
        self.update_lr()

    def update_lr(self):
        opt = self.optimizer
        if len(self.base_lrs) < len(opt.param_groups):
            for pg in opt.param_groups[len(self.base_lrs):]:
                self.base_lrs.append(
                    float(pg["initial_lr"]) if "initial_lr" in pg else _effective_lr(opt, pg)
                )
        _apply_lrs(opt, self.get_lr())

    def state_dict(self):
        return _legacy_state_dict(self)

    def load_state_dict(self, state_dict):
        _legacy_load_state_dict(self, state_dict)


class ExponentialLR(object):
    """ learning rate is multiplied by gamma in each step.
    """
    def __init__(self, optimizer, gamma, last_epoch=-1):
        self.optimizer = optimizer
        self.gamma = gamma
        self.last_epoch = last_epoch
        self.base_lrs = [_effective_lr(optimizer, pg)
                         for pg in optimizer.param_groups]

    def get_lr(self):
        """The lr each param group will train with after the next update."""
        if self.last_epoch == 0:
            return list(self.base_lrs)
        return [base * self.gamma ** self.last_epoch for base in self.base_lrs]

    def step(self):
        self.last_epoch += 1
        self.update_lr()

    def update_lr(self):
        _apply_lrs(self.optimizer, self.get_lr())

    def state_dict(self):
        return _legacy_state_dict(self)

    def load_state_dict(self, state_dict):
        _legacy_load_state_dict(self, state_dict)


class StepLR(object):
    def __init__(self, optimizer, step_size, gamma=0.1, last_epoch=-1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.last_epoch = last_epoch
        self.cur_epoch = 0

    def get_gamma(self):
        if self.last_epoch < 0:
            if (self.cur_epoch != 0 and (self.cur_epoch + 1) % self.step_size == 0):
                return self.gamma
        else:
            if (self.cur_epoch + 1 + self.last_epoch) % self.step_size == 0:
                return self.gamma
        return 1.

    def get_lr(self):
        """The lr each param group will train with after the next update.

        Was ``return self.optimizer.lr`` -- dead code that ignored ``gamma``
        entirely and that ``update_lr`` never called, while the same method on
        MultiStepLR *did* apply gamma. Both now mean the same thing and both
        are what ``step()`` actually applies.
        """
        gamma = self.get_gamma()
        opt = self.optimizer
        return [_effective_lr(opt, pg) * gamma for pg in opt.param_groups]

    def step(self):
        self.update_lr()
        self.cur_epoch += 1

    def update_lr(self):
        _apply_lrs(self.optimizer, self.get_lr())

    def state_dict(self):
        return _legacy_state_dict(self)

    def load_state_dict(self, state_dict):
        _legacy_load_state_dict(self, state_dict)


class MultiStepLR(object):
    """Decays each param group's LR by ``gamma`` whenever ``last_epoch`` hits a milestone.

    Normal stepping is purely incremental over each group's current effective LR,
    preserving manual LR edits and groups added later via ``add_param_group``.
    When constructed with ``last_epoch >= 0`` on a fresh optimizer holding base
    LRs, the first update applies any milestones already passed (``<= last_epoch``).
    When resuming an optimizer whose LR is already decayed, restore via
    ``state_dict()`` / ``load_state_dict()``.
    """

    def __init__(self, optimizer, milestones=(), gamma=0.1, last_epoch=-1):
        self.optimizer = optimizer
        self.milestones = list(milestones)
        self.gamma = gamma
        self.last_epoch = last_epoch
        self._resume_from_epoch = last_epoch if last_epoch >= 0 else None

    def get_gamma(self):
        if (self.last_epoch in self.milestones):
            return self.gamma
        return 1.0

    def get_lr(self):
        """The lr each param group will train with after the next update.

        ``get_lr`` applied gamma and ``update_lr`` applied it again from a
        separate read of ``optimizer.lr``; ``update_lr`` now goes through this
        method, so gamma is applied exactly once per step.
        """
        resume_epoch = getattr(self, "_resume_from_epoch", None)
        if resume_epoch is not None:
            passed = sorted(set(m for m in self.milestones if m >= 0))
            decays = bisect.bisect_right(passed, self.last_epoch)
            scale = self.gamma ** decays
        else:
            scale = self.get_gamma()
        opt = self.optimizer
        return [_effective_lr(opt, pg) * scale for pg in opt.param_groups]

    def step(self):
        self.last_epoch += 1
        self.update_lr()

    def update_lr(self):
        new_lrs = self.get_lr()
        self._resume_from_epoch = None
        _apply_lrs(self.optimizer, new_lrs)

    def state_dict(self):
        return _legacy_state_dict(self)

    def load_state_dict(self, state_dict):
        _legacy_load_state_dict(self, state_dict)
