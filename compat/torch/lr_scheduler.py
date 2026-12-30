"""Torch-compatible learning-rate schedulers for Jittor optimizers."""

import jittor as jt

from .context import registry_for
from .fidelity import Fidelity, register_api_bindings
from ..diagnostics import EXPECTED, swallowed

import math as _math
from collections import Counter
from typing import Any, cast

def _base_lrs(opt):
    out = []
    for pg in getattr(opt, "param_groups", []) or []:
        out.append(pg.get("lr", getattr(opt, "lr", 0.0)))
    return out or [getattr(opt, "lr", 0.0)]

def _set_lrs(opt, lrs):
    for pg, lr in zip(getattr(opt, "param_groups", []) or [], lrs):
        pg["lr"] = lr
    try: opt.lr = lrs[0]
    except (AttributeError, TypeError) as exc: swallowed("torch/lr_scheduler.py _set_lrs: opt.lr = lrs[0]", exc)

class _enable_get_lr_call:
    """Context manager matching ``torch.optim.lr_scheduler._enable_get_lr_call``."""

    def __init__(self, o):
        self.o = o

    def __enter__(self):
        self.o._get_lr_called_within_step = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.o._get_lr_called_within_step = False
        return False

class LRScheduler:
    _get_lr_called_within_step = False
    _is_initial = False

    def __init__(self, optimizer, last_epoch=-1, verbose=False):
        self.optimizer = optimizer
        self.verbose = verbose
        for index, group in enumerate(optimizer.param_groups):
            if last_epoch == -1:
                initial_lr = group["lr"]
                if isinstance(initial_lr, jt.Var):
                    initial_lr = initial_lr.clone()
                group.setdefault("initial_lr", initial_lr)
            elif "initial_lr" not in group:
                raise KeyError(
                    f"param 'initial_lr' is not specified in param_groups[{index}] "
                    "when resuming scheduler with last_epoch >= 0"
                )
        self.base_lrs = [
            group["initial_lr"].clone() if isinstance(group["initial_lr"], jt.Var)
            else group["initial_lr"] for group in optimizer.param_groups
        ]
        self.last_epoch = last_epoch
        self._initial_step()

    def _initial_step(self):
        self._step_count = 0
        self._is_initial = True
        try:
            self.step()
        finally:
            del self._is_initial

    def get_lr(self):
        return list(self.base_lrs)
    def get_last_lr(self):
        last = getattr(self, "_last_lr", None)
        return list(_base_lrs(self.optimizer) if last is None else last)
    def state_dict(self):
        return {k: v for k, v in self.__dict__.items()
                if k not in ("optimizer", "_is_initial")}
    def load_state_dict(self, sd):
        self.__dict__.update({k: v for k, v in sd.items() if k != "optimizer"})
        if "_last_lr" not in sd or getattr(self, "_last_lr", None) is None:
            self._last_lr = _base_lrs(self.optimizer)
    def step(self, epoch=None):
        self._step_count += 1
        with _enable_get_lr_call(self):
            if epoch is None:
                self.last_epoch += 1
                lrs = self.get_lr()
            else:
                self.last_epoch = epoch
                closed = getattr(self, "_get_closed_form_lr", None)
                lrs = closed() if closed is not None else self.get_lr()
        _set_lrs(self.optimizer, lrs)
        self._last_lr = _base_lrs(self.optimizer)

def _lambda_state_dict(scheduler):
    from types import FunctionType
    state = {k: v for k, v in scheduler.__dict__.items()
             if k not in ("optimizer", "lr_lambdas", "_is_initial")}
    state["lr_lambdas"] = [
        None if isinstance(fn, FunctionType) else fn.__dict__.copy()
        for fn in scheduler.lr_lambdas
    ]
    return state

def _load_lambda_state_dict(scheduler, state):
    # Keep the receiving callables and the caller's checkpoint dictionary intact.
    lambda_states = state["lr_lambdas"]
    scheduler.__dict__.update(
        {k: v for k, v in state.items() if k not in ("optimizer", "lr_lambdas")}
    )
    for index, attrs in enumerate(lambda_states):
        if attrs is not None:
            scheduler.lr_lambdas[index].__dict__.update(attrs)
    if "_last_lr" not in state or getattr(scheduler, "_last_lr", None) is None:
        scheduler._last_lr = _base_lrs(scheduler.optimizer)

def _lr_lambdas(optimizer, lr_lambda):
    n = len(optimizer.param_groups)
    if isinstance(lr_lambda, (list, tuple)):
        if len(lr_lambda) != n:
            raise ValueError(f"Expected {n} lr_lambdas, but got {len(lr_lambda)}")
        return list(lr_lambda)
    return [lr_lambda] * n

class LambdaLR(LRScheduler):
    def __init__(self, optimizer, lr_lambda, last_epoch=-1, verbose=False):
        self.lr_lambdas = _lr_lambdas(optimizer, lr_lambda)
        super().__init__(optimizer, last_epoch, verbose)
    def state_dict(self):
        return _lambda_state_dict(self)
    def load_state_dict(self, sd):
        _load_lambda_state_dict(self, sd)
    def get_lr(self):
        return [b * fn(self.last_epoch) for b, fn in zip(self.base_lrs, self.lr_lambdas)]

class MultiplicativeLR(LRScheduler):
    def __init__(self, optimizer, lr_lambda, last_epoch=-1, verbose=False):
        self.lr_lambdas = _lr_lambdas(optimizer, lr_lambda)
        for fn in self.lr_lambdas:
            if not callable(fn):
                raise TypeError(f"lr_lambda should be a function, but got {type(fn).__name__}")
        super().__init__(optimizer, last_epoch, verbose)
    def state_dict(self):
        return _lambda_state_dict(self)
    def load_state_dict(self, sd):
        _load_lambda_state_dict(self, sd)
    def get_lr(self):
        current_lrs = _base_lrs(self.optimizer)
        if self._is_initial or self.last_epoch == 0:
            return current_lrs
        return [lr * fn(self.last_epoch) for lr, fn in zip(current_lrs, self.lr_lambdas)]

class ConstantLR(LRScheduler):
    def __init__(self, optimizer, factor=1.0/3, total_iters=5, last_epoch=-1, verbose=False):
        self.factor = factor; self.total_iters = total_iters
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        cur = _base_lrs(self.optimizer)
        if self.last_epoch == 0: return [lr * self.factor for lr in cur]
        if self.last_epoch != self.total_iters: return cur
        return [lr / self.factor for lr in cur] if self.factor else list(self.base_lrs)
    def _get_closed_form_lr(self):
        f = self.factor if self.last_epoch < self.total_iters else 1.0
        return [b * f for b in self.base_lrs]

class LinearLR(LRScheduler):
    def __init__(self, optimizer, start_factor=1.0/3, end_factor=1.0, total_iters=5,
                 last_epoch=-1, verbose=False):
        self.start_factor = start_factor; self.end_factor = end_factor
        self.total_iters = total_iters; self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        cur = _base_lrs(self.optimizer)
        if self.last_epoch == 0: return [lr * self.start_factor for lr in cur]
        if self.last_epoch > self.total_iters or not self.total_iters: return cur
        d = self.end_factor - self.start_factor
        prev_f = self.start_factor + d * (self.last_epoch - 1) / self.total_iters
        cur_f = self.start_factor + d * self.last_epoch / self.total_iters
        return [lr * (cur_f / prev_f) for lr in cur] if prev_f else [b * cur_f for b in self.base_lrs]
    def _get_closed_form_lr(self):
        t = min(max(self.last_epoch, 0), self.total_iters)
        f = self.start_factor + (self.end_factor - self.start_factor) * (t / self.total_iters if self.total_iters else 1.0)
        return [b * f for b in self.base_lrs]

class StepLR(LRScheduler):
    def __init__(self, optimizer, step_size, gamma=0.1, last_epoch=-1, verbose=False):
        self.step_size = step_size; self.gamma = gamma
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        if self.last_epoch == 0 or self.last_epoch % self.step_size: return _base_lrs(self.optimizer)
        return [lr * self.gamma for lr in _base_lrs(self.optimizer)]
    def _get_closed_form_lr(self):
        return [b * self.gamma ** (self.last_epoch // self.step_size) for b in self.base_lrs]

class MultiStepLR(LRScheduler):
    def __init__(self, optimizer, milestones, gamma=0.1, last_epoch=-1, verbose=False):
        self.milestones, self.gamma = Counter(milestones), gamma
        super().__init__(optimizer, last_epoch, verbose)
    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.milestones = Counter(self.milestones)  # Torch counts or legacy Jittor list
    def get_lr(self):
        count = self.milestones[self.last_epoch]
        return [lr * self.gamma ** count for lr in _base_lrs(self.optimizer)] if count else _base_lrs(self.optimizer)
    def _get_closed_form_lr(self):
        n = sum(count for epoch, count in self.milestones.items() if epoch <= self.last_epoch)
        return [b * self.gamma ** n for b in self.base_lrs]

class ExponentialLR(LRScheduler):
    def __init__(self, optimizer, gamma, last_epoch=-1, verbose=False):
        self.gamma = gamma; self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        return _base_lrs(self.optimizer) if self.last_epoch == 0 else [lr * self.gamma for lr in _base_lrs(self.optimizer)]
    def _get_closed_form_lr(self):
        return [b * self.gamma ** max(self.last_epoch, 0) for b in self.base_lrs]

class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1, verbose=False):
        self.T_max = T_max; self.eta_min = eta_min
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        cur = _base_lrs(self.optimizer)
        if self.last_epoch == 0:
            return cur
        if self._step_count == 1 and self.last_epoch > 0:
            return self._get_closed_form_lr()
        if (self.last_epoch - 1 - self.T_max) % (2 * self.T_max) == 0:
            return [lr + (b - self.eta_min) * (1 - _math.cos(_math.pi / self.T_max)) / 2
                    for b, lr in zip(self.base_lrs, cur)]
        ratio = (1 + _math.cos(_math.pi * self.last_epoch / self.T_max)) / (
            1 + _math.cos(_math.pi * (self.last_epoch - 1) / self.T_max))
        return [ratio * (lr - self.eta_min) + self.eta_min for lr in cur]
    def _get_closed_form_lr(self):
        e = max(self.last_epoch, 0)
        return [self.eta_min + (b - self.eta_min) * (1 + _math.cos(_math.pi * e / self.T_max)) / 2
                for b in self.base_lrs]

class CosineAnnealingWarmRestarts(LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0.0, last_epoch=-1, verbose=False):
        if T_0 <= 0 or not isinstance(T_0, int):
            raise ValueError(f"Expected positive integer T_0, but got {T_0}")
        if T_mult < 1 or not isinstance(T_mult, int):
            raise ValueError(f"Expected integer T_mult >= 1, but got {T_mult}")
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = float(eta_min)
        self.T_cur = last_epoch
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)

    def get_lr(self):
        return [
            self.eta_min + (b - self.eta_min) * (1.0 + _math.cos(_math.pi * self.T_cur / self.T_i)) / 2.0
            for b in self.base_lrs
        ]

    def step(self, epoch=None):
        if epoch is None and self.last_epoch < 0:
            epoch = 0
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.T_cur = self.T_cur - self.T_i
                self.T_i = self.T_i * self.T_mult
        else:
            if epoch < 0:
                raise ValueError(f"Expected non-negative epoch, but got {epoch}")
            if epoch >= self.T_0:
                if self.T_mult == 1:
                    self.T_cur = epoch % self.T_0
                    self.T_i = self.T_0
                else:
                    n = int(_math.log((epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
                    self.T_cur = epoch - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
                    self.T_i = self.T_0 * (self.T_mult ** n)
            else:
                self.T_i = self.T_0
                self.T_cur = epoch
        self.last_epoch = _math.floor(epoch)
        self._last_lr = self.get_lr()
        _set_lrs(self.optimizer, self._last_lr)

class PolynomialLR(LRScheduler):
    def __init__(self, optimizer, total_iters=5, power=1.0, last_epoch=-1, verbose=False):
        self.total_iters = total_iters; self.power = power
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        cur = _base_lrs(self.optimizer)
        if self.last_epoch == 0 or self.last_epoch > self.total_iters or not self.total_iters:
            return cur
        decay = ((1.0 - self.last_epoch / self.total_iters) / (
            1.0 - (self.last_epoch - 1) / self.total_iters)) ** self.power
        return [lr * decay for lr in cur]
    def _get_closed_form_lr(self):
        t = min(max(self.last_epoch, 0), self.total_iters)
        f = (1 - t / self.total_iters) ** self.power if self.total_iters else 1.0
        return [b * f for b in self.base_lrs]

def _list_for_groups(value, n, name):
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name} length {len(value)} does not match optimizer param groups {n}")
        return [float(v) for v in value]
    return [float(value)] * n

class OneCycleLR(LRScheduler):
    def __init__(self, optimizer, max_lr, total_steps=None, epochs=None, steps_per_epoch=None,
                 pct_start=0.3, anneal_strategy="cos", cycle_momentum=True,
                 base_momentum=0.85, max_momentum=0.95, div_factor=25.0,
                 final_div_factor=1e4, three_phase=False, last_epoch=-1, verbose=False):
        if total_steps is None:
            if epochs is None or steps_per_epoch is None:
                raise ValueError("OneCycleLR requires total_steps or both epochs and steps_per_epoch")
            total_steps = int(epochs) * int(steps_per_epoch)
        self.total_steps = int(total_steps)
        if self.total_steps <= 0:
            raise ValueError("OneCycleLR total_steps must be positive")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("OneCycleLR anneal_strategy must be 'cos' or 'linear'")
        self.pct_start = float(pct_start)
        self.anneal_strategy = anneal_strategy
        self.cycle_momentum = bool(cycle_momentum)
        self.three_phase = bool(three_phase)
        self.div_factor = float(div_factor)
        self.final_div_factor = float(final_div_factor)
        pgs = getattr(optimizer, "param_groups", []) or []
        n = len(pgs or [None])
        if last_epoch == -1:
            self.max_lrs = _list_for_groups(max_lr, n, "max_lr")
            self.base_lrs = [lr / self.div_factor for lr in self.max_lrs]
            self.min_lrs = [lr / self.final_div_factor for lr in self.base_lrs]
            self.base_momentums = _list_for_groups(base_momentum, n, "base_momentum")
            self.max_momentums = _list_for_groups(max_momentum, n, "max_momentum")
            for pg, lr, max_lr_v, min_lr, base_m, max_m in zip(
                pgs, self.base_lrs, self.max_lrs, self.min_lrs,
                self.base_momentums, self.max_momentums,
            ):
                pg["initial_lr"] = lr
                pg["max_lr"] = max_lr_v
                pg["min_lr"] = min_lr
                if self.cycle_momentum:
                    pg["base_momentum"] = base_m
                    pg["max_momentum"] = max_m
        else:
            required = ("initial_lr", "max_lr", "min_lr")
            if self.cycle_momentum:
                required = required + ("base_momentum", "max_momentum")
            for idx, pg in enumerate(pgs):
                for key in required:
                    if key not in pg:
                        raise KeyError(
                            f"param '{key}' is not specified in param_groups[{idx}] "
                            "when resuming an optimizer"
                        )
            self.max_lrs = [float(pg["max_lr"]) for pg in pgs] if pgs else _list_for_groups(max_lr, n, "max_lr")
            self.base_lrs = [float(pg["initial_lr"]) for pg in pgs] if pgs else [m / self.div_factor for m in self.max_lrs]
            self.min_lrs = [float(pg["min_lr"]) for pg in pgs] if pgs else [b / self.final_div_factor for b in self.base_lrs]
            if self.cycle_momentum:
                self.base_momentums = [float(pg["base_momentum"]) for pg in pgs] if pgs else _list_for_groups(base_momentum, n, "base_momentum")
                self.max_momentums = [float(pg["max_momentum"]) for pg in pgs] if pgs else _list_for_groups(max_momentum, n, "max_momentum")
            else:
                self.base_momentums = _list_for_groups(base_momentum, n, "base_momentum")
                self.max_momentums = _list_for_groups(max_momentum, n, "max_momentum")
        super().__init__(optimizer, last_epoch, verbose)

    def _anneal(self, start, end, pct):
        pct = float(pct)
        if self.anneal_strategy == "linear":
            return start + (end - start) * pct
        return end + (start - end) / 2.0 * (1.0 + _math.cos(_math.pi * pct))

    def _phases(self):
        first_end = self.pct_start * self.total_steps - 1
        last_end = self.total_steps - 1
        if self.three_phase:
            second_end = first_end * 2
            return [
                (first_end, self.base_lrs, self.max_lrs, self.max_momentums, self.base_momentums),
                (second_end, self.max_lrs, self.base_lrs, self.base_momentums, self.max_momentums),
                (last_end, self.base_lrs, self.min_lrs, self.max_momentums, self.max_momentums),
            ]
        return [
            (first_end, self.base_lrs, self.max_lrs, self.max_momentums, self.base_momentums),
            (last_end, self.max_lrs, self.min_lrs, self.base_momentums, self.max_momentums),
        ]

    def get_lr(self):
        step_num = self.last_epoch
        if step_num > self.total_steps:
            raise ValueError(
                f"Tried to step {step_num} times. The specified number of total steps is {self.total_steps}"
            )
        start_step = 0.0
        phases = self._phases()
        for index, phase in enumerate(phases):
            # Torch permits the final call at total_steps and extrapolates
            # the last phase; the next call exceeds the schedule's budget.
            if step_num <= phase[0] or index == len(phases) - 1:
                selected = phase
                break
            start_step = phase[0]
        end_step, start_lrs, end_lrs, start_moms, end_moms = selected
        denom = end_step - start_step
        pct = (step_num - start_step) / denom
        lrs = [self._anneal(s, e, pct) for s, e in zip(start_lrs, end_lrs)]
        if self.cycle_momentum:
            moms = [self._anneal(s, e, pct) for s, e in zip(start_moms, end_moms)]
            for pg, mom in zip(getattr(self.optimizer, "param_groups", []) or [], moms):
                if "betas" in pg:
                    b0, b1 = pg.get("betas", (mom, 0.999))
                    pg["betas"] = (mom, b1)
                elif hasattr(self.optimizer, "betas"):
                    b0, b1 = getattr(self.optimizer, "betas", (mom, 0.999))
                    pg["betas"] = (mom, b1)
                else:
                    pg["momentum"] = mom
        return lrs

class SequentialLR(LRScheduler):
    def __init__(self, optimizer, schedulers, milestones, last_epoch=-1, verbose=False):
        self.optimizer = optimizer
        self._scheds = list(schedulers)
        self._milestones = list(milestones)
        self.last_epoch = last_epoch + 1
        # Restore optimizer LRs to initial_lr, undo each child scheduler's
        # initial step (preserving any resumed last_epoch progress), and
        # re-activate the first child scheduler, matching PyTorch's SequentialLR.
        initial_lrs = []
        for group in getattr(optimizer, "param_groups", []) or []:
            if "initial_lr" in group:
                init_lr = group["initial_lr"]
                group["lr"] = init_lr.clone() if isinstance(init_lr, jt.Var) else init_lr
            initial_lrs.append(group.get("lr", getattr(optimizer, "lr", 0.0)))
        if initial_lrs:
            _set_lrs(optimizer, initial_lrs)

        def _undo_initial_step(sched):
            subs = getattr(sched, "_scheds", None)
            if subs is not None:
                for sub in subs:
                    _undo_initial_step(sub)
            else:
                if hasattr(sched, "last_epoch"):
                    sched.last_epoch -= 1
                if hasattr(sched, "_step_count"):
                    sched._step_count = max(0, int(sched._step_count) - 1)

        for scheduler in self._scheds:
            _undo_initial_step(scheduler)
        if hasattr(self._scheds[0], "_initial_step"):
            self._scheds[0]._initial_step()
        else:
            self._scheds[0].step(0)
        self._last_lr = list(self._scheds[0].get_last_lr())
    def step(self, epoch=None):
        self.last_epoch += 1
        idx = sum(1 for m in self._milestones if m <= self.last_epoch)
        sch = self._scheds[idx]
        if idx > 0 and self._milestones[idx - 1] == self.last_epoch:
            sch.step(0)
        else:
            sch.step()
        self._last_lr = sch.get_last_lr()
    def get_last_lr(self):
        return list(getattr(self, "_last_lr", _base_lrs(self.optimizer)))

    def state_dict(self):
        state = super().state_dict()
        state.pop("_scheds")
        state["_schedulers"] = [scheduler.state_dict() for scheduler in self._scheds]
        return state

    def load_state_dict(self, sd):
        state = dict(sd)
        legacy = state.pop("_scheds", None)
        children = state.pop("_schedulers", legacy)
        if children is not None:
            if len(children) != len(self._scheds):
                raise ValueError("SequentialLR checkpoint has a different number of schedulers")
            # Legacy Jittor checkpoints stored the child objects themselves.
            # Restore their metadata into the current optimizer's schedulers.
            for scheduler, child in zip(self._scheds, children):
                scheduler.load_state_dict(child if isinstance(child, dict) else child.state_dict())
        super().load_state_dict(state)

class ChainedScheduler:
    def __init__(self, schedulers, optimizer=None):
        self._scheds = list(schedulers)
        self.optimizer = optimizer or self._scheds[0].optimizer
    def step(self):
        for s in self._scheds: s.step()
    def get_last_lr(self):
        return self._scheds[-1].get_last_lr()
    def state_dict(self):
        return {"_schedulers": [s.state_dict() for s in self._scheds]}
    def load_state_dict(self, sd):
        children = sd.get("_schedulers")
        if children is not None:
            if len(children) != len(self._scheds):
                raise ValueError("ChainedScheduler checkpoint has a different number of schedulers")
            for scheduler, child in zip(self._scheds, children):
                scheduler.load_state_dict(child if isinstance(child, dict) else child.state_dict())

class ReduceLROnPlateau:
    def __init__(self, optimizer, mode="min", factor=0.1, patience=10, threshold=1e-4,
                 threshold_mode="rel", cooldown=0, min_lr=0.0, eps=1e-8, **k):
        if factor >= 1.0:
            raise ValueError("Factor should be < 1.0.")
        if mode not in ("min", "max"):
            raise ValueError(f"mode {mode!r} is unknown; expected 'min' or 'max'")
        if threshold_mode not in ("rel", "abs"):
            raise ValueError(f"threshold_mode {threshold_mode!r} is unknown; expected 'rel' or 'abs'")
        self.optimizer = optimizer; self.mode = mode; self.factor = factor
        self.patience = patience; self.threshold = threshold; self.threshold_mode = threshold_mode
        self.cooldown = int(cooldown); self.cooldown_counter = 0; self.eps = float(eps)
        n_groups = max(1, len(getattr(optimizer, "param_groups", ())))
        if isinstance(min_lr, (list, tuple)):
            if len(min_lr) != n_groups:
                raise ValueError(f"expected {n_groups} min_lrs, got {len(min_lr)}")
            self.default_min_lr = None; self.min_lrs = [float(v) for v in min_lr]
        else:
            self.default_min_lr = float(min_lr); self.min_lrs = [float(min_lr)] * n_groups
        self.mode_worse = float("inf") if mode == "min" else float("-inf")
        self.best = self.mode_worse; self.num_bad_epochs = 0; self.last_epoch = 0
        self._last_lr = self._current_lrs()

    @property
    def num_bad(self):
        return self.num_bad_epochs

    @num_bad.setter
    def num_bad(self, value):
        self.num_bad_epochs = int(value)

    def _current_lrs(self):
        pgs = getattr(self.optimizer, "param_groups", None)
        default_lr = float(getattr(self.optimizer, "lr", 0.0))
        return [float(pg.get("lr", default_lr)) for pg in pgs] if pgs else [default_lr]

    def _is_better(self, current, best):
        if self.mode == "min" and self.threshold_mode == "rel":
            return current < best * (1.0 - self.threshold)
        if self.mode == "min" and self.threshold_mode == "abs":
            return current < best - self.threshold
        if self.mode == "max" and self.threshold_mode == "rel":
            return current > best * (1.0 + self.threshold)
        return current > best + self.threshold

    def step(self, metric=None, epoch=None):
        if metric is None: return
        m = float(metric)
        if epoch is None:
            self.last_epoch = self.last_epoch + 1
        else:
            import warnings as _warnings
            _warnings.warn("The epoch parameter in `scheduler.step()` is deprecated.", UserWarning)
            self.last_epoch = epoch
        better = False if _math.isnan(m) else (self.best is None or self._is_better(m, self.best))
        if better:
            self.best = m; self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1; self.num_bad_epochs = 0
        if self.num_bad_epochs > self.patience:
            cur_lrs = self._current_lrs()
            if len(self.min_lrs) != len(cur_lrs):
                if self.default_min_lr is None:
                    raise RuntimeError(f"Expected {len(self.min_lrs)} param groups for explicit min_lr, got {len(cur_lrs)}")
                self.min_lrs = [self.default_min_lr] * len(cur_lrs)
            new_lrs = [
                max(fl, lr * self.factor) if (lr - max(fl, lr * self.factor)) > self.eps else lr
                for lr, fl in zip(cur_lrs, self.min_lrs)
            ]
            _set_lrs(self.optimizer, new_lrs)
            self._last_lr = list(new_lrs); self.cooldown_counter = self.cooldown; self.num_bad_epochs = 0
            return
        self._last_lr = self._current_lrs()

    def get_last_lr(self): return list(self._last_lr)
    def state_dict(self):
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items() if k != "optimizer"}
    def load_state_dict(self, sd):
        state = {k: (list(v) if isinstance(v, list) else v) for k, v in sd.items()}
        if "num_bad_epochs" not in state and "num_bad" in state:
            state["num_bad_epochs"] = state.pop("num_bad")
        else:
            state.pop("num_bad", None)
        if "default_min_lr" not in state and "min_lr" in state:
            old_min = state.pop("min_lr")
            state["default_min_lr"] = None if isinstance(old_min, (list, tuple)) else float(old_min)
        else:
            state.pop("min_lr", None)
        mode = state.get("mode", self.mode)
        state.setdefault("mode_worse", float("inf") if mode == "min" else float("-inf"))
        if state.get("best") is None:
            state["best"] = state["mode_worse"]
        state.setdefault("last_epoch", 0)
        self.__dict__.update(state)

class SWALR(LRScheduler):
    def __init__(self, optimizer, swa_lr, anneal_epochs=10, anneal_strategy="cos",
                 last_epoch=-1, verbose=False):
        self.swa_lr = swa_lr
        self.anneal_epochs = anneal_epochs
        self.anneal_strategy = anneal_strategy
        base = _base_lrs(optimizer)
        if isinstance(swa_lr, (list, tuple)):
            self.swa_lrs = list(swa_lr)
        else:
            self.swa_lrs = [swa_lr] * len(base)
        self.base_lrs = base
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        if self.anneal_epochs <= 0:
            return list(self.swa_lrs)
        t = min(max(self.last_epoch, 0), self.anneal_epochs) / self.anneal_epochs
        if self.anneal_strategy == "linear":
            alpha = t
        else:
            alpha = (1 - _math.cos(_math.pi * t)) / 2
        return [b + (s - b) * alpha for b, s in zip(self.base_lrs, self.swa_lrs)]

def _swa_average(averaged_param, current_param, num_averaged):
    return averaged_param + (current_param - averaged_param) / (num_averaged + 1)

def get_swa_avg_fn():
    return _swa_average

class _EMAAverage:
    def __init__(self, decay):
        self.decay = decay

    def __call__(self, averaged_param, current_param, num_averaged):
        return self.decay * averaged_param + (1.0 - self.decay) * current_param

def get_ema_avg_fn(decay=0.999):
    return _EMAAverage(decay)

class AveragedModel(jt.nn.Module):
    def __init__(self, model, device=None, avg_fn=None, multi_avg_fn=None, use_buffers=False):
        super().__init__()
        import copy as _copy
        self.module = _copy.deepcopy(model)
        self.n_averaged = jt.array(0).int64()
        self.avg_fn = avg_fn or get_swa_avg_fn()
        self.multi_avg_fn = multi_avg_fn
        self.use_buffers = use_buffers
        if device is not None and hasattr(self.module, "to"):
            try:
                self.module.to(device)
            except EXPECTED as exc:
                swallowed("torch/lr_scheduler.py __init__: self.module.to(device)", exc)
    def execute(self, *args, **kwargs):
        return self.module(*args, **kwargs)
    def update_parameters(self, model):
        avg_params = list(self.module.parameters())
        model_params = list(model.parameters())
        try:
            n = int(self.n_averaged.item())
        except EXPECTED as exc:
            swallowed("torch/lr_scheduler.py update_parameters: n = int(self.n_averaged.item())", exc)
            n = 0
        if n == 0:
            for ap, mp in zip(avg_params, model_params):
                try: ap.update(mp)
                except EXPECTED as exc: swallowed("torch/lr_scheduler.py update_parameters: ap.update(mp)", exc)
        elif self.multi_avg_fn is not None:
            self.multi_avg_fn(avg_params, model_params, self.n_averaged)
        else:
            for ap, mp in zip(avg_params, model_params):
                try:
                    ap.update(self.avg_fn(ap, mp, self.n_averaged))
                except EXPECTED as exc:
                    swallowed("torch/lr_scheduler.py update_parameters: ap.update(self.avg_fn(ap, mp, self.n_averaged))", exc)
        try:
            self.n_averaged.update(self.n_averaged + 1)
        except EXPECTED as exc:
            swallowed("torch/lr_scheduler.py update_parameters: self.n_averaged.update(self.n_averaged + 1)", exc)
            self.n_averaged = jt.array(n + 1).int64()

def _update_bn(loader, model, device=None):
    """Recompute BatchNorm running statistics over `loader`.

    Was `lambda *a, **k: None`. SWA averages weights across checkpoints,
    which leaves every BatchNorm holding statistics for weights that no
    longer exist; update_bn exists precisely to fix that. Skipping it costs
    accuracy silently -- the model still runs and still reports a number.
    """
    bn_modules = [m for m in model.modules()
                  if hasattr(m, "running_mean") and hasattr(m, "running_var")]
    if not bn_modules:
        return
    saved_momentum = []
    for bn in bn_modules:
        saved_momentum.append(getattr(bn, "momentum", None))
        # reset to a cumulative moving average over the whole loader
        if isinstance(getattr(bn, "running_mean", None), jt.Var):
            bn.running_mean.assign(jt.zeros_like(bn.running_mean))
        if isinstance(getattr(bn, "running_var", None), jt.Var):
            bn.running_var.assign(jt.ones_like(bn.running_var))
    was_training = getattr(model, "is_training", lambda: True)()
    model.train()
    n = 0
    try:
        for batch in loader:
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            n += 1
            for bn in bn_modules:
                # cumulative average: momentum = 1/n
                try:
                    bn.momentum = 1.0 / n
                except (AttributeError, TypeError) as exc:
                    swallowed("torch/lr_scheduler.py _update_bn: bn.momentum = 1.0 / n", exc)
            model(inputs)
    finally:
        for bn, mom in zip(bn_modules, saved_momentum):
            if mom is not None:
                try:
                    bn.momentum = mom
                except (AttributeError, TypeError) as exc:
                    swallowed("torch/lr_scheduler.py _update_bn: bn.momentum = mom", exc)
        if not was_training:
            model.eval()

def _install_lr_scheduler(g, registry=None):
    """Torch-compatible schedulers over independent native-backed optimizers. Jittor reads
    lr from pg.get("lr", self.lr), so every step must update BOTH optimizer.lr and each
    param_group["lr"]. Schedulers follow torch's convention: __init__ applies the
    epoch-0 lr, last_epoch advances on step(). Covers the schedulers transformers /
    LlamaFactory / torch users actually use (the warmup helpers wrap LambdaLR)."""
    _modules = registry_for(g, registry).module_map
    import types as _types, math as _math
    _optim = getattr(g, "optim", None)
    if getattr(_optim, "Optimizer", None) is None:
        raise RuntimeError("jittor.optim has no Optimizer owner")
    _optim = cast(Any, _optim)
    if getattr(_optim, "_torch_lr_installed", False):
        _modules.setdefault("torch.optim", _optim)
        if hasattr(_optim, "lr_scheduler"):
            _optim.lr_scheduler._enable_get_lr_call = _enable_get_lr_call
            if not hasattr(_optim.lr_scheduler, "CosineAnnealingWarmRestarts"):
                _optim.lr_scheduler.CosineAnnealingWarmRestarts = CosineAnnealingWarmRestarts
            _modules.setdefault("torch.optim.lr_scheduler", _optim.lr_scheduler)
        if hasattr(_optim, "swa_utils"):
            _modules.setdefault("torch.optim.swa_utils", _optim.swa_utils)
        return

    ns = _types.ModuleType("torch.optim.lr_scheduler")
    ns._enable_get_lr_call = _enable_get_lr_call
    for _name, _cls in [("LRScheduler", LRScheduler), ("_LRScheduler", LRScheduler),
                        ("LambdaLR", LambdaLR), ("MultiplicativeLR", MultiplicativeLR),
                        ("ConstantLR", ConstantLR), ("LinearLR", LinearLR),
                        ("StepLR", StepLR), ("MultiStepLR", MultiStepLR),
                        ("ExponentialLR", ExponentialLR), ("CosineAnnealingLR", CosineAnnealingLR),
                        ("CosineAnnealingWarmRestarts", CosineAnnealingWarmRestarts),
                        ("PolynomialLR", PolynomialLR), ("OneCycleLR", OneCycleLR),
                        ("SequentialLR", SequentialLR),
                        ("ChainedScheduler", ChainedScheduler), ("ReduceLROnPlateau", ReduceLROnPlateau)]:
        setattr(ns, _name, _cls)
        register_api_bindings(ns, "torch.optim.lr_scheduler", (_name,),
            Fidelity.APPROXIMATE, "Module-owned scheduler trajectory and per-group LR updates; "
            "resume, validation and advanced parameter subsets are not fully Torch-equivalent")
    _optim.lr_scheduler = ns
    _optim._torch_lr_installed = True
    _modules.setdefault("torch.optim", _optim)
    _optim.__path__ = getattr(_optim, "__path__", [])
    _modules.setdefault("torch.optim.lr_scheduler", ns)
    _modules.setdefault("jittor.optim.lr_scheduler", ns)
    swa_utils = _types.ModuleType("torch.optim.swa_utils")
    setattr(swa_utils, "SWALR", SWALR)
    setattr(swa_utils, "AveragedModel", AveragedModel)
    setattr(swa_utils, "get_swa_avg_fn", get_swa_avg_fn)
    setattr(swa_utils, "get_ema_avg_fn", get_ema_avg_fn)
    setattr(swa_utils, "update_bn", _update_bn)
    _optim.swa_utils = swa_utils
    _modules["torch.optim.swa_utils"] = swa_utils
    register_api_bindings(swa_utils, "torch.optim.swa_utils",
        ("SWALR", "AveragedModel", "get_swa_avg_fn", "get_ema_avg_fn", "update_bn"),
        Fidelity.APPROXIMATE, "Native module averaging and BatchNorm statistics; "
        "AveragedModel retains its native Module base and use_buffers behavior is limited")
