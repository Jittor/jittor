"""Torch-compatible learning-rate schedulers for Jittor optimizers."""

import jittor as jt

from .context import get_install_context, registry_for
from .fidelity import Fidelity, register_api_bindings
from ..diagnostics import swallowed

import math as _math
import warnings
import weakref
from functools import wraps
from bisect import bisect_right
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

def _track_optimizer_step(optimizer):
    if getattr(optimizer.step, "_wrapped_by_lr_sched", False):
        return
    # Keep a weak reference so attaching the wrapper does not keep the
    # optimizer (and all of its parameters) alive.
    owner = weakref.ref(optimizer)
    step = optimizer.step.__func__

    @wraps(step)
    def tracked_step(*args, **kwargs):
        opt = owner()
        opt._opt_called = True
        return step(opt, *args, **kwargs)

    tracked_step._wrapped_by_lr_sched = True
    optimizer.step = tracked_step


def _warn_get_lr_called_within_step(scheduler):
    if not scheduler._get_lr_called_within_step:
        warnings.warn("To get the last learning rate computed by the scheduler, "
                      "please use `get_last_lr()`.", UserWarning, stacklevel=3)


def _check_optimizer(optimizer):
    if not isinstance(optimizer, registry_for(jt).target_namespace.optim.Optimizer):
        raise TypeError(f"{type(optimizer).__name__} is not an Optimizer")


class LRScheduler:
    _get_lr_called_within_step = False
    _is_initial = False

    def __init__(self, optimizer, last_epoch=-1, verbose=False):
        _check_optimizer(optimizer)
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
        _track_optimizer_step(optimizer)
        self._initial_step()

    def _initial_step(self):
        self._step_count = 0
        self._is_initial = True
        try:
            self.step()
        finally:
            del self._is_initial

    def get_lr(self):
        _warn_get_lr_called_within_step(self)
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
        if self._step_count == 1:
            if not hasattr(self.optimizer.step, "_wrapped_by_lr_sched"):
                warnings.warn("Seems like `optimizer.step()` has been overridden after "
                              "learning rate scheduler initialization.", UserWarning, stacklevel=2)
            elif not getattr(self.optimizer, "_opt_called", False):
                warnings.warn("Detected call of `lr_scheduler.step()` before `optimizer.step()`. "
                              "Call `optimizer.step()` first to avoid skipping the first "
                              "learning rate.", UserWarning, stacklevel=2)
        self._step_count += 1
        if epoch is not None:
            warnings.warn("The epoch parameter in `scheduler.step()` was not necessary and is "
                          "being deprecated where possible.", UserWarning, stacklevel=2)
        self._update_lr(epoch)

    def _update_lr(self, epoch=None):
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
        _warn_get_lr_called_within_step(self)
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
        _warn_get_lr_called_within_step(self)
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
        _warn_get_lr_called_within_step(self)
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
        _warn_get_lr_called_within_step(self)
        cur = _base_lrs(self.optimizer)
        if self.last_epoch == 0: return [lr * self.start_factor for lr in cur]
        if self._is_initial or self.last_epoch > self.total_iters or not self.total_iters: return cur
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
        _warn_get_lr_called_within_step(self)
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
        _warn_get_lr_called_within_step(self)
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
        _warn_get_lr_called_within_step(self)
        return _base_lrs(self.optimizer) if self._is_initial else [lr * self.gamma for lr in _base_lrs(self.optimizer)]
    def _get_closed_form_lr(self):
        return [b * self.gamma ** max(self.last_epoch, 0) for b in self.base_lrs]

class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1, verbose=False):
        self.T_max = T_max; self.eta_min = eta_min
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        _warn_get_lr_called_within_step(self)
        cur = _base_lrs(self.optimizer)
        if self._is_initial:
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
        _warn_get_lr_called_within_step(self)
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
        with _enable_get_lr_call(self):
            self._last_lr = self.get_lr()
        _set_lrs(self.optimizer, self._last_lr)

class PolynomialLR(LRScheduler):
    def __init__(self, optimizer, total_iters=5, power=1.0, last_epoch=-1, verbose=False):
        self.total_iters = total_iters; self.power = power
        self.base_lrs = _base_lrs(optimizer)
        super().__init__(optimizer, last_epoch, verbose)
    def get_lr(self):
        _warn_get_lr_called_within_step(self)
        cur = _base_lrs(self.optimizer)
        if self._is_initial or self.last_epoch > self.total_iters or not self.total_iters:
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
        _check_optimizer(optimizer)
        if total_steps is None:
            if epochs is None or steps_per_epoch is None:
                raise ValueError("OneCycleLR requires total_steps or both epochs and steps_per_epoch")
            total_steps = int(epochs) * int(steps_per_epoch)
        self.total_steps = int(total_steps)
        if self.total_steps <= 0:
            raise ValueError("OneCycleLR total_steps must be positive")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("OneCycleLR anneal_strategy must be 'cos' or 'linear'")
        self._schedule_phases = self._phases(self.total_steps, pct_start, three_phase)
        self._anneal_func_type = anneal_strategy
        self.cycle_momentum = cycle_momentum
        groups = optimizer.param_groups
        n = len(groups)
        if cycle_momentum:
            self.use_beta1 = "betas" in optimizer.defaults
            if not self.use_beta1 and "momentum" not in optimizer.defaults:
                raise ValueError("optimizer must support momentum or beta1 with "
                                 "`cycle_momentum` option enabled")
        if last_epoch == -1:
            maxima = _list_for_groups(max_lr, n, "max_lr")
            if cycle_momentum:
                bases = _list_for_groups(base_momentum, n, "base_momentum")
                peaks = _list_for_groups(max_momentum, n, "max_momentum")
            for i, group in enumerate(groups):
                group["max_lr"] = maxima[i]
                group["initial_lr"] = maxima[i] / div_factor
                group["min_lr"] = group["initial_lr"] / final_div_factor
                if cycle_momentum:
                    group["base_momentum"] = bases[i]
                    group["max_momentum"] = peaks[i]
        super().__init__(optimizer, last_epoch, verbose)

    @staticmethod
    def _phases(total_steps, pct_start, three_phase):
        # Phase endpoints name optimizer fields so checkpointed group values
        # remain authoritative even when the constructor arguments change.
        first_end = pct_start * total_steps - 1
        phases = [dict(end_step=first_end, start_lr="initial_lr", end_lr="max_lr",
                       start_momentum="max_momentum", end_momentum="base_momentum")]
        if three_phase:
            phases.append(dict(end_step=2 * first_end, start_lr="max_lr", end_lr="initial_lr",
                               start_momentum="base_momentum", end_momentum="max_momentum"))
        phases.append(dict(end_step=total_steps - 1, start_lr=phases[-1]["end_lr"],
                           end_lr="min_lr", start_momentum=phases[-1]["end_momentum"],
                           end_momentum="max_momentum"))
        return phases

    def state_dict(self):
        state = super().state_dict()
        state.pop("verbose", None)
        state["_is_initial"] = self._is_initial
        return state

    def load_state_dict(self, sd):
        state = dict(sd)
        if "_schedule_phases" not in state and "pct_start" in state:
            # Earlier Jittor checkpoints stored constructor options and
            # parallel arrays instead of phases and optimizer group fields.
            state["_schedule_phases"] = self._phases(
                state["total_steps"], state.pop("pct_start"), state.pop("three_phase"))
            state["_anneal_func_type"] = state.pop("anneal_strategy")
            for key in ("max_lr", "min_lr", "base_momentum", "max_momentum"):
                values = state.pop(key + "s")
                if state["cycle_momentum"] or key.endswith("_lr"):
                    for group, value in zip(self.optimizer.param_groups, values):
                        group[key] = value
            state.pop("div_factor", None)
            state.pop("final_div_factor", None)
        super().load_state_dict(state)
        if not self.cycle_momentum:
            self.__dict__.pop("use_beta1", None)
        elif "use_beta1" not in state:
            self.use_beta1 = "betas" in self.optimizer.defaults

    def _anneal(self, start, end, pct):
        if self._anneal_func_type == "linear":
            return start + (end - start) * pct
        return end + (start - end) / 2.0 * (1.0 + _math.cos(_math.pi * pct))

    def get_lr(self):
        _warn_get_lr_called_within_step(self)
        step = self.last_epoch
        if step > self.total_steps:
            raise ValueError(
                f"Tried to step {step} times. The specified number of total steps is {self.total_steps}"
            )
        start = 0.0
        for index, phase in enumerate(self._schedule_phases):
            # Torch permits a call at total_steps, extrapolating the last phase.
            if step <= phase["end_step"] or index == len(self._schedule_phases) - 1:
                break
            start = phase["end_step"]
        pct = (step - start) / (phase["end_step"] - start)
        lrs = []
        for group in self.optimizer.param_groups:
            lrs.append(self._anneal(group[phase["start_lr"]], group[phase["end_lr"]], pct))
            if self.cycle_momentum:
                momentum = self._anneal(group[phase["start_momentum"]],
                                        group[phase["end_momentum"]], pct)
                if self.use_beta1:
                    group["betas"] = (momentum, group["betas"][1])
                else:
                    group["momentum"] = momentum
        return lrs


class _CompositeScheduler(LRScheduler):
    def __init__(self, schedulers, optimizer):
        self._schedulers = list(schedulers)
        name = type(self).__name__
        if not self._schedulers:
            raise ValueError(f"{name} expects at least one scheduler")
        for index, scheduler in enumerate(self._schedulers):
            if not hasattr(scheduler, "optimizer"):
                raise TypeError(f"{name} at index {index} should have `optimizer` as its attribute.")
            if isinstance(scheduler, ReduceLROnPlateau):
                raise ValueError(f"{name} does not support `ReduceLROnPlateau` scheduler as it "
                                 "requires additional kwargs to be specified when calling "
                                 f"`step`, but got one at index {index}.")
            if optimizer is None:
                optimizer = scheduler.optimizer
            if scheduler.optimizer is not optimizer:
                raise ValueError(f"{name} expects all schedulers to belong to the same optimizer, "
                                 f"but got scheduler {type(scheduler).__name__} at index {index} "
                                 f"has {scheduler.optimizer}, which is different from {type(optimizer).__name__}.")
        self.optimizer = optimizer

    def state_dict(self):
        state = super().state_dict()
        state["_schedulers"] = [scheduler.state_dict() for scheduler in self._schedulers]
        return state

    def load_state_dict(self, sd):
        state = dict(sd)
        legacy = state.pop("_scheds", None)
        children = state.pop("_schedulers", legacy)
        if children is not None:
            if len(children) != len(self._schedulers):
                raise ValueError(f"{type(self).__name__} checkpoint has a different number of schedulers")
            # Legacy Jittor checkpoints stored child objects. Keep the current
            # optimizer and restore only the metadata into its schedulers.
            for scheduler, child in zip(self._schedulers, children):
                scheduler.load_state_dict(child if isinstance(child, dict) else child.state_dict())
        super().load_state_dict(state)


class SequentialLR(_CompositeScheduler):
    def __init__(self, optimizer, schedulers, milestones, last_epoch=-1, verbose=False):
        super().__init__(schedulers, optimizer)
        self._milestones = list(milestones)
        if len(self._milestones) != len(self._schedulers) - 1:
            raise ValueError("SequentialLR expects one more scheduler than the number of milestones")
        self.last_epoch = last_epoch + 1
        initial = [group["initial_lr"] for group in optimizer.param_groups]
        _set_lrs(optimizer, [lr.clone() if isinstance(lr, jt.Var) else lr for lr in initial])
        self.recursive_undo()
        self._schedulers[0]._initial_step()
        self._last_lr = self._schedulers[0].get_last_lr()

    def recursive_undo(self, sched=None):
        scheduler = self if sched is None else sched
        if hasattr(scheduler, "_schedulers"):
            for child in scheduler._schedulers:
                self.recursive_undo(child)
        elif hasattr(scheduler, "last_epoch"):
            scheduler.last_epoch -= 1

    def step(self):
        self.last_epoch += 1
        idx = bisect_right(self._milestones, self.last_epoch)
        scheduler = self._schedulers[idx]
        if idx > 0 and self._milestones[idx - 1] == self.last_epoch:
            scheduler._update_lr(0)
        else:
            scheduler.step()
        self._last_lr = scheduler.get_last_lr()


class ChainedScheduler(_CompositeScheduler):
    def __init__(self, schedulers, optimizer=None):
        super().__init__(schedulers, optimizer)
        self._last_lr = _base_lrs(self.optimizer)

    def step(self):
        for scheduler in self._schedulers:
            scheduler.step()
        self._last_lr = _base_lrs(self.optimizer)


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
                 last_epoch=-1):
        groups = optimizer.param_groups
        rates = swa_lr if isinstance(swa_lr, (list, tuple)) else [swa_lr] * len(groups)
        if len(rates) != len(groups):
            raise ValueError(
                "swa_lr must have the same length as optimizer.param_groups. "
                f"swa_lr has {len(rates)} values, param_groups has {len(groups)}."
            )
        for group, rate in zip(groups, rates):
            group["swa_lr"] = rate.clone() if isinstance(rate, jt.Var) else rate
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("anneal_strategy must by one of 'cos' or 'linear', "
                             f"instead got {anneal_strategy}")
        self._set_anneal_func(anneal_strategy)
        if not isinstance(anneal_epochs, int) or anneal_epochs < 0:
            raise ValueError(f"anneal_epochs must be equal or greater than 0, got {anneal_epochs}")
        self.anneal_epochs = anneal_epochs
        super().__init__(optimizer, last_epoch)

    @staticmethod
    def _linear_anneal(t):
        return t

    @staticmethod
    def _cosine_anneal(t):
        return (1 - _math.cos(_math.pi * t)) / 2

    def _set_anneal_func(self, strategy):
        self._anneal_strategy = strategy
        self.anneal_func = self._cosine_anneal if strategy == "cos" else self._linear_anneal

    def get_lr(self):
        _warn_get_lr_called_within_step(self)
        step = self._step_count - 1
        if self.anneal_epochs == 0:
            step = max(1, step)
        duration = max(1, self.anneal_epochs)
        prev = self.anneal_func(min(1, max(0, (step - 1) / duration)))
        alpha = self.anneal_func(min(1, max(0, step / duration)))
        # Recover the start from the live rate so external LR changes and
        # restored optimizer groups take effect even mid-anneal.
        rates = []
        for group in self.optimizer.param_groups:
            target = group["swa_lr"]
            start = target if prev == 1 else (group["lr"] - prev * target) / (1 - prev)
            rates.append(alpha * target + (1 - alpha) * start)
        return rates

    def state_dict(self):
        state = super().state_dict()
        state.pop("anneal_func")
        state.pop("verbose", None)
        state["_is_initial"] = self._is_initial
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._set_anneal_func(self._anneal_strategy)


def _swa_average(averaged_param, current_param, num_averaged):
    with jt.no_grad():
        return averaged_param + (current_param - averaged_param) / (num_averaged + 1)


def get_swa_avg_fn():
    return _swa_average


class _EMAAverage:
    def __init__(self, decay):
        if not 0 <= decay <= 1:
            raise ValueError(f"Invalid decay value {decay} provided. "
                             "Please provide a value in [0,1] range.")
        self.decay = decay

    def __call__(self, averaged_param, current_param, num_averaged):
        with jt.no_grad():
            return self.decay * averaged_param + (1.0 - self.decay) * current_param


def get_ema_avg_fn(decay=0.999):
    return _EMAAverage(decay)


class AveragedModel(jt.nn.Module):
    def __init__(self, model, device=None, avg_fn=None, multi_avg_fn=None, use_buffers=False):
        super().__init__()
        import copy
        if avg_fn is not None and multi_avg_fn is not None:
            raise AssertionError("Only one of avg_fn and multi_avg_fn should be provided")
        self.module = copy.deepcopy(model)
        if device is not None:
            self.module.to(device)
        g = get_install_context(jt).target_namespace
        self.register_buffer("n_averaged", g.tensor(0, dtype=g.long, device=device))
        self.avg_fn = avg_fn
        self.multi_avg_fn = multi_avg_fn
        self.use_buffers = use_buffers

    def execute(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def update_parameters(self, model):
        with jt.no_grad():
            pairs = list(zip(self.module.parameters(), model.parameters()))
            buffers = zip(self.module.buffers(), model.buffers())
            if self.use_buffers:
                pairs.extend(buffers)
            average = self.avg_fn if self.avg_fn is not None else _swa_average
            first = self.n_averaged.item() == 0
            groups = {}
            for dest, src in pairs:
                current = src.detach().to(dest.device)
                if first:
                    dest.copy_(current)
                elif self.multi_avg_fn is not None:
                    averaged, sources = groups.setdefault((dest.device, dest.dtype), ([], []))
                    averaged.append(dest.detach())
                    sources.append(current)
                else:
                    dest.copy_(average(dest.detach(), current, self.n_averaged.to(dest.device)))
            for (device, _), (averaged, sources) in groups.items():
                self.multi_avg_fn(averaged, sources, self.n_averaged.to(device))
            if not self.use_buffers:
                for dest, src in buffers:
                    dest.copy_(src)
            self.n_averaged.add_(1)


def _update_bn(loader, model, device=None):
    """Recompute cumulative BatchNorm statistics while preserving training mode."""
    batch_norm = get_install_context(jt).target_namespace.nn.modules.batchnorm._BatchNorm
    momenta = {bn: bn.momentum for bn in model.modules() if isinstance(bn, batch_norm)}
    if not momenta:
        return
    was_training = model.training
    with jt.no_grad():
        try:
            model.train()
            for bn in momenta:
                if bn.track_running_stats:
                    bn.running_mean.zero_()
                    bn.running_var.fill_(1)
                    bn.num_batches_tracked.zero_()
                bn.momentum = None
            for batch in loader:
                inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
                if device is not None:
                    inputs = inputs.to(device)
                model(inputs)
        finally:
            for bn, momentum in momenta.items():
                bn.momentum = momentum
            model.train(was_training)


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
    adapt = get_install_context(g).state["nn_class_adapter"]
    setattr(swa_utils, "AveragedModel", adapt(AveragedModel))
    setattr(swa_utils, "get_swa_avg_fn", get_swa_avg_fn)
    setattr(swa_utils, "get_ema_avg_fn", get_ema_avg_fn)
    setattr(swa_utils, "update_bn", _update_bn)
    _optim.swa_utils = swa_utils
    _modules["torch.optim.swa_utils"] = swa_utils
    register_api_bindings(swa_utils, "torch.optim.swa_utils",
        ("SWALR", "AveragedModel", "get_swa_avg_fn", "get_ema_avg_fn", "update_bn"),
        Fidelity.APPROXIMATE, "Native module averaging and BatchNorm statistics; "
        "averaging uses per-tensor updates unless a custom multi_avg_fn is supplied")
