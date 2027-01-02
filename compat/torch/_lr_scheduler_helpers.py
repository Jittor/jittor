"""Private helpers shared by learning-rate schedulers and SWA utilities."""

from functools import wraps
import math as _math
import warnings
import weakref

import jittor as jt

from ..diagnostics import swallowed
from .context import get_install_context, registry_for


def _base_lrs(opt):
    out = []
    for pg in getattr(opt, "param_groups", []) or []:
        out.append(pg.get("lr", getattr(opt, "lr", 0.0)))
    return out or [getattr(opt, "lr", 0.0)]


def _set_lrs(opt, lrs):
    for pg, lr in zip(getattr(opt, "param_groups", []) or [], lrs):
        pg["lr"] = lr
    try:
        opt.lr = lrs[0]
    except (AttributeError, TypeError) as exc:
        swallowed("torch/lr_scheduler.py _set_lrs: opt.lr = lrs[0]", exc)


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


def _list_for_groups(value, n, name):
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name} length {len(value)} does not match optimizer param groups {n}")
        return [float(v) for v in value]
    return [float(value)] * n


def _onecycle_phases(total_steps, pct_start, three_phase):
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


def _onecycle_init(scheduler, optimizer, max_lr, total_steps, epochs, steps_per_epoch,
                   pct_start, anneal_strategy, cycle_momentum, base_momentum, max_momentum,
                   div_factor, final_div_factor, three_phase, last_epoch):
    _check_optimizer(optimizer)
    if total_steps is None:
        if epochs is None or steps_per_epoch is None:
            raise ValueError("OneCycleLR requires total_steps or both epochs and steps_per_epoch")
        total_steps = int(epochs) * int(steps_per_epoch)
    scheduler.total_steps = int(total_steps)
    if scheduler.total_steps <= 0:
        raise ValueError("OneCycleLR total_steps must be positive")
    if anneal_strategy not in ("cos", "linear"):
        raise ValueError("OneCycleLR anneal_strategy must be 'cos' or 'linear'")
    scheduler._schedule_phases = _onecycle_phases(scheduler.total_steps, pct_start, three_phase)
    scheduler._anneal_func_type = anneal_strategy
    scheduler.cycle_momentum = cycle_momentum
    groups = optimizer.param_groups
    n = len(groups)
    if cycle_momentum:
        scheduler.use_beta1 = "betas" in optimizer.defaults
        if not scheduler.use_beta1 and "momentum" not in optimizer.defaults:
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


def _onecycle_prepare_state_dict(scheduler, sd):
    state = dict(sd)
    if "_schedule_phases" not in state and "pct_start" in state:
        # Earlier Jittor checkpoints stored constructor options and
        # parallel arrays instead of phases and optimizer group fields.
        state["_schedule_phases"] = _onecycle_phases(
            state["total_steps"], state.pop("pct_start"), state.pop("three_phase"))
        state["_anneal_func_type"] = state.pop("anneal_strategy")
        for key in ("max_lr", "min_lr", "base_momentum", "max_momentum"):
            values = state.pop(key + "s")
            if state["cycle_momentum"] or key.endswith("_lr"):
                for group, value in zip(scheduler.optimizer.param_groups, values):
                    group[key] = value
        state.pop("div_factor", None)
        state.pop("final_div_factor", None)
    return state


def _onecycle_get_lr(scheduler):
    _warn_get_lr_called_within_step(scheduler)
    step = scheduler.last_epoch
    if step > scheduler.total_steps:
        raise ValueError(
            f"Tried to step {step} times. The specified number of total steps is {scheduler.total_steps}"
        )
    start = 0.0
    for index, phase in enumerate(scheduler._schedule_phases):
        # Torch permits a call at total_steps, extrapolating the last phase.
        if step <= phase["end_step"] or index == len(scheduler._schedule_phases) - 1:
            break
        start = phase["end_step"]
    pct = (step - start) / (phase["end_step"] - start)
    lrs = []
    for group in scheduler.optimizer.param_groups:
        lrs.append(scheduler._anneal(group[phase["start_lr"]], group[phase["end_lr"]], pct))
        if scheduler.cycle_momentum:
            momentum = scheduler._anneal(group[phase["start_momentum"]],
                                         group[phase["end_momentum"]], pct)
            if scheduler.use_beta1:
                group["betas"] = (momentum, group["betas"][1])
            else:
                group["momentum"] = momentum
    return lrs


def _plateau_step(scheduler, metric=None, epoch=None):
    if metric is None:
        return
    m = float(metric)
    if epoch is None:
        scheduler.last_epoch = scheduler.last_epoch + 1
    else:
        warnings.warn("The epoch parameter in `scheduler.step()` is deprecated.", UserWarning)
        scheduler.last_epoch = epoch
    better = False if _math.isnan(m) else (scheduler.best is None or scheduler._is_better(m, scheduler.best))
    if better:
        scheduler.best = m
        scheduler.num_bad_epochs = 0
    else:
        scheduler.num_bad_epochs += 1
    if scheduler.cooldown_counter > 0:
        scheduler.cooldown_counter -= 1
        scheduler.num_bad_epochs = 0
    if scheduler.num_bad_epochs > scheduler.patience:
        cur_lrs = scheduler._current_lrs()
        if len(scheduler.min_lrs) != len(cur_lrs):
            if scheduler.default_min_lr is None:
                raise RuntimeError(
                    f"Expected {len(scheduler.min_lrs)} param groups for explicit min_lr, got {len(cur_lrs)}")
            scheduler.min_lrs = [scheduler.default_min_lr] * len(cur_lrs)
        new_lrs = [
            max(fl, lr * scheduler.factor) if (lr - max(fl, lr * scheduler.factor)) > scheduler.eps else lr
            for lr, fl in zip(cur_lrs, scheduler.min_lrs)
        ]
        _set_lrs(scheduler.optimizer, new_lrs)
        scheduler._last_lr = list(new_lrs)
        scheduler.cooldown_counter = scheduler.cooldown
        scheduler.num_bad_epochs = 0
        return
    scheduler._last_lr = scheduler._current_lrs()


def _plateau_load_state_dict(scheduler, sd):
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
    mode = state.get("mode", scheduler.mode)
    state.setdefault("mode_worse", float("inf") if mode == "min" else float("-inf"))
    if state.get("best") is None:
        state["best"] = state["mode_worse"]
    state.setdefault("last_epoch", 0)
    scheduler.__dict__.update(state)


def _averaged_model_update_parameters(averaged_model, model, default_avg_fn):
    with jt.no_grad():
        pairs = list(zip(averaged_model.module.parameters(), model.parameters()))
        buffers = zip(averaged_model.module.buffers(), model.buffers())
        if averaged_model.use_buffers:
            pairs.extend(buffers)
        average = averaged_model.avg_fn if averaged_model.avg_fn is not None else default_avg_fn
        first = averaged_model.n_averaged.item() == 0
        groups = {}
        for dest, src in pairs:
            current = src.detach().to(dest.device)
            if first:
                dest.copy_(current)
            elif averaged_model.multi_avg_fn is not None:
                averaged, sources = groups.setdefault((dest.device, dest.dtype), ([], []))
                averaged.append(dest.detach())
                sources.append(current)
            else:
                dest.copy_(average(dest.detach(), current, averaged_model.n_averaged.to(dest.device)))
        for (device, _), (averaged, sources) in groups.items():
            averaged_model.multi_avg_fn(averaged, sources, averaged_model.n_averaged.to(device))
        if not averaged_model.use_buffers:
            for dest, src in buffers:
                dest.copy_(src)
        averaged_model.n_averaged.add_(1)


def _update_bn_impl(loader, model, device=None):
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
